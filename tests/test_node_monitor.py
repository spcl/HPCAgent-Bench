# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""node_monitor.sh's CSV shape and monitor_report.py's parser for it.

The judge nodes run many concurrent grading builds; gpu_pct alone (a cross-GPU
average) hides per-GPU imbalance that a judge-to-GPU pinning decision needs to see.
node_monitor.sh appends gpu0_pct..gpu(N-1)_pct after the fixed 8 columns, and
monitor_report.py must read both 8-column files and extended ones -- pinned here so
neither format regresses.
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from hpcagent_bench import paths
from tests.bash_stub import bash_stub
from tests.fresh_module import fresh

EXAMPLE = paths.ROOT / "hpcagent_bench" / "cluster"
SCRIPT = EXAMPLE / "node_monitor.sh"
REPORT = EXAMPLE / "monitor_report.py"

BASH = shutil.which("bash")

OLD_HEADER = "ts,cpu_pct,load1,mem_used_mib,mem_total_mib,gpu_pct,vram_used_mib,vram_total_mib"

# node_monitor.sh needs these on PATH to run at all -- including "bash" itself, since
# the fake smi tools below are `#!/usr/bin/env bash` scripts and env resolves that
# through PATH too. The real smi tools are deliberately excluded so a test controls
# exactly which GPU tool (if any) the script finds, regardless of what happens to be
# installed on the machine running the suite.
BASE_TOOLS = ("hostname", "mkdir", "awk", "grep", "wc", "tr", "sleep", "date", "cat", "bash", "timeout")


def restricted_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "restricted_bin"
    bin_dir.mkdir(exist_ok=True)
    for tool in BASE_TOOLS:
        real = shutil.which(tool)
        assert real, f"{tool} missing from host PATH, cannot build a restricted PATH for the test"
        (bin_dir / tool).symlink_to(real)
    return bin_dir


def fake_smi(tmp_path: Path, name: str, body: str) -> Path:
    """A directory holding one fake smi executable that always answers with ``body``,
    so node_monitor.sh's ``command -v`` probe finds a controlled tool instead of
    whatever rocm-smi/amd-smi happen to be installed on the test host."""
    return bash_stub(tmp_path / f"fake_{name}", name, body).parent


def run_monitor(
    tmp_path: Path, path_dirs: list[Path], interval: str = "0.2", role: str = "judge", rows: int = 1
) -> str:
    """Runs node_monitor.sh until it wrote ``rows`` samples, stops it, and returns the one CSV file it wrote."""
    out_dir = tmp_path / "monitor"
    env = dict(os.environ)
    env["PATH"] = ":".join(str(d) for d in path_dirs)
    env["ROLE"] = role
    env["OUT_DIR"] = str(out_dir)
    env["INTERVAL"] = interval
    proc = subprocess.Popen([BASH, str(SCRIPT)], env=env)
    try:
        # Wait for the sample rows, not a fixed time: a loaded node can take seconds to start.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not any(
            len(f.read_text().splitlines()) > rows for f in out_dir.glob("*.csv")
        ):
            time.sleep(float(interval))
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    csv_files = list(out_dir.glob("*.csv"))
    assert len(csv_files) == 1, f"expected exactly one CSV, got {csv_files}"
    return csv_files[0].read_text()


ROCM_JSON = (
    '{"card0": {"GPU use (%)": "10", "VRAM Total Used Memory (B)": "1048576", '
    '"VRAM Total Memory (B)": "10485760"}, '
    '"card1": {"GPU use (%)": "90", "VRAM Total Used Memory (B)": "2097152", '
    '"VRAM Total Memory (B)": "10485760"}}'
)

AMDSMI_JSON = (
    '[{"gpu": 0, "usage": {"gfx_activity": {"value": 15}}}, '
    '{"gpu": 1, "usage": {"gfx_activity": {"value": 55}}}, '
    '{"gpu": 2, "usage": {"gfx_activity": {"value": 35}}}]'
)


def test_no_gpu_tool_keeps_the_old_8_column_header(tmp_path: Path) -> None:
    text = run_monitor(tmp_path, [restricted_bin(tmp_path)])
    lines = text.strip().splitlines()
    assert lines[0] == OLD_HEADER
    row = lines[1].split(",")
    assert len(row) == 8
    assert row[5:8] == ["", "", ""]  # gpu_pct, vram_used_mib, vram_total_mib all blank


@pytest.mark.parametrize(
    ("tool", "payload", "per_card", "gpu_pct", "vram"),
    [
        pytest.param("rocm-smi", ROCM_JSON, ["10", "90"], "50.0", None, id="rocm-smi"),
        pytest.param("amd-smi", AMDSMI_JSON, ["15", "55", "35"], None, ["", ""], id="amd-smi"),
    ],
)
def test_rocm_smi_appends_one_column_per_card_after_the_fixed_8(
    tmp_path: Path, tool: str, payload: str, per_card: list[str], gpu_pct: str | None, vram: list[str] | None
) -> None:
    smi_bin = fake_smi(tmp_path, tool, f"echo '{payload}'")
    text = run_monitor(tmp_path, [smi_bin, restricted_bin(tmp_path)])
    lines = text.strip().splitlines()
    header = lines[0].split(",")
    assert header == [*OLD_HEADER.split(","), *(f"gpu{index}_pct" for index in range(len(per_card)))]
    row = lines[1].split(",")
    assert len(row) == len(header)
    assert row[8 : 8 + len(per_card)] == per_card  # per-card, positional order preserved
    if gpu_pct is not None:
        assert row[5] == gpu_pct  # gpu_pct: cross-GPU average of 10 and 90
    if vram is not None:
        assert row[6:8] == vram  # amd-smi metric -u carries no vram fields, same as before


def test_a_wedged_smi_tool_costs_blank_samples_and_never_stalls_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first call answers (the probe), every later one hangs like a wedged driver."""
    marker = tmp_path / "wedged"
    body = f"[ -e {marker} ] && sleep 30\n: > {marker}\necho '{ROCM_JSON}'"
    rocm_bin = fake_smi(tmp_path, "rocm-smi", body)
    monkeypatch.setenv("SMI_TIMEOUT", "1")
    lines = run_monitor(tmp_path, [rocm_bin, restricted_bin(tmp_path)], rows=3).strip().splitlines()
    assert lines[0] == f"{OLD_HEADER},gpu0_pct,gpu1_pct"
    assert len(lines) >= 4, lines
    assert all(row.split(",")[5:] == [""] * 5 for row in lines[1:]), lines


@pytest.mark.parametrize(
    ("header", "per_gpu"),
    [(OLD_HEADER, []), (f"{OLD_HEADER},gpu0_pct,gpu1_pct,gpu2_pct", ["10", "90", ""])],
    ids=["no-gpu-columns", "three-gpu-columns"],
)
def test_a_relaunch_keeps_the_header_and_writes_rows_of_its_width(
    tmp_path: Path, header: str, per_gpu: list[str]
) -> None:
    """A relaunch appends to the CSV it finds; a GPU tool that now reports another GPU count (here two) must
    neither rewrite that header nor write rows that shift against it."""
    out_dir = tmp_path / "monitor"
    out_dir.mkdir()
    csv = out_dir / f"judge-{socket.gethostname()}.csv"
    csv.write_text(header + "\n")
    rocm_bin = fake_smi(tmp_path, "rocm-smi", f"echo '{ROCM_JSON}'")
    env = dict(os.environ)
    env["PATH"] = f"{rocm_bin}:{restricted_bin(tmp_path)}"
    env["ROLE"] = "judge"
    env["OUT_DIR"] = str(out_dir)
    env["INTERVAL"] = "0.2"
    proc = subprocess.Popen([BASH, str(SCRIPT)], env=env)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and len(csv.read_text().splitlines()) < 2:
            time.sleep(0.2)
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    lines = csv.read_text().splitlines()
    assert lines[0] == header  # unchanged: new columns from a mid-run tool swap would misalign old rows
    row = lines[1].split(",")
    assert len(row) == len(header.split(","))
    assert row[8:] == per_gpu


def monitor_report() -> types.ModuleType:
    return fresh("hpcagent_bench.cluster.monitor_report")


def write_csv(path: Path, header: str, rows: list[str]) -> None:
    path.write_text(header + "\n" + "\n".join(rows) + "\n")


def test_extended_format_reports_per_gpu_mean_and_imbalance_spread(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An old 8-column file still reports the gpu mean and no balance section.
    write_csv(
        tmp_path / "agent-nid001.csv",
        OLD_HEADER,
        [
            "2026-01-01T00:00:00Z,50.0,1.0,10000,20000,30.0,1000,10000",
            "2026-01-01T00:00:05Z,90.0,1.5,10500,20000,35.0,1000,10000",
        ],
    )
    mod = monitor_report()
    node = mod.compute_node_stats(tmp_path / "agent-nid001.csv")
    assert node.gpu_mean == pytest.approx(32.5)
    assert node.per_gpu_mean == {}
    assert node.gpu_imbalance is None
    mod.print_gpu_balance([node])
    assert capsys.readouterr().out == ""  # nothing printed: old format carries no per-GPU columns
    header = OLD_HEADER + ",gpu0_pct,gpu1_pct,gpu2_pct,gpu3_pct"
    write_csv(
        tmp_path / "judge-nid002.csv",
        header,
        [
            "2026-01-01T00:00:00Z,20.0,1.0,10000,20000,55.0,1000,10000,10.0,90.0,50.0,70.0",
            "2026-01-01T00:00:05Z,25.0,1.1,10500,20000,60.0,1000,10000,20.0,100.0,60.0,60.0",
        ],
    )
    node = mod.compute_node_stats(tmp_path / "judge-nid002.csv")
    assert node.per_gpu_mean == {
        "gpu0_pct": pytest.approx(15.0),
        "gpu1_pct": pytest.approx(95.0),
        "gpu2_pct": pytest.approx(55.0),
        "gpu3_pct": pytest.approx(65.0),
    }
    assert node.gpu_imbalance == pytest.approx(80.0)  # gpu1 (95.0) - gpu0 (15.0): the imbalance a pinning
    # decision needs to see, invisible in gpu_mean (57.5)
    mod.print_gpu_balance([node])
    printed = capsys.readouterr().out
    assert "spread=" in printed
    assert "80.0" in printed
    assert "gpu0=15.0" in printed
    assert "gpu1=95.0" in printed


def test_gpu_columns_are_read_header_driven_not_by_position(tmp_path: Path) -> None:
    """A file whose per-GPU columns are NOT contiguous with the fixed 8 (e.g. reordered
    by hand) still parses correctly -- gpu_columns() keys off the header, not offsets."""
    mod = monitor_report()
    assert mod.gpu_columns(["ts", "gpu2_pct", "cpu_pct", "gpu0_pct", "gpu1_pct"]) == [
        "gpu0_pct",
        "gpu1_pct",
        "gpu2_pct",
    ]
    assert mod.gpu_columns(list(OLD_HEADER.split(","))) == []


def test_report_cli_prints_gpu_balance_only_for_extended_files(tmp_path: Path) -> None:
    write_csv(
        tmp_path / "agent-old.csv",
        OLD_HEADER,
        [
            "2026-01-01T00:00:00Z,50.0,1.0,10000,20000,30.0,1000,10000",
        ],
    )
    header = OLD_HEADER + ",gpu0_pct,gpu1_pct"
    write_csv(
        tmp_path / "judge-new.csv",
        header,
        [
            "2026-01-01T00:00:00Z,20.0,1.0,10000,20000,55.0,1000,10000,10.0,100.0",
        ],
    )
    proc = subprocess.run([sys.executable, str(REPORT), str(tmp_path)], capture_output=True, text=True, check=True)
    assert "gpu balance" in proc.stdout
    assert "judge   new" in proc.stdout
    after_heading = proc.stdout.split("gpu balance", 1)[1]
    balance_section = after_heading.split("\n\n", 1)[0]  # up to the next blank-line-separated section
    assert "spread=" in balance_section
    assert "90.0" in balance_section
    assert "gpu0=10.0" in balance_section
    assert "gpu1=100.0" in balance_section
    assert "agent" not in balance_section  # agent-old.csv has no per-GPU columns


def test_p95_interpolates_between_ranks_like_numpy() -> None:
    """The report's p95 is numpy's default linear interpolation: 1..5 gives 4.8, one sample is itself, none is None."""
    mod = monitor_report()
    assert mod.percentile([5.0, 1.0, 3.0, 2.0, 4.0], 95) == pytest.approx(4.8)
    assert mod.percentile([7.0], 95) == 7.0
    assert mod.percentile([], 95) is None
