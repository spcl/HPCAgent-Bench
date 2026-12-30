# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench runs inventory`` and ``runs nodehours`` over a synthetic run root of two jobs: one row per setup
from the DB (never from the name), the hardware from the serving image, the tables of the generated page,
node-hours and medians from a recorded sacct dump, the DBs opened read-only and the output refused inside a run
root."""

import contextlib
import csv
import json
import os
import pathlib
import subprocess

import pytest

from hpcagent_bench import run_layout
from hpcagent_bench.harness import artifacts, results_db, results_schema
from hpcagent_bench.results import data_guard, inventory
from tests import results_seed
from tests.test_agent_launch_directory import shell_function


def job(root: pathlib.Path, number: str, setup: str, model: str, kernels: int, image: str | None) -> None:
    """Job ``number``'s results DB: one episode per kernel (all but the last ended), a ``score`` grade of every even
    one and a ``final`` grade (of the score before it) of every odd one."""
    folder = root / number
    folder.mkdir(parents=True)
    with contextlib.closing(results_schema.open_db(folder / "results.db")) as db:
        results_db.ensure_setup(db, results_db.Setup(setup, "c", "cpu", study="fxrev", model=model))
        graded = 0
        for index in range(kernels):
            episode = results_db.ensure_episode(db, setup, f"{setup}.n0.p{index}.w0", int(number))
            db.execute(
                "UPDATE episodes SET kernel = ?, result = ?, token_limit = 50000000, time_limit_s = 57600, "
                "limits_source = 'common' WHERE id = ?",
                (f"k{index}", "" if index == kernels - 1 else "timeout", episode),
            )
            values = results_seed.STAMP | ({"of_grade_id": graded} if index % 2 else {})
            graded, _ = results_db.add_grade(
                db, episode, f"k{index}", "final" if index % 2 else "score", ts_ms=index, values=values
            )
        db.commit()
    if image:
        (folder / "inference.json").write_text(
            json.dumps({"source": "node", "engine": "sglang", "ce_env": image, "model": "m"})
        )


@pytest.fixture
def runs(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "fxrev-20261115"
    job(root, "100", "fxrev-oss120b-c", "oss120b", 40, "hpcagent-bench-sglang-mi300-latest")
    job(root, "101", "fxrev-qwen38-c", "qwen38", 4, None)
    (root / "not-a-job").mkdir()
    return root


def test_inventory_has_one_row_per_setup_of_a_job_read_from_its_db(runs: pathlib.Path) -> None:
    rows = inventory.inventory([runs])
    assert [(row["job"], row["setup"], row["model"], row["hardware"]) for row in rows] == [
        ("100", "fxrev-oss120b-c", "oss120b", "mi300"),
        ("101", "fxrev-qwen38-c", "qwen38", ""),
    ]
    big = rows[0]
    assert (big["episodes"], big["ended"], big["kernels"], big["token_limit"], big["time_limit_h"]) == (
        40,
        39,
        40,
        50000000,
        16.0,
    )
    assert (big["grades"], big["finals"], big["limits_source"]) == (40, 20, "common")


def test_the_cli_writes_the_csv_and_the_generated_page_outside_the_run_root(
    runs: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "analysis"
    assert artifacts.main(["inventory", "--runs", str(runs), "--out", str(out)]) == 0
    table = list(csv.DictReader((out / "run-inventory.csv").open()))
    assert [row["setup"] for row in table] == ["fxrev-oss120b-c", "fxrev-qwen38-c"]
    assert list(table[0]) == list(inventory.COLUMNS)
    page = (out / "EXPERIMENTS.generated.md").read_text()
    assert "| fxrev-20261115 | 2 | 2 | 44 (42) | oss120b, qwen38 | c | - | mi300 |" in page
    assert "| 50000000 | 16.0 | common | 2 |" in page


def test_the_output_may_not_lie_in_a_run_root_and_the_dbs_are_not_written(runs: pathlib.Path) -> None:
    before = (runs / "100" / "results.db").read_bytes()
    with pytest.raises(data_guard.ProtectedPathError):
        artifacts.main(["inventory", "--runs", str(runs), "--out", str(runs / "out")])
    assert (runs / "100" / "results.db").read_bytes() == before and not (runs / "out").exists()


def test_nodehours_are_nodes_times_hours_with_medians_per_model_over_the_full_corpus_jobs(
    runs: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    dump = tmp_path / "sacct.txt"
    dump.write_text(
        "100|fxrev-oss120b-c|COMPLETED|55800|7\n101|fxrev-qwen38-c|TIMEOUT|7200|2\n999|something|FAILED|3600|1\n"
    )
    assert (
        artifacts.main(["nodehours", "--runs", str(runs), "--out", str(tmp_path / "out"), "--sacct-file", str(dump)])
        == 0
    )
    rows = list(csv.DictReader((tmp_path / "out" / "nodehours.csv").open()))
    assert [(row["job"], row["node_hours"], row["model"], row["kernels"]) for row in rows] == [
        ("100", "108.5", "oss120b", "40"),
        ("101", "4.0", "qwen38", "4"),
        ("999", "1.0", "other", "0"),
    ]
    _, medians = inventory.nodehours(
        inventory.parse_sacct(dump.read_text()), {str(row["job"]): row for row in inventory.inventory([runs])}
    )
    assert medians["all"] == {"oss120b": (1, 108.5), "qwen38": (1, 4.0)}
    assert medians["full"] == {"oss120b": (1, 108.5)}


def test_a_job_sacct_does_not_know_is_counted_from_its_own_monitor_stamps(
    runs: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """An umbrella instance's run id (``<allocation><k>``, launch_fused.sbatch) is no Slurm job: sacct answers
    nothing for it."""
    job(runs, "75284508", "fxrev-oss120b-noscore", "oss120b", 40, None)
    monitor = runs / "75284508" / "monitor"
    monitor.mkdir()
    for role, host, first, last in (
        ("vllm", "nid002482", "15:00:00", "17:00:00"),
        ("judge", "nid002504", "15:00:30", "16:59:00"),
        ("agent", "nid002504", "15:01:00", "16:58:00"),
    ):
        (monitor / f"{role}-{host}.csv").write_text(
            f"ts,cpu_pct\n2026-11-18T{first}Z,1.0\n2026-11-18T16:00:00Z,1.0\n2026-11-18T{last}Z,1.0\n"
        )
    dump = tmp_path / "sacct.txt"
    dump.write_text("100|fxrev-oss120b-c|COMPLETED|55800|7\n")
    out = tmp_path / "out"
    assert artifacts.main(["nodehours", "--runs", str(runs), "--out", str(out), "--sacct-file", str(dump)]) == 0
    rows = {row["job"]: row for row in csv.DictReader((out / "nodehours.csv").open())}
    assert (rows["75284508"]["nodes"], rows["75284508"]["node_hours"], rows["75284508"]["model"]) == (
        "2",
        "4.0",
        "oss120b",
    )
    assert rows["75284508"]["state"] == inventory.ENDED
    _, medians = inventory.nodehours(
        [*inventory.parse_sacct(dump.read_text()), *inventory.own_spans(inventory.job_dbs([runs]), {"100"})],
        {str(row["job"]): row for row in inventory.inventory([runs])},
    )
    assert medians["full"] == {"oss120b": (2, pytest.approx(56.2, abs=0.1))}

    # The batch shell's launch stamp (the real allocation, the run id, the slice's nodes and the start; its end adds the
    # end) reads back.
    write_stamp(tmp_path, run_id="75284508")
    assert inventory.launch_stamp(tmp_path) == inventory.LaunchStamp(
        slurm_job_id="752845", run_id="75284508", nodes=6, started_s=1_763_478_000
    )
    write_stamp(tmp_path, run_id="75284508", ended=1_763_485_200)
    assert inventory.launch_stamp(tmp_path).ended_s == 1_763_485_200
    assert inventory.launch_stamp(tmp_path / "missing") is None

    # A stamped instance's node-hours are its slice's nodes times its stamped start to end, and sacct is never asked
    # about its run id: a job sacct holds under that number is another job.
    stamped = tmp_path / "stamped"
    job(stamped, "75284508", "fxrev-oss120b-noscore", "oss120b", 40, None)
    write_stamp(stamped / "75284508", run_id="75284508", ended=1_763_478_000 + 2 * 3600)
    other = tmp_path / "sacct-other.txt"
    other.write_text("100|fxrev-oss120b-c|COMPLETED|55800|7\n75284508|someone-else|COMPLETED|36000|50\n")
    out_stamped = tmp_path / "out-stamped"
    assert (
        artifacts.main(["nodehours", "--runs", str(stamped), "--out", str(out_stamped), "--sacct-file", str(other)])
        == 0
    )
    stamped_rows = [row for row in csv.DictReader((out_stamped / "nodehours.csv").open()) if row["job"] == "75284508"]
    assert [(row["nodes"], row["node_hours"], row["state"], row["name"]) for row in stamped_rows] == [
        ("6", "12.0", inventory.ENDED, "fxrev-oss120b-noscore")
    ]


def test_the_python_launch_stamp_writer_reads_back_and_a_malformed_stamp_raises(tmp_path: pathlib.Path) -> None:
    stamp = inventory.LaunchStamp(
        slurm_job_id="752845", run_id="75284508", nodes=6, started_s=1_763_478_000, ended_s=1_763_485_200
    )
    inventory.write_launch_stamp(tmp_path, stamp)
    assert inventory.launch_stamp(tmp_path) == stamp
    assert [path.name for path in tmp_path.iterdir()] == [run_layout.LAUNCH_STAMP_NAME]
    (tmp_path / run_layout.LAUNCH_STAMP_NAME).write_text('{"slurm_job_id": "752845"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="run_id"):
        inventory.launch_stamp(tmp_path)
    missing = tmp_path / "mistyped"
    with pytest.raises(FileNotFoundError, match="mistyped"):
        inventory.write_launch_stamp(missing, stamp)
    assert not missing.exists()


def write_stamp(run_dir: pathlib.Path, *, run_id: str, ended: int | None = None, started: int = 1_763_478_000) -> None:
    """``write_launch_stamp`` cut out of run_cluster.sh and run as-is: allocation 752845, a 6-node slice."""
    env = {**os.environ, "SLURM_JOB_ID": "752845", "SLURM_JOB_NUM_NODES": "6", "RUN_DIR": str(run_dir)}
    env |= {"HPCAGENT_BENCH_RUN_ID": run_id, "LAUNCH_STARTED_S": str(started)}
    script = "\n".join(
        [
            "set -euo pipefail",
            'LAYOUT_LAUNCH_STAMP_NAME="launch-stamp.json"',
            shell_function("write_launch_stamp"),
            f"write_launch_stamp {'' if ended is None else ended}",
        ]
    )
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
