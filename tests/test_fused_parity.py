# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The fused launcher starts the runs, with the argv, working directory and Slurm view, that launch_fused.sbatch
started, and records the same events (tests/data/launch_parity/fused.json was recorded from that shell; its free nodes
are restated in the job's order, which the shell did not keep)."""

import json
import os
import pathlib
import re
import subprocess
import sys

from hpcagent_bench.cluster import fused_health
from hpcagent_bench.launch import fused, model

GOLDEN = pathlib.Path(__file__).parent / "data" / "launch_parity" / "fused.json"
#: What a run is told: its slice, its identity and the line's own words.
RECORDED = (
    "SLURM_|HPCAGENT_BENCH_RUN_ID|HPCAGENT_BENCH_REPO|HPCAGENT_BENCH_HOST_PYTHON|CLUSTER_SCRIPT_DIR|KIND|SERVE_POOL|"
    "FUSED_NOTE_FILE|FUSED_AFTER|FUSED_SUPERSEDES|FUSED_LINE_MIN_LEFT|MARK"
)
RECORDER = f"""#!/bin/bash
echo "argv $0 $*"
echo "cwd $PWD"
env | grep -E '^({RECORDED})' | sort
# A pool setup reports its demand at once: the shell died in a round that found no report.
pool=$(sed -n 's/^INFERENCE_POOL_DIR=//p' "$1" 2>/dev/null)
[[ -z "$pool" ]] || {{ mkdir -p "$pool/runs/$HPCAGENT_BENCH_RUN_ID/pool-demand" && echo 0 >"$pool/runs/$HPCAGENT_BENCH_RUN_ID/pool-demand/node-0"; }}
sleep "${{LINGER:-0}}"
"""


def site(root: pathlib.Path) -> tuple[pathlib.Path, dict[str, str]]:
    """A checkout whose services.sbatch records its launch, the two model setups of the example experiments as
    fused_plan writes their lines (one served by a pool), a command after them, and the pool's server."""
    cluster = root / "repo" / "hpcagent_bench" / "cluster"
    cluster.mkdir(parents=True)
    (cluster / "services.sbatch").write_text(RECORDER)
    (root / "record.sh").write_text(RECORDER)
    experiments = root / "site"
    experiments.mkdir()
    (root / "qwen38.env").write_text("INFERENCE_NODES=1\n")
    (root / "oss120b.env").write_text(f"INFERENCE_SOURCE=pool\nINFERENCE_POOL_DIR={root}/pool\n")
    (root / "pool" / "servers").mkdir(parents=True)
    bin_dir = root / "bin"
    bin_dir.mkdir()
    (bin_dir / "scontrol").write_text("#!/bin/bash\nprintf 'n%s\\n' 1 2 3 4 5 6\n")
    # The shell asked for epoch seconds, the launcher asks for the standard format.
    (bin_dir / "squeue").write_text(
        '#!/bin/bash\n[[ "$SLURM_TIME_FORMAT" == standard ]] && echo 2100-01-01T00:00:00 || echo 4102444800\n'
    )
    for tool in ("scontrol", "squeue"):
        (bin_dir / tool).chmod(0o755)
    repo = root / "repo"
    words = f"FUSED_LINE_MIN_LEFT=43200 KIND=setup HPCAGENT_BENCH_HOST_PYTHON={repo}/.venv/bin/python"
    instances = root / "instances"
    instances.write_text(
        f"@hold\n@serve serve 2 {repo} KIND=server SERVE_POOL={root}/pool LINGER=60 -- bash {root}/record.sh server\n"
        f"qwen38 3 {repo} {words} {root}/qwen38.env\n"
        f"oss120b 1 {repo} {words} LINGER=1 {root}/oss120b.env\n"
        f"merge 1 {repo} KIND=command FUSED_AFTER=qwen38,oss120b FUSED_SUPERSEDES=qwen38 MARK=x -- "
        f"bash {root}/record.sh merge\n"
    )
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "SCRATCH": str(root),
        "SLURM_JOB_ID": "9",
        "SLURM_JOB_NODELIST": "n[1-6]",
        "SLURMD_NODENAME": "n1",
        "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(experiments),
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
    }
    return instances, env


def record(root: pathlib.Path, done: subprocess.CompletedProcess[str]) -> dict:
    """What one launch did, with ``root`` and the times taken out."""
    logs = root / "logs"

    def plain(text: str) -> str:
        return text.replace(str(root), "{ROOT}").replace(sys.executable, "{PYTHON}")

    events = []
    for line in (logs / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        del event["t"]
        events.append(json.loads(plain(json.dumps(event))))
    state = json.loads((logs / "state.json").read_text())
    del state["t"]
    return {
        "status": done.returncode,
        "runs": {path.name: plain(path.read_text()) for path in sorted(logs.glob("*.out"))},
        "events": sorted(events, key=lambda event: json.dumps(event, sort_keys=True)),
        "state": state,
        "said": sorted(plain(re.sub(r"^\S+ ", "", line)) for line in done.stdout.splitlines()),
    }


def launched(tmp_path: pathlib.Path, inbox: pathlib.Path | None = None) -> subprocess.CompletedProcess[str]:
    """The launcher run on :func:`site`'s instances."""
    instances, env = site(tmp_path)
    config = model.FusedConfig(
        min_left_seconds=3600, poll_seconds=0.1, release_grace_seconds=0, reassign=False, inbox=inbox
    )
    (tmp_path / fused.CONFIG_NAME).write_text(config.model_dump_json())
    python_path = {name: os.environ[name] for name in ("PYTHONPATH",) if name in os.environ}
    return subprocess.run(
        [sys.executable, "-m", "hpcagent_bench.launch", "fused", str(instances)],
        env=python_path | env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_the_launcher_starts_and_records_what_the_shell_did(tmp_path: pathlib.Path) -> None:
    done = launched(tmp_path)
    assert record(tmp_path, done) == json.loads(GOLDEN.read_text()), done.stdout + done.stderr


# Reproducer (never remove): the launcher wrote a drop reason the health check's schema refused, so the dropped
# file was never a FAIL (fused_schema.DropReason)
def test_an_unreadable_inbox_file_fails_the_job_and_stops_no_run(tmp_path: pathlib.Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "more.txt").write_bytes(b"\xff\xfe\x00")
    done = launched(tmp_path, inbox)
    got = record(tmp_path, done)
    assert got["runs"] == json.loads(GOLDEN.read_text())["runs"], done.stdout + done.stderr
    assert {"event": "dropped", "name": "more.txt", "reason": "unreadable"}.items() <= next(
        event for event in got["events"] if event.get("name") == "more.txt"
    ).items()
    assert got["status"] == 1
    health, unused = fused_health.report(tmp_path / "logs", [], [])
    assert any(p.level is fused_health.Level.FAIL and p.text.startswith("more.txt: never started") for p in health), (
        health
    )
