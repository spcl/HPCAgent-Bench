# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the fused launcher does when something around it fails: a node, the file system, the controller, the job."""

import contextlib
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest
from hpcagent_agent.driver import driver_sandbox

from hpcagent_bench import paths
from hpcagent_bench.cluster import fused_health
from hpcagent_bench.launch import fused, model
from tests.bash_stub import bash_stub

CLUSTER = paths.ROOT / "hpcagent_bench" / "cluster"


def job(tmp_path: pathlib.Path, nodes: str, lines: str, **knobs: object) -> tuple[pathlib.Path, dict[str, str]]:
    """An instances file with ``{at}`` read as ``tmp_path``, and an environment whose Slurm job holds the nodes that
    ``tmp_path/held`` names (every ``scontrol update`` is appended to ``tmp_path/updates``)."""
    settings = {
        "min_left_seconds": 1,
        "poll_seconds": 0.1,
        "release_grace_seconds": 0,
        "reassign": False,
        "inbox": None,
    }
    config = model.FusedConfig.model_validate(settings | knobs)
    (tmp_path / fused.CONFIG_NAME).write_text(config.model_dump_json())
    (tmp_path / "held").write_text(nodes)
    bash_stub(tmp_path / "bin", "squeue", f'[[ "$*" == *%N* ]] && cat {tmp_path}/held || echo 2100-01-01T00:00:00')
    bash_stub(
        tmp_path / "bin",
        "scontrol",
        f'[[ "$1" == update ]] && {{ echo "$*" >>{tmp_path}/updates; exit 0; }}\ntr , "\\n" <<<"${{@: -1}}"',
    )
    instances = tmp_path / "instances"
    instances.write_text(lines.replace("{at}", str(tmp_path)))
    return instances, {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "SCRATCH": str(tmp_path),
        "SLURM_JOB_ID": "9",
        "SLURM_JOB_NODELIST": nodes,
        "SLURMD_NODENAME": nodes.split(",")[0],
        "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(paths.EXPERIMENTS_DIR),
    }


def launch(instances: pathlib.Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, "-m", "hpcagent_bench.launch", "fused", str(instances)]
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=60, check=False)


def events(tmp_path: pathlib.Path, kind: str) -> list[dict[str, str]]:
    return [event for event in fused_health.read_events(tmp_path / "logs") if event["event"] == kind]


def shell_function(name: str) -> str:
    """The function ``name`` of run_cluster.sh."""
    text = (CLUSTER / "run_cluster.sh").read_text()
    return f"{name}() {{" + text.split(f"\n{name}() {{", 1)[1].split("\n}\n", 1)[0] + "\n}\n"


def run_shell(script: str) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "77", "AGENT_NODELIST": "n1"}
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)


# Reproducer (never remove): freed nodes were handed out in the order their runs ended, but srun ranks a step's nodes in
# Slurm's order: rank 0 of a server or judge then ran on another node than the one its line names first (launch/fused.py)
def test_a_line_on_freed_nodes_gets_them_in_the_jobs_order(tmp_path: pathlib.Path) -> None:
    instances, env = job(
        tmp_path,
        "n1,n2",
        "slow 1 {at} KIND=command -- sleep 0.8\nquick 1 {at} KIND=command -- true\nboth 2 {at} KIND=command -- true\n",
    )
    done = launch(instances, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert [event["name"] for event in events(tmp_path, "end")] == ["quick", "slow", "both"]
    assert events(tmp_path, "start")[-1]["nodes"] == "n1,n2"


# Reproducer (never remove): one failed node of 24 ended the whole allocation, and with it every line (launch_fused.sbatch)
def test_a_failed_node_ends_its_own_line_and_hosts_no_other(tmp_path: pathlib.Path) -> None:
    header = [line for line in (CLUSTER / "launch_fused.sbatch").read_text().splitlines() if line.startswith("#SBATCH")]
    assert "#SBATCH --no-kill" in header
    fails = tmp_path / "fails.sh"
    fails.write_text(f"printf n1,n3 >{tmp_path}/held\nexit 1\n")
    instances, env = job(
        tmp_path,
        "n1,n2,n3",
        "other 1 {at} KIND=command -- sleep 1.5\n"
        "victim 1 {at} KIND=command -- bash {at}/fails.sh\n"
        "last 1 {at} KIND=command -- sleep 0.5\n"
        "next 2 {at} KIND=command FUSED_AFTER=victim,last -- true\n"
        "wide 3 {at} KIND=command FUSED_AFTER=victim -- true\n",
    )
    done = launch(instances, env)
    assert done.returncode == 1
    assert {event["name"]: event["status"] for event in events(tmp_path, "end")} == {
        "victim": "1",
        "last": "0",
        "other": "0",
        "next": "0",
    }
    assert events(tmp_path, "start")[-1]["nodes"] == "n1,n3"
    assert [(event["reason"], event["nodes"]) for event in events(tmp_path, "warn")] == [("node-lost", "n2")]
    assert [(event["name"], event["reason"]) for event in events(tmp_path, "dropped")] == [("wide", "too-wide")]


# Reproducer (never remove): a log that could not be opened ended the launcher, and the job with every running line
def test_a_line_whose_log_cannot_be_opened_fails_alone(tmp_path: pathlib.Path) -> None:
    instances, env = job(
        tmp_path, "n1,n2", "runs 1 {at} KIND=command -- sleep 0.5\nno/log 1 {at} KIND=command -- true\n"
    )
    done = launch(instances, env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert {event["name"]: event["status"] for event in events(tmp_path, "end")} == {"runs": "0", "no/log": "127"}


# Reproducer (never remove): a file system error between two runs ended the launcher, and the job with every running line
def test_a_file_system_error_ends_a_round_and_neither_the_runs_nor_the_queue(tmp_path: pathlib.Path) -> None:
    claims = tmp_path / ".hpcagent-bench-run-ids" / "9"
    instances, env = job(
        tmp_path,
        "n1,n2",
        "keeps 1 {at} KIND=command -- bash {at}/keeps.sh\n"
        "breaks 1 {at} KIND=command -- mv {at}/.hpcagent-bench-run-ids {at}/away\n"
        "waits 1 {at} KIND=command FUSED_AFTER=breaks -- true\n",
    )
    (tmp_path / "keeps.sh").write_text(f"sleep 1.5\nmv {tmp_path}/away {claims.parent}\nsleep 0.5\n")
    done = launch(instances, env)
    assert "this round failed, trying again" in done.stderr
    assert done.returncode == 0, done.stdout + done.stderr
    assert {event["name"] for event in events(tmp_path, "end")} == {"keeps", "breaks", "waits"}


# Reproducer (never remove): one failed write of events.jsonl or state.json marked a job failed whose runs all succeeded
def test_a_record_that_fails_once_is_written_later(tmp_path: pathlib.Path) -> None:
    instances, env = job(
        tmp_path,
        "n1,n2",
        "blocks 1 {at} KIND=command -- bash {at}/blocks.sh\nquick 1 {at} KIND=command -- sleep 0.3\n",
    )
    logs = tmp_path / "logs"
    (tmp_path / "blocks.sh").write_text(
        f"mv {logs} {tmp_path}/away\nsleep 1\nmkdir -p {logs}\nmv {tmp_path}/away/* {logs}\nsleep 0.3\n"
    )
    done = launch(instances, env)
    assert "could not append to" in done.stderr and "could not write" in done.stderr
    assert done.returncode == 0, done.stdout + done.stderr
    assert {event["name"] for event in events(tmp_path, "end")} == {"blocks", "quick"}


# Reproducer (never remove): the launcher died on the job's SIGTERM, which ended the batch step and killed every run
# before it could write its records, and no end was recorded
def test_sigterm_waits_for_the_runs_and_records_their_ends(tmp_path: pathlib.Path) -> None:
    instances, env = job(
        tmp_path,
        "n1,n2",
        "runs 2 {at} KIND=command -- bash {at}/runs.sh\nqueued 1 {at} KIND=command -- true\n",
        poll_seconds=30.0,
    )
    (tmp_path / "runs.sh").write_text(
        f"trap 'sleep 0.5; echo merged; exit 75' TERM\ntouch {tmp_path}/up\nfor i in $(seq 600); do sleep 0.1; done\n"
    )
    argv = [sys.executable, "-m", "hpcagent_bench.launch", "fused", str(instances)]
    launcher = subprocess.Popen(
        argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / "up").exists():
            assert time.monotonic() < deadline, "the run did not start"
            time.sleep(0.05)
        launcher.send_signal(signal.SIGTERM)
        assert launcher.wait(timeout=15) == 1
    finally:
        # The runs share the launcher's process group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(launcher.pid, signal.SIGKILL)
        launcher.wait()
    assert (tmp_path / "logs" / "901-runs.out").read_text() == "merged\n"
    assert [(event["name"], event["status"]) for event in events(tmp_path, "end")] == [("runs", "75")]
    assert [(event["name"], event["reason"]) for event in events(tmp_path, "dropped")] == [("queued", "launcher-ended")]
    state = fused_health.read_state_with_problems(tmp_path / "logs")[0]
    assert (state.running, state.queued) == ((), ())


# Reproducer (never remove): without an inbox nothing can arrive, yet free nodes sat out the 30 minutes of grace, at the
# job's end all of them
def test_without_an_inbox_free_nodes_go_back_at_once(tmp_path: pathlib.Path) -> None:
    instances, env = job(
        tmp_path,
        "n1,n2",
        "long 1 {at} KIND=command -- sleep 1\nshort 1 {at} KIND=command -- true\n",
        release_grace_seconds=1800,
    )
    done = launch(instances, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "updates").read_text() == "update JobId=9 NodeList=n1\n"


# Reproducer (never remove): one refused scontrol call kept every node to the job's end
def test_a_release_that_fails_is_tried_again(tmp_path: pathlib.Path) -> None:
    instances, env = job(
        tmp_path, "n1,n2", "long 1 {at} KIND=command -- sleep 1.5\nshort 1 {at} KIND=command -- true\n"
    )
    scontrol = tmp_path / "bin" / "scontrol"
    refuse = f'[[ "$1" != update || -e {tmp_path}/asked ]] || {{ touch {tmp_path}/asked; exit 1; }}\n'
    scontrol.write_text(scontrol.read_text().replace("\n", f"\n{refuse}", 1))
    done = launch(instances, env)
    assert "could not release n2, trying again" in done.stderr
    assert [event["nodes"] for event in events(tmp_path, "released")] == ["n2"], done.stdout + done.stderr


# Reproducer (never remove): one failed squeue in the minute the agents had to stop, and the time limit killed the run
# before its merge (run_cluster.sh job_end_watch)
def test_the_watch_asks_again_when_it_cannot_find_the_agent_step() -> None:
    stubs = (
        'squeue() { date -d "@$(( $(date +%s) + 600 ))" "+%Y-%m-%dT%H:%M:%S"; }\n'
        "rounds=0\n"
        "sleep() { rounds=$((rounds + 1)); (( rounds <= 3 )) || exit 0; }\n"
        "resolve_step_id() { (( rounds >= 2 )) && echo 77.2; }\n"
        'signal_step() { echo "signalled ${1:-every step}"; }\n'
    )
    done = run_shell(stubs + shell_function("job_end_watch") + "job_end_watch")
    assert done.stdout.splitlines() == ["signalled 77.2"], done.stderr


# Reproducer (never remove): one failed squeue at the end of a run refused its merge and marked it failed (run_cluster.sh)
@pytest.mark.parametrize(("failures", "status", "answer"), [(3, 0, "4102444800"), (99, 1, "squeue: down")])
def test_the_jobs_end_is_asked_for_again(tmp_path: pathlib.Path, failures: int, status: int, answer: str) -> None:
    stubs = (
        f"sleep() {{ :; }}\ntouch {tmp_path}/asked\n"
        f"hpcagent_bench_site() {{ echo x >>{tmp_path}/asked; "
        f'(( $(wc -l <{tmp_path}/asked) > {failures} )) && echo 4102444800 || {{ echo "squeue: down" >&2; return 1; }}; }}\n'
    )
    done = run_shell(f"set -euo pipefail\n{stubs}{shell_function('read_job_end')}read_job_end")
    assert (done.returncode, done.stdout.strip()) == (status, answer), done.stderr


# Reproducer (never remove): a later line of a fused job on the same node found the compiler caches a killed worker of
# an earlier line left behind (driver_sandbox.worker_cache_root)
def test_two_lines_of_one_job_never_share_a_workers_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "9")
    roots = []
    for run_id in ("901", "902"):
        monkeypatch.setenv("HPCAGENT_BENCH_RUN_ID", run_id)
        roots.append(driver_sandbox.worker_cache_root(pathlib.Path("node-0"), pathlib.Path("problem-1-worker-0")))
    assert roots[0] != roots[1]
