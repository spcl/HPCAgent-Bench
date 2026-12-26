# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent_bench/cluster/run_cluster.sh``'s service-death handling, right after it launches the three role steps
and waits on whichever dies first."""

import contextlib
import os
import pathlib
import re
import signal
import stat
import subprocess

from hpcagent_bench import paths

REPO = paths.ROOT
TEXT = (REPO / "hpcagent_bench" / "cluster" / "run_cluster.sh").read_text()

START = "# The results-DB merge is mandatory"
END = "# Post-run utilization verdicts"
BLOCK = TEXT[TEXT.index(START) : TEXT.index(END)]
#: run_cluster.sh's run-directory names (``LAYOUT_*=...`` lines), which the block reads.
LAYOUT = "\n".join(line for line in TEXT.splitlines() if line.startswith("LAYOUT_"))

assert "agent_status=1" in BLOCK, "the service-death branch no longer sets agent_status directly"
# A bare `exit 1` STATEMENT (not the phrase inside this file's own comment prose above) would skip the mandatory merge
# that follows this block again.
assert not re.search(r"^\s*exit 1\s*$", BLOCK, flags=re.MULTILINE), (
    "the service-death branch exits before the merge again"
)
# The agent step must be stopped through Slurm (scancel, via signal_step), never by a raw `kill` on the srun frontend
# PID again: that always forced an immediate SIGKILL of the step's tasks instead of the SIGTERM agent_driver's own
# handler needs to write a cancelled marker.
assert 'kill "${agent_step_pid}"' not in BLOCK, "the agent step is killed directly again, not through scancel"
assert "signal_step" in BLOCK, "the scancel-based step signalling is gone"
assert "resolve_step_id" in BLOCK, "the scancel-based step signalling is gone"
# The else branch must read the agent's OWN status explicitly, not trust whichever step `wait -n` happened to reap
# first: that mis-attributes a service's exit status to the agent on the (narrow, real) race where the agent also
# finished in the gap between `wait -n` and the `kill -0` probe.
assert 'agent_status="${first_status}"' not in BLOCK, "the else branch trusts first_status again (the F7 race)"


def scancel_stub(bin_dir: pathlib.Path, log: pathlib.Path) -> None:
    """A `scancel` that never talks to Slurm: it kills whichever local PIDs the test registered through
    `FAKE_SCANCEL_PIDS` (space separated), regardless of its own arguments."""
    script = bin_dir / "scancel"
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >>"{log}"\n'
        'for pid in ${FAKE_SCANCEL_PIDS:-}; do kill -TERM "$pid" 2>/dev/null || true; done\n'
        "exit 0\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def run(
    setup: str, tail: str, run_dir: pathlib.Path, bin_dir: pathlib.Path | None = None
) -> subprocess.CompletedProcess[str]:
    # setup runs BEFORE the lifted block: the block's first real statement is `wait -n`, so the stand-in service/agent
    # background jobs, AGENT_NODELIST and agent_step_pid must already exist by then.
    script = (
        f'#!/usr/bin/env bash\nset -euo pipefail\nRUN_DIR="{run_dir}"\nAGENT_NODELIST="agent-node"\n'
        f"{LAYOUT}\n{setup}\n{BLOCK}\n{tail}\n"
    )
    path = f"{bin_dir}:/usr/bin:/bin" if bin_dir is not None else "/usr/bin:/bin"
    return subprocess.run(
        ["bash", "-c", script],
        env={"PATH": path},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_a_dying_service_step_stops_the_agent_and_falls_through_instead_of_exiting(
    tmp_path: pathlib.Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path / "scancel.log"
    scancel_stub(bin_dir, log)
    tail = (
        'if kill -0 "${agent_step_pid}" 2>/dev/null; then echo AGENT_STILL_ALIVE; else echo AGENT_STOPPED; fi\n'
        'echo "agent_status=${agent_status}"\n'
        "echo REACHED_END"
    )
    result = run(
        "( sleep 0.2; exit 7 ) & service_pid=$!\nsleep 30 & agent_step_pid=$!\n"
        'step_pids=("${service_pid}" "${agent_step_pid}")\nexport FAKE_SCANCEL_PIDS="${agent_step_pid}"',
        tail,
        run_dir,
        bin_dir,
    )
    assert result.returncode == 0, result.stderr
    # The block itself never exits: falling through to REACHED_END is what lets the mandatory merge below it (not part
    # of this lifted slice) still run.
    assert "REACHED_END" in result.stdout, result.stdout
    assert "AGENT_STOPPED" in result.stdout, result.stdout
    assert "agent_status=1" in result.stdout, result.stdout
    assert (run_dir / "MERGE_FAILED").exists(), "the marker was not written before the steps ran"
    # scancel was actually reached (not skipped by some short-circuit) -- at least once for the agent step, once more
    # below for the (here: already-gone) surviving service steps.
    assert log.read_text().count("--signal=TERM") >= 2, log.read_text()


def test_a_dying_service_step_also_stops_a_surviving_service_step(tmp_path: pathlib.Path) -> None:
    """F14: the agent step going down on its own must not leave a still-running inference/judge step holding its
    nodes through the reports and the results-DB merge."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path / "scancel.log"
    scancel_stub(bin_dir, log)
    tail = (
        'if kill -0 "${other_service_pid}" 2>/dev/null; then echo OTHER_SERVICE_STILL_ALIVE; '
        "else echo OTHER_SERVICE_STOPPED; fi\n"
        "echo REACHED_END"
    )
    result = run(
        "( sleep 0.2; exit 7 ) & service_pid=$!\n"
        "sleep 30 & agent_step_pid=$!\n"
        "sleep 30 & other_service_pid=$!\n"
        'step_pids=("${service_pid}" "${agent_step_pid}" "${other_service_pid}")\n'
        'export FAKE_SCANCEL_PIDS="${agent_step_pid} ${other_service_pid}"',
        tail,
        run_dir,
        bin_dir,
    )
    assert result.returncode == 0, result.stderr
    assert "REACHED_END" in result.stdout, result.stdout
    assert "OTHER_SERVICE_STOPPED" in result.stdout, result.stdout


def test_an_agent_step_that_outlives_its_term_is_force_stopped_after_the_grace(tmp_path: pathlib.Path) -> None:
    """A plain `scancel --signal=TERM` is never followed by a KillWait SIGKILL the way a real job cancellation is, so
    an agent step whose tasks ignore the TERM would leave the branch's bare `wait` hanging -- with the job holding
    every node."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path / "scancel.log"
    scancel_stub(bin_dir, log)
    tail = (
        'if kill -0 "${task_pid}" 2>/dev/null; then echo TASK_STILL_ALIVE; else echo TASK_STOPPED; fi\n'
        'echo "agent_status=${agent_status}"\n'
        "echo REACHED_END"
    )
    result = run(
        "( sleep 0.2; exit 7 ) & service_pid=$!\n"
        "( trap '' TERM; exec sleep 30 ) >/dev/null 2>&1 & task_pid=$!\n"
        '( trap "kill -KILL ${task_pid}; exit 143" TERM; while :; do sleep 0.2; done ) & agent_step_pid=$!\n'
        'step_pids=("${service_pid}" "${agent_step_pid}")\n'
        'export FAKE_SCANCEL_PIDS="${task_pid}"\n'
        "sleep() { command sleep 0.02; }",  # the grace counts one-second sleeps
        tail,
        run_dir,
        bin_dir,
    )
    assert result.returncode == 0, result.stderr
    assert "REACHED_END" in result.stdout, result.stdout
    assert "TASK_STOPPED" in result.stdout, result.stdout
    assert "agent_status=1" in result.stdout, result.stdout
    assert "still running" in result.stderr, result.stderr


def test_the_agent_finishing_first_leaves_the_surviving_service_step_alone(tmp_path: pathlib.Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tail = (
        'if kill -0 "${service_pid}" 2>/dev/null; then echo SERVICE_STILL_ALIVE; else echo SERVICE_STOPPED; fi\n'
        'echo "agent_status=${agent_status}"\n'
        'echo "service_pid=${service_pid}"\n'
        "echo REACHED_END"
    )
    result = run(
        # The service stand-in survives the block (that is what this test checks).
        "sleep 30 >/dev/null 2>&1 & service_pid=$!\n( sleep 0.2; exit 3 ) & agent_step_pid=$!",
        tail,
        run_dir,
    )
    try:
        assert result.returncode == 0, result.stderr
        assert "REACHED_END" in result.stdout, result.stdout
        # The else branch (agent finished, not a service) must not touch the still-running service step.
        assert "SERVICE_STILL_ALIVE" in result.stdout, result.stdout
        assert "agent_status=3" in result.stdout, result.stdout
        assert (run_dir / "MERGE_FAILED").exists(), "the marker was not written before the steps ran"
    finally:
        # This test's own untouched stand-in for the surviving service step; nothing in the lifted block manages it, so
        # the test reaps it itself instead of leaking a 30s sleep per run.
        match = re.search(r"service_pid=(\d+)", result.stdout)
        if match:
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(match.group(1)), signal.SIGKILL)
