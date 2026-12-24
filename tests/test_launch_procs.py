# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch.procs with real child processes and a fake scancel on PATH: first exit wins, 128+N, bounded stop."""

import os
import pathlib
import signal
import stat
import threading
import time
from collections.abc import Iterator

import pytest

from hpcagent_bench.launch import procs

ENV = {"PATH": "/usr/bin:/bin"}


@pytest.fixture
def scancel_log(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A fake ``scancel`` that logs its arguments and TERMs the pids listed in ``$FAKE_SCANCEL_PIDS`` for the id."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "scancel.log"
    script = bin_dir / "scancel"
    script.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >>"{log}"\n'
        'pids="$(tr " " "\\n" <<<"${FAKE_SCANCEL_PIDS:-}" | sed -n "s/^${2}=//p")"\n'
        "[[ -z $pids ]] || kill -TERM $pids\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("FAKE_SCANCEL_PIDS", "")
    log.touch()
    return log


def route(monkeypatch: pytest.MonkeyPatch, step_pids: dict[str, int]) -> None:
    """Make the fake scancel TERM ``pid`` when it signals step ``id``."""
    monkeypatch.setenv("FAKE_SCANCEL_PIDS", " ".join(f"{step}={pid}" for step, pid in step_pids.items()))


@pytest.fixture
def supervisor() -> Iterator[procs.Supervisor]:
    sup = procs.Supervisor(interval_s=0.05)
    yield sup
    sup.close()


def test_first_exit_wins_and_a_signal_death_reports_128_plus_n(supervisor: procs.Supervisor) -> None:
    supervisor.start("inference", ["sleep", "30"], ENV)
    supervisor.start("judge", ["sh", "-c", "exit 3"], ENV)
    assert supervisor.wait_any() == procs.First("judge", 3)
    supervisor.start("agent", ["sh", "-c", "kill -TERM $$"], ENV)
    assert supervisor.wait_any() == procs.First("agent", 143)
    # The saved status stays readable after the child was reaped (bash `wait <pid>`).
    assert supervisor.status("judge") == 3
    assert supervisor.running("inference")


def test_a_non_critical_child_never_ends_the_wait_but_a_critical_watch_does(supervisor: procs.Supervisor) -> None:
    supervisor.start("kv", ["true"], ENV, critical=False)
    supervisor.start("agent", ["sleep", "30"], ENV)
    supervisor.watch("stall", lambda cancel: not cancel.wait(0.2), critical=True)
    assert supervisor.wait_any() == procs.First("stall", None)


def test_term_to_the_batch_process_returns_into_the_teardown(supervisor: procs.Supervisor) -> None:
    supervisor.start("agent", ["sleep", "30"], ENV)
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    supervisor.install_signal_handlers()
    try:
        threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM)).start()
        assert supervisor.wait_any() == procs.First("SIGTERM", None)
    finally:
        for signum, handler in old.items():
            signal.signal(signum, handler)
    assert supervisor.running("agent")


def test_bounded_stop_through_scancel(
    supervisor: procs.Supervisor, scancel_log: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = supervisor.start("agent", ["sleep", "30"], ENV)
    route(monkeypatch, {"7.1": agent.pid})
    start = time.monotonic()
    assert supervisor.stop("agent", ["7.1"], grace_s=20) == 143
    assert time.monotonic() - start < 10
    assert scancel_log.read_text() == "--signal=TERM 7.1\n"


def test_bounded_stop_escalates_to_the_srun_frontend(
    supervisor: procs.Supervisor, scancel_log: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # scancel reaches no task here: after the grace the frontend itself is terminated.
    supervisor.start("judge", ["sleep", "30"], ENV)
    assert supervisor.stop("judge", ["7.2"], grace_s=0.3) == 143
    assert "still running 0.3s after TERM" in capsys.readouterr().err


def test_wait_until_tells_ready_dead_and_timeout() -> None:
    assert procs.wait_until(lambda: True, 1, 0.01, lambda: True) == procs.Ready.READY
    assert procs.wait_until(lambda: False, 1, 0.01, lambda: False) == procs.Ready.DEAD
    assert procs.wait_until(lambda: False, 0.05, 0.01, lambda: True) == procs.Ready.TIMEOUT
