# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""agent_driver.py: the watchdog for a stream that dies mid ``tool_use`` and never says so."""

import os
import pathlib
import subprocess
import threading
import time
from types import ModuleType

import pytest
from hpcagent_agent import timeouts
from hpcagent_agent.driver import driver_launch, driver_prompt, driver_records

from tests.fresh_module import fresh


@pytest.fixture(name="driver")
def driver_fixture() -> ModuleType:
    return fresh("agent_driver")


#: A tool_use block opened and never closed, with no closing "result" event: the LIVE shape (stream still silent, client
#: has not given up).
OPEN_TOOL_USE_TAIL = (
    '{"type":"stream_event","event":{"type":"content_block_start","index":1,'
    '"content_block":{"type":"text"}}}\n'
    '{"type":"stream_event","event":{"type":"content_block_stop","index":1}}\n'
    '{"type":"stream_event","event":{"type":"content_block_start","index":2,'
    '"content_block":{"type":"tool_use","id":"call_1","name":"Bash","input":{}}}}\n'
)

#: The same text block, but the tool_use closed too -- an ordinary finished turn, log just idle between turns (e.g. the
#: agent is thinking about its next message).
CLOSED_TOOL_USE_TAIL = OPEN_TOOL_USE_TAIL + '{"type":"stream_event","event":{"type":"content_block_stop","index":2}}\n'


def age_log(tmp_path: pathlib.Path, text: str, age_s: float) -> pathlib.Path:
    """A claude.log holding ``text``, its mtime backdated by ``age_s`` seconds."""
    log = tmp_path / "claude.log"
    log.write_text(text, encoding="utf-8")
    backdated = time.time() - age_s
    os.utime(log, (backdated, backdated))
    return log


@pytest.mark.parametrize(
    ("tail", "age_s", "expected_age"),
    [
        pytest.param(None, 0, None, id="missing-log"),
        # Silence between turns is ordinary; only silence INSIDE an open tool_use block is the bug.
        pytest.param(CLOSED_TOOL_USE_TAIL, 9999, None, id="idle-log-with-every-block-closed"),
        # Wall-clock slop from the test's own runtime, not the file: never more than a few seconds off.
        pytest.param(OPEN_TOOL_USE_TAIL, 120, (115, 135), id="open-tool-use-reports-its-own-age"),
    ],
)
def test_a_missing_log_has_nothing_to_report_stale(
    driver: ModuleType, tmp_path: pathlib.Path, tail: str | None, age_s: int, expected_age: tuple[int, int] | None
) -> None:
    log = tmp_path / "absent.log" if tail is None else age_log(tmp_path, tail, age_s=age_s)
    stalled_for = driver_launch.open_tool_use_stall_seconds(log)
    if expected_age is None:
        assert stalled_for is None
        return
    assert stalled_for is not None
    assert expected_age[0] <= stalled_for <= expected_age[1], stalled_for


def test_threshold_reads_the_setups_own_derived_idle_timeout(driver: ModuleType) -> None:
    """The watchdog must not invent a second number the setup's stream_idle_timeout.py can drift from."""
    assert driver_launch.dead_stream_threshold_seconds({"CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS": "60000"}) == 60.0


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS": ""},
        {"CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS": "not-a-number"},
    ],
)
def test_a_missing_or_garbage_env_value_falls_back_to_the_clis_own_ceiling(
    driver: ModuleType, raw: dict[str, str]
) -> None:
    ceiling_s = driver_launch.stream_idle_timeout.CEILING_MS / 1000.0
    assert driver_launch.dead_stream_threshold_seconds(raw) == ceiling_s


def test_a_stream_stale_past_the_threshold_is_killed(driver: ModuleType, tmp_path: pathlib.Path) -> None:
    """The exact production shape: open tool_use, already stale on the watchdog's first poll."""
    log = age_log(tmp_path, OPEN_TOOL_USE_TAIL, age_s=999)
    process = subprocess.Popen(["sleep", "300"])
    state: driver_launch.AgentState = {"tokens": 0, "exceeded": False, "submitted": False}
    try:
        driver_launch.watch_dead_stream(process, log, threshold_s=2.0, state=state)
        assert state.get("dead_stream") is True
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_a_process_that_finishes_on_its_own_is_left_alone(driver: ModuleType, tmp_path: pathlib.Path) -> None:
    """A dead-looking tail is irrelevant once the agent has already exited by itself."""
    log = age_log(tmp_path, OPEN_TOOL_USE_TAIL, age_s=999)
    process = subprocess.Popen(["sleep", "0.2"])
    state: driver_launch.AgentState = {"tokens": 0, "exceeded": False, "submitted": False}
    process.wait()
    driver_launch.watch_dead_stream(process, log, threshold_s=2.0, state=state)
    assert state.get("dead_stream") is None


# Reproducer: 59 of 60 agents had ended, the last one hung in a tool call, and the launch script failed the healthy run.
def test_an_agent_that_writes_nothing_is_stopped_and_relaunched_like_a_crash(tmp_path: pathlib.Path) -> None:
    log = age_log(tmp_path, CLOSED_TOOL_USE_TAIL, age_s=999)
    process = subprocess.Popen(["sleep", "300"])
    state: driver_launch.AgentState = {"tokens": 0, "exceeded": False, "submitted": False}
    started = time.monotonic()
    try:
        driver_launch.watch_silence(process, [log, tmp_path / "usage.jsonl"], limit_s=2.0, state=state)
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert time.monotonic() - started >= 2.0, "the silence counts from the launch, not from a resumed session's old log"
    with (tmp_path / "driver.log").open("w") as notes:
        rc = driver_prompt.watched_returncode(-15, state, tmp_path / "marker", notes, 0, 0)
    assert driver_launch.closing_crashed(rc, driver_launch.transcript_closing(log))
    assert rc == driver_records.RC_API_TIMEOUT


def test_an_agent_that_writes_to_any_of_its_records_is_not_silent(tmp_path: pathlib.Path) -> None:
    log, usage = age_log(tmp_path, CLOSED_TOOL_USE_TAIL, age_s=999), tmp_path / "usage.jsonl"
    process = subprocess.Popen(["sleep", "300"])
    state: driver_launch.AgentState = {"tokens": 0, "exceeded": False, "submitted": False}
    watcher = threading.Thread(target=driver_launch.watch_silence, args=(process, [log, usage], 3.0, state))
    watcher.start()
    try:
        for unused_beat in range(12):
            usage.touch()
            time.sleep(0.5)
        assert process.poll() is None
    finally:
        process.kill()
        watcher.join()
    assert "silent" not in state


def test_an_agent_may_be_silent_for_as_long_as_its_longest_judge_call() -> None:
    environ = {timeouts.UPSTREAM_TIMEOUT_ENV: "20000"}
    assert timeouts.silence_limit(environ) > timeouts.mcp_call_timeout(environ) > 20000
    assert timeouts.silence_limit({timeouts.UPSTREAM_TIMEOUT_ENV: "60"}) == timeouts.DEFAULT_STALL_ABORT_S
