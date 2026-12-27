# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""agent_driver.py's budget regimes (wall clock, total tokens, or neither): the token watcher keeps the last usage
per ``message.id`` and counts TOTAL consumed tokens."""

import json
import pathlib
import subprocess
import sys
import time
import types
from types import ModuleType

import pytest
from hpcagent_agent.driver import agent_driver, driver_launch, driver_prompt, driver_records, driver_sandbox, token_fold

from tests.conftest import RunFileWriter
from tests.fresh_module import fresh
from tests.problem_facts import problem as problem_line


@pytest.fixture(name="driver")
def driver_fixture() -> ModuleType:
    return fresh("agent_driver")


def final_result(log: pathlib.Path) -> tuple[str, int]:
    closing = driver_launch.transcript_closing(log)
    return closing.subtype, closing.turns


def usage(input_tokens: int = 0, cache_creation: int = 0, cache_read: int = 0, output_tokens: int = 0) -> dict:
    """A ``message.usage`` block with all four consumed-token fields the CLI reports."""
    return {
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "output_tokens": output_tokens,
    }


def assistant_line(message_id: str, usage_block: dict, block: str = "text") -> str:
    """One ``assistant`` event: a content block plus the WHOLE turn's usage, as the CLI emits it."""
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "id": message_id,
                "role": "assistant",
                "content": [{"type": block}],
                "usage": usage_block,
            },
        }
    )


# the prompt states no budget


def test_the_prompt_states_both_token_limits_and_never_the_clock(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, run_config: RunFileWriter
) -> None:
    """Both token limits are told: scicomp40 agents that guessed their budget quit or shipped placeholders."""
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", "36000")
    run_config({"agent.max_tokens": 100_000_000, "agent.max_output_tokens": 5_000_000})
    problem = problem_line(0, "gemm", "Optimize gemm in c.")
    prompt = driver_prompt.render_prompt(problem, pathlib.Path(driver.__file__).resolve().parents[2], "")
    assert driver_records.budget_text(5_000_000, 100_000_000) in prompt
    assert "You may generate up to 5,000,000 output tokens: your replies and your reasoning." in prompt
    assert "You may use up to 100,000,000 tokens in total" in prompt
    assert "These limits are sized so that a careful optimization fits well within them." in prompt
    for told in ("minute", "hour", "deadline", "36000", "time limit"):
        assert told not in prompt, told


def test_without_token_limits_nothing_is_told(driver: ModuleType) -> None:
    assert driver_records.budget_text(0, 0) == ""


def test_a_run_without_the_search_tool_is_told_it_has_no_internet(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HPCAGENT_BENCH_PACKET_TOOLS", raising=False)
    problem = problem_line(0, "gemm", "Optimize gemm in c.")
    prompt = driver_prompt.render_prompt(problem, pathlib.Path(driver.__file__).resolve().parents[2], "")
    assert driver_prompt.NO_INTERNET.strip() in prompt
    assert "{{" not in prompt, "every slot filled"


# the env-var contract


@pytest.mark.parametrize(("raw", "expected"), [(None, 0.0), ("", 0.0), ("0", 0.0), ("3600", 3600.0), ("junk", 0.0)])
def test_budget_seconds_reads_the_env(
    driver: types.ModuleType, monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: float
) -> None:
    monkeypatch.delenv("AGENT_TIMEOUT_SECONDS", raising=False)
    if raw is not None:
        monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", raw)
    assert driver_records.budget_seconds() == expected


@pytest.mark.parametrize("limit", [0, 10_000_000])
def test_the_token_budgets_are_the_run_files(driver: types.ModuleType, run_config: RunFileWriter, limit: int) -> None:
    run_config({"agent.max_tokens": limit, "agent.max_output_tokens": limit + 1})
    assert (driver_records.budget_tokens(), driver_records.budget_output_tokens()) == (limit, limit + 1)


# token accounting


def delta_line(message_id: str, output_tokens: int) -> str:
    """One streamed ``message_delta`` in the CLI's envelope, naming its message as the CLI does."""
    event = {"type": "message_delta", "usage": {"output_tokens": output_tokens}}
    return json.dumps({"type": "stream_event", "event": event, "api_message_id": message_id})


@pytest.mark.parametrize("on_the_turn", [0, 1, 500], ids=["vllm_sglang", "anthropic_partial", "anthropic_whole"])
def test_the_consumed_fold_counts_each_replys_streamed_output_once(on_the_turn: int) -> None:
    """vLLM and SGLang report ``output_tokens`` 0 on the ``assistant`` event and the reply's output only in its
    ``message_delta``; an endpoint that reports it on the event too is counted once. The delta names no message and
    may arrive polls after its ``message_start``; a request a resume finds open keeps its output in the total."""
    start = {"type": "message_start", "message": {"id": "m1", "usage": usage(input_tokens=1000)}}
    delta = {"type": "message_delta", "usage": {"output_tokens": 500}}
    lines = [
        json.dumps({"type": "stream_event", "event": start}),
        assistant_line("m1", usage(input_tokens=1000, output_tokens=on_the_turn)),
        json.dumps({"type": "stream_event", "event": delta}),
    ]
    assert token_fold.accumulate_total_tokens(lines, {}) == 1500
    polled: dict[str, int] = {}
    assert [token_fold.accumulate_total_tokens([line], polled) for line in lines] == [0, 1000 + on_the_turn, 1500]
    resumed = json.dumps({"type": "system", "subtype": token_fold.RESUME_SUBTYPE})
    assert token_fold.accumulate_total_tokens([resumed], polled) == 1500
    assert (token_fold.lost_total(polled), token_fold.billed_total(polled)) == (1500, 0)


def test_the_output_fold_counts_generated_tokens_only(driver: types.ModuleType) -> None:
    """vLLM fills only the streamed ``message_delta`` (cumulative); the assistant usage repeats per block. Input and
    cache never count."""
    lines = [
        delta_line("m1", 40),
        delta_line("m1", 120),
        assistant_line("m1", usage(input_tokens=9000, cache_read=50000, output_tokens=0)),
        assistant_line("m2", usage(input_tokens=9000, output_tokens=30)),
        assistant_line("m2", usage(input_tokens=9000, output_tokens=30), block="tool_use"),
    ]
    assert token_fold.accumulate_output_tokens(lines, {}) == 150


def test_the_output_fold_carries_an_open_message_across_polls(driver: types.ModuleType) -> None:
    """The live watcher folds one batch per poll: a delta whose ``message_start`` came a poll earlier still counts."""
    start = json.dumps(
        {"type": "stream_event", "event": {"type": "message_start", "message": {"id": "m7", "role": "assistant"}}}
    )
    bare = json.dumps({"type": "stream_event", "event": {"type": "message_delta", "usage": {"output_tokens": 77}}})
    folded: dict[str, int] = {}
    token_fold.accumulate_output_tokens([start], folded)
    assert token_fold.accumulate_output_tokens([bare], folded) == 77


def test_a_runner_usage_file_counts_output_and_reasoning(driver: types.ModuleType) -> None:
    lines = [json.dumps({"input": 5000, "cached_input": 4000, "output": 300, "reasoning": 700})]
    assert driver.harnesses.accumulate_usage_output_tokens(lines, {}) == 1000


def test_an_exceeded_output_budget_is_the_token_budget_end(
    driver: types.ModuleType, run_config: RunFileWriter, tmp_path: pathlib.Path
) -> None:
    run_config({"agent.max_output_tokens": 100})
    state = {"tokens": 0, "exceeded": False, "submitted": False, "output_tokens": 101, "output_exceeded": True}
    with (tmp_path / "log").open("w") as log:
        rc = driver_prompt.watched_returncode(0, state, tmp_path / "marker", log, 0, 0)
    assert rc == driver_records.RC_TOKEN_BUDGET
    assert "AGENT_MAX_OUTPUT_TOKENS=100" in (tmp_path / "log").read_text()


def test_turns_accumulate_and_the_last_usage_per_id_wins(driver: types.ModuleType) -> None:
    seen: dict[str, int] = {}
    first = [assistant_line("msg_1", usage(input_tokens=1000, output_tokens=100))]
    assert token_fold.accumulate_total_tokens(first, seen) == 1100
    # the second event of msg_1 carries the turn's FINAL, larger count
    later = [
        assistant_line("msg_1", usage(input_tokens=1000, output_tokens=250)),
        assistant_line("msg_2", usage(input_tokens=2000, cache_read=500, output_tokens=300)),
    ]
    assert token_fold.accumulate_total_tokens(later, seen) == 1250 + 2800
    turns = {key: value for key, value in seen.items() if not key.startswith(token_fold.TURN_OUTPUT_KEY)}
    assert turns == {"msg_1": 1250, "msg_2": 2800}


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({}, None),
        ({"output_tokens": 7}, 7),
        ({"input_tokens": 10, "output_tokens": 7}, 17),
        ({"input_tokens": "lots", "output_tokens": 7}, 7),
        ({"input_tokens": True, "output_tokens": 7}, 7),
        ({"service_tier": "standard"}, None),
    ],
)
def test_usage_total_treats_missing_and_junk_fields_as_zero(
    driver: types.ModuleType, block: dict[str, int | str], expected: int | None
) -> None:
    """A usage block from an older CLI, or one served without caching, still counts what it has; a block with no
    numeric field at all is None -- a line to ignore, not a turn costing zero."""
    assert token_fold.Usage.model_validate(block).total() == expected


def test_non_assistant_and_malformed_lines_are_skipped(driver: types.ModuleType) -> None:
    """The merged stderr, a half-written tail and the CLI's own non-assistant events."""
    seen: dict[str, int] = {}
    lines = [
        "warning: MCP server hpcagent-bench took 3.2s to become ready",
        "",
        '{"type": "system", "subtype": "init", "session_id": "s1"}',
        '{"type": "assistant", "message": {"id": "msg_x"}}',
        '{"type": "assistant", "message": "not an object"}',
        '{"type": "assistant", "message": {"id": 7, "usage": {"output_tokens": 9}}}',
        '{"type": "assistant", "message": {"id": "msg_y", "usage": {"output_tokens": "lots"}}}',
        '{"type": "assistant", "message": {"id": "msg_1", "usage": {"input_to',
        assistant_line("msg_1", usage(input_tokens=1000, output_tokens=42)),
        '{"type": "result", "subtype": "success"}',
    ]
    assert token_fold.accumulate_total_tokens(lines, seen) == 1042
    assert seen == {"msg_1": 1042, token_fold.TURN_OUTPUT_KEY + "msg_1": 42, token_fold.LEG_REPORTED_KEY: 1}


# tokens.json: the task's totals over every attempt (T1-T2)


def claude_log_content(input_tokens: int, output_tokens: int) -> str:
    """One turn plus its result event -- the shape ``cost_breakdown`` and ``episode_totals`` both read, output on the
    result event only, matching what this endpoint actually reports (token_cost.py)."""
    lines = [
        assistant_line("m1", usage(input_tokens=input_tokens)),
        json.dumps({"type": "result", "usage": {"output_tokens": output_tokens}}),
    ]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("logs", "call", "want"),
    [
        pytest.param(
            {"claude.attempt1.log": (1000, 100), "claude.log": (2000, 200)},
            (2, 0, 2000, 3, "success", "claude.log", 1_700),
            {
                # unchanged: the surviving attempt's own numbers, exactly as before the task-total addition
                "tokens": 2000,
                "effective": 2200.0,
                # new: what the relaunch cost and where the task's final attempt begins
                "attempts": 2,
                "final_attempt_start_ms": 1_700,
                "tokens_effective_crashed": 1100,
                "tokens_billed_crashed": 1000,
            },
            id="relaunched",
        ),
        pytest.param(
            {"claude.log": (500, 50)},
            (0, 0, 500, 1, "success", None, 0),
            {"attempts": 1, "tokens_effective_crashed": 0, "tokens_billed_crashed": 0, "final_attempt_start_ms": 0},
            id="never-relaunched",
        ),
    ],
)
def test_tokens_json_keeps_its_old_keys_and_gains_the_relaunch_record(
    driver: ModuleType,
    tmp_path: pathlib.Path,
    logs: dict[str, tuple[int, int]],
    call: tuple[int, int, int, int, str, str | None, int],
    want: dict[str, int | float],
) -> None:
    """T1-T2/T5: tokens.json carries the final attempt's own numbers under their original names -- they ARE the
    task's cost."""
    for name, (input_tokens, output_tokens) in logs.items():
        (tmp_path / name).write_text(claude_log_content(input_tokens, output_tokens), encoding="utf-8")
    worker, returncode, tokens, turns, subtype, transcript, start_ms = call

    driver_records.write_cost_record(
        tmp_path / "tokens.json",
        {"id": 7, "kernel": "k"},
        worker,
        returncode,
        tokens,
        turns,
        subtype,
        tmp_path / transcript if transcript else None,
        start_ms,
    )

    record = json.loads((tmp_path / "tokens.json").read_text(encoding="utf-8"))
    old_keys = {
        "problem",
        "kernel",
        "worker",
        "returncode",
        "tokens",
        "turns",
        "result",
        "fresh_input",
        "cached_input",
        "output",
        "thinking_estimate",
        "output_source",
        "output_delta_shape",
        "effective",
        "wall_ms",
        "api_ms",
    }
    assert old_keys <= record.keys()
    for gone in ("thinking", "generated", "output_reported"):
        assert gone not in record, "an earlier fold's names are not left beside fold 2's"
    for key, value in want.items():
        assert record[key] == value, key
    assert "relaunch" not in record
    assert "token_fold" not in record
    # gone with the all-attempts sum: nothing adds a wiped attempt to the task's cost
    assert "tokens_effective_all_attempts" not in record


def test_a_killed_agent_records_its_transcript_turns_and_the_drivers_wall_clock(
    driver: ModuleType, tmp_path: pathlib.Path
) -> None:
    """The token cap kills the CLI before its closing result event, the only carrier of num_turns and duration_ms:
    the record counts the transcript's turns and times the attempt by the driver's clock."""
    lines = [assistant_line(f"m{i}", usage(input_tokens=100 * i)) for i in range(1, 4)]
    (tmp_path / "claude.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    start_ms = int(time.time() * 1000) - 60_000

    driver_records.write_cost_record(
        tmp_path / "tokens.json", {"id": 1, "kernel": "k"}, 0, 125, 600, 0, "", tmp_path / "claude.log", start_ms
    )

    record = json.loads((tmp_path / "tokens.json").read_text(encoding="utf-8"))
    assert record["turns"] == 3
    assert 60_000 <= record["wall_ms"] < 600_000
    assert "transcript_turns" not in record


# Reproducer (never remove): an episode whose record could not be written vanished without a word: its run ended well with one
# record less (driver_records.write_cost_record)
def test_a_record_that_cannot_be_written_is_named(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "tokens.json").mkdir()
    problem = {"id": 0, "kernel": "k"}
    driver_records.write_cost_record(
        tmp_path / "tokens.json", problem, 0, 0, 0, 0, "success", episode_id="exp.n0.p0.w0"
    )
    said = capsys.readouterr().err
    assert "exp.n0.p0.w0" in said and "tokens.json" in said


def test_an_unreadable_token_record_names_the_path_and_the_error_and_never_fails_the_run(
    driver: ModuleType, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(log: pathlib.Path) -> dict[str, float | str]:
        raise KeyError("usage")

    monkeypatch.setattr(driver_records.token_cost, "episode_cost", broken)
    log = tmp_path / "claude.log"
    assert driver_records.cost_breakdown(log) == {}
    (line,) = capsys.readouterr().err.splitlines()
    assert str(log) in line
    assert "KeyError('usage')" in line


# the watcher, against a real process

#: A stand-in agent: writes its transcript to stdout the way claude does, then refuses to exit.
FAKE_AGENT = (
    "import json, sys, time\n"
    "for turn in range(int(sys.argv[1])):\n"
    "    for block in ('thinking', 'text'):\n"
    "        sys.stdout.write(json.dumps({'type': 'assistant', 'message': {\n"
    "            'id': 'msg_%d' % turn, 'content': [{'type': block}],\n"
    "            'usage': {'input_tokens': 400, 'cache_creation_input_tokens': 100,\n"
    "                      'cache_read_input_tokens': 200, 'output_tokens': 300}}}) + '\\n')\n"
    "    sys.stdout.flush()\n"
    "    time.sleep(0.05)\n"
    "sys.stdout.write('done\\n')\n"
    "sys.stdout.flush()\n"
    "time.sleep(int(sys.argv[2]))\n"
)


def run_fake_agent(driver: types.ModuleType, tmp_path: pathlib.Path, turns: int, max_tokens: int, linger: int) -> dict:
    log_path = tmp_path / "claude.log"
    state: dict = {"tokens": 0, "exceeded": False}
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", FAKE_AGENT, str(turns), str(linger)], stdout=log, stderr=subprocess.STDOUT
        )
        try:
            driver_launch.watch_token_budget(process, log_path, max_tokens, state)
            state["returncode"] = process.wait(timeout=30)
        finally:
            if process.poll() is None:
                driver_sandbox.terminate(process)
    return state


@pytest.mark.parametrize(
    ("turns", "max_tokens", "linger", "exceeded"),
    # 4 turns x 1000 total tokens (400+100+200+300), each reported twice; a 2500 cap trips on turn 3.
    [pytest.param(4, 2500, 120, True, id="over-budget"), pytest.param(3, 10000000, 0, False, id="under-budget")],
)
def test_watcher_kills_the_process_once_the_budget_is_exceeded(
    driver: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    turns: int,
    max_tokens: int,
    linger: int,
    exceeded: bool,
) -> None:
    stub_token_poll_seconds = 0.05
    for module in (driver_records, driver_launch, agent_driver):
        monkeypatch.setattr(module, "TOKEN_POLL_SECONDS", stub_token_poll_seconds)
    started = time.monotonic()
    state = run_fake_agent(driver, tmp_path, turns=turns, max_tokens=max_tokens, linger=linger)
    assert state["exceeded"] is exceeded
    if exceeded:
        assert state["tokens"] > max_tokens
        assert state["returncode"] != 0
        # the watcher returned because it killed the child, not because the child outlived the test
        assert time.monotonic() - started < 30
    else:
        assert state["returncode"] == 0


def test_the_closing_result_event_gives_the_subtype_and_turn_count(
    driver: types.ModuleType, tmp_path: pathlib.Path
) -> None:
    """The turn cap is the CLI's, not the driver's: it ends the agent with exit 0. Without the closing event's
    num_turns a turn-exhausted run and a finished one look identical."""
    log = tmp_path / "claude.log"
    log.write_text(
        '{"type":"assistant","message":{"id":"a","usage":{"output_tokens":5}}}\n'
        '{"type":"result","subtype":"error_max_turns","num_turns":40,"is_error":true}\n',
        encoding="utf-8",
    )
    assert final_result(log) == ("error_max_turns", 40)


def test_a_killed_agent_wrote_no_result_and_that_is_not_an_error(
    driver: types.ModuleType, tmp_path: pathlib.Path
) -> None:
    """A process the driver terminated never closes its transcript. Reporting runs last, so a missing event must read
    as 'nothing to say' rather than raise and take the problem with it."""
    log = tmp_path / "claude.log"
    log.write_text('{"type":"assistant","message":{"id":"a","usage":{"output_tokens":5}}}\n', encoding="utf-8")
    assert final_result(log) == ("", 0)
    assert final_result(tmp_path / "absent.log") == ("", 0)


def test_only_the_tail_is_read_and_a_partial_first_line_is_skipped(
    driver: types.ModuleType, tmp_path: pathlib.Path
) -> None:
    """The event is the last line of a transcript that runs to megabytes. Seeking to the tail cuts the first line
    mid-JSON, which must be skipped rather than counted as corruption."""
    log = tmp_path / "claude.log"
    filler = '{"type":"assistant","message":{"id":"a","usage":{"output_tokens":1}}}\n' * 8000
    log.write_text(filler + '{"type":"result","subtype":"success","num_turns":7}\n', encoding="utf-8")
    assert log.stat().st_size > driver_records.RESULT_TAIL_BYTES, "fixture must exceed the tail window"
    assert final_result(log) == ("success", 7)

    # The live watcher's reader leaves a partial tail line for the next poll.
    live = tmp_path / "live.log"
    assert driver_records.read_new_lines(live, 0) == (0, [])  # the agent has written nothing yet
    live.write_text('{"a": 1}\n{"b": 2}\n{"c": ', encoding="utf-8")
    offset, lines = driver_records.read_new_lines(live, 0)
    assert lines == ['{"a": 1}\n', '{"b": 2}\n']
    with live.open("a", encoding="utf-8") as handle:
        handle.write("3}\n")
    offset, lines = driver_records.read_new_lines(live, offset)
    assert lines == ['{"c": 3}\n']
    assert driver_records.read_new_lines(live, offset) == (offset, [])


def test_the_last_result_wins_over_an_earlier_one(driver: types.ModuleType, tmp_path: pathlib.Path) -> None:
    """Reading backwards is what makes this the CLOSING event; a transcript that somehow carries two must report the
    one the run actually ended on."""
    log = tmp_path / "claude.log"
    log.write_text(
        '{"type":"result","subtype":"success","num_turns":3}\n'
        '{"type":"result","subtype":"error_max_turns","num_turns":40}\n',
        encoding="utf-8",
    )
    assert final_result(log) == ("error_max_turns", 40)
