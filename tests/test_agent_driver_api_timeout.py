# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""agent_driver.py: a client-side request timeout (which the CLI closes as ``success`` with ``is_error``) is recorded
as a fault and relaunched under ``AGENT_CRASH_ATTEMPTS``."""

import json
import pathlib
from types import ModuleType

import pytest
from hpcagent_agent.driver import driver_launch, driver_prompt, driver_records

from tests.fresh_module import fresh

#: The closing event of a timed-out agent, verbatim in shape from a real claude.log.
TIMED_OUT = (
    '{"type":"result","subtype":"success","is_error":true,"num_turns":52,'
    '"duration_ms":8922712,"duration_api_ms":8138067,"result":"API Error: The operation timed out."}\n'
)
FINISHED = '{"type":"result","subtype":"success","is_error":false,"num_turns":12,"result":"submitted"}\n'


@pytest.fixture(name="driver")
def driver_fixture() -> ModuleType:
    return fresh("agent_driver")


def transcript(tmp_path: pathlib.Path, closing: str) -> pathlib.Path:
    log = tmp_path / "claude.log"
    log.write_text(
        '{"type":"assistant","message":{"id":"a","usage":{"output_tokens":5}}}\n' + closing, encoding="utf-8"
    )
    return log


def test_a_timed_out_request_is_not_a_success(driver: ModuleType, tmp_path: pathlib.Path) -> None:
    log = transcript(tmp_path, TIMED_OUT)
    closing = driver_launch.transcript_closing(log)
    assert closing.api_timeout is True
    # ...and the subtype the CLI reports is exactly the one that made this invisible
    assert (closing.subtype, closing.turns) == ("success", 52)


@pytest.mark.parametrize(
    ("returncode", "crashed"),
    [
        pytest.param(0, True, id="rc_0"),
        pytest.param(1, True, id="rc_1"),
        pytest.param(124, False, id="timeout"),
        pytest.param(125, False, id="token_budget"),
        pytest.param(126, False, id="context"),
    ],
)
def test_a_timed_out_request_is_relaunched_as_a_crash_unless_the_driver_killed_it(
    driver: ModuleType, tmp_path: pathlib.Path, returncode: int, crashed: bool
) -> None:
    """Both CLI exits 0 and 1 count as a crash, because the CLI's is not dependable: the sibling context death ships
    rc=0."""
    assert (
        driver_launch.closing_crashed(returncode, driver_launch.transcript_closing(transcript(tmp_path, TIMED_OUT)))
        is crashed
    )


@pytest.mark.parametrize(
    "closing",
    [
        FINISHED,
        '{"type":"result","subtype":"error_max_turns","is_error":true,"num_turns":40}\n',
        '{"type":"result","subtype":"success","num_turns":9,"result":"the operation timed out, so I retried it"}\n',
        "",
    ],
)
def test_every_other_ending_is_left_alone(driver: ModuleType, tmp_path: pathlib.Path, closing: str) -> None:
    """A finished run, the turn cap, and an agent that merely WROTE about a timeout."""
    assert driver_launch.transcript_closing(transcript(tmp_path, closing)).api_timeout is False
    assert driver_launch.transcript_closing(tmp_path / "absent.log").api_timeout is False
    if closing == FINISHED:
        assert (
            driver_launch.closing_crashed(0, driver_launch.transcript_closing(transcript(tmp_path, FINISHED))) is False
        )


def closing_event(text: str) -> str:
    """A closing event of an errored run whose result text is ``text``, as the CLI writes it."""
    return f'{{"type":"result","subtype":"success","is_error":true,"num_turns":20,"result":"{text}"}}\n'


@pytest.mark.parametrize(
    "text",
    [
        "API Error: Response stalled mid-stream. The response above may be incomplete.",
        "API Error: Connection closed mid-response. The response above may be incomplete.",
        "API Error: The response stopped arriving. The response above may be incomplete.",
        "API Error: 503 Service Unavailable",
        "API Error: 429 Too many requests",
    ],
)
def test_a_stalled_or_dropped_stream_is_a_transport_fault_relaunched_like_a_timeout(
    driver: ModuleType, tmp_path: pathlib.Path, text: str
) -> None:
    """21 v0.2 episodes ended on these as rc=1 agent faults against vLLM: nothing was decided, the stream died."""
    closing = driver_launch.transcript_closing(transcript(tmp_path, closing_event(text)))
    assert closing.api_timeout is True
    assert driver_launch.closing_crashed(1, closing) is True
    assert driver_prompt.closing_returncode(1, closing) == driver_records.RC_API_TIMEOUT


def cli_end(text: str, named: str, status: int | None) -> str:
    """The two events with which the CLI closes a run it gave up on: the error that stands for the reply, of class
    ``named``, and the result with the HTTP ``status``."""
    reply = {"id": "b", "model": "<synthetic>", "content": [{"type": "text", "text": text}]}
    error = {"type": "assistant", "message": reply, "error": named, "is_api_error_message": True}
    ended = {"type": "result", "subtype": "success", "is_error": True, "num_turns": 20, "result": text}
    return "\n".join(map(json.dumps, (error, ended | {"api_error_status": status}))) + "\n"


#: How the CLI (2.1.303) ends on a service that failed, by the text it prints, its class of the error and the HTTP
#: status: the source of the pinned binary builds each of them.
SERVICE_ENDS = [
    (
        "API Error: Connection refused — a firewall or proxy may be blocking it (ConnectionRefused)",
        "server_error",
        None,
    ),
    ("API Error: Connection dropped (ECONNRESET)", "server_error", None),
    ("API Error: Can't reach the API server — check your internet or DNS (ENOTFOUND)", "server_error", None),
    ("API Error: No internet route — check your connection or VPN (EHOSTUNREACH)", "server_error", None),
    ("API Error: Unable to connect to API (ERR_HTTP2_STREAM_ERROR)", "server_error", None),
    ("API Error: Unable to connect to API. Check your internet connection", "server_error", None),
    ("API Error: Connection to the API was lost (EPIPE). This is usually temporary — try again.", "server_error", None),
    ("Request timed out", "server_error", None),
    ("API Error: No response from API (waited 10m)", "server_error", None),
    ("API Error: Repeated 529 Overloaded errors. The API is at capacity", "server_error", 529),
    ("API Error: 503 Service Unavailable. This is a server-side issue, usually temporary", "server_error", 503),
    ("API Error: Connection lost before a response was produced. Try again.", "server_error", None),
    ("API Error: Connection lost mid-response. The response above may be incomplete.", "server_error", None),
    ("API Error: Server error mid-response. The response above may be incomplete.", "server_error", None),
    ("API Error: The response stalled before a response was produced. Try again.", "server_error", None),
    ("API Error: The response stopped arriving. The response above may be incomplete.", "server_error", None),
    ("API Error: Part of the response never arrived and no response was produced. Try again.", "server_error", None),
    ("API Error: The response stream was malformed and no response was produced. Try again.", "server_error", None),
    ("API Error: Request rejected (429) · too many requests", "rate_limit", 429),
    ("Failed to authenticate. API Error: 401 unknown key", "authentication_failed", 401),
    ("Failed to authenticate. API Error: 403 no access", "authentication_failed", 403),
    ("API Error: 402 insufficient credit", "unknown", 402),
    ("Credit balance is too low", "billing_error", 400),
]


# Reproducer (never remove): the pinned CLI rewrites a lost connection before it prints it, and none of its texts was known.
# A dead server or proxy counted as the agent's own failure: no resume, no other key, not owed
# (service_faults.service_fault)
@pytest.mark.parametrize("known_by", ["fields", "text"])
@pytest.mark.parametrize(("text", "named", "status"), SERVICE_ENDS)
def test_an_end_the_service_caused_is_infrastructure(
    tmp_path: pathlib.Path, text: str, named: str, status: int | None, known_by: str
) -> None:
    """The CLI's fields name the fault whatever it prints. Its text does in the transcript of a CLI without them."""
    lines = cli_end("", named, status) if known_by == "fields" else closing_event(text)
    closing = driver_launch.transcript_closing(transcript(tmp_path, lines))
    assert closing.api_timeout or closing.refused
    assert (closing.throttled, closing.refused) == (status == 429, status in (400, 401, 402, 403))
    assert driver_records.attempt_cause(1, closing) is driver_records.AttemptCause.INFRA


@pytest.mark.parametrize(
    ("text", "named", "status"),
    [
        pytest.param("Prompt is too long", "invalid_request", 400, id="full_context"),
        pytest.param(
            'API Error: 400 messages.3: invalid content "connection error: rate limit"',
            "invalid_request",
            400,
            id="quoted",
        ),
        pytest.param("API Error: 400 bad request", "unknown", 400, id="other_400"),
        pytest.param("Request too large (max 32MB)", "invalid_request", 413, id="too_large"),
        pytest.param(
            "API Error: Claude's response exceeded the 32768 output token maximum.", "max_output_tokens", None, id="cap"
        ),
        pytest.param("API Error: something else", "unknown", None, id="unnamed"),
    ],
)
def test_an_error_of_the_agents_own_session_stays_the_agents(
    tmp_path: pathlib.Path, text: str, named: str, status: int | None
) -> None:
    closing = driver_launch.transcript_closing(transcript(tmp_path, cli_end(text, named, status)))
    assert (closing.api_timeout, closing.throttled, closing.refused) == (False, False, False)
    assert driver_records.attempt_cause(1, closing) is driver_records.AttemptCause.AGENT


def test_a_fault_the_cli_recovered_from_is_not_how_the_run_ended(tmp_path: pathlib.Path) -> None:
    """An error of an earlier leg, or before a later reply, says nothing about the closing."""
    earlier = cli_end("API Error: 503 overloaded", "server_error", 503)
    init = '{"type":"system","subtype":"init","session_id":"s"}\n'
    turn = '{"type":"assistant","message":{"id":"c","content":[{"type":"text","text":"done"}]}}\n'
    failed = '{"type":"result","subtype":"error_max_turns","is_error":true,"num_turns":40}\n'
    for later in (init + failed, init + turn + failed, init + turn + FINISHED):
        closing = driver_launch.transcript_closing(transcript(tmp_path, earlier + later))
        assert (closing.api_timeout, closing.refused) == (False, False)
        assert driver_records.attempt_cause(0, closing) is driver_records.AttemptCause.AGENT


def test_the_output_cap_is_the_agents_own_end_and_still_named(driver: ModuleType, tmp_path: pathlib.Path) -> None:
    """A reply cut at the reply cap is the model's own output: the CLI's end on it is the agent's, never resumed
    (docs/matched_limits.md, "Cause of an attempt")."""
    text = (
        "API Error: Claude's response exceeded the 32768 output token maximum. To configure this behavior, set the "
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable."
    )
    closing = driver_launch.transcript_closing(transcript(tmp_path, closing_event(text)))
    assert (closing.output_cap, closing.api_timeout) == (True, False)
    assert driver_launch.closing_crashed(1, closing) is False
    assert driver_records.attempt_cause(1, closing) is driver_records.AttemptCause.AGENT
    assert driver_prompt.closing_returncode(1, closing) == driver_records.RC_OUTPUT_CAP


def test_a_malformed_tool_call_is_a_model_error_and_not_relaunched(driver: ModuleType, tmp_path: pathlib.Path) -> None:
    closing = driver_launch.transcript_closing(
        transcript(tmp_path, closing_event("API Error: 400 Expecting ',' delimiter: line 1 column 2488 (char 2487)"))
    )
    assert (closing.model_error, closing.api_timeout) == (True, False)
    assert driver_launch.closing_crashed(1, closing) is False
    assert driver_prompt.closing_returncode(1, closing) == driver_records.RC_MODEL_ERROR
