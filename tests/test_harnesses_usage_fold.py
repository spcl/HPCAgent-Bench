# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""C6-live: ``harnesses.accumulate_usage_tokens`` is the LIVE ``AGENT_MAX_TOKENS``
enforcement path for the non-claude harnesses (mini-SWE, the native runners)."""

import json
from types import ModuleType

import pydantic
import pytest

from tests.fresh_module import fresh


@pytest.fixture(name="harnesses")
def harnesses_fixture() -> ModuleType:
    return fresh("harnesses")


# accumulate_usage_tokens: the running total over usage.jsonl lines


def line(record: dict) -> str:
    return json.dumps(record)


def test_accumulate_usage_tokens_keys_calls_by_position_not_by_content(harnesses: ModuleType) -> None:
    """A claude transcript's turns share a ``message.id`` and the driver dedupes on it
    (``token_fold.accumulate_total_tokens``); usage.jsonl has no such id -- ONE LINE IS ONE CALL."""
    total_by_call: dict[str, int] = {}
    duplicate = line({"input": 500, "output": 10})
    assert harnesses.accumulate_usage_tokens([duplicate, duplicate], total_by_call) == 2 * 510
    assert len(total_by_call) == 2, "two lines are two calls, keyed by position, not deduplicated"


def test_accumulate_usage_tokens_running_total_survives_across_polls(harnesses: ModuleType) -> None:
    """The watcher polls ``usage.jsonl`` repeatedly as it grows (driver_launch.watch_token_budget), handing this fold
    only the NEW lines each time but the SAME ``total_by_call`` dict."""
    lines = [line({"input": 100, "output": 20}), line({"input": 200, "cached_input": 50, "output": 30})]
    assert harnesses.accumulate_usage_tokens(lines, {}) == 120 + 280
    total_by_call: dict[str, int] = {}
    first_total = harnesses.accumulate_usage_tokens([line({"input": 1000, "output": 100})], total_by_call)
    assert first_total == 1100
    second_total = harnesses.accumulate_usage_tokens(
        [line({"input": 2000, "cached_input": 500, "output": 300})], total_by_call
    )
    assert second_total == 1100 + 2800


def test_a_line_without_counts_is_no_call(harnesses: ModuleType) -> None:
    """Blank lines and a resume marker carry no tokens: they are not recorded as zero-cost calls."""
    total_by_call: dict[str, int] = {}
    lines = ["\n", line({"driver_resume": 2}) + "\n", line({"input": 400, "output": 40}) + "\n"]
    assert harnesses.accumulate_usage_tokens(lines, total_by_call) == 440
    assert len(total_by_call) == 1


@pytest.mark.parametrize(
    "malformed",
    [
        "not json at all",
        '{"input": 100, "outpu',
        "[1, 2, 3]",
        '{"model": "qwen38"}',
        '{"input": "lots", "output": 7}',
        '{"input": true, "output": 7}',
    ],
)
def test_a_malformed_complete_line_raises(harnesses: ModuleType, malformed: str) -> None:
    with pytest.raises(pydantic.ValidationError):
        harnesses.accumulate_usage_tokens([malformed + "\n", line({"input": 1, "output": 1}) + "\n"], {})
