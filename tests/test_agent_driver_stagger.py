# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent start stagger: agents must not all initialize their MCP servers at once. With every agent submitted to
the pool at the same instant, most come up with mcp_servers status "failed", and an agent without its MCP server
has no submit tool at all."""

import types

import pytest
from hpcagent_agent.driver import driver_env, driver_prompt

from hpcagent_bench import config
from tests.conftest import RunFileWriter
from tests.fresh_module import fresh


def load_driver(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    return fresh("agent_driver")


def test_the_stagger_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped default (config.yaml, which a run without the key falls back to) spreads the first wave, and the
    driver's own default is that one value."""
    shipped = config.default_value("agent.start_stagger_s")
    assert isinstance(shipped, (int, float)) and shipped > 0, "agents would all start their MCP servers at once"
    assert shipped == driver_env.DEFAULT_START_STAGGER_S


def test_only_the_first_wave_waits_its_slot_after_the_driver_start(
    monkeypatch: pytest.MonkeyPatch, run_config: RunFileWriter
) -> None:
    """Worker 3 of a driver that started 5 s ago sleeps the 25 s left of its 30 s slot; an episode a worker picks up
    after the stagger window starts at once."""
    run_config({"agent.start_stagger_s": 10, "agent.start_stagger_max_s": 600})
    driver = load_driver(monkeypatch)
    slept: list[float] = []
    monkeypatch.setattr(driver_prompt.JOB_CANCELLED, "wait", slept.append)
    monkeypatch.setattr(driver.time, "time", lambda: 1000.0)
    driver_prompt.stagger_start(3, {driver_env.DRIVER_STARTED_ENV: "995"})
    driver_prompt.stagger_start(70, {driver_env.DRIVER_STARTED_ENV: "0"})
    assert slept == [25.0, 0.0]
