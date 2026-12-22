# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One context policy for every harness: no episode may die on the window."""

import math
from types import ModuleType

import pytest
from hpcagent_agent import run_config as agent_run_config
from hpcagent_agent.driver import driver_launch

from hpcagent_bench.cluster import env_spec
from tests.conftest import RunFileWriter
from tests.env_render import BASES
from tests.fresh_module import fresh

#: (served window, reply cap) -> (L, R, T): the reply cap is the same at every window.
POLICY = {
    (262144, 32768): (262144, 32768, 197919),
    (262144, 16384): (262144, 16384, 214303),
    (131072, 32768): (131072, 32768, 82575),
    (1048576, 32768): (262144, 32768, 197919),
}


@pytest.fixture(name="driver", scope="module")
def driver_fixture() -> ModuleType:
    return fresh("agent_driver")


@pytest.fixture(name="harnesses", scope="module")
def harnesses_fixture() -> ModuleType:
    return fresh("harnesses")


def launched(run_config: RunFileWriter, keys: dict[str, object]) -> dict[str, str]:
    """The environment of a process whose run file holds config ``keys``."""
    return {agent_run_config.RUN_ENV: str(run_config(keys))}


def env_values(run_config: RunFileWriter, path: str) -> dict[str, str]:
    """The environment of a job of base ``path``: its run file holds the config the base renders to."""
    return launched(run_config, env_spec.config_of(path))


def claude_policy(driver: ModuleType, environment: dict[str, str]) -> tuple[int, int, int]:
    """L, R and the trigger claude-code compacts at, from the variables claude is given: 2.1.197 compacts at
    floor((window - min(R, 20000)) * pct / 100)."""
    claude = driver_launch.claude_context_env(environment)
    limit, reply = int(claude["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]), int(claude["CLAUDE_CODE_MAX_OUTPUT_TOKENS"])
    effective = int(claude["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]) - min(reply, 20000)
    return limit, reply, math.floor(effective * float(claude["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"]) / 100)


@pytest.mark.parametrize(("served", "configured"), sorted(POLICY))
def test_the_policy_leaves_the_reply_and_one_turn_under_the_capped_window(
    harnesses: ModuleType, run_config: RunFileWriter, served: int, configured: int
) -> None:
    environment = launched(
        run_config, {"inference.context_length": served, "agent.claude.max_output_tokens": configured}
    )
    assert tuple(harnesses.context_policy(environment)) == POLICY[served, configured]


@pytest.mark.parametrize("path", BASES)
def test_every_setup_gives_every_harness_claudes_window_reply_and_trigger(
    driver: ModuleType, harnesses: ModuleType, run_config: RunFileWriter, path: str
) -> None:
    """The window is read from the same keys; claude's percentage is truncated to 4 decimals, so its trigger may land
    a token or two before the runners', never after."""
    environment = env_values(run_config, path)
    policy = harnesses.context_policy(environment)
    limit, reply, trigger = claude_policy(driver, environment)
    assert (policy.limit, policy.reply) == (limit, reply)
    assert policy.trigger - 2 <= trigger <= policy.trigger
    # One reply cap for vLLM and SGLang alike, whatever window the model is served at: `common` sets it, so a model
    # never answers at another length than another because of its server.
    assert policy.reply == (2048 if path.startswith("smoke-protocol:") else 32768)


def test_the_smallest_window_any_source_names_wins(harnesses: ModuleType, run_config: RunFileWriter) -> None:
    environment = launched(
        run_config,
        {
            "inference.context_length": 262144,
            "inference.extra_args": "--dtype auto --max-model-len=131072 --context-length 262144",
        },
    )
    assert harnesses.served_context(environment) == 131072


def test_a_setup_naming_no_window_gets_the_policy_cap(harnesses: ModuleType, run_config: RunFileWriter) -> None:
    assert harnesses.context_policy(launched(run_config, {})) == (262144, 32768, 197919)
