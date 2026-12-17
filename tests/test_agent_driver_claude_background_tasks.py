# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""claude runs with its background tasks off, because --print cannot keep the promise they make. claude-code 2.1.197
gives Bash a ``run_in_background`` parameter and tells the model "you'll be notified when it completes"."""

import pathlib
from types import ModuleType, SimpleNamespace

import pytest
from hpcagent_agent.driver import driver_launch

from tests.fresh_module import fresh


@pytest.fixture(name="driver")
def driver_fixture() -> ModuleType:
    return fresh("agent_driver")


@pytest.mark.parametrize("exported", [None, "", "0"])
def test_claude_runs_with_background_tasks_off_whatever_the_submitter_exported(
    driver: ModuleType, tmp_path: pathlib.Path, exported: str | None
) -> None:
    """The agent process gets the switch set to 1; a value leaked from the submitting shell (the driver copies
    os.environ) cannot turn background tasks back on."""
    base = {"PATH": "/usr/bin:/bin"}
    if exported is not None:
        base["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = exported
    context = SimpleNamespace(replica_root="http://n0:8000", workdir=tmp_path)
    environment = driver_launch.claude_env(context, base)
    assert environment["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
