# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The prompt promises a fallback submission only when ``agent.auto_submit`` makes one."""

import pytest
from hpcagent_agent import prompt_blocks, submission_mode
from hpcagent_agent import run_config as agent_run_config

from tests.conftest import RunFileWriter


@pytest.mark.parametrize("overlays", [[], [prompt_blocks.STOP_RULE]], ids=["default", "stop-rule"])
@pytest.mark.parametrize("name", ["single", "multi"])
def test_a_fallback_submission_is_promised_only_when_the_run_makes_one(
    run_config: RunFileWriter, name: str, overlays: list[str]
) -> None:
    told = {}
    for auto_submit in ("best_scored", "off"):
        run = run_config({"agent.auto_submit": auto_submit, "prompt.overlays": overlays})
        environ = {submission_mode.KEY: name, agent_run_config.RUN_ENV: str(run)}
        mode = submission_mode.current(environ)
        own = submission_mode.template_sections(mode.template_path)
        told[auto_submit] = "\n".join(submission_mode.variant_sections(mode, own, environ).values())

    assert "submitted for" in told["best_scored"]
    assert "submitted for" not in told["off"].replace("Nothing is submitted for you", "")
