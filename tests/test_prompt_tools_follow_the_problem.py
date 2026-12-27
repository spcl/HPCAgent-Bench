# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tools a prompt describes are the ones the agent's MCP server serves for the same problem."""

import pathlib
from collections.abc import Callable

import pytest
from hpcagent_agent import submission_mode
from hpcagent_agent.driver import driver_launch, driver_prompt, harnesses
from hpcagent_agent.records import McpConfig
from hpcagent_agent.tools import mcp_server

from hpcagent_bench import paths
from tests import problem_facts

AGENT = paths.ROOT / "agent"
#: What each language's profiler bullet names, and what it must not.
INSTRUMENTS = {"hip": ("rocprofv3", "linuxperf"), "c": ("linuxperf", "rocprofv3")}


# Reproducer (never remove): the driver described the tools once, from its own LANGUAGE and else as for C, so a HIP
# prompt offered the CPU profiler, which the judge refuses there, while the server listed the GPU one.
def test_one_driver_describes_each_problems_own_tools(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, run_config: Callable[..., pathlib.Path]
) -> None:
    monkeypatch.delenv("LANGUAGE", raising=False)
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv(submission_mode.KEY, "icml-preview-profile")
    run_config({"agent.auto_submit": "off"})
    for index, (language, (served, other)) in enumerate(INSTRUMENTS.items()):
        problem = problem_facts.problem(index, "gemm", "Optimize gemm.", language)
        prompt = driver_prompt.render_prompt(problem, AGENT, "")
        assert served in prompt and other not in prompt, language

        workdir = tmp_path / language
        workdir.mkdir()
        mcp = driver_prompt.write_mcp_config(workdir, AGENT, problem, index, 0)
        declared = McpConfig.model_validate_json(mcp.read_bytes()).mcpServers["hpcagent_bench"].env
        environment = {**driver_prompt.agent_environment(problem, "http://j0:8800", 0, index, 0), **declared}
        instructions = mcp_server.server_instructions(mcp_server.tools(environment), environment)
        assert instructions in prompt, language


def test_the_tools_refuse_an_environment_that_names_no_language() -> None:
    with pytest.raises(ValueError, match="LANGUAGE is unset"):
        mcp_server.describe({})


@pytest.mark.parametrize("name", [harnesses.CLAUDE, *harnesses.runners()])
def test_every_harness_starts_its_agent_with_the_problems_language(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool command line of a shell harness and the runners' MCP servers inherit it: without it no tool starts."""
    monkeypatch.setenv("LANGUAGE", "c")
    problem = {"id": 0, "kernel": "gemm", "language": "hip", "task": "Optimize gemm."}
    context = harnesses.Context(
        harness=name,
        workdir=tmp_path,
        prompt="",
        prompt_file=tmp_path / "prompt.txt",
        mcp_config=tmp_path / "mcp.json",
        cwd=tmp_path,
        replica_root="http://n0:8000",
        kernel="gemm",
        language="hip",
        tools=("submit",),
        deadline=0.0,
        marker=tmp_path / ".submission-spent",
    )
    started = driver_launch.harness_spec(name).env(
        context, driver_prompt.agent_environment(problem, "http://j0:8800", 0, 0, 0)
    )
    assert started["LANGUAGE"] == "hip"
