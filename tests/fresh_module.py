# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A fresh import of a module that reads the environment at import time (the agent driver, its siblings, the MCP
tools, the judge router), so a test's ``monkeypatch.setenv`` reaches the module-level constants."""

import importlib
import importlib.util
import pathlib
import sys
from types import ModuleType

from hpcagent_bench import paths

#: The bare names the cluster scripts and agent tools were once loaded by, and the module each is.
WHERE: dict[str, str] = {
    **{
        name: f"hpcagent_agent.driver.{name}"
        for name in (
            "agent_driver",
            "driver_env",
            "harnesses",
            "seal_worker",
            "effort",
            "promote_unsubmitted",
            "stream_idle_timeout",
            "token_cost",
        )
    },
    **{
        name: f"hpcagent_agent.tools.{name}"
        for name in (
            "http_json",
            "mcp_server",
            "submit",
            "score",
            "search",
            "profile_tool",
            "syntax_check",
            "canonical_parallel_form",
            "hpcagent_bench_tool",
        )
    },
    **{
        name: f"hpcagent_agent.harness.{name}"
        for name in (
            "runner_common",
            "run_miniswe",
            "run_anthropic",
            "run_openai",
        )
    },
    **{
        name: f"hpcagent_bench.cluster.{name}"
        for name in (
            "judge_service",
            "make_problems",
            "merge_results",
            "monitor_report",
            "validate_run",
            "inference_service",
            "gang_relay",
        )
    },
}


#: The driver modules a fresh ``agent_driver`` executes anew first, lowest layer first: each reads the environment at
#: import time, and ``agent_driver`` binds names from all of them.
DRIVER_LAYERS = tuple(
    f"hpcagent_agent.driver.{name}"
    for name in (
        "driver_problems",
        "driver_env",
        "driver_records",
        "driver_sandbox",
        "driver_launch",
        "driver_prompt",
        "service_wait",
    )
)

#: What :func:`fresh` executes anew before a module. ``make_problems`` fills the ``problem_file`` model with a class of
#: ``http_json``: once that was reloaded, both have to bind the same copy of the class.
LAYERS: dict[str, tuple[str, ...]] = {
    WHERE["agent_driver"]: DRIVER_LAYERS,
    WHERE["make_problems"]: ("hpcagent_bench.problem_file",),
}

#: Modules :func:`fresh` executed under a test's environment, which :func:`restore_freshened` executes again.
FRESHENED: list[str] = []


def fresh(name: str) -> ModuleType:
    """``name`` (a dotted module, or a bare name from :data:`WHERE`) executed anew under the current environment.
    Reloaded in place when already imported, so a sibling holding it sees the new state."""
    dotted = WHERE.get(name, name)
    layers = LAYERS.get(dotted, ())
    module = None
    for each in (*layers, dotted):
        if each not in FRESHENED:
            FRESHENED.append(each)
        loaded = sys.modules.get(each)
        module = importlib.reload(loaded) if loaded is not None else importlib.import_module(each)
    assert module is not None
    return module


def set_in_driver(name: str, value: object) -> None:
    """``name`` set to ``value`` in every driver module that binds it (a split module calls its own binding). Only
    after :func:`fresh` loaded the driver: :func:`restore_freshened` executes the modules again, undoing it."""
    bound = [module for module in map(sys.modules.get, (*DRIVER_LAYERS, WHERE["agent_driver"])) if name in vars(module)]
    assert bound, f"no driver module binds {name}"
    for module in bound:
        setattr(module, name, value)


def get_in_driver(name: str) -> object:
    """The driver's binding of ``name``, from whichever split driver module binds it; only after :func:`fresh`."""
    bound = [module for module in map(sys.modules.get, (*DRIVER_LAYERS, WHERE["agent_driver"])) if name in vars(module)]
    assert bound, f"no driver module binds {name}"
    return vars(bound[0])[name]


def restore_freshened() -> None:
    """Execute every module :func:`fresh` loaded once more, under the environment the test has given back: a
    module-level constant one test's environment set (the submit tool's spent marker) must not reach the next."""
    while FRESHENED:
        importlib.reload(sys.modules[FRESHENED.pop(0)])


#: The driver package's directory, for tests that read a driver source as text.
DRIVER_DIR = paths.ROOT / "agent" / "hpcagent_agent" / "driver"


def module_at(path: pathlib.Path, name: str = "") -> ModuleType:
    """The Python file at ``path`` imported under ``name`` (default: its stem), for a script or kernel file no
    package import reaches."""
    spec = importlib.util.spec_from_file_location(name or path.stem, path)
    assert spec is not None, f"{path} is not importable"
    assert spec.loader is not None, f"{path} is not importable"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
