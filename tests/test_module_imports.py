# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every module a job imports, imported. This exists because a one-line import failure cost six GPU setups."""

import subprocess
import sys

import pytest

#: The chain a judge, an agent driver or a launcher actually walks. Ordered roughly as a job walks it, so a failure
#: names the first module that breaks rather than a leaf.
JOB_MODULES: tuple[str, ...] = (
    "hpcagent_bench",
    "hpcagent_bench.config",
    "hpcagent_bench.paths",
    "hpcagent_bench.flags",
    "hpcagent_bench.dtypes",
    "hpcagent_bench.spec",
    "hpcagent_bench.languages",
    "hpcagent_bench.study_tags",
    "hpcagent_bench.results.studies",
    "hpcagent_bench.cli",
    "hpcagent_bench.harness.envelope",
    "hpcagent_bench.harness.recording",
    "hpcagent_bench.harness.runner",
    "hpcagent_bench.harness.scoring",
    "hpcagent_bench.harness.service",
    "hpcagent_bench.harness.task",
    "hpcagent_bench.harness.tools",
    # Imported FIRST in a fresh interpreter: a registry check reading ``native_runtime.FRAMEWORK_LANG`` while
    # framework.py loaded once made each of these a circular ImportError.
    "hpcagent_bench.frameworks.native_runtime",
    "hpcagent_bench.autogen",
    "hpcagent_bench.frameworks",
)


@pytest.mark.parametrize("module", JOB_MODULES)
def test_the_module_imports_in_a_fresh_interpreter(module: str) -> None:
    """A job gets a fresh interpreter, so this one does too."""
    done = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"import {module} failed:\n{done.stderr}"
