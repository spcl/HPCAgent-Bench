# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Importing the vocabulary modules reads no site file: a pip install without a site directory still imports, and the
first use that needs the site names the missing file and ``HPCAGENT_BENCH_EXPERIMENTS_DIR``."""

import os
import pathlib
import subprocess
import sys

import pytest


def run(site: pathlib.Path, code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(site)}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("module", ["hpcagent_bench.models", "hpcagent_bench.packets", "hpcagent_bench.study_tags"])
def test_import_reads_no_site_file(tmp_path: pathlib.Path, module: str) -> None:
    done = run(tmp_path, f"import {module}")
    assert done.returncode == 0, done.stderr


def test_first_use_names_the_variable_and_the_file(tmp_path: pathlib.Path) -> None:
    done = run(tmp_path, "from hpcagent_bench import study_tags; study_tags.registry()")
    assert done.returncode != 0
    assert "HPCAGENT_BENCH_EXPERIMENTS_DIR" in done.stderr
    assert "experiments.yaml" in done.stderr
