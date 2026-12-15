# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``--forked`` (tests/forked_plugin.py): a test that dies in its child is one red test that names how it died."""

import pathlib
import subprocess
import sys

from tests.own_process import REPO, checkout_env

BODY = """
import os
import signal

import pytest


def test_passes():
    assert True


def test_fails():
    assert False


def test_segfaults():
    os.kill(os.getpid(), signal.SIGSEGV)


def test_exits():
    os._exit(7)


def test_skips():
    pytest.skip("no checkout")
"""


def test_a_forked_child_reports_its_outcome_or_how_it_died(tmp_path: pathlib.Path) -> None:
    (tmp_path / "test_children.py").write_text(BODY, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.forked_plugin",
            "-p",
            "no:cacheprovider",
            "--forked",
            "-q",
            "-rs",
            "--rootdir",
            str(tmp_path),
            str(tmp_path),
        ],  # fmt: skip
        cwd=REPO,
        env=checkout_env("PYTEST_ADDOPTS"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert "3 failed, 1 passed, 1 skipped" in proc.stdout, proc.stdout[-2000:]
    assert "CRASHED with signal SIGSEGV" in proc.stdout
    assert "EXITED with status 7" in proc.stdout
    assert "SKIPPED [1]" in proc.stdout and "no checkout" in proc.stdout
