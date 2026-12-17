# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One bad figure does not stop the others, and the command still fails loudly."""

import logging
import pathlib

import pytest

from hpcagent_bench.stats import orchestrate


def test_every_builder_runs_and_a_failure_is_logged_by_name(caplog: pytest.LogCaptureFixture) -> None:
    def good() -> pathlib.Path:
        return pathlib.Path("good.pdf")

    def bad() -> pathlib.Path:
        raise ValueError("no kernels selected")

    calls: list[str] = []

    def counted() -> pathlib.Path:
        calls.append("third")
        return pathlib.Path("third.pdf")

    with caplog.at_level(logging.ERROR, logger=orchestrate.LOG.name):
        written, failed = orchestrate.run({"one": good, "two": bad, "three": counted})
    assert written == [pathlib.Path("good.pdf"), pathlib.Path("third.pdf")]
    assert failed == ["two"]
    assert calls == ["third"]
    assert "FAILED: two: no kernels selected" in caplog.text


def test_run_or_exit_refuses_when_any_figure_failed() -> None:
    assert orchestrate.run_or_exit({"one": lambda: pathlib.Path("one.pdf")}) == [pathlib.Path("one.pdf")]
    with pytest.raises(SystemExit, match="1 figure"):
        orchestrate.run_or_exit({"bad": lambda: (_ for _ in ()).throw(ValueError("broken"))})
