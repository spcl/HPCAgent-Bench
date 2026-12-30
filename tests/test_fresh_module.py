# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Modules that share a class still share it after a test reloaded them."""

from tests.fresh_module import fresh


# Reproducer: a worker that had reloaded http_json and then make_problems refused every problem line, because
# problem_file still checked for the class of the first load.
def test_a_fresh_make_problems_and_its_problem_lines_bind_one_request_class() -> None:
    fresh("http_json")
    make_problems = fresh("make_problems")
    line = make_problems.ProblemLine(id=0, kernel="gemm", task="t", request_actions=make_problems.RequestActions())
    assert line.request_actions == make_problems.RequestActions()
