# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``local = <param>`` aliases are folded onto the parameter at any nesting depth."""

import ast
import textwrap

from hpcagent_bench.translators.numpyto_common.frontend.body_rewrites import SubstituteParamAliases


def folded(src: str, params: list[str]) -> str:
    fn = ast.parse(textwrap.dedent(src)).body[0]
    assert isinstance(fn, ast.FunctionDef)
    sub = SubstituteParamAliases(params)
    sub.collect(fn)
    sub.visit(fn)
    return ast.unparse(fn)


def test_an_alias_rebound_in_the_loop_is_left_alone() -> None:
    src = """
        def kernel(q, nsteps):
            f = q
            for _step in range(nsteps):
                f = f * 2.0
                f[0, 0] = 1.0
        """
    got = folded(src, ["q", "nsteps"])
    assert "f = q" in got, got
    assert "f = f * 2.0" in got, got
