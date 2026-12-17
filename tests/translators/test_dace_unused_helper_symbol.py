# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kept helper is called with no keyword for a symbol its settled program never names."""

import ast

from hpcagent_bench.translators.numpyto_c.dace.render import retired_unused_symbols


def retired(body: str, params: list[str], symbols: list[str], defs: list[tuple[str, str]]) -> list[str]:
    return retired_unused_symbols(params, ast.parse(body).body, symbols, defs, set(symbols))[0]


def test_a_symbol_the_settled_body_never_names_is_retired() -> None:
    assert retired("buf[:] = 1.0", ["buf: dc_float[N]"], ["N", "idx"], [("idx", "0")]) == ["N"]


def test_a_symbol_the_body_reads_stays() -> None:
    assert retired("buf[:] = idx", ["buf: dc_float[N]"], ["N", "idx"], [("idx", "0")]) == ["N", "idx"]


def test_a_symbol_a_kept_recipe_reads_stays() -> None:
    names = retired("buf[:] = hi", ["buf: dc_float[N]"], ["N", "hi", "lo"], [("hi", "lo + 1"), ("lo", "0")])
    assert names == ["N", "hi", "lo"]
