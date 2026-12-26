# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``np.linalg.solve`` lowered to a Gauss-Jordan loop nest for the right-hand-side ranks a backend cannot expand; the
Cholesky and Gauss-Jordan line builders the eigh lowering reuses."""

import ast

from hpcagent_bench.translators.numpyto_common.ast_build import name_
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import numpy_submodule_attr
from hpcagent_bench.translators.numpyto_common.lib_nodes.linalg import cholesky_loop
from hpcagent_bench.translators.numpyto_common.numpy_desugar.common import DesugarError
from hpcagent_bench.translators.numpyto_common.numpy_desugar.hoist import HoistForm, HoistTables, ValueHoist
from hpcagent_bench.translators.numpyto_common.numpy_desugar.ranks import expr_rank

__all__ = [
    "LINALG_HOIST",
    "LINALG_LOWERABLE",
    "LOWER_SOLVE_RHS_RANKS",
    "cholesky_lines",
    "gauss_jordan_lines",
    "hoist_linalg",
    "hoist_solve",
    "linalg_operand",
    "lowers_linalg",
]


def cholesky_lines(temp: str, a: str, n: str, p: str, hermitian: bool = False) -> list[str]:
    """Lines computing ``np.linalg.cholesky(a)`` into fresh ``temp`` (Cholesky-Banachiewicz); zeros init supplies zero upper triangle; ``hermitian`` conjugates second factor and takes real before sqrt."""
    cj = "np.conj({0})" if hermitian else "{0}"
    diag = f"np.sqrt({p}_s.real)" if hermitian else f"np.sqrt({p}_s)"
    return [f"{temp} = np.zeros(({n}, {n}), {a}.dtype)", *cholesky_loop(temp, a, n, p, f"{p}_t", cj, diag)]


def gauss_jordan_lines(aw: str, o: str, n: str, m: str | None, p: str) -> list[str]:
    """Lines for in-place Gauss-Jordan with partial pivoting on ``(aw | o)`` (``o`` -> ``aw^-1 @ o``);
    ``m`` non-None for 2-D o; core of solve and inv; row-vectorised for pythran.
    """
    k, r = f"{p}_k", f"{p}_r"
    o_swap = [f"        {p}_to = {o}[{k}].copy()"] if m is not None else [f"        {p}_to = {o}[{k}]"]
    o_swap += [f"        {o}[{k}] = {o}[{p}_pv]", f"        {o}[{p}_pv] = {p}_to"]
    return [
        f"for {k} in range({n}):",
        f"    {p}_pv = {k}",
        f"    for {r} in range({k} + 1, {n}):",
        f"        if np.abs({aw}[{r}, {k}]) > np.abs({aw}[{p}_pv, {k}]):",
        f"            {p}_pv = {r}",
        f"    if {p}_pv != {k}:",
        f"        {p}_tr = {aw}[{k}].copy()",
        f"        {aw}[{k}] = {aw}[{p}_pv]",
        f"        {aw}[{p}_pv] = {p}_tr",
        *o_swap,
        f"    {p}_f = {aw}[{k}, {k}]",
        f"    {aw}[{k}] = {aw}[{k}] / {p}_f",
        f"    {o}[{k}] = {o}[{k}] / {p}_f",
        f"    for {r} in range({n}):",
        f"        if {r} != {k}:",
        f"            {p}_g = {aw}[{r}, {k}]",
        f"            {aw}[{r}] -= {p}_g * {aw}[{k}]",
        f"            {o}[{r}] -= {p}_g * {o}[{k}]",
    ]


def linalg_operand(node: ast.expr, p: str, tag: str, hoist: ValueHoist) -> str:
    """A Name operand as is; any other expression materialised to a contiguous temp the loops can index."""
    if isinstance(node, ast.Name):
        return node.id
    nm = f"{p}_{tag}"
    hoist.queue([f"{nm} = np.ascontiguousarray({ast.unparse(node)})"])
    return nm


def hoist_solve(node: ast.Call, hoist: ValueHoist) -> ast.expr | None:
    """Hoist ``np.linalg.solve`` into loops; None if the operand ranks are unknown."""
    if len(node.args) < 2:
        return None
    a, b = node.args[0], node.args[1]
    tables = hoist.tables
    ra, rb = expr_rank(a, tables.ranks), expr_rank(b, tables.ranks)
    if ra is None or rb is None:
        return None
    # Gated here, not in ``hoist_linalg``: ownership depends on the rhs rank, and the raises
    # below must not fire for a call the backend handles natively.
    if rb not in tables.solve_rhs_ranks:
        return None
    if ra != 2:
        raise DesugarError(f"np.linalg.solve: A must be 2-D (got ndim {ra})")
    if rb not in (1, 2):
        raise DesugarError(f"np.linalg.solve: b must be 1-D or 2-D (got ndim {rb})")
    p = f"__solv{hoist.ctr}"
    hoist.ctr += 1
    an, bn = linalg_operand(a, p, "a", hoist), linalg_operand(b, p, "b", hoist)
    temp = f"{p}_o"
    hoist.queue(
        [
            f"{p}_aw = {an}.copy()",
            f"{temp} = {bn}.copy()",
            *gauss_jordan_lines(f"{p}_aw", temp, f"{an}.shape[0]", f"{bn}.shape[1]" if rb == 2 else None, p),
        ]
    )
    return name_(temp)


def hoist_linalg(node: ast.expr, hoist: ValueHoist) -> ast.expr | None:
    """A ``np.linalg.solve`` with rhs rank in ``solve_rhs_ranks`` -> temp filled before the statement (safe for ``x[:] = solve(A, x) + ...``); >2-D raises DesugarError."""
    if not isinstance(node, ast.Call) or not node.args:
        return None
    return hoist_solve(node, hoist) if numpy_submodule_attr(node, "linalg") == "solve" else None


#: numpy.linalg ops the desugar can lower to loops.
LINALG_LOWERABLE = {"solve"}


#: ``solve`` right-hand-side ranks lowered per backend (every backend expands the others natively).
#: DaCe's ``Solve`` library node reads ``shape_out[1]`` unconditionally, so a 1-D ``b`` fails at expansion
#: (after the frontend accepted it); the 2-D rhs keeps the native node.
LOWER_SOLVE_RHS_RANKS: dict[str | None, frozenset] = {"dace": frozenset({1})}


def lowers_linalg(tables: HoistTables) -> bool:
    """Whether the backend lowers any ``np.linalg`` call at all (dace: a ``solve`` rhs rank)."""
    return bool(tables.solve_rhs_ranks)


LINALG_HOIST = HoistForm(frozenset(LINALG_LOWERABLE), (), hoist_linalg, lowers_linalg)
