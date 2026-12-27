# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure how often each data-dependent branch, mask and clamp of a numpy reference is taken.

:func:`probed` compiles a reference module with a counter around every comparison, ``where`` mask, ``maximum`` /
``minimum`` and ``clip``. Comparisons of plain Python integers (loop bounds, sizes) are not counted. A branch taken
inside an imported helper is not seen."""

import ast
import operator
import pathlib
import types
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

__all__ = ["BranchShare", "BranchShares", "probed"]

COMPARISONS: dict[type[ast.cmpop], Callable[[ArrayLike, ArrayLike], ArrayLike]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
EXTREMES = ("maximum", "minimum", "fmax", "fmin", "max", "min")
PROBE = "branch_shares"


class BranchShare(BaseModel):
    """One branch: its source text and how many of its evaluations took it (a clamp counts the values it kept)."""

    model_config = ConfigDict(extra="forbid")

    line: int
    text: str
    taken: int = 0
    total: int = 0

    @property
    def share(self) -> float:
        return self.taken / self.total if self.total else 0.0


def data_dependent(value: object) -> bool:
    """Whether ``value`` comes from data: an array, a numpy scalar or a Python float."""
    return isinstance(value, (np.ndarray, np.generic, float))


class BranchShares:
    """The counters of one instrumented module; its methods are what the instrumented source calls."""

    def __init__(self) -> None:
        self.sites: list[BranchShare] = []

    def add_site(self, site: BranchShare) -> ast.Constant:
        self.sites.append(site)
        return ast.Constant(len(self.sites) - 1)

    def count(self, site: int, mask: ArrayLike) -> None:
        self.sites[site].taken += int(np.count_nonzero(mask))
        self.sites[site].total += int(np.size(mask))

    def compare(
        self, site: int, compare: Callable[[ArrayLike, ArrayLike], ArrayLike], left: ArrayLike, right: ArrayLike
    ) -> ArrayLike:
        result = compare(left, right)
        if data_dependent(left) or data_dependent(right):
            self.count(site, result)
        return result

    def truth(self, site: int, mask: ArrayLike) -> ArrayLike:
        if data_dependent(mask):
            self.count(site, mask)
        return mask

    def extreme(
        self,
        site: int,
        function: Callable[..., ArrayLike],
        first: ArrayLike,
        second: ArrayLike,
        *rest: ArrayLike,
        **kwargs: ArrayLike,
    ) -> ArrayLike:
        if data_dependent(first) or data_dependent(second):
            self.count(site, np.greater(first, second))
        return function(first, second, *rest, **kwargs)

    def clip(
        self,
        site: int,
        function: Callable[..., ArrayLike],
        value: ArrayLike,
        low: ArrayLike | None,
        high: ArrayLike | None,
        **kwargs: ArrayLike,
    ) -> ArrayLike:
        kept = np.ones(np.shape(value), dtype=bool)
        if low is not None:
            kept = kept & np.greater_equal(value, low)
        if high is not None:
            kept = kept & np.less_equal(value, high)
        self.count(site, kept)
        return function(value, low, high, **kwargs)


def site_of(node: ast.expr) -> BranchShare:
    """The uncounted share of the expression ``node``, read before its operands are rewritten."""
    return BranchShare(line=node.lineno, text=ast.unparse(node)[:120])


class Instrument(ast.NodeTransformer):
    """Rewrites a reference so every branch goes through :class:`BranchShares`; each operand is evaluated once."""

    def __init__(self, shares: BranchShares) -> None:
        self.shares = shares

    def call(self, method: str, site: BranchShare, args: list[ast.expr], keywords: list[ast.keyword]) -> ast.Call:
        probe = ast.Attribute(ast.Name(PROBE, ast.Load()), method, ast.Load())
        return ast.Call(probe, [self.shares.add_site(site), *args], keywords)

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        site = site_of(node)
        self.generic_visit(node)
        if len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
            name = COMPARISONS[type(node.ops[0])].__name__
            compare = ast.Attribute(ast.Name("branch_operator", ast.Load()), name, ast.Load())
            return self.call("compare", site, [compare, node.left, node.comparators[0]], [])
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        site = site_of(node)
        self.generic_visit(node)
        name = (
            node.func.attr
            if isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "np"
            else node.func.id
            if isinstance(node.func, ast.Name) and node.func.id in ("max", "min")
            else ""
        )
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            return node
        if name == "clip" and len(node.args) == 3:
            return self.call("clip", site, [node.func, *node.args], node.keywords)
        # np.max(x, 1) reduces along an axis; the two-operand spellings are np.maximum and the builtin max.
        pairs = isinstance(node.func, ast.Name) or name not in ("max", "min")
        if name in EXTREMES and pairs and len(node.args) >= 2:
            return self.call("extreme", site, [node.func, *node.args], node.keywords)
        if name == "where" and len(node.args) == 3 and isinstance(node.args[0], (ast.Name, ast.Subscript, ast.BinOp)):
            node.args[0] = self.call("truth", site, [node.args[0]], [])
        return node

    def visit_If(self, node: ast.If) -> ast.stmt:
        site = site_of(node.test)
        self.generic_visit(node)
        if isinstance(node.test, (ast.Name, ast.Subscript)):
            node.test = self.call("truth", site, [node.test], [])
        return node


def probed(source: pathlib.Path, module: types.ModuleType) -> tuple[types.ModuleType, BranchShares]:
    """An instrumented copy of ``module`` (its source at ``source``) and the counters it fills when it runs."""
    shares = BranchShares()
    tree = Instrument(shares).visit(ast.parse(source.read_text(encoding="utf-8")))
    copy = types.ModuleType(module.__name__)
    copy.__file__ = str(source)
    copy.__package__ = module.__package__
    vars(copy)[PROBE] = shares
    vars(copy)["branch_operator"] = operator
    exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), vars(copy))
    return copy, shares
