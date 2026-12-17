# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An OPTIONAL argument is guarded with ``is None``, and the guard has to fuse just the same."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.frontend import (
    collect_inlinable_helpers,
    fuse_guarded_returns,
    is_static_flag_test,
)
from tests.translators.op_oracle import run_op

BACKENDS = ("c", "cpp", "fortran", "numba")

#: ``_instance_norm``'s exact shape: an ``is None`` guard with a pure binding BETWEEN it and the trailing return.
NORM_SRC = (
    "import numpy as np\n"
    "def _norm(x, weight):\n"
    " mean = np.sum(x) / x.shape[0]\n"
    " y = x - mean\n"
    " if weight is None:\n"
    "  return y\n"
    " shape = (x.shape[0],)\n"
    " return y * np.reshape(weight, shape) * 100.0\n"
    "def f(x, out):\n"
    " out[:] = _norm(x, None)\n"
)


def parse(src: str) -> ast.Module:
    return ast.parse(src)


def helper_of(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def flags(*names: str) -> frozenset[str]:
    return frozenset(names)


def test_an_identity_test_against_a_literal_is_a_static_flag_test() -> None:
    assert is_static_flag_test(ast.parse("weight is None", mode="eval").body, flags("weight"))
    assert is_static_flag_test(ast.parse("weight is not None", mode="eval").body, flags("weight"))
    assert is_static_flag_test(ast.parse("None is weight", mode="eval").body, flags("weight"))


@pytest.mark.parametrize(
    ("expr", "reason"),
    [
        ("weight is other", "neither side is a literal, so nothing is decided"),
        ("thing is None", "the name is not a parameter every call site pins to a literal"),
        ("weight is None is None", "a chained compare has no single decidable pair"),
    ],
)
def test_an_undecidable_identity_test_is_declined(expr: str, reason: str) -> None:
    assert not is_static_flag_test(ast.parse(expr, mode="eval").body, flags("weight")), reason


READ_BY_GUARD = (
    "import numpy as np\n"
    "def _norm(x, weight):\n"
    " shape = 0\n"
    " y = x - 1.0\n"
    " if weight is None:\n"
    "  return y + shape\n"
    " shape = x.shape[0]\n"
    " return y * shape\n"
    "def f(x, out):\n"
    " out[:] = _norm(x, None)\n"
)


@pytest.mark.parametrize(
    ("source", "lifted", "impure"),
    [
        # ``shape`` is bound on the affine path only, which left the guard two statements from the trailing return --
        # and the fuse only ever looked at the last two.
        (NORM_SRC, True, False),
        # Lifting runs the statement on a path that never ran it.
        (NORM_SRC.replace(" shape = (x.shape[0],)\n", " shape = np.zeros(x.shape[0])\n"), False, True),
        # Moving it above the guard would change which value the guard tests -- the one case where the lift is not
        # merely early but wrong.
        (READ_BY_GUARD, False, False),
    ],
    ids=["a_pure_binding_is_lifted", "a_binding_that_calls_is_not_lifted", "a_binding_the_guard_reads_is_not_lifted"],
)
def test_a_binding_between_the_guard_and_the_return_is_lifted_over_it(source: str, lifted: bool, impure: bool) -> None:
    tree = parse(source)
    fuse_guarded_returns(tree)
    body = helper_of(tree, "_norm").body
    if lifted:
        assert [type(s).__name__ for s in body] == ["Assign", "Assign", "Assign", "Return"]
        assert isinstance(body[-1].value, ast.IfExp)
        assert body[2].targets[0].id == "shape", "the lifted binding runs ahead of the guard now"
        return
    assert [type(s).__name__ for s in body] == ["Assign", "Assign", "If", "Assign", "Return"]
    if impure:
        assert "_norm" not in collect_inlinable_helpers(tree, helper_of(tree, "f"))


def test_the_selected_setup_is_the_one_the_reference_takes() -> None:
    """Every backend, against numpy's own answer."""
    x = np.arange(1.0, 9.0)
    verdicts = run_op(
        NORM_SRC, "f", {"x": x}, {"out": (8,)}, {"N": 8}, shapes={"x": "(N,)", "out": "(N,)"}, backends=BACKENDS
    )
    assert any(v == "ok" for v in verdicts.values()), f"every backend skipped; the comparison never ran: {verdicts}"
    assert all(v == "ok" or v.startswith("skip") for v in verdicts.values()), verdicts
