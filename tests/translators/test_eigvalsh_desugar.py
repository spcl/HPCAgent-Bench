# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation of the ``np.linalg.eigvalsh`` (eigenvalues-only symmetric eigensolve) lowering."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.numpy_desugar import EighLoopRewriter, eigh_alias_names
from tests.translators.source_module import run_source

EIGVALSH_SRC = "def f(A):\n    w = np.linalg.eigvalsh(A)\n"


def sym(n: int, seed: int) -> np.ndarray:
    """A real symmetric ``n``-by-``n`` matrix (distinct eigenvalues)."""
    m = np.random.default_rng(seed).random((n, n))
    return m + m.T


def desugar_body(src: str, dtypes: dict | None = None) -> list:
    """Run the eigh/eigvalsh rewriter over ``src`` and return the rewritten function body."""
    tree = ast.parse(src)
    EighLoopRewriter(eigh_alias_names(tree), dtypes or {}).visit(tree)
    ast.fix_missing_locations(tree)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    return fn.body


def exec_desugared(src: str, scope: dict, dtypes: dict | None = None) -> dict:
    mod = ast.Module(body=desugar_body(src, dtypes), type_ignores=[])
    ast.fix_missing_locations(mod)
    scope.update({"np": np, "range": range, "abs": abs})
    run_source(mod, scope, "<eigvalsh>")
    return scope


def test_eigvalsh_desugar_matches_numpy() -> None:
    """The rewritten eigenvalues-only loop nest, executed as numpy, reproduces ``numpy.linalg.eigvalsh`` (ascending) on
    a real symmetric matrix."""
    n = 5
    A = sym(n, 0)
    w = np.asarray(exec_desugared(EIGVALSH_SRC, {"A": A.copy()})["w"])
    ref = np.linalg.eigvalsh(A)
    assert np.allclose(w, ref, rtol=1e-6, atol=1e-6)
    assert np.all(np.diff(w) >= -1e-9)  # ascending, like numpy


DERIVED_OPERAND_SRC = (
    "def f(X, W):\n"
    "    h_sub = X.T @ W\n"
    "    s_sub = X.T @ X\n"
    "    L = np.linalg.cholesky(s_sub)\n"
    "    Linv = np.linalg.inv(L)\n"
    "    M = Linv @ h_sub @ Linv.T\n"
    "    w = np.linalg.eigvalsh(M)\n"
)


@pytest.mark.parametrize(
    ("dtypes", "complex_form"), [({"X": "float", "W": "float"}, False), ({}, True)], ids=["real-operand", "undeclared"]
)
def test_a_real_operand_stays_real_through_transpose_and_factorisations(
    dtypes: dict[str, str], complex_form: bool
) -> None:
    """rayleigh_ritz_rotation's shape: the operand is a LOCAL, not a declared array."""
    txt = ast.unparse(ast.Module(body=desugar_body(DERIVED_OPERAND_SRC, dtypes=dtypes), type_ignores=[]))
    if complex_form:
        assert ".real" in txt, f"an unknown-dtype operand must keep the complex Jacobi form:\n{txt}"
    else:
        assert ".real" not in txt, f"a real operand built through .T / cholesky / inv still emits .real:\n{txt}"
        assert ".imag" not in txt, f"a real operand built through .T / cholesky / inv still emits .imag:\n{txt}"
