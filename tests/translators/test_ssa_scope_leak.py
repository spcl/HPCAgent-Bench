# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A shape-changing rebinding inside nested control flow must not leak its rename outward."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.lowering import ssa_rename_reassigned
from tests.translators.op_oracle import assert_all_ok, run_op

NATIVE = ("c", "cpp", "fortran")


def run_(src: str, n: int = 4) -> dict[str, str]:
    return run_op(
        src,
        "f",
        {"a": np.arange(1, n + 1, dtype=np.float64)},
        {"out": (n,)},
        {"N": n},
        shapes={"a": "(N,)", "out": "(N,)"},
        dtypes={"a": "float64", "out": "float64"},
        backends=NATIVE,
    )


REBIND_IN_UNTAKEN_BRANCH = (
    "import numpy as np\n"
    "def f(a, out):\n"
    "    n = a.shape[0]\n"
    "    x = np.zeros(n)\n"
    "    for i in range(n):\n"
    "        x[i] = a[i]\n"
    "    if n > 1000:\n"
    "        x = np.zeros(2 * n)\n"
    "    for i in range(n):\n"
    "        out[i] = x[i]\n"
)


REBIND_AT_LOOP_TOP = (
    "import numpy as np\n"
    "def f(a, out):\n"
    "    n = a.shape[0]\n"
    "    x = np.zeros(n)\n"
    "    for i in range(n):\n"
    "        out[i] = x[0]\n"
    "        x = np.zeros(2 * n)\n"
    "        for j in range(2 * n):\n"
    "            x[j] = a[i]\n"
)


@pytest.mark.parametrize(
    ("mode", "src"),
    [
        # Whichever branch runs is a RUNTIME fact, so no static buffer choice is correct.
        pytest.param("emit", REBIND_IN_UNTAKEN_BRANCH, id="rebinding_in_untaken_branch"),
        # The kill is what makes the loop case safe, so a body with NO kill before the read must still be refused.
        pytest.param("emit", REBIND_AT_LOOP_TOP, id="reentry_read_before_any_rebinding"),
        # A guard consulting only the IMMEDIATELY enclosing block lets a rebinding one level deeper escape -- the same
        # miscompile the guard exists for, just nested.
        pytest.param(
            "lower",
            """
def k(a, out, n, m, iters):
    e = np.zeros((n,))
    for it in range(iters):
        out[it] = e[0]
        for j in range(m):
            e = np.zeros((m,))
            e[j] = 1.0
""",
            id="rebinding_nested_below_the_loop_body",
        ),
        # `X = np.zeros(n) + X[0]` kills X, but its RHS reads the previous binding FIRST.
        pytest.param(
            "lower",
            """
def k(a, out, n, m, T):
    X = np.zeros((n,))
    for t in range(T):
        X = np.zeros((n,)) + X[0]
        out[t] = X[0]
        X = np.zeros((m,))
        X[0] = 1.0
""",
            id="killing_statement_own_rhs_read",
        ),
        # `e += 1.0` reads and writes the SAME buffer, but its bare-Name target carries ctx=Store, so it was neither a
        # kill (correctly) nor a read (wrongly) and liveness answered "dead".
        pytest.param(
            "lower",
            """
def k(a, out, n, m):
    e = np.zeros((n,))
    if n > 0:
        e = np.zeros((m,))
        e[0] = 2.0
    e += 1.0
""",
            id="augmented_assignment_read",
        ),
        # `for e in range(k)` with a runtime k == 0 never binds e, so the previous binding survives -- may-define, not
        # must-define.
        pytest.param(
            "lower",
            """
def k(a, out, n, m, iters):
    e = np.zeros((n,))
    for it in range(iters):
        for e in range(0):
            pass
        out[it] = e[0]
        e = np.zeros((m,))
        e[0] = 1.0
""",
            id="zero_trip_for_target_is_not_a_kill",
        ),
        # A While re-tests its condition after the body, so the test is live-after code too.
        pytest.param(
            "lower",
            """
def k(a, out, n, m):
    x = np.zeros((n,))
    c = 0
    while x[0] < 1.0:
        x = np.zeros((m,))
        c = c + 1
""",
            id="while_test_runs_after_the_body",
        ),
    ],
)
def test_conditional_shape_rebinding_is_refused_not_miscompiled(mode: str, src: str) -> None:
    if mode == "lower":
        with pytest.raises(NotImplementedError, match="conditional control flow"):
            lower_(src)
        return
    for backend, status in run_(src).items():
        assert status.startswith("FAIL:emit:NotImplementedError"), f"{backend}: {status}"
        assert "conditional control flow" in status, f"{backend}: {status}"


@pytest.mark.parametrize(
    "src",
    [
        # The supported case: both extents are live on every path, so each gets its own buffer.
        (
            "import numpy as np\n"
            "def f(a, out):\n"
            "    n = a.shape[0]\n"
            "    x = np.zeros(n)\n"
            "    for i in range(n):\n"
            "        x[i] = a[i]\n"
            "    x = np.zeros(2 * n)\n"
            "    for i in range(2 * n):\n"
            "        x[i] = 1.0\n"
            "    for i in range(n):\n"
            "        out[i] = x[i] + a[i]\n"
        ),
        # A rebinding to the SAME extent is not a new buffer and must not be renamed at all, inside control flow or out
        # of it.
        (
            "import numpy as np\n"
            "def f(a, out):\n"
            "    n = a.shape[0]\n"
            "    x = np.zeros(n)\n"
            "    for i in range(n):\n"
            "        x[i] = a[i]\n"
            "    x = np.zeros(n)\n"
            "    for i in range(n):\n"
            "        x[i] = a[i] * 2.0\n"
            "    for i in range(n):\n"
            "        out[i] = x[i]\n"
        ),
        # The shape ICON's velocity_tendencies actually has: two INDEPENDENT temporaries that happen to share the name
        # `t`, each written and fully consumed inside its own nest, at different extents.
        (
            "import numpy as np\n"
            "def f(a, out):\n"
            "    n = a.shape[0]\n"
            "    for i in range(n):\n"
            "        t = np.zeros(n)\n"
            "        for j in range(n):\n"
            "            t[j] = a[j] * 2.0\n"
            "        out[i] = t[i]\n"
            "    for i in range(n):\n"
            "        t = np.zeros(2 * n)\n"
            "        for j in range(2 * n):\n"
            "            t[j] = a[i]\n"
            "        out[i] = out[i] + t[0]\n"
        ),
        # x is re-bound and fully consumed inside the loop body; nothing after the loop reads it, so there is no
        # ambiguity to refuse and the kernel must still translate.
        (
            "import numpy as np\n"
            "def f(a, out):\n"
            "    n = a.shape[0]\n"
            "    for i in range(n):\n"
            "        t = np.zeros(2 * n)\n"
            "        for j in range(2 * n):\n"
            "            t[j] = a[i]\n"
            "        out[i] = t[0]\n"
        ),
    ],
    ids=["unconditional_top_level", "same_shape_reuses_one_buffer", "sibling_loop_nests", "confined_to_loop_body"],
)
def test_a_rebinding_with_no_ambiguous_read_still_translates(src: str) -> None:
    assert_all_ok(run_(src))


def test_two_shapes_per_loop_iteration_are_not_refused() -> None:
    src = (
        "import numpy as np\n"
        "def f(a, out):\n"
        "    n = a.shape[0]\n"
        "    for lvl in range(2):\n"
        "        e = np.zeros(n)\n"
        "        for j in range(n):\n"
        "            e[j] = a[j] + lvl\n"
        "        s = 0.0\n"
        "        for j in range(n):\n"
        "            s = s + e[j]\n"
        "        e = np.zeros(2 * n)\n"
        "        for j in range(2 * n):\n"
        "            e[j] = s\n"
        "        out[lvl] = e[0]\n"
    )
    assert_all_ok(run_(src))


# holes found by review of the first fix; each was CONFIRMED before being closed These drive the PASS directly instead
# of emitting and running.

SHAPES = {"a": ["n"], "out": ["n"]}


def lower_(body: str) -> None:
    ssa_rename_reassigned(ast.parse("import numpy as np\n" + body), dict(SHAPES))


def test_starred_and_nested_unpacking_are_recognised_as_kills() -> None:
    for target in ("first, *e = a", "(first, (e, second)) = a", "[e, second] = a"):
        lower_(f"""
def k(a, out, n, m, T):
    e = np.zeros((n,))
    for t in range(T):
        {target}
        out[t] = e[0]
        e = np.zeros((m,))
        e[0] = 1.0
""")
