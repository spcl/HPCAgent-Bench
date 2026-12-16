# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Coverage ratchet: every numpy op Fortran HAS an intrinsic for must reach it.

Fortran's intrinsics are the compiler's own -- vectorized, and self-documenting where a loop nest is
anonymous. The default lowering expands a numpy call to loops for EVERY backend, which is the only
choice C has and throws the intrinsic away in Fortran. This file is the standing list of which ops
have crossed over and which have not.

``KNOWN_NOT_YET_INTRINSIC`` is the backlog, and every entry carries the REASON it is still a loop.
Two kinds live in it and they are not the same:

* a semantics disagreement -- ``MAXVAL`` does not propagate NaN where ``np.max`` does. These are not
  backlog at all; emitting the intrinsic would be a wrong answer. Removing such an entry requires a
  NaN-faithful spelling, not just a claim.
* a missing rendering -- nothing is wrong, the work is simply not done.

The dict may only SHRINK. An op that starts reaching its intrinsic and is still listed fails here,
so the list cannot rot into a description of the past.
"""

from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from hpcagent_bench.translators.numpyto_fortran.intrinsics import renders_natively
from tests.translators import op_oracle as oo

A2 = ({"a": "(N, M)", "out": "(N,)"}, {"N": 6, "M": 4})
V1 = ({"v": "(N,)", "out": "(N,)"}, {"N": 6})

#: op -> why it is not an intrinsic yet. EMPTY is the goal; an entry is a claim about Fortran or
#: about this backend, not a shrug.
KNOWN_NOT_YET_INTRINSIC = {
    "max": "MAXVAL does not propagate NaN; np.max does. Needs a NaN-faithful spelling, not a claim.",
    "min": "MINVAL does not propagate NaN; np.min does.",
    "maximum": "MAX is elementwise but has the same NaN disagreement.",
    "minimum": "MIN is elementwise but has the same NaN disagreement.",
    "argmax": "MAXLOC is claimable now that the 1-based shift is emitted; the claim is not wired.",
    "argmin": "MINLOC, same as argmax.",
    "count_nonzero": "COUNT returns an integer into a temp declared real; needs result-dtype plumbing.",
    "dot": "DOT_PRODUCT / MATMUL by operand rank; not wired.",
    "inner": "DOT_PRODUCT for the rank-1 case; the rank-2 case is a @ b.T, not a @ b.",
    "vdot": "DOT_PRODUCT conjugates its first argument, which matches vdot only for real operands.",
    "roll": "CSHIFT, with the shift NEGATED -- numpy rolls toward higher indices, CSHIFT toward lower.",
    "where": "MERGE is rendered, but the claim only fires when both branches are float Names.",
    "ceil": "Fortran CEILING returns INTEGER; numpy ceil returns a float, so it needs a REAL() wrap.",
    "floor": (
        "Fortran FLOOR returns INTEGER: an inf, a NaN or |x| >= 2**63 has no INTEGER floor, where np.floor returns "
        "the float itself. Spelled by the AINT adjust (numpyto_fortran/emit.py), which needs no guard."
    ),
    "all": "Lowered to a flag loop with an early clear; ALL over the mask array is not wired.",
    "any": "Lowered to a flag loop with an early set; ANY over the mask array is not wired.",
    "transpose": "Lowered to a copy nest into a temporary; TRANSPOSE is not wired.",
    "matmul": "MATMUL; lowering loop-lowers @ uniformly for every backend.",
    "tensordot": "MATMUL after RESHAPE where the axes pair up.",
    "moveaxis": "Lowers to loops for every backend now; the Fortran RESHAPE form is not wired.",
}

CASES = {
    "sum": ("SUM", "    s = np.sum(a)\n    out[:] = a[:, 0] * s\n", A2),
    "prod": ("PRODUCT", "    s = np.prod(a)\n    out[:] = a[:, 0] * s\n", A2),
    "mean": ("SUM", "    s = np.mean(a)\n    out[:] = a[:, 0] * s\n", A2),
    "max": ("MAXVAL", "    s = np.max(a)\n    out[:] = a[:, 0] * s\n", A2),
    "min": ("MINVAL", "    s = np.min(a)\n    out[:] = a[:, 0] * s\n", A2),
    "argmax": ("MAXLOC", "    s = np.argmax(v)\n    out[:] = v * s\n", V1),
    "argmin": ("MINLOC", "    s = np.argmin(v)\n    out[:] = v * s\n", V1),
    "all": ("ALL", "    s = np.all(a > 0.0)\n    out[:] = a[:, 0] * s\n", A2),
    "any": ("ANY", "    s = np.any(a > 0.0)\n    out[:] = a[:, 0] * s\n", A2),
    "count_nonzero": ("COUNT", "    s = np.count_nonzero(a)\n    out[:] = a[:, 0] * s\n", A2),
    "linalg.norm": ("NORM2", "    s = np.linalg.norm(a)\n    out[:] = a[:, 0] * s\n", A2),
    "dot": ("DOT_PRODUCT", "    s = np.dot(v, v)\n    out[:] = v * s\n", V1),
    "inner": ("DOT_PRODUCT", "    s = np.inner(v, v)\n    out[:] = v * s\n", V1),
    "vdot": ("DOT_PRODUCT", "    s = np.vdot(v, v)\n    out[:] = v * s\n", V1),
    "transpose": (
        "TRANSPOSE",
        "    c = np.transpose(a)\n    out[:] = c[0, :] * 2.0\n",
        ({"a": "(N, N)", "out": "(N,)"}, {"N": 6}),
    ),
    "reshape": (
        "RESHAPE",
        "    c = np.reshape(a, (M, N))\n    out[:] = c[0, :] * 2.0\n",
        ({"a": "(N, M)", "out": "(N,)"}, {"N": 6, "M": 6}),
    ),
    "roll": ("CSHIFT", "    c = np.roll(v, 2)\n    out[:] = c * 2.0\n", V1),
    "where": ("MERGE", "    out[:] = np.where(v > 0.0, v, -v)\n", V1),
    "abs": ("ABS", "    out[:] = np.abs(v)\n", V1),
    "sqrt": ("SQRT", "    out[:] = np.sqrt(v * v)\n", V1),
    "exp": ("EXP", "    out[:] = np.exp(v)\n", V1),
    "log": ("LOG", "    out[:] = np.log(v * v + 1.0)\n", V1),
    "sin": ("SIN", "    out[:] = np.sin(v)\n", V1),
    "cos": ("COS", "    out[:] = np.cos(v)\n", V1),
    "tanh": ("TANH", "    out[:] = np.tanh(v)\n", V1),
    "floor": ("FLOOR", "    out[:] = np.floor(v)\n", V1),
    "ceil": ("CEILING", "    out[:] = np.ceil(v)\n", V1),
    "sign": ("SIGN", "    out[:] = np.sign(v)\n", V1),
    "maximum": ("MAX", "    out[:] = np.maximum(v, 0.0)\n", V1),
    "minimum": ("MIN", "    out[:] = np.minimum(v, 0.0)\n", V1),
    "hypot": ("HYPOT", "    out[:] = np.hypot(v, v)\n", V1),
    "arctan2": ("ATAN2", "    out[:] = np.arctan2(v, v)\n", V1),
    "fmod": ("MOD", "    out[:] = np.fmod(v, 2.0)\n", V1),
    "erf": ("ERF", "    out[:] = np.erf(v)\n", V1),
    "erfc": ("ERFC", "    out[:] = np.erfc(v)\n", V1),
    "matmul": ("MATMUL", "    c = a @ a\n    out[:] = c[0, :] * 2.0\n", ({"a": "(N, N)", "out": "(N,)"}, {"N": 6})),
    "tensordot": (
        "MATMUL",
        "    c = np.tensordot(a, a, axes=([1], [1]))\n    out[:] = c[0, :] * 2.0\n",
        ({"a": "(N, M)", "out": "(N,)"}, {"N": 6, "M": 4}),
    ),
    "flip": ("(", "    c = np.flip(v)\n    out[:] = c * 2.0\n", V1),
    "moveaxis": (
        "RESHAPE",
        "    c = np.moveaxis(a, 0, 1)\n    out[:] = c[0, :] * 2.0\n",
        ({"a": "(N, M)", "out": "(M,)"}, {"N": 6, "M": 4}),
    ),
    "cumsum": (None, "    c = np.cumsum(v)\n    out[:] = c * 2.0\n", V1),
    "sort": (None, "    c = np.sort(v)\n    out[:] = c * 2.0\n", V1),
}


def emitted(body: str, spec: tuple[dict[str, str], dict[str, int]]) -> str:
    shapes, syms = spec
    args = [k for k in shapes if k != "out"]
    src = "import numpy as np\ndef f(" + ", ".join([*args, "out"]) + "):\n" + body
    return emit_fortran(
        lower(oo.parse_source(src, "f", args, ["out"], shapes, syms), native_call=renders_natively), fn_name="f"
    )


def reaches_intrinsic(name: str) -> bool:
    want, body, spec = CASES[name]
    if want is None:
        return False
    try:
        text = emitted(body, spec)
    except NotImplementedError:
        return False
    # Code only: the emitter's provenance comments (``! numpy: np.floor(v)``) name the numpy call, and matched it.
    code = "\n".join(line.split("!", 1)[0] for line in text.splitlines())
    return (want + "(") in code.upper()


def test_every_covered_op_still_reaches_its_intrinsic() -> None:
    """The ops that HAVE crossed over stay crossed over."""
    covered = [
        n for n, (want, unused, unused) in CASES.items() if want is not None and n not in KNOWN_NOT_YET_INTRINSIC
    ]
    regressed = [n for n in covered if not reaches_intrinsic(n)]
    assert not regressed, f"stopped reaching their Fortran intrinsic: {regressed}"


def test_the_backlog_only_shrinks() -> None:
    """An op that reaches its intrinsic must be removed from the backlog.

    Without this the dict silently goes stale, and the next reader trusts it.
    """
    stale = [n for n in KNOWN_NOT_YET_INTRINSIC if n in CASES and reaches_intrinsic(n)]
    assert not stale, f"reach their intrinsic now and must leave KNOWN_NOT_YET_INTRINSIC: {stale}"
