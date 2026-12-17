# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A validation band must be satisfiable by two correct implementations. ``numpy.isclose`` passes when
``|a - b| <= atol + rtol * |b|``."""

import numpy as np
import pytest

from hpcagent_bench.precision import (
    TOLERANCE_MATRIX,
    Precision,
    atol_below_one_ulp,
    derived_band,
    machine_eps,
    numpy_dtype,
    safe_max,
)


def test_every_band_is_satisfiable() -> None:
    """No format's ``atol`` is finer than one ULP of that format. The check is generated from :class:`Precision`
    itself, so a format added tomorrow is covered without anyone extending a list here."""
    unsatisfiable = atol_below_one_ulp()
    assert not unsatisfiable, (
        "these bands demand agreement finer than the format can represent, so no pair of "
        "correct implementations can pass them: "
        + ", ".join(
            f"{p.value}: atol={atol:g} < eps={eps:g}"
            for p, (atol, eps) in sorted(unsatisfiable.items(), key=lambda kv: kv[0].value)
        )
    )


def test_derived_band_never_falls_below_one_ulp() -> None:
    """The invariant holds for an UNLISTED format too. ``derived_band`` is what a new precision gets before anyone
    tunes it, and its ``rtol * 1e-2`` rule alone goes below one ULP as soon as the mantissa is short."""
    for precision in Precision:
        band = derived_band(precision)
        eps = machine_eps(precision)
        assert band.atol >= eps, f"{precision.value}: derived atol {band.atol:g} is below one ULP ({eps:g})"


@pytest.mark.parametrize("precision", list(Precision), ids=lambda p: p.value)
def test_a_one_ulp_disagreement_passes_the_band_at_zero_and_in_every_binade(precision: Precision) -> None:
    """The end the invariant exists for: perturb a value by one ULP of its own format and the band still accepts it."""
    rtol, atol = TOLERANCE_MATRIX[precision].as_tuple()
    dtype = numpy_dtype(precision)
    one_ulp = float(np.asarray([machine_eps(precision)], dtype=dtype)[0])
    assert np.isclose(one_ulp, 0.0, rtol=rtol, atol=atol), (
        f"{precision.value}: a reference of 0.0 against a candidate one ULP away ({one_ulp:g}) "
        f"fails its own band (rtol={rtol:g}, atol={atol:g}) -- unsatisfiable"
    )
    top = min(safe_max(precision), 1e30)
    exponent = -6
    while 2.0**exponent <= top:
        # At the bottom of a binade the next representable value up is one eps of the binade's base away.
        here = np.asarray([2.0**exponent, 2.0**exponent * (1.0 + machine_eps(precision))], dtype=dtype)
        a, b = float(here[0]), float(here[1])
        assert a != b, f"{precision.value}: no neighbour above {a:g}"
        for ref, got in ((a, b), (b, a)):
            assert abs(got - ref) <= atol + rtol * abs(ref), (
                f"{precision.value}: {got:g} vs reference {ref:g} (one ULP) fails rtol={rtol:g}, atol={atol:g}"
            )
        exponent += 1
