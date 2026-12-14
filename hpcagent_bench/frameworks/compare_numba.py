# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast threaded Numba path for host float32/float64 array comparison (:func:`hpcagent_bench.frameworks.utilities.compare_arrays`).

Replaces dozens of chunked NumPy passes over multi-GB arrays with two streaming passes (nonfinite/peak, then band +
strict-small L2/sign) on the shared :func:`hpcagent_bench.support.counter_rng_numba.pool` threads, allocating zero
full-size temporaries. Any nonfinite mismatch falls back to :func:`utilities.nonfinite_mismatch` for its message."""

import math
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from hpcagent_bench.strict_small import L2Sums, SignMismatches
from hpcagent_bench.support import counter_rng_numba

__all__ = [
    "FAST_MIN_SIZE",
    "BandStrictScan",
    "scan_band_and_strict",
    "scan_band_strict_kernel",
    "scan_nonfinite_and_peak",
    "scan_nonfinite_peak_kernel",
]

#: Minimum element count where the Numba streaming path beats plain NumPy overhead.
FAST_MIN_SIZE = 1 << 16
#: Minimum elements per worker slice.
COMPARE_BLOCK = 1 << 20


@numba.njit(nogil=True, cache=True)
def scan_nonfinite_peak_kernel(ce: NDArray[np.floating[Any]], ca: NDArray[np.floating[Any]]) -> tuple[bool, float]:
    """Check NaN/Inf positions and Inf signs while finding ``max(|ce|)`` over elements finite on both sides."""
    scale = 0.0
    for i in range(ce.size):
        ev = float(ce[i])
        av = float(ca[i])
        e_nan = math.isnan(ev)
        a_nan = math.isnan(av)
        if e_nan != a_nan:
            return True, 0.0
        if e_nan:
            continue
        e_inf = math.isinf(ev)
        a_inf = math.isinf(av)
        if e_inf != a_inf:
            return True, 0.0
        if e_inf:
            if (ev > 0.0) != (av > 0.0):
                return True, 0.0
            continue
        ae = -ev if ev < 0.0 else ev
        if ae > scale:
            scale = ae
    return False, scale


@numba.njit(nogil=True, cache=True)
def scan_band_strict_kernel(
    ce: NDArray[np.floating[Any]],
    ca: NDArray[np.floating[Any]],
    rtol: float,
    atol: float,
    unit: float,
    do_l2: bool,
    do_sign: bool,
    sign_threshold: float,
) -> tuple[bool, float, int, float, int, float, float, int, int]:
    """Single streaming pass computing relative error, band violations, worst offender, L2 sums and sign flips."""
    max_err = 0.0
    off_count = 0
    worst_margin = -math.inf
    worst_idx = 0
    ref_sq = 0.0
    err_sq = 0.0
    flips = 0
    first_flip = -1
    for i in range(ce.size):
        ev = float(ce[i])
        av = float(ca[i])
        if math.isfinite(ev) and math.isfinite(av):
            ae = -ev if ev < 0.0 else ev
            diff = av - ev
            adiff = -diff if diff < 0.0 else diff
            if atol <= 0.0 and ev == av:
                rel = 0.0
            else:
                denom = ae if ae > atol else atol
                if denom == 0.0:
                    return False, 0.0, 0, -math.inf, 0, 0.0, 0.0, 0, -1
                rel = adiff / denom
            if not math.isfinite(rel):
                return False, 0.0, 0, -math.inf, 0, 0.0, 0.0, 0, -1
            if rel > max_err:
                max_err = rel
            tol = atol + rtol * ae
            in_band = adiff <= tol
            if not in_band:
                off_count += 1
                margin = adiff - tol
                if margin > worst_margin:
                    worst_margin = margin
                    worst_idx = i
            if do_l2:
                re_u = ae / unit
                ref_sq += re_u * re_u
                if in_band:
                    de_u = adiff / unit
                    err_sq += de_u * de_u
            if do_sign and in_band and ae > sign_threshold:
                se = 1 if ev > 0.0 else (-1 if ev < 0.0 else 0)
                sa = 1 if av > 0.0 else (-1 if av < 0.0 else 0)
                if se != sa:
                    if first_flip < 0:
                        first_flip = i
                    flips += 1
    return True, max_err, off_count, worst_margin, worst_idx, ref_sq, err_sq, flips, first_flip


class BandStrictScan(NamedTuple):
    """Merged result of :func:`scan_band_and_strict` across all slices."""

    finite: bool
    max_err: float
    off_count: int
    worst_margin: float
    worst: int
    l2: L2Sums
    signs: SignMismatches


def scan_nonfinite_and_peak(flat_e: np.ndarray, flat_a: np.ndarray) -> tuple[bool, float]:
    """Run :func:`scan_nonfinite_peak_kernel` across slices; returns ``(any_mismatch, finite_inf_norm)``."""
    workers = counter_rng_numba.default_threads()
    ranges = counter_rng_numba.blocks(int(flat_e.size), COMPARE_BLOCK, workers)
    if len(ranges) <= 1:
        bad, scale = scan_nonfinite_peak_kernel(flat_e, flat_a)
        return bool(bad), float(scale)
    pool = counter_rng_numba.pool(workers)
    futures = [
        pool.submit(scan_nonfinite_peak_kernel, flat_e[start:stop], flat_a[start:stop]) for start, stop in ranges
    ]
    scale = 0.0
    for future in futures:
        bad, part_scale = future.result()
        if bad:
            return True, 0.0
        if part_scale > scale:
            scale = float(part_scale)
    return False, scale


def scan_band_and_strict(
    flat_e: np.ndarray,
    flat_a: np.ndarray,
    *,
    rtol: float,
    atol: float,
    scale: float,
    do_l2: bool,
    do_sign: bool,
    sign_threshold: float,
) -> BandStrictScan:
    """Run :func:`scan_band_strict_kernel` across slices and fold results in deterministic slice order."""
    unit = scale if scale > 0.0 else 1.0
    workers = counter_rng_numba.default_threads()
    ranges = counter_rng_numba.blocks(int(flat_e.size), COMPARE_BLOCK, workers)
    if len(ranges) <= 1:
        finite, max_err, off_count, worst_margin, worst_idx, ref_sq, err_sq, flips, first_flip = (
            scan_band_strict_kernel(flat_e, flat_a, rtol, atol, unit, do_l2, do_sign, sign_threshold)
        )
        return BandStrictScan(
            bool(finite),
            float(max_err),
            int(off_count),
            float(worst_margin),
            int(worst_idx),
            L2Sums(scale, float(ref_sq), float(err_sq)),
            SignMismatches(int(flips), int(first_flip)),
        )
    pool = counter_rng_numba.pool(workers)
    futures = [
        pool.submit(
            scan_band_strict_kernel,
            flat_e[start:stop],
            flat_a[start:stop],
            rtol,
            atol,
            unit,
            do_l2,
            do_sign,
            sign_threshold,
        )
        for start, stop in ranges
    ]
    max_err = 0.0
    off_count = 0
    worst_margin = -math.inf
    worst = 0
    l2 = L2Sums(scale, 0.0, 0.0)
    signs = SignMismatches(0, -1)
    for (start, _stop), future in zip(ranges, futures, strict=True):
        finite, part_err, part_off, part_margin, part_worst, ref_sq, err_sq, flips, first_flip = future.result()
        if not finite:
            return BandStrictScan(False, 0.0, 0, -math.inf, 0, l2, signs)
        if part_err > max_err:
            max_err = float(part_err)
        off_count += int(part_off)
        if part_off and part_margin > worst_margin:
            worst_margin = float(part_margin)
            worst = start + int(part_worst)
        l2 = l2.plus(L2Sums(scale, float(ref_sq), float(err_sq)))
        signs = signs.plus(SignMismatches(int(flips), int(first_flip)), start)
    return BandStrictScan(True, max_err, off_count, worst_margin, worst, l2, signs)
