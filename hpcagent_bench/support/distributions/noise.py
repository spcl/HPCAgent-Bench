# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Opt-in input noise: float inputs scaled by ``1 + eps * u``, ``u`` in ``[-1, 1)``.

Select per array (``dist: noise``), per run (``distribution="noise"``), or globally
(``inputs.noise``, :func:`apply_to_inputs`). The counter draw is keyed by seed and array position so
bits match across machines. Results are clipped to the array's interval or peak; zeros and signs stay;
integers, booleans, sparse payloads and structural distributions are untouched.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

from hpcagent_bench.dtypes import compute_view, is_float_dtype
from hpcagent_bench.precision import Precision
from hpcagent_bench.support import counter_rng
from hpcagent_bench.support.array_module import is_array, module_of
from hpcagent_bench.support.distributions import domain as domain_mod
from hpcagent_bench.support.distributions import register_distribution
from hpcagent_bench.support.distributions.conditioning import spec_rng

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from hpcagent_bench.spec import BenchSpec

__all__ = [
    "DEFAULT_EPS",
    "SEED_LIMIT",
    "apply_to_inputs",
    "default_eps",
    "noise",
    "perturb",
]

#: Relative step per format: ~4 ulps for narrow formats, 1e-6 for float64. float8 has none.
DEFAULT_EPS = {"float64": 1e-6, "float32": 1e-5, "float16": 4e-3, "bfloat16": 3e-2}

#: Exclusive upper bound of the 63-bit seed a noise draw takes from the array's generator.
SEED_LIMIT: int = 2**63


def default_eps(dtype: np.typing.DTypeLike) -> float | None:
    """The step ``noise`` uses for ``dtype``, or ``None`` if it has none."""
    return DEFAULT_EPS.get(np.dtype(dtype).name)


def perturb(
    values: np.ndarray,
    seed: int,
    stream: int,
    eps: float | None = None,
    interval: tuple[float, float] | None = None,
) -> np.ndarray:
    """``values * (1 + eps * u)`` for the counter draw ``u`` of ``(seed, stream)``, clipped to ``interval``
    (else ``+-max|values|``); ``eps`` defaults per format, and a format without one is unchanged."""
    step = eps or default_eps(values.dtype)
    if step is None or values.size == 0:
        return values
    wide = compute_view(values)
    xp = module_of(wide) or np
    draw = counter_rng.uniform_field(
        wide.shape, seed, stream, xp, dtype=wide.dtype if wide.dtype == np.float32 else np.float64
    )
    factor = 1.0 + wide.dtype.type(step) * (draw * 2.0 - 1.0).astype(wide.dtype, copy=False)
    result = wide * factor
    peak = float(abs(wide).max())
    low, high = interval if interval is not None else (-peak, peak)
    return result.clip(low, high).astype(values.dtype, copy=False)


@register_distribution("noise")
def noise(shape: tuple[int, ...], precision: Precision, spec: dict[str, Any] | None) -> np.ndarray | dict[str, Any]:
    """The ``base`` distribution (default ``uniform``) perturbed by :func:`perturb`; ``eps`` overrides the
    step and the noise seed comes from the array's own generator."""
    from hpcagent_bench.support import distributions  # the registry imports this module, so not at the top

    spec = dict(spec or {})
    base = str(spec.pop("base", "uniform"))
    eps = float(spec.pop("eps", 0.0))
    values = distributions.get(base)(shape, precision, spec)
    seed = int(spec_rng(spec).integers(0, SEED_LIMIT))
    if not is_array(values) or not is_float_dtype(values.dtype):
        return values
    interval = domain_mod.of(spec)
    return perturb(values, seed, 0, eps or None, interval if isinstance(interval, tuple) else None)


def apply_to_inputs(
    spec: "BenchSpec", data: "MutableMapping[str, Any]", seed: int, eps: float | None = None
) -> list[str]:
    """Perturb in ``data`` every non-structural float array of ``spec.init.output_args``, streamed by its
    position; returns the names perturbed."""
    init = spec.init
    if init is None:
        return []
    touched: list[str] = []
    for stream, name in enumerate(init.output_args):
        value = data.get(name)
        if not is_array(value) or not is_float_dtype(value.dtype):
            continue
        if init.dists.get(name) in domain_mod.STRUCTURAL:
            continue
        interval = domain_mod.of({"domain": init.domains[name]}) if name in init.domains else None
        data[name] = perturb(value, seed, stream, eps, interval if isinstance(interval, tuple) else None)
        touched.append(name)
    return touched
