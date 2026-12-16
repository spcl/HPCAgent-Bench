# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The JAX adapter's ahead-of-time executable binds by name like the jitted kernel it replaces."""

import inspect

import numpy as np
import pytest

from hpcagent_bench.frameworks.jax_framework import jax_x64, named_executable


def test_the_compiled_kernel_keeps_the_jitted_signature_and_binds_by_name() -> None:
    """A compiled executable takes ``*args, **kwargs``: the adapters refuse that, so the wrapper carries the jitted
    function's parameters and feeds the executable in lowering order whatever order the keywords come in."""
    pytest.importorskip("jax")
    jax = jax_x64()

    @jax.jit
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - 2 * b

    a, b = np.arange(4.0), np.ones(4)
    run = named_executable(kernel.lower(a, b).compile(), kernel, ["a", "b"])
    assert list(inspect.signature(run).parameters) == ["a", "b"]
    np.testing.assert_array_equal(np.asarray(run(b=b, a=a)), a - 2 * b)
