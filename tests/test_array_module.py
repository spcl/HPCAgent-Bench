# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-array reductions of device arrays (support/array_module.py)."""

import types
from collections.abc import Callable

import numpy as np
import pytest

from hpcagent_bench.support import array_module
from hpcagent_bench.support.array_module import REDUCED_ROW, reduced


@pytest.mark.parametrize("size", [1, REDUCED_ROW, REDUCED_ROW + 1, 5 * REDUCED_ROW, 5 * REDUCED_ROW + 17])
def test_a_device_reduction_gives_the_plain_answer_and_no_block_reduces_more_than_a_row(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """One thread block reduced the whole array: every value domain and every comparison of a large device array waited a
    second for it."""
    monkeypatch.setattr(array_module, "module_of", lambda unused: types.SimpleNamespace(concatenate=np.concatenate))
    values = np.random.default_rng(3).integers(-1000, 1000, size=size).astype(np.float64)
    for at in (0, size // 2, size - 1):
        values[at] = 5000.0 + at

    def in_blocks(reduce: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
        def one(block: np.ndarray, **kwargs: object) -> np.ndarray:
            assert block.shape[-1] <= REDUCED_ROW
            return reduce(block, **kwargs)

        return one

    for name in ("max", "min", "sum"):
        plain = getattr(np, name)
        assert reduced(in_blocks(plain), values) == plain(values)
    late = np.arange(size) == size - 1
    assert (reduced(in_blocks(np.any), late), reduced(in_blocks(np.all), ~late)) == (True, False)
    assert reduced(in_blocks(np.sum), late) == 1
