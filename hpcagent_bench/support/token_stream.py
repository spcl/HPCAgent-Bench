# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Variable-length token input streams for finite-state kernel initializers, in whole-array operations."""

from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["concatenated"]


def concatenated(
    tokens: NDArray[Any], lengths: NDArray[Any], ids: NDArray[Any], n: int, xp: ModuleType = np
) -> NDArray[Any]:
    """The first ``n`` elements of the rows ``tokens[ids[i], :lengths[ids[i]]]`` laid end to end.
    ``lengths`` must be at least 1 and ``ids`` must cover ``n`` elements."""
    lens = lengths[ids]
    ends = xp.cumsum(lens)
    if int(ends[-1]) < n:
        raise ValueError(f"concatenated: {len(ids)} tokens cover {int(ends[-1])} elements, {n} requested")
    kept = int(xp.searchsorted(ends, n)) + 1
    ids, lens, ends = ids[:kept], lens[:kept], ends[:kept]
    owner = xp.repeat(xp.arange(kept, dtype=np.int64), lens)[:n]
    offset = xp.arange(n, dtype=np.int64) - (ends - lens)[owner]
    return tokens[ids[owner], offset].astype(np.int64)
