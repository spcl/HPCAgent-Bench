# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU numba implementation of :mod:`counter_rng` matching the array-API reference bit for bit.

Draws fill flat output arrays from flat index ``first``. Plain ``njit(nogil=True)`` kernels run on a
``ThreadPoolExecutor`` rather than numba's ``prange``: a launched numba parallel pool would break forking
of numba grading children and map its own OpenMP runtime beside the process context's.
"""

import concurrent.futures
import os
from collections.abc import Callable
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from hpcagent_bench import osinfo
from hpcagent_bench.support import counter_rng as reference

__all__ = [
    "ABS_MAX_BLOCK",
    "AFFINE_TILE",
    "BLOCK",
    "BUCKETS",
    "BUCKET_SHIFT",
    "CENTRE",
    "GAMMA",
    "MIX_SHIFT_1",
    "MIX_SHIFT_2",
    "MIX_SHIFT_3",
    "MULTIPLIER_1",
    "MULTIPLIER_2",
    "NORMAL_BLOCK",
    "ONE",
    "PIECE_MASK",
    "PIECE_SHIFT_1",
    "PIECE_SHIFT_2",
    "POOLS",
    "SCALE_21",
    "WORDS",
    "abs_max",
    "abs_max_kernel",
    "blocks",
    "bucket_count_kernel",
    "bucket_scatter_kernel",
    "default_threads",
    "hashed",
    "integers",
    "integers_kernel",
    "normal",
    "normal_affine",
    "normal_kernel",
    "permutation",
    "pool",
    "run",
    "uniform",
    "uniform_affine",
    "uniform_kernel",
]

#: The fewest elements a thread is given: below it a call is not worth the hand-off to another thread.
BLOCK = 1 << 19
#: The same for the normal draw, whose four hashes per element make a thread's range four times the work.
NORMAL_BLOCK = BLOCK >> 2
#: Tile size (elements) for in-place affine scaling per thread so the written slice stays L2-hot.
AFFINE_TILE = 1 << 16
#: The fewest elements a thread scans in :func:`abs_max`.
ABS_MAX_BLOCK = 1 << 20
#: :func:`permutation` splits its keys by their top 10 bits: a bucket of a 10**8 element draw fits in the L2 cache.
BUCKET_SHIFT = np.uint64(reference.WORD_BITS - 10)
BUCKETS = 1 << 10

GAMMA = np.uint64(reference.GAMMA)
MULTIPLIER_1 = np.uint64(reference.MULTIPLIER_1)
MULTIPLIER_2 = np.uint64(reference.MULTIPLIER_2)
ONE = np.uint64(1)
MIX_SHIFT_1 = np.uint64(reference.MIX_SHIFT_1)
MIX_SHIFT_2 = np.uint64(reference.MIX_SHIFT_2)
MIX_SHIFT_3 = np.uint64(reference.MIX_SHIFT_3)
PIECE_SHIFT_1 = np.uint64(reference.PIECE_BITS)
PIECE_SHIFT_2 = np.uint64(2 * reference.PIECE_BITS)
PIECE_MASK = np.uint64(reference.PIECE_MASK)
WORDS = np.uint64(reference.NORMAL_WORDS)
#: The normal draw's unit and centre: the reference's own, so the bits match.
SCALE_21 = reference.NORMAL_SCALE
CENTRE = reference.NORMAL_CENTRE


@numba.njit(inline="always", cache=True)
def hashed(index: np.uint64, key: np.uint64) -> np.uint64:
    """splitmix64 output at ``index`` of the sequence ``key`` starts."""
    state = (index + ONE) * GAMMA + key
    state ^= state >> MIX_SHIFT_1
    state *= MULTIPLIER_1
    state ^= state >> MIX_SHIFT_2
    state *= MULTIPLIER_2
    return state ^ (state >> MIX_SHIFT_3)


@numba.njit(nogil=True, cache=True)
def uniform_kernel(
    out: NDArray[np.floating[Any]], first: np.uint64, key: np.uint64, shift: np.uint64, scale: float
) -> None:
    """Fill ``out`` with uniform draws from the counter hash."""
    for position in range(out.size):
        out[position] = (hashed(first + np.uint64(position), key) >> shift) * scale


@numba.njit(nogil=True, cache=True)
def normal_kernel(out: NDArray[np.floating[Any]], first: np.uint64, key: np.uint64) -> None:
    """Fill ``out`` with approximately normal draws: a centred sum of hashed pieces."""
    for position in range(out.size):
        base = (first + np.uint64(position)) * WORDS
        total = np.uint64(0)
        for word in range(reference.NORMAL_WORDS):
            value = hashed(base + np.uint64(word), key)
            total += value & PIECE_MASK
            total += (value >> PIECE_SHIFT_1) & PIECE_MASK
            total += (value >> PIECE_SHIFT_2) & PIECE_MASK
        out[position] = total * SCALE_21 - CENTRE


@numba.njit(nogil=True, cache=True)
def integers_kernel(out: NDArray[np.int64], first: np.uint64, key: np.uint64, bound: np.uint64) -> None:
    """Fill ``out`` with integers below ``bound`` from the counter hash."""
    for position in range(out.size):
        out[position] = hashed(first + np.uint64(position), key) % bound


@numba.njit(nogil=True, cache=True)
def mul_inplace(tile: NDArray[np.float64], scale: float) -> None:
    """Multiply ``tile`` in place by ``scale`` without acquiring the GIL."""
    for position in range(tile.size):
        tile[position] = tile[position] * scale


@numba.njit(nogil=True, cache=True)
def add_inplace(tile: NDArray[np.float64], offset: float) -> None:
    """Add ``offset`` in place to ``tile`` without acquiring the GIL (separate kernel prevents FMA contraction)."""
    for position in range(tile.size):
        tile[position] = tile[position] + offset


@numba.njit(nogil=True, cache=True)
def abs_max_kernel(values: NDArray[np.floating[Any]]) -> float:
    """Largest ``|values[i]|`` (``nan`` if any element is NaN, ``0.0`` when empty), without allocating."""
    peak = 0.0
    for position in range(values.size):
        entry = float(values[position])
        if entry != entry:
            return entry
        magnitude = -entry if entry < 0.0 else entry
        if magnitude > peak:
            peak = magnitude
    return peak


@numba.njit(nogil=True, cache=True)
def bucket_count_kernel(counts: NDArray[np.int64], first: int, stop: int, key: np.uint64) -> None:
    """Add to ``counts`` how many hashes of the indices ``first`` to ``stop`` fall in each bucket."""
    for index in range(first, stop):
        counts[hashed(np.uint64(index), key) >> BUCKET_SHIFT] += 1


@numba.njit(nogil=True, cache=True)
def bucket_scatter_kernel(
    keys: NDArray[np.uint64], order: NDArray[np.int64], slots: NDArray[np.int64], first: int, stop: int, key: np.uint64
) -> None:
    """Write the hash and the index of ``first`` to ``stop`` to the next slot of its bucket (``slots`` advances)."""
    for index in range(first, stop):
        value = hashed(np.uint64(index), key)
        bucket = value >> BUCKET_SHIFT
        slot = slots[bucket]
        keys[slot] = value
        order[slot] = index
        slots[bucket] = slot + 1


def default_threads() -> int:
    """The CPUs the pools of the calling thread run on."""
    return len(osinfo.pool_cpus())


#: One executor per process, thread count and CPUs, kept for the life of the process: starting a hundred threads costs
#: more than filling a small array. Keyed by pid because a forked child (the judge's grading children) inherits
#: the dict but none of the threads, and an executor that believes it has idle ones would never run its work.
POOLS: dict[tuple[int, int, frozenset[int]], concurrent.futures.ThreadPoolExecutor] = {}


def pool(workers: int) -> concurrent.futures.ThreadPoolExecutor:
    """This process's thread pool of ``workers`` threads, on the CPUs of the calling thread's grading slot
    (:func:`osinfo.confine_pools`): a neighbour slot may be timing on the others."""
    cpus = osinfo.pool_cpus()
    key = (os.getpid(), workers, cpus)
    if key not in POOLS:
        POOLS[key] = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="counter-rng",
            initializer=os.sched_setaffinity,
            initargs=(0, cpus),
        )
    return POOLS[key]


def blocks(count: int, block: int, threads: int) -> list[tuple[int, int]]:
    """``(start, stop)`` ranges of equal size, one per thread, none shorter than ``block`` elements (fewer ranges for
    a small array): every range is one call, because each call re-takes the GIL and many small ones cost more
    than they balance."""
    if not count:
        return []
    units = max(1, min(-(-count // block), threads))
    step = -(-count // units)
    return [(start, min(start + step, count)) for start in range(0, count, step)]


def run(
    kernel: Callable[..., None], out: np.ndarray, first: int, arguments: tuple, block: int, threads: int | None
) -> np.ndarray:
    """``kernel(out[start:stop], first + start, *arguments)`` over the ranges of the flat ``out``, on threads."""
    flat = out.reshape(-1)
    workers = threads or default_threads()
    ranges = blocks(flat.size, block, workers)
    if len(ranges) == 1:
        kernel(flat, np.uint64(first), *arguments)
        return out
    futures = [
        pool(workers).submit(kernel, flat[start:stop], np.uint64(first + start), *arguments) for start, stop in ranges
    ]
    for future in futures:
        future.result()
    return out


def uniform(
    out: np.ndarray, first: int, seed: int, stream: int, block: int = BLOCK, threads: int | None = None
) -> np.ndarray:
    """Fill the float32 or float64 ``out`` with the uniform draw of the flat indices ``first`` onward."""
    mantissa = reference.mantissa_bits(out.dtype)
    arguments = (np.uint64(reference.key(seed, stream)), np.uint64(reference.WORD_BITS - mantissa), 0.5**mantissa)
    return run(uniform_kernel, out, first, arguments, block, threads)


def normal(
    out: np.ndarray, first: int, seed: int, stream: int, block: int = NORMAL_BLOCK, threads: int | None = None
) -> np.ndarray:
    """Fill the float32 or float64 ``out`` with the normal draw of the flat indices ``first`` onward."""
    return run(normal_kernel, out, first, (np.uint64(reference.key(seed, stream)),), block, threads)


def run_affine(
    kernel: Callable[..., None],
    out: np.ndarray,
    first: int,
    arguments: tuple,
    offset: float,
    scale: float,
    block: int,
    threads: int | None,
) -> np.ndarray:
    """Fill ``out`` with ``offset + scale * kernel(...)`` in cache-hot tiles per thread: zero extra array
    allocations and bit-identical to numpy's separate multiply and add (no FMA contraction across architectures)."""
    flat = out.reshape(-1)
    workers = threads or default_threads()
    ranges = blocks(flat.size, block, workers)

    def fill_range(start: int, stop: int) -> None:
        for tile_start in range(start, stop, AFFINE_TILE):
            tile_stop = min(tile_start + AFFINE_TILE, stop)
            tile = flat[tile_start:tile_stop]
            kernel(tile, np.uint64(first + tile_start), *arguments)
            mul_inplace(tile, scale)
            add_inplace(tile, offset)

    if len(ranges) == 1:
        fill_range(*ranges[0])
        return out
    futures = [pool(workers).submit(fill_range, start, stop) for start, stop in ranges]
    for future in futures:
        future.result()
    return out


def uniform_affine(
    out: np.ndarray,
    first: int,
    seed: int,
    stream: int,
    low: float,
    high: float,
    block: int = BLOCK,
    threads: int | None = None,
) -> np.ndarray:
    """Fill the float64 ``out`` with ``low + (high - low) * u`` in place, bit-identical to the numpy expression."""
    mantissa = reference.mantissa_bits(out.dtype)
    arguments = (np.uint64(reference.key(seed, stream)), np.uint64(reference.WORD_BITS - mantissa), 0.5**mantissa)
    return run_affine(uniform_kernel, out, first, arguments, float(low), float(high) - float(low), block, threads)


def normal_affine(
    out: np.ndarray,
    first: int,
    seed: int,
    stream: int,
    loc: float,
    scale: float,
    block: int = NORMAL_BLOCK,
    threads: int | None = None,
) -> np.ndarray:
    """Fill the float64 ``out`` with ``loc + scale * z`` in place, bit-identical to the numpy expression."""
    arguments = (np.uint64(reference.key(seed, stream)),)
    return run_affine(normal_kernel, out, first, arguments, float(loc), float(scale), block, threads)


def abs_max(values: np.ndarray, block: int = ABS_MAX_BLOCK, threads: int | None = None) -> float:
    """``float(abs(values).max())`` for a contiguous float32/float64 array in parallel with zero allocations."""
    flat = values.reshape(-1)
    if flat.size == 0:
        return 0.0
    workers = threads or default_threads()
    ranges = blocks(flat.size, block, workers)
    if len(ranges) == 1:
        return float(abs_max_kernel(flat))
    futures = [pool(workers).submit(abs_max_kernel, flat[start:stop]) for start, stop in ranges]
    peak = 0.0
    for future in futures:
        part = float(future.result())
        if part != part:
            return part
        if part > peak:
            peak = part
    return peak


def integers(
    out: np.ndarray, first: int, seed: int, bound: int, stream: int, block: int = BLOCK, threads: int | None = None
) -> np.ndarray:
    """Fill the int64 ``out`` with the integer draw below ``bound`` of the flat indices ``first`` onward."""
    arguments = (np.uint64(reference.key(seed, stream)), np.uint64(bound))
    return run(integers_kernel, out, first, arguments, block, threads)


def permutation(
    count: int, seed: int, stream: int, block: int = BLOCK, threads: int | None = None
) -> NDArray[np.int64]:
    """The indices below ``count`` in the order of their hashes. The hash is a bijection, so no two keys are equal and
    every correct sort returns this one array."""
    workers = threads or default_threads()
    ranges = blocks(count, block, workers)
    if len(ranges) < 2:
        return np.argsort(reference.bits(np.arange(count, dtype=np.uint64), seed, stream))
    key = np.uint64(reference.key(seed, stream))
    keys, order = np.empty(count, dtype=np.uint64), np.empty(count, dtype=np.int64)
    counts = np.zeros((len(ranges), BUCKETS), dtype=np.int64)

    def on_ranges(kernel: Callable[[NDArray[np.int64], int, int], None], per_range: NDArray[np.int64]) -> None:
        for future in [pool(workers).submit(kernel, own, *part) for own, part in zip(per_range, ranges, strict=True)]:
            future.result()

    on_ranges(lambda own, start, stop: bucket_count_kernel(own, start, stop, key), counts)
    # Bucket by bucket, and inside a bucket range by range: every range writes to slots of its own.
    ends = np.cumsum(counts.T).reshape(BUCKETS, len(ranges))
    slots = np.ascontiguousarray((ends - counts.T).T)
    on_ranges(lambda own, start, stop: bucket_scatter_kernel(keys, order, own, start, stop, key), slots)
    edges = [0, *ends[:, -1].tolist()]

    def sort_bucket(bucket: int) -> None:
        inside = slice(edges[bucket], edges[bucket + 1])
        order[inside] = order[inside][np.argsort(keys[inside])]

    for future in [pool(workers).submit(sort_bucket, bucket) for bucket in range(BUCKETS)]:
        future.result()
    return order
