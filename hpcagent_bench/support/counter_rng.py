# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Counter-based array random generator: each value is a pure splitmix64 hash of ``(seed, stream, index)``,
so numpy and cupy give identical bits and arrays build in blocks. Normals are Irwin-Hall sums (no libm)."""

import math
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

__all__ = [
    "BLOCK",
    "F32_BITS",
    "F64_BITS",
    "GAMMA",
    "MASK",
    "MIX_SHIFT_1",
    "MIX_SHIFT_2",
    "MIX_SHIFT_3",
    "MULTIPLIER_1",
    "MULTIPLIER_2",
    "NORMAL_CENTRE",
    "NORMAL_SCALE",
    "NORMAL_WORDS",
    "PIECES",
    "PIECE_BITS",
    "PIECE_MASK",
    "WORD_BITS",
    "abs_max",
    "accelerator",
    "bits",
    "counter",
    "field",
    "integers",
    "integers_field",
    "key",
    "mantissa_bits",
    "mix",
    "normal",
    "normal_affine_field",
    "normal_field",
    "permutation_field",
    "uniform",
    "uniform_affine_field",
    "uniform_field",
]

WORD_BITS = 64
MASK = (1 << WORD_BITS) - 1
#: splitmix64 finalizer shifts.
MIX_SHIFT_1 = 30
MIX_SHIFT_2 = 27
MIX_SHIFT_3 = 31
#: Uniform draws keep this many top bits of a word (exact in float64/float32).
F64_BITS = 53
F32_BITS = 24
GAMMA = 0x9E3779B97F4A7C15
MULTIPLIER_1 = 0xBF58476D1CE4E5B9
MULTIPLIER_2 = 0x94D049BB133111EB
#: Normal draws sum twelve 21-bit pieces from four hashed words.
NORMAL_WORDS = 4
PIECE_BITS = 21
PIECE_MASK = (1 << PIECE_BITS) - 1
PIECES = 12
#: Shared by reference and fast backends so bits match.
NORMAL_SCALE = 0.5**PIECE_BITS
NORMAL_CENTRE = PIECES * (1.0 - NORMAL_SCALE) / 2.0
#: Reference field block size on numpy (temporaries stay in cache).
BLOCK = 1 << 16


def mix(value: int) -> int:
    """splitmix64 finalizer of a Python integer modulo 2**64."""
    value &= MASK
    value = ((value ^ (value >> MIX_SHIFT_1)) * MULTIPLIER_1) & MASK
    value = ((value ^ (value >> MIX_SHIFT_2)) * MULTIPLIER_2) & MASK
    return value ^ (value >> MIX_SHIFT_3)


def key(seed: int, stream: int = 0) -> int:
    """64-bit key of ``(seed, stream)``: two finalizer rounds decorrelate neighbours."""
    return mix(mix(seed) + (stream + 1) * GAMMA)


def counter(shape: tuple[int, ...], xp: ModuleType = np) -> NDArray[np.uint64]:
    """Flat C-order indices of ``shape`` as uint64."""
    return xp.arange(math.prod(shape), dtype=xp.uint64).reshape(shape)


def bits(index: NDArray[np.integer[Any]], seed: int, stream: int = 0, xp: ModuleType = np) -> NDArray[np.uint64]:
    """64 random bits per ``index`` position from the sequence seeded by ``key(seed, stream)``."""
    state = index.astype(xp.uint64)
    state += xp.uint64(1)
    state *= xp.uint64(GAMMA)
    state += xp.uint64(key(seed, stream))
    state ^= state >> xp.uint64(MIX_SHIFT_1)
    state *= xp.uint64(MULTIPLIER_1)
    state ^= state >> xp.uint64(MIX_SHIFT_2)
    state *= xp.uint64(MULTIPLIER_2)
    state ^= state >> xp.uint64(MIX_SHIFT_3)
    return state


def uniform(
    index: NDArray[np.integer[Any]], seed: int, stream: int = 0, xp: ModuleType = np, dtype: DTypeLike = np.float64
) -> NDArray[np.floating[Any]]:
    """A value in [0, 1) per ``index`` from the top 53 (float64) or 24 (float32) bits of :func:`bits`."""
    if np.dtype(dtype) == np.float32:
        return (bits(index, seed, stream, xp) >> xp.uint64(WORD_BITS - F32_BITS)).astype(xp.float32) * np.float32(
            0.5**F32_BITS
        )
    return (bits(index, seed, stream, xp) >> xp.uint64(WORD_BITS - F64_BITS)).astype(xp.float64) * (0.5**F64_BITS)


def normal(
    index: NDArray[np.integer[Any]], seed: int, stream: int = 0, xp: ModuleType = np, dtype: DTypeLike = np.float64
) -> NDArray[np.floating[Any]]:
    """Mean-0, variance-~1 draw per ``index`` from twelve summed 21-bit pieces; bit-identical everywhere, tails +-6."""
    base = index.astype(xp.uint64) * xp.uint64(NORMAL_WORDS)
    total = xp.zeros(base.shape, dtype=xp.uint64)
    for word in range(NORMAL_WORDS):
        hashed = bits(base + xp.uint64(word), seed, stream, xp)
        for piece in range(PIECES // NORMAL_WORDS):
            part = (hashed >> xp.uint64(piece * PIECE_BITS)) & xp.uint64(PIECE_MASK)
            total += part
    return (total.astype(xp.float64) * NORMAL_SCALE - NORMAL_CENTRE).astype(dtype, copy=False)


def mantissa_bits(dtype: DTypeLike) -> int:
    """Mantissa bits a fast uniform draw keeps: 53 for float64, 24 otherwise."""
    return F64_BITS if np.dtype(dtype) == np.dtype(np.float64) else F32_BITS


def integers(
    index: NDArray[np.integer[Any]], seed: int, bound: int, stream: int = 0, xp: ModuleType = np
) -> NDArray[np.int64]:
    """An int64 in [0, bound) per element; modulo bias is ``bound / 2**64``."""
    return (bits(index, seed, stream, xp) % xp.uint64(bound)).astype(xp.int64)


def accelerator(xp: ModuleType) -> ModuleType | None:
    """Fast kernel module for ``xp`` (numba for numpy, cupy kernels for cupy), else ``None``."""
    if xp is np:
        try:
            from hpcagent_bench.support import counter_rng_numba
        except ImportError:
            return None
        return counter_rng_numba
    if xp.__name__ == "cupy":
        from hpcagent_bench.support import counter_rng_cupy

        return counter_rng_cupy
    return None


def field(
    draw: Callable[[NDArray[np.uint64]], NDArray[Any]],
    shape: tuple[int, ...],
    xp: ModuleType,
    dtype: DTypeLike,
    first: int = 0,
) -> NDArray[Any]:
    """``draw(index)`` for flat indices ``first`` onward of ``shape``, blocked by :data:`BLOCK` on numpy."""
    size = math.prod(shape)
    step = BLOCK if xp is np else max(size, 1)
    out = xp.empty(size, dtype=dtype)
    for start in range(0, size, step):
        stop = min(start + step, size)
        out[start:stop] = draw(xp.arange(first + start, first + stop, dtype=xp.uint64))
    return out.reshape(shape)


def uniform_field(
    shape: tuple[int, ...],
    seed: int,
    stream: int = 0,
    xp: ModuleType = np,
    dtype: DTypeLike = np.float64,
    first: int = 0,
) -> NDArray[np.floating[Any]]:
    """An array of :func:`uniform` values at flat indices ``first`` onward (matched by the fast backend)."""
    fast = accelerator(xp)
    if fast is None:
        return field(lambda index: uniform(index, seed, stream, xp, dtype), shape, xp, dtype, first)
    return fast.uniform(xp.empty(shape, dtype=dtype), first, seed, stream)


def normal_field(
    shape: tuple[int, ...],
    seed: int,
    stream: int = 0,
    xp: ModuleType = np,
    dtype: DTypeLike = np.float64,
    first: int = 0,
) -> NDArray[np.floating[Any]]:
    """An array of :func:`normal` values at flat indices ``first`` onward (matched by the fast backend)."""
    fast = accelerator(xp)
    if fast is None:
        return field(lambda index: normal(index, seed, stream, xp, dtype), shape, xp, dtype, first)
    return fast.normal(xp.empty(shape, dtype=dtype), first, seed, stream)


def uniform_affine_field(
    shape: tuple[int, ...],
    seed: int,
    low: float,
    high: float,
    stream: int = 0,
    xp: ModuleType = np,
    dtype: DTypeLike = np.float64,
    first: int = 0,
) -> NDArray[np.floating[Any]]:
    """``low + (high - low) * uniform_field(...)``, one allocation with the host accelerator."""
    fast = accelerator(xp)
    if xp is np and fast is not None and np.dtype(dtype) == np.dtype(np.float64):
        return fast.uniform_affine(np.empty(shape, dtype=np.float64), first, seed, stream, low, high)
    unit = uniform_field(shape, seed, stream, xp, dtype, first)
    return low + (high - low) * unit


def normal_affine_field(
    shape: tuple[int, ...],
    seed: int,
    loc: float,
    scale: float,
    stream: int = 0,
    xp: ModuleType = np,
    dtype: DTypeLike = np.float64,
    first: int = 0,
) -> NDArray[np.floating[Any]]:
    """``loc + scale * normal_field(...)``, one allocation with the host accelerator."""
    fast = accelerator(xp)
    if xp is np and fast is not None and np.dtype(dtype) == np.dtype(np.float64):
        return fast.normal_affine(np.empty(shape, dtype=np.float64), first, seed, stream, loc, scale)
    unit = normal_field(shape, seed, stream, xp, dtype, first)
    return loc + scale * unit


def abs_max(values: NDArray[Any]) -> float:
    """``float(abs(values).max())`` (``0.0`` when empty), zero-allocation on contiguous host float32/float64."""
    if not values.size:
        return 0.0
    if (
        isinstance(values, np.ndarray)
        and values.flags.c_contiguous
        and values.dtype in (np.dtype(np.float32), np.dtype(np.float64))
    ):
        fast = accelerator(np)
        if fast is not None:
            return float(fast.abs_max(values))
    return float(abs(values).max())


def integers_field(
    shape: tuple[int, ...], seed: int, bound: int, stream: int = 0, xp: ModuleType = np, first: int = 0
) -> NDArray[np.int64]:
    """An int64 array of :func:`integers` values at flat indices ``first`` onward (matched by the fast backend)."""
    fast = accelerator(xp)
    if fast is None:
        return field(lambda index: integers(index, seed, bound, stream, xp), shape, xp, np.int64, first)
    return fast.integers(xp.empty(shape, dtype=np.int64), first, seed, bound, stream)


def permutation_field(count: int, seed: int, stream: int = 0, xp: ModuleType = np) -> NDArray[np.int64]:
    """The indices below ``count`` in the order of their :func:`bits`, the same in every array library."""
    fast = accelerator(np) if xp is np else None
    if fast is None:
        return xp.argsort(bits(xp.arange(count, dtype=xp.uint64), seed, stream, xp), kind="stable")
    return fast.permutation(count, seed, stream)
