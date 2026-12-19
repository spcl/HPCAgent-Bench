"""Reuse each flux column across the complete output basis in one warp."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .fp32_reuse import _coordinates, baseline


@triton.jit
def _pack(K, Weights, Ends, K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, TRIM: tl.constexpr):
    direction, tile = tl.program_id(0), tl.program_id(1)
    col = tile * 32 + tl.arange(0, 32)
    row = tl.arange(0, 128)
    coeff = tl.load(K + direction * K0 + row[None, :] * K1 + col[:, None] * K2,
                    (row[None, :] < 84) & (col[:, None] < 84), other=0)
    offset = ((direction * 96 + col[:, None]) * 96) + row[None, :]
    tl.store(Weights + offset, coeff, row[None, :] < 96)
    active = tl.sum((coeff != 0).to(tl.int32), 1) > 0
    tl.store(Ends + direction * 3 + tile, tl.max(tl.where(active, col - tile * 32 + 1, 0), 0))
    if TRIM:
        active0 = tl.sum(((coeff != 0) & (row[None, :] < 32)).to(tl.int32), 1) > 0
        tl.store(Ends + 9 + direction * 3 + tile, tl.max(tl.where(active0, col - tile * 32 + 1, 0), 0))


@gluon.jit
def _flux_fields(inp, q8, Star, quantity, direction,
                 S0: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr,
                 WARPS: gl.constexpr, Layout: gl.constexpr):
    # The eight-wide and one-wide groups retain exactly the nine physical fields.
    wide = gl.full((WARPS, 8, 32), 0, gl.float32, Layout)
    narrow = gl.full((WARPS, 1, 32), 0, gl.float32, Layout)
    for q in gl.static_range(9):
        if q < 8:
            index = gl.full((WARPS, 1, 32), q, gl.int32, Layout)
            x = gl.gather(inp, index, axis=1)
        else:
            x = q8
        wide = gl.fma(x, gl.load(Star + direction * S0 + q * S1 + quantity * S2), wide)
        narrow = gl.fma(x, gl.load(Star + direction * S0 + q * S1 + 8 * S2), narrow)
    return wide, narrow


@gluon.jit
def _shuffle(value, column):
    return gl.inline_asm_elementwise("shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
                                    "=f,f,r", [value, column], dtype=gl.float32,
                                    is_pure=True, pack=1)


@gluon.jit
def _sum_columns(F8, F1, Weights, first, end, lane, a0, a1, a2, b0, b1, b2, ALL_ROWS: gl.constexpr):
    for col in tl.range(first, end, loop_unroll_factor=2):
        base = Weights + col * 96 + lane
        k1, k2 = gl.load(base + 32), gl.load(base + 64)
        x8, x1 = _shuffle(F8, col), _shuffle(F1, col)
        a1, a2 = gl.fma(k1, x8, a1), gl.fma(k2, x8, a2)
        b1, b2 = gl.fma(k1, x1, b1), gl.fma(k2, x1, b2)
        if ALL_ROWS:
            k0 = gl.load(base)
            a0, b0 = gl.fma(k0, x8, a0), gl.fma(k0, x1, b0)
    return a0, a1, a2, b0, b1, b2


@gluon.jit
def _store(Q, a, b, cell, lane, io_cell, io_quantity, io_lane, BATCH: gl.constexpr,
           Q0: gl.constexpr, Q1: gl.constexpr, Q2: gl.constexpr, TILE: gl.constexpr,
           IOLayout: gl.constexpr):
    row, io_row = TILE * 32 + lane, TILE * 32 + io_lane
    live = (cell < BATCH) & (row < 84)
    io_live = (io_cell < BATCH) & (io_row < 84)
    narrow = Q + cell * Q0 + row * Q1 + 8 * Q2
    wide = Q + io_cell * Q0 + io_row * Q1 + io_quantity * Q2
    gl.store(wide, gl.load(wide, io_live, other=0) + gl.convert_layout(a, IOLayout), io_live)
    gl.store(narrow, gl.load(narrow, live, other=0) + b, live)


@gluon.jit
def _volume(Q, I, Star, Weights, Ends, BATCH: gl.constexpr,
            Q0: gl.constexpr, Q1: gl.constexpr, Q2: gl.constexpr,
            I0: gl.constexpr, I1: gl.constexpr, I2: gl.constexpr,
            S0: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr, WARPS: gl.constexpr,
            COALESCED: gl.constexpr, TRIM: gl.constexpr):
    Layout: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 1, 32], [WARPS, 1, 1], [2, 1, 0])
    if COALESCED:
        IOLayout: gl.constexpr = gl.BlockedLayout([1, 2, 1], [1, 4, 8], [WARPS, 1, 1], [1, 2, 0])
    else:
        IOLayout: gl.constexpr = Layout
    cell, quantity, lane = _coordinates(WARPS, 32, Layout, 8)
    io_cell, io_quantity, io_lane = _coordinates(WARPS, 32, IOLayout, 8)
    first_cell = gl.program_id(0) * WARPS
    cell, io_cell = first_cell + cell, first_cell + io_cell
    zeros8 = gl.full((WARPS, 8, 32), 0, gl.float32, Layout)
    zeros1 = gl.full((WARPS, 1, 32), 0, gl.float32, Layout)
    a0, a1, a2 = zeros8, zeros8, zeros8
    b0, b1, b2 = zeros1, zeros1, zeros1

    for tile in gl.static_range(3):
        basis = tile * 32 + lane
        io_basis = tile * 32 + io_lane
        end0, end1, end2 = gl.load(Ends + tile), gl.load(Ends + 3 + tile), gl.load(Ends + 6 + tile)
        if (end0 | end1 | end2) > 0:
            live = (cell < BATCH) & (basis < 84)
            io_live = (io_cell < BATCH) & (io_basis < 84)
            inp = gl.load(I + io_cell * I0 + io_basis * I1 + io_quantity * I2, io_live, other=0)
            inp = gl.convert_layout(inp, Layout)
            q8 = gl.load(I + cell * I0 + basis * I1 + 8 * I2, live, other=0)
            for direction in range(3):
                index = direction * 3 + tile
                length = gl.load(Ends + index)
                if length > 0:
                    f8, f1 = _flux_fields(inp, q8, Star, quantity, direction, S0, S1, S2, WARPS, Layout)
                    weights = Weights + (direction * 96 + tile * 32) * 96
                    first_rows = gl.load(Ends + index + 9) if TRIM else length
                    a0, a1, a2, b0, b1, b2 = _sum_columns(f8, f1, weights, 0, first_rows, lane,
                                                          a0, a1, a2, b0, b1, b2, True)
                    if TRIM:
                        a0, a1, a2, b0, b1, b2 = _sum_columns(f8, f1, weights, first_rows, length, lane,
                                                              a0, a1, a2, b0, b1, b2, False)

    _store(Q, a0, b0, cell, lane, io_cell, io_quantity, io_lane, BATCH, Q0, Q1, Q2, 0, IOLayout)
    _store(Q, a1, b1, cell, lane, io_cell, io_quantity, io_lane, BATCH, Q0, Q1, Q2, 1, IOLayout)
    _store(Q, a2, b2, cell, lane, io_cell, io_quantity, io_lane, BATCH, Q0, Q1, Q2, 2, IOLayout)


VARIANTS = {
    "fp32-shuffle-wide": (4, False, False),
    "fp32-shuffle-wide-2": (2, False, False),
    "fp32-shuffle-wide-coalesced": (4, True, False),
    "fp32-shuffle-wide-trim": (4, False, True),
    "fp32-shuffle-wide-coalesced-trim": (4, True, True),
}


def make_kernel(variant):
    warps, coalesced, trim = VARIANTS[variant]

    def kernel(Q, I, kDivM, star):
        batch, basis, quantities = I.shape
        if batch == 0:
            return
        if (basis, quantities) != (84, 9) or any(t.dtype != torch.float32 for t in (Q, I, kDivM, star)):
            return baseline.kernel(Q, I, kDivM, star)

        weights = torch.empty((3, 96, 96), dtype=torch.float32, device=Q.device)
        ends = torch.empty(18 if trim else 9, dtype=torch.int32, device=Q.device)
        _pack[(3, 3)](kDivM, weights, ends, *kDivM.stride(), trim)
        _volume[(triton.cdiv(batch, warps),)](Q, I, star, weights, ends, batch,
                                             *Q.stride(), *I.stride(), *star.stride(), warps,
                                             coalesced and I.stride(2) == Q.stride(2) == 1, trim, num_warps=warps)

    return kernel
