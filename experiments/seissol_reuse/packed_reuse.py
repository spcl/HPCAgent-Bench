"""Pack stiffness tiles once per update and iterate only over live tiles."""

import torch
import triton
import triton.language as tl

from hpcagent_bench.benchmarks.scientific_computing.dense_linear_algebra.seissol_tensor_contraction import (
    seissol_tensor_contraction_triton as current,
)


# basis rows, field columns, reduction rows, warps
VARIANTS = {
    "packed16n64k16": (16, 64, 16, 2),
    "packed32n64k16": (32, 64, 16, 2),
    "packed32n64k32": (32, 64, 32, 4),
    "packed32n64k64": (32, 64, 64, 4),
    "packed64n64k32": (64, 64, 32, 4),
    "packed64n32k64": (64, 32, 64, 4),
}


@triton.jit
def _pack(K, Hi, Lo, Order, Count, NB: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
          K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
          R: tl.constexpr, C: tl.constexpr, C_PAD: tl.constexpr):
    group = tl.program_id(0)
    block = tl.arange(0, C_PAD)
    row = group % R * BM + tl.arange(0, BM)
    col = block[:, None] * BK + tl.arange(0, BK)[None, :]
    k = tl.load(K + group // R * K0 + row[None, :, None] * K1 + col[:, None, :] * K2,
                (row[None, :, None] < NB) & (col[:, None, :] < NB), other=0)
    high = k.to(tl.float16)
    low = (k - high.to(tl.float32)).to(tl.float16)
    live = tl.max(tl.max((k != 0).to(tl.int32), 2), 1) != 0
    slot = tl.cumsum(live.to(tl.int32), 0) - 1
    offset = ((group * C + slot[:, None, None]) * BM + tl.arange(0, BM)[None, :, None]) * BK
    offset = offset + tl.arange(0, BK)[None, None, :]
    tl.store(Hi + offset, high, live[:, None, None])
    tl.store(Lo + offset, low, live[:, None, None])
    tl.store(Order + group * C + slot, block, live)
    tl.store(Count + group, tl.sum(live.to(tl.int32), 0))


@triton.jit
def _apply(Q, I, Hi, Lo, Order, Count, Col, Weight, Length, Max,
           BATCH: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr,
           Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
           I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           R: tl.constexpr, C: tl.constexpr, GROUP: tl.constexpr):
    # Adjacent programs can load the same cell group from L2 instead of
    # revisiting it after sweeping all cells for the preceding row tile.
    if GROUP == 1:
        tile, group_cells = tl.program_id(0) % R, tl.program_id(0) // R
    elif GROUP > 1:
        tile = tl.program_id(0) // GROUP
        group_cells = tl.program_id(1) * GROUP + tl.program_id(0) % GROUP
    else:
        tile, group_cells = tl.program_id(1), tl.program_id(0)
    m = tl.arange(0, BM)
    k = tl.arange(0, BK)
    row = tile * BM + m
    f = tl.arange(0, BN)
    cell_in_tile, quantity = f // NQ, f % NQ
    cells: tl.constexpr = BN // NQ
    cell = group_cells * cells + cell_in_tile
    valid = (cell_in_tile < cells) & (cell < BATCH)
    src = I + cell[None, :] * I0 + quantity[None, :] * I2
    total = tl.full((BM, BN), 0, tl.float32)
    for direction in range(3):
        group = direction * R + tile
        acc = tl.full((BM, BN), 0, tl.float32)
        for item in range(tl.load(Count + group)):
            basis = tl.load(Order + group * C + item) * BK + k
            x = tl.load(src + basis[:, None] * I1, (basis[:, None] < NB) & valid[None, :], other=0)
            xh = x.to(tl.float16)
            xl = (x - xh.to(tl.float32)).to(tl.float16)
            a = ((group * C + item) * BM + m[:, None]) * BK + k[None, :]
            ah = tl.load(Hi + a)
            al = tl.load(Lo + a)
            acc = tl.dot(al, xh, acc)
            acc = tl.dot(ah, xl, acc)
            acc = tl.dot(ah, xh, acc)
        total = current._flux_epilogue(acc, total, Col, Weight, Length, Max, direction,
                                       cell_in_tile, quantity, valid, BM, BN, NQ)
    dest = Q + cell[None, :] * Q0 + row[:, None] * Q1 + quantity[None, :] * Q2
    mask = (row[:, None] < NB) & valid[None, :]
    tl.store(dest, tl.load(dest, mask, other=0) + total, mask)


def kernel(Q, I, kDivM, star, *, variant="packed32n64k32"):
    batch, nb, nq = Q.shape
    if not batch:
        return
    if I.dtype != torch.float32 or nq != 9:
        return current.kernel(Q, I, kDivM, star)

    name, _, order_suffix = variant.partition("_")
    group = {"": 0, "interleave": 1, "group32": 32}[order_suffix]
    bm, bn, bk, warps = VARIANTS[name]
    rows, cols = triton.cdiv(nb, bm), triton.cdiv(nb, bk)
    tiles = torch.empty((3 * rows, cols, bm, bk), dtype=torch.float16, device=Q.device)
    residuals = torch.empty_like(tiles)
    order = torch.empty((3 * rows, cols), dtype=torch.int32, device=Q.device)
    count = torch.empty(3 * rows, dtype=torch.int32, device=Q.device)
    columns = torch.empty((3, nq, nq), dtype=torch.int32, device=Q.device)
    weights = torch.empty((3, nq, nq), dtype=star.dtype, device=Q.device)
    lengths = torch.empty((3, nq), dtype=torch.int32, device=Q.device)
    max_counts = torch.empty(3, dtype=torch.int32, device=Q.device)

    _pack[(3 * rows,)](kDivM, tiles, residuals, order, count, nb, bm, bk, *kDivM.stride(),
                       rows, cols, triton.next_power_of_2(cols))
    current._pack_flux[(3,)](star, columns, weights, lengths, max_counts, nq, 16, *star.stride())
    groups = triton.cdiv(batch, bn // nq)
    if group == 1:
        grid = (groups * rows,)
    elif group:
        grid = (group * rows, triton.cdiv(groups, group))
    else:
        grid = (groups, rows)
    _apply[grid](
        Q, I, tiles, residuals, order, count, columns, weights, lengths, max_counts,
        batch, nb, nq, *Q.stride(), *I.stride(), bm, bn, bk, rows, cols, group,
        num_warps=warps, enable_fp_fusion=True,
    )
