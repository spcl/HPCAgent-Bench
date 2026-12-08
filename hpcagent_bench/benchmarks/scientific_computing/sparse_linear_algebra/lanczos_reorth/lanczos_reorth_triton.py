# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Source: HPCAgent-Bench PR #166 at 13190503c1b1 (two to three launches per dot product and update, about 20 000
# launches at preset L), rewritten by hand into one persistent launch; A100 preset L median of the PR version 920 ms.
# Review 2026-12-04: MI300A preset L median (float64) 89.6 ms.
"""Triton Lanczos with full reorthogonalization in one persistent cooperative launch.

Every program owns a contiguous block of rows and keeps its part of w in registers for the whole run. A dot product
is a per-program partial sum, a grid barrier, and the sum of all partials, which every program forms in the same
order, so all of them hold the same coefficient; the w update that follows needs only the program's own rows. The
modified Gram-Schmidt projections stay sequential (one barrier each), as in the reference. The SpMV reads Q[:, j] at
neighbour rows, so a barrier precedes it once Q[:, j] is stored.
"""

import torch
import triton
import triton.language as tl

from hpcagent_bench.support.helpers.triton_utilities import grid_sync, persistent_zeros

#: Programs of the persistent launch (at most one per compute unit): each dot product costs a grid barrier, and fewer
#: programs make the barrier cheaper, while their rows still fit in registers.
PROGRAMS = 64


@triton.jit
def global_sum(value, parts, barrier, counter, nprog, pid, SLOTS: tl.constexpr):
    """The sum of every program's ``value``, the same in every program. Two partial buffers alternate, so a program
    that writes the next sum's partial never overwrites one a slower program is still reading."""
    base = parts + (counter % 2) * SLOTS
    tl.store(base + pid, value)
    grid_sync(barrier)
    slots = tl.arange(0, SLOTS)
    return tl.sum(tl.load(base + slots, mask=slots < nprog, other=0.0), axis=0), counter + 1


# The persistent grid and its rows per program (ROWS) are fixed by the device, so only the warps are tuned; every run
# rewrites Q, alpha and beta from b.
@triton.autotune(configs=[triton.Config({}, num_warps=w) for w in (8, 4, 16)], key=["N", "M", "ROWS"])
@triton.jit
def lanczos_kernel(
    indptr,
    indices,
    data,
    b,
    Q,
    alpha,
    beta,
    parts,
    barrier,
    N,
    M,
    Q_ROW,
    Q_COL,
    NPROG: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    per = tl.cdiv(N, nprog)
    row = pid * per + tl.arange(0, ROWS)
    live = (row < (pid + 1) * per) & (row < N)
    q_row = Q + row.to(tl.int64) * Q_ROW
    counter = tl.zeros((), tl.int32)

    bv = tl.load(b + row, mask=live, other=0.0).to(tl.float64)
    nrm, counter = global_sum(tl.sum(bv * bv, axis=0), parts, barrier, counter, nprog, pid, NPROG)
    tl.store(q_row, (bv / tl.sqrt(nrm)).to(Q.dtype.element_ty), mask=live)
    beta_prev = tl.zeros((), tl.float64)
    q_prev = tl.zeros((ROWS,), tl.float64)
    start = tl.load(indptr + row, mask=live, other=0)
    end = tl.load(indptr + row + 1, mask=live, other=0)
    longest = tl.max(end - start, axis=0)
    for j in range(M):
        grid_sync(barrier)  # Q[:, j] is complete: the SpMV reads it at neighbour rows
        w = tl.zeros((ROWS,), tl.float64)
        for k in range(0, longest):
            active = live & (start + k < end)
            col = tl.load(indices + start + k, mask=active, other=0)
            coefficient = tl.load(data + start + k, mask=active, other=0.0).to(tl.float64)
            w += coefficient * tl.load(Q + col.to(tl.int64) * Q_ROW + j * Q_COL, mask=active, other=0.0).to(tl.float64)
        w -= beta_prev * q_prev
        qj = tl.load(q_row + j * Q_COL, mask=live, other=0.0).to(tl.float64)
        a, counter = global_sum(tl.sum(qj * w, axis=0), parts, barrier, counter, nprog, pid, NPROG)
        if pid == 0:
            tl.store(alpha + j, a.to(alpha.dtype.element_ty))
        w -= a * qj
        # Full reorthogonalization, twice, against every column so far (modified Gram-Schmidt, in order).
        for unused in range(2):
            for p in range(j + 1):
                qp = tl.load(q_row + p * Q_COL, mask=live, other=0.0).to(tl.float64)
                dot, counter = global_sum(tl.sum(qp * w, axis=0), parts, barrier, counter, nprog, pid, NPROG)
                w -= dot * qp
        norm2, counter = global_sum(tl.sum(w * w, axis=0), parts, barrier, counter, nprog, pid, NPROG)
        b_j = tl.sqrt(norm2)
        if pid == 0:
            tl.store(beta + j, b_j.to(beta.dtype.element_ty))
        if j + 1 < M:
            tl.store(q_row + (j + 1) * Q_COL, (w / b_j).to(Q.dtype.element_ty), mask=live)
        q_prev = qj
        beta_prev = b_j


def lanczos_reorth(A_data, A_indices, A_indptr, Q, alpha, b, beta, NX, NY, NZ, m):
    n, m = int(NX) * int(NY) * int(NZ), int(m)
    if n == 0 or m == 0:
        return
    # CallPlan exposes physical CSR buffers; staging is needed only for host storage.
    indptr = torch.as_tensor(A_indptr, device=Q.device)
    indices = torch.as_tensor(A_indices, device=Q.device)
    data = torch.as_tensor(A_data, device=Q.device)
    nprog = min(PROGRAMS, torch.cuda.get_device_properties(Q.device).multi_processor_count)
    parts = torch.empty(2 * PROGRAMS, dtype=torch.float64, device=Q.device)
    lanczos_kernel[(nprog,)](
        indptr,
        indices,
        data,
        b,
        Q,
        alpha,
        beta,
        parts,
        persistent_zeros("lanczos_reorth.barrier", 1, torch.int32, Q.device),
        n,
        m,
        Q.stride(0),
        Q.stride(1),
        NPROG=PROGRAMS,
        ROWS=triton.next_power_of_2(triton.cdiv(n, nprog)),
        launch_cooperative_grid=True,
    )
