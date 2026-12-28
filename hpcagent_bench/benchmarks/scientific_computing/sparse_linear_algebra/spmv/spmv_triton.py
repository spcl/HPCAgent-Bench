# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Source: API campaign ds-low-v4, attempt 2; RTX 5060 Ti preset L float32 median 225.533 ms, 95% CI [225.473, 225.607] (20 runs, bench 1.0.5).
#
# Triton CSR sparse matrix-vector product y = A @ x.
#
# One program owns ROWS consecutive rows. It loads the row starts and lengths once, then walks the nonzeros of the
# whole row block in chunks of BLOCK lanes, keeping a (ROWS, BLOCK) register tile and reducing it along the chunk
# axis exactly once at the end (a cross-lane reduction per chunk was the top stall source of the previous version).
# The rows of a block own consecutive slices of `data`/`indices`, so a chunk load is a contiguous run per row and a
# warp covers one row of 32 lanes: fully coalesced 128-byte transactions. The gather of x is the only scattered
# access; x is 17 MB at L and stays resident in the 32 MB L2. No atomics: every row is finished by exactly one
# program, so the result is deterministic. ROWS/BLOCK/num_warps are autotuned on (M, NNZ), because the per-row
# nonzero count differs by an order of magnitude between the draw's scenarios (diagonal ~4, uniform ~27,
# banded ~55).
#
# The matrix arrives as a host-side scipy CSR object, so the module moves indptr/indices/data to the device. It
# moves them in their *native* dtype and casts on the device: an int64 -> int32 conversion on the host would read
# and write over a gigabyte of host memory per call, which costs far more than the extra bytes over the bus.
# A matrix that already arrives as a device torch tensor is used zero-copy.
"""Triton CSR sparse matrix-vector multiply, one program per block of rows."""

import torch
import triton
import triton.language as tl


def spmv_configs():
    # Ordered best first: the default optimize budget keeps the first four. A warp owns one row of BLOCK=32
    # lanes, so num_warps >= 4 keeps at least four rows in flight per block and occupancy away from the
    # blocks-per-SM limit that capped the previous version at 45%.
    return [
        triton.Config({"ROWS": 32, "BLOCK": 32}, num_warps=4),
        triton.Config({"ROWS": 64, "BLOCK": 32}, num_warps=8),
        triton.Config({"ROWS": 16, "BLOCK": 32}, num_warps=2),
        triton.Config({"ROWS": 128, "BLOCK": 32}, num_warps=8),
        triton.Config({"ROWS": 64, "BLOCK": 64}, num_warps=8),
        triton.Config({"ROWS": 32, "BLOCK": 64}, num_warps=4),
        triton.Config({"ROWS": 8, "BLOCK": 32}, num_warps=1),
        triton.Config({"ROWS": 256, "BLOCK": 32}, num_warps=8),
    ]


@triton.autotune(configs=spmv_configs(), key=["M", "NNZ"], cache_results=True)
@triton.jit
def spmv_kernel(
    indptr,  # (M + 1,) int32
    indices,  # (NNZ,) int32
    data,  # (NNZ,)
    x,  # (N,)
    y,  # (M,)
    M,
    NNZ,
    ACC: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """y[row] = sum over the row's stored entries of data * x[indices], ROWS rows per program.

    NNZ is only an autotune key; the row lengths come from indptr. Every row is written by exactly one program,
    so no atomics and no restore between autotune trials are needed."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < M
    start = tl.load(indptr + rows, mask=rmask, other=0)
    end = tl.load(indptr + rows + 1, mask=rmask, other=0)
    length = end - start
    # One uniform trip count for the block: masked-off lanes fetch nothing, so the imbalance costs instructions
    # only, never bandwidth.
    longest = tl.max(length)

    cols = tl.arange(0, BLOCK)
    acc = tl.zeros((ROWS, BLOCK), dtype=ACC)
    for c in range(0, longest, BLOCK):
        pos = c + cols[None, :]
        mask = rmask[:, None] & (pos < length[:, None])
        offs = start[:, None] + pos
        idx = tl.load(indices + offs, mask=mask, other=0)
        val = tl.load(data + offs, mask=mask, other=0.0).to(ACC)
        xv = tl.load(x + idx, mask=mask, other=0.0).to(ACC)
        acc += val * xv

    out = tl.sum(acc, axis=1)
    tl.store(y + rows, out.to(y.dtype.element_ty), mask=rmask)


def _device(a, device):
    """``a`` (numpy array or torch tensor) as a device tensor in its native dtype; a no-op when it already is one.

    No host-side dtype conversion: an int64 -> int32 astype would stream over a gigabyte of host memory."""
    if isinstance(a, torch.Tensor):
        return a if a.device == device else a.to(device)
    return torch.as_tensor(a).to(device)


def csr_parts(A, device):
    """(indptr, indices, data) of the CSR matrix ``A`` as device tensors, copying only if needed."""
    if isinstance(A, torch.Tensor):
        if A.layout == torch.sparse_csr:
            return (
                _device(A.crow_indices(), device),
                _device(A.col_indices(), device),
                _device(A.values(), device),
            )
        raise TypeError("spmv: A must be a CSR sparse matrix")
    if isinstance(A, dict):
        indptr, indices, data = A["indptr"], A["indices"], A["data"]
    elif isinstance(A, (tuple, list)):
        indptr, indices, data = A[0], A[1], A[2]
    else:
        if getattr(A, "format", "csr") != "csr" and hasattr(A, "tocsr"):
            A = A.tocsr()
        indptr, indices, data = A.indptr, A.indices, A.data
    return _device(indptr, device), _device(indices, device), _device(data, device)


def spmv(A, x, y):
    """y[:] = A @ x, written in place into ``y``."""
    indptr, indices, data = csr_parts(A, x.device)
    # Narrow the index arrays on the device (a few microseconds) rather than on the host: it halves the DRAM
    # traffic of the kernel and costs nothing over the bus.
    if indptr.dtype != torch.int32:
        indptr = indptr.to(torch.int32)
    if indices.dtype != torch.int32:
        indices = indices.to(torch.int32)
    M = int(y.shape[0])
    nnz = int(indices.shape[0])
    acc = tl.float64 if (data.dtype == torch.float64 or x.dtype == torch.float64) else tl.float32
    grid = lambda meta: (triton.cdiv(M, meta["ROWS"]),)
    spmv_kernel[grid](indptr, indices, data, x, y, M, nnz, ACC=acc)
