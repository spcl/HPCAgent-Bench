# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Gamma-only sibling of cegterg_triton.py (PR #176's SC A100 Triton tournament winner): the same split -- the
# per-element work in Triton, the FFTs / GEMMs / the small dense eigenproblem in the array library (torch here,
# CuPy there) -- for the real block-Davidson regterg. Validated in this sandbox with TRITON_INTERPRET=1 on CPU torch.

"""Triton regterg (QE real block Davidson, Gamma-only): the per-element work in Triton, the FFTs, the GEMMs and the
small dense eigenproblem in torch.

A plain (unoptimized) port of the NumPy reference regterg_numpy.py: one Triton kernel per element-wise operation of
the reference, nothing fused across them (fusion is left for the optimization stage). Triton kernels:
  * h_psi: the kinetic term h = g2kin * psi; the local potential as vloc_psi_gamma -- two real bands packed into one
    complex FFT (scatter to the FFT grid through nls / nlsm, multiply by V(r), gather-and-add back unpacking the
    pair); then Im (H psi)(G = 0) zeroed;
  * the Davidson correction vectors: the residual (H - e S) psi, then the g_psi smoothed preconditioner;
  * the "normalisation": the Gamma-trick squared norm per band, then the scaling (the G = 0 element divided first
    and its imaginary part zeroed, as the reference's special-cased index 0);
  * the G = 0 double-count fix of every Gamma overlap: QE's MYDGER(-1.D0) after the DGEMM('T', 'N', ..., 2.D0)
    over the 2 * npw reals of each row.
torch: the 3-D FFTs (torch.fft, numpy's default norms -- ifftn scales by 1/nnr and fftn does not), the projector
products and the reduced matrices (torch.matmul), diaghg's Cholesky reduction and eigh (torch.linalg). The Davidson
control flow (convergence count, restart) reads one integer per iteration back to the host, as the reference's loop
does. Every blocked kernel autotunes its block and warp count, restoring the arrays it updates in place (the FFT
field, h, psi, the overlap) between trials; the FFT field parameter is ``field`` because the autotuner's launch
keyword is ``grid``. ``enable_fp_fusion=False`` keeps the kernels that mix a product with an add (residual, g_psi,
norm, the G = 0 fix) from contracting into fused multiply-adds the reference rounds between.

Both configurations the manifest curates are ported (uspp x lrot); lrot skips the first reduced solve and takes the
diagonal of hr with identity Ritz vectors, as the reference's branch does. Layout as the reference: evc / psi /
hpsi / spsi are [band, npwx] complex, one contiguous row per band, the reduced matrices hold QE's column j as row j
(symmetric real), and the Ritz vectors vr are rows.

Library: torch.fft.ifftn / torch.fft.fftn for the batched 3-D transforms; torch.matmul for the GEMMs and overlaps;
torch.linalg.cholesky, torch.linalg.inv, torch.linalg.eigh and torch.linalg.solve for diaghg's reduction (the
reference spells dsygvd / dsygvx as the same Cholesky reduction).
"""

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from hpcagent_bench.support.helpers.triton_utilities import STREAM_BLOCKS, block_configs

# Pinned in qe_regterg.yaml's config (every curated row: maxter: 40) as a compile-time constant, so a fixed config
# value reaches emitted C/Fortran as a literal, not a runtime scalar in the kernel's ABI.
MAXTER = 40  # QE regterg.f90 fixes 20; 40 lets every drawn root converge
#: Best-first (elements per program, num_warps) of the one-band reductions, whose row is a loop, not the grid.
REDUCE_BLOCKS = ((256, 4), (512, 4), (1024, 8), (128, 2))
# Launches whose a * b + c shapes must round like the reference's (it stores the product before adding/subtracting).
NO_FMA = {"enable_fp_fusion": False}


@triton.autotune(block_configs(STREAM_BLOCKS), key=["npw"])
@triton.jit
def kinetic_kernel(x, h, g2, npw, ld, BLOCK: tl.constexpr):
    """h[b, i] = g2[i] * x[b, i] for i < npw (complex as (re, im) pairs; ld = x's row length)."""
    band = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < npw
    k = tl.load(g2 + i, mask=mask)
    xp = x + 2 * (band * ld + i)
    hp = h + 2 * (band * ld + i)
    tl.store(hp, k * tl.load(xp, mask=mask), mask=mask)
    tl.store(hp + 1, k * tl.load(xp + 1, mask=mask), mask=mask)


@triton.autotune(block_configs(STREAM_BLOCKS), key=["npw", "nnr"])
@triton.jit
def pack_kernel(x, field, nls, nlsm, npw, ld, nnr, p0, ODD: tl.constexpr, BLOCK: tl.constexpr):
    """vloc_psi_gamma's scatter into the FFT field, pair p (band 2p of x, plus 2p + 1 unless ODD): field[p, nls[i]] =
    x1 + i x2 and field[p, nlsm[i]] = conj(x1 - i x2); the lone tail band packs as field[p, nls[i]] = x1,
    field[p, nlsm[i]] = conj(x1)."""
    pair = p0 + tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < npw
    cell = tl.load(nls + i, mask=mask, other=0)
    mcell = tl.load(nlsm + i, mask=mask, other=0)
    x1r = tl.load(x + 2 * (2 * pair * ld + i), mask=mask)
    x1i = tl.load(x + 2 * (2 * pair * ld + i) + 1, mask=mask)
    dst = field + 2 * (pair * nnr + cell)
    dstm = field + 2 * (pair * nnr + mcell)
    if ODD:
        # field[p, nls[i]] = x1, field[p, nlsm[i]] = conj(x1)
        tl.store(dst, x1r, mask=mask)
        tl.store(dst + 1, x1i, mask=mask)
        tl.store(dstm, x1r, mask=mask)
        tl.store(dstm + 1, -x1i, mask=mask)
    else:
        x2r = tl.load(x + 2 * ((2 * pair + 1) * ld + i), mask=mask)
        x2i = tl.load(x + 2 * ((2 * pair + 1) * ld + i) + 1, mask=mask)
        # field[p, nls[i]] = x1 + i x2 = (x1r - x2i) + i (x1i + x2r)
        tl.store(dst, x1r - x2i, mask=mask)
        tl.store(dst + 1, x1i + x2r, mask=mask)
        # field[p, nlsm[i]] = conj(x1 - i x2) = (x1r + x2i) + i (x2r - x1i)
        tl.store(dstm, x1r + x2i, mask=mask)
        tl.store(dstm + 1, x2r - x1i, mask=mask)


@triton.autotune(block_configs(STREAM_BLOCKS), key=["nnr"], restore_value=["field"])
@triton.jit
def potential_kernel(field, v, nnr, BLOCK: tl.constexpr):
    """field[p, r] *= v[r]."""
    pair = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = r < nnr
    w = tl.load(v + r, mask=mask)
    p = field + 2 * (pair * nnr + r)
    tl.store(p, tl.load(p, mask=mask) * w, mask=mask)
    tl.store(p + 1, tl.load(p + 1, mask=mask) * w, mask=mask)


@triton.autotune(block_configs(STREAM_BLOCKS), key=["npw", "nnr"], restore_value=["out"])
@triton.jit
def unpack_kernel(field, out, nls, nlsm, npw, ld, nnr, p0, ODD: tl.constexpr, BLOCK: tl.constexpr):
    """vloc_psi_gamma's gather-and-add, pair p: fp = (g[nls] + g[nlsm]) / 2, fm = (g[nls] - g[nlsm]) / 2, then
    Out[2p, i] += Re fp + i Im fm and Out[2p + 1, i] += Im fp - i Re fm; the lone tail band adds g[nls] alone."""
    pair = p0 + tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < npw
    cell = tl.load(nls + i, mask=mask, other=0)
    mcell = tl.load(nlsm + i, mask=mask, other=0)
    gre = tl.load(field + 2 * (pair * nnr + cell), mask=mask)
    gim = tl.load(field + 2 * (pair * nnr + cell) + 1, mask=mask)
    o1 = out + 2 * (2 * pair * ld + i)
    o1r = tl.load(o1, mask=mask)
    o1i = tl.load(o1 + 1, mask=mask)
    if ODD:
        mre = tl.load(field + 2 * (pair * nnr + mcell), mask=mask)
        mim = tl.load(field + 2 * (pair * nnr + mcell) + 1, mask=mask)
        tl.store(o1, o1r + gre, mask=mask)
        tl.store(o1 + 1, o1i + gim, mask=mask)
    else:
        mre = tl.load(field + 2 * (pair * nnr + mcell), mask=mask)
        mim = tl.load(field + 2 * (pair * nnr + mcell) + 1, mask=mask)
        fpre = 0.5 * (gre + mre)
        fpim = 0.5 * (gim + mim)
        fmre = 0.5 * (gre - mre)
        fmim = 0.5 * (gim - mim)
        tl.store(o1, o1r + fpre, mask=mask)
        tl.store(o1 + 1, o1i + fmim, mask=mask)
        o2 = out + 2 * ((2 * pair + 1) * ld + i)
        o2r = tl.load(o2, mask=mask)
        o2i = tl.load(o2 + 1, mask=mask)
        tl.store(o2, o2r + fpim, mask=mask)
        tl.store(o2 + 1, o2i - fmre, mask=mask)


@triton.autotune(block_configs(STREAM_BLOCKS), key=["n"], restore_value=["c"])
@triton.jit
def dger_kernel(c, A, B, n, ldc, lda, ldb, BLOCK: tl.constexpr):
    """c[i, j] -= Re(A[i, 0]) * Re(B[j, 0]) -- gamma_overlap's G = 0 double-count fix, QE's MYDGER(-1.D0) after
    the DGEMM('T', 'N', ..., 2.D0) over the 2 * npw reals (A, B complex as (re, im) pairs)."""
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = j < n
    a0 = tl.load(A + 2 * i * lda)  # Re(A[i, 0])
    b0 = tl.load(B + 2 * j * ldb, mask=mask)
    cp = c + i * ldc + j
    tl.store(cp, tl.load(cp, mask=mask) - a0 * b0, mask=mask)


@triton.autotune(block_configs(STREAM_BLOCKS), key=["kdim"])
@triton.jit
def residual_kernel(resid, ritz, psi, ew, nb1, kdim, ld_r, ld_psi, BLOCK: tl.constexpr):
    """psi[nb1 + j, i] = resid[j, i] - ew[nb1 + j] * ritz[j, i]."""
    j = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < kdim
    e = tl.load(ew + nb1 + j)
    rp = resid + 2 * (j * ld_r + i)
    zp = ritz + 2 * (j * ld_r + i)
    dst = psi + 2 * ((nb1 + j) * ld_psi + i)
    tl.store(dst, tl.load(rp, mask=mask) - e * tl.load(zp, mask=mask), mask=mask)
    tl.store(dst + 1, tl.load(rp + 1, mask=mask) - e * tl.load(zp + 1, mask=mask), mask=mask)


@triton.autotune(block_configs(STREAM_BLOCKS), key=["kdim"], restore_value=["psi"])
@triton.jit
def g_psi_kernel(psi, ew, hd, sd, nb1, kdim, ld_psi, BLOCK: tl.constexpr):
    """psi[nb1 + j, i] /= denm, g_psi's smoothed preconditioner: x = hd[i] - ew[nb1 + j] * sd[i],
    denm = (1 + x + sqrt(1 + (x - 1)^2)) / 2."""
    j = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < kdim
    e = tl.load(ew + nb1 + j)
    x = tl.load(hd + i, mask=mask, other=0.0) - e * tl.load(sd + i, mask=mask, other=1.0)
    t = x - 1.0
    denm = 0.5 * (1.0 + x + tl.sqrt(1.0 + t * t))
    dst = psi + 2 * ((nb1 + j) * ld_psi + i)
    tl.store(dst, tl.load(dst, mask=mask) / denm, mask=mask)
    tl.store(dst + 1, tl.load(dst + 1, mask=mask) / denm, mask=mask)


@triton.autotune(block_configs(REDUCE_BLOCKS), key=["kdim"])
@triton.jit
def norm_kernel(psi, ew, nb1, kdim, ld_psi, BLOCK: tl.constexpr):
    """One program per band j: ew[j] = 2 sum_i |psi[nb1 + j, i]|^2 - (p0 * p0).real with p0 = psi[nb1 + j, 0] --
    the Gamma norm, QE's DDOT over the 2 * npw reals minus the doubly counted G = 0 term."""
    j = tl.program_id(0).to(tl.int64)
    row = psi + 2 * (nb1 + j) * ld_psi
    acc = tl.zeros((BLOCK,), dtype=psi.dtype.element_ty)
    for start in range(0, kdim, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < kdim
        re = tl.load(row + 2 * i, mask=mask, other=0.0)
        im = tl.load(row + 2 * i + 1, mask=mask, other=0.0)
        acc += re * re + im * im
    p0r = tl.load(row)
    p0i = tl.load(row + 1)
    tl.store(ew + j, 2.0 * tl.sum(acc, axis=0) - (p0r * p0r - p0i * p0i))


@triton.autotune(block_configs(STREAM_BLOCKS), key=["kdim"], restore_value=["psi"])
@triton.jit
def scale_kernel(psi, ew, nb1, kdim, ld_psi, BLOCK: tl.constexpr):
    """psi[nb1 + j, i] /= sqrt(ew[j]); index 0 is divided first and its imaginary part zeroed (Im psi(G = 0) = 0),
    the reference's special-cased G = 0 element."""
    j = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < kdim
    scale = tl.sqrt(tl.load(ew + j))
    dst = psi + 2 * ((nb1 + j) * ld_psi + i)
    re = tl.load(dst, mask=mask) / scale
    im = tl.load(dst + 1, mask=mask) / scale
    im = tl.where(i == 0, 0.0 * im, im)
    tl.store(dst, re, mask=mask)
    tl.store(dst + 1, im, mask=mask)


@triton.jit
def g0_real_kernel(psi, ld):
    """Im psi(b, G = 0) = 0 for one row per program (h_psi's zeroing; the initial copy's realification)."""
    band = tl.program_id(0).to(tl.int64)
    tl.store(psi + 2 * band * ld + 1, tl.load(psi + 2 * band * ld + 1) * 0.0)


def columns(rows: int, count: int) -> Callable[[dict[str, int]], tuple[int, int]]:
    """The launch grid of a (row, element block) kernel: ``rows`` programs down, ``count`` elements across in the
    BLOCK the autotuner picked."""
    return lambda meta: (rows, triton.cdiv(count, meta["BLOCK"]))


def fft3(t: torch.Tensor, forward: bool) -> torch.Tensor:
    """The 3-D FFT over axes 1..3. torch's default norms are numpy's: ifftn scales by 1/nnr and fftn does not."""
    transform = torch.fft.fftn if forward else torch.fft.ifftn
    return transform(t, dim=(1, 2, 3))


def gamma_overlap(A, B, m, n, k):
    """C[i, j] = 2 Re(sum_l conj(A[i, l]) B[j, l]) - Re(A[i, 0]) Re(B[j, 0]): QE's DGEMM('T', 'N', ..., 2.D0)
    over the 2 * k reals of each row (torch.matmul on the interleaved (re, im) views), then the Triton MYDGER(-1.D0)
    on the doubly counted G = 0 element."""
    Av = torch.view_as_real(A[:, :k]).reshape(m, 2 * k)
    Bv = torch.view_as_real(B[:, :k]).reshape(n, 2 * k)
    C = 2.0 * torch.matmul(Av, Bv.T)
    dger_kernel[lambda meta: (m, triton.cdiv(n, meta["BLOCK"]))](
        C,
        torch.view_as_real(A),
        torch.view_as_real(B),
        n,
        C.stride(0),
        A.stride(0),
        B.stride(0),
        **NO_FMA,
    )
    return C


def vloc_psi_gamma(out, x, vrs, nls, nlsm, npw, ld, nnr, n1, n2, n3, m):
    """Out += V_loc X by FFT, two real bands per complex FFT (the Gamma trick): pair p packs bands 2p / 2p + 1 of x
    into psic(nls) = x1 + i x2, psic(nlsm) = conj(x1 - i x2), transforms, multiplies by V(r) and unpacks; a lone tail
    band is packed alone. QE's grid (n1, n2, n3) is column-major, so a row is a C-order (n3, n2, n1) cube."""
    full, odd = m // 2, m % 2
    m2 = full + odd
    grid = torch.zeros((m2, nnr), dtype=x.dtype, device=x.device)
    x_ri, out_ri = torch.view_as_real(x), torch.view_as_real(out)
    if full:
        pack_kernel[columns(full, npw)](x_ri, torch.view_as_real(grid), nls, nlsm, npw, ld, nnr, 0, ODD=False)
    if odd:
        pack_kernel[columns(1, npw)](x_ri, torch.view_as_real(grid), nls, nlsm, npw, ld, nnr, full, ODD=True)
    grid = fft3(grid.view(m2, n3, n2, n1), False).reshape(m2, nnr)
    potential_kernel[columns(m2, nnr)](torch.view_as_real(grid), vrs, nnr)
    grid = fft3(grid.view(m2, n3, n2, n1), True).reshape(m2, nnr)
    grid_ri = torch.view_as_real(grid)
    if full:
        unpack_kernel[columns(full, npw)](grid_ri, out_ri, nls, nlsm, npw, ld, nnr, 0, ODD=False)
    if odd:
        unpack_kernel[columns(1, npw)](grid_ri, out_ri, nls, nlsm, npw, ld, nnr, full, ODD=True)


class Operators:
    """h_psi / s_psi at the Gamma point, on band blocks held one band per row."""

    def __init__(self, g2kin, vrs, nls, nlsm, vkb, deeq, qq, npw, npwx, n1, n2, n3, nkb, uspp):
        self.g2 = g2kin[:npw].contiguous()
        self.nls = nls.to(torch.int64).contiguous()
        self.nlsm = nlsm.to(torch.int64).contiguous()
        self.vrs = vrs.contiguous()
        self.vkb = vkb
        self.deeq = deeq
        self.qq = qq
        self.npw, self.npwx = npw, npwx
        self.n1, self.n2, self.n3 = n1, n2, n3
        self.nnr = n1 * n2 * n3
        self.nkb, self.uspp = nkb, uspp

    def h_psi(self, x):
        m, ld = x.shape
        npw, nnr = self.npw, self.nnr
        h = torch.zeros((m, ld), dtype=x.dtype, device=x.device)
        x_ri, h_ri = torch.view_as_real(x), torch.view_as_real(h)
        kinetic_kernel[columns(m, npw)](x_ri, h_ri, self.g2, npw, ld)
        vloc_psi_gamma(h, x, self.vrs, self.nls, self.nlsm, npw, ld, nnr, self.n1, self.n2, self.n3, m)
        if self.uspp and self.nkb > 0:
            # add_vuspsi: Out += vkb deeq becp with the real becp = <beta|psi> of calbec
            becp = gamma_overlap(x, self.vkb, m, self.nkb, npw)
            ps = torch.matmul(becp, self.deeq)
            h[:, :npw] += torch.matmul(ps.to(x.dtype), self.vkb[: self.nkb, :npw])
        g0_real_kernel[(m,)](h_ri, ld)  # Im (H psi)(G = 0) = 0
        return h

    def s_psi(self, x):
        m, ld = x.shape
        npw = self.npw
        s = torch.zeros((m, ld), dtype=x.dtype, device=x.device)
        s[:, :npw] = x[:, :npw]
        if self.uspp and self.nkb > 0:
            # S |psi> = |psi> + vkb qq becp at Gamma (s_psi, ultrasoft)
            becp = gamma_overlap(x, self.vkb, m, self.nkb, npw)
            ps = torch.matmul(becp, self.qq)
            s[:, :npw] += torch.matmul(ps.to(x.dtype), self.vkb[: self.nkb, :npw])
        return s


def mirror_upper(hr, sr, nbase):
    """hr(m, n) = hr(n, m) for m > n (regterg.f90 after each update): the upper triangle copied from the lower one,
    where the fresh rows live; hr(m, n) is hr[n, m] here."""
    idx = torch.arange(nbase, device=hr.device)
    upper = idx[:, None] < idx[None, :]
    for mat in (hr, sr):
        sub = mat[:nbase, :nbase]
        sub.copy_(torch.where(upper, sub.T, sub))


def fill_from_lower(mat, n):
    """The symmetric fill diaghg's driver performs: a[i, j] = a[j, i] = hr[j, i] for j >= i (the upper triangle the
    LAPACK drivers read), i.e. the [:n, :n] block mirrored from its C-order lower triangle."""
    idx = torch.arange(n, device=mat.device)
    upper = idx[:, None] < idx[None, :]
    return torch.where(upper, mat[:n, :n].T, mat[:n, :n])


def diaghg(hr, sr, n, nvec, w_out, v_out):
    """diaghg -- mirrors laxlib_rdiaghg: the real generalised solve hr v = ew sr v by the Cholesky reduction of
    dsygvd / dsygvx (itype = 1, upper triangle), keeping the lowest nvec ascending. Writes the eigenvalues into
    w_out[:nvec] and the eigenvectors into the ROWS v_out[:nvec, :n], each signed so its largest-magnitude entry
    (the first such) is positive."""
    a = fill_from_lower(hr, n)
    b = fill_from_lower(sr, n)
    chol = torch.linalg.cholesky(b)  # sr = L L^T, lower
    chol_inv = torch.linalg.inv(chol)
    t = torch.matmul(chol_inv, a)
    reduced = torch.matmul(t, chol_inv.T)
    reduced = 0.5 * (reduced + reduced.T)
    ws, ys = torch.linalg.eigh(reduced)  # ascending, orthonormal
    pivot = ys.abs().argmax(dim=0)
    vals = ys[pivot, torch.arange(n, device=ys.device)]
    ys = ys * torch.where(vals < 0, -1.0, 1.0)[None, :]
    vs = torch.linalg.solve(chol.T, ys)
    w_out[:nvec] = ws[:nvec]
    v_out[:nvec, :n] = vs[:, :nvec].T


def regterg(
    g2kin,
    vrs,
    nls,
    nlsm,
    vkb,
    deeq,
    qq,
    h_diag,
    s_diag,
    evc,
    e,
    btype,
    ethr,
    uspp,
    lrot,
    npw,
    npwx,
    nvec,
    nvecx,
    n1,
    n2,
    n3,
    nkb,
):
    """Block-Davidson real generalised eigensolver (QE regterg) over the Gamma-point plane-wave operators. Refines
    the nvec lowest eigenpairs of (H - e S) in place: e gets the eigenvalues, evc the eigenvectors. Returns
    nothing; only e is graded."""
    npw, npwx, nvec, nvecx = int(npw), int(npwx), int(nvec), int(nvecx)
    n1, n2, n3, nkb = int(n1), int(n2), int(n3), int(nkb)
    uspp, lrot = bool(uspp), bool(lrot)
    ethr = float(ethr)
    dev = evc.device
    cdt = evc.dtype
    rdt = g2kin.dtype
    nnr = n1 * n2 * n3
    empty_ethr = max(ethr * 5.0, 1.0e-5)
    ops = Operators(g2kin, vrs, nls, nlsm, vkb, deeq, qq, npw, npwx, n1, n2, n3, nkb, uspp)

    # work space (regterg.f90:131-169): one row per basis vector
    psi = torch.zeros((nvecx, npwx), dtype=cdt, device=dev)
    hpsi = torch.zeros_like(psi)
    # Allocated whatever `uspp` is and read only under it, so the name has one type on every path.
    spsi = torch.zeros_like(psi)
    hr = torch.zeros((nvecx, nvecx), dtype=rdt, device=dev)
    sr = torch.zeros_like(hr)
    vr = torch.zeros_like(hr)  # Ritz vectors, one per row
    ew = torch.zeros(nvecx, dtype=rdt, device=dev)
    conv = torch.zeros(nvec, dtype=torch.bool, device=dev)
    thr_per_band = torch.where(
        btype[:nvec] == 1,
        torch.tensor(ethr, dtype=rdt, device=dev),
        torch.tensor(empty_ethr, dtype=rdt, device=dev),
    )
    s_or_psi = spsi if uspp else psi

    notcnv = nvec + 0
    nbase = nvec + 0

    psi[:nvec] = evc[:nvec]
    g0_real_kernel[(nvec,)](torch.view_as_real(psi), npwx)  # Im psi(G = 0) = 0, for numerical stability
    hpsi[:nvec, :] = ops.h_psi(psi[:nvec, :])
    if uspp:
        spsi[:nvec, :] = ops.s_psi(psi[:nvec, :])

    # hr(i, n) = <psi_i|H|psi_n>, column n held as row n
    hr[:nbase, :nbase] = gamma_overlap(hpsi[:nbase, :], psi[:nbase, :], nbase, nbase, npw)
    if uspp:
        sr[:nbase, :nbase] = gamma_overlap(spsi[:nbase, :], psi[:nbase, :], nbase, nbase, npw)
    else:
        sr[:nbase, :nbase] = gamma_overlap(psi[:nbase, :], psi[:nbase, :], nbase, nbase, npw)

    if lrot:
        diag = torch.arange(nbase, device=dev)
        e[:nbase] = hr[diag, diag]
        vr[diag, diag] = 1.0
    else:
        diaghg(hr, sr, nbase, nvec, ew, vr)
        e[:nvec] = ew[:nvec]

    for kter in range(1, MAXTER + 1):
        # reorder the Ritz vectors so the unconverged roots come first
        unconv = torch.nonzero(~conv).flatten()
        np_ = unconv.numel()
        ew[nbase : nbase + np_] = e[unconv]
        vr[:np_] = vr[unconv]
        nb1 = nbase

        # expand the basis with the correction vectors (H - e S) |psi>
        vr_u = vr[:notcnv, :nbase].to(cdt)
        ritz = torch.zeros((notcnv, npwx), dtype=cdt, device=dev)
        resid = torch.zeros((notcnv, npwx), dtype=cdt, device=dev)
        ritz[:, :npw] = torch.matmul(vr_u, s_or_psi[:nbase, :npw])
        resid[:, :npw] = torch.matmul(vr_u, hpsi[:nbase, :npw])
        psi_ri = torch.view_as_real(psi)
        residual_kernel[columns(notcnv, npwx)](
            torch.view_as_real(resid),
            torch.view_as_real(ritz),
            psi_ri,
            ew,
            nb1,
            npwx,
            npwx,
            npwx,
            **NO_FMA,
        )

        # approximate inverse iteration (g_1psi)
        g_psi_kernel[columns(notcnv, npw)](psi_ri, ew, h_diag, s_diag, nb1, npw, npwx, **NO_FMA)

        # "normalize" the correction vectors: ew = <psi_i|psi_i>
        norm_kernel[(notcnv,)](psi_ri, ew, nb1, npw, npwx, **NO_FMA)
        scale_kernel[columns(notcnv, npwx)](psi_ri, ew, nb1, npwx, npwx)

        psi1 = psi[nb1 : nb1 + notcnv, :]
        hpsi[nb1 : nb1 + notcnv, :] = ops.h_psi(psi1)
        if uspp:
            spsi[nb1 : nb1 + notcnv, :] = ops.s_psi(psi1)

        # update the reduced matrices: the fresh columns against every basis vector
        nend = nbase + notcnv
        hr[nb1:nend, :].zero_()
        hr[nb1:nend, :nend] = gamma_overlap(hpsi[nb1:nend, :], psi[:nend, :], notcnv, nend, npw)
        sr[nb1:nend, :].zero_()
        if uspp:
            sr[nb1:nend, :nend] = gamma_overlap(spsi[nb1:nend, :], psi[:nend, :], notcnv, nend, npw)
        else:
            sr[nb1:nend, :nend] = gamma_overlap(psi[nb1:nend, :], psi[:nend, :], notcnv, nend, npw)
        nbase = nend
        mirror_upper(hr, sr, nbase)

        diaghg(hr, sr, nbase, nvec, ew, vr)

        # test for convergence
        conv = (ew[:nvec] - e[:nvec]).abs() < thr_per_band
        notcnv = int((~conv).sum())
        e[:nvec] = ew[:nvec]

        # refresh the basis when converged, too large, or at the last iteration
        if notcnv == 0 or nbase + notcnv > nvecx or kter == MAXTER:
            evc[:nvec, :] = 0.0
            evc[:nvec, :npw] = torch.matmul(vr[:nvec, :nbase].to(cdt), psi[:nbase, :npw])
            if notcnv == 0 or kter == MAXTER:
                break
            psi[:nvec, :] = evc[:nvec, :]
            if uspp:
                psi[nvec : 2 * nvec, :] = 0.0
                psi[nvec : 2 * nvec, :npw] = torch.matmul(vr[:nvec, :nbase].to(cdt), spsi[:nbase, :npw])
                spsi[:nvec, :] = psi[nvec : 2 * nvec, :]
            psi[nvec : 2 * nvec, :] = 0.0
            psi[nvec : 2 * nvec, :npw] = torch.matmul(vr[:nvec, :nbase].to(cdt), hpsi[:nbase, :npw])
            hpsi[:nvec, :] = psi[nvec : 2 * nvec, :]
            nbase = nvec + 0
            hr[:nbase, :].zero_()
            sr[:nbase, :].zero_()
            vr[:nbase, :].zero_()
            diag = torch.arange(nbase, device=dev)
            hr[diag, diag] = e[:nbase]
            sr[diag, diag] = 1.0
            vr[diag, diag] = 1.0
