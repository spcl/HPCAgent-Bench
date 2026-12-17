"""FV3 x-direction PPM flux, then an ordered linear-advection update (mord < 8); halos preserved.

Interface values are rebuilt on the fly, with the cubed-sphere edge writes applied in ia/ib/ic order. Float
constants are float64, as in the compiled references, so interface values and fluxes are formed in float64 from the
data's sums and products and rounded to the data type where those references store them. Each step is
one fused kernel sliding down i: every interface value and face flux is formed once, q_new goes to a ping-pong
buffer, so no flux array round-trips through memory; xflux is stored on the last step only.

float32 data: float64 runs at a small fraction of the float32 rate on many GPUs, so the interior interface value
and the limited flux are formed in float32 pairs (value + exact error, ~46 bits) and rounded to float32. That
rounding provably equals the float64 path's unless the pair lies within 2^-40 of a halfway point; only a block
holding such a value (rare) recomputes it in float64. The results are those of the float64 formulas.
"""

import numpy as np
import triton
import triton.language as tl


def _split(v):  # v ~= hi + lo, both float32 (~48 bits of v)
    hi = float(np.float32(v))
    return hi, float(np.float32(v - hi))


P1H, P1L = (tl.constexpr(x) for x in _split(0.5833333333333334))
P2H, P2L = (tl.constexpr(x) for x in _split(-0.08333333333333333))
P1 = tl.constexpr(0.5833333333333334)
P2 = tl.constexpr(-0.08333333333333333)


@triton.jit
def _two_sum(a, b):  # a + b = s + e exactly
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@triton.jit
def _split12(a):  # Veltkamp: a = h + l with 12-bit halves, so their products are exact in float32
    c = 4097.0 * a
    h = c - (c - a)
    return h, a - h


@triton.jit
def _two_prod(a, b):  # a * b = p + e exactly (Dekker; the launch disables FMA contraction)
    p = a * b
    ah, al = _split12(a)
    bh, bl = _split12(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@triton.jit
def _round32(hi, lo, mag):
    """fl32(hi + lo) and whether it may differ from the float64 path's rounding: hi + lo is within ~2^-46 mag of the
    exact expression, so the rounding is certain unless it lies within 2^-40 mag of a halfway point (or of a power of
    two, where the spacing changes)."""
    v, r = _two_sum(hi, lo)
    av = tl.abs(v)
    bits = av.to(tl.int32, bitcast=True)
    half_ulp = 0.5 * ((bits + 1).to(tl.float32, bitcast=True) - av)
    amb = (tl.abs(tl.abs(r) - half_ulp) <= mag * 9.094947017729282e-13) | (((bits & 0x7FFFFF) == 0) & (mag > 0))
    return v, amb


@triton.jit
def _f64(v):
    return tl.full((), v, tl.float64)


@triton.jit
def _interface(q, dxa, i, t, m, PLANE: tl.constexpr, NHALO: tl.constexpr, NI: tl.constexpr, GRID: tl.constexpr):
    # The compiled references' typing: float constants are float64, so each formula runs in float64 on the data's
    # sums and products, and al is rounded to the data type where they store it.
    o = i * PLANE + t
    qm2, qm1 = tl.load(q + o - 2 * PLANE, mask=m, other=0.0), tl.load(q + o - PLANE, mask=m, other=0.0)
    qi, qp1 = tl.load(q + o, mask=m, other=0.0), tl.load(q + o + PLANE, mask=m, other=0.0)
    s1, s2 = qm1 + qi, qm2 + qp1
    if q.dtype.element_ty == tl.float32:
        ah, ae = _two_prod(P1H + tl.zeros_like(s1), s1)
        bh, be = _two_prod(P2H + tl.zeros_like(s2), s2)
        hi, e = _two_sum(ah, bh)
        al, amb = _round32(hi, e + (ae + be) + (P1L * s1 + P2L * s2), tl.abs(ah) + tl.abs(bh))
        if tl.max((amb & m).to(tl.int32)) > 0:
            al = tl.where(amb, (_f64(P1) * s1 + _f64(P2) * s2).to(tl.float32), al)
    else:
        al = _f64(P1) * s1 + _f64(P2) * s2
    if GRID < 3:
        end = NHALO + NI - 1
        near = ((i >= NHALO - 1) & (i <= NHALO + 1)) | ((i >= end) & (i <= end + 2))
        if tl.max(near.to(tl.int32)) > 0:  # only blocks holding an edge column evaluate the edge formulas
            c1, c2, c3 = _f64(-0.14285714285714285), _f64(0.7857142857142857), _f64(0.35714285714285715)
            # Successive writes: for narrow interiors these edge regions overlap.
            al = tl.where((i == NHALO - 1) | (i == end), (c1 * qm2 + c2 * qm1 + c3 * qi).to(al.dtype), al)
            b = (i == NHALO) | (i == end + 1)
            dm2 = tl.load(dxa + o - 2 * PLANE, mask=m & b, other=1.0)
            dm1 = tl.load(dxa + o - PLANE, mask=m & b, other=1.0)
            di, dp1 = tl.load(dxa + o, mask=m & b, other=1.0), tl.load(dxa + o + PLANE, mask=m & b, other=1.0)
            left = ((_f64(2.0) * dm1 + dm2) * qm1 - dm1 * qm2) / (dm2 + dm1)
            right = ((_f64(2.0) * di + dp1) * qi - di * qp1) / (di + dp1)
            al = tl.where(b, (_f64(0.5) * (left + right)).to(al.dtype), al)
            al = tl.where((i == NHALO + 1) | (i == end + 2), (c3 * qm1 + c2 * qi + c1 * qp1).to(al.dtype), al)
    return al.to(q.dtype.element_ty)


@triton.jit
def _lt3(a, x):  # 3 a < x, with 3 a exact (the float64 product the references compare): 3 a = p + e
    p, e = _two_prod(tl.full(a.shape, 3.0, a.dtype), a)
    return (p < x) | ((p == x) & (e < 0.0))


@triton.jit
def _face_flux(am1, ai, ap1, qi, qm1, c, MORD: tl.constexpr):
    """Flux through the face left of cell i, from the interface values al(i-1), al(i), al(i+1)."""
    bl, br, bl_m1, br_m1 = ai - qi, ap1 - qi, am1 - qm1, ai - qm1
    b0, b0_m1 = bl + br, bl_m1 + br_m1
    if MORD == 5:
        smt = (bl * br < 0.0) | (bl_m1 * br_m1 < 0.0)
    elif qi.dtype == tl.float32:
        smt = _lt3(tl.abs(b0), tl.abs(bl - br)) | _lt3(tl.abs(b0_m1), tl.abs(bl_m1 - br_m1))
    else:
        smt = (_f64(3.0) * tl.abs(b0) < tl.abs(bl - br)) | (_f64(3.0) * tl.abs(b0_m1) < tl.abs(bl_m1 - br_m1))
    if qi.dtype == tl.float32:
        # The taken branch only: c > 0 -> qm1 + (1 - c) (br_m1 - c b0_m1), else qi + (1 + c) (bl + c b0); with
        # cc = -c or c, both are base + (1 + cc) (x + cc y) (negation is exact, so the float32 x + cc y is the same).
        pos = c > 0.0
        base = tl.where(pos, qm1, qi)
        cc = tl.where(pos, -c, c)
        t = tl.where(pos, br_m1, bl) + cc * tl.where(pos, b0_m1, b0)
        sh, sl = _two_sum(tl.full(c.shape, 1.0, tl.float32), cc)
        ph, pe = _two_prod(sh, t)
        hi, e = _two_sum(base, ph)
        v, amb = _round32(hi, e + (pe + sl * t), tl.abs(base) + tl.abs(ph))
        amb &= smt
        if tl.max(amb.to(tl.int32)) > 0:
            v = tl.where(amb, (base.to(tl.float64) + (_f64(1.0) + cc) * t).to(tl.float32), v)
        flux = tl.where(smt, v, base)
    else:
        lim = smt.to(tl.float64)
        pos = qm1 + (_f64(1.0) - c) * (br_m1 - c * b0_m1) * lim
        neg = qi + (_f64(1.0) + c) * (bl + c * b0) * lim
        flux = tl.where(c > 0.0, pos, neg).to(qi.dtype)
    return flux


# A step writes q_new and xflux, neither of which it reads, so trials need no restore.
# Best-first (full sweep, XL float32): the harness tries only the first four.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b, "R": r}, num_warps=w)
             for b, r, w in [(128, 64, 2), (256, 64, 4), (256, 32, 4), (128, 16, 2), (512, 32, 4), (256, 16, 4),
                             (512, 64, 8), (512, 16, 8), (128, 32, 4), (256, 32, 8)]],
    key=["NHALO", "NI", "PLANE", "MORD", "GRID"],
    cache_results=True,
)
@triton.jit
def _step(q, q_new, courant, dxa, xflux, NHALO: tl.constexpr, NI: tl.constexpr, PLANE: tl.constexpr,
          MORD: tl.constexpr, GRID: tl.constexpr, WRITE_FLUX: tl.constexpr, BLOCK: tl.constexpr,
          R: tl.constexpr):  # fmt: skip
    """One timestep for R interior rows of a BLOCK-wide (j, k) strip: the program slides down i, so each interface
    value and each face flux is formed once and reused by the neighbouring cells; q_new = q - c * dflux."""
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = t < PLANE
    r0 = tl.program_id(1) * R
    i0 = NHALO + r0
    row = i0 + tl.zeros_like(t)  # the interface helper takes a per-lane row
    am1 = _interface(q, dxa, row - 1, t, m, PLANE, NHALO, NI, GRID)
    a0 = _interface(q, dxa, row, t, m, PLANE, NHALO, NI, GRID)
    ap1 = _interface(q, dxa, row + 1, t, m, PLANE, NHALO, NI, GRID)
    o = i0 * PLANE + t
    q0, c0 = tl.load(q + o, mask=m, other=0.0), tl.load(courant + o, mask=m, other=0.0)
    f = _face_flux(am1, a0, ap1, q0, tl.load(q + o - PLANE, mask=m, other=0.0), c0, MORD)
    for r in range(0, tl.minimum(R, NI - r0)):
        i = i0 + r
        o = i * PLANE + t
        ap2 = _interface(q, dxa, row + r + 2, t, m, PLANE, NHALO, NI, GRID)
        qp1, cp1 = tl.load(q + o + PLANE, mask=m, other=0.0), tl.load(courant + o + PLANE, mask=m, other=0.0)
        fp1 = _face_flux(a0, ap1, ap2, qp1, q0, cp1, MORD)
        tl.store(q_new + o, q0 - c0 * (fp1 - f), mask=m)
        if WRITE_FLUX:
            tl.store(xflux + o, f, mask=m)
            tl.store(xflux + o + PLANE, fp1, mask=m & (i == NHALO + NI - 1))
        a0, ap1, q0, c0, f = ap1, ap2, qp1, cp1, fp1


def fv3_xppm(q, courant, dxa, xflux, nhalo, ni, nj, nk, iord, grid_type, nsteps):
    """Advance q in place and leave the last timestep's interface flux in xflux."""
    nhalo, ni, plane, nsteps = int(nhalo), int(ni), int(nj) * int(nk), int(nsteps)
    if nsteps <= 0 or ni * plane == 0:
        return
    src, dst = q, q.clone()  # ping-pong; the clone carries the halos, which no step writes
    grid = lambda META: (triton.cdiv(plane, META["BLOCK"]), triton.cdiv(ni, META["R"]))  # noqa: E731
    for step in range(nsteps):
        _step[grid](
            src, dst, courant, dxa, xflux, nhalo, ni, plane, abs(int(iord)), int(grid_type), step == nsteps - 1,
            enable_fp_fusion=False,
        )
        src, dst = dst, src
    if src is not q:
        q.copy_(src)
