"""FV3 x-direction PPM flux, then an ordered linear-advection update (mord < 8); halos preserved.

Interface values are rebuilt on the fly, with the cubed-sphere edge writes applied in ia/ib/ic order. Float
constants are float64, as in the compiled references, so interface values and fluxes are formed in float64 from the
data's sums and products and rounded to the data type where those references store them. A launch advances STEPS
timesteps in one slide down i, each step a few rows behind the one before, so every interface value and face flux is
formed once and neither the fluxes nor the fields in between reach memory; xflux is stored by the last launch only.

float32 data: float64 runs at a small fraction of the float32 rate on many GPUs, so the interior interface value
and the limited flux are formed in float32 pairs (value + exact error, ~45 bits) and rounded to float32. That
rounding provably equals the float64 path's unless the pair lies within 2^-44 of a halfway point. For interface
values that is common (one in eight), and the products' remainders modulo 3 then settle the rounding as float64 would;
the rare remaining cases are recomputed in float64. The results are those of the float64 formulas.
"""

import numpy as np
import torch
import triton
import triton.language as tl


def _split(v):  # v ~= hi + lo, both float32 (~48 bits of v)
    hi = float(np.float32(v))
    return hi, float(np.float32(v - hi))


P1H, P1L = (tl.constexpr(x) for x in _split(0.5833333333333334))
P2H, P2L = (tl.constexpr(x) for x in _split(-0.08333333333333333))
P1 = tl.constexpr(0.5833333333333334)
P2 = tl.constexpr(-0.08333333333333333)
STEPS = 2  # timesteps per launch; more cost registers without saving time (XL: 38 ms at 2, 40 at 3, 43 at 4)


@triton.jit
def _two_sum(a, b):  # a + b = s + e exactly
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@triton.jit
def _two_prod(a, b):
    """a * b = p + e exactly: e is one fused multiply-add. Written as PTX because the launch disables contraction, so
    Triton itself emits no FMA."""
    p = a * b
    e = tl.inline_asm_elementwise("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [a, b, -p], dtype=tl.float32,
                                  is_pure=True, pack=1)  # fmt: skip
    return p, e


@triton.jit
def _round32(hi, lo, mag):
    """fl32(hi + lo) and whether it may differ from the float64 path's rounding: hi + lo is within 2^-45 mag of the
    exact expression, so the rounding is certain unless it lies within 2^-44 mag of a halfway point (or of a power of
    two, where the spacing changes)."""
    v, r = _two_sum(hi, lo)
    av = tl.abs(v)
    bits = av.to(tl.int32, bitcast=True)
    half_ulp = 0.5 * ((bits + 1).to(tl.float32, bitcast=True) - av)
    amb = ((tl.abs(tl.abs(r) - half_ulp) <= mag * 5.684341886080802e-14) | ((bits & 0x7FFFFF) == 0)) & (mag > 0)
    return v, r, amb


@triton.jit
def _mod3(sig):
    return sig - 3 * ((sig * 10923) >> 15)


@triton.jit
def _resolve_tie(v, r, s1, s2):
    """fl32(fl64(fl64(P1 s1) + fl64(P2 s2))) where that sum lies next to the midpoint between v and its neighbour on
    r's side. (7 s1 - s2) / 12 is then exactly that midpoint: with the exponents allowed below, its multiples of
    1/12 are too coarse to come that close otherwise. So only the float64 rounding errors of the two products decide.
    P1 = 7/12 + 2^-53/3 and P2 = -(1/12 - 2^-56/3), which makes three times each error a small whole number of the
    product's last place, given by the significand modulo 3 and its size. Their sum moves the float64 sum off the
    midpoint when it exceeds half of that sum's last place. Everything below is scaled by 2^53. Also returns whether
    the exponents allow this."""
    b1, b2, bv = s1.to(tl.int32, bitcast=True), s2.to(tl.int32, bitcast=True), v.to(tl.int32, bitcast=True)
    g1, g2 = (b1 & 0x7FFFFF) | 0x800000, (b2 & 0x7FFFFF) | 0x800000
    # sig mod 3 through its base-4096 digits (4096 = 1 modulo 3), so that all products stay below 2^31
    m1, m2 = _mod3((g1 & 4095) + (g1 >> 12)), _mod3((g2 & 4095) + (g2 >> 12))
    # Products from these significands on are twice as large, and so is their last place.
    h1, h2 = g1 >= 0xDB6DB7, g2 > 0xC00000
    e1 = tl.where(h1, 2 * m1, tl.where(m1 == 0, tl.where(g1 > 0xC00000, 3, 0), 3 - m1))  # both in units of the
    e2 = tl.where(h2, 2 * m2, tl.where(m2 == 0, 0, 3 - m2))  # smaller last place
    p1 = (b1 & -0x800000).to(tl.float32, bitcast=True)
    p2 = 0.125 * (b2 & -0x800000).to(tl.float32, bitcast=True)
    pv = (bv & 0x7F800000).to(tl.float32, bitcast=True)
    off = e1.to(tl.float32) * p1 + e2.to(tl.float32) * p2
    u1, u2 = tl.where(h1, 2.0, 1.0) * tl.abs(p1), tl.where(h2, 2.0, 1.0) * tl.abs(p2)
    ok = (u1 >= u2) & (u1 <= 8192.0 * u2) & (2.0 * pv >= u2) & (2.0 * pv <= 1048576.0 * u2) & ((bv & 0x7FFFFF) != 0)
    ok &= u2 > 1e-30
    other = tl.where((r > 0) == (v > 0), bv + 1, bv - 1).to(tl.float32, bitcast=True)
    even = tl.where((bv & 1) == 0, v, other)
    return tl.where(off > 3.0 * pv, tl.maximum(v, other), tl.where(off < -3.0 * pv, tl.minimum(v, other), even)), ok


@triton.jit
def _f64(v):
    return tl.full((), v, tl.float64)


@triton.jit
def _interface(qm2, qm1, qi, qp1, dxa, i, t, m, live, PLANE: tl.constexpr, NHALO: tl.constexpr, NI: tl.constexpr,
               GRID: tl.constexpr):  # fmt: skip
    """Interface value al of row i from q(i-2 .. i+1)."""
    # The compiled references' typing: float constants are float64, so each formula runs in float64 on the data's
    # sums and products, and al is rounded to the data type where they store it.
    s1, s2 = qm1 + qi, qm2 + qp1
    if qi.dtype == tl.float32:
        ah, ae = _two_prod(P1H + tl.zeros_like(s1), s1)
        bh, be = _two_prod(P2H + tl.zeros_like(s2), s2)
        hi, e = _two_sum(ah, bh)
        al, r, amb = _round32(hi, e + (ae + be) + (P1L * s1 + P2L * s2), tl.abs(ah) + tl.abs(bh))
        tie, ok = _resolve_tie(al, r, s1, s2)
        al = tl.where(amb & ok, tie, al)
        amb = amb & ~ok & live
        if tl.max(amb.to(tl.int32)) > 0:
            al = tl.where(amb, (_f64(P1) * s1 + _f64(P2) * s2).to(tl.float32), al)
    else:
        al = _f64(P1) * s1 + _f64(P2) * s2
    if GRID < 3:
        end = NHALO + NI - 1
        c1, c2, c3 = _f64(-0.14285714285714285), _f64(0.7857142857142857), _f64(0.35714285714285715)
        # Successive writes: for narrow interiors these edge rows coincide.
        if (i == NHALO - 1) | (i == end):
            al = (c1 * qm2 + c2 * qm1 + c3 * qi).to(al.dtype)
        if (i == NHALO) | (i == end + 1):
            o = i * PLANE + t
            dm2, dm1 = tl.load(dxa + o - 2 * PLANE, mask=m, other=1.0), tl.load(dxa + o - PLANE, mask=m, other=1.0)
            di, dp1 = tl.load(dxa + o, mask=m, other=1.0), tl.load(dxa + o + PLANE, mask=m, other=1.0)
            left = ((_f64(2.0) * dm1 + dm2) * qm1 - dm1 * qm2) / (dm2 + dm1)
            right = ((_f64(2.0) * di + dp1) * qi - di * qp1) / (di + dp1)
            al = (_f64(0.5) * (left + right)).to(al.dtype)
        if (i == NHALO + 1) | (i == end + 2):
            al = (c3 * qm1 + c2 * qi + c1 * qp1).to(al.dtype)
    return al.to(qi.dtype)


@triton.jit
def _lt3(a, x):  # 3 a < x, with 3 a exact (the float64 product the references compare): 3 a = p + e
    p, e = _two_prod(tl.full(a.shape, 3.0, a.dtype), a)
    return (p < x) | ((p == x) & (e < 0.0))


@triton.jit
def _face_flux(am1, ai, ap1, qi, qm1, c, live, MORD: tl.constexpr):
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
        v, _, amb = _round32(hi, e + (pe + sl * t), tl.abs(base) + tl.abs(ph))
        amb &= smt & live
        if tl.max(amb.to(tl.int32)) > 0:
            v = tl.where(amb, (base.to(tl.float64) + (_f64(1.0) + cc) * t).to(tl.float32), v)
        flux = tl.where(smt, v, base)
    else:
        lim = smt.to(tl.float64)
        pos = qm1 + (_f64(1.0) - c) * (br_m1 - c * b0_m1) * lim
        neg = qi + (_f64(1.0) + c) * (bl + c * b0) * lim
        flux = tl.where(c > 0.0, pos, neg).to(qi.dtype)
    return flux


@triton.jit
def _push(v, st, courant, dxa, i, start, t, m, PLANE: tl.constexpr, NHALO: tl.constexpr, NI: tl.constexpr,
          MORD: tl.constexpr, GRID: tl.constexpr):  # fmt: skip
    """Feed row i of one step's input field to that step. st holds its rows i-1, i-2, i-3, its interface values
    al(i-2), al(i-3), and the Courant number and flux of face i-3. Returns row i-3 of the step's output, the flux
    through face i-2, and the next st."""
    q1, q2, q3, a2, a3, c3, f3 = st
    live = m & (i >= start + 3) & (i < NI + 2 * NHALO)  # q1 .. q3 and v are rows of the field, not start-up zeros
    a1 = _interface(q3, q2, q1, v, dxa, i - 1, t, m, live, PLANE, NHALO, NI, GRID)
    face = i - 2
    c2 = tl.load(courant + face * PLANE + t, mask=m & (face >= NHALO) & (face <= NHALO + NI), other=0.0)
    f2 = _face_flux(a3, a2, a1, q2, q3, c2, live, MORD)
    out = tl.where((i - 3 >= NHALO) & (i - 3 < NHALO + NI), q3 - c3 * (f2 - f3), q3)  # halo rows pass unchanged
    return out, f2, (v, q1, q2, a1, a2, c2, f2)


# A launch writes q_new and xflux, neither of which it reads, so trials need no restore. Best-first (XL float32).
@triton.autotune(
    configs=[triton.Config({"BLOCK": b, "R": r}, num_warps=w)
             for b, r, w in [(64, 200, 1), (64, 350, 1), (128, 350, 1), (128, 350, 2)]],
    key=["NHALO", "NI", "PLANE", "MORD", "GRID", "T"],
    cache_results=True,
)
@triton.jit
def _steps(q, q_new, courant, dxa, xflux, NHALO: tl.constexpr, NI: tl.constexpr, PLANE: tl.constexpr,
           MORD: tl.constexpr, GRID: tl.constexpr, T: tl.constexpr, WRITE_FLUX: tl.constexpr, BLOCK: tl.constexpr,
           R: tl.constexpr):  # fmt: skip
    """T timesteps for R interior rows of a BLOCK-wide (j, k) strip. The program slides down i once; step s works
    3 s rows behind the first, on the rows step s - 1 has just formed, so the intermediate fields never reach memory."""
    t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = t < PLANE
    lo = NHALO + tl.program_id(0) * R  # the row ranges run fastest, spreading the float64 edge rows over the SMs
    hi = tl.minimum(lo + R, NHALO + NI)
    zero = tl.zeros([BLOCK], q.dtype.element_ty)
    st = ()
    for _ in tl.static_range(T):
        st = st + ((zero, zero, zero, zero, zero, zero, zero),)
    # Rows lo - 3 T and later determine the outputs from lo on; what the steps form before that is discarded.
    start = tl.maximum(lo - 3 * T, 0)
    for i in range(start, hi + 3 * T):
        v = tl.load(q + i * PLANE + t, mask=m & (i < NI + 2 * NHALO), other=0.0)
        flux = v
        nxt = ()
        for s in tl.static_range(T):
            v, flux, one = _push(v, st[s], courant, dxa, i - 3 * s, start, t, m, PLANE, NHALO, NI, MORD, GRID)
            nxt = nxt + (one,)
        st = nxt
        row = i - 3 * T
        tl.store(q_new + row * PLANE + t, v, mask=m & (row >= lo))
        if WRITE_FLUX:
            face = row + 1
            tl.store(xflux + face * PLANE + t, flux, mask=m & (face >= lo) & ((face < hi) | (face == NHALO + NI)))


def fv3_xppm(q, courant, dxa, xflux, nhalo, ni, nj, nk, iord, grid_type, nsteps):
    """Advance q in place and leave the last timestep's interface flux in xflux."""
    nhalo, ni, plane, nsteps = int(nhalo), int(ni), int(nj) * int(nk), int(nsteps)
    if nsteps <= 0 or ni * plane == 0:
        return
    src, dst = q, torch.empty_like(q)  # ping-pong; the halos, which no step writes, are copied once
    dst[:nhalo] = q[:nhalo]
    dst[nhalo + ni :] = q[nhalo + ni :]
    grid = lambda META: (triton.cdiv(ni, META["R"]), triton.cdiv(plane, META["BLOCK"]))  # noqa: E731
    while nsteps > 0:
        T = min(STEPS, nsteps)
        nsteps -= T
        _steps[grid](
            src, dst, courant, dxa, xflux, nhalo, ni, plane, abs(int(iord)), int(grid_type), T, nsteps == 0,
            enable_fp_fusion=False,
        )  # fmt: skip
        src, dst = dst, src
    if src is not q:
        q.copy_(src)
