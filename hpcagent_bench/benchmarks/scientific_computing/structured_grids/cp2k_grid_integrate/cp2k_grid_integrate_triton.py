"""Orthorhombic Gaussian-product integration, one task per lane, one kernel per angular class (la_max, lb_max).

float64 runs at 1/64 rate on consumer GPUs, so the kernel is arranged to need few float64 operations:
- per axis, the grid points are ranked by their distance from the product centre P: the nearest point, then the ones
  at +1, -1, +2, -2 steps, the + side being the one P lies on. Rank p is at least p / 2 steps away, so a point with
  ranks (x, y, z) can only lie in the sphere if x^2 + y^2 + z^2 <= RQ = 4 (radius / h)^2; the others (about half the
  cube) are never generated;
- the Gaussian is separable and its points equally spaced, so each axis needs one exp and a few products; all the
  constant factors go through a single exp per task;
- moments are taken in steps from the nearest point, at positions 0, 1, -1, 2, -2: their powers are signs and powers
  of two, so a row's moments are a few sums of its weighted values. x, then y, then z is summed;
- the moments are shifted to centre A, and (a|b) follows by the horizontal recurrence
  (a|b + 1_i) = (a + 1_i|b) - (B - A)_i (a|b), then is added into hab[task, b, a] where the task's ranges include it.
The radius test runs in float32; a block with a point too close to the sphere repeats it in float64 with unfused
products, as in the compiled references: a different rounding there would move whole points in or out of the sphere.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# CP2K coset order: s, x, y, z, xx, xy, xz, yy, yz, zz.
COS_X = tl.constexpr((0, 1, 0, 0, 2, 1, 1, 0, 0, 0))
COS_Y = tl.constexpr((0, 0, 1, 0, 0, 1, 0, 2, 1, 0))
COS_Z = tl.constexpr((0, 0, 0, 1, 0, 0, 1, 0, 1, 2))
NCOSET = tl.constexpr((1, 4, 10))  # cosets of angular momentum <= l
# Cosets of b by angular momentum, those sharing recurrence terms adjacent.
B_ORDER = tl.constexpr(((0,), (0, 3, 2, 1), (0, 3, 6, 8, 9, 2, 5, 7, 1, 4)))
POS = tl.constexpr((0, 1, -1, 2, -2))  # steps from the nearest point, by rank
LOG2 = tl.constexpr(tuple(max(n.bit_length() - 1, 0) for n in range(65)))
# Ranks p with p^2 <= q, at [q + 64] (none for q < 0).
COUNT = tl.constexpr((0,) * 64 + tuple(sum(p * p <= q for p in range(5)) for q in range(25)))
# First point of rank-y row j in a plane's list of (y, x) rank pairs with y^2 + x^2 <= q, at [q][j]; [q][5] is their number.
ROW_START = tl.constexpr(
    tuple(tuple(sum(p * p + y * y <= q for y in range(j) for p in range(5)) for j in range(6)) for q in range(25))
)


AHEAD = tl.constexpr(2)  # rows of hab in flight per task


def _triangle(size, rank):  # numbers the cells with index sum < size, the last index fastest
    cells, flat = 0, []
    for c in range(size**rank):
        inside = sum(c // size**r % size for r in range(rank)) < size
        flat.append(cells if inside else -1)
        cells += inside
    return tuple(flat)


# Slot of (z, y, x) with z + y + x <= lp at [lp][(z * (lp + 1) + y) * (lp + 1) + x].
TRI3 = tl.constexpr(tuple(_triangle(lp + 1, 3) for lp in range(5)))


@triton.jit
def _mul(a, b):
    # A product the compiler cannot contract into an FMA (PTX mul.rn is never fused), so every add after it rounds
    # as the references' separate multiply and add do. (enable_fp_fusion=False would do this for the whole kernel,
    # but Triton fails to compile this kernel with it.)
    if a.dtype == tl.float64:
        p = tl.inline_asm_elementwise("mul.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True,
                                      pack=1)  # fmt: skip
    else:
        p = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                      pack=1)  # fmt: skip
    return p


@triton.jit
def _repeat(v, n: tl.constexpr):  # (v, ..., v)
    out = ()
    for _ in tl.static_range(n):
        out = out + (v,)
    return out


@triton.jit
def _stack(v, N: tl.constexpr):  # N (a power of two) per-lane values -> one (BLOCK, 2, ..., 2) tile, lane-local
    LEVELS: tl.constexpr = LOG2[N]
    for level in tl.static_range(LEVELS):
        out = ()
        for i in tl.static_range(N >> (level + 1)):
            out = out + (tl.join(v[2 * i], v[2 * i + 1]),)
        v = out
    return v[0]


@triton.jit
def _unstack(s, N: tl.constexpr):  # inverse of _stack
    v = (s,)
    LEVELS: tl.constexpr = LOG2[N]
    for level in tl.static_range(LEVELS):
        out = ()
        for i in tl.static_range(1 << level):
            a, b = tl.split(v[i])
            out = out + (a, b)
        v = out
    return v


@triton.jit
def _lanes_last(s, BLOCK: tl.constexpr, N: tl.constexpr):  # _stack's tile as (BLOCK, N), column i = the i-th value
    if N == 2:
        return s
    elif N == 4:
        return tl.reshape(tl.permute(s, (0, 2, 1)), (BLOCK, 4))
    elif N == 8:
        return tl.reshape(tl.permute(s, (0, 3, 2, 1)), (BLOCK, 8))
    elif N == 16:
        return tl.reshape(tl.permute(s, (0, 4, 3, 2, 1)), (BLOCK, 16))
    else:
        return tl.reshape(tl.permute(s, (0, 5, 4, 3, 2, 1)), (BLOCK, 32))


@triton.jit
def _ltot(i):  # total angular momentum of coset i
    return (i >= 1).to(tl.int32) + (i >= 4).to(tl.int32)


@triton.jit
def _axis(dh, dh_inv, rp0, rp1, rp2, rp, AX: tl.constexpr):
    """Along one axis: the centre's cell c (floored full inverse-matrix product), whether its upper point is the
    nearest one, that point's displacement from P and the grid spacing."""
    z64 = tl.zeros(rp.shape, tl.float64)
    h = tl.load(dh + 4 * AX).to(tl.float64) + z64
    c = _mul(tl.load(dh_inv + AX).to(tl.float64) + z64, rp0) + _mul(tl.load(dh_inv + 3 + AX).to(tl.float64) + z64, rp1)
    c = libdevice.floor(c + _mul(tl.load(dh_inv + 6 + AX).to(tl.float64) + z64, rp2)).to(tl.int32)
    d = _mul(c.to(tl.float64), h) - rp
    up = d.to(tl.float32) < -0.5 * h.to(tl.float32)
    return c, up, d + tl.where(up, h, 0.0), h


@triton.jit
def _points(c, up, d0, h, size, shift, lo, hi, WIN: tl.constexpr):
    """Per rank: the grid index (Python-style periodic wrap; -1 outside the local grid), the offset from c and the
    float32 squared displacement."""
    d32, h32 = d0.to(tl.float32), h.to(tl.float32)
    h32 = tl.where(up, -h32, h32)
    index, rels, sq = (), (), ()
    for p in tl.static_range(WIN):
        rel = tl.where(up, 1 - POS[p], POS[p])
        wrapped = (((c + rel - shift) % size) + size) % size
        d = d32 + POS[p] * h32
        index = index + (tl.where((wrapped >= lo) & (wrapped < hi), wrapped, -1),)
        rels = rels + (rel,)
        sq = sq + (d * d,)
    return index, rels, sq


@triton.jit
def _gauss(d0, h, up, zp, q, first, WIN: tl.constexpr, dt: tl.constexpr):
    """By rank, first * exp(-zp (d^2 - b^2)), where b is the displacement of the most negative position; q is
    exp(-zp h^2). Also returns b."""
    B: tl.constexpr = 2 if WIN == 5 else (1 if WIN >= 3 else 0)
    hs = tl.where(up, -h, h)
    b = d0 - B * hs
    ratio = libdevice.exp((-2.0 * zp * b * hs).to(dt)) * q
    q2 = q * q
    u = first
    line = (u,)
    for i in tl.static_range(WIN - 1):
        u = u * ratio
        line = line + (u,)
        if i < WIN - 2:
            ratio = ratio * q2
    out = ()
    for p in tl.static_range(WIN):
        out = out + (line[B + POS[p]],)
    return out


@triton.jit
def _moment(a, N: tl.constexpr, M: tl.constexpr):
    """sum_p a[p] POS[p]^M over the first N ranks (N = 1 only has M = 0). Callers ask for every M, so the sums and
    differences are shared."""
    F: tl.constexpr = 1 << M
    if N == 1:
        return a[0]
    elif N == 2:
        if M == 0:
            return a[0] + a[1]
        else:
            return a[1]
    else:
        if M % 2 == 1:
            s = a[1] - a[2]
        else:
            s = a[1] + a[2]
        if N == 4:
            s = s + F * a[3]
        elif N == 5:
            if M % 2 == 1:
                s = s + F * (a[3] - a[4])
            else:
                s = s + F * (a[3] + a[4])
        if M == 0:
            s = s + a[0]
        return s


@triton.jit
def _inside(sx, sy, sz, r2, lim, RQ: tl.constexpr, WIN: tl.constexpr):
    """Float32 radius test: per plane a bit for each (y, x) rank pair, and whether some point is too close to call."""
    bits, near = (), tl.full(r2.shape, False, tl.int1)
    for k in tl.static_range(WIN):
        word = tl.zeros(r2.shape, tl.int32)
        for j in tl.static_range(WIN):
            row = sz[k] + sy[j] - r2
            for i in tl.static_range(WIN):
                if k * k + j * j + i * i <= RQ:
                    gap = row + sx[i]
                    word |= tl.where(gap <= 0.0, 1 << (5 * j + i), 0)
                    near |= tl.abs(gap) <= lim
        bits = bits + (word,)
    return bits, near


@triton.jit
def _exact_axis(c, rels, h, rp, r, WIN: tl.constexpr):
    # The references' float64 squared displacements, infinite outside their span.
    span = libdevice.div_rn(r.to(tl.float64), h).to(tl.int32)
    span += (_mul(span.to(tl.float64), h) < r.to(tl.float64)).to(tl.int32)
    out = ()
    for p in tl.static_range(WIN):
        d = _mul((c + rels[p]).to(tl.float64), h) - rp
        out = out + (tl.where(tl.abs(rels[p]) <= span, _mul(d, d), float("inf")),)
    return out


@triton.jit
def _inside_exact(sx, sy, sz, r2, RQ: tl.constexpr, WIN: tl.constexpr):
    bits = ()
    for k in tl.static_range(WIN):
        word = tl.zeros(r2.shape, tl.int32)
        for j in tl.static_range(WIN):
            row = sz[k] + sy[j]
            for i in tl.static_range(WIN):
                if k * k + j * j + i * i <= RQ:
                    word |= tl.where(row + sx[i] <= r2, 1 << (5 * j + i), 0)
        bits = bits + (word,)
    return bits


@triton.jit
def _row(ws, ux, uy, zero, FIRST: tl.constexpr, NX: tl.constexpr, LP: tl.constexpr):
    # The x moments of a row of NX points starting at ws[FIRST], times the row's y factor.
    a = ()
    for i in tl.static_range(NX):
        a = a + (ws[FIRST + i] * ux[i],)
    out = ()
    for x in tl.static_range(LP + 1):
        if NX == 1 and x > 0:
            out = out + (zero,)
        else:
            out = out + (_moment(a, NX, x) * uy,)
    return out


@triton.jit
def _sum(lines, slot: tl.constexpr, zero, N: tl.constexpr, M: tl.constexpr):
    # The order-M moment of lines[0 .. N - 1][slot]; the ranks from N on have no point that contributes to it.
    if N == 0 or (N == 1 and M > 0):
        return zero
    else:
        a = ()
        for i in tl.static_range(N):
            a = a + (lines[i][slot],)
        return _moment(a, N, M)


@triton.jit
def _gather(grid, offs, N: tl.constexpr):
    # The grid at N offsets per lane (0 where -1), by one load of a per-lane tile padded to a power of two.
    NW: tl.constexpr = 32 if N > 16 else (16 if N > 8 else (8 if N > 4 else (4 if N > 2 else 2)))
    o = _stack(offs + _repeat(tl.full(offs[0].shape, -1, tl.int32), NW - N), NW)
    return _unstack(tl.load(grid + o, mask=o >= 0, other=0.0), NW)


@triton.jit
def _plane(grid, ix, iy, iz, word, ux, uy, uz, live, GX: tl.constexpr, GY: tl.constexpr, RQ: tl.constexpr,
           LP: tl.constexpr, WIN: tl.constexpr, dt: tl.constexpr):  # fmt: skip
    """One z plane (RQ is what its rank leaves of the bound): its z factor times the moments (y, x) with
    y + x <= LP, at [y * (LP + 1) + x]."""
    ROWS: tl.constexpr = COUNT[64 + RQ]
    zero = tl.zeros(iz.shape, dt)
    offs = ()
    for j in tl.static_range(ROWS):
        base = (iz * GY + iy[j]) * GX
        ok = live & (iz >= 0) & (iy[j] >= 0)
        for i in tl.static_range(WIN):
            if j * j + i * i <= RQ:
                offs = offs + (tl.where(ok & (ix[i] >= 0) & (((word >> (5 * j + i)) & 1) != 0), base + ix[i], -1),)
    ws = _gather(grid, offs, ROW_START[RQ][5])
    rows = ()
    for j in tl.static_range(ROWS):
        rows = rows + (_row(ws, ux, uy[j], zero, ROW_START[RQ][j], COUNT[64 + RQ - j * j], LP),)
    out = ()
    for y in tl.static_range(LP + 1):
        for x in tl.static_range(LP + 1):
            if y + x > LP:
                out = out + (zero,)
            elif x > 0:  # only rows with a second x rank
                out = out + (_sum(rows, x, zero, COUNT[64 + RQ - 1], y) * uz,)
            else:
                out = out + (_sum(rows, x, zero, ROWS, y) * uz,)
    return out


@triton.jit
def _signed(v, up, N: tl.constexpr):  # up flips the axis' direction, so its odd powers
    if N % 2 == 1:
        return tl.where(up, -v, v)
    else:
        return v


@triton.jit
def _put(v, i: tl.constexpr, x):
    return v[:i] + (x,) + v[i + 1 :]


@triton.jit
def _add_below(m, pa, HI: tl.constexpr, LO: tl.constexpr):  # m[HI] += pa m[LO]
    return _put(m, HI, m[HI] + pa * m[LO])


@triton.jit
def _shift(m, pa, AX: tl.constexpr, LP: tl.constexpr):
    """Moments about a point -> about one pa below it along axis AX (0 = x): repeated m[n] += pa m[n - 1]."""
    W: tl.constexpr = LP + 1
    STRIDE: tl.constexpr = W**AX
    STRIDE_U: tl.constexpr = W if AX == 0 else 1
    STRIDE_V: tl.constexpr = W if AX == 2 else W * W
    for u in tl.static_range(W):
        for v in tl.static_range(W - u):
            for p in tl.static_range(1, (LP - u - v) + 1):
                for s in tl.static_range((LP - u - v) - p + 1):
                    m = _add_below(m, pa, TRI3[LP][u * STRIDE_U + v * STRIDE_V + ((LP - u - v) - s) * STRIDE],
                                   TRI3[LP][u * STRIDE_U + v * STRIDE_V + ((LP - u - v) - s - 1) * STRIDE])  # fmt: skip
    return m


@triton.jit
def _hrr(m, r, AX: tl.constexpr, AY: tl.constexpr, AZ: tl.constexpr, BX: tl.constexpr, BY: tl.constexpr,
         BZ: tl.constexpr, LP: tl.constexpr):  # fmt: skip
    """(a|b) from the moments about A."""
    if BX + BY + BZ == 0:
        return m[TRI3[LP][(AZ * (LP + 1) + AY) * (LP + 1) + AX]]
    else:
        X: tl.constexpr = 1 if BX > 0 else 0
        Y: tl.constexpr = 1 if BX == 0 and BY > 0 else 0
        Z: tl.constexpr = 1 - X - Y
        hi = _hrr(m, r, AX + X, AY + Y, AZ + Z, BX - X, BY - Y, BZ - Z, LP)
        lo = _hrr(m, r, AX, AY, AZ, BX - X, BY - Y, BZ - Z, LP)
        return hi - r[Y + 2 * Z] * lo


@triton.jit
def _hab_load(out, live, ib: tl.constexpr, NA: tl.constexpr, S: tl.constexpr):
    ia = tl.arange(0, S)
    return tl.load(out + (10 * ib + ia)[None, :], mask=live[:, None] & (ia < NA)[None, :], other=0.0)


@triton.jit
def _hab_row(out, old, m, r, live, lam, lbm, zero, ib: tl.constexpr, NA: tl.constexpr, LP: tl.constexpr,
             S: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    # Adds (a|b) for every coset a to the row's loaded values, written as one per-lane tile.
    ia = tl.arange(0, S)
    row = ()
    for a in tl.static_range(NA):
        row = row + (_hrr(m, r, COS_X[a], COS_Y[a], COS_Z[a], COS_X[ib], COS_Y[ib], COS_Z[ib], LP),)
    v = _lanes_last(_stack(row + _repeat(zero, S - NA), S), BLOCK, S)
    act = (live & (lbm <= COS_X[ib] + COS_Y[ib] + COS_Z[ib]))[:, None] & (ia < NA)[None, :]
    act &= lam <= _ltot(ia)[None, :]
    tl.store(out + (10 * ib + ia)[None, :], old + v, mask=act)


@triton.jit
def _accumulate(out, m, r, live, lam, lbm, zero, LA: tl.constexpr, LB: tl.constexpr,
                BLOCK: tl.constexpr):  # fmt: skip
    """One row of hab per coset b. A row is loaded AHEAD rows before it is stored, so that a block does not wait for
    memory once per row."""
    NA: tl.constexpr = NCOSET[LA]
    NB: tl.constexpr = NCOSET[LB]
    S: tl.constexpr = 16 if NA == 10 else (4 if NA == 4 else 2)
    old = ()
    for n in tl.static_range(AHEAD):
        if n < NB:
            old = old + (_hab_load(out, live, B_ORDER[LB][n], NA, S),)
    for n in tl.static_range(NB):
        _hab_row(out, old[n], m, r, live, lam, lbm, zero, B_ORDER[LB][n], NA, LA + LB, S, BLOCK)
        if n + AHEAD < NB:
            old = old + (_hab_load(out, live, B_ORDER[LB][n + AHEAD], NA, S),)


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(32, 1), (64, 2)]],
    key=["num_tasks", "GX", "GY", "LA", "LB", "RQ"],
    cache_results=True,
    restore_value=["hab"],
)
@triton.jit
def _integrate(grid, zeta, zetb, ra, rab, radius, la_min, lb_min, dh, dh_inv, scale, npts_global, npts_local,
               shift_local, border_width, hab, order, num_tasks, GX: tl.constexpr, GY: tl.constexpr, LA: tl.constexpr,
               LB: tl.constexpr, RQ: tl.constexpr, ISO: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = lane < num_tasks
    t = tl.load(order + lane, mask=live, other=0)
    dt: tl.constexpr = grid.dtype.element_ty
    LP: tl.constexpr = LA + LB
    W: tl.constexpr = LP + 1
    WIN: tl.constexpr = COUNT[64 + RQ]
    # Per-task scalars; P = A + f (B - A) is formed in the data type, as in the references.
    za = tl.load(zeta + t)
    zb = tl.load(zetb + t)
    zp = za + zb
    f = libdevice.div_rn(zb, zp)
    a0, a1, a2 = tl.load(ra + 3 * t), tl.load(ra + 3 * t + 1), tl.load(ra + 3 * t + 2)
    b0, b1, b2 = tl.load(rab + 3 * t), tl.load(rab + 3 * t + 1), tl.load(rab + 3 * t + 2)
    rp0 = (a0 + _mul(f, b0)).to(tl.float64)
    rp1 = (a1 + _mul(f, b1)).to(tl.float64)
    rp2 = (a2 + _mul(f, b2)).to(tl.float64)
    r = tl.load(radius + t)
    cx, upx, dx, hx = _axis(dh, dh_inv, rp0, rp1, rp2, rp0, 0)
    cy, upy, dy, hy = _axis(dh, dh_inv, rp0, rp1, rp2, rp1, 1)
    cz, upz, dz, hz = _axis(dh, dh_inv, rp0, rp1, rp2, rp2, 2)
    n0, n1, n2 = tl.load(npts_global), tl.load(npts_global + 1), tl.load(npts_global + 2)
    s0, s1, s2 = tl.load(shift_local), tl.load(shift_local + 1), tl.load(shift_local + 2)
    l0, l1, l2 = tl.load(border_width), tl.load(border_width + 1), tl.load(border_width + 2)
    ix, relx, sx = _points(cx, upx, dx, hx, n0, s0, l0, tl.load(npts_local) - l0, WIN)
    iy, rely, sy = _points(cy, upy, dy, hy, n1, s1, l1, tl.load(npts_local + 1) - l1, WIN)
    iz, relz, sz = _points(cz, upz, dz, hz, n2, s2, l2, tl.load(npts_local + 2) - l2, WIN)
    # lim is far above the float32 rounding of the squared distances.
    r32 = r.to(tl.float32)
    h32 = hx.to(tl.float32) + hy.to(tl.float32) + hz.to(tl.float32)
    bits, near = _inside(sx, sy, sz, r32 * r32, 3.0e-6 * (r32 * r32 + h32 * h32), RQ, WIN)
    if tl.max((near & live).to(tl.int32)) > 0:
        ex = _exact_axis(cx, relx, hx, rp0, r, WIN)
        ey = _exact_axis(cy, rely, hy, rp1, r, WIN)
        ez = _exact_axis(cz, relz, hz, rp2, r, WIN)
        bits = _inside_exact(ex, ey, ez, _mul(r, r).to(tl.float64), RQ, WIN)
    # Gaussian factors, the task's constant ones folded into z's.
    zp64 = zp.to(tl.float64)
    one = tl.full(t.shape, 1.0, dt)
    qx = libdevice.exp((-zp64 * hx * hx).to(dt))
    qy, qz = qx, qx
    if not ISO:
        qy = libdevice.exp((-zp64 * hy * hy).to(dt))
        qz = libdevice.exp((-zp64 * hz * hz).to(dt))
    B: tl.constexpr = 2 if WIN == 5 else (1 if WIN >= 3 else 0)
    bx, by, bz = dx - B * tl.where(upx, -hx, hx), dy - B * tl.where(upy, -hy, hy), dz - B * tl.where(upz, -hz, hz)
    all_ = zp64 * (bx * bx + by * by + bz * bz) + (za * f * (b0 * b0 + b1 * b1 + b2 * b2)).to(tl.float64)
    ux = _gauss(dx, hx, upx, zp64, qx, one, WIN, dt)
    uy = _gauss(dy, hy, upy, zp64, qy, one, WIN, dt)
    uz = _gauss(dz, hz, upz, zp64, qz, libdevice.exp((-all_).to(dt)), WIN, dt)
    planes = ()
    for k in tl.static_range(WIN):
        planes = planes + (_plane(grid, ix, iy, iz[k], bits[k], ux, uy, uz[k], live, GX, GY, RQ - k * k, LP, WIN, dt),)
    # z sums (over the planes that have the x and y ranks the moment needs), scaled from signed steps to lengths.
    m, zero = (), tl.zeros(t.shape, dt)
    for z in tl.static_range(W):
        for y in tl.static_range(W - z):
            for x in tl.static_range(W - z - y):
                v = _sum(planes, y * W + x, zero, COUNT[64 + RQ - (1 if x > 0 else 0) - (1 if y > 0 else 0)], z)
                if z + y + x > 0:
                    v = _signed(_signed(_signed(v * tl.load(scale + (z * 5 + y) * 5 + x), upx, x), upy, y), upz, z)
                m = m + (v,)
    if LP > 0:  # to moments about A
        m = _shift(m, (dx + (rp0 - a0.to(tl.float64))).to(dt), 0, LP)
        m = _shift(m, (dy + (rp1 - a1.to(tl.float64))).to(dt), 1, LP)
        m = _shift(m, (dz + (rp2 - a2.to(tl.float64))).to(dt), 2, LP)
    lam, lbm = tl.load(la_min + t)[:, None], tl.load(lb_min + t)
    out = hab + t.to(tl.int64)[:, None] * 100
    _accumulate(out, m, (b0, b1, b2), live, lam, lbm, zero, LA, LB, BLOCK)


def cp2k_grid_integrate(grid, zeta, zetb, ra, rab, radius, la_min, la_max, lb_min, lb_max, dh, dh_inv, npts_global,
                        npts_local, shift_local, border_width, hab, num_tasks):  # fmt: skip
    """Accumulate independent task integrals into hab, leaving inactive pairs alone."""
    n = int(num_tasks)
    if n == 0:
        return
    h = dh.diagonal().double()
    key = (3 * la_max[:n] + lb_max[:n]).to(torch.uint8)  # an 8-bit key keeps the sort to one radix pass
    key, order = torch.sort(key, stable=True)
    order = order.to(torch.int32)
    first = torch.searchsorted(key, torch.arange(10, dtype=torch.uint8, device=key.device))  # first task per class
    # One host synchronisation.
    rmax, hx, hy, hz, *first = torch.cat((radius[:n].max().double().view(1), h, first.double())).tolist()
    rq = min(24, int(4.0 * (rmax / min(hx, hy, hz)) ** 2 * (1.0 + 1e-5)))
    scale = torch.tensor([hz**z * hy**y * hx**x for z in range(5) for y in range(5) for x in range(5)],
                         dtype=grid.dtype, device=grid.device)  # fmt: skip
    for cls in range(9):
        begin, end = int(first[cls]), int(first[cls + 1])
        count = end - begin
        if count == 0:
            continue
        (la, lb), tasks = divmod(cls, 3), order[begin:end]
        blocks = lambda META, count=count: (triton.cdiv(count, META["BLOCK"]),)  # noqa: E731
        _integrate[blocks](grid, zeta, zetb, ra, rab, radius, la_min, lb_min, dh, dh_inv, scale, npts_global,
                           npts_local, shift_local, border_width, hab, tasks, count, grid.shape[2], grid.shape[1],
                           la, lb, rq, hx == hy == hz)  # fmt: skip
