"""Orthorhombic Gaussian-product integration, one task per lane, streamed through registers.

Tasks are grouped by their angular class (la_max, lb_max), and each class runs two kernels unrolled for it: _cube
contracts each task's cube into cxyz (the sums with z + y + x <= la_max + lb_max, through a scratch buffer) and
_expand turns cxyz into the task's hab pairs:
- per axis, the grid indices, in/out flags and displacements d from the product centre P of the WIN offsets that can
  lie within the radius (the cube has five, but the radius usually reaches only four), and the table
  pol[ic][rel] = exp(-zetp d^2) d^ic;
- the cube is contracted x, then y, then z, streaming one (k, j) row at a time, so only the cxyz sums, the partial
  (y, x) sums of the current z plane and the x and y tables stay live;
- each Cartesian pair is then the alpha-weighted sum of cxyz, alpha being the binomial expansion of
  (x - A)^a (x - B)^b about P, and is added into hab[task, b, a] if the task's angular ranges include it.
Every grid-point decision (the centre's floor, the span test, the radius test) is float64 with unfused products, as
in the compiled references; a different rounding there would move whole points in or out of the cube. The tables
and contractions run in the data's precision.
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


def _triangle(size, rank):  # numbers the cells with index sum < size, the last index fastest
    cells, flat = {}, []
    for c in range(size**rank):
        idx = [c // size**r % size for r in range(rank)]
        cells[c] = len([x for x in cells.values() if x >= 0]) if sum(idx) < size else -1
        flat.append(max(cells[c], 0))
    return tuple(flat)


# Slot of (y, x) with y + x <= lp at [lp][y * (lp + 1) + x], and of (z, y, x) with z + y + x <= lp.
TRI2 = tl.constexpr(tuple(_triangle(lp + 1, 2) for lp in range(5)))
TRI3 = tl.constexpr(tuple(_triangle(lp + 1, 3) for lp in range(5)))
LOG2 = tl.constexpr(tuple(max(n.bit_length() - 1, 0) for n in range(65)))
N_TRI2 = tl.constexpr((1, 3, 6, 10, 15))
N_TRI3 = tl.constexpr((1, 4, 10, 20, 35))
POW2 = tl.constexpr((2, 4, 16, 32, 64))  # N_TRI3 padded to a power of two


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
def _add(acc, i: tl.constexpr, v):  # acc[i] += v on a tuple of per-lane values
    return acc[:i] + (acc[i] + v,) + acc[i + 1 :]


@triton.jit
def _point(coord, rel, span, h64, rp, size, shift, lo, hi):
    # Grid index (Python-style periodic wrap), whether the point is in the span and the local grid, and its
    # float64 displacement from the product centre.
    c = coord + rel
    wrapped = (((c - shift) % size) + size) % size
    ok = (span >= tl.abs(rel)) & (wrapped >= lo) & (wrapped < hi)
    d = _mul(c.to(tl.float64), h64) - rp
    return wrapped, ok, d


@triton.jit
def _axis(dh, dh_inv, n_global, n_local, shift_local, border, rp0, rp1, rp2, rp, r, r2, AX: tl.constexpr,
          WIN: tl.constexpr):  # fmt: skip
    """The cube along one axis: (grid index, in-cube flag, float64 displacement) for the WIN offsets from the first
    one within the radius (offsets run from -2 to 2)."""
    z64 = tl.zeros(rp.shape, tl.float64)
    h = tl.load(dh + 4 * AX)
    h64 = h.to(tl.float64) + z64
    # Full inverse-matrix product and floor, including negative centres.
    c = _mul(tl.load(dh_inv + AX).to(tl.float64) + z64, rp0) + _mul(tl.load(dh_inv + 3 + AX).to(tl.float64) + z64, rp1)
    c = libdevice.floor(c + _mul(tl.load(dh_inv + 6 + AX).to(tl.float64) + z64, rp2)).to(tl.int32)
    span = libdevice.div_rn(r, h + tl.zeros(r.shape, r.dtype)).to(tl.int32)
    span += (span.to(tl.float64) * h64 < r.to(tl.float64)).to(tl.int32)
    size = tl.load(n_global + AX)
    shift = tl.load(shift_local + AX)
    lo = tl.load(border + AX)
    hi = tl.load(n_local + AX) - lo
    first = tl.full(rp.shape, -2, tl.int32)
    if WIN < 5:  # skip the leading offsets outside the radius (the last window start is 2 - WIN + 1)
        far = tl.full(rp.shape, True, tl.int1)
        for i in tl.static_range(5 - WIN):
            d = _mul((c - 2 + i).to(tl.float64), h64) - rp
            far &= _mul(d, d) > r2
            first += far.to(tl.int32)
    out = ()
    for i in tl.static_range(WIN):
        out = out + (_point(c, first + i, span, h64, rp, size, shift, lo, hi),)
    return out


@triton.jit
def _pol(p, zp, LP: tl.constexpr, dt: tl.constexpr):
    # The table row pol[ic] = exp(-zp d^2) d^ic at one cube offset; the exponent is float64 as the references'.
    d = p[2]
    u = libdevice.exp((-zp.to(tl.float64) * d * d).to(dt))
    out = (u,)
    for _ in tl.static_range(LP):
        u = u * d.to(dt)
        out = out + (u,)
    return out


@triton.jit
def _in_sphere(dzy, dx2, r2, WIN: tl.constexpr, N: tl.constexpr):
    """dzy[j] + dx2[i] <= r2 (a float64 sum and test) for a plane's WIN^2 points, as one _stack tile of N flags. The
    test runs in float32; only a block holding a sum too close to r2 for that repeats it in float64."""
    no = _repeat(tl.full(r2.shape, 1.0, tl.float32), N - WIN * WIN)
    r2s = r2.to(tl.float32)
    gaps = ()
    for j in tl.static_range(WIN):
        row = dzy[j].to(tl.float32) - r2s
        for i in tl.static_range(WIN):
            gaps = gaps + (row + dx2[i].to(tl.float32),)
    gap = _stack(gaps + no, N)
    inside = gap <= 0.0
    lim = _stack(_repeat(r2s * 1.0e-5, N), N)  # far above the float32 rounding of sums near r2
    if tl.max((tl.abs(gap) <= lim).to(tl.int32)) > 0:
        exact = ()
        for j in tl.static_range(WIN):
            for i in tl.static_range(WIN):
                exact = exact + (dzy[j] + dx2[i] <= r2,)
        inside = _stack(exact + _repeat(tl.full(r2.shape, False, tl.int1), N - WIN * WIN), N)
    return inside


@triton.jit
def _alpha(pa, pb):
    """Coefficients of u^ls in (u + pa)^a (u + pb)^b, indexed [3 * a + b][ls]."""
    one = tl.full(pa.shape, 1.0, pa.dtype)
    pa2, pb2, papb = pa * pa, pb * pb, pa * pb
    return ((one,), (pb, one), (pb2, 2 * pb, one),
            (pa, one), (papb, pa + pb, one), (pa * pb2, pb2 + 2 * papb, pa + 2 * pb, one),
            (pa2, 2 * pa, one), (pa2 * pb, pa2 + 2 * papb, 2 * pa + pb, one),
            (pa2 * pb2, 2 * pa2 * pb + 2 * pa * pb2, pa2 + 4 * papb + pb2, 2 * pa + 2 * pb, one))  # fmt: skip


@triton.jit
def _ltot(i):  # total angular momentum of coset i
    return (i >= 1).to(tl.int32) + (i >= 4).to(tl.int32)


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
def _iota(like, N: tl.constexpr):  # 0 .. N - 1 in _stack's arrangement
    q = ()
    for i in tl.static_range(N):
        q = q + (tl.full(like.shape, i, tl.int32),)
    return _stack(q, N)


@triton.jit
def _task(zeta, zetb, ra, rab, t):
    """Per-task scalars: zeta_p, f = zeta_b / zeta_p, A, A->B and the product centre P = A + f (B - A), formed in
    the data type (as the references') and widened to float64."""
    za, zb = tl.load(zeta + t), tl.load(zetb + t)
    zp = za + zb
    f = libdevice.div_rn(zb, zp)
    a0, a1, a2 = tl.load(ra + 3 * t), tl.load(ra + 3 * t + 1), tl.load(ra + 3 * t + 2)
    b0, b1, b2 = tl.load(rab + 3 * t), tl.load(rab + 3 * t + 1), tl.load(rab + 3 * t + 2)
    rp0 = (a0 + _mul(f, b0)).to(tl.float64)
    rp1 = (a1 + _mul(f, b1)).to(tl.float64)
    rp2 = (a2 + _mul(f, b2)).to(tl.float64)
    return za, zp, f, (a0, a1, a2), (b0, b1, b2), (rp0, rp1, rp2)


# Two kernels, so each stays small enough to compile quickly (Triton's coalescing pass grows with the program's size
# times its memory operations). Best-first (full sweep, XL float64): the harness tries only the first four.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(32, 1), (64, 2)]],
    key=["GX", "GY", "LP", "WIN"],
    cache_results=True,
)
@triton.jit
def _cube(grid, zeta, zetb, ra, rab, radius, dh, dh_inv, npts_global, npts_local, shift_local, border_width, cx, order,
          num_tasks, GX: tl.constexpr, GY: tl.constexpr, LP: tl.constexpr, WIN: tl.constexpr,
          BLOCK: tl.constexpr):  # fmt: skip
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = lane < num_tasks
    t = tl.load(order + lane, mask=live, other=0)
    dt: tl.constexpr = grid.dtype.element_ty
    W: tl.constexpr = LP + 1
    N2: tl.constexpr = N_TRI2[LP]
    N3: tl.constexpr = N_TRI3[LP]
    _, zp, _, _, _, rp = _task(zeta, zetb, ra, rab, t)
    rp0, rp1, rp2 = rp
    r = tl.load(radius + t)
    r2 = (r * r).to(tl.float64)
    geo = (dh, dh_inv, npts_global, npts_local, shift_local, border_width, rp0, rp1, rp2)
    px_ = _axis(*geo, rp0, r, r2, 0, WIN)
    py_ = _axis(*geo, rp1, r, r2, 1, WIN)
    pz_ = _axis(*geo, rp2, r, r2, 2, WIN)
    polx, poly, dx2, dy2 = (), (), (), ()
    for i in tl.static_range(WIN):
        polx = polx + (_pol(px_[i], zp, LP, dt),)
        poly = poly + (_pol(py_[i], zp, LP, dt),)
        dx2 = dx2 + (_mul(px_[i][2], px_[i][2]),)
        dy2 = dy2 + (_mul(py_[i][2], py_[i][2]),)
    zero = tl.zeros([BLOCK], dt)
    NW: tl.constexpr = 32 if WIN == 5 else 16  # a plane's WIN^2 points, padded to a power of two
    cxyz = _repeat(zero, N3)
    for k in tl.static_range(WIN):
        dz2 = _mul(pz_[k][2], pz_[k][2])
        # The plane's grid offsets (-1 where the point is outside the cube), gathered by one load of a per-lane tile.
        offs, dzy = (), ()
        for j in tl.static_range(WIN):
            dzy = dzy + (dz2 + dy2[j],)
            row_ok = pz_[k][1] & py_[j][1] & live
            base = (pz_[k][0] * GY + py_[j][0]) * GX
            for i in tl.static_range(WIN):
                offs = offs + (tl.where(row_ok & px_[i][1], base + px_[i][0], -1),)
        offs = _stack(offs + _repeat(tl.full(t.shape, -1, tl.int32), NW - WIN * WIN), NW)
        ws = _unstack(tl.load(grid + offs, mask=(offs >= 0) & _in_sphere(dzy, dx2, r2, WIN, NW), other=0.0), NW)
        t2 = _repeat(zero, N2)
        for j in tl.static_range(WIN):
            for x in tl.static_range(W):
                t1 = zero  # sum_i w pol_x[x][i]
                for i in tl.static_range(WIN):
                    t1 += ws[WIN * j + i] * polx[i][x]
                for y in tl.static_range(W - x):
                    t2 = _add(t2, TRI2[LP][y * W + x], poly[j][y] * t1)
        polz = _pol(pz_[k], zp, LP, dt)
        for z in tl.static_range(W):
            for y in tl.static_range(W - z):
                for x in tl.static_range(W - z - y):
                    cxyz = _add(cxyz, TRI3[LP][(z * W + y) * W + x], polz[z] * t2[TRI2[LP][y * W + x]])
    NC: tl.constexpr = POW2[LP]
    q = _iota(t, NC)
    o = _stack(_repeat(lane * NC, NC), NC) + q
    tl.store(cx + o, _stack(cxyz + _repeat(zero, NC - N3), NC),
             mask=(q < N3) & _stack(_repeat(live, NC), NC))  # fmt: skip


@triton.jit
def _pair(cxyz, ax_, ay_, az_, zero, ia: tl.constexpr, ib: tl.constexpr, LP: tl.constexpr):
    # The alpha-weighted sum of cxyz for cosets ia (centre A) and ib (centre B).
    W: tl.constexpr = LP + 1
    ex = ax_[3 * COS_X[ia] + COS_X[ib]]
    ey = ay_[3 * COS_Y[ia] + COS_Y[ib]]
    ez = az_[3 * COS_Z[ia] + COS_Z[ib]]
    val = zero
    for z in tl.static_range(COS_Z[ia] + COS_Z[ib] + 1):
        sy = zero
        for y in tl.static_range(COS_Y[ia] + COS_Y[ib] + 1):
            sx = zero
            for x in tl.static_range(COS_X[ia] + COS_X[ib] + 1):
                sx += ex[x] * cxyz[TRI3[LP][(z * W + y) * W + x]]
            sy += ey[y] * sx
        val += ez[z] * sy
    return val


@triton.jit
def _write_pairs(out, pref, live, lam, lbm, cxyz, ax_, ay_, az_, zero, chunk: tl.constexpr, LEFT: tl.constexpr,
                 NA: tl.constexpr, LP: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    # Pairs [32 chunk, 32 chunk + min(LEFT, 32)), stacked into one per-lane tile of S columns.
    S: tl.constexpr = 32 if LEFT > 16 else (16 if LEFT > 8 else (8 if LEFT > 4 else (4 if LEFT > 2 else 2)))
    FILL: tl.constexpr = S if LEFT > S else LEFT
    vals = ()
    for i in tl.static_range(FILL):
        vals = vals + (_pair(cxyz, ax_, ay_, az_, zero, (32 * chunk + i) % NA, (32 * chunk + i) // NA, LP),)
    v = _lanes_last(_stack(vals + _repeat(zero, S - FILL), S), BLOCK, S)
    i = tl.arange(0, S)
    p = 32 * chunk + i
    pc = p if NA == 10 else (p // NA) * 10 + p % NA
    la, lb = _ltot(pc % 10)[None, :], _ltot(pc // 10)[None, :]
    act = live[:, None] & (i < FILL)[None, :] & (lam <= la) & (lbm <= lb)
    o = out + pc[None, :]
    tl.store(o, tl.load(o, mask=act, other=0.0) + _mul(pref + tl.zeros_like(v), v), mask=act)


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(64, 2), (32, 1)]],
    key=["num_tasks", "LA", "LB"],
    cache_results=True,
    restore_value=["hab"],
)
@triton.jit
def _expand(cx, zeta, zetb, ra, rab, la_min, lb_min, hab, order, num_tasks, LA: tl.constexpr, LB: tl.constexpr,
            BLOCK: tl.constexpr):  # fmt: skip
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = lane < num_tasks
    t = tl.load(order + lane, mask=live, other=0)
    dt: tl.constexpr = cx.dtype.element_ty
    LP: tl.constexpr = LA + LB
    NC: tl.constexpr = POW2[LP]
    N3: tl.constexpr = N_TRI3[LP]
    za, _, f, a, b, rp = _task(zeta, zetb, ra, rab, t)
    a0, a1, a2 = a
    b0, b1, b2 = b
    rp0, rp1, rp2 = rp
    prefactor = libdevice.exp(-za * f * (_mul(b0, b0) + _mul(b1, b1) + _mul(b2, b2)))
    zero = tl.zeros([BLOCK], dt)
    q = _iota(t, NC)
    o = _stack(_repeat(lane * NC, NC), NC) + q
    cxyz = _unstack(tl.load(cx + o, mask=(q < N3) & _stack(_repeat(live, NC), NC), other=0.0), NC)
    # Binomial expansions about P: pa = P - A, pb = P - B per axis (B = A + rab in the data type).
    ax_ = _alpha((rp0 - a0.to(tl.float64)).to(dt), (rp0 - (a0 + b0).to(tl.float64)).to(dt))
    ay_ = _alpha((rp1 - a1.to(tl.float64)).to(dt), (rp1 - (a1 + b1).to(tl.float64)).to(dt))
    az_ = _alpha((rp2 - a2.to(tl.float64)).to(dt), (rp2 - (a2 + b2).to(tl.float64)).to(dt))
    lam, lbm = tl.load(la_min + t)[:, None], tl.load(lb_min + t)[:, None]
    out = hab + t.to(tl.int64)[:, None] * 100
    pref = prefactor[:, None]
    NA: tl.constexpr = NCOSET[LA]
    PAIRS: tl.constexpr = NA * NCOSET[LB]
    # Pair p = NA * ib + ia, written up to 32 at a time: each chunk is stacked into one per-lane tile, so hab is read
    # and written by few accesses and only 32 pair values are live at once.
    CHUNKS: tl.constexpr = (PAIRS + 31) // 32
    for chunk in tl.static_range(CHUNKS):
        _write_pairs(out, pref, live, lam, lbm, cxyz, ax_, ay_, az_, zero, chunk, PAIRS - 32 * chunk, NA, LP, BLOCK)


def cp2k_grid_integrate(grid, zeta, zetb, ra, rab, radius, la_min, la_max, lb_min, lb_max, dh, dh_inv, npts_global,
                        npts_local, shift_local, border_width, hab, num_tasks):  # fmt: skip
    """Accumulate independent task integrals into hab, leaving inactive pairs alone."""
    n = int(num_tasks)
    if n == 0:
        return
    # A window covers every grid point within the radius of the centre: floor(2 r / h) + 1 points, 5 at most.
    reach = 2.0 * radius[:n].max().double() / dh.diagonal().double().min()
    key = (3 * la_max[:n] + lb_max[:n]).to(torch.uint8)  # an 8-bit key keeps the sort to one radix pass
    per_class, order = torch.bincount(key, minlength=9), torch.argsort(key, stable=True).to(torch.int32)
    reach, *per_class = torch.cat((reach.view(1), per_class.double())).tolist()  # one host synchronisation
    win = min(5, max(3, int(reach * (1.0 + 1e-6)) + 1))
    first = 0
    for cls, count in enumerate(map(int, per_class)):
        if count == 0:
            continue
        (la, lb), tasks = divmod(cls, 3), order[first : first + count]
        first += count
        slots = (2, 4, 16, 32, 64)[la + lb]
        cx = torch.empty((count * slots,), dtype=grid.dtype, device=grid.device)  # per task cxyz[z][y][x]
        blocks = lambda META, count=count: (triton.cdiv(count, META["BLOCK"]),)  # noqa: E731
        _cube[blocks](grid, zeta, zetb, ra, rab, radius, dh, dh_inv, npts_global, npts_local, shift_local,
                      border_width, cx, tasks, count, grid.shape[2], grid.shape[1], la + lb, win)  # fmt: skip
        _expand[blocks](cx, zeta, zetb, ra, rab, la_min, lb_min, hab, tasks, count, la, lb)
