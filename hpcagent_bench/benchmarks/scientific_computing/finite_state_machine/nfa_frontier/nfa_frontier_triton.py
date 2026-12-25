"""ANML homogeneous-automaton simulation over time chunks run at once, in one of two ways chosen by size.

Merged path (large inputs). States are left-equivalent when they accept the same stream symbols, are the same kind of
start, and their predecessors fall into the same classes; such states are active in exactly the same cycles, so the
merged automaton's activation counts are theirs (prefix merging, as in VASim's left-minimisation). Components that begin
alike collapse into one trie, and the matched set per cycle shrinks from about a thousand states to a few dozen classes
(XL: 84546 states, 67842 classes, 51 matched per cycle against 1090). The classes come from hashes (each state's own key
and its predecessors' hashes, in one pass, as edges point forward), and are then proved: every state shares its class's
symbols and start flags, and has as many distinct predecessor classes as its class has in the quotient graph, so the
same ones. A partition passing that test is exact whatever the hashes did; one failing it is rebuilt with another hash,
and at worst every state is its own class, which always passes. The merged automaton runs as a sparse frontier: per
symbol, the classes matched one cycle earlier enable their successors that accept the symbol (lists precomputed per class
and symbol), a bit per class keeps one copy, and each match adds one to its class's count. Its set-up costs about 2 ms,
and its cost per symbol hardly grows with the number of components.

Component path (small inputs, and any automaton the merged path does not take). Independent components map to lanes.
Components of at most 64 states run as bit sets: a cycle is ``matched = enabled & accept[c, sym]``, then the union of
the matched states' successors, then the start sets. Edges are grouped by their offset (target - source), so when an
automaton has few distinct offsets the union is one mask-and-shift per offset (the LimEx NFA of Hyperscan, Wang et al.,
NSDI 2019); otherwise it comes from a nibble-indexed OR table. Activations are counted in bit-sliced registers, eight
cycles per carry-save step, and stored once per chunk. Wider components fall back to a per-component worklist program.
Its cost grows with components times symbols.

Both paths cut the stream into time chunks run at once. A chunk's entry set is guessed by simulating the symbols just
before it (a frontier forgets old input); comparing the guesses with the preceding chunks' last sets then proves the
result exact, and a wrong guess reruns with a longer run-in. Both outputs depend only on the per-cycle sets, so the
order the reference's worklist walks is immaterial.
"""

import torch
import triton
import triton.language as tl

# Component path: bit planes of the activation counters (a chunk holds at most 2^13 - 1 symbols), symbols per time chunk
# (a multiple of 16) and simulated before it to find its entry set, and distinct edge offsets up to which shifts replace
# the successor table.
_PLANES = 13
_SETS_CHUNK, _SETS_WARM = 8176, 256
_MAX_OFFSETS = 8


@triton.jit
def _push(enabled, frontier, base, n, s):  # enqueue state s unless already enabled
    if tl.load(enabled + s) == 0:
        tl.store(enabled + s, 1)
        tl.store(frontier + base + n, s)
        n += 1
    return n


# restore_value: the worklist program adds into activation_counts and leaves its last frontier enabled, so the
# autotuner must restore both between trials.
@triton.autotune(
    # One warp only: the threads all run the same worklist, and a second warp could see the first one's store in _push.
    configs=[triton.Config({}, num_warps=1)],
    key=["T"],
    restore_value=["activation_counts", "enabled"],
    cache_results=True,
)
@triton.jit
def _simulate(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
              activation_counts, report_counts, enabled, frontier, matched, T):  # fmt: skip
    # Components own disjoint state ranges and scratch slices.
    c = tl.program_id(0)
    base, first, last = tl.load(comp_ptr + c), tl.load(start_ptr + c), tl.load(start_ptr + c + 1)
    n_front = 0
    for k in range(first, last):
        n_front = _push(enabled, frontier, base, n_front, tl.load(start_idx + k))
    reports = tl.full((), 0, tl.int64)
    for t in range(T):
        sym = tl.load(stream + t)
        eod = (t == T - 1) | (sym == 10)
        n_match = 0
        for k in range(n_front):
            s = tl.load(frontier + base + k)
            if tl.load(symbol_cols + s * 256 + sym) != 0:
                tl.store(matched + base + n_match, s)
                n_match += 1
                tl.store(activation_counts + s, tl.load(activation_counts + s) + 1)
                reports += (tl.load(is_report + s) != 0).to(tl.int64)
            tl.store(enabled + s, 0)
        n_front = 0
        for k in range(n_match):
            s = tl.load(matched + base + k)
            for e in range(tl.load(row_ptr + s), tl.load(row_ptr + s + 1)):
                n_front = _push(enabled, frontier, base, n_front, tl.load(col_idx + e))
        for k in range(first, last):
            if (tl.load(start_sod + k) == 0) | eod:
                n_front = _push(enabled, frontier, base, n_front, tl.load(start_idx + k))
    tl.store(report_counts + c, reports)


@triton.jit
def _cycle(enabled, acc, masks, sall, ssod, eod, nib, live, WIDEST: tl.constexpr, NIB: tl.constexpr,
           OFFSETS: tl.constexpr):  # fmt: skip
    """One symbol: the matched set, and the set enabled for the next symbol."""
    m = enabled & acc
    nxt = sall | tl.where(eod, ssod, 0)
    if NIB == 0:
        for j in tl.static_range(len(OFFSETS)):  # edges source -> source + offset
            e = m & masks[j]
            if OFFSETS[j] >= 0:
                nxt |= e << OFFSETS[j]
            elif WIDEST < 64:  # bit 63 is never set, so the shift brings in no sign bits
                nxt |= e >> -OFFSETS[j]
            else:
                nxt |= (e >> -OFFSETS[j]) & ((1 << (64 + OFFSETS[j])) - 1)
    else:
        for q in tl.static_range(NIB):
            v = (m >> (4 * q)) & 15
            nxt |= tl.load(nib + q * 16 + v, mask=live & (v != 0), other=0)
    return m, nxt


@triton.jit
def _csa(a, b, c):  # carry-save adder: per bit, a + b + c = 2 * high + low
    u = a ^ b
    return (a & b) | (u & c), u ^ c


# restore_value: the counts are added into, so the autotuner must restore them between trials.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b, "CHUNKS": u}, num_warps=w)
        for b, u, w in [(16, 16, 4), (32, 8, 4), (64, 16, 16), (32, 16, 16), (32, 8, 8), (32, 4, 4)]
    ],
    key=["C", "T", "NIB", "TL"],
    restore_value=["acts", "reports"],
    cache_results=True,
)
@triton.jit
def _simulate_sets(accept, nib, shift_masks, s_all, s_sod, rep, comp_ptr, stream, acts, reports, entry, last, C, S, T,
                   TL, W, N, WIDEST: tl.constexpr, NIB: tl.constexpr, OFFSETS: tl.constexpr, PLANES: tl.constexpr,
                   BLOCK: tl.constexpr, CHUNKS: tl.constexpr):  # fmt: skip
    """CHUNKS time chunks of TL symbols (rows) by BLOCK components (columns), so the rows share the components' accept
    rows in L1. A chunk's entry set is the one reached from the all-input starts W symbols earlier (exact from symbol
    0); entry and last let the caller prove every guess right. accept has S >= C columns, a multiple of BLOCK, and an
    empty row 256 for the positions past the stream's end, so its loads need no mask."""
    c = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK))[None, :]
    u = (tl.program_id(1) * CHUNKS + tl.arange(0, CHUNKS))[:, None]
    live = c < C
    both = live & (u < N)
    base = tl.load(comp_ptr + c, mask=live, other=0)
    width = tl.load(comp_ptr + c + 1, mask=live, other=0) - base
    sall, ssod = tl.load(s_all + c, mask=live, other=0), tl.load(s_sod + c, mask=live, other=0)
    rmask = tl.load(rep + c, mask=live, other=0)
    zero = tl.zeros((CHUNKS, BLOCK), tl.int64)
    masks = ()
    for j in tl.static_range(len(OFFSETS)):
        masks = masks + (tl.load(shift_masks + c * len(OFFSETS) + j, mask=live, other=0),)
    t_lo = u * TL
    # Every start state is enabled before the first symbol; cycles before it leave the set alone.
    enabled = tl.where(t_lo <= W, sall | ssod, sall) | zero
    nib_c = nib + c * NIB * 16
    # A symbol's accept row depends only on the input: loaded a cycle ahead, off the state's dependent chain.
    sym = tl.load(stream + tl.minimum(tl.maximum(t_lo - W, 0), T - 1)).to(tl.int32)
    acc = tl.load(accept + (sym * S + c))
    for w in range(W):
        t = t_lo - W + w
        sym_n = tl.load(stream + tl.minimum(tl.maximum(t + 1, 0), T - 1)).to(tl.int32)
        acc_n = tl.load(accept + (sym_n * S + c))
        _, nxt = _cycle(enabled, acc, masks, sall, ssod, sym == 10, nib_c, live, WIDEST, NIB, OFFSETS)
        enabled = tl.where(t >= 0, nxt, enabled)
        sym, acc = sym_n, acc_n
    tl.store(entry + u * C + c, enabled, mask=both)
    acc = tl.where(t_lo < T, acc, 0)
    k = (zero,) * PLANES  # vertical counters: bit l of k[j] is bit j of local state l's activation count
    for i0 in range(0, TL, 16):
        eights = ()
        t0 = t_lo + i0
        ahead = stream + t0 + 1
        for h in tl.static_range(2):
            ms = ()
            for i in tl.static_range(8):
                sym_n = tl.load(ahead + 8 * h + i, mask=t0 + 8 * h + i + 1 < T, other=256).to(tl.int32)
                acc_n = tl.load(accept + (sym_n * S + c))
                m, enabled = _cycle(enabled, acc, masks, sall, ssod, sym == 10, nib_c, live, WIDEST, NIB, OFFSETS)
                ms = ms + (m,)
                sym, acc = sym_n, acc_n
            # Harley-Seal: eight matched sets into the 1, 2 and 4 planes and one carry of weight 8.
            a2, k0 = _csa(k[0], ms[0], ms[1])
            b2, k0 = _csa(k0, ms[2], ms[3])
            a4, k1 = _csa(k[1], a2, b2)
            a2, k0 = _csa(k0, ms[4], ms[5])
            b2, k0 = _csa(k0, ms[6], ms[7])
            b4, k1 = _csa(k1, a2, b2)
            cy, k2 = _csa(k[2], a4, b4)
            eights = eights + (cy,)
            rest = ()
            for j in tl.static_range(3, PLANES):
                rest = rest + (k[j],)
            k = (k0, k1, k2) + rest
        cy, k3 = _csa(k[3], eights[0], eights[1])  # two carries into the 8 plane, then one up the higher planes
        nk = (k[0], k[1], k[2], k3)
        for j in tl.static_range(4, PLANES):
            nk = nk + (k[j] ^ cy,)
            cy = k[j] & cy
        k = nk
    tl.store(last + u * C + c, enabled, mask=both)
    total = zero
    for l in tl.static_range(WIDEST):
        n = zero
        for j in tl.static_range(PLANES):
            n |= ((k[j] >> l) & 1) << j
        tl.atomic_add(acts + base + l + u * 0, n, mask=both & (l < width))
        total += tl.where(((rmask >> l) & 1) != 0, n, 0)
    tl.atomic_add(reports + c + u * 0, total, mask=both)


@triton.autotune(configs=[triton.Config({}, num_warps=1)], key=["C"], cache_results=True)
@triton.jit
def _shape(comp_ptr, row_ptr, col_idx, seen, C):
    """Marks the edge offsets (target - source) in use at seen[64 + offset]; the widest component goes to seen[128]."""
    c = tl.program_id(0)
    base, end = tl.load(comp_ptr + c), tl.load(comp_ptr + c + 1)
    tl.atomic_max(seen + 128, (end - base).to(tl.int32), sem="relaxed")
    if end - base <= 64:
        for s in range(base, end):
            for e in range(tl.load(row_ptr + s), tl.load(row_ptr + s + 1)):
                tl.store(seen + 64 + tl.load(col_idx + e) - s, 1)


@triton.autotune(configs=[triton.Config({}, num_warps=w) for w in (4, 8, 2)], key=["C"], cache_results=True)
@triton.jit
def _sets(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, accept, masks, s_all,
          s_sod, rep, C, OFFSETS: tl.constexpr):  # fmt: skip
    """One component's bit masks over its local states: accept[symbol, c], per edge offset the states with such an edge,
    the two start sets and the reporting set."""
    c, sym = tl.program_id(0), tl.arange(0, 256)
    base, end = tl.load(comp_ptr + c), tl.load(comp_ptr + c + 1)
    acc, one, zero = tl.zeros((256,), tl.int64), tl.full((), 1, tl.int64), tl.full((), 0, tl.int64)
    reports, starts, sods = zero, zero, zero
    edges = (zero,) * len(OFFSETS)
    for s in range(base, end):
        bit = one << (s - base)
        acc |= tl.where(tl.load(symbol_cols + s * 256 + sym) != 0, bit, 0)
        reports |= tl.where(tl.load(is_report + s) != 0, bit, 0)
        for e in range(tl.load(row_ptr + s), tl.load(row_ptr + s + 1)):
            offset, grown = tl.load(col_idx + e) - s, ()
            for j in tl.static_range(len(OFFSETS)):
                grown = grown + (edges[j] | tl.where(offset == OFFSETS[j], bit, 0),)
            edges = grown
    for k in range(tl.load(start_ptr + c), tl.load(start_ptr + c + 1)):
        bit, sod = one << (tl.load(start_idx + k) - base), tl.load(start_sod + k) != 0
        starts |= tl.where(sod, 0, bit)
        sods |= tl.where(sod, bit, 0)
    tl.store(accept + sym.to(tl.int64) * C + c, acc)
    tl.store(s_all + c, starts)
    tl.store(s_sod + c, sods)
    tl.store(rep + c, reports)
    for j in tl.static_range(len(OFFSETS)):
        tl.store(masks + c * len(OFFSETS) + j, edges[j])


def _bit_sets(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_idx, start_sod, C, NS, nib_count):
    """For automata with many distinct edge offsets: accept[c, sym], the successors as an OR table by nibble, the start
    sets and the reporting set, as bit masks over local state indices."""
    dev, i64 = comp_ptr.device, torch.int64
    widths = comp_ptr[1:] - comp_ptr[:-1]
    comp = torch.repeat_interleave(torch.arange(C, device=dev), widths, output_size=NS)
    local = torch.arange(NS, device=dev) - comp_ptr[comp]
    bit = torch.bitwise_left_shift(torch.ones((NS,), dtype=i64, device=dev), local)

    def per_comp(flags):  # distinct states, so the sum is the OR
        return torch.zeros((C,), dtype=i64, device=dev).index_add_(0, comp, bit * flags.to(i64))

    accept = torch.zeros((C, 256), dtype=i64, device=dev).index_add_(0, comp, (symbol_cols != 0).to(i64) * bit[:, None])
    NE = col_idx.numel()
    src = torch.repeat_interleave(torch.arange(NS, device=dev), row_ptr[1:] - row_ptr[:-1], output_size=NE)
    edge = torch.unique(src * NS + col_idx)  # duplicate edges would double-count in a sum
    tail, head = edge // NS, edge % NS
    masks = accept  # no shifts: an unused placeholder
    succ = torch.zeros((NS,), dtype=i64, device=dev).index_add_(0, tail, bit[head])
    slots = torch.zeros((C, 4 * nib_count), dtype=i64, device=dev)
    slots[comp, local] = succ
    slots = slots.view(C, nib_count, 4, 1)
    v = torch.arange(16, device=dev)
    nib = torch.zeros((C, nib_count, 16), dtype=i64, device=dev)
    for j in range(4):
        nib |= torch.where(((v >> j) & 1).bool(), slots[:, :, j], 0)
    nib = nib.contiguous()
    sod = start_sod != 0
    all_f, sod_f = torch.zeros((NS,), dtype=torch.bool, device=dev), torch.zeros((NS,), dtype=torch.bool, device=dev)
    all_f[start_idx[~sod]] = True
    sod_f[start_idx[sod]] = True
    return accept, nib, masks, per_comp(all_f), per_comp(sod_f), per_comp(is_report != 0)


@triton.jit
def _mix(x):  # splitmix64's finalizer on the bits of an int64
    z = x.to(tl.uint64, bitcast=True)
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return (z ^ (z >> 31)).to(tl.int64, bitcast=True)


# Start flags are or-ed in, which is idempotent, so trials need no restore.
@triton.autotune(configs=[triton.Config({"BLOCK": 256}, num_warps=4)], key=["NSTART"], cache_results=True)
@triton.jit
def _start_flags(start_idx, start_sod, flags, NSTART, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < NSTART
    s = tl.load(start_idx + i, mask=m, other=0)
    tl.atomic_or(flags + s, tl.where(tl.load(start_sod + i, mask=m, other=0) != 0, 2, 1).to(tl.int64), mask=m,
                 sem="relaxed")  # fmt: skip


# restore_value: the predecessor sums are accumulated into, so the autotuner must restore them between trials.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(32, 1), (64, 2), (128, 4)]],
    key=["C"],
    restore_value=["pacc"],
    cache_results=True,
)
@triton.jit
def _left_hash(comp_ptr, row_ptr, col_idx, own, pacc, hkey, C, SALT, BLOCK: tl.constexpr):
    """Per state, a hash of what it must share with its class (own, and whether it loops to itself) and of the set of
    its predecessors' hashes, one lane per component walking its states in order; hkey puts the state's place in its
    component above 44 bits of it, so sorting hkey groups the classes by depth. Edges point forward (or to the state
    itself) in the automata this is meant for, so a state's predecessors are done before it; any other edge only
    makes the hashes useless, which the caller's proof detects. SALT picks another hash after a failed proof."""
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = c < C
    base = tl.load(comp_ptr + c, mask=live, other=0)
    width = tl.load(comp_ptr + c + 1, mask=live, other=0) - base
    for i in range(tl.max(width, axis=0)):
        a = live & (i < width)
        s = base + i
        e0 = tl.load(row_ptr + s, mask=a, other=0)
        e1 = tl.load(row_ptr + s + 1, mask=a, other=0)
        loop = tl.zeros_like(s)
        for e in range(tl.max(e1 - e0, axis=0)):
            loop |= (tl.load(col_idx + e0 + e, mask=a & (e0 + e < e1), other=-1) == s).to(s.dtype)
        key = tl.load(own + s, mask=a, other=0) | (loop << 62)
        hs = _mix(key ^ _mix(tl.load(pacc + s, mask=a, other=0) ^ SALT))
        tl.store(hkey + s, (tl.minimum(i, (1 << 19) - 1).to(tl.int64) << 44) | (hs & ((1 << 44) - 1)), mask=a)
        contrib = _mix(hs ^ 0x5851F42D4C957F2D).to(tl.uint64, bitcast=True)
        for e in range(tl.max(e1 - e0, axis=0)):
            ok = a & (e0 + e < e1)
            x = tl.load(col_idx + e0 + e, mask=ok, other=0)
            ok = ok & (x != s)
            p = tl.load(pacc + x, mask=ok, other=0).to(tl.uint64, bitcast=True)
            tl.store(pacc + x, (p + contrib).to(tl.int64, bitcast=True), mask=ok)


_MULTI = tl.constexpr(1 << 30)  # list entries carry it when their class has several predecessor classes


@triton.jit
def _merged_keep(b, old, has, dst, cnt, out, CAP, COUNT: tl.constexpr):
    """Appends the candidates seen first (a class of one predecessor class always is; else its bit was clear) to dst;
    returns its length."""
    keep = has & (((b & _MULTI) == 0) | ((old & (1 << (b & 31))) == 0))
    pos = out + tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.store(dst + pos, b, mask=keep & (pos < CAP))
    if COUNT:
        tl.atomic_add(cnt + (b & (_MULTI - 1)), 1, mask=keep, sem="relaxed")
    return out + tl.sum(keep.to(tl.int32), axis=0)


@triton.jit
def _merged_cycle(stream, lut, succ, lst, setb, clrb, cnt, src, dst, n, eod, t, NC, K, CAP, COUNT: tl.constexpr,
                  BLK: tl.constexpr, UNROLL: tl.constexpr):  # fmt: skip
    """One symbol over the merged automaton: the classes matched now are the successors, accepting this symbol, of the
    classes matched one cycle earlier (src, n of them) and of the start roots. A bit per class in setb keeps one copy;
    src's bits, set one cycle earlier in clrb, are cleared for the cycle after this one."""
    c = tl.load(stream + t)
    k = tl.load(lut + tl.minimum(tl.maximum(c, 0), 255))
    total = n + 1 + eod  # root NC enables the all-input starts, root NC + 1 the start-of-data ones
    out = tl.zeros((), tl.int32)
    lanes = tl.arange(0, BLK)
    for j0 in range(0, total, BLK):
        j = j0 + lanes
        mine = j < n
        a = tl.load(src + j, mask=mine, other=0)
        tl.atomic_and(clrb + ((a & (_MULTI - 1)) >> 5), ~(1 << (a & 31)), mask=mine & ((a & _MULTI) != 0),
                      sem="relaxed")  # fmt: skip
        a = tl.where(mine, a & (_MULTI - 1), tl.where(j == n, NC, NC + 1))
        v = j < total
        e = tl.load(succ + a * K + k, mask=v, other=0)  # one successor itself, or its list's start and length
        single = e < 0
        o0, d = (e >> 8) & 0x7FFFFF, tl.where(single, 1, e & 255)
        # The first UNROLL successors of every lane at once, so their atomics are in flight together; wider lists after.
        bs, olds = (), ()
        for q in tl.static_range(UNROLL):
            b = tl.load(lst + o0 + q, mask=(q < d) & ~single, other=0)
            if q == 0:
                b = tl.where(single, e & 0x7FFFFFFF, b)
            m = (q < d) & ((b & _MULTI) != 0)
            old = tl.atomic_or(setb + ((b & (_MULTI - 1)) >> 5), 1 << (b & 31), mask=m, sem="relaxed")
            bs, olds = bs + (b,), olds + (old,)
        for q in tl.static_range(UNROLL):
            out = _merged_keep(bs[q], olds[q], q < d, dst, cnt, out, CAP, COUNT)
        for q in range(UNROLL, tl.max(d, axis=0)):
            b = tl.load(lst + o0 + q, mask=q < d, other=0)
            m = (q < d) & ((b & _MULTI) != 0)
            old = tl.atomic_or(setb + ((b & (_MULTI - 1)) >> 5), 1 << (b & 31), mask=m, sem="relaxed")
            out = _merged_keep(b, old, q < d, dst, cnt, out, CAP, COUNT)
    tl.debug_barrier()  # dst is read by every lane next cycle
    return out, (c == 10).to(tl.int32)


@triton.jit
def _merged_list(lists, ch, buf, n, CAP, BLK: tl.constexpr):  # a matched set as a chunk boundary state, padded
    for j0 in range(0, CAP, BLK):
        j = j0 + tl.arange(0, BLK)
        v = tl.load(buf + j, mask=j < n, other=2147483647)
        tl.store(lists + ch.to(tl.int64) * CAP + j, v, mask=j < CAP)


# restore_value: counts are added into, so the autotuner restores them (and the lists and flags, compared afterwards). The
# bit maps are left all clear by every launch that does not overflow.
@triton.autotune(
    # Best-first (full sweep: XL 8.06 / 8.07 / 8.90 ms, S 0.90 ms for (64, 2, 2)); the harness tries only the first four.
    configs=[
        triton.Config({"BLK": b, "UNROLL": u}, num_warps=w, maxnreg=r)
        for b, u, w, r in [
            (32, 4, 1, None),
            (64, 2, 2, None),
            (32, 4, 1, 40),
            (64, 2, 2, 40),
            (64, 4, 2, None),
            (64, 4, 2, 40),
            (64, 4, 2, 48),
            (128, 4, 4, 40),
        ]
    ],
    key=["T", "NC", "K", "CH"],
    restore_value=["acts", "entry", "last", "flags"],
    cache_results=True,
)
@triton.jit
def _merged(stream, lut, succ, lst, acts, bits, buf, entry, last, flags, T, NC, K, CH, W, CHUNKS, NCW, CAP,
            REPL: tl.constexpr, BLK: tl.constexpr, UNROLL: tl.constexpr):  # fmt: skip
    """Programs take time chunks of CH symbols in turn. A chunk starts from no matched class W symbols before it (from
    the exact start state at symbol 0), records the matched set before its first and after its last symbol, and counts
    the classes matched within it. flags[chunk] is set when a set outgrew CAP."""
    pid = tl.program_id(0)
    bm = bits + pid.to(tl.int64) * (2 * NCW)  # two bit maps, for the sets of even and odd cycles
    b0 = buf + pid.to(tl.int64) * (2 * CAP)
    cnt = acts + (pid % REPL).to(tl.int64) * NC
    for ch in range(pid, CHUNKS, tl.num_programs(0)):
        lo = ch * CH
        hi = tl.minimum(lo + CH, T)
        t0 = tl.maximum(lo - W, 0)
        eod = tl.where(t0 == 0, 1, (tl.load(stream + tl.maximum(t0 - 1, 0)) == 10).to(tl.int32))
        n, cur, big = tl.zeros((), tl.int32), tl.zeros((), tl.int32), tl.zeros((), tl.int1)
        for t in range(t0, lo):
            n, eod = _merged_cycle(stream, lut, succ, lst, bm + (1 - cur) * NCW, bm + cur * NCW, cnt,
                                   b0 + cur * CAP, b0 + (1 - cur) * CAP, n, eod, t, NC, K, CAP, False, BLK, UNROLL)  # fmt: skip
            big |= n > CAP
            n, cur = tl.minimum(n, CAP), 1 - cur
        _merged_list(entry, ch, b0 + cur * CAP, n, CAP, BLK)
        for t in range(lo, hi):
            n, eod = _merged_cycle(stream, lut, succ, lst, bm + (1 - cur) * NCW, bm + cur * NCW, cnt,
                                   b0 + cur * CAP, b0 + (1 - cur) * CAP, n, eod, t, NC, K, CAP, True, BLK, UNROLL)  # fmt: skip
            big |= n > CAP
            n, cur = tl.minimum(n, CAP), 1 - cur
        _merged_list(last, ch, b0 + cur * CAP, n, CAP, BLK)
        for j0 in range(0, n, BLK):  # leave the bit maps clear
            j = j0 + tl.arange(0, BLK)
            a = tl.load(b0 + cur * CAP + j, mask=j < n, other=0)
            m = (j < n) & ((a & _MULTI) != 0)
            tl.atomic_and(bm + cur * NCW + ((a & (_MULTI - 1)) >> 5), ~(1 << (a & 31)), mask=m, sem="relaxed")
        tl.debug_barrier()
        tl.store(flags + ch, big.to(tl.int32))


# Matched-set capacity per cycle to start with (it grows on overflow), count replicas, programs per SM (XL sweep: 24
# beats 12-28), and symbols simulated before a chunk to guess its entry set (128 holds at XL; a wrong guess reruns with
# 8x more).
_CAP, _REPLICAS, _PER_SM, _WARM = 1024, 8, 24, 128
_MIN_CHUNK = 256  # symbols per chunk at least (short streams: more chunks run at once beat a shorter run-in share)
_SYMBOLS = 60  # distinct stream symbols up to which a state's accepted ones fit an int64 key, beside the start flags
_SALTS = (0, 0x2545F4914F6CDD1D)  # hashes tried before falling back to one class per state
_BITS: dict[str, torch.Tensor] = {}  # per device, all clear between launches; grows to the largest size asked for


def _bit_maps(device, size):
    found = _BITS.get(str(device))
    if found is None or found.numel() < size:
        found = _BITS[str(device)] = torch.zeros((size,), dtype=torch.int32, device=device)
    return found


@triton.autotune(
    configs=[triton.Config({"ROWS": r}, num_warps=w) for r, w in [(8, 2), (32, 4), (16, 4)]],  # best-first
    key=["NS"],
    cache_results=True,
)
@triton.jit
def _accept_bits(symbol_cols, present, lut, flags, own, NS, ROWS: tl.constexpr):
    """Per state, the stream symbols it accepts as a bit set over their ranks (lut), with its start flags above."""
    s = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    y = tl.arange(0, 256)[None, :]
    col = tl.load(symbol_cols + s.to(tl.int64)[:, None] * 256 + y, mask=(s < NS)[:, None], other=0)
    use = (col != 0) & (tl.load(present + y) != 0)
    bit = tl.where(use, tl.full((), 1, tl.int64) << tl.minimum(tl.load(lut + y), 59).to(tl.int64), 0)
    acc = tl.sum(bit, axis=1)  # distinct bits, so the sum is the OR
    tl.store(own + s, acc | (tl.load(flags + s, mask=s < NS, other=0) << 60), mask=s < NS)


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(128, 4), (256, 4), (64, 2)]],
    key=["NS"],
    cache_results=True,
)
@triton.jit
def _edge_keys(row_ptr, col_idx, cls, keys, NS, BITS, BLOCK: tl.constexpr):
    """Per edge s -> x, the key (class of x, class of s, x), so that sorted keys bring each state's predecessor classes,
    and each class's, together."""
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = s < NS
    e0 = tl.load(row_ptr + s, mask=m, other=0)
    e1 = tl.load(row_ptr + s + 1, mask=m, other=0)
    cs = tl.load(cls + s, mask=m, other=0)
    for e in range(tl.max(e1 - e0, axis=0)):
        ok = m & (e0 + e < e1)
        x = tl.load(col_idx + e0 + e, mask=ok, other=0)
        tl.store(keys + e0 + e, (tl.load(cls + x, mask=ok, other=0) << (2 * BITS)) | (cs << BITS) | x, mask=ok)


@triton.jit
def _put(go, src, target, t_own, per_class, cnt, off, cursor, lst, K, FILL: tl.constexpr):
    """The edge src -> target (where go) into the list of each symbol rank target accepts: counted, or placed at the
    list's next free entry; a target with several predecessor classes (roots included) carries the _MULTI flag."""
    acc = t_own & ((1 << 60) - 1)
    if FILL:
        many = (tl.load(per_class + target, mask=go, other=0) + ((t_own >> 60) & 1) + ((t_own >> 61) & 1)) > 1
        val = target.to(tl.int32) | (many.to(tl.int32) << 30)
    for k in range(K):
        hit = go & (((acc >> k) & 1) != 0)
        slot = src * K + k
        if FILL:
            pos = tl.load(off + slot, mask=hit, other=0) + tl.atomic_add(cursor + slot, 1, mask=hit, sem="relaxed")
            tl.store(lst + pos, val, mask=hit)
        else:
            tl.atomic_add(cnt + slot, 1, mask=hit, sem="relaxed")


# restore_value: the counts and cursors are added into, so the autotuner must restore them between trials.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(128, 4), (256, 4), (512, 8)]],  # best-first
    key=["NE", "NC", "K", "FILL"],
    restore_value=["per_state", "per_class", "cnt", "cursor"],
    cache_results=True,
)
@triton.jit
def _lists(keys, own, rep, per_state, per_class, cnt, off, cursor, lst, NE, NC, K, BITS, FILL: tl.constexpr,
           BLOCK: tl.constexpr):  # fmt: skip
    """Over the sorted edge keys (first blocks) and the classes (the rest). Without FILL: each state's and each class's
    distinct predecessor classes, and the length of every successor list per (class, symbol rank). With FILL: each
    distinct class edge, and each root edge to a start class, in the lists of the symbols its target accepts, in any
    order. Roots NC and NC + 1 enable the all-input and the start-of-data starts."""
    pid = tl.program_id(0)
    edge_blocks = (NE + BLOCK - 1) // BLOCK
    if pid < edge_blocks:
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < NE
        key = tl.load(keys + i, mask=m, other=0)
        prev = tl.load(keys + i - 1, mask=m & (i > 0), other=-1)
        low = (1 << BITS) - 1
        target = key >> (2 * BITS)  # class of x
        new_edge = m & ((key >> BITS) != (prev >> BITS))
        if not FILL:
            tl.atomic_add(per_state + (key & low), 1, mask=m & (key != prev), sem="relaxed")
            tl.atomic_add(per_class + target, 1, mask=new_edge, sem="relaxed")
        t_own = tl.load(own + tl.load(rep + target, mask=m, other=0), mask=m, other=0)
        _put(new_edge, (key >> BITS) & low, target, t_own, per_class, cnt, off, cursor, lst, K, FILL)
    else:
        cl = ((pid - edge_blocks) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)  # a start class, if its flags say so
        live = cl < NC
        c_own = tl.load(own + tl.load(rep + cl, mask=live, other=0), mask=live, other=0)
        root = tl.zeros_like(cl) + NC
        _put(live & (((c_own >> 60) & 1) != 0), root, cl, c_own, per_class, cnt, off, cursor, lst, K, FILL)
        _put(live & (((c_own >> 61) & 1) != 0), root + 1, cl, c_own, per_class, cnt, off, cursor, lst, K, FILL)


# restore_value: the activation counts are added into, so the autotuner must restore them between trials.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in [(32, 1), (64, 2), (128, 4)]],
    key=["C", "NC"],
    restore_value=["activation_counts"],
    cache_results=True,
)
@triton.jit
def _finish(comp_ptr, cls, acts, is_report, activation_counts, report_counts, C, NC, REPL: tl.constexpr,
            BLOCK: tl.constexpr):  # fmt: skip
    """Each state's count is its class's (summed over the replicas); a component's report count sums its reporting
    states'."""
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = c < C
    base = tl.load(comp_ptr + c, mask=live, other=0)
    width = tl.load(comp_ptr + c + 1, mask=live, other=0) - base
    reports = tl.zeros((BLOCK,), tl.int64)
    for i in range(tl.max(width, axis=0)):
        a = live & (i < width)
        s = base + i
        k = tl.load(cls + s, mask=a, other=0)
        n = tl.zeros((BLOCK,), tl.int64)
        for r in tl.static_range(REPL):
            n += tl.load(acts + r * NC + k, mask=a, other=0)
        tl.store(activation_counts + s, tl.load(activation_counts + s, mask=a, other=0) + n, mask=a)
        reports += tl.where(tl.load(is_report + s, mask=a, other=0) != 0, n, 0)
    tl.store(report_counts + c, reports, mask=live)


def _classes(comp_ptr, row_ptr, col_idx, own, C, NS, salt):
    """A state's class (numbered by depth: classes of shallow states first, so busy ones share bit-map words) and one
    state of each class (any one: the proof covers them all); the class count stays on the device."""
    dev, i64 = own.device, torch.int64
    pacc, hkey = torch.zeros((NS,), dtype=i64, device=dev), torch.empty((NS,), dtype=i64, device=dev)
    _left_hash[lambda META: (triton.cdiv(C, META["BLOCK"]),)](comp_ptr, row_ptr, col_idx, own, pacc, hkey, C, salt)
    hs, perm = torch.sort(hkey)
    first = torch.ones_like(hs)
    first[1:] = hs[1:] != hs[:-1]
    rank = torch.cumsum(first, 0) - 1
    cls = torch.empty_like(perm).scatter_(0, perm, rank)
    rep = torch.empty_like(perm).scatter_(0, rank, perm)
    return cls, rep, rank[-1] + 1


def _successors(row_ptr, col_idx, own, cls, rep, NS, NC, K):
    """The successor lists per (class, symbol rank) as packed words and entries, and what proves the partition."""
    dev, i32 = own.device, torch.int32
    NE, bits = col_idx.numel(), max(1, (NS + 1).bit_length())
    keys = torch.empty((NE,), dtype=torch.int64, device=dev)
    _edge_keys[lambda META: (triton.cdiv(NS, META["BLOCK"]),)](row_ptr, col_idx, cls, keys, NS, bits)
    keys = torch.sort(keys).values
    slots = (NC + 2) * K
    # One zeroed buffer: every separate fill is a launch the GPU waits for.
    per_state, per_class, cnt, cursor, off = torch.zeros((NS + NC + 3 * slots + 1,), dtype=i32, device=dev).split(
        [NS, NC, slots, slots, slots + 1]
    )
    lst = torch.empty(((NE + 2 * NC) * K + 1,), dtype=i32, device=dev)  # one more, for the start of an empty last list
    grid = lambda META: (triton.cdiv(NE, META["BLOCK"]) + triton.cdiv(NC, META["BLOCK"]),)  # noqa: E731
    _lists[grid](keys, own, rep, per_state, per_class, cnt, off, cursor, lst, NE, NC, K, bits, False)
    torch.cumsum(cnt, 0, dtype=i32, out=off[1:])
    _lists[grid](keys, own, rep, per_state, per_class, cnt, off, cursor, lst, NE, NC, K, bits, True)
    # One word per list: a single entry itself (sign bit set), else the list's start and length, so that most lookups
    # take one load. A list longer than 255 is cut there, and the partition then counts as not proved.
    length = off[1:] - off[:-1]
    succ = torch.where(length == 1, lst[off[:-1]] | -(1 << 31), (off[:-1] << 8) | length.clamp(max=255))
    return succ, lst, (per_state, per_class, own, cls, rep, length)


def _proved(per_state, per_class, own, cls, rep, length):
    """Whether the partition is stable: equally many distinct predecessor classes and the same own key per class (and
    whether every list fits its packed word)."""
    return ~((per_state != per_class[cls]) | (own != own[rep[cls]])).any() & (length.max() < 256)


def _run(stream, lut, succ, lst, proof, NC, K, T, finish):
    """The merged automaton over the stream; finish(counts) then adds up the outputs. False, with the outputs as they
    were, when the partition is not proved. Proof and finish are queued behind the simulation, so the GPU need not wait.
    A matched set that outgrows the capacity reruns with a larger one; the set never holds more than NC classes."""
    dev, i32 = stream.device, torch.int32
    progs = torch.cuda.get_device_properties(dev).multi_processor_count * _PER_SM
    chunk = max(_MIN_CHUNK, triton.cdiv(T, progs))
    chunks = triton.cdiv(T, chunk)
    progs = min(progs, chunks)
    ncw = triton.cdiv(NC + 2, 32)
    bits = _bit_maps(dev, progs * 2 * ncw)
    big = torch.empty((chunks,), dtype=i32, device=dev)
    cap, warm = min(_CAP, NC + 2), _WARM
    while True:
        buf = torch.empty((progs * 2 * cap,), dtype=i32, device=dev)
        entry, last = torch.empty((2, chunks, cap), dtype=i32, device=dev).unbind()
        acts = torch.zeros((_REPLICAS * NC,), dtype=i32, device=dev)
        _merged[(progs,)](stream, lut, succ, lst, acts, bits, buf, entry, last, big, T, NC, K, chunk, warm, chunks,
                          ncw, cap, _REPLICAS)  # fmt: skip
        undo = finish(acts)
        proved = _proved(*proof)
        same = proved
        if chunks > 1:  # sets compared as sorted rows
            same = (torch.sort(entry[1:], dim=1).values == torch.sort(last[:-1], dim=1).values).all()
        ok, overflow, same = torch.stack([proved, big.any(), same]).tolist()
        if overflow or not ok or not (same or warm >= T):
            undo()
        if overflow:
            bits.zero_()  # an overflowing set left bits it could not list
            cap = min(4 * cap, NC + 2)
            continue
        if not ok:
            return False
        if same or warm >= T:
            return True
        warm *= 8


def _component_path(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
                    activation_counts, report_counts, C, NS, T):  # fmt: skip
    """Independent components mapped to lanes; frontier sets as bit masks where a component fits 64 states."""
    seen = torch.zeros((129,), dtype=torch.int32, device=stream.device)
    _shape[(C,)](comp_ptr, row_ptr, col_idx, seen, C)
    *seen, widest = seen.tolist()
    offsets = tuple(j - 64 for j in range(128) if seen[j])
    if 0 < widest <= 64:
        nib_count = triton.cdiv(widest, 4)
        stride = triton.cdiv(C, 64) * 64  # whole blocks of components
        accept = torch.zeros((257, stride), dtype=torch.int64, device=stream.device)
        if len(offsets) <= _MAX_OFFSETS:
            masks = torch.empty(max(len(offsets), 1) * C, dtype=torch.int64, device=stream.device)
            s_all, s_sod, rep = torch.empty((3, C), dtype=torch.int64, device=stream.device).unbind()
            _sets[(C,)](comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, accept,
                        masks, s_all, s_sod, rep, stride, offsets)  # fmt: skip
            nib, nib_count = accept, 0  # no table: an unused placeholder
        else:
            offsets = ()
            by_comp, nib, masks, s_all, s_sod, rep = _bit_sets(
                comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_idx, start_sod, C, NS, nib_count
            )
            accept[:256, :C] = by_comp.t()  # by symbol, so the components of a block read one contiguous row
        chunks, warm = triton.cdiv(T, _SETS_CHUNK), _SETS_WARM
        if chunks >= 16:
            chunks = triton.cdiv(chunks, 16) * 16  # whole blocks of chunks
        length = triton.cdiv(triton.cdiv(T, chunks), 16) * 16
        entry = torch.empty((chunks, C), dtype=torch.int64, device=stream.device)
        last = torch.empty_like(entry)
        # A wrong guess shows as a chunk whose entry set differs from its predecessor's last set; with none, chunk 0's
        # exact start makes every chunk exact by induction. Otherwise look further back (to symbol 0 at worst).
        while True:
            acts, reps = torch.zeros_like(activation_counts), torch.zeros_like(report_counts)
            _simulate_sets[lambda META: (triton.cdiv(C, META["BLOCK"]), triton.cdiv(chunks, META["CHUNKS"]))](
                accept, nib, masks, s_all, s_sod, rep, comp_ptr, stream, acts, reps, entry, last, C, stride, T, length,
                warm, chunks, widest, nib_count, offsets, _PLANES,
            )  # fmt: skip
            used = triton.cdiv(T, length)  # rounding can leave chunks past the stream's end
            if used == 1 or warm >= T or torch.equal(entry[1:used], last[: used - 1]):
                break
            warm *= 8
        activation_counts += acts
        report_counts.copy_(reps)
        return
    tensors = [comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
               activation_counts, report_counts]  # fmt: skip
    enabled = torch.zeros((int(NS),), dtype=torch.int64, device=stream.device)
    _simulate[(C,)](*tensors, enabled, torch.empty_like(enabled), torch.empty_like(enabled), T)


def _merged_path(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_idx, start_sod, stream, activation_counts,
                 report_counts, C, NS, T):  # fmt: skip
    """The merged automaton; False (and nothing written) when the stream has more distinct symbols than a state's key
    holds, or the automaton is too large for the packed edge keys or successor words."""
    if 3 * max(1, (NS + 1).bit_length()) > 62:
        return False
    dev, i64, i32 = stream.device, torch.int64, torch.int32
    present = torch.zeros((256,), dtype=i32, device=dev).index_fill_(0, stream.clamp(0, 255), 1)
    lut = torch.cumsum(present, 0, dtype=i32) - 1  # a used symbol's rank
    flags = torch.zeros((NS,), dtype=i64, device=dev)
    if start_idx.numel():
        _start_flags[lambda META: (triton.cdiv(start_idx.numel(), META["BLOCK"]),)](start_idx, start_sod, flags,
                                                                                   start_idx.numel())  # fmt: skip
    own = torch.empty((NS,), dtype=i64, device=dev)  # what a state's class must share (acc has at most 60 bits)
    _accept_bits[lambda META: (triton.cdiv(NS, META["ROWS"]),)](symbol_cols, present, lut, flags, own, NS)
    done, K = False, None

    def finish(cls, NC):
        def queue(acts):
            before = activation_counts.clone()
            _finish[lambda META: (triton.cdiv(C, META["BLOCK"]),)](comp_ptr, cls, acts, is_report, activation_counts,
                                                                   report_counts, C, NC, _REPLICAS)  # fmt: skip
            return lambda: activation_counts.copy_(before)  # report_counts is overwritten by whatever runs next

        return queue

    for salt in _SALTS:
        cls, rep, nc = _classes(comp_ptr, row_ptr, col_idx, own, C, NS, salt)
        NC, K = torch.stack([nc, present.sum(dtype=i64)]).tolist()  # one wait for both sizes
        if K > _SYMBOLS or (col_idx.numel() + 2 * NC) * K >= 1 << 23:
            return False
        done = _run(stream, lut, *_successors(row_ptr, col_idx, own, cls, rep, NS, NC, K), NC, K, T, finish(cls, NC))
        if done:
            break
    if not done:  # every state its own class: a partition that is always stable
        if K is None:
            K = int(present.sum())
            if K > _SYMBOLS:
                return False
        if (col_idx.numel() + 2 * NS) * K >= 1 << 23:
            return False
        NC, cls = NS, torch.arange(NS, device=dev)
        done = _run(stream, lut, *_successors(row_ptr, col_idx, own, cls, cls, NS, NC, K), NC, K, T, finish(cls, NC))
    return done


# Path choice from times fitted on the target (RTX 5060 Ti; G in 427..854, T in 267k..1.45M, both within 0.4 ms of all
# 12 points, the choice right at all of them): the component path costs about 0.80 + 4.28e-9 C T ms, the merged path
# 2.48 + 1.98e-6 T + 1.23e-9 C T ms (its set-up, then a frontier that grows slowly with C).
_COMP_MS = (0.80, 4.28e-9)
_MERGED_MS = (2.48, 1.98e-6, 1.23e-9)
_FORCE = None  # "merged" or "components" picks the path regardless of size (tests and timing)


def nfa_frontier(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
                 activation_counts, report_counts, C, NS, T):  # fmt: skip
    """Add each state's activations to activation_counts and store each component's report count; inputs unchanged."""
    C, NS, T = int(C), int(NS), int(T)
    if C == 0:
        return
    if NS == 0 or T == 0:
        report_counts.zero_()
        return
    merged_ms = _MERGED_MS[0] + _MERGED_MS[1] * T + _MERGED_MS[2] * C * T
    merged = _FORCE == "merged" or (_FORCE is None and merged_ms < _COMP_MS[0] + _COMP_MS[1] * C * T)
    args = (comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_idx, start_sod, stream, activation_counts,
            report_counts, C, NS, T)  # fmt: skip
    if merged and _merged_path(*args):
        return
    _component_path(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
                    activation_counts, report_counts, C, NS, T)  # fmt: skip
