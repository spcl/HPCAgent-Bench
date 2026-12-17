"""ANML homogeneous-automaton simulation, (component, time chunk) pairs mapped to independent lanes.

Components of at most 64 states run as bit sets: a cycle is ``matched = enabled & accept[c, sym]``, then the union of
the matched states' successors, then the start sets. Edges are grouped by their offset (target - source), so when an
automaton has few distinct offsets the union is one mask-and-shift per offset (the LimEx NFA of Hyperscan, Wang et al.,
NSDI 2019); otherwise it comes from a nibble-indexed OR table. Activations are counted in bit-sliced registers, eight
cycles per carry-save step, and stored once per chunk.

The stream is cut into time chunks run at once. A chunk's entry set is guessed by simulating the symbols just before it
(a frontier forgets old input); comparing the guesses with the preceding chunks' last sets then proves the result exact.
Both outputs depend only on the per-cycle sets, so the worklist order upstream walks is immaterial. Wider components
fall back to a per-component worklist program.
"""

import torch
import triton
import triton.language as tl

_PLANES = 14  # bit planes of the activation counters, so a chunk may hold at most 2^14 - 1 symbols
_CHUNK, _WARM = 16376, 512  # symbols per time chunk (a multiple of 8), and simulated before it to find its entry set
_MAX_OFFSETS = 8  # distinct edge offsets up to which shifts replace the successor table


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
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
    ],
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
def _cycle(enabled, acc, masks, sall, ssod, eod, nib, live, NIB: tl.constexpr, OFFSETS: tl.constexpr):
    """One symbol: the matched set, and the set enabled for the next symbol."""
    m = enabled & acc
    nxt = sall | tl.where(eod, ssod, 0)
    if NIB == 0:
        for j in tl.static_range(len(OFFSETS)):  # edges source -> source + offset
            e = m & masks[j]
            nxt |= (e << OFFSETS[j]) if OFFSETS[j] >= 0 else (e >> -OFFSETS[j]) & ((1 << (64 + OFFSETS[j])) - 1)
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
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b, w in [(64, 1), (32, 1), (64, 2), (128, 4), (128, 2), (16, 1), (32, 2)]],
    key=["C", "T", "NIB", "TL"],
    restore_value=["acts", "reports"],
    cache_results=True,
)
@triton.jit
def _simulate_sets(accept, nib, shift_masks, s_all, s_sod, rep, comp_ptr, stream, acts, reports, entry, last, C, T, TL, W,
                   WIDEST: tl.constexpr, NIB: tl.constexpr, OFFSETS: tl.constexpr, PLANES: tl.constexpr,
                   BLOCK: tl.constexpr):  # fmt: skip
    """BLOCK components over one time chunk of TL symbols. The chunk's entry set is the one reached from the all-input
    starts W symbols earlier (exact from symbol 0); entry and last let the caller prove every guess right."""
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    u = tl.program_id(1)
    live = c < C
    base = tl.load(comp_ptr + c, mask=live, other=0)
    width = tl.load(comp_ptr + c + 1, mask=live, other=0) - base
    sall, ssod = tl.load(s_all + c, mask=live, other=0), tl.load(s_sod + c, mask=live, other=0)
    rmask = tl.load(rep + c, mask=live, other=0)
    zero = tl.zeros((BLOCK,), tl.int64)
    masks = ()
    for j in tl.static_range(len(OFFSETS)):
        masks = masks + (tl.load(shift_masks + c * len(OFFSETS) + j, mask=live, other=0),)
    t_lo = u * TL
    warm = tl.maximum(t_lo - W, 0)
    enabled = sall
    if warm == 0:
        enabled = sall | ssod  # every start state before the first symbol
    acc_row, nib_c = accept + c * 256, nib + c * NIB * 16
    # A symbol's accept row depends only on the input: loaded a cycle ahead, off the state's dependent chain.
    sym = tl.load(stream + warm)
    acc = tl.load(acc_row + sym, mask=live, other=0)
    for t in range(warm, t_lo):
        sym_n = tl.load(stream + t + 1)
        acc_n = tl.load(acc_row + sym_n, mask=live, other=0)
        _, enabled = _cycle(enabled, acc, masks, sall, ssod, sym == 10, nib_c, live, NIB, OFFSETS)
        sym, acc = sym_n, acc_n
    tl.store(entry + u * C + c, enabled, mask=live)
    k = (zero,) * PLANES  # vertical counters: bit l of k[j] is bit j of local state l's activation count
    for t0 in range(t_lo, tl.minimum(t_lo + TL, T), 8):
        ms = ()
        for i in tl.static_range(8):
            t = t0 + i
            sym_n = tl.load(stream + tl.minimum(t + 1, T - 1))
            acc_n = tl.load(acc_row + sym_n, mask=live, other=0)
            m, enabled = _cycle(enabled, acc, masks, sall, ssod, (t == T - 1) | (sym == 10), nib_c, live, NIB, OFFSETS)
            ms = ms + (tl.where(t < T, m, 0),)  # cycles past the stream's end count nothing
            sym, acc = sym_n, acc_n
        # Harley-Seal: eight matched sets into the 1, 2 and 4 planes, then one carry up the higher planes.
        a2, k0 = _csa(k[0], ms[0], ms[1])
        b2, k0 = _csa(k0, ms[2], ms[3])
        a4, k1 = _csa(k[1], a2, b2)
        a2, k0 = _csa(k0, ms[4], ms[5])
        b2, k0 = _csa(k0, ms[6], ms[7])
        b4, k1 = _csa(k1, a2, b2)
        cy, k2 = _csa(k[2], a4, b4)
        nk = (k0, k1, k2)
        for j in tl.static_range(3, PLANES):
            nk = nk + (k[j] ^ cy,)
            cy = k[j] & cy
        k = nk
    tl.store(last + u * C + c, enabled, mask=live)
    total = zero
    for l in tl.static_range(WIDEST):
        n = zero
        for j in tl.static_range(PLANES):
            n |= ((k[j] >> l) & 1) << j
        tl.atomic_add(acts + base + l, n, mask=live & (l < width))
        total += tl.where(((rmask >> l) & 1) != 0, n, 0)
    tl.atomic_add(reports + c, total, mask=live)


def _bit_sets(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_idx, start_sod, C, NS, nib_count):
    """Per-component bit masks over local state indices: accept[c, sym], the successors (the distinct edge offsets and,
    per offset, the states with such an edge; or the OR table by nibble), the start sets and the reporting set."""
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
    offsets, which = torch.unique(head - tail, return_inverse=True)
    n_off = offsets.numel()
    if n_off <= _MAX_OFFSETS:
        offsets, nib = tuple(offsets.tolist()), accept  # no table: an unused placeholder
        masks = torch.zeros((C * n_off,), dtype=i64, device=dev).index_add_(0, comp[tail] * n_off + which, bit[tail])
    else:
        offsets, masks = (), accept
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
    return accept, nib, masks, offsets, per_comp(all_f), per_comp(sod_f), per_comp(is_report != 0)


def nfa_frontier(comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
                 activation_counts, report_counts, C, NS, T):  # fmt: skip
    """Map independent components to lanes; frontier sets as bit masks where a component fits 64 states."""
    C, NS, T = int(C), int(NS), int(T)
    if C == 0:
        return
    widest = int((comp_ptr[1:] - comp_ptr[:-1]).max())
    if 0 < widest <= 64:
        nib_count = triton.cdiv(widest, 4)
        accept, nib, masks, offsets, s_all, s_sod, rep = _bit_sets(
            comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_idx, start_sod, C, NS, nib_count
        )
        chunks, warm = triton.cdiv(T, _CHUNK), _WARM
        entry = torch.empty((chunks, C), dtype=torch.int64, device=stream.device)
        last = torch.empty_like(entry)
        # A wrong guess shows as a chunk whose entry set differs from its predecessor's last set; with none, chunk 0's
        # exact start makes every chunk exact by induction. Otherwise look further back (to symbol 0 at worst).
        while True:
            acts, reps = torch.zeros_like(activation_counts), torch.zeros_like(report_counts)
            _simulate_sets[lambda META: (triton.cdiv(C, META["BLOCK"]), chunks)](
                accept, nib, masks, s_all, s_sod, rep, comp_ptr, stream, acts, reps, entry, last, C, T, _CHUNK, warm,
                widest, 0 if offsets else nib_count, offsets, _PLANES,
            )  # fmt: skip
            if chunks == 1 or warm >= T or torch.equal(entry[1:], last[:-1]):
                break
            warm *= 8
        activation_counts += acts
        report_counts.copy_(reps)
        return
    tensors = [comp_ptr, row_ptr, col_idx, symbol_cols, is_report, start_ptr, start_idx, start_sod, stream,
               activation_counts, report_counts]  # fmt: skip
    enabled = torch.zeros((int(NS),), dtype=torch.int64, device=stream.device)
    _simulate[(C,)](*tensors, enabled, torch.empty_like(enabled), torch.empty_like(enabled), T)
