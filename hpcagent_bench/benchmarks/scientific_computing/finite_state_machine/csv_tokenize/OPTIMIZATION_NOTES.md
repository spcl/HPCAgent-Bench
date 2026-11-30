# `csv_tokenize` — Triton baseline optimisation notes

Measured facts behind `csv_tokenize_triton_opt.py`, written so a later session does not have
to re-derive them. "harness" = `hpcagent-bench run-framework -f triton -b csv_tokenize -p
<preset> -r 3`; "entry bench" = direct call with CUDA events, 20 reps x 5 blocks, median of
block means.

Hardware/stack: RTX PRO 6000 Blackwell Server Edition (sm_120a, 188 SMs, 1536 threads/SM = 48
warps/SM, 64K regs/SM, 100 KB smem/SM, 32 blocks/SM), triton 3.8.0, torch 2.14.1+cu132.

## Result

| preset | N | text | shipped | optimised | speedup | provenance |
|---|---|---|---|---|---|---|
| S | 20 000 | 0.16 MB | 0.212 ms | 0.221 ms | ~1.0x | harness |
| M | 134 217 728 | 1.07 GB | 62.1 ms | 1.72 ms | 36x | entry bench |
| L | 264 361 562 | 2.11 GB | — | — | — | not run |
| XL | 520 698 992 | 4.17 GB | 249.8 ms | 6.03 ms | 41x | harness |

## Algorithm

`csv_tokenize_numpy.py` is a 5-state DFA over `text` (int64 char codes), with `char_class`
(256) mapping code -> class and `trans` (5x4). `counts[0]`/`counts[1]` count entries into
states 0/1 (field end / record end). It is `N` **dependent** steps.

A chunk summary is a function of the entry state: `(exit state, #state==0, #state==1)`.
Summaries compose, so the text is cut into chunks, summarised for all 5 entry states in
parallel, then composed. The shipped baseline did one level (chunks -> one serial resolve);
the optimised version does two (chunks -> groups -> resolve).

## Ladder (N = 2**27, entry bench)

| change | ms | cumulative |
|---|---|---|
| shipped baseline | 62.07 | 1.0x |
| `num_warps` 4 -> 1 (the tile is only 8 lanes) | 54.13 | 1.15x |
| two-level resolve (chunks -> groups) | 5.93 | 10.5x |
| `BLOCK_CHUNKS` > 1 (state x chunk tile) | 2.50 | 24.9x |
| eight symbol loads batched before the gathers | 1.72 | 36.2x |

Isolated contributions: peeled tail (only the last program masked) 12% of the summarize
pass; fused table neutral (+-1%); narrow int8/int32 summaries bundled, <5%; adaptive `CHUNK`
fixes preset S (0.276 -> 0.221 ms through the harness).

## Where the time went (XL, 4.17 GB)

| stage | shipped | optimised |
|---|---|---|
| fuse table | — | 0.011 ms |
| summarize | 37.0 ms isolated | 5.33 ms |
| group summary | — | 0.158 ms |
| resolve | 96.6 ms isolated, ~213 ms in place | 0.045 ms |
| entry total | 250.0 ms | 5.67 ms |

The serial resolve costs **0.19-0.21 us per chunk**, linear (1M chunks = 222 ms). The
two-level resolve turns 508 496 dependent steps into 496.

## Kernel shape and occupancy

`_summarize`: tile `(BLOCK_STATES=8, BLOCK_CHUNKS)`, threads = 32 x `num_warps`, grid =
`cdiv(chunks, BLOCK_CHUNKS)`. `BLOCK_STATES = next_pow2(5)`, so 3 of 8 rows are padding.
At N = 2**26: chunks = 65 536, grid = 8 192 blocks at BC=8, 64 threads each (524 288 threads
vs 288 768 slots, ~1.8 waves).

Measured configs (real register counts read from the loaded module):

| config | threads | cells/lane | regs/thr | smem | warps/SM | ms | GB/s |
|---|---|---|---|---|---|---|---|
| BC=4, w=1 | 32 | 1 | 24 | 0 | 32 (block-capped) | 1.086 | 494 |
| BC=4, w=2 | 64 | 0.5 | 24 | 0 | 48 | 0.792 | 678 |
| BC=8, w=1 | 32 | 2 | 40 | 256 B | 32 (block-capped) | 1.119 | 480 |
| **BC=8, w=2** | 64 | 1 | 26 | 256 B | 48 | **0.718** | **748** |
| BC=8, w=4 | 128 | 0.5 | 26 | 256 B | 48 | 1.388 | 387 |
| BC=16, w=4 | 128 | 1 | 24 | 512 B | 48 | 1.328 | 404 |

`warps/SM = min(32 blocks x warps_per_block, 48, 65536/(regs x 32))`. 1-warp blocks are
**block-slot capped at 32 warps/SM**; that is the entire "+50%" from (4,1) to (8,2). More
warps than that only dilutes the tile — (8,4) runs at 100% occupancy and is 1.9x slower.
Registers are never binding (26 regs -> 78 warps of headroom).

Layout of the (8,8) tile at 2 warps: `threadsPerWarp=[4,8], warpsPerCTA=[2,1]`, i.e. warp 0
gets state rows 0-3 and warp 1 rows 4-7, so warp 1 has 8/32 useful lanes (rows 5-7 are
padding). The store layout is `[8,4]x[1,2]`, so the epilogue performs one 256 B
shared-memory layout conversion (3 `st.shared` + 3 `ld.shared`, once per program). At
BC=4/w=1 the layouts agree and smem is 0 B.

## Memory behaviour

- Text traffic is exactly **8 B/symbol** (text is int64): N/4 sectors of 32 B, each fully
  used by 4 consecutive positions. 537 MB at 2**26, 4.17 GB at XL.
- The text read is **not coalesced**: lanes are `CHUNK*8 = 8 KB` apart, 8 distinct addresses
  per warp instruction (the 4 state rows in a warp share each column's address). Loads are
  `ld.global.b64`, 8 per unrolled iteration group.
- The cache is what keeps traffic at 8 B/symbol (4 positions share a sector, L1 holds it for
  the next 3 loads). The batching is *not* what enables the reuse — the un-batched loop has
  the same hit rate; it only exposes the misses one at a time.
- Measured read rates (N = 2**26, read-only kernels): coalesced contiguous 1260 GB/s;
  strided scalar 511 GB/s; strided with 8 batched loads 1020 GB/s. Batching buys MLP, not a
  better pattern.
- `cache_modifier=".cg"` (L2-only) on the text load: 2.711 vs 2.464 ms -> worse. `.cg` plus
  `eviction_policy="evict_first"` is a ptxas error on sm_120a.
- `composed` (5x256 int32 = 5 KB) is a plain `ld.global.b32` gather served from **L1**.
  Fusing `char_class` + `trans` into it measured neutral (+-1%): the gather is not
  footprint-bound. Gather-only cost: 0.41 ms of 1.72 ms at M (~24%; ~30% scaled to XL).

### Would a shared-memory table help?

- `triton.language` has **no** smem allocation or indexing (checked against the 3.8 package
  and the `main` API index). `allocate_shared_memory` and `shared_memory_descriptor`
  (`load`, `store`, `gather(indices, axis)`, `scatter`, atomics) exist only in
  `triton.experimental.gluon`.
- smem is the same physical array as L1, so the gain would be tag/contention, not latency.
  The ceiling is the gather share (~24-30%).
- **Staging cost**: smem is per block. A 5 KB copy per block against 64 KB of text per block
  is ~8% extra GMEM traffic (80 MB at M, 320 MB at XL). It only becomes free with a
  **persistent** kernel (1 block per SM -> ~1 MB total), so "smem table" and "persistent
  grid" are a package deal.
- Fusing and smem-ing are orthogonal: fusion halves the *number* of gathers; smem changes
  *where* each gather is served. If the table moves to smem, fusion becomes more attractive
  (one 5 KB table staged instead of 2 KB + 160 B, and half the smem lookups).

## Coalescing: why the text read cannot be fixed cheaply

Lanes must be different chunks (the DFA is serial along positions), so lanes are 8 KB apart.
Making lanes consecutive positions would require each lane to produce a summary for all entry
states and then a prefix scan across lanes (`tl.associative_scan`, payload 15 numbers,
Hillis-Steele = O(n log n)): 3-5x the compute to recover ~1.3-1.6x bandwidth. A conversion
pre-pass (pack 8 class bytes per int64) must read the same 4.17 GB, so it is a wash (~5.8 vs
5.7 ms at XL); it only pays if the packed array is free upstream. Vector loads
(`ld.global.v2.b64`) are expressible in tile form, but the consumer needs one element at a
time; `tl.gather` / `tl.split` can extract, but cost more than a scalar load.

## Triton vs Gluon for this kernel

| knob | behaviour here |
|---|---|
| `triton.Config(num_stages=)` (kernel level) | pipelines only loads feeding `tl.dot`; no effect |
| `tl.range(..., num_stages=k)` | **generic pipeliner**, fires: text loads become `cp.async` + smem staging (9/14/19 copies for k=2/3/4; smem 256 -> 448 -> 704 B for k=4/8/12) |
| `tl.range(..., loop_unroll_factor=u)` | syntactic body duplication only; PTX stays `T G T G ...` and ptxas hoists ~1 -> 2 loads ahead (vs 5 for hand-written batching) |
| `tl.range(..., warp_specialize=True)` | matmul-shaped loops only |
| `num_ctas=2` | cluster launch, SM90+; nothing to multicast here |
| `tl.make_tensor_descriptor` | a legal 2-D descriptor for this access, but the consumer cannot index the staged tile |
| Gluon `allocate_shared_memory` + `shared_memory_descriptor.gather` | the only route to a smem table read per symbol |
| CLC (`clc=True`) | not in triton 3.8 (Gluon-only there); the tutorial targets newer main |

Rejected after measurement: `.cg` (slower); `loop_unroll_factor` (no MLP gain);
GROUP_SIZE = 4096 (pass B loses parallel blocks: 3.63 vs 2.46 ms at 2**27); the two-state
"unquoted comma/newline" reformulation (hardcodes RFC 4180, ~1.3-1.5x at best); 5 -> 4 state
dedup via identical `trans` rows (needs a host readback to fix the lane count at compile
time, table-specific).

## Open questions

1. Does `tl.range(..., num_stages=2..4)` on the current 8-load body, or `num_stages=4..8` on
   a one-load body, match 1.72 ms at 2**27? If yes, the 24-line unrolled block can go.
2. Does a Gluon version with a smem table + TMA-staged symbols beat 5.7 ms at XL? Bound:
   ~15-20% (read 4.1 -> 3.3 ms) if smem gathers are not slower than L1 gathers.
3. Does `BLOCK_STATES=4` (dedup) with BC=8 fill 32/32 lanes and help, given the kernel is
   latency- rather than lane-bound?

## Reproducing the static checks (no GPU needed)

```bash
# AOT compile, IR + PTX + cubin
python - <<'EOF'
from triton.compiler import compile as tcompile
from triton.compiler.compiler import ASTSource
from triton.backends.compiler import GPUTarget
k = tcompile(ASTSource(fn, signature, constexprs),
             target=GPUTarget("cuda", 120, 32), options={"num_warps": 2})
print(list(k.asm)); k.asm["ttgir"]; k.asm["ptx"]; k.asm["cubin"]
EOF

BIN=$VIRTUAL_ENV/lib/python3.13/site-packages/triton/backends/nvidia/bin
$BIN/nvdisasm -g kernel.cubin | less                             # SASS + "//## File ..., line N"
$BIN/ptxas-blackwell -v --gpu-name=sm_120a kernel.ptx -o k.o     # registers / spills
```

Autotuned or `use_grid`-wrapped kernels are not `JITFunction`s; unwrap through the closure
(`cell.cell_contents`, looking for a `JITFunction` or an object with `.fn`).
`TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=/tmp/dump` dumps every IR on a real run.
