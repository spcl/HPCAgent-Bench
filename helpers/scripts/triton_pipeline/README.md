# Triton baseline pipeline

The scripts in this directory write, measure and tune our own Triton kernel for each scientific-computing kernel on
an RTX 5060 Ti (consumer Blackwell, `sm_120`) on the student cluster. Work happens on branch `emre-triton-v1.0.5`, which
is based on HPCAgent-Bench v1.0.5. That branch removed upstream's shipped scientific `*_triton.py` files, because every
kernel gets an implementation of our own, written from the NumPy reference and the manifest only.

Two agent definitions in `.claude/agents/` run the work: `kernel-implementer` writes and tunes a batch of kernels,
and `kernel-reviewer` checks the batch. Read them for the full instructions. This file is the tool reference; the
project's state, decisions, known issues, batch reports and team workflow are in
[`docs/triton_pipeline/`](../../../docs/triton_pipeline/README.md).

## First-time setup (per person)

1. An ssh host alias for the student cluster's login node (default name `student-cluster`) with key login, and the
   repository set up as in CONTRIBUTING.md (`uv sync --extra nvgpu` on a machine with a GPU, else `--extra cpu`).
2. `cp site.env.example site.env` in this folder and set `PIPELINE_ROOT` to your scratch folder on the cluster
   (`/scratch/users/<cluster user>`). `site.env` is git-ignored; `site.sh` documents every value.
3. `deploy_tools.sh`: creates the folders under `PIPELINE_ROOT`, installs uv there and copies the cluster-side
   tools. Rerun it after changing any tool marked "cluster" below.
4. Check: `sync.sh . smoke` then `gpu.sh smoke $(git rev-parse HEAD) jacobi_1d S` prints `REVISION CHECK OK` and a
   `validation: SUCCESS` line.

## Steps for each batch

A batch is a few kernels taken from `todo.sh`, usually from the same dwarf. Each batch gets its own branch
(`triton-<batch>`), worktree and cluster checkout.

1. **Implement.** Write a baseline `<kernel>_triton.py` beside the NumPy reference, run pre-commit on it, and commit
   it.
2. **Validate and measure.** `sync.sh` puts the commit on the cluster. Then run
   `gpu.sh <batch> <sha> <kernel> S preset:M ncu:M ncu-full:M`, which validates and times the kernel at presets S
   and M, and profiles one call at M.
3. **Roofline and hypothesis.** `roofline.py report` places the version on the hardware roofline (the bound and
   the % of roof). The `ncu-full` digest explains why: the occupancy limiter, stall reasons, ncu's rules with
   estimated speedups, and the hot source lines. The implementer states one bottleneck hypothesis that cites both.
4. **Tune.** Make one focused round of changes that tests the hypothesis, commit, and measure it as in step 2. The
   tuned version is kept only if the harness median at M improves. Otherwise the baseline stays.
5. **Second round (only sometimes).** A second round is allowed only when the kept version's digest shows an ncu
   rule with an estimated speedup of at least 30% that the first round did not address, and the kernel is below
   80% of roof. The keep-only-if-faster rule applies again. There are never more than two rounds.
6. **Final numbers.** The batch HEAD is measured again with `S preset:M preset:S:bf16`, so every number in the
   report comes from one commit. `pull_results.sh` then copies the ledger off the cluster.
7. **Review.** `kernel-reviewer` runs as soon as the implementer finishes. It checks each kernel against its
   reference and manifest, checks the report's numbers against the ledger, reruns the digests, and gives a verdict
   per kernel: accept, fix or reject.
8. **Fix and merge.** Kernels marked "fix" go back to the implementer. Only those kernels are reviewed again. Then
   the batch branch is merged into `main` (see `docs/triton_pipeline/README.md`).

## Rules and their reasons

- **No state between calls.** A kernel does all of its work inside each call. Module level holds only imports,
  functions and immutable constants: no caches, no `functools.cache`, no globals, no mutable defaults and no
  function attributes. Triton's own JIT and autotune caches are fine. The reason: the student cluster forces the
  child clock (see below), and that removes the parent clock's protection against a kernel saving work across timed calls.
  `tests/test_triton_module_state.py` checks this statically, and `probe.py` checks it at run time (it prints
  `MODULE STATE ERROR` and records no row). There are no exceptions.
- **Write it ourselves.** Never restore, read or copy upstream's Triton kernels (any version), whether from a tag, the history,
  GitHub or a docs example. The supervisor asked for our own implementation of every kernel.
- **Library rule.** The math is written in core `triton.language` (no libdevice). Host-level library work
  (GEMM, solves, FFTs, whole-tensor reductions) goes through CuPy, and the module docstring names each call in a
  `Library:` line. `tests/test_triton_library_rule.py` enforces this.
- **Graded sizes only.** Kernels are developed and tuned at presets S and M. Nobody adds code or tests for sizes the
  manifest never produces. L is measured once for the report (see below). XL and the fuzzed `default` preset are
  not run in batches.
- **Precision `fp32-if-allowed` everywhere**, as in `docs/sample_sc_triton.md`. That means float32 where the
  manifest allows it, else float64. The ledger records the resolved dtype.
- **Child clock and no seal on the student cluster.** The compute nodes set `ptrace_scope=2`, so the parent clock
  cannot run there; since 1.0.5 the bench defaults to the child clock (`child-clock-v1`), and rows of the two clocks
  are never pooled, so only runs made with 1.0.5 are compared. AppArmor blocks the user namespaces the grading seal
  needs, so `gpu_run.sh` sets `HPCAGENT_BENCH_GRADING_SEAL=false`. The CPU baseline uses the same clock, so the rows
  pair. The reviewer's timing-integrity checklist stands in for the parent clock's protection.
- **Measured revisions only.** `gpu_run.sh` measures nothing unless the checkout's HEAD is the given SHA, the tree
  is clean, the kernel file exists and the GPU is an RTX 5060 Ti. Every ledger row is keyed by its SHA.
- **Claims need a row.** Speedups are computed from harness medians in the ledger or `canon.db` only. The roofline
  numbers come from `roofline.py report` and are not recomputed by hand.

## Hardware roofline

`roofline.py report` places each version on a roofline built from measured numbers only: the FP instructions the
GPU executed (an FMA counts as 2, plus tensor-core FLOPs), DRAM and L2 bytes, and ncu kernel time. Each is compared
with the ceilings in `gpu.json`:

| ceiling | value | measured by |
|---|---|---|
| FP32 FMA | 19.5 TFLOP/s | `peaks.py` |
| FP64 FMA | 0.405 TFLOP/s | `peaks.py` |
| tensor cores, fp16/bf16 in, fp32 accumulate | 51.8 TFLOP/s | `peaks.py` |
| tensor cores, tf32 | 25.5 TFLOP/s | `peaks.py` |
| L2 | 2096 GB/s | `peaks.py` |
| DRAM | 428 GB/s (448 theoretical) | `bw.py` |

The bound is the resource with the highest utilization, and the % of roof is that utilization. `--flops` is
optional. It adds the useful work counted from the NumPy reference, which gives "ref GFLOP/s" (comparable across
versions) and "exec/ref" (above 1 means the kernel recomputes values). A utilization above 100% means a ceiling is
too low, and `gpu.json` then needs a new measurement.

## Scripts

Scripts marked "local" run on your own machine. Scripts marked "cluster" run on the student cluster and are called
through `gpu.sh` from a copy in `$PIPELINE_ROOT/pipeline/tools/`. After changing one, rerun `deploy_tools.sh`.

| script | where | what it does |
|---|---|---|
| `site.sh`, `site.env` | local | your settings (cluster folder, ssh alias, account, results folder), sourced by the local scripts |
| `deploy_tools.sh` | local | sets up `PIPELINE_ROOT` on the cluster and copies the cluster tools there |
| `todo.sh [--count]` | local | lists the scientific kernels that have no `*_triton.py` yet, or counts them per dwarf |
| `sync.sh <worktree> <batch> [sha]` | local | puts a commit into the batch's cluster checkout `$PIPELINE_ROOT/batches/<batch>` through a git bundle, and never pushes |
| `gpu.sh [-t MIN] <batch> <sha> <kernel> <steps...>` | local | allocates one 5060 Ti (5 minutes by default) and runs `gpu_run.sh` there, retrying while the 3-job limit is reached |
| `gpu_run.sh` | cluster | runs the revision check, then each step, and appends one JSON row per step to `$PIPELINE_ROOT/pipeline/ledger/<kernel>.jsonl` |
| `probe.py` | cluster | calls the kernel on the harness's inputs outside the harness, for CUDA-event timing (`probe:`) or one call under ncu (`ncu:`, `ncu-full:`), and runs the module-state check |
| `parse_harness.py` | cluster | turns one `run-framework` log into a ledger row |
| `roofline.py` | cluster | `ncu-csv` sums the ncu counters over one call, and `report` prints the roofline table from a ledger |
| `ncu_digest.py` | cluster (login node) | summarizes a full ncu report: occupancy, stalls, rules and hot source lines |
| `peaks.py`, `bw.py` | cluster | measure the compute, L2 and DRAM ceilings in `gpu.json` |
| `pull_results.sh [dest]` | local | copies the ledgers and the Euler results off scratch, which has no backups |
| `euler_cpu_baseline.sbatch` | Euler | Numba CPU baseline for the L report |

Steps for `gpu.sh`:

| step | what it runs |
|---|---|
| `S` | the harness at preset S (validation and median) |
| `preset:<P>[:<dtype>]` | the harness at any preset, for example `preset:M` or `preset:S:bf16` |
| `probe:<P>` | `probe.py` timing, the median of 20 calls |
| `ncu:<P>` | one call under ncu, giving the numbers the roofline uses |
| `ncu-full:<P>` | `ncu --set full` on the first launch of each kernel, a saved report and the digest |
| `default` | the fuzzed `default` preset (needs `-t 30`; not run in batches) |

Example for one kernel:

```bash
T=helpers/scripts/triton_pipeline
source $T/site.sh                                                # PIPELINE_SSH, PIPELINE_ROOT, ...
$T/todo.sh --count
$T/sync.sh ../worktrees/sg2 sg2                                  # prints SYNCED <checkout> <sha>
$T/gpu.sh sg2 <sha> hotspot S preset:M ncu:M ncu-full:M
ssh $PIPELINE_SSH "cd $PIPELINE_BATCHES/sg2 && .venv/bin/python $PIPELINE_TOOLS/roofline.py report \
  $PIPELINE_LEDGER/hotspot.jsonl hotspot --flops '<expression over the preset parameters>' --preset M"
$T/pull_results.sh
```

## The L report

Batches measure S and M only. The reported comparison is at preset L, following the supervisor's protocol in
`docs/sample_sc_triton.md`. `euler_cpu_baseline.sbatch` records the Numba baseline on Euler, and
`examples/sc_triton/gpu_triton.sbatch` records the Triton kernels on the 5060 Ti. Both write into one `canon.db`
from the same commit. The GPU script still has to be adapted to the student cluster (the GPU request, the seal and
the child clock).

## Known limits

- The student cluster has no OpenBLAS, so kernels whose CPU reference calls `cblas_*` cannot be validated there yet.
  Batches take non-BLAS kernels until OpenBLAS is built on scratch.
- `probe:` and `ncu:` do not support sparse inputs.
- Each person has their own cluster folder and ledger; ledgers are not merged automatically.
