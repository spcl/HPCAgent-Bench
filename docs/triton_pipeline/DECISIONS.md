# Decisions

Append only, newest last. Each entry: date, decision, who decided, why. Change a decision with a new entry that
names the old one; never edit or delete an old entry.

- **2026-11-23 Keep the full pipeline for every kernel.** Baseline commit, hardware roofline plus one hypothesis,
  one tuning round, harness comparison, review. Scale it with shared scripts, batching and parallelism, not by
  dropping steps. Who: Emre, after the laplacian_stencil_3d pilot. Why: the pilot's kernel was good, and a lighter
  process was not.
- **2026-11-25 Base on HPCAgent-Bench v1.0.0 and write our own kernel for every scientific kernel.** v1.0.0's
  shipped scientific `*_triton.py` files are removed and never restored, read or copied. Who: supervisor. Why: the
  study needs kernels written by our process, from the NumPy reference and the manifest only.
- **2026-11-25 No state between calls, no exceptions.** Module level holds only imports, functions and immutable
  constants. Enforced by `tests/test_triton_module_state.py` and `probe.py`'s runtime check. Who: Emre. Why: the
  student cluster forces the child clock, which removes the parent clock's protection against a kernel saving work
  across timed calls.
- **2026-11-25 The hardware roofline is the tuning tool.** Measured executed FLOPs, DRAM and L2 bytes against
  ceilings measured on this GPU (`gpu.json`); the reference FLOP formula only adds "ref GFLOP/s". Who: Emre. Why:
  we tune for this GPU; the earlier mix of reference FLOPs and measured bytes made % of roof fall as kernels got
  faster.
- **2026-11-25 The ncu full digest advises the hypothesis; a second tuning round only for a large lever.** A second
  round needs an unaddressed ncu rule with an estimated speedup of at least 30% and a kernel below 80% of roof; at
  most two rounds; keep a version only if it is faster. Who: Emre asked for it; the 30%/80% thresholds were
  proposed by Claude and may be adjusted.
- **2026-11-25 Develop at the graded sizes S and M only; report at L.** No code or tests for sizes the manifest
  never produces. Who: Emre (L from the supervisor's protocol). Why: what is graded is what matters, and some
  development machines cannot run more.
- **2026-11-25 Precision `fp32-if-allowed` everywhere.** Who: supervisor's protocol (`docs/sample_sc_triton.md`).
- **2026-11-25 Grading seal off on the student cluster's compute nodes only.** Who: Emre. Why: AppArmor blocks the
  user namespaces the seal needs there.
- **2026-11-25 Library rule as shipped: CuPy for host-level library work, declared in a `Library:` line.**
  laplacian_stencil_3d keeps `cupy.sum` for its final fold; a Triton fold kernel was declined. Who: Emre.
- **2026-11-25 The reviewer runs automatically after the implementer.** Then a fix round for the kernels that need
  it, a re-review of only those, and the merge. Who: Emre. Why: no batch merges unreviewed, and waiting for a
  manual start wasted time.
- **2026-11-25 Euler CPU baseline: 48 cores per kernel.** Who: supervisor accepted it in place of a full socket.
  Our job sets `judge.cpu_slots_per_node` to 1 so a kernel uses all 48 (otherwise one NUMA domain, 16 cores).
- **2026-11-28 Move to HPCAgent-Bench 1.0.5; compare only 1.0.5 runs.** Who: supervisor. Why: 1.0.5 makes the child
  clock the default, and rows of different clocks are never pooled.
- **2026-11-28 Euler baseline follows the supervisor's 1.0.5 recipe** (PyPI install, 48 cores of one socket, one
  job for all kernels) plus `-p L -d fp32-if-allowed -r 20`. Who: supervisor's recipe; the flags by Emre and Claude
  from the protocol (confirmation pending, see STATUS.md).
- **2026-11-29 `main` of `emirtom/HPCAgent-Bench` is the shared base on 1.0.5.** The pre-v1.0.0 scientific Triton
  kernels and helpers that were on `main` are archived (branch `archive-main-pre-v1.0.5`, tag
  `archive/main-pre-v1.0.5`), not merged. Who: Emre. Why: one clean, released base for several groups, and a full
  pool for the pipeline and for the pipeline-versus-plain-LLM experiment.
- **2026-11-29 Shared memory lives in `docs/triton_pipeline/`.** Batch reports, known issues, status and decisions
  are versioned; per-person settings live in a git-ignored `site.env`. Who: Emre. Why: several people and their
  Claude sessions need the same context, and Claude's own memory is per machine.
- **2026-11-29 Claims are one file per batch in `docs/triton_pipeline/claims/`, not a table in STATUS.md.** `todo.sh`
  leaves claimed kernels out of the pool. Who: the pipeline group. Why: two people claiming at once edited the same
  table lines and got a merge conflict; separate files never conflict, and a rejected push still shows who was first.
