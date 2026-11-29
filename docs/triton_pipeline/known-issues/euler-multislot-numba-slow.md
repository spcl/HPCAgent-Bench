# Multi-slot mode makes some Numba kernels very slow on a shared Euler node

Status: open

- **What happens:** `judge.cpu_slots_per_node` defaults to one slot per NUMA domain the job's cores touch. In that
  mode, `run-framework -f numba` timed conv_2d at S at ~23.5–23.9 ms, but at 0.53 ms with a single slot. reduce_2d
  was ~0.22 ms either way, so only some kernels are affected.
- **Evidence:** diagnostic job 22381535 on Euler, EPYC 7742, 48 cores over 3 NUMA domains (cores 32–63, 96–111).

  | setting | reduce_2d | conv_2d |
  |---|---|---|
  | 48 threads, default slots (3) | 0.221 ms | 23.919 ms |
  | 48 threads, `HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1` | 0.222 ms | 0.528 ms |
  | 16 threads, default slots (3) | 0.389 ms | 23.520 ms |

  Plain Numba outside the harness (job 22381040) is fast at 48 threads: a 64K-float `prange` sum took 0.027 ms.
- **Ruled out:** plain thread oversubscription. 16 threads under default slots are just as slow.
- **Not identified:** the exact mechanism. Candidates in multi-slot mode: the timed child's core narrowing, its NUMA
  memory binding (`native_call.bind_memory`), or a thread-team size (`languages.grading_ncores` = cores / slots) that
  doesn't match the 48-thread OpenMP/Numba team. Pinning it down needs a few more Euler jobs, each switching one of
  these off.
- **What we do:** `euler_cpu_baseline.sbatch` sets `HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1` (commit `5a21365bd`).
- **NOT FIXED in the real job:** the S test with that setting (job 22384095, 48 cores = 39 on socket 0 + 9 on
  socket 1, `cpu_slots_per_node=1` confirmed in binding.txt) validated all 8 but stayed slow. conv_2d took 34.7 ms
  (0.53 ms in the diagnostic); the others took 7.5–53 ms, and only reduce_2d (0.24 ms) was fine. Untested
  differences between the diagnostic and the job: the job passes `-e --canon-db <db> --canon-run cpu-numba`
  (recording mode, maybe another code path), and runs 8 kernels in sequence (conv_2d 6th, not 2nd).
- **Next step:** in one Euler job, run conv_2d at S with slots=1 both with and without
  `--canon-db/--canon-run/-e`, and as the first kernel versus after the others. Don't run L until S times are sane.
