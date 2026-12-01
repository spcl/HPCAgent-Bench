# `job baseline` splits a task unevenly when its cores don't fill whole NUMA domains

Status: open

- **What happens:** `jobs.task_slots()` forks one worker per NUMA domain the task's cores touch, and each worker gets
  whichever of the task's cores lie in its domain. It never rebalances them, and no setting turns it off.
- **Evidence:** on a shared Euler node, 48 cores came back as `1-4,12-49,58-63` (job 22376526), which gave workers
  of 8/16/16/8 threads. Another run touched 6 domains on two sockets, which gave 2 to 16 threads. Each kernel was
  timed on whichever worker took it.
- **Why it matters:** the supervisor's `cpu_baseline.sbatch` assumes exclusive nodes, where every domain is full. A
  guest on Euler's public share can't get those (48-core cap, nodes with 2×64 or 2×96 cores).
- **What we do:** the Euler job doesn't use `job baseline`. It runs `run-framework` per kernel on all 48 cores, into
  the same `canon.db` and `cpu-numba` label (commit `cac4fdb02`). The supervisor accepted 48 cores.
- **Open:** whether the protocol means one NUMA domain (16 cores on EPYC 7742) or a socket per kernel. The code
  does the former, the sample's text says the latter.
