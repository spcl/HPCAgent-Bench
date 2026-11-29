# Euler guest jobs stopped starting (2026-11-25 afternoon)

Status: open

- **What happens:** from 14:25 on, every job (48 cores or fewer, with or without `--constraint=EPYC_7742`, limits of
  1 h down to 5 min) stayed `PENDING (Priority)` with no estimated start, at priority 1 and fair share 0 (guest on
  the public share), even though `normal.4h` had idle EPYC_7742 nodes. Earlier jobs that day started in 2–4 min.
- **What we do:** batches compare GPU versions only; the reported CPU baseline waits for Euler. Since 1.0.5 the
  Euler job follows the supervisor's recipe (one job, 48 cores of one socket); Euler's Slurm was also down then.
