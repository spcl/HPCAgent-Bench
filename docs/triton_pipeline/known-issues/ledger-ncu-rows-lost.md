# Baseline ncu rows missing from the ledger (sg1)

Status: open

- **What happens:** `roofline.py report` showed `-` for DRAM bytes and FLOP/B at sg1's baseline SHA 2b779a756 for
  jacobi_1d, jacobi_2d, heat_3d and fdtd_2d. The report script is fine: the ledger has no ncu row for that SHA at all
  (local copy and cluster both hold one ncu row per kernel, for the tuned SHA only). The ncu step did run: its
  per-launch lines reached the job output, and the implementer computed the baseline percentages by hand from them
  (in `sg1.md`). The implementer's note that the rows exist and `roofline.py` fails to parse them is wrong.
- **Likely cause (unverified):** `gpu_run.sh` appends RESULT lines to the ledger through an asynchronous process
  substitution, `tee >(grep | sed >>LEDGER)`. The script doesn't wait for it, and `ncu:M` was the last step. When the
  script exits, srun ends the step and may kill the writer before the line lands. These baseline RESULT lines were
  large (40-248 launches each), which makes losing that race more likely.
- **Fix (applied 2026-11-25, local + cluster tools dir, uncommitted):** `gpu_run.sh` now writes each RESULT row in
  the pipeline itself (a `while read` loop), so the script can't exit before the row is written. Checked with
  `bash -n`, a local run with a 51 KB final row, and pre-commit. Not yet confirmed by a cluster run. sg1's four
  baseline rows are still missing; re-running `ncu:M` at 2b779a756 would fill them.
