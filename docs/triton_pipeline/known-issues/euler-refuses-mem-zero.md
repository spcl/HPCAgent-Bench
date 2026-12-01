# Euler refuses `--mem=0`, which a repo rule requires

Status: open

- **What happens:** Euler's submit filter rejects any per-node memory request ("Requesting memory by node is not
  supported. Use --mem-per-cpu."), even when the command line also passes `--mem-per-cpu`. The `mem-zero` rule in
  `helpers/scripts/checks/check_repo_rules.py` requires `#SBATCH --mem=0` in every batch script.
- **What we do:** a named exemption for `euler_cpu_baseline.sbatch`, with a test (commit `b0937c0a1`).
