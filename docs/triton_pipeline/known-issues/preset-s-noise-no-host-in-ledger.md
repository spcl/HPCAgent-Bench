# Preset S timings swing widely between runs; the ledger doesn't record the node

Status: open

- **What happens:** S is almost all host launch time, and it swings far more than the 3-12% first assumed.
  laplacian_stencil_3d at the same SHA (9407ded0c) gave S 1.520 ms, then 0.626 / 0.637 / 0.653 ms in a later job;
  jacobi_2d's unchanged code gave 1.60 to 2.29 ms. M stays within about 2%.
- **Likely cause (unverified):** there are four 5060 Ti nodes (studgpu-node01/09/17/25), 8 GPUs and 28 cores each,
  so up to 8 jobs share a host CPU; and the ledger rows carry no host name, so runs on different nodes or under
  different load can't be told apart.
- **To do:** record the host (and maybe the load) in every ledger row (`parse_harness.py`), repeat S runs, and treat
  S speedups as rough. M is the reliable preset.
