# Triton framework can't copy bf16 inputs to the GPU

Status: fixed upstream in 1.0.6 (not in 1.0.5)

- **Fixed upstream in 1.0.6 (not in 1.0.5):** issue #278 closed; inputs via `to_torch`, outputs via `from_torch`.

- **What happens:** every Triton run at bf16 (`preset:S:bf16` in our batch steps) fails before the kernel runs:
  `TypeError: can't convert np.ndarray of type ml_dtypes.bfloat16`. Found in batch sg1 (2026-11-25), all six kernels;
  it reproduces locally too, so it's not cluster-specific.
- **Cause:** the input copy in `hpcagent_bench/frameworks/triton_framework.py:108` (unchanged from v1.0.0) is
  `torch.from_numpy(np.asarray(arr)).to("cuda")`. NumPy has no bfloat16 of its own; the harness gets it from
  `ml_dtypes`, and `torch.from_numpy` only accepts NumPy's built-in dtypes. fp32/fp64 are unaffected. The fp8 types
  also come from `ml_dtypes`, so they very likely fail the same way (not tested).
- **Fix (not applied, it's a shared harness file):** pass the raw 16 bits to torch and relabel them:
  ```python
  a = np.asarray(arr)
  if a.dtype.name == "bfloat16":
      return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16).to("cuda")
  return torch.from_numpy(a).to("cuda")
  ```
  (Converting through fp32, then `.to(torch.bfloat16)`, also works but costs an extra cast.)
- **Impact:** no bf16 numbers for any batch. Reported results use fp32-if-allowed, so nothing reported is affected.
- **Reported upstream:** https://github.com/spcl/HPCAgent-Bench/issues/278 (2026-11-28), still present on main @ 0532e1801.
  Suggested fix there: reuse `harness/kernelbench_adapter.to_torch`.
