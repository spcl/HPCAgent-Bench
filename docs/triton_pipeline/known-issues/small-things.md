# Small things

Status: open

- **Dangling docs reference:** `docs/triton_authoring.md` names `atax_triton.py` as the example to start from, but it
  was removed with the other shipped baselines on our branch (commit `ba3ee0eae`).
- **Flaky smoke test:** `tests/test_smoke.py::test_a_py_binding_judge_accepts_the_njit_reference_against_the_numba_baseline`
  failed once under `pytest -n 4` on a development machine, and passed when run alone.
