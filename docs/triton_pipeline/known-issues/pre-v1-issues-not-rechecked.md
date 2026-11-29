# From the pre-v1.0.0 base, not rechecked on v1.0.0

Status: open

- laplacian `datatype(...)` crash at low precision.
- Conflict between precision.py and numerical_validation.md on fp16/bf16 accumulation.
- fp16/fp8 overflow of laplacian's kinetic energy (`ekin`).
- Tests passing the preset as a string (`test.py:270`, 59 failures).
- `run-framework` ignoring `conditioning_atol` (rk45 `default` preset failed).
