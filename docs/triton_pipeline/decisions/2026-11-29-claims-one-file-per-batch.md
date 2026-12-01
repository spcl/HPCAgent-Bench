# Claims are one file per batch in `docs/triton_pipeline/claims/`, not a table in STATUS.md

Date: 2026-11-29

`todo.sh` leaves claimed kernels out of the pool. Who: the pipeline group. Why: two people claiming at once edited the
same table lines and got a merge conflict; separate files never conflict, and a rejected push still shows who was first.
