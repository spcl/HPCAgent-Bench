# Decisions and known issues are one file each; STATUS.md keeps only the plan

Date: 2026-11-29

`DECISIONS.md` and `known-issues.md` become the folders `decisions/` and `known-issues/`, one file per entry, named
by date and slug or by slug instead of a number. The done and open kernel lists come from `todo.sh --done` and
`todo.sh` instead of a table in STATUS.md. Extends 2026-11-29-claims-one-file-per-batch. Who: the pipeline group.
Why: branches that each record something add separate files and never conflict; numbered issues could be numbered
twice by two branches.
