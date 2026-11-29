# HPCAgent-Bench: Triton kernel pipeline fork

Repository conventions (layout, setup, tests, style, commits) are in `CONTRIBUTING.md`.

Work on the Triton kernel pipeline starts in `docs/triton_pipeline/`: `README.md` (team workflow and branches),
`STATUS.md` (state, next steps), `claims/` (who works on which kernels), `DECISIONS.md` (dated decisions with
reasons) and `known-issues.md`. Read them before pipeline or kernel work, and update them in the same commit as any
change of state, decision or newly found issue: they are the team's shared memory, since Claude's own memory stays on one machine.

"Continue implementation" means the `/triton-batch` skill (`.claude/skills/triton-batch/SKILL.md`). Tools and the
per-person cluster settings (`site.env`) are described in `helpers/scripts/triton_pipeline/README.md`.
