# Triton kernel pipeline: team guide

We are building a profiler-guided kernel optimization tool and the research paper around it. Its first use is
writing and tuning our own Triton kernel for every scientific-computing kernel of HPCAgent-Bench on an RTX 5060 Ti:
implement, measure, place on the hardware roofline, state one bottleneck hypothesis from the ncu digest, tune,
review. The longer-term goal is to make one kernel as easy as one call to an LLM through an API.

This folder is the project's shared memory. Every person and every Claude session starts here, and every change
that moves the project updates it in the same commit. Each record is its own file (a claim, a decision, an issue, a
report), so people working in parallel add files instead of editing the same lines, and merges do not conflict.

| file | what it holds | who updates it |
|---|---|---|
| [STATUS.md](STATUS.md) | what is next, open questions, workstreams; the done and open lists come from `todo.sh` | whoever changes the plan |
| [claims/](claims/README.md) | who works on which kernels: one file per batch | the batch, when it starts and ends |
| [decisions/](decisions/README.md) | one file per decision: date, who decided and why; append only | whoever made or relayed it |
| [known-issues/](known-issues/README.md) | one file per harness or cluster problem: evidence, workaround, status | whoever hits one |
| `reports/` | one report per batch, written by `kernel-implementer`, checked by `kernel-reviewer` | the batch |
| `archive/` | earlier work kept as a starting point only | rarely |

Tools and their reference: [`helpers/scripts/triton_pipeline/README.md`](../../helpers/scripts/triton_pipeline/README.md).
Agent instructions: [`.claude/agents/kernel-implementer.md`](../../.claude/agents/kernel-implementer.md) and
[`kernel-reviewer.md`](../../.claude/agents/kernel-reviewer.md). The batch workflow as one command:
[`.claude/skills/triton-batch/SKILL.md`](../../.claude/skills/triton-batch/SKILL.md).

## Getting started

1. Clone `emirtom/HPCAgent-Bench`, set it up as in `CONTRIBUTING.md`, and do the per-person setup in the tools
   README (ssh alias, `site.env`, `deploy_tools.sh`, smoke check).
2. Read STATUS.md, then skim `decisions/` and `known-issues/`.
3. Create your own branch from `main` (below) and work there.

To implement kernels, open Claude Code in the repository and say "continue implementation" or run `/triton-batch`
(optionally with kernels: `/triton-batch hotspot,srad`). It reads this folder, picks and claims a batch, runs the
implementer and the reviewer, and brings the batch back to you for the merge.

## Branches

- `main` is the shared base: always on a released HPCAgent-Bench (now 1.0.5), always passing pre-commit and the
  Triton tests. Never force-push it and never rewrite its history.
- Everyone works on their own branch from `main`, named `<name>/<topic>` (for example `emre/pipeline-api`).
  Batches use `triton-<batch>` branches, created by the batch workflow.
- Merge back into `main` when a piece of work is done and checked: rebase on or merge the latest `main` first, run
  pre-commit on the changed files and the focused tests, and add a file to `decisions/` or `known-issues/` if
  something was decided or found (update STATUS.md only if the plan changed). A pull request is welcome for anything others depend on.
- Moving `main` to a new HPCAgent-Bench release is one person's job at a time; announce it, since all
  measurements before it stop being comparable.
- Earlier work stays reachable: `archive-main-pre-v1.0.5` (branch and tag `archive/main-pre-v1.0.5`) holds the
  pre-v1.0.0 scientific Triton kernels and helpers that were on `main` until 2026-11-29.

## Working in parallel

- **Claim before you start.** Add `claims/<batch>.md` naming your kernels and push it to `main` before a batch
  starts, so two people never write the same kernel; `todo.sh` then leaves them out for everyone. Delete the file
  when the batch is merged or dropped. One file per batch means two claims never conflict; a rejected push means
  someone claimed first. Details in [claims/README.md](claims/README.md).
- **Cluster limits are per person:** at most 3 submitted jobs and 4 GPUs. Each person has their own cluster folder
  (`PIPELINE_ROOT`) and ledger, so measurements never collide; quote numbers with the ledger they came from.
- **Comparable numbers only.** Results from different HPCAgent-Bench releases, timing clocks or GPUs are never
  compared. Every reported number must come from a ledger row or a `canon.db` row.

## Shared memory instead of private memory

Claude Code's own memory lives on one person's machine and is not shared. Anything the team needs goes into this
folder instead: a decision as a new file in `decisions/` (with the reason), a problem as a new file in
`known-issues/`, a change of plan into STATUS.md. Personal memory keeps only personal preferences. When you tell Claude something the team should
know, ask it to record it here.
