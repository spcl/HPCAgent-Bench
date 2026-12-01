---
name: triton-batch
description: Continue the Triton kernel implementation - pick and claim the next batch of scientific kernels, run kernel-implementer, then kernel-reviewer, a fix round, and prepare the merge into main. Use when the user says "continue implementation", "next batch", "implement <kernels>", or runs /triton-batch [kernels].
---

# Triton batch workflow

Arguments: optional comma-separated kernel names. Without them, pick the batch yourself (step 3).

1. **Read the shared state** in `docs/triton_pipeline/`: STATUS.md (done, next, open questions), `claims/`,
   `decisions/` and `known-issues/` (one file each). They override anything you remember from elsewhere. Work from an up-to-date
   `main` (`git fetch` and compare; tell the user if their checkout is behind).

2. **Check the setup.** `T=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/helpers/scripts/triton_pipeline`;
   `bash -c 'source $T/site.sh && env | grep ^PIPELINE_'` must print `PIPELINE_ROOT`. If it fails, walk the user
   through "First-time setup" in `$T/README.md` and stop until the smoke check passes.

3. **Pick the batch** (3 to 6 kernels, one dwarf if possible) from `$T/todo.sh` and STATUS.md "Next", leaving out:
   claimed kernels (`todo.sh` already leaves them out; pull `main` first so its claims are current); kernels
   whose NumPy reference does linear algebra through BLAS (`@`, `np.dot`, `np.matmul`, `np.linalg`, `einsum`
   contractions) while `known-issues/no-openblas-student-cluster.md` is open;
   sparse-input kernels while STATUS.md lists sparse probe support as not done. Name the batch after its dwarf
   with a running number (`sg2`, `dla1`, ...; check `docs/triton_pipeline/reports/` and `claims/` for used names).
   Show the user the batch and the reason for each choice, and wait for their OK.

4. **Claim it.** Write `docs/triton_pipeline/claims/<batch>.md` in the format of `claims/README.md` (kernels, the
   user's name or handle, branch `triton-<batch>`, today's date), commit "Claim Triton batch <batch>" on `main` and,
   with the user's OK, push it right away. If the push is rejected, pull, rerun `todo.sh`, and pick again if any
   kernel was taken.

5. **Implement.** Launch the `kernel-implementer` agent (it runs in its own worktree) with: the batch name, the
   kernel list, the base commit (`main` HEAD SHA), the branch name `triton-<batch>`, and the instruction to write
   the report to `docs/triton_pipeline/reports/<batch>.md` on that branch. One batch per person at a time: the
   cluster allows 3 submitted jobs and 4 GPUs per user.

6. **Review, immediately.** When the implementer finishes, launch `kernel-reviewer` on the batch branch against the
   base commit, without asking. Give the user the implementer's results and the review verdicts together.

7. **Fix round.** Send the kernels marked "fix" back to the implementer (continue the same agent), then re-review
   only those. Kernels marked "reject" are dropped from the batch and removed from its claim file.

8. **Prepare the merge.** On the batch branch: pre-commit on the changed files, `tests/test_triton_library_rule.py`,
   `tests/test_triton_module_state.py`, `tests/test_npbench_triton_references.py` (at most 4 workers). Then delete
   the claim file, add a file to `decisions/` for anything the user decided during the batch (with the reason) and
   to `known-issues/` for each new problem. Touch STATUS.md only if the plan changed: the done list is
   `todo.sh --done` and the report is `reports/<batch>.md`. Merge the batch branch into `main` and push only with
   the user's OK; never force-push `main`.

Rules that are easy to forget: no state between calls; never restore, read or copy upstream's Triton kernels (any
version or the archive branch); every number comes from a ledger or `canon.db` row; only 1.0.5 runs are compared;
a refused command is reported, never routed around.
