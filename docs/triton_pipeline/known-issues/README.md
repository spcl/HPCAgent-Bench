# Known issues

Harness and cluster problems found while running the Triton pipeline, one per file, `<short-slug>.md`, so two
branches that each find a problem never conflict. Most are outside our Triton files, so they could be reported to
the supervisor or upstream. Paths like `$PIPELINE_ROOT` are per person (`helpers/scripts/triton_pipeline/site.sh`).
Refer to an issue by its file name, never by a number.

```markdown
# <What goes wrong, as one sentence>

Status: open | worked around | resolved in <version or commit> | fixed upstream in <version>

- **What happens:** ...
- **Evidence:** job IDs, commands, error text, numbers.
- **What we do:** the workaround, if any.
- **Open:** what is still unknown or undecided.
```

Update the status line when it changes; keep the history of what was tried in the file.
