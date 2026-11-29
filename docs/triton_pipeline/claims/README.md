# Claims

A claim says "these kernels are being worked on; do not take them". One file per batch, `<batch>.md`, so two
people claiming at the same time never edit the same file:

```markdown
# sg2

- kernels: hotspot, hotspot_3d, srad
- who: <your name or GitHub handle>
- branch: triton-sg2
- since: 2026-11-30
```

- **Claim before you start:** add the file, commit "Claim Triton batch <batch>" on `main` and push it right away. If
  the push is rejected, pull: someone else claimed first, so check `todo.sh` again before picking.
- **Release when done:** delete the file in the commit that merges the batch into `main`, or in its own commit when
  the batch is dropped. Release a single kernel by removing it from the `kernels:` line.
- `helpers/scripts/triton_pipeline/todo.sh` leaves claimed kernels out of the pool (`--all` lists them too, marked
  with their batch). The `kernels:` line is what it reads: comma-separated kernel folder names, as `todo.sh` prints
  them.
- A claim older than about two weeks with no activity on its branch may be asked about and released.
