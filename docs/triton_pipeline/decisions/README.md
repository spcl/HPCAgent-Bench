# Decisions

One decision per file, `YYYY-MM-DD-<short-slug>.md`, so two branches that each record a decision never conflict.
The date prefix keeps them in order.

```markdown
# <The decision, as one sentence>

Date: 2026-11-30

<What was decided, in a few sentences.> Who: <who decided or relayed it>. Why: <the reason>.
```

- **Append only.** Never edit or delete a decision. To change one, add a new file that names the old one
  ("Replaces 2026-11-25-...") and says why.
- Record a decision in the same commit as the change it causes.
