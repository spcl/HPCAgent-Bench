# The pipeline applies its hypotheses one after another, each to the kernel the previous one produced

Date: 2026-12-03

Replaces the "several hypotheses per round" parts of 2026-12-03-experiment-best-of-10-vs-pipeline.md, which read
"multiple hypotheses" as several ideas tried side by side; the rest of that decision stands.

Per kernel the pipeline runs a chain: kernel 0, measure and profile (roofline, ncu digest), one hypothesis, a new
kernel, measure and profile, the next hypothesis, and so on. A new version that is correct and faster becomes the
base for the next hypothesis; otherwise the previous kernel stays and the failed idea, with its result, goes into the
next prompt so it is not proposed again. A chain stops when its budget of about 10 measured versions is used (as many
as best of 10), when the kernel is close to the roofline, or when the model has no new idea. Who: Emre. Why: this is
how the pipeline was meant to work (hypothesis, kernel, hypothesis, better kernel); it extends the one hypothesis per
round of 2026-11-25-ncu-digest-and-second-round.md to more rounds.

- **Batches stay.** The kernels of a batch run their chains side by side, one step at a time: each step puts every
  unfinished kernel's new version into one cluster job, so a batch needs about as many GPU jobs as steps.
- **Ablation:** a blind chain, the same loop without the roofline and ncu data (only "your kernel took X ms, make it
  faster"), replaces the one-against-several ablation. Pipeline against blind chain shows what the profiler guidance
  adds; blind chain against best of 10 shows what iterating adds.
