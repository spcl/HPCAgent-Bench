# Keep the full pipeline for every kernel

Date: 2026-11-23

Baseline commit, hardware roofline plus one hypothesis, one tuning round, harness comparison, review. Scale it with
shared scripts, batching and parallelism, not by dropping steps. Who: Emre, after the laplacian_stencil_3d pilot. Why:
the pilot's kernel was good, and a lighter process was not.
