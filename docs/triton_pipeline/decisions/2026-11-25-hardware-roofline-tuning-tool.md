# The hardware roofline is the tuning tool

Date: 2026-11-25

Measured executed FLOPs, DRAM and L2 bytes against ceilings measured on this GPU (`gpu.json`); the reference FLOP
formula only adds "ref GFLOP/s". Who: Emre. Why: we tune for this GPU; the earlier mix of reference FLOPs and measured
bytes made % of roof fall as kernels got faster.
