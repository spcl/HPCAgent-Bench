#!/usr/bin/env python3
"""
Parse NVIDIA Nsight Compute (`ncu --set roofline --page raw --csv`) exports
for multiple HPCAgent-Bench benchmarks and generate:
  1. An end-to-end log-log Roofline plot (.png and .pdf) aggregating all
     subkernel calls per benchmark operation (`--mode sum`, default)
  2. An end-to-end summary CSV (`<out-prefix>.csv`)
  3. A per-subkernel breakdown CSV (`<out-prefix>_subkernels.csv`)

Supports CUDA 12.x and CUDA 13.x / Blackwell (CC 12.0/12.1) Nsight Compute metrics,
sidecar `.meta.json` subkernel manifests, and multi-implementation grouping
(ready for comparing Triton vs. library baselines later).

Designed to live in `<PROJECT_ROOT>/rooflining/plot_roofline.py`.

Usage:
    python rooflining/plot_roofline.py --input-dir results/ncu_roofline_6967 --out-prefix results/roofline_e2e
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TIME_TO_SEC = {
    "ns": 1e-9,
    "nsecond": 1e-9,
    "us": 1e-6,
    "usecond": 1e-6,
    "ms": 1e-3,
    "msecond": 1e-3,
    "s": 1.0,
    "second": 1.0,
}

BYTES_TO_B = {
    "byte": 1.0,
    "bytes": 1.0,
    "b": 1.0,
    "kbyte": 1e3,
    "kb": 1e3,
    "mbyte": 1e6,
    "mb": 1e6,
    "gbyte": 1e9,
    "gb": 1e9,
    "tbyte": 1e12,
    "tb": 1e12,
}

FREQ_TO_HZ = {
    "cycle/second": 1.0,
    "cycle/s": 1.0,
    "hz": 1.0,
    "cycle/msecond": 1e3,
    "khz": 1e3,
    "cycle/usecond": 1e6,
    "mhz": 1e6,
    "cycle/nsecond": 1e9,
    "ghz": 1e9,
}

COUNT_SCALE = {
    "": 1.0,
    "inst": 1.0,
    "op": 1.0,
    "flop": 1.0,
    "kinst": 1e3,
    "kop": 1e3,
    "kflop": 1e3,
    "minst": 1e6,
    "mop": 1e6,
    "mflop": 1e6,
    "ginst": 1e9,
    "gop": 1e9,
    "gflop": 1e9,
}


@dataclass
class SubkernelLaunchRecord:
    benchmark: str
    implementation: str
    launch_idx: int
    subkernel_name: str
    time_s: float
    flops: float
    insts: float
    dram_bytes: float
    weight: float = 1.0
    precision: str = "fp32"


@dataclass
class KernelRooflinePoint:
    name: str
    implementation: str
    subkernels: List[str]
    launches: int
    time_s: float
    ops: float
    op_kind: str
    dram_bytes: float
    ai_op_per_byte: float
    perf_gops: float
    bw_gbs: float
    roof_gops: float
    pct_of_roof: float
    bottleneck: str
    category: str = "unknown"
    precision: str = "fp32"
    resolved_dtype: str = "float32"
    full_call_time_s: Optional[float] = None
    w_alg: Optional[float] = None
    b_min_bytes: Optional[float] = None
    alg_op_kind: Optional[str] = None
    alg_ai_op_per_byte: Optional[float] = None
    alg_gops: Optional[float] = None
    alg_roof_gops: Optional[float] = None
    alg_pct_of_roof: Optional[float] = None
    mem_traffic_amp: Optional[float] = None
    work_amp: Optional[float] = None
    inst_per_int_op: Optional[float] = None
    launch_overhead_ratio: Optional[float] = None
    wall_time_source: str = ""
    triage_diagnosis: str = ""
    model_rationale: str = ""
    device_time_s_for_launch: Optional[float] = None
    model_scope: str = ""


def find_repo_root() -> Optional[Path]:
    """Resolve project root assuming `rooflining/` is one level below `<PROJECT_ROOT>`."""
    script_dir = Path(__file__).resolve().parent
    one_level_up = script_dir.parent

    if (one_level_up / "pyproject.toml").is_file() or (one_level_up / "hpcagent_bench").is_dir():
        return one_level_up

    for start in (script_dir, Path.cwd()):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() or (candidate / "hpcagent_bench").is_dir():
                return candidate

    return None


def resolve_repo_relative_path(raw_path: str, repo_root: Optional[Path], must_exist: bool = False) -> str:
    """Resolve relative paths cleanly whether invoked from `rooflining/` or `<PROJECT_ROOT>/`."""
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return str(p)
    if p.exists():
        return str(p.resolve())
    if repo_root is not None:
        repo_cand = repo_root / p
        if repo_cand.exists() or not must_exist:
            return str(repo_cand.resolve())
    return str(p.resolve())


def parse_number(val: str) -> float:
    """Parse ncu CSV numeric strings (handling commas, empty cells, or N/A)."""
    if val is None:
        return 0.0
    s = val.strip().replace(",", "")
    if not s or s.lower() in {"n/a", "nan", "none", "-"}:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def scale_by_unit(value: float, unit: str, table: Dict[str, float], default: float = 1.0) -> float:
    u = (unit or "").strip().lower()
    return value * table.get(u, default)


def read_ncu_raw_csv(csv_path: str) -> Tuple[List[str], Dict[str, str], List[Dict[str, str]]]:
    """
    Read an `ncu --page raw --csv` file.
    Skips any leading `==PROF==` or `==ERROR==` lines before the CSV header.
    """
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        lines = [ln for ln in f if not ln.startswith("==")]

    if len(lines) < 3:
        return [], {}, []

    reader = csv.reader(lines)
    headers = [h.strip() for h in next(reader)]
    units_row = [u.strip() for u in next(reader)]
    units = {h: (units_row[i] if i < len(units_row) else "") for i, h in enumerate(headers)}

    rows: List[Dict[str, str]] = []
    for raw in reader:
        if not raw or len(raw) < 2:
            continue
        row = {headers[i]: (raw[i].strip() if i < len(raw) else "") for i in range(len(headers))}
        rows.append(row)

    return headers, units, rows


def extract_base_kernel_name(raw_name: str) -> str:
    """
    Strip C++ return types, namespaces, template arguments `<...>`, and
    parameter lists `(...)` from a demangled GPU kernel signature so it matches
    `ncu`'s `--kernel-name-base function` and `discover_kernels.py` names.
    """
    s = (raw_name or "").strip()
    if not s:
        return s

    # 1. Normalize anonymous namespace tokens (including ncu's truncated `unnamed>::`).
    s = re.sub(r"<?unnamed>::|\(anonymous namespace\)::", "", s)

    # 2. Strip trailing parameter list `(...)` matching from the end.
    if s.endswith(")"):
        depth = 0
        param_start = -1
        for i in range(len(s) - 1, -1, -1):
            ch = s[i]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    param_start = i
                    break
        if param_start > 0:
            s = s[:param_start].strip()

    # 3. Strip template argument list `<...>` from the first `<` (resilient to
    # unbalanced `>` inside ncu-demangled lambda signatures).
    if "<" in s:
        s = s.split("<", 1)[0].strip()

    # 4. Strip leading return type / qualifiers and namespace prefixes.
    if "::" in s:
        s = s.rsplit("::", 1)[-1].strip()
    if " " in s:
        s = s.rsplit(" ", 1)[-1].strip()

    return s


def _read_metric_total(
    row: Dict[str, str],
    units: Dict[str, str],
    metric_name: str,
    time_s: float,
    cycles_avg: float = 0.0,
) -> float:
    """
    Read an executed counter whether formatted directly, as `.sum`,
    as `.sum.per_second * time_s`, or as `.sum.per_cycle_elapsed * cycles_avg`
    (the format exported by `ncu --set roofline` on CUDA 13.x / Blackwell).
    """
    if metric_name in row:
        val = parse_number(row.get(metric_name, "0"))
        if val > 0:
            u = (units.get(metric_name, "") or "").lower()
            if "/second" in u or "/s" in u:
                base_u = u.split("/")[0]
                return scale_by_unit(val, base_u, COUNT_SCALE, 1.0) * time_s
            if "/cycle" in u:
                base_u = u.split("/")[0]
                return scale_by_unit(val, base_u, COUNT_SCALE, 1.0) * cycles_avg
            return scale_by_unit(val, u, COUNT_SCALE, 1.0)

    sum_col = f"{metric_name}.sum"
    if sum_col in row:
        val = parse_number(row.get(sum_col, "0"))
        if val > 0:
            return scale_by_unit(val, units.get(sum_col, ""), COUNT_SCALE, 1.0)

    rate_col = f"{metric_name}.sum.per_second"
    if rate_col in row and time_s > 0:
        rate_val = parse_number(row.get(rate_col, "0"))
        if rate_val > 0:
            u = (units.get(rate_col, "") or "").lower().split("/")[0]
            return scale_by_unit(rate_val, u, COUNT_SCALE, 1.0) * time_s

    cyc_col = f"{metric_name}.sum.per_cycle_elapsed"
    if cyc_col in row and cycles_avg > 0:
        cyc_val = parse_number(row.get(cyc_col, "0"))
        if cyc_val > 0:
            u = (units.get(cyc_col, "") or "").lower().split("/")[0]
            return scale_by_unit(cyc_val, u, COUNT_SCALE, 1.0) * cycles_avg

    return 0.0


def extract_row_metrics(
    row: Dict[str, str],
    units: Dict[str, str],
    precision: str = "fp32",
) -> Tuple[str, float, float, float, float, Optional[float], Optional[float]]:
    """
    Extract (kernel_name, time_s, flops, thread_insts, dram_bytes, peak_gops_est, peak_gbs_est)
    for one kernel launch row.
    """
    k_name = row.get("Kernel Name", "<unknown>")

    # 1. Kernel duration (seconds) + SM/SMSP cycles
    # Cross-check against `sm__cycles_elapsed.avg / sm__cycles_elapsed.avg.per_second`
    # so merged multi-group CSVs with differing ms/us unit rows never introduce 1000x errors.
    t_col = "gpu__time_duration.sum"
    raw_time_s = scale_by_unit(parse_number(row.get(t_col, "0")), units.get(t_col, "ns"), TIME_TO_SEC, 1e-9)

    sm_cycles_avg = parse_number(row.get("sm__cycles_elapsed.avg", "0"))
    smsp_cycles_avg = parse_number(row.get("smsp__cycles_elapsed.avg", "0")) or sm_cycles_avg
    sm_freq_col = "sm__cycles_elapsed.avg.per_second"
    sm_hz = (
        scale_by_unit(parse_number(row.get(sm_freq_col, "0")), units.get(sm_freq_col, ""), FREQ_TO_HZ, 1.0)
        if sm_freq_col in row
        else 0.0
    )
    cyc_time_s = (sm_cycles_avg / sm_hz) if (sm_cycles_avg > 0 and sm_hz > 0) else 0.0

    if cyc_time_s > 0 and (raw_time_s <= 0 or max(raw_time_s / cyc_time_s, cyc_time_s / raw_time_s) > 1.5):
        time_s = cyc_time_s
    else:
        time_s = raw_time_s

    # 2. Floating-point operations (FLOPs) — supports CUDA 13.x Blackwell (`--set roofline`) & CUDA 12.x.
    # IMPORTANT: Never read `derived__sm__sass_thread_inst_executed_op_*fma_pred_on_x2` as executed FLOPs;
    # in `ncu --set roofline` that column holds hardware PEAK sustained FLOPs/cycle (e.g. 9216 FP32, 144 FP64).
    if precision == "fp64":
        unified_op = "op_fp64_pred_on"
        legacy_ops = ("dadd", "dmul", "dfma")
    elif precision == "fp16":
        unified_op = "op_fp16_pred_on"
        legacy_ops = ("hadd", "hmul", "hfma")
    else:
        unified_op = "op_fp32_pred_on"
        legacy_ops = ("fadd", "fmul", "ffma")

    flops = 0.0
    peak_inst_col = ""

    # 2a. Explicit add/mul/fma executed counters (`.sum`, `.sum.per_second`, or `.sum.per_cycle_elapsed * smsp_cycles`)
    for pfx in ("smsp__sass_thread_inst_executed_op", "sm__sass_thread_inst_executed_op"):
        cyc_for_pfx = smsp_cycles_avg if pfx.startswith("smsp__") else sm_cycles_avg
        add_val = _read_metric_total(row, units, f"{pfx}_{legacy_ops[0]}_pred_on", time_s, cyc_for_pfx)
        mul_val = _read_metric_total(row, units, f"{pfx}_{legacy_ops[1]}_pred_on", time_s, cyc_for_pfx)
        fma_val = _read_metric_total(row, units, f"{pfx}_{legacy_ops[2]}_pred_on", time_s, cyc_for_pfx)
        cand_peak = f"{pfx}_{legacy_ops[2]}_pred_on.sum.peak_sustained"
        if cand_peak in row and not peak_inst_col:
            peak_inst_col = cand_peak
        if (add_val + mul_val + fma_val) > 0:
            flops = add_val + mul_val + 2.0 * fma_val
            break

    # 2b. Unified `op_fpXX_pred_on` counters (if exported without separate add/mul/fma)
    if flops == 0.0:
        for pfx in ("sm__sass_thread_inst_executed", "smsp__sass_thread_inst_executed"):
            cyc_for_pfx = smsp_cycles_avg if pfx.startswith("smsp__") else sm_cycles_avg
            unified_base = f"{pfx}_{unified_op}"
            u_val = _read_metric_total(row, units, unified_base, time_s, cyc_for_pfx)
            cand_peak = f"{unified_base}.sum.peak_sustained"
            if cand_peak in row and not peak_inst_col:
                peak_inst_col = cand_peak
            if u_val > 0:
                # Only use `derived__smsp__...` (executed rate per cycle), never `derived__sm__...` (peak).
                smsp_fma_x2_col = f"derived__smsp__sass_thread_inst_executed_op_{legacy_ops[2]}_pred_on_x2"
                extra_fma = parse_number(row.get(smsp_fma_x2_col, "0")) * smsp_cycles_avg if (smsp_fma_x2_col in row and smsp_cycles_avg > 0) else 0.0
                flops = u_val + 0.5 * extra_fma
                break

    if flops == 0.0:
        for comb in (
            "sm__sass_thread_inst_executed_ops_fadd_fmul_ffma_pred_on",
            "smsp__sass_thread_inst_executed_ops_fadd_fmul_ffma_pred_on",
        ):
            cyc_for_pfx = smsp_cycles_avg if comb.startswith("smsp__") else sm_cycles_avg
            v = _read_metric_total(row, units, comb, time_s, cyc_for_pfx)
            if v > 0:
                flops = v
                break

    # 3. Total executed thread instructions (used only when the entire benchmark has 0 FP ops)
    thread_insts = 0.0
    for inst_col in (
        "sm__sass_thread_inst_executed",
        "smsp__sass_thread_inst_executed",
        "sm__inst_executed",
        "smsp__inst_executed",
    ):
        cyc_for_pfx = smsp_cycles_avg if inst_col.startswith("smsp__") else sm_cycles_avg
        v = _read_metric_total(row, units, inst_col, time_s, cyc_for_pfx)
        if v > 0:
            if inst_col.endswith("sm__inst_executed") or inst_col.endswith("smsp__inst_executed"):
                v *= 32.0
            thread_insts = v
            break

    if thread_insts == 0.0 and sm_cycles_avg > 0:
        # Fallback for `ncu --set roofline`, which exports warp-issue % of peak sustained
        # (`sm__inst_executed.avg.pct_of_peak_sustained_elapsed`) instead of raw `.sum`.
        inst_pct = parse_number(row.get("sm__inst_executed.avg.pct_of_peak_sustained_elapsed", "0"))
        peak_slots_per_cycle = parse_number(row.get("sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained", "0"))
        if inst_pct > 0 and peak_slots_per_cycle > 0:
            thread_insts = (inst_pct / 100.0) * peak_slots_per_cycle * sm_cycles_avg

    # 4. Theoretical Peak DRAM Bandwidth (GB/s) — needed early to validate DRAM BW units
    peak_gbs: Optional[float] = None
    dram_peak_col = "dram__bytes.sum.peak_sustained"
    dram_freq_col = "dram__cycles_elapsed.avg.per_second"
    if dram_peak_col in row and dram_freq_col in row:
        b_per_cycle = scale_by_unit(parse_number(row.get(dram_peak_col, "0")), units.get(dram_peak_col, "byte"), BYTES_TO_B, 1.0)
        dram_hz = scale_by_unit(parse_number(row.get(dram_freq_col, "0")), units.get(dram_freq_col, ""), FREQ_TO_HZ, 1.0)
        if b_per_cycle > 0 and dram_hz > 0:
            peak_gbs = (b_per_cycle * dram_hz) / 1e9

    # 5. DRAM traffic (bytes)
    dram_bytes = 0.0
    if "dram__bytes.sum" in row and parse_number(row.get("dram__bytes.sum", "0")) > 0:
        b_col = "dram__bytes.sum"
        dram_bytes = scale_by_unit(parse_number(row[b_col]), units.get(b_col, "byte"), BYTES_TO_B, 1.0)
    elif "dram__bytes_read.sum" in row or "dram__bytes_write.sum" in row:
        r_col = "dram__bytes_read.sum"
        w_col = "dram__bytes_write.sum"
        dram_bytes = (
            scale_by_unit(parse_number(row.get(r_col, "0")), units.get(r_col, "byte"), BYTES_TO_B, 1.0)
            + scale_by_unit(parse_number(row.get(w_col, "0")), units.get(w_col, "byte"), BYTES_TO_B, 1.0)
        )

    if dram_bytes == 0.0 and time_s > 0:
        raw_bw_bps = 0.0
        if "dram__bytes.sum.per_second" in row:
            bw_col = "dram__bytes.sum.per_second"
            bw_val = parse_number(row.get(bw_col, "0"))
            if bw_val > 0:
                bw_unit = (units.get(bw_col, "gbyte/second") or "gbyte/second").lower().split("/")[0]
                raw_bw_bps = scale_by_unit(bw_val, bw_unit, BYTES_TO_B, 1e9)

        # Cross-check against `% of peak sustained` (always unitless `%`) to immune against
        # Mbyte/s vs Gbyte/s unit mismatches in merged multi-group CSVs.
        pct_bw_bps = 0.0
        dram_pct = parse_number(
            row.get(
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                row.get("dram__cycles_active.avg.pct_of_peak_sustained_elapsed", "0"),
            )
        )
        if dram_pct > 0 and peak_gbs is not None and peak_gbs > 0:
            pct_bw_bps = (dram_pct / 100.0) * (peak_gbs * 1e9)

        if pct_bw_bps > 0 and (raw_bw_bps <= 0 or max(raw_bw_bps / pct_bw_bps, pct_bw_bps / raw_bw_bps) > 1.5):
            dram_bytes = pct_bw_bps * time_s
        elif raw_bw_bps > 0:
            dram_bytes = raw_bw_bps * time_s

    if peak_gbs is None and "dram__bytes.sum.per_second" in row and "dram__throughput.avg.pct_of_peak_sustained_elapsed" in row:
        achieved_bw_col = "dram__bytes.sum.per_second"
        pct = parse_number(row.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", "0"))
        achieved_bw_unit = (units.get(achieved_bw_col, "gbyte/second") or "gbyte/second").lower().split("/")[0]
        achieved_bps = scale_by_unit(parse_number(row.get(achieved_bw_col, "0")), achieved_bw_unit, BYTES_TO_B, 1e9)
        if pct > 1.0 and achieved_bps > 0:
            peak_gbs = (achieved_bps / (pct / 100.0)) / 1e9

    # 6. Theoretical Peak Compute (GFLOP/s)
    peak_gops: Optional[float] = None
    if not peak_inst_col:
        for cand in (
            f"sm__sass_thread_inst_executed_{unified_op}.sum.peak_sustained",
            f"smsp__sass_thread_inst_executed_{unified_op}.sum.peak_sustained",
            f"sm__sass_thread_inst_executed_op_{legacy_ops[2]}_pred_on.sum.peak_sustained",
        ):
            if cand in row:
                peak_inst_col = cand
                break

    if peak_inst_col and peak_inst_col in row and sm_hz > 0:
        peak_inst_per_cycle = parse_number(row.get(peak_inst_col, "0"))
        if peak_inst_per_cycle > 0:
            peak_gops = (2.0 * peak_inst_per_cycle * sm_hz) / 1e9

    return k_name, time_s, flops, thread_insts, dram_bytes, peak_gops, peak_gbs


def read_sidecar_meta(csv_path: str) -> Dict[str, object]:
    """Read `<benchmark>.meta.json` (and optional `.discovered.json` GPU time) alongside `<benchmark>.csv`."""
    base = os.path.splitext(csv_path)[0]
    meta: Dict[str, object] = {}
    meta_path = base + ".meta.json"
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            print(f"[WARN] Could not parse metadata {meta_path}: {exc}")
    disc_path = base + ".discovered.json"
    if os.path.isfile(disc_path):
        try:
            with open(disc_path, "r", encoding="utf-8") as f:
                disc = json.load(f)
            subs = disc.get("subkernel_details") or []
            if isinstance(subs, list) and subs:
                gpu_ms = sum(float(s.get("cuda_time_ms") or 0.0) for s in subs if isinstance(s, dict))
                if gpu_ms > 0:
                    meta["discovered_gpu_time_s"] = gpu_ms / 1e3
        except Exception:
            pass
    return meta


def _extract_peak_gops_for_precision(
    row: Dict[str, str],
    units: Dict[str, str],
    precision: str,
) -> Optional[float]:
    sm_freq_col = "sm__cycles_elapsed.avg.per_second"
    if sm_freq_col not in row:
        return None
    sm_hz = scale_by_unit(parse_number(row.get(sm_freq_col, "0")), units.get(sm_freq_col, ""), FREQ_TO_HZ, 1.0)
    if sm_hz <= 0:
        return None

    if precision == "int":
        # 1 integer ALU operation per thread instruction (unlike FMA's 2 FLOPs/inst).
        for cand in (
            "sm__sass_thread_inst_executed_op_integer_pred_on.sum.peak_sustained",
            "smsp__sass_thread_inst_executed_op_integer_pred_on.sum.peak_sustained",
            "sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained",
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained",
        ):
            if cand in row:
                peak_inst_per_cycle = parse_number(row.get(cand, "0"))
                if peak_inst_per_cycle > 0:
                    return (peak_inst_per_cycle * sm_hz) / 1e9
        return None

    if precision == "fp64":
        unified_op = "op_fp64_pred_on"
        fma_op = "dfma"
    elif precision == "fp16":
        unified_op = "op_fp16_pred_on"
        fma_op = "hfma"
    else:
        unified_op = "op_fp32_pred_on"
        fma_op = "ffma"

    for cand in (
        f"sm__sass_thread_inst_executed_{unified_op}.sum.peak_sustained",
        f"smsp__sass_thread_inst_executed_{unified_op}.sum.peak_sustained",
        f"sm__sass_thread_inst_executed_op_{fma_op}_pred_on.sum.peak_sustained",
        f"smsp__sass_thread_inst_executed_op_{fma_op}_pred_on.sum.peak_sustained",
    ):
        if cand in row:
            peak_inst_per_cycle = parse_number(row.get(cand, "0"))
            if peak_inst_per_cycle > 0:
                return (2.0 * peak_inst_per_cycle * sm_hz) / 1e9
    return None


def resolve_benchmark_precision(
    meta: Dict[str, object],
    rows: List[Dict[str, str]],
    units: Dict[str, str],
    cli_precision: str,
) -> str:
    """Resolve target precision ('fp32', 'fp64', or 'fp16') for one benchmark."""
    if cli_precision != "auto":
        return cli_precision

    raw_weights = meta.get("subkernel_weights") or {}
    weights: Dict[str, float] = (
        {str(k): float(v) for k, v in raw_weights.items() if float(v) > 0}
        if isinstance(raw_weights, dict)
        else {}
    )

    # First inspect actual executed FP32 vs FP64 counters (handles mixed-precision
    # solvers like `mixed_precision_ir`, whose resolved_dtype is float64 while 99.5%
    # of executed FLOPs run in FP32 LU factorization).
    fp64_tot = 0.0
    fp32_tot = 0.0
    inst_tot = 0.0
    for r in rows:
        k_name = r.get("Kernel Name", "")
        base = extract_base_kernel_name(k_name)
        w = weights.get(k_name, weights.get(base, 1.0))
        _, _, f64, inst64, _, _, _ = extract_row_metrics(r, units, precision="fp64")
        _, _, f32, inst32, _, _, _ = extract_row_metrics(r, units, precision="fp32")
        fp64_tot += f64 * w
        fp32_tot += f32 * w
        inst_tot += max(inst64, inst32) * w

    # Only override metadata precision from counters when FP ops are non-trivial
    # (prevents a tiny 1024-op FP64 helper in an integer benchmark from hijacking precision).
    if max(fp32_tot, fp64_tot) >= max(1e5, 1e-3 * inst_tot):
        if fp32_tot > 10.0 * fp64_tot:
            return "fp32"
        if fp64_tot > 10.0 * fp32_tot:
            return "fp64"

    for key in ("resolved_dtype", "dtype"):
        raw = str(meta.get(key) or "").strip().lower()
        if raw in ("float64", "fp64", "double"):
            return "fp64"
        if raw in ("float16", "fp16", "half"):
            return "fp16"
        if raw in ("float32", "fp32", "float"):
            return "fp32"

    if fp64_tot > 0 and fp32_tot == 0:
        return "fp64"
    return "fp32"


def classify_triage(
    pct_of_roof: float,
    mem_traffic_amp: Optional[float],
    work_amp: Optional[float],
    inst_per_int_op: Optional[float] = None,
    bottleneck: str = "Memory-bound",
    launch_overhead_ratio: Optional[float] = None,
) -> str:
    """Apply the bottleneck-aware empirical + algorithmic triage table."""
    if launch_overhead_ratio is not None and launch_overhead_ratio > 2.0:
        return "Launch/Host-overhead-bound"
    if pct_of_roof < 50.0:
        return "Hardware/Codegen-bound"
    if bottleneck == "Compute-bound":
        if work_amp is not None and work_amp > 1.5:
            return "Work/Padding-bound"
        if inst_per_int_op is not None and inst_per_int_op > 12.0:
            return "Instruction-expansion/Algorithmic-bound"
    else:
        if mem_traffic_amp is not None and mem_traffic_amp > 1.5:
            return "Memory-traffic/Fusion-bound"
    if pct_of_roof >= 75.0:
        return "Optimal"
    return "Moderate (50-75% roof)"


def load_canon_db_wall_times(
    db_path: Optional[str],
    canon_column: str = "triton",
    canon_run: Optional[str] = None,
) -> Dict[Tuple[str, str, str], float]:
    """
    Read median end-to-end runtimes (in seconds) from an HPCAgent-Bench SQLite
    results database (`canon` table). Returns a dict keyed by
    `(kernel, preset, datatype)` plus a `(kernel, preset, "")` fallback.
    Prefers validated rows and newest `ts_ms`.
    """
    if not db_path:
        return {}
    if not os.path.isfile(db_path):
        print(f"[WARN] --canon-db file not found: {db_path}")
        return {}

    clauses = ['"column" = ?', "median_ms IS NOT NULL", "median_ms > 0"]
    params: List[object] = [canon_column]
    if canon_run:
        clauses.append('"run" = ?')
        params.append(canon_run)

    sql = (
        'SELECT kernel, preset, datatype, median_ms, COALESCE(validated, 0) AS val, COALESCE(ts_ms, 0) AS ts '
        f'FROM canon WHERE {" AND ".join(clauses)} '
        'ORDER BY val DESC, ts DESC'
    )

    out: Dict[Tuple[str, str, str], float] = {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute(sql, params)
        for kernel, preset, datatype, median_ms, _val, _ts in cur.fetchall():
            sec = float(median_ms) / 1e3
            k_exact = (str(kernel), str(preset), str(datatype))
            k_any = (str(kernel), str(preset), "")
            out.setdefault(k_exact, sec)
            out.setdefault(k_any, sec)
    finally:
        conn.close()
    print(f"[canon-db] Loaded wall runtimes for {len({k[0] for k in out})} benchmark(s) from {db_path} (column={canon_column}" + (f", run={canon_run}" if canon_run else "") + ")")
    return out


def _load_theoretical_module():
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import theoretical_models  # type: ignore[import-not-found]

    return theoretical_models


def load_benchmarks(
    input_dir: str,
    precision: str,
    mode: str,
    kernel_filter: Optional[str],
    list_kernels: bool,
    allow_inst_fallback: bool,
    peak_gflops_override: Optional[float],
    peak_gbs_override: Optional[float],
    use_theoretical: bool = False,
    repo_root: Optional[Path] = None,
    canon_wall_times: Optional[Dict[Tuple[str, str, str], float]] = None,
    alg_time_mode: str = "wall",
) -> Tuple[List[KernelRooflinePoint], List[SubkernelLaunchRecord], Dict[str, float], float]:
    csv_files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    csv_files = [
        p for p in csv_files
        if not os.path.basename(p).startswith("roofline_summary")
        and not os.path.basename(p).endswith("_subkernels.csv")
    ]
    if not csv_files:
        raise FileNotFoundError(f"No kernel CSV files found in: {input_dir}")

    cli_regex = re.compile(kernel_filter) if kernel_filter else None
    tm = _load_theoretical_module() if use_theoretical else None

    raw_records = []
    all_subkernel_records: List[SubkernelLaunchRecord] = []
    detected_peak_gops: Dict[str, List[float]] = {"fp32": [], "fp64": [], "fp16": [], "int": []}
    detected_peak_gbs: List[float] = []

    for csv_path in csv_files:
        meta = read_sidecar_meta(csv_path)
        bench_name = str(meta.get("benchmark") or os.path.splitext(os.path.basename(csv_path))[0])
        impl_name = str(meta.get("implementation") or "triton")
        expected_subs: List[str] = [str(s) for s in meta.get("subkernels", []) if str(s).strip()]
        raw_weights = meta.get("subkernel_weights") or {}
        subkernel_weights: Dict[str, float] = (
            {str(k): float(v) for k, v in raw_weights.items() if float(v) > 0}
            if isinstance(raw_weights, dict)
            else {}
        )

        headers, units, rows = read_ncu_raw_csv(csv_path)
        if not rows:
            print(f"[WARN] Skipping empty CSV: {csv_path}")
            continue

        bench_prec = resolve_benchmark_precision(meta, rows, units, precision)
        resolved_dtype = str(meta.get("resolved_dtype") or ("float64" if bench_prec == "fp64" else "float16" if bench_prec == "fp16" else "float32"))

        # If metadata specifies the target subkernels (and no CLI override was passed), filter to them
        sub_regex = cli_regex
        if sub_regex is None and expected_subs:
            sub_regex = re.compile("^(" + "|".join(re.escape(s) for s in expected_subs) + ")$")

        all_launches: List[SubkernelLaunchRecord] = []
        matched_launches: List[SubkernelLaunchRecord] = []

        for idx, row in enumerate(rows):
            k_name, t_s, flops, insts, d_bytes, p_gf, p_gb = extract_row_metrics(
                row, units, precision=bench_prec
            )
            if p_gf is not None:
                detected_peak_gops[bench_prec].append(p_gf)
            for other_p in ("fp32", "fp64", "fp16", "int"):
                if other_p != bench_prec:
                    op_pk = _extract_peak_gops_for_precision(row, units, other_p)
                    if op_pk is not None:
                        detected_peak_gops[other_p].append(op_pk)
            if p_gb is not None:
                detected_peak_gbs.append(p_gb)

            if t_s <= 0:
                continue

            rec = SubkernelLaunchRecord(
                benchmark=bench_name,
                implementation=impl_name,
                launch_idx=idx,
                subkernel_name=k_name,
                time_s=t_s,
                flops=flops,
                insts=insts,
                dram_bytes=d_bytes,
                precision=bench_prec,
            )
            all_launches.append(rec)

            base_name = extract_base_kernel_name(k_name)
            if sub_regex and not (sub_regex.search(k_name) or sub_regex.search(base_name)):
                continue
            # Include all matched compute launches (even tiny L2-only helper kernels with 0 DRAM bytes)
            if flops > 0 or d_bytes > 0 or (allow_inst_fallback and insts > 0):
                matched_launches.append(rec)

        # Verify every expected subkernel from the tuple was actually captured
        if expected_subs:
            captured_names = set()
            for r in matched_launches:
                captured_names.add(r.subkernel_name)
                captured_names.add(extract_base_kernel_name(r.subkernel_name))
            missing = [s for s in expected_subs if s not in captured_names]
            if missing:
                print(f"[WARN] '{bench_name}': expected subkernels not found in profiled launches: {missing}")
                print(f"       Captured launches in CSV: {[extract_base_kernel_name(r.subkernel_name) for r in all_launches]}")

        if list_kernels or not matched_launches:
            print(f"\n--- Profiled launches in {os.path.basename(csv_path)} (precision={bench_prec}) ---")
            for r in all_launches:
                short_name = r.subkernel_name if len(r.subkernel_name) <= 68 else r.subkernel_name[:65] + "..."
                print(
                    f"  [{r.launch_idx:>2}] {short_name:<68} | time={r.time_s*1e3:8.4f} ms | "
                    f"FLOPs={r.flops:12.0f} | INSTs={r.insts:12.0f} | DRAM={r.dram_bytes:12.0f} B"
                )
            if not matched_launches:
                print(f"[WARN] No valid compute launches extracted for '{bench_name}'.")
                continue

        # Apply launch-count weights when auto-discovered minimal sets profile 1 launch per unique kernel
        if subkernel_weights:
            prof_counts: Dict[str, int] = {}
            launch_keys: List[str] = []
            for r in matched_launches:
                base = extract_base_kernel_name(r.subkernel_name)
                w_key = r.subkernel_name if r.subkernel_name in subkernel_weights else base
                launch_keys.append(w_key)
                prof_counts[w_key] = prof_counts.get(w_key, 0) + 1
            for r, w_key in zip(matched_launches, launch_keys):
                if w_key in subkernel_weights:
                    r.weight = subkernel_weights[w_key] / prof_counts[w_key]

        all_subkernel_records.extend(matched_launches)

        if mode == "dominant":
            best = max(matched_launches, key=lambda x: x.time_s * x.weight)
            selected = [best]
        else:
            selected = matched_launches

        total_time_s = sum(r.time_s * r.weight for r in selected)
        total_flops = sum(r.flops * r.weight for r in selected)
        total_insts = sum(r.insts * r.weight for r in selected)
        total_dram_bytes = sum(r.dram_bytes * r.weight for r in selected)
        sub_names = list(dict.fromkeys(extract_base_kernel_name(r.subkernel_name) for r in selected))

        if total_dram_bytes <= 0 or total_time_s <= 0:
            print(f"[WARN] Skipping '{bench_name}': zero DRAM bytes or zero duration.")
            continue

        # Keep numerator units consistent across subkernels:
        # If any subkernel in the operation performs FP math, measure end-to-end FLOPs;
        # only use INST if the entire operation has 0 FLOPs (or negligible helper FP ops on an INT_OP benchmark).
        spec_op_kind = (
            tm.THEORETICAL_MODELS[bench_name].op_kind
            if (tm is not None and bench_name in tm.THEORETICAL_MODELS)
            else ""
        )
        negligible_int_fp = (
            allow_inst_fallback
            and spec_op_kind == "INT_OP"
            and total_insts > 0
            and total_flops < 1e-3 * total_insts
        )
        if total_flops > 0 and not negligible_int_fp:
            total_ops = total_flops
            op_kind = "FLOP"
        elif allow_inst_fallback and total_insts > 0:
            total_ops = total_insts
            op_kind = "INST"
        else:
            print(f"[WARN] Skipping '{bench_name}': 0 FLOPs (pass --allow-inst-fallback for integer kernels).")
            continue

        preset_name = str(meta.get("preset") or "XL")
        db_wall_s: Optional[float] = None
        if canon_wall_times:
            db_wall_s = canon_wall_times.get((bench_name, preset_name, resolved_dtype))
            if db_wall_s is None:
                db_wall_s = canon_wall_times.get((bench_name, preset_name, ""))

        full_t_raw = meta.get("full_call_time_s")
        pass1_wall_s = float(full_t_raw) if full_t_raw is not None and float(full_t_raw) > 0 else None
        full_call_time_s = db_wall_s if db_wall_s is not None else pass1_wall_s
        wall_src = "canon_db" if db_wall_s is not None else ("pass1_cuda_event" if pass1_wall_s is not None else "")

        theo = (
            tm.evaluate_theoretical(
                bench_name,
                meta,
                total_time_s,
                repo_root=repo_root,
                wall_time_s_override=db_wall_s,
                wall_time_source="canon_db" if db_wall_s is not None else "",
                alg_time_mode=alg_time_mode,
            )
            if tm is not None
            else None
        )
        category = str(meta.get("category") or (theo.category if theo is not None else "") or "")
        if not category and tm is not None and bench_name in tm.THEORETICAL_MODELS:
            category = tm.THEORETICAL_MODELS[bench_name].category
        if not category:
            category = "unknown"

        raw_records.append(
            (
                bench_name,
                impl_name,
                sub_names,
                len(selected),
                total_time_s,
                total_ops,
                total_insts,
                op_kind,
                total_dram_bytes,
                category,
                bench_prec,
                resolved_dtype,
                full_call_time_s,
                wall_src,
                theo,
                float(meta["discovered_gpu_time_s"]) if meta.get("discovered_gpu_time_s") else None,
            )
        )

    peak_gbs = peak_gbs_override or (float(np.median(detected_peak_gbs)) if detected_peak_gbs else 448.0)
    if not peak_gbs_override and not detected_peak_gbs:
        print(f"[WARN] Could not auto-detect Peak DRAM BW from CSVs. Using fallback {peak_gbs:.1f} GB/s (pass --peak-gbs to override).")

    default_peaks = {"fp32": 20000.0, "fp64": 370.0, "fp16": 40000.0}
    peak_gflops_by_prec: Dict[str, float] = {}
    for p_key in ("fp32", "fp64", "fp16"):
        if peak_gflops_override is not None:
            peak_gflops_by_prec[p_key] = peak_gflops_override
        elif detected_peak_gops[p_key]:
            peak_gflops_by_prec[p_key] = float(np.median(detected_peak_gops[p_key]))
        else:
            peak_gflops_by_prec[p_key] = default_peaks[p_key]
    # Integer / Instruction roofline ceiling = peak INT32 ALU / thread-slot issue rate
    # (1 inst or INT32 ALU op/cycle per lane; half of FP32 FMA's 2 FLOPs/cycle per lane).
    if peak_gflops_override is not None:
        peak_gflops_by_prec["int"] = peak_gflops_override / 2.0
    elif detected_peak_gops["int"]:
        peak_gflops_by_prec["int"] = float(np.median(detected_peak_gops["int"]))
    else:
        peak_gflops_by_prec["int"] = peak_gflops_by_prec["fp32"] / 2.0

    used_precs = sorted({rec[10] for rec in raw_records if rec[7] == "FLOP"})
    for p_key in used_precs:
        if peak_gflops_override is None and not detected_peak_gops[p_key]:
            print(
                f"[WARN] Could not auto-detect Peak {p_key.upper()} Compute from CSVs. "
                f"Using fallback {peak_gflops_by_prec[p_key]:.1f} GFLOP/s (pass --peak-gflops to override)."
            )

    points: List[KernelRooflinePoint] = []
    for (
        name,
        impl_name,
        sub_names,
        n_used,
        t_s,
        ops,
        insts_tot,
        op_kind,
        d_bytes,
        category,
        bench_prec,
        resolved_dtype,
        full_call_time_s,
        wall_src,
        theo,
        disc_gpu_s,
    ) in raw_records:
        domain = "int" if op_kind == "INST" else bench_prec
        peak_gf = peak_gflops_by_prec[domain]
        ridge_ai = peak_gf / peak_gbs
        ai = ops / d_bytes
        perf_gops = (ops / t_s) / 1e9
        bw_gbs = (d_bytes / t_s) / 1e9
        roof_gops = min(peak_gf, peak_gbs * ai)
        pct_of_roof = 100.0 * perf_gops / roof_gops if roof_gops > 0 else 0.0
        bottleneck = "Memory-bound" if ai < ridge_ai else "Compute-bound"

        w_alg = b_min = alg_ai = alg_gops = alg_roof = alg_pct = mem_amp = work_amp = inst_per_iop = launch_ovh = None
        alg_op_kind = None
        rationale = ""
        model_scope = ""
        eff_wall_src = wall_src
        dev_time_launch: Optional[float] = disc_gpu_s
        if theo is not None:
            w_alg = theo.w_alg
            b_min = theo.b_min_bytes
            alg_op_kind = theo.op_kind
            alg_ai = theo.alg_ai
            alg_gops = theo.alg_gops
            model_scope = theo.scope
            rationale = theo.rationale
            eff_wall_src = theo.time_source or wall_src
            if alg_ai is not None and alg_gops is not None and alg_ai > 0:
                alg_dom = "int" if alg_op_kind == "INT_OP" else bench_prec
                alg_peak_gf = peak_gflops_by_prec[alg_dom]
                alg_roof = min(alg_peak_gf, peak_gbs * alg_ai)
                alg_pct = 100.0 * alg_gops / alg_roof if alg_roof > 0 else 0.0
            if theo.can_compare_ratios:
                ratio_b = theo.ratio_b_min_bytes if theo.ratio_b_min_bytes is not None else b_min
                ratio_w = theo.ratio_w_alg if theo.ratio_w_alg is not None else w_alg
                if ratio_b is not None and ratio_b > 0:
                    mem_amp = d_bytes / ratio_b
                # Only compute work_amp when empirical and algorithmic units are both FLOPs;
                # for INT_OP benchmarks, report SASS instruction expansion separately as `inst_per_int_op`.
                if op_kind == "FLOP" and alg_op_kind == "FLOP" and ratio_w is not None and ratio_w > 0:
                    work_amp = ops / ratio_w
                elif alg_op_kind == "INT_OP" and insts_tot > 0 and ratio_w is not None and ratio_w > 0:
                    inst_per_iop = insts_tot / ratio_w
            if dev_time_launch is None and theo.full_device_time_s and theo.full_device_time_s > 0:
                dev_time_launch = theo.full_device_time_s

        if full_call_time_s and dev_time_launch and dev_time_launch > 0:
            launch_ovh = full_call_time_s / dev_time_launch

        diagnosis = (
            classify_triage(pct_of_roof, mem_amp, work_amp, inst_per_iop, bottleneck, launch_ovh)
            if theo is not None
            else ""
        )

        points.append(
            KernelRooflinePoint(
                name=name,
                implementation=impl_name,
                subkernels=sub_names,
                launches=n_used,
                time_s=t_s,
                ops=ops,
                op_kind=op_kind,
                dram_bytes=d_bytes,
                ai_op_per_byte=ai,
                perf_gops=perf_gops,
                bw_gbs=bw_gbs,
                roof_gops=roof_gops,
                pct_of_roof=pct_of_roof,
                bottleneck=bottleneck,
                category=category,
                precision=bench_prec,
                resolved_dtype=resolved_dtype,
                full_call_time_s=full_call_time_s,
                w_alg=w_alg,
                b_min_bytes=b_min,
                alg_op_kind=alg_op_kind,
                alg_ai_op_per_byte=alg_ai,
                alg_gops=alg_gops,
                alg_roof_gops=alg_roof,
                alg_pct_of_roof=alg_pct,
                mem_traffic_amp=mem_amp,
                work_amp=work_amp,
                inst_per_int_op=inst_per_iop,
                launch_overhead_ratio=launch_ovh,
                wall_time_source=eff_wall_src,
                triage_diagnosis=diagnosis,
                model_rationale=rationale,
                device_time_s_for_launch=dev_time_launch,
                model_scope=model_scope,
            )
        )

    return points, all_subkernel_records, peak_gflops_by_prec, peak_gbs


CATEGORY_TITLES: Dict[str, str] = {
    "backtrack_branch_bound": "Backtracking & Branch-and-Bound",
    "combinational_logic": "Combinational Logic",
    "dense_linear_algebra": "Dense Linear Algebra",
    "dynamic_programming": "Dynamic Programming",
    "finite_state_machine": "Finite State Machines",
    "graph_traversal": "Graph Traversal",
    "graphical_models": "Graphical Models",
    "map_reduce": "MapReduce",
    "n_body_methods": "N-Body Methods",
    "sparse_linear_algebra": "Sparse Linear Algebra",
    "spectral_methods": "Spectral Methods",
    "structured_grids": "Structured Grids",
    "unstructured_grids": "Unstructured Grids",
}

# Colorblind-friendly categorical palette (Tableau / Okabe-Ito inspired)
CATEGORY_COLORS: Dict[str, str] = {
    "backtrack_branch_bound": "#7f7f7f",
    "combinational_logic": "#bcbd22",
    "dense_linear_algebra": "#1f77b4",
    "dynamic_programming": "#ff7f0e",
    "finite_state_machine": "#8c564b",
    "graph_traversal": "#2ca02c",
    "graphical_models": "#e377c2",
    "map_reduce": "#9467bd",
    "n_body_methods": "#d62728",
    "sparse_linear_algebra": "#17becf",
    "spectral_methods": "#393b79",
    "structured_grids": "#008080",
    "unstructured_grids": "#e6550d",
}

DOMAIN_ORDER: Dict[str, int] = {"fp32": 0, "fp64": 1, "fp16": 2, "int": 3}

DOMAIN_META: Dict[str, Dict[str, str]] = {
    "fp32": {
        "label": "FP32",
        "roof_color": "#1f2937",
        "unit_short": "FLOP",
        "rate_g": "GFLOP/s",
        "rate_t": "TFLOP/s",
        "x_emp": "Arithmetic Intensity (FP32 FLOP / DRAM Byte)",
        "y_emp": "Achieved Performance (FP32 GFLOP/s)",
        "x_alg": "Algorithmic Intensity (FP32 FLOP / Compulsory Byte)",
        "y_alg": "Useful Performance (FP32 GFLOP/s)",
    },
    "fp64": {
        "label": "FP64",
        "roof_color": "#5b21b6",
        "unit_short": "FLOP",
        "rate_g": "GFLOP/s",
        "rate_t": "TFLOP/s",
        "x_emp": "Arithmetic Intensity (FP64 FLOP / DRAM Byte)",
        "y_emp": "Achieved Performance (FP64 GFLOP/s)",
        "x_alg": "Algorithmic Intensity (FP64 FLOP / Compulsory Byte)",
        "y_alg": "Useful Performance (FP64 GFLOP/s)",
    },
    "fp16": {
        "label": "FP16",
        "roof_color": "#0f766e",
        "unit_short": "FLOP",
        "rate_g": "GFLOP/s",
        "rate_t": "TFLOP/s",
        "x_emp": "Arithmetic Intensity (FP16 FLOP / DRAM Byte)",
        "y_emp": "Achieved Performance (FP16 GFLOP/s)",
        "x_alg": "Algorithmic Intensity (FP16 FLOP / Compulsory Byte)",
        "y_alg": "Useful Performance (FP16 GFLOP/s)",
    },
    "int": {
        "label": "Integer / Instruction",
        "roof_color": "#334155",
        "unit_short": "Inst",
        "rate_g": "GInst/s",
        "rate_t": "TInst/s",
        "x_emp": "Instruction Intensity (Thread Inst / DRAM Byte)",
        "y_emp": "Achieved Instruction Rate (GInst/s)",
        "x_alg": "Algorithmic Intensity (Int Op / Compulsory Byte)",
        "y_alg": "Useful Operation Rate (GIntOp/s)",
    },
}


def point_domain(p: KernelRooflinePoint) -> str:
    """Return the empirical hardware ceiling domain ('fp32', 'fp64', 'fp16', or 'int')."""
    return "int" if p.op_kind == "INST" else p.precision


def alg_point_domain(p: KernelRooflinePoint) -> Optional[str]:
    """Return the algorithmic ceiling domain ('fp32', 'fp64', 'fp16', or 'int'), or None if unmodeled/empirical-only."""
    if p.alg_ai_op_per_byte is None or p.alg_gops is None:
        return None
    if p.alg_op_kind == "INT_OP":
        return "int"
    if p.alg_op_kind == "FLOP":
        return p.precision
    return None


def _fmt_opt(val: Optional[float], spec: str = ".6g") -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return ""
    return format(val, spec)


def write_summary_csv(points: List[KernelRooflinePoint], out_csv: str) -> None:
    fieldnames = [
        "benchmark",
        "category",
        "implementation",
        "precision",
        "resolved_dtype",
        "subkernels",
        "op_kind",
        "launches",
        "time_ms",
        "full_call_time_ms",
        "ops",
        "dram_bytes",
        "arithmetic_intensity_op_per_byte",
        "achieved_gops",
        "achieved_dram_gbs",
        "roof_gops",
        "pct_of_roof",
        "bottleneck",
        "w_alg",
        "b_min_bytes",
        "alg_op_kind",
        "alg_ai_op_per_byte",
        "alg_gops",
        "alg_pct_of_roof",
        "mem_traffic_amp",
        "work_amp",
        "inst_per_int_op",
        "launch_overhead_ratio",
        "wall_time_source",
        "triage_diagnosis",
        "model_rationale",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in sorted(points, key=lambda x: (x.category, -x.pct_of_roof)):
            writer.writerow(
                {
                    "benchmark": p.name,
                    "category": p.category,
                    "implementation": p.implementation,
                    "precision": p.precision,
                    "resolved_dtype": p.resolved_dtype,
                    "subkernels": ";".join(p.subkernels),
                    "op_kind": p.op_kind,
                    "launches": p.launches,
                    "time_ms": f"{p.time_s * 1e3:.4f}",
                    "full_call_time_ms": _fmt_opt(p.full_call_time_s * 1e3 if p.full_call_time_s else None, ".4f"),
                    "ops": f"{p.ops:.0f}",
                    "dram_bytes": f"{p.dram_bytes:.0f}",
                    "arithmetic_intensity_op_per_byte": f"{p.ai_op_per_byte:.6g}",
                    "achieved_gops": f"{p.perf_gops:.6g}",
                    "achieved_dram_gbs": f"{p.bw_gbs:.2f}",
                    "roof_gops": f"{p.roof_gops:.6g}",
                    "pct_of_roof": f"{p.pct_of_roof:.2f}",
                    "bottleneck": p.bottleneck,
                    "w_alg": _fmt_opt(p.w_alg, ".0f"),
                    "b_min_bytes": _fmt_opt(p.b_min_bytes, ".0f"),
                    "alg_op_kind": p.alg_op_kind or "",
                    "alg_ai_op_per_byte": _fmt_opt(p.alg_ai_op_per_byte, ".6g"),
                    "alg_gops": _fmt_opt(p.alg_gops, ".6g"),
                    "alg_pct_of_roof": _fmt_opt(p.alg_pct_of_roof, ".2f"),
                    "mem_traffic_amp": _fmt_opt(p.mem_traffic_amp, ".3f"),
                    "work_amp": _fmt_opt(p.work_amp, ".3f"),
                    "inst_per_int_op": _fmt_opt(p.inst_per_int_op, ".3f"),
                    "launch_overhead_ratio": _fmt_opt(p.launch_overhead_ratio, ".3f"),
                    "wall_time_source": p.wall_time_source,
                    "triage_diagnosis": p.triage_diagnosis,
                    "model_rationale": p.model_rationale,
                }
            )


def write_subkernels_csv(
    sub_records: List[SubkernelLaunchRecord],
    peak_gflops_by_prec: Dict[str, float],
    peak_gbs: float,
    out_csv: str,
) -> None:
    """Write a per-subkernel breakdown table so bottlenecks inside multi-kernel ops are visible."""
    total_time_by_bench: Dict[Tuple[str, str], float] = {}
    for r in sub_records:
        key = (r.benchmark, r.implementation)
        total_time_by_bench[key] = total_time_by_bench.get(key, 0.0) + r.time_s * r.weight

    fieldnames = [
        "benchmark",
        "implementation",
        "precision",
        "launch_idx",
        "subkernel",
        "weight",
        "time_ms",
        "pct_of_benchmark_time",
        "flops",
        "thread_insts",
        "dram_bytes",
        "achieved_gflops",
        "achieved_dram_gbs",
        "pct_of_roof",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sub_records:
            sub_dom = r.precision if r.flops > 0 else "int"
            peak_gf = peak_gflops_by_prec.get(sub_dom, peak_gflops_by_prec.get("fp32", 20000.0))
            ops = r.flops if r.flops > 0 else r.insts
            ai = ops / r.dram_bytes if r.dram_bytes > 0 else 0.0
            perf_gops = (ops / r.time_s) / 1e9 if r.time_s > 0 else 0.0
            bw_gbs = (r.dram_bytes / r.time_s) / 1e9 if r.time_s > 0 else 0.0
            roof = min(peak_gf, peak_gbs * ai)
            pct_roof = 100.0 * perf_gops / roof if roof > 0 else 0.0
            tot_t = total_time_by_bench.get((r.benchmark, r.implementation), r.time_s * r.weight)
            pct_time = 100.0 * (r.time_s * r.weight) / tot_t if tot_t > 0 else 100.0
            writer.writerow(
                {
                    "benchmark": r.benchmark,
                    "implementation": r.implementation,
                    "precision": r.precision,
                    "launch_idx": r.launch_idx,
                    "subkernel": r.subkernel_name,
                    "weight": f"{r.weight:g}",
                    "time_ms": f"{r.time_s * 1e3:.4f}",
                    "pct_of_benchmark_time": f"{pct_time:.2f}",
                    "flops": f"{r.flops:.0f}",
                    "thread_insts": f"{r.insts:.0f}",
                    "dram_bytes": f"{r.dram_bytes:.0f}",
                    "achieved_gflops": f"{(r.flops / r.time_s) / 1e9:.6g}" if r.time_s > 0 else "0",
                    "achieved_dram_gbs": f"{bw_gbs:.2f}",
                    "pct_of_roof": f"{pct_roof:.2f}",
                }
            )


def _format_peak(pk: float, meta: Dict[str, str]) -> str:
    if pk >= 1000.0:
        return f"{pk / 1e3:.2f} {meta['rate_t']}"
    return f"{pk:.0f} {meta['rate_g']}"


def _place_labels_non_overlapping(
    ax: Any,
    items: List[Tuple[float, float, str]],
    all_markers_xy: List[Tuple[float, float]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    fontsize: float = 8.0,
) -> None:
    """
    Deterministic log-space label placement that avoids overlapping other labels
    and data markers, adding a subtle leader line whenever a label is displaced.
    """
    if not items:
        return

    lx_min, lx_max = math.log10(x_min), math.log10(x_max)
    ly_min, ly_max = math.log10(y_min), math.log10(y_max)
    dx_span = max(1e-6, lx_max - lx_min)
    dy_span = max(1e-6, ly_max - ly_min)

    def to_uv(x: float, y: float) -> Tuple[float, float]:
        return ((math.log10(x) - lx_min) / dx_span, (math.log10(y) - ly_min) / dy_span)

    def to_xy(u: float, v: float) -> Tuple[float, float]:
        return (10 ** (lx_min + u * dx_span), 10 ** (ly_min + v * dy_span))

    marker_uvs = [to_uv(mx, my) for mx, my in all_markers_xy if mx > 0 and my > 0]
    placed_boxes: List[Tuple[float, float, float, float]] = []

    char_w = 0.0086 * (fontsize / 8.0)
    box_h = 0.036 * (fontsize / 8.0)
    pad = 0.008

    # Candidate (du, dv, ha, va) offsets ordered from closest to farthest
    ring_offsets = [
        (0.015, 0.014, "left", "bottom"),
        (0.015, -0.016, "left", "top"),
        (-0.015, 0.014, "right", "bottom"),
        (-0.015, -0.016, "right", "top"),
        (0.0, 0.024, "center", "bottom"),
        (0.0, -0.026, "center", "top"),
        (0.032, 0.028, "left", "bottom"),
        (0.032, -0.030, "left", "top"),
        (-0.032, 0.028, "right", "bottom"),
        (-0.032, -0.030, "right", "top"),
        (0.055, 0.042, "left", "bottom"),
        (0.055, -0.044, "left", "top"),
        (-0.055, 0.042, "right", "bottom"),
        (-0.055, -0.044, "right", "top"),
        (0.085, 0.055, "left", "bottom"),
        (0.085, -0.058, "left", "top"),
        (-0.085, 0.055, "right", "bottom"),
        (-0.085, -0.058, "right", "top"),
        (0.0, 0.068, "center", "bottom"),
        (0.0, -0.072, "center", "top"),
        (0.11, 0.0, "left", "center"),
        (-0.11, 0.0, "right", "center"),
        (0.0, 0.105, "center", "bottom"),
        (0.0, -0.110, "center", "top"),
    ]

    # Sort right-to-left or by density? Sorting by y descending handles roof-hugging clusters cleanly.
    sorted_items = sorted(items, key=lambda it: (-it[1], it[0]))

    for x, y, label in sorted_items:
        u0, v0 = to_uv(x, y)
        w = max(0.04, len(label) * char_w)

        best_choice = None
        best_cost = float("inf")

        for idx_c, (du, dv, ha, va) in enumerate(ring_offsets):
            tu = u0 + du
            tv = v0 + dv
            if ha == "left":
                x0, x1 = tu, tu + w
            elif ha == "right":
                x0, x1 = tu - w, tu
            else:
                x0, x1 = tu - 0.5 * w, tu + 0.5 * w

            if va == "bottom":
                y0, y1 = tv, tv + box_h
            elif va == "top":
                y0, y1 = tv - box_h, tv
            else:
                y0, y1 = tv - 0.5 * box_h, tv + 0.5 * box_h

            # Keep inside plot bounds (with margin for roof annotations at top)
            out_penalty = 0.0
            if x0 < 0.01:
                out_penalty += 50.0 * (0.01 - x0)
            if x1 > 0.99:
                out_penalty += 50.0 * (x1 - 0.99)
            if y0 < 0.02:
                out_penalty += 50.0 * (0.02 - y0)
            if y1 > 0.94:
                out_penalty += 50.0 * (y1 - 0.94)

            # Overlap penalty against already-placed label boxes
            box_penalty = 0.0
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(x1 + pad, bx1) - max(x0 - pad, bx0))
                oy = max(0.0, min(y1 + pad, by1) - max(y0 - pad, by0))
                if ox > 0 and oy > 0:
                    box_penalty += 120.0 * (ox * oy + 0.004)

            # Overlap penalty against data markers
            mk_penalty = 0.0
            for mu, mv in marker_uvs:
                if (x0 - 0.012) <= mu <= (x1 + 0.012) and (y0 - 0.014) <= mv <= (y1 + 0.014):
                    mk_penalty += 15.0

            dist_penalty = 1.5 * math.hypot(du, dv) + 0.01 * idx_c
            cost = out_penalty + box_penalty + mk_penalty + dist_penalty
            if cost < best_cost:
                best_cost = cost
                best_choice = (tu, tv, ha, va, (x0, y0, x1, y1), math.hypot(du, dv))
                if out_penalty == 0.0 and box_penalty == 0.0 and mk_penalty == 0.0:
                    break

        tu, tv, ha, va, box, dist = best_choice
        placed_boxes.append(box)
        tx, ty = to_xy(tu, tv)
        arrow_kw = (
            dict(arrowstyle="-", color="#9ca3af", lw=0.65, shrinkA=1, shrinkB=3, alpha=0.8)
            if dist > 0.038
            else None
        )
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va=va,
            fontsize=fontsize,
            color="#111827",
            arrowprops=arrow_kw,
            zorder=8,
        )


def _fmt_duration_s(sec: Optional[float]) -> str:
    if sec is None or sec <= 0:
        return "N/A"
    if sec < 1e-3:
        return f"{sec * 1e6:.0f} us"
    if sec < 1e-2:
        return f"{sec * 1e3:.2f} ms"
    return f"{sec * 1e3:.1f} ms"


def plot_single_domain_roofline(
    points: List[KernelRooflinePoint],
    domain: str,
    peak_gops: float,
    peak_gbs: float,
    out_prefix: str,
    title: str,
    plot_kind: str = "empirical",  # "empirical" or "algorithmic" (never mixed)
    color_by_category: bool = True,
    omitted_notes: Optional[List[str]] = None,
) -> bool:
    """
    Render a standard, single-domain (FP32, FP64, FP16, or Integer/Instruction)
    GPU Roofline chart. Never mixes precisions, FLOP/INST units, or empirical
    and algorithmic points on the same chart.
    """
    if not points:
        return False

    use_alg = plot_kind == "algorithmic"
    base_meta = DOMAIN_META.get(domain, DOMAIN_META["fp32"])
    if use_alg and domain == "int":
        meta = {
            **base_meta,
            "label": "INT32 ALU",
            "unit_short": "IntOp",
            "rate_g": "GIntOp/s",
            "rate_t": "TIntOp/s",
        }
    else:
        meta = base_meta

    ais: List[float] = []
    perfs: List[float] = []
    for p in points:
        px = p.alg_ai_op_per_byte if use_alg else p.ai_op_per_byte
        py = p.alg_gops if use_alg else p.perf_gops
        if px and py and px > 0 and py > 0:
            ais.append(px)
            perfs.append(py)

    if not ais or not perfs:
        return False

    ridge_ai = peak_gops / peak_gbs
    x_min = 10 ** math.floor(math.log10(min(min(ais), ridge_ai * 0.04)))
    x_max = 10 ** math.ceil(math.log10(max(max(ais), ridge_ai * 12.0)))
    y_min = 10 ** math.floor(math.log10(min(min(perfs), peak_gops * 5e-4)))
    y_max = peak_gops * 3.0

    # Extra width when placing a category legend outside the axes
    cats_present = sorted({p.category for p in points})
    external_legend = color_by_category and len(cats_present) > 1
    fig_w = 12.2 if external_legend else 10.2
    fig_h = 6.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    x_vals = np.logspace(math.log10(x_min), math.log10(x_max), 600)
    roof_vals = np.minimum(peak_gops, peak_gbs * x_vals)
    roof_color = meta["roof_color"]

    # Subtle shading under memory-bound vs compute-bound regions
    ax.axvspan(x_min, ridge_ai, color="#eff6ff", alpha=0.35, zorder=0)
    ax.axvspan(ridge_ai, x_max, color="#fef2f2", alpha=0.25, zorder=0)

    peak_str = _format_peak(peak_gops, meta)
    roof_lbl = f"Hardware Roof ({meta['label']}: {peak_str}, DRAM: {peak_gbs:.0f} GB/s)"
    ax.loglog(x_vals, roof_vals, color=roof_color, linestyle="-", linewidth=2.5, label=roof_lbl, zorder=3)
    ax.axvline(ridge_ai, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.6, zorder=2)

    # Roof ceiling label
    ax.text(
        x_max * 0.88,
        peak_gops * 1.18,
        f"Peak {meta['label']}: {peak_str}",
        ha="right",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=roof_color,
        zorder=4,
    )

    # Ridge point label placed cleanly to the left of the ridge corner (never collides with Peak label on the right)
    ax.text(
        ridge_ai * 0.90,
        peak_gops * 1.18,
        f"Ridge: {ridge_ai:.2f} {meta['unit_short']}/B",
        fontsize=8.5,
        color="#4b5563",
        va="bottom",
        ha="right",
        zorder=4,
    )

    # Dashed INT64 sub-roof on Algorithmic Integer Rooflines (64-bit integer ALU ops require
    # multi-instruction emulation on 32-bit GPU integer datapaths, bounding throughput to <= 1/2 INT32).
    if use_alg and domain == "int":
        int64_peak = peak_gops * 0.5
        int64_ridge = int64_peak / peak_gbs
        int64_str = _format_peak(int64_peak, meta)
        x_sub = np.logspace(math.log10(max(x_min, int64_ridge)), math.log10(x_max), 250)
        ax.loglog(
            x_sub,
            np.full_like(x_sub, int64_peak),
            color="#7c3aed",
            linestyle="--",
            linewidth=1.75,
            label=f"INT64 Sub-Roof (≤ 1/2 INT32: {int64_str}, Ridge: {int64_ridge:.2f} IntOp/B)",
            zorder=3,
        )
        ax.text(
            x_max * 0.88,
            int64_peak * 0.84,
            f"INT64 Sub-Roof (≤ 1/2 INT32): {int64_str}",
            ha="right",
            va="top",
            fontsize=8.4,
            fontweight="bold",
            color="#7c3aed",
            zorder=4,
        )

    # Compute true visual angle of the slope-1 DRAM bandwidth line in display coordinates
    lx_span = math.log10(x_max) - math.log10(x_min)
    ly_span = math.log10(y_max) - math.log10(y_min)
    axes_aspect = (fig_h * 0.80) / ((fig_w * (0.72 if external_legend else 0.86)))
    slope_angle = math.degrees(math.atan2(axes_aspect / ly_span, 1.0 / lx_span))
    slope_x = 10 ** (math.log10(x_min) + 0.14 * (math.log10(min(ridge_ai, x_max)) - math.log10(x_min)))
    slope_y = peak_gbs * slope_x
    if y_min * 1.5 < slope_y < peak_gops * 0.45:
        ax.text(
            slope_x,
            slope_y * 1.25,
            f"Peak DRAM BW: {peak_gbs:.0f} GB/s",
            fontsize=9.0,
            fontweight="bold",
            color=roof_color,
            rotation=slope_angle,
            rotation_mode="anchor",
            zorder=4,
        )

    all_markers_xy: List[Tuple[float, float]] = []
    label_items: List[Tuple[float, float, str]] = []
    marker_shape = "D" if use_alg else "o"
    launch_bound_pts: List[Tuple[float, float, KernelRooflinePoint]] = []

    if color_by_category and len(cats_present) > 1:
        for cat in cats_present:
            c_pts = [p for p in points if p.category == cat]
            xs, ys = [], []
            for p in c_pts:
                px = p.alg_ai_op_per_byte if use_alg else p.ai_op_per_byte
                py = p.alg_gops if use_alg else p.perf_gops
                if px and py and px > 0 and py > 0:
                    xs.append(px)
                    ys.append(py)
                    all_markers_xy.append((px, py))
                    is_lb = (p.launch_overhead_ratio is not None and p.launch_overhead_ratio > 2.0)
                    lbl = f"{p.name} [launch {p.launch_overhead_ratio:.1f}x]" if is_lb else p.name
                    label_items.append((px, py, lbl))
                    if is_lb:
                        launch_bound_pts.append((px, py, p))
            if xs:
                ax.scatter(
                    xs,
                    ys,
                    s=66,
                    marker=marker_shape,
                    color=CATEGORY_COLORS.get(cat, "#2563eb"),
                    edgecolors="white",
                    linewidths=0.75,
                    zorder=6,
                    label=f"{CATEGORY_TITLES.get(cat, cat)} ({len(xs)})",
                )
    else:
        mem_xs, mem_ys, cmp_xs, cmp_ys = [], [], [], []
        for p in points:
            px = p.alg_ai_op_per_byte if use_alg else p.ai_op_per_byte
            py = p.alg_gops if use_alg else p.perf_gops
            if not (px and py and px > 0 and py > 0):
                continue
            all_markers_xy.append((px, py))
            is_lb = (p.launch_overhead_ratio is not None and p.launch_overhead_ratio > 2.0)
            lbl = f"{p.name} [launch {p.launch_overhead_ratio:.1f}x]" if is_lb else p.name
            label_items.append((px, py, lbl))
            if is_lb:
                launch_bound_pts.append((px, py, p))
            if px < ridge_ai:
                mem_xs.append(px)
                mem_ys.append(py)
            else:
                cmp_xs.append(px)
                cmp_ys.append(py)
        if mem_xs:
            ax.scatter(
                mem_xs, mem_ys, s=74, marker=marker_shape, color="#2563eb",
                edgecolors="white", linewidths=0.8, zorder=6,
                label=f"Memory-bound ({len(mem_xs)})",
            )
        if cmp_xs:
            ax.scatter(
                cmp_xs, cmp_ys, s=74, marker=marker_shape, color="#dc2626",
                edgecolors="white", linewidths=0.8, zorder=6,
                label=f"Compute-bound ({len(cmp_xs)})",
            )

    # Highlight launch-overhead-bound kernels (>2x wall/GPU):
    # - Empirical chart: dashed crimson halo ring around the GPU-only point.
    # - Algorithmic wall-time chart: vertical dashed drop from GPU-only perf down to wall perf.
    if launch_bound_pts:
        if use_alg:
            drop_drawn = False
            for px, py, p in launch_bound_pts:
                if p.wall_time_source != "ncu" and p.launch_overhead_ratio:
                    py_gpu = min(py * p.launch_overhead_ratio, min(peak_gops, peak_gbs * px))
                    ax.plot(
                        [px, px], [py, py_gpu],
                        color="#dc2626", linestyle="--", linewidth=1.35, alpha=0.85, zorder=5,
                    )
                    ax.scatter(
                        [px], [py_gpu], s=66, marker="D",
                        facecolors="none", edgecolors="#dc2626", linewidths=1.35, zorder=7,
                        label="GPU-only perf (before launch drop)" if not drop_drawn else None,
                    )
                    drop_drawn = True
        else:
            ax.scatter(
                [x for x, _, _ in launch_bound_pts],
                [y for _, y, _ in launch_bound_pts],
                s=210,
                marker="o",
                facecolors="none",
                edgecolors="#dc2626",
                linestyles="--",
                linewidths=1.5,
                zorder=7,
                label=f"Launch-overhead-bound (>2x wall/GPU) ({len(launch_bound_pts)})",
            )

    if use_alg and omitted_notes:
        note_txt = "Omitted (empirical-only / launch-bound):\n" + "\n".join(f"  - {n}" for n in omitted_notes)
        ax.text(
            0.015, 0.025, note_txt,
            transform=ax.transAxes,
            fontsize=7.8,
            color="#374151",
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#d1d5db", alpha=0.92),
            zorder=9,
        )

    lbl_font = 7.4 if len(label_items) > 20 else 8.2
    _place_labels_non_overlapping(ax, label_items, all_markers_xy, x_min, x_max, y_min, y_max, fontsize=lbl_font)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(meta["x_alg"] if use_alg else meta["x_emp"], fontsize=11)
    ax.set_ylabel(meta["y_alg"] if use_alg else meta["y_emp"], fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    ax.grid(True, which="major", linestyle="-", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.18)

    if external_legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.0), frameon=True, fontsize=8.3, borderaxespad=0.0)
    else:
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(f"{out_prefix}.png", dpi=220, bbox_inches="tight")
    plt.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)
    return True


def plot_launch_overhead(
    points: List[KernelRooflinePoint],
    out_prefix: str,
    threshold: float = 1.25,
    top_n: int = 25,
) -> bool:
    """
    Plot a 100% stacked GPU-vs-Host wall-time breakdown for benchmarks with
    non-trivial host/Python/launch overhead (`launch_overhead_ratio > threshold`),
    annotated with exact device time, host overhead time, and wall/GPU multiplier.
    """
    ranked = [
        p for p in points
        if p.launch_overhead_ratio is not None and p.launch_overhead_ratio > threshold
    ]
    if not ranked:
        return False
    ranked.sort(key=lambda p: p.launch_overhead_ratio or 0.0, reverse=True)
    ranked = ranked[:top_n]
    ranked.reverse()  # highest overhead at top

    fig_h = max(3.2, 0.52 * len(ranked) + 1.8)
    fig, ax = plt.subplots(figsize=(10.4, fig_h))

    names = [p.name for p in ranked]
    gpu_pcts: List[float] = []
    host_pcts: List[float] = []
    for p in ranked:
        r_val = max(1.0, p.launch_overhead_ratio or 1.0)
        g_pct = 100.0 / r_val
        gpu_pcts.append(g_pct)
        host_pcts.append(max(0.0, 100.0 - g_pct))

    y_pos = np.arange(len(names))
    bar_h = 0.56 if len(names) <= 3 else 0.68
    ax.barh(y_pos, gpu_pcts, height=bar_h, color="#2563eb", edgecolor="white", linewidth=0.7, label="GPU Active Time (%)", zorder=3)
    ax.barh(y_pos, host_pcts, left=gpu_pcts, height=bar_h, color="#dc2626", alpha=0.86, edgecolor="white", linewidth=0.7, label="Host / Launch Overhead (%)", zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.8)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.axvline(100.0, color="#374151", linestyle=":", linewidth=0.9, zorder=2)

    for idx, p in enumerate(ranked):
        r_val = p.launch_overhead_ratio or 1.0
        wall_s = p.full_call_time_s or 0.0
        gpu_s = p.device_time_s_for_launch or (wall_s / r_val if r_val > 0 else 0.0)
        host_s = max(0.0, wall_s - gpu_s)
        g_pct = gpu_pcts[idx]
        h_pct = host_pcts[idx]
        if g_pct >= 9.0:
            ax.text(g_pct / 2.0, idx, f"{g_pct:.0f}%", va="center", ha="center", color="white", fontsize=8.4, fontweight="bold", zorder=4)
        if h_pct >= 9.0:
            ax.text(g_pct + h_pct / 2.0, idx, f"{h_pct:.0f}%", va="center", ha="center", color="white", fontsize=8.4, fontweight="bold", zorder=4)
        ax.text(
            102.0,
            idx,
            f"{r_val:.1f}x  |  GPU {_fmt_duration_s(gpu_s)} + Host {_fmt_duration_s(host_s)} = {_fmt_duration_s(wall_s)}",
            va="center",
            ha="left",
            fontsize=8.4,
            color="#111827",
        )

    ax.set_xlabel("Share of End-to-End Wall Time (%)", fontsize=10.5)
    ax.set_title("HPCAgent-Bench Triton Kernels — GPU Active vs. Host / Launch Overhead", fontsize=12.0, fontweight="bold")
    ax.grid(True, axis="x", linestyle="-", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(f"{out_prefix}.png", dpi=220, bbox_inches="tight")
    plt.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot single-domain Empirical & Algorithmic GPU Roofline charts from ncu CSV exports.")
    parser.add_argument("--input-dir", required=True, help="Directory containing per-benchmark <kernel>.csv files from ncu.")
    parser.add_argument("--out-prefix", default="results/roofline_summary", help="Output path prefix for .png, .pdf, and .csv.")
    parser.add_argument(
        "--precision",
        choices=["auto", "fp32", "fp64", "fp16"],
        default="auto",
        help="Target floating-point precision ('auto' picks fp32/fp64 per benchmark from counters or .meta.json; default: auto).",
    )
    parser.add_argument("--mode", choices=["sum", "dominant"], default="sum", help="Aggregate all matched subkernels end-to-end ('sum', default) or pick longest launch ('dominant').")
    parser.add_argument("--theoretical", action="store_true", help="Compute algorithmic theoretical points (W_alg, B_min), amplification ratios, and triage diagnosis from theoretical_models.py.")
    parser.add_argument(
        "--alg-time",
        choices=["wall", "ncu"],
        default="wall",
        help="Timer for algorithmic Perf_alg = W_alg / t_alg: 'wall' (default: end-to-end canon_db or Pass-1 CUDA event time, including host/launch overhead) or 'ncu' (locked-clock GPU kernel time only).",
    )
    parser.add_argument("--view", choices=["both", "empirical", "algorithmic"], default="both", help="Which separate Roofline chart sets to emit: 'both' (separate Empirical & Algorithmic charts, never mixed), 'empirical', or 'algorithmic' (default: both).")
    parser.add_argument("--per-category", action="store_true", help="Also generate separate single-domain per-category Roofline charts (<out-prefix>_cat_<category>_{emp,alg}_<domain>.png/.pdf).")
    parser.add_argument("--kernel-filter", default=None, help="Optional regex to override subkernel filtering across all CSVs.")
    parser.add_argument("--list-kernels", action="store_true", help="Print every profiled launch inside each CSV.")
    parser.add_argument("--allow-inst-fallback", action="store_true", help="Fallback to executed thread instructions on a dedicated Instruction Roofline when a benchmark has 0 FP ops.")
    parser.add_argument("--peak-gflops", type=float, default=None, help="Optional manual override for GPU peak compute (GFLOP/s).")
    parser.add_argument("--peak-gbs", type=float, default=None, help="Optional manual override for GPU peak DRAM bandwidth (GB/s).")
    parser.add_argument("--canon-db", default=None, help="Optional HPCAgent-Bench SQLite results DB (`canon` table) to supply end-to-end wall runtimes (`median_ms`).")
    parser.add_argument("--canon-run", default=None, help="Optional `run` label filter for `--canon-db`.")
    parser.add_argument("--canon-column", default="triton", help="Framework `column` filter for `--canon-db` (default: triton).")
    args = parser.parse_args()

    repo_root = find_repo_root()
    input_dir = resolve_repo_relative_path(args.input_dir, repo_root, must_exist=True)
    out_prefix = resolve_repo_relative_path(args.out_prefix, repo_root, must_exist=False)
    canon_db_path = resolve_repo_relative_path(args.canon_db, repo_root, must_exist=True) if args.canon_db else None
    canon_wall_times = load_canon_db_wall_times(canon_db_path, canon_column=args.canon_column, canon_run=args.canon_run)

    points, sub_records, peak_gflops_by_prec, peak_gbs = load_benchmarks(
        input_dir=input_dir,
        precision=args.precision,
        mode=args.mode,
        kernel_filter=args.kernel_filter,
        list_kernels=args.list_kernels,
        allow_inst_fallback=args.allow_inst_fallback,
        peak_gflops_override=args.peak_gflops,
        peak_gbs_override=args.peak_gbs,
        use_theoretical=args.theoretical,
        repo_root=repo_root,
        canon_wall_times=canon_wall_times,
        alg_time_mode=args.alg_time,
    )
    if not points:
        raise RuntimeError("No valid benchmark points with non-zero ops and DRAM bytes were extracted.")

    out_dir = os.path.dirname(os.path.abspath(out_prefix))
    os.makedirs(out_dir, exist_ok=True)

    summary_csv = f"{out_prefix}.csv"
    subkernels_csv = f"{out_prefix}_subkernels.csv"
    write_summary_csv(points, summary_csv)
    write_subkernels_csv(sub_records, peak_gflops_by_prec, peak_gbs, subkernels_csv)

    generated_plots: List[str] = []
    emp_domains = sorted({point_domain(p) for p in points}, key=lambda d: DOMAIN_ORDER.get(d, 99))
    alg_domains = sorted(
        {d for d in (alg_point_domain(p) for p in points) if d is not None},
        key=lambda d: DOMAIN_ORDER.get(d, 99),
    )
    domains_present = sorted(set(emp_domains) | set(alg_domains), key=lambda d: DOMAIN_ORDER.get(d, 99))
    alg_scope_title = "End-to-End Algorithmic Roofline" if args.alg_time == "wall" else "Device-Time Algorithmic Roofline"

    # 1. Clean single-domain overview Roofline charts (NEVER mixing FP32/FP64/INT or Emp/Alg)
    for dom in domains_present:
        dom_meta = DOMAIN_META.get(dom, DOMAIN_META["fp32"])
        dom_peak = peak_gflops_by_prec[dom]

        if args.view in ("both", "empirical") and dom in emp_domains:
            emp_pts = [p for p in points if point_domain(p) == dom]
            emp_prefix = f"{out_prefix}_emp_{dom}"
            emp_sub = "Empirical Instruction Roofline" if dom == "int" else "Empirical Hardware Roofline"
            if plot_single_domain_roofline(
                emp_pts,
                domain=dom,
                peak_gops=dom_peak,
                peak_gbs=peak_gbs,
                out_prefix=emp_prefix,
                title=f"HPCAgent-Bench Triton ({dom_meta['label']}) — {emp_sub}",
                plot_kind="empirical",
                color_by_category=True,
            ):
                generated_plots.append(f"{emp_prefix}.png")

        if args.theoretical and args.view in ("both", "algorithmic") and dom in alg_domains:
            alg_pts = [p for p in points if alg_point_domain(p) == dom]
            omitted_dom = [
                f"{p.name} ({p.launch_overhead_ratio:.1f}x launch: GPU {_fmt_duration_s(p.device_time_s_for_launch)} / wall {_fmt_duration_s(p.full_call_time_s)})"
                if p.launch_overhead_ratio is not None
                else p.name
                for p in points
                if p.model_scope == "empirical_only" and point_domain(p) == dom
            ]
            alg_prefix = f"{out_prefix}_alg_{dom}"
            alg_dom_lbl = "Integer" if dom == "int" else dom_meta["label"]
            if plot_single_domain_roofline(
                alg_pts,
                domain=dom,
                peak_gops=dom_peak,
                peak_gbs=peak_gbs,
                out_prefix=alg_prefix,
                title=f"HPCAgent-Bench Triton ({alg_dom_lbl}) — {alg_scope_title}",
                plot_kind="algorithmic",
                color_by_category=True,
                omitted_notes=omitted_dom or None,
            ):
                generated_plots.append(f"{alg_prefix}.png")

    # 2. Separate single-domain per-category Roofline charts (NEVER mixing Emp/Alg or domains)
    cat_chart_count = 0
    if args.per_category:
        cats = sorted({p.category for p in points})
        for cat in cats:
            cat_label = CATEGORY_TITLES.get(cat, cat.replace("_", " ").title())
            cat_pts = [p for p in points if p.category == cat]
            cat_emp_doms = {point_domain(p) for p in cat_pts}
            cat_alg_doms = {d for d in (alg_point_domain(p) for p in cat_pts) if d is not None}
            cat_domains = sorted(cat_emp_doms | cat_alg_doms, key=lambda d: DOMAIN_ORDER.get(d, 99))
            for dom in cat_domains:
                dom_meta = DOMAIN_META.get(dom, DOMAIN_META["fp32"])
                dom_peak = peak_gflops_by_prec[dom]

                if args.view in ("both", "empirical") and dom in cat_emp_doms:
                    sub_emp_pts = [p for p in cat_pts if point_domain(p) == dom]
                    emp_cat_prefix = f"{out_prefix}_cat_{cat}_emp_{dom}"
                    emp_sub = "Empirical Instruction Roofline" if dom == "int" else "Empirical Hardware Roofline"
                    if plot_single_domain_roofline(
                        sub_emp_pts,
                        domain=dom,
                        peak_gops=dom_peak,
                        peak_gbs=peak_gbs,
                        out_prefix=emp_cat_prefix,
                        title=f"{cat_label} ({dom_meta['label']}) — {emp_sub}",
                        plot_kind="empirical",
                        color_by_category=False,
                    ):
                        generated_plots.append(f"{emp_cat_prefix}.png")
                        cat_chart_count += 1

                if args.theoretical and args.view in ("both", "algorithmic") and dom in cat_alg_doms:
                    sub_alg_pts = [p for p in cat_pts if alg_point_domain(p) == dom]
                    cat_omitted = [
                        f"{p.name} ({p.launch_overhead_ratio:.1f}x launch: GPU {_fmt_duration_s(p.device_time_s_for_launch)} / wall {_fmt_duration_s(p.full_call_time_s)})"
                        if p.launch_overhead_ratio is not None
                        else p.name
                        for p in cat_pts
                        if p.model_scope == "empirical_only" and point_domain(p) == dom
                    ]
                    alg_cat_prefix = f"{out_prefix}_cat_{cat}_alg_{dom}"
                    alg_dom_lbl = "Integer" if dom == "int" else dom_meta["label"]
                    if plot_single_domain_roofline(
                        sub_alg_pts,
                        domain=dom,
                        peak_gops=dom_peak,
                        peak_gbs=peak_gbs,
                        out_prefix=alg_cat_prefix,
                        title=f"{cat_label} ({alg_dom_lbl}) — {alg_scope_title}",
                        plot_kind="algorithmic",
                        color_by_category=False,
                        omitted_notes=cat_omitted or None,
                    ):
                        generated_plots.append(f"{alg_cat_prefix}.png")
                        cat_chart_count += 1

    # 3. Complementary host/launch overhead bar chart
    if args.theoretical:
        ovh_prefix = f"{out_prefix}_launch_overhead"
        if plot_launch_overhead(points, ovh_prefix):
            generated_plots.append(f"{ovh_prefix}.png")

    peak_summary = ", ".join(
        f"{DOMAIN_META[d]['label']}={_format_peak(peak_gflops_by_prec[d], DOMAIN_META[d])}"
        for d in domains_present
    )
    print(f"Hardware Ceilings: {peak_summary} | Peak DRAM BW: {peak_gbs:.1f} GB/s")
    print(f"Plotted {len(points)} benchmarks across {len(generated_plots)} single-domain chart(s) -> {summary_csv}, {subkernels_csv}")
    if args.per_category:
        print(f"Per-category single-domain charts generated: {cat_chart_count} ({out_prefix}_cat_<category>_{{emp,alg}}_<domain>.png/.pdf)")


if __name__ == "__main__":
    main()
