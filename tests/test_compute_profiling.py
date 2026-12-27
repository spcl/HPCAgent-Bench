# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The compute profilers (``rocprof-compute``, ``ncu``) on a host without them: readers against real MI300A tables,
every process a stand-in, so the failure paths are provable."""

import ast
import json
import math
import pathlib
import re
import subprocess
from collections.abc import Callable

import pytest

from hpcagent_bench import seal
from hpcagent_bench.categories import Language, Preset, SourceMode
from hpcagent_bench.harness import (
    compute_profiling,
    gpu_profiling,
    profile_request,
    profiling,
    report_staging,
    service_requests,
    tools,
)
from hpcagent_bench.harness.envelope import Submission
from hpcagent_bench.harness.gpu_profile_stats import GpuProfilerUnavailable
from hpcagent_bench.harness.profile_wire import DeviceCountReport, DeviceTraceReport
from hpcagent_bench.harness.task import Task
from tests.conftest import JudgeFactory
from tests.profile_requests import REQUEST
from tests.test_profile_route_refusals import post_profile

#: A budget no test reaches: 60 s a step and no deadline.
NO_DEADLINE = gpu_profiling.Budget(math.inf, 60.0)

Runner = Callable[..., subprocess.CompletedProcess[str]]

#: ``0.1_Top_Kernels.csv`` as written: the tool wraps a long kernel name inside its quotes.
TOP_KERNELS = (
    "Kernel_Name,Count,Sum(ns),Mean(ns),Median(ns),Pct\n"
    '"smoke_axpy(float, float const*, float*, \nint)",20.0,319074.0,15953.7,15938.5,95.64\n'
    "__amd_rocclr_fillBufferAligned,2.0,14550.75,7275.38,7275.38,4.36\n"
)

#: The same recording's kernels as ``pmc_kernel_top.csv`` holds them: the names whole.
KERNEL_TOP = TOP_KERNELS.replace("*, \nint)", "*, int)")

#: The headline tables as written, rows in the tool's order.
SECTIONS = {
    "2.1_System_Speed-of-Light": (
        "Metric,Avg,Unit,Peak,Pct of Peak\n"
        "VALU FLOPs,478.02,Gflop/s,61286.4,0.78\n"
        "SALU Utilization,4.77,Pct,100.0,4.77\n"
        "VALU Active Threads,63.94,Threads,64.0,99.91\n"
        "IPC,0.26,Instr/cycle,5.0,5.1\n"
        "Wavefront Occupancy,604.69,Wavefronts,7296.0,8.29\n"
        "LDS Bank Conflicts/Access,N/A,Conflicts/access,32.0,N/A\n"
        "vL1D Cache Hit Rate,30.3,Pct,100.0,30.3\n"
        "L2 Cache Hit Rate,50.19,Pct,100.0,50.19\n"
        "L2-Fabric Read Latency,1434.49,Cycles,N/A,N/A\n"
        "CU Utilization,57.04,Pct,100.0,57.04\n"
    ),
    "6.1_Workgroup_manager_utilizations": (
        "Metric,Avg,Min,Max,Unit\n"
        "Accelerator Utilization,100.0,100.0,100.0,Pct\n"
        "SIMD Utilization,57.04,29.58,62.9,Pct\n"
        "Dispatched Wavefronts,59661.09,912.0,65536.0,Wavefronts\n"
    ),
    "7.1_Wavefront_Launch_Stats": (
        "Metric,Avg,Min,Max,Unit\n"
        "Grid Size,3818309.82,58368.0,4194304.0,Work items\n"
        "Workgroup Size,256.0,256.0,256.0,Work items\n"
        "VGPRs,8.36,8.0,12.0,Registers\n"
    ),
    "7.2_Wavefront_Runtime_Stats": (
        "Metric,Avg,Min,Max,Unit\n"
        "Kernel Time,15164.76,6941.5,16218.5,ns\n"
        "Dependency Wait Cycles,136717551.64,3481996.0,151524012.0,Cycles per kernel\n"
        "Wavefront Occupancy,604.69,125.1,774.27,Wavefronts\n"
    ),
    "15.1_Busy_and_stall_metrics": (
        "Metric,Avg,Min,Max,Unit\n"
        "Address Processing Unit Busy,20.94,12.81,22.78,Pct\n"
        "Address Stall,0.0,0.0,0.01,Pct\n"
        "Data Stall,2.33,1.17,11.13,Pct\n"
    ),
}

#: The measured child's result line as a profiler relays it: prefixed, not at the start of the line.
RELAYED_RESULT = (
    "   INFO    |-> [rocprofiler-sdk] " + profile_request.RESULT_PREFIX + json.dumps({"elapsed_ns": 1, "reps": 1})
)

#: The columns read here of what `ncu -i transposeCoalesced.ncu-rep --page raw --csv` (2026.2.1, NVIDIA's own sample
#: report) printed: the ids, a row of units, a row per launch.
NCU_RAW = (
    '"ID","Process ID","Process Name","Host Name","Kernel Name","Block Size","Grid Size",'
    '"SM_A.TriageSCG.l1tex__throughput.avg.pct_of_peak_sustained_elapsed",'
    '"gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"gpu__compute_memory_request_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"l1tex__throughput.avg.pct_of_peak_sustained_active","sm__memory_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"sm__warps_active.avg.pct_of_peak_sustained_active","smsp__maximum_warps_avg_per_active_cycle",'
    '"smsp__warps_active.avg.peak_sustained"\n'
    '"","","","","","","","%","%","%","%","%","%","%","warp","warp"\n'
    '"0","3662198","sharedBankConflicts","127.0.0.1","transposeCoalesced(float *, float *, int, int)","(32, 8, 1)",'
    '"(256, 256, 1)","","90.226317","61.916104","90.226317","90.479092","22.600872","93.892831","12.000000",'
    '"12.000000"\n'
)


def completed(
    cmd: list[str], returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)


def flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def write_tables(tables: pathlib.Path, sections: dict[str, str] | None = None) -> None:
    tables.mkdir(parents=True)
    (tables / "0.1_Top_Kernels.csv").write_text(TOP_KERNELS)
    for section, text in (SECTIONS if sections is None else sections).items():
        (tables / f"{section}.csv").write_text(text)


def unsealed(cmd: list[str]) -> list[str]:
    """``cmd`` with the grading seal's wrapper taken off, when it carries one."""
    if len(cmd) > 2 and pathlib.Path(cmd[2]).name == pathlib.Path(seal.__file__).name:
        return cmd[cmd.index("--") + 1 :]
    return cmd


def fake_rocprof_compute(
    *,
    records: bool = True,
    child_prints: bool = True,
    returncode: int = 0,
    output: str = "",
    top: str = KERNEL_TOP,
) -> Runner:
    """A rocprof-compute that writes what the real one writes, where the real one writes it. Its ``Kernel Time`` is the
    mean over the launches of the kernels ``-k`` names, of all without it: 15164.76 in the recorded table."""

    def averaged(cmd: list[str]) -> dict[str, str]:
        rows = compute_profiling.read_table(top)
        chosen = [rows[int(row)] for row in cmd[cmd.index("-k") + 1 :]] if "-k" in cmd else rows
        mean = sum(float(row["Sum(ns)"]) for row in chosen) / sum(float(row["Count"]) for row in chosen)
        name = "7.2_Wavefront_Runtime_Stats"
        return {**SECTIONS, name: SECTIONS[name].replace("Kernel Time,15164.76", f"Kernel Time,{mean:.2f}")}

    def run(
        cmd: list[str], *, env: dict[str, str], cwd: str, timeout: float, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        assert env.get("OMP_TOOL") == "disabled", "the counted child must start no OMPT tool, like the trace"
        cmd = unsealed(cmd)
        if cmd[1] == "profile":
            workload = pathlib.Path(flag_value(cmd, "-p"))
            if records:
                workload.mkdir(parents=True)
                (workload / compute_profiling.PMC_CSV).write_text("Dispatch_ID,Kernel_Name\n0,k\n")
            started = gpu_profiling.STARTED_LINE + "\n"
            return completed(cmd, returncode, stdout=started + (RELAYED_RESULT if child_prints else "") + output)
        if "--list-stats" in cmd:
            (pathlib.Path(flag_value(cmd, "-p")) / compute_profiling.KERNEL_TOP_CSV).write_text(top)
            return completed(cmd)
        name = flag_value(cmd, "--output-name")
        if flag_value(cmd, "--output-format") == "csv":
            write_tables(pathlib.Path(cwd) / name, averaged(cmd))
        else:
            (pathlib.Path(cwd) / f"{name}.txt").write_text("0. Top Stats\n")
        return completed(cmd)

    return run


def fake_ncu(*, records: bool = True, returncode: int = 0, output: str = "", raw: str = NCU_RAW) -> Runner:
    """An ncu 2026.3, which records at its -o path, compressed when that names no suffix, and exports it back as details or raw CSV."""

    def run(
        cmd: list[str], *, env: dict[str, str], cwd: str, timeout: float, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        cmd = unsealed(cmd)
        if cmd[1] == "-i":
            return completed(cmd, stdout=raw if "--csv" in cmd else "Speed Of Light\n  Memory Throughput 96.49 %\n")
        if records:
            target = pathlib.Path(flag_value(cmd, "-o"))
            (target if target.suffix == ".ncu-rep" else target.with_name(f"{target.name}.ncu-repz")).write_bytes(b"rep")
        return completed(cmd, returncode, stdout=profile_request.RESULT_PREFIX + "{}\n" + output)

    return run


def test_the_top_kernels_table_is_read_hottest_first_with_the_wrapped_name_joined() -> None:
    """A name split across two lines by the tool would not match the trace's kernel name otherwise."""
    kernels = compute_profiling.top_kernels(compute_profiling.read_table(TOP_KERNELS))
    assert [kernel["name"] for kernel in kernels] == [
        "smoke_axpy(float, float const*, float*, int)",
        "__amd_rocclr_fillBufferAligned",
    ]
    assert kernels[0] == {
        "name": "smoke_axpy(float, float const*, float*, int)",
        "origin": "submission",
        "count": 20,
        "total_ns": 319074.0,
        "mean_ns": 15953.7,
        "median_ns": 15938.5,
        "time_pct": 95.64,
    }


def test_a_cell_the_tool_wrote_as_na_is_null_never_zero() -> None:
    """``N/A`` bank conflicts are an unmeasured rate; 0.0 would read as an LDS with no conflicts."""
    rows = compute_profiling.section_metrics(
        "2.1_System_Speed-of-Light", compute_profiling.read_table(SECTIONS["2.1_System_Speed-of-Light"])
    )
    conflicts = next(row for row in rows if row["metric"] == "LDS Bank Conflicts/Access")
    assert conflicts["value"] is None, conflicts
    assert conflicts["pct_of_peak"] is None, conflicts
    assert conflicts["peak"] == 32.0, conflicts
    assert conflicts["unit"] == "Conflicts/access", conflicts
    occupancy = next(row for row in rows if row["metric"] == "Wavefront Occupancy")
    assert (occupancy["value"], occupancy["peak"], occupancy["pct_of_peak"]) == (604.69, 7296.0, 8.29)


def test_a_table_without_peak_columns_reports_its_min_and_max_and_null_peak() -> None:
    rows = compute_profiling.section_metrics(
        "7.1_Wavefront_Launch_Stats", compute_profiling.read_table(SECTIONS["7.1_Wavefront_Launch_Stats"])
    )
    assert rows[2] == {
        "section": "7.1_Wavefront_Launch_Stats",
        "metric": "VGPRs",
        "value": 8.36,
        "unit": "Registers",
        "min": 8.0,
        "max": 12.0,
        "peak": None,
        "pct_of_peak": None,
    }


def test_an_analysis_table_the_tool_did_not_write_is_named_as_missing(tmp_path: pathlib.Path) -> None:
    """A dropped table must not read as a kernel with no stalls."""
    sections = {name: text for name, text in SECTIONS.items() if name != "15.1_Busy_and_stall_metrics"}
    write_tables(tmp_path / "tables", sections=sections)
    metrics, missing = compute_profiling.rocprof_compute_tables(tmp_path / "tables", "")
    assert metrics
    assert missing == "rocprof-compute wrote no table for: 15.1_Busy_and_stall_metrics", missing
    assert {row["section"] for row in metrics} == set(sections)


def test_an_analysis_without_its_tables_is_a_report_missing_refusal(tmp_path: pathlib.Path) -> None:
    (tmp_path / "tables").mkdir()
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.rocprof_compute_tables(tmp_path / "tables", "analysis crashed: KeyError")
    assert refused.value.cause == "rocprof_report_missing"
    assert "analysis crashed: KeyError" in str(refused.value), "the refusal must quote the analyze output"


def test_ncu_metrics_are_read_from_the_launch_row_of_a_real_export() -> None:
    # Reproducer (never remove): the L1/TEX id did not exist, and the three memory limits were never collected, while
    # `metrics_missing` stayed null (profiler review, finding 6).
    launch = compute_profiling.ncu_launch(NCU_RAW)
    assert launch["Kernel Name"] == "transposeCoalesced(float *, float *, int, int)"
    metrics = compute_profiling.ncu_metrics(launch)
    assert [row["metric"] for row in metrics] == list(compute_profiling.NCU_METRICS)
    assert [row["value"] for row in metrics] == [
        90.226317,
        90.226317,
        61.916104,
        22.600872,
        90.479092,
        93.892831,
        12.0,
        12.0,
    ]


@pytest.mark.parametrize(
    "raw",
    ["", "Usage: ncu [options]\n", NCU_RAW.rsplit('"0",', 1)[0]],
    ids=["empty", "not-a-table", "no-launch-row"],
)
def test_an_ncu_export_without_a_counted_launch_yields_no_rows(raw: str) -> None:
    assert compute_profiling.ncu_metrics(compute_profiling.ncu_launch(raw)) == []


@pytest.mark.parametrize(
    ("device_kernel", "expected_filter"),
    # Reproducer (never remove): `-k` matches the bare function name unless told otherwise, so the name the trace
    # reports, with its arguments, matched no launch (profiler review, finding 5).
    [(None, []), ("k(double *, int)", ["--kernel-name-base", "demangled", "-k", "k(double *, int)"])],
    ids=["first-launch", "exact-kernel"],
)
def test_ncu_counts_one_launch_after_the_warmup_launches(device_kernel: str | None, expected_filter: list[str]) -> None:
    child = ["python", "-m", "child"]
    argv = compute_profiling.ncu_record_argv(
        "ncu", pathlib.Path("/r/report"), child, skip=1, device_kernel=device_kernel
    )
    assert argv == [
        "ncu",
        "--set",
        "basic",
        "--section",
        "MemoryWorkloadAnalysis",
        "--rename-kernels",
        "no",
        "-c",
        "1",
        "-s",
        "1",
        *expected_filter,
        "-o",
        "/r/report.ncu-rep",
        "-f",
        "--",
        *child,
    ]


def test_a_regex_device_kernel_is_refused_before_the_host_is_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    """``regex:k`` also matches every kernel whose name CONTAINS k, and the report says so only in its header."""

    def probed(language: str) -> str:
        raise AssertionError("the host was probed for a request that is malformed")

    monkeypatch.setattr(compute_profiling, "compute_check", probed)
    with pytest.raises(ValueError, match="exact kernel name"):
        compute_profiling.profile_compute_submission(
            Submission(language=Language.C, source="void gemm_fp64(void) {}"),
            Task("gemm", SourceMode.RESTRICTED, Language.C),
            preset=Preset.S,
            home=(pathlib.Path("/j"), "/a"),
            device_kernel="regex:gemm",
        )


def test_an_amd_host_without_rocprof_compute_is_refused_by_that_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The trace can be present while the compute profiler is not; 'rocprof_missing' would send the reader wrong."""
    monkeypatch.setattr(gpu_profiling, "rocprof_check", lambda: ("rocprofv3", "/opt/rocm/bin/rocprofv3"))
    monkeypatch.setattr(compute_profiling.shutil, "which", lambda name: None)
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.compute_check(Language.HIP)
    assert refused.value.cause == "rocprof_compute_missing"

    # A host that fails the device gate is refused with the trace's cause.
    def no_gpu() -> tuple[str, str]:
        raise GpuProfilerUnavailable("no_amd_gpu", "/dev/kfd is absent")

    monkeypatch.setattr(gpu_profiling, "rocprof_check", no_gpu)
    with pytest.raises(GpuProfilerUnavailable) as no_device:
        compute_profiling.compute_check(Language.HIP)
    assert no_device.value.cause == "no_amd_gpu"


@pytest.mark.parametrize(
    ("linux", "tools", "device", "cause"),
    [(False, {"ncu"}, True, "not_linux"), (True, set(), True, "ncu_missing"), (True, {"ncu"}, False, "no_gpu")],
)
def test_an_nvidia_host_that_cannot_count_is_refused_by_the_first_gate_it_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, linux: bool, tools: set[str], device: bool, cause: str
) -> None:
    nvidiactl = tmp_path / "nvidiactl"
    if device:
        nvidiactl.write_text("")
    monkeypatch.setattr(compute_profiling.osinfo, "IS_LINUX", linux)
    monkeypatch.setattr(compute_profiling.shutil, "which", lambda name: f"/usr/bin/{name}" if name in tools else None)
    monkeypatch.setattr(gpu_profiling, "NVIDIA_DEVICE", nvidiactl)
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.compute_check(Language.CUDA)
    assert refused.value.cause == cause


def test_an_amd_counted_run_reads_the_tables_and_leaves_the_whole_report_to_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(gpu_profiling, "run_command", fake_rocprof_compute())
    run = compute_profiling.amd_compute_once(tmp_path, REQUEST, exe="rpc", device_kernel=None, budget=NO_DEADLINE)
    assert run.tool == "rocprof-compute"
    assert run.metrics_missing is None
    assert run.kernels is not None
    assert run.kernels[0]["time_pct"] == 95.64
    assert len(run.metrics) == sum(text.count("\n") - 1 for text in SECTIONS.values())
    staged = sorted(path.relative_to(run.produced).as_posix() for path in run.produced.rglob("*") if path.is_file())
    assert "workload/pmc_perf.csv" in staged, staged
    assert "analysis/report.txt" in staged, staged
    assert "analysis/tables/0.1_Top_Kernels.csv" in staged, staged


@pytest.mark.parametrize(
    ("records", "child_prints", "returncode", "output", "cause"),
    [
        (False, True, 1, "HSA_STATUS_ERROR_OUT_OF_RESOURCES: rocr: unable to open /dev/kfd", "kfd_permission_denied"),
        (False, True, 2, "ModuleNotFoundError: No module named 'rocprof_compute_base'", "rocprof_failed"),
        (False, True, 0, "", "rocprof_report_missing"),
        # A recording of a crashed program is not a profile of the submission: the program's failure.
        (True, False, 139, "Segmentation fault", ""),
    ],
    ids=["device-access", "tool-crashed", "clean-exit-no-recording", "child-never-printed-a-result"],
)
def test_an_amd_counted_run_that_leaves_no_recording_is_refused_by_why(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    records: bool,
    child_prints: bool,
    returncode: int,
    output: str,
    cause: str,
) -> None:
    monkeypatch.setattr(
        gpu_profiling,
        "run_command",
        fake_rocprof_compute(records=records, child_prints=child_prints, returncode=returncode, output=output),
    )
    if not cause:
        with pytest.raises(
            profiling.ProfiledRunFailed, match=r"run failed under rocprof-compute \(exit 139\): Segmentation fault"
        ):
            compute_profiling.amd_compute_once(tmp_path, REQUEST, exe="rpc", device_kernel=None, budget=NO_DEADLINE)
        return
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.amd_compute_once(tmp_path, REQUEST, exe="rpc", device_kernel=None, budget=NO_DEADLINE)
    assert refused.value.cause == cause
    assert cause in gpu_profiling.CAUSES
    if output:
        assert output[-40:] in str(refused.value), "the refusal must quote what the tool said"


#: Two kernels of a submission beside the judge's and the runtime's, hottest first as the tool writes them.
MIXED_TOP = (
    "Kernel_Name,Count,Sum(ns),Mean(ns),Median(ns),Pct\n"
    "__amd_rocclr_copyBuffer,6,6000,1000,1000,46.15\n"
    '"gemm_k(double const*, long)",2,4000,2000,2000,30.77\n'
    "cupy_fill,2,2000,1000,1000,15.38\n"
    "scale_k(double*),2,1000,500,500,7.69\n"
)


# Reproducer (never remove): the analysis averaged over every launch in the process, so the judge's copies and fills moved
# the metrics of a submission, and `ncu` answered another question than `rocprof-compute` (profiler review, round 2,
# finding 2). 15164.76 is the mean of the recorded MI300A table over both of its kernels.
@pytest.mark.parametrize(
    ("top", "device_kernel", "counted", "kernel_time"),
    [
        (KERNEL_TOP, None, ["smoke_axpy(float, float const*, float*, int)"], 15953.7),
        (MIXED_TOP, None, ["gemm_k(double const*, long)", "scale_k(double*)"], 1250.0),
        (MIXED_TOP, "scale_k(double*)", ["scale_k(double*)"], 500.0),
    ],
    ids=["recorded", "own-kernels", "named-kernel"],
)
def test_an_amd_counted_run_analyzes_the_submissions_kernels_alone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    top: str,
    device_kernel: str | None,
    counted: list[str],
    kernel_time: float,
) -> None:
    monkeypatch.setattr(gpu_profiling, "run_command", fake_rocprof_compute(top=top))
    run = compute_profiling.amd_compute_once(
        tmp_path, REQUEST, exe="rpc", device_kernel=device_kernel, budget=NO_DEADLINE
    )
    assert [row["value"] for row in run.metrics if row["metric"] == "Kernel Time"] == [kernel_time]
    assert run.counted_kernels == counted
    assert run.kernels is not None
    assert len(run.kernels) == top.count("\n") - 1, "the table still shows every kernel, each with its origin"


def test_a_device_kernel_the_submission_did_not_launch_is_refused_with_those_it_did(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(gpu_profiling, "run_command", fake_rocprof_compute(top=MIXED_TOP))
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.amd_compute_once(tmp_path, REQUEST, exe="rpc", device_kernel="cupy_fill", budget=NO_DEADLINE)
    assert refused.value.cause == "no_kernels"
    assert "scale_k(double*)" in str(refused.value), "the refusal names what can be asked for"


def test_an_amd_counted_run_whose_top_kernels_table_is_empty_saw_no_kernels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """An empty table reads exactly like a kernel that cost nothing."""
    header_only = TOP_KERNELS.splitlines()[0] + "\n"
    monkeypatch.setattr(gpu_profiling, "run_command", fake_rocprof_compute(top=header_only))
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.amd_compute_once(tmp_path, REQUEST, exe="rpc", device_kernel=None, budget=NO_DEADLINE)
    assert refused.value.cause == "no_kernels"


def test_an_nvidia_counted_launch_exports_its_details_and_raw_metrics_beside_the_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(gpu_profiling, "run_command", fake_ncu())
    run = compute_profiling.nvidia_compute_once(
        tmp_path, REQUEST, exe="ncu", skip=1, device_kernel=None, budget=NO_DEADLINE
    )
    assert run.tool == "ncu", "ncu counts one launch; it has no per-kernel share table"
    assert run.kernels is None, "ncu counts one launch; it has no per-kernel share table"
    assert len(run.metrics) == len(compute_profiling.NCU_METRICS)
    assert run.metrics_missing is None
    assert run.counted_kernels == ["transposeCoalesced(float *, float *, int, int)"]
    assert sorted(path.name for path in run.produced.iterdir()) == ["details.txt", "raw.csv", "report.ncu-rep"]
    assert "Memory Throughput" in (run.produced / "details.txt").read_text()


def test_what_the_child_planted_for_the_judges_exports_is_never_written_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # Reproducer (never remove): the judge wrote details.txt and the analysis into the folder agent code could write
    # first, unsealed, so a link planted there redirected the write (profiler review, finding 15).
    root = tmp_path / "root"
    root.mkdir()
    victim = tmp_path / "judge-file"
    victim.write_text("untouched")
    record = fake_ncu()
    commands: list[list[str]] = []

    def run(
        cmd: list[str], *, env: dict[str, str], cwd: str, timeout: float, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        commands.append(cmd)
        if len(commands) == 1:
            for name in (compute_profiling.NCU_DETAILS, compute_profiling.NCU_RAW):
                (root / compute_profiling.NCU_DIR / name).symlink_to(victim)
        return record(cmd, env=env, cwd=cwd, timeout=timeout, stdin=stdin)

    monkeypatch.setattr(gpu_profiling, "run_command", run)
    done = compute_profiling.nvidia_compute_once(
        root, REQUEST, exe="ncu", skip=1, device_kernel=None, budget=NO_DEADLINE
    )
    assert victim.read_text() == "untouched"
    assert sorted(path.name for path in done.produced.iterdir()) == ["details.txt", "raw.csv", "report.ncu-rep"]
    # ncu connects to its target over 127.0.0.1, and its child is not sealed a second time (finding 7).
    assert len(commands) == 3
    for cmd in commands:
        assert pathlib.Path(cmd[2]).name == pathlib.Path(seal.__file__).name, cmd
        assert "--loopback" in cmd
    inner = unsealed(commands[0])
    assert inner[inner.index("--") + 1 :] == gpu_profiling.measured_argv(sealed_outside=True)


def test_an_nvidia_report_names_each_metric_it_has_no_value_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    absent = "sm__memory_throughput.avg.pct_of_peak_sustained_elapsed"
    monkeypatch.setattr(gpu_profiling, "run_command", fake_ncu(raw=NCU_RAW.replace(absent, "renamed")))
    run = compute_profiling.nvidia_compute_once(
        tmp_path, REQUEST, exe="ncu", skip=1, device_kernel=None, budget=NO_DEADLINE
    )
    assert len(run.metrics) == len(compute_profiling.NCU_METRICS) - 1
    assert run.metrics_missing is not None
    assert [name for name in compute_profiling.NCU_METRICS if name in run.metrics_missing] == [absent]


def test_an_nvidia_raw_export_with_no_known_metric_names_the_details_file_instead(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(gpu_profiling, "run_command", fake_ncu(raw="Usage: ncu [options]\n"))
    run = compute_profiling.nvidia_compute_once(
        tmp_path, REQUEST, exe="ncu", skip=1, device_kernel=None, budget=NO_DEADLINE
    )
    assert run.metrics == []
    assert run.metrics_missing is not None, run.metrics_missing
    assert "details.txt" in run.metrics_missing, run.metrics_missing


@pytest.mark.parametrize(
    ("returncode", "output", "cause"),
    [
        (1, "ERR_NVGPUCTRPERM: profiling is restricted to administrator users", "insufficient_permissions"),
        (1, "Failed to initialize CUPTI", "ncu_failed"),
        (0, "No kernel launches matched the filter", "ncu_report_missing"),
    ],
    ids=["permission-gate", "tool-failed", "no-launch-matched"],
)
def test_an_nvidia_counted_launch_that_leaves_no_report_is_refused_by_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, returncode: int, output: str, cause: str
) -> None:
    monkeypatch.setattr(gpu_profiling, "run_command", fake_ncu(records=False, returncode=returncode, output=output))
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.nvidia_compute_once(
            tmp_path, REQUEST, exe="ncu", skip=1, device_kernel=None, budget=NO_DEADLINE
        )
    assert refused.value.cause == cause
    assert cause in gpu_profiling.CAUSES
    assert output in str(refused.value)


def test_a_counted_submission_stages_its_report_into_the_agent_s_shared_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The sandbox is deleted when the request ends; the report the payload points at must outlive it."""
    shared = tmp_path / "shared"
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(shared))
    monkeypatch.setattr(compute_profiling, "compute_check", lambda language: "/opt/rocm/bin/rocprof-compute")
    monkeypatch.setattr(gpu_profiling, "traces_amd", lambda language: True)
    monkeypatch.setattr(gpu_profiling, "run_command", fake_rocprof_compute())
    home = report_staging.report_home(None, "setup.n0.p1.w2", "rocprof-compute", "r1")
    payload = compute_profiling.profile_compute_submission(
        Submission(language=Language.C, source="void gemm_fp64(void) {}"),
        Task("gemm", SourceMode.RESTRICTED, Language.C),
        preset=Preset.S,
        home=home,
    )
    assert payload["build_ok"] is True
    agent_dir = f"{shared}/profile-reports/setup.n0.p1.w2/profile/rocprof-compute/r1"
    assert payload["report_dir"] == agent_dir, payload["report_omitted"]
    assert payload["report_omitted"] == [], payload["report_omitted"]
    for relative in ("workload/pmc_perf.csv", "analysis/report.txt", "analysis/tables/0.1_Top_Kernels.csv"):
        assert relative in payload["report_files"], payload["report_files"]
        assert (pathlib.Path(agent_dir) / relative).is_file(), f"{relative} is listed but was not copied"
    assert payload["reps"] == compute_profiling.DEFAULT_REPS, "every replay repeats every rep; one is the default"
    assert "no number here is a time" in payload["note"]
    assert payload["note"] in payload["text"]


def test_a_counted_submission_that_wedges_is_a_timed_out_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))
    monkeypatch.setattr(compute_profiling, "compute_check", lambda language: "rpc")
    monkeypatch.setattr(gpu_profiling, "traces_amd", lambda language: True)

    def wedge(
        cmd: list[str], *, env: dict[str, str], cwd: str, timeout: float, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(gpu_profiling, "run_command", wedge)
    monkeypatch.setenv("JUDGE_UPSTREAM_TIMEOUT_SECONDS", "100")
    with pytest.raises(GpuProfilerUnavailable) as refused:
        compute_profiling.profile_compute_submission(
            Submission(language=Language.C, source="void gemm_fp64(void) {}"),
            Task("gemm", SourceMode.RESTRICTED, Language.C),
            preset=Preset.S,
            home=(tmp_path / "j", str(tmp_path / "j")),
        )
    assert refused.value.cause == "timed_out"
    past = re.search(r"ran past ([0-9.]+)s", str(refused.value))
    assert past, str(refused.value)
    assert float(past[1]) <= 50.0, "the cap must end the profile before the router gives up on it"


def test_a_payload_built_from_the_real_tables_stays_small_enough_to_keep_in_context(tmp_path: pathlib.Path) -> None:
    """The answer stays in the agent's context for the rest of the episode; the tables it leaves out are staged."""
    write_tables(tmp_path / "tables")
    metrics, missing = compute_profiling.rocprof_compute_tables(tmp_path / "tables", "")
    kernels = compute_profiling.top_kernels(compute_profiling.read_table(KERNEL_TOP))
    run = compute_profiling.ComputeRun("rocprof-compute", tmp_path, kernels, ["k"], metrics, missing)
    staged = report_staging.StagedReport("/shared/r", ("a.csv",) * 60, (("big.bin", "over the cap"),))
    payload = compute_profiling.compute_payload(
        Task("gemm", SourceMode.RESTRICTED, Language.HIP),
        run,
        staged,
        preset=Preset.S,
        datatype="float64",
        symbol="gemm_fp64",
        reps=1,
        warmup=1,
    )
    assert len(json.dumps(payload)) < 20_000, len(json.dumps(payload))
    assert "LDS Bank Conflicts/Access" in payload["text"]
    assert "not copied: big.bin -- over the cap" in payload["text"]


@pytest.mark.parametrize(
    ("language", "tool", "other"),
    [
        ("hip", "ncu", "rocprof-compute"),
        ("cuda", "rocprof-compute", "ncu"),
        (None, "ncu", "counts a device submission"),
    ],
    ids=["hip-with-ncu", "cuda-with-rocprof-compute", "host-submission"],
)
def test_the_other_vendor_s_compute_profiler_is_a_400_naming_this_one(
    make_judge: JudgeFactory, language: str | None, tool: str, other: str
) -> None:
    from tests.test_gpu_profiling import gpu_submission

    body = {"tool": tool} if language is None else {**gpu_submission(language).to_json(), "tool": tool}
    status, answer = post_profile(make_judge(service_requests.ServiceConfig())[1], body)
    assert status == 400, answer
    assert other in str(answer["error"]), answer


def test_the_route_hands_the_compute_profiler_its_reps_kernel_and_a_home_under_the_shared_folder(
    make_judge: JudgeFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Inline source has no folder of its own, so the report lands under the run's identity."""
    from tests.test_gpu_profiling import gpu_submission

    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))
    seen: dict[str, object] = {}

    def record(submission: Submission, task: Task, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {"build_ok": False, "kernel": task.kernel, "language": task.language.text, "detail": "recorded"}

    monkeypatch.setattr(compute_profiling, "profile_compute_submission", record)
    fields = {
        **gpu_submission("cuda").to_json(),
        "tool": "ncu",
        "reps": 2,
        "device_kernel": "k",
        "episode_id": "setup.n0",
    }
    status, answer = post_profile(make_judge(service_requests.ServiceConfig())[1], fields)
    assert (status, answer.get("detail")) == (200, "recorded"), answer
    assert (seen["reps"], seen["device_kernel"]) == (2, "k"), seen
    judge_dir, agent_dir = seen["home"]
    assert re.fullmatch(
        rf"{re.escape(str(tmp_path))}/profile-reports/setup\.n0/profile/ncu/\d{{8}}T\d{{6}}-[0-9a-f]{{6}}", agent_dir
    )
    assert judge_dir == pathlib.Path(agent_dir), (judge_dir, agent_dir)


def test_every_cause_the_compute_module_raises_is_a_documented_gpu_cause() -> None:
    """An undocumented cause is a 503 an agent cannot branch on."""
    tree = ast.parse(pathlib.Path(compute_profiling.__file__).read_text())
    raised = {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "GpuProfilerUnavailable"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }
    refusals = {
        cause
        for refusal in (compute_profiling.AMD_REFUSALS, compute_profiling.NVIDIA_REFUSALS)
        for cause in (refusal.denied, refusal.failed, refusal.missing)
    }
    assert raised, "no GpuProfilerUnavailable call found; the AST walk stopped matching"
    assert not (raised | refusals) - set(gpu_profiling.CAUSES), sorted((raised | refusals) - set(gpu_profiling.CAUSES))


def test_no_message_the_compute_module_returns_hands_the_agent_a_command() -> None:
    """The judge runs the profiler on the graded build; a command line in a refusal invites a different build."""
    tree = ast.parse(pathlib.Path(compute_profiling.__file__).read_text())
    outward = [
        compute_profiling.NOT_A_TIME_NOTE,
        compute_profiling.AMD_REFUSALS.fix,
        compute_profiling.NVIDIA_REFUSALS.fix,
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "GpuProfilerUnavailable":
            outward += [
                part.value
                for arg in node.args
                for part in ast.walk(arg)
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            ]
    runnable = re.compile(r"\b(ncu|rocprof-compute)\s+(-{1,2}\w|profile|analyze)")
    for text in outward:
        assert not runnable.search(text), text


#: The device half of a device-resident HIP gemm: the kernel and the launcher the host entry calls.
HIP_GEMM_KERNELS = r"""
#include <hip/hip_runtime.h>
__global__ void gemm_k(const double *A, const double *B, double *C,
                       long NI, long NJ, long NK, double alpha, double beta) {
    long i = (long)blockIdx.y * blockDim.y + threadIdx.y;
    long j = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < NI && j < NJ) {
        double s = 0.0;
        for (long l = 0; l < NK; l++) s += A[i*NK + l] * B[l*NJ + j];
        C[i*NJ + j] = alpha * s + beta * C[i*NJ + j];
    }
}
extern "C" void gemm_fp64_launch(const double *A, const double *B, double *C,
        long NI, long NJ, long NK, double alpha, double beta) {
    dim3 block(16, 16), grid((unsigned)((NJ + 15) / 16), (unsigned)((NI + 15) / 16));
    hipLaunchKernelGGL(gemm_k, grid, block, 0, 0, A, B, C, NI, NJ, NK, alpha, beta);
    hipDeviceSynchronize();
}
"""


@pytest.mark.amd
def test_rocprof_compute_counts_a_hip_kernel_and_stages_its_whole_report_on_an_amd_gpu(
    make_judge: JudgeFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """What every fixture above stands in for: a real recording, real analysis tables, a real copy."""
    from tests.test_agent_bench import DEVICE_CUDA_GEMM_HOST

    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))
    submission = Submission(language=Language.HIP, source=DEVICE_CUDA_GEMM_HOST, device_source=HIP_GEMM_KERNELS)
    body = (
        tools.JudgeClient(make_judge(service_requests.ServiceConfig())[1])
        .profile(submission, "gemm", tool="rocprof-compute", reps=1)
        .root
    )
    assert isinstance(body, DeviceCountReport), body
    assert body.build_ok is True, body
    assert any("gemm_k" in str(kernel["name"]) for kernel in body.kernels), body.kernels
    assert len(body.counted_kernels) == 1, body.counted_kernels
    assert "gemm_k" in body.counted_kernels[0], body.counted_kernels
    sections = {row["section"] for row in body.metrics}
    assert sections == set(compute_profiling.ROCPROF_COMPUTE_SECTIONS), body.metrics_missing
    report = pathlib.Path(str(body.report_dir))
    assert report.is_relative_to(tmp_path), report
    for relative in ("workload/pmc_perf.csv", "analysis/report.txt", "analysis/tables/0.1_Top_Kernels.csv"):
        assert relative in body.report_files, body.report_files
        assert (report / relative).is_file(), body.report_files
    assert body.report_omitted == [], body.report_omitted


@pytest.mark.nvidia
def test_ncu_counts_one_cuda_launch_and_stages_its_whole_report_on_an_nvidia_gpu(
    make_judge: JudgeFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """As the page tells an agent: the trace names the kernel, and that name selects the launch to count."""
    from tests.test_agent_bench import DEVICE_CUDA_GEMM_HOST, DEVICE_CUDA_GEMM_KERNELS

    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(tmp_path))
    submission = Submission(
        language=Language.CUDA, source=DEVICE_CUDA_GEMM_HOST, device_source=DEVICE_CUDA_GEMM_KERNELS
    )
    client = tools.JudgeClient(make_judge(service_requests.ServiceConfig())[1])
    trace = client.profile(submission, "gemm", tool="nsys", reps=1).root
    assert isinstance(trace, DeviceTraceReport), trace
    (name,) = [str(kernel["name"]) for kernel in trace.kernels if "gemm_k" in str(kernel["name"])]
    body = client.profile(submission, "gemm", tool="ncu", reps=1, device_kernel=name).root
    assert isinstance(body, DeviceCountReport), body
    assert body.build_ok is True, body
    assert body.kernels is None
    assert body.metrics_missing is None, body.metrics_missing
    assert body.counted_kernels == [name]
    report = pathlib.Path(str(body.report_dir))
    for name in ("details.txt", "raw.csv"):
        assert name in body.report_files, body.report_files
        assert (report / name).is_file(), body.report_files
    assert any(str(name).endswith(".ncu-rep") for name in body.report_files), body.report_files


def test_an_amd_counted_run_is_sealed_outside_rocprof_compute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """rocprof-compute drives the rocprofiler-sdk preload, whose threads start again in every forked child, so a seal
    run UNDER it can never enter its namespaces (EINVAL)."""
    seen: list[list[str]] = []
    fake = fake_rocprof_compute()

    def run(
        cmd: list[str], *, env: dict[str, str], cwd: str, timeout: float, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        return fake(cmd, env=env, cwd=cwd, timeout=timeout, stdin=stdin)

    monkeypatch.setattr(gpu_profiling, "run_command", run)
    compute_profiling.amd_compute_once(tmp_path, REQUEST, exe="rpc", device_kernel=None, budget=NO_DEADLINE)
    profile = next(cmd for cmd in seen if "profile" in cmd)
    wrapper = pathlib.Path(seal.__file__).name
    assert pathlib.Path(profile[2]).name == wrapper, profile
    assert f"--keep={tmp_path}" in profile, "the sandbox root holds the workload the profiler writes"
    inner = profile[profile.index("--") + 1 :]
    assert inner[:2] == ["rpc", "profile"], inner
    assert inner[inner.index("--") + 1 :] == gpu_profiling.measured_argv(
        sealed_outside=True, request_file=tmp_path / "compute_request.json"
    )
