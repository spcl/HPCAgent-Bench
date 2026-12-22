# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Append this node's CPU, memory and GPU utilization to ``<out dir>/<role>-<host>.csv`` until SIGTERM.

    python3 node_monitor.py --role vllm --out-dir RUN_DIR/monitor --interval-s 5 --smi-timeout-s 30

Run by path in every role's image: standard library only. A failed read is a blank field, never the end of the loop.
``monitor_report.py`` reads the files. ``gpu_pct`` is the mean over the GPUs, and ``gpu<i>_pct`` follow the fixed
columns in the smi tool's own order.
"""

import argparse
import contextlib
import dataclasses
import json
import os
import pathlib
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence

__all__ = ["COLUMNS", "GpuSample", "Monitor", "cpu_percent", "main", "parse_amd_smi", "parse_rocm_smi"]

COLUMNS = ("ts", "cpu_pct", "load1", "mem_used_mib", "mem_total_mib", "gpu_pct", "vram_used_mib", "vram_total_mib")
MIB = 1048576
ROCM_SMI = ("rocm-smi", "--showuse", "--showmeminfo", "vram", "--json")
AMD_SMI = ("amd-smi", "metric", "-u", "--json")


@dataclasses.dataclass(frozen=True, slots=True)
class GpuSample:
    """One smi answer: a use percentage per GPU, and the node's VRAM in bytes where the tool reports it."""

    use: tuple[float, ...] = ()
    vram_used: int | None = None
    vram_total: int | None = None


def fields(node: object, key: str) -> Iterator[object]:
    """Every value under ``key`` at any depth of a JSON answer, in document order."""
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                yield value
            else:
                yield from fields(value, key)
    elif isinstance(node, list):
        for item in node:
            yield from fields(item, key)


def number(value: object) -> float | None:
    """A field as a number (the tools quote some), None when it is none (``N/A``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def total(answer: object, key: str) -> int | None:
    values = [value for value in map(number, fields(answer, key)) if value is not None]
    return int(sum(values)) or None


def decode(text: str) -> object:
    """The JSON of an smi answer, behind any warning lines the tool prints first. None when there is none."""
    start = min((at for at in (text.find("{"), text.find("[")) if at >= 0), default=0)
    try:
        return json.JSONDecoder().raw_decode(text, start)[0]
    except ValueError:
        return None


def parse_rocm_smi(text: str) -> GpuSample:
    """``rocm-smi --showuse --showmeminfo vram --json``. Text that is no JSON is an empty sample."""
    answer = decode(text)
    use = [value for value in map(number, fields(answer, "GPU use (%)")) if value is not None]
    return GpuSample(tuple(use), total(answer, "VRAM Total Used Memory (B)"), total(answer, "VRAM Total Memory (B)"))


def parse_amd_smi(text: str) -> GpuSample:
    """``amd-smi metric -u --json``, which reports use only."""
    found = [number(value) for item in fields(decode(text), "gfx_activity") for value in fields(item, "value")]
    return GpuSample(tuple(value for value in found if value is not None))


PARSERS = {ROCM_SMI: parse_rocm_smi, AMD_SMI: parse_amd_smi}


def smi(command: Sequence[str], timeout_s: float) -> str | None:
    """The tool's answer, None when it is missing, fails or hangs. A wedged driver costs one blank sample: the tool is
    killed with its children and never waited for, since one stuck in the kernel does not die."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
        try:
            tool = subprocess.Popen(list(command), stdout=out, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            return None
        try:
            status = tool.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(tool.pid, signal.SIGKILL)
            return None
        out.seek(0)
        return out.read() if status == 0 else None


def cpu_times() -> tuple[int, ...]:
    """The numeric fields of ``/proc/stat``'s ``cpu`` line, empty when unreadable."""
    with contextlib.suppress(OSError, ValueError):
        for line in pathlib.Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu "):
                return tuple(int(field) for field in line.split()[1:])
    return ()


def cpu_percent(before: Sequence[int], after: Sequence[int]) -> str:
    """Busy share between two :func:`cpu_times` (idle and iowait count as idle), blank without two readings."""
    if len(before) < 5 or len(after) < 5:
        return ""
    elapsed = sum(after) - sum(before)
    idle = after[3] + after[4] - before[3] - before[4]
    return f"{(elapsed - idle) / elapsed * 100:.1f}" if elapsed > 0 else ""


def load1() -> str:
    try:
        return f"{os.getloadavg()[0]:.2f}"
    except OSError:
        return ""


def memory_mib() -> tuple[str, str]:
    """Used and total memory."""
    try:
        lines = pathlib.Path("/proc/meminfo").read_text().splitlines()
        kib = {name: int(rest.split()[0]) for name, colon, rest in (line.partition(":") for line in lines) if colon}
        return str((kib["MemTotal"] - kib["MemAvailable"]) // 1024), str(kib["MemTotal"] // 1024)
    except (OSError, ValueError, KeyError, IndexError):
        return "", ""


class Monitor:
    """The sampler of one node: the GPU tool probed once, the CSV and its header width."""

    __slots__ = ("command", "csv", "gpus", "smi_timeout_s")

    def __init__(self, csv: pathlib.Path, smi_timeout_s: float) -> None:
        self.csv = csv
        self.smi_timeout_s = smi_timeout_s
        self.command: tuple[str, ...] | None = None
        self.gpus = 0
        for command in (ROCM_SMI, AMD_SMI):
            answer = smi(command, smi_timeout_s) if shutil.which(command[0]) else None
            if answer is not None:
                self.command, self.gpus = command, len(PARSERS[command](answer).use)
                break
        csv.parent.mkdir(parents=True, exist_ok=True)
        if csv.is_file() and csv.stat().st_size:
            # A relaunch keeps the file's header, so its rows keep that width.
            with csv.open(encoding="utf-8") as handle:
                self.gpus = len(handle.readline().strip().split(",")) - len(COLUMNS)
        else:
            csv.write_text(",".join([*COLUMNS, *(f"gpu{index}_pct" for index in range(self.gpus))]) + "\n")

    def gpu_fields(self) -> list[str]:
        answer = smi(self.command, self.smi_timeout_s) if self.command is not None else None
        sample = PARSERS[self.command](answer) if self.command is not None and answer is not None else GpuSample()
        mean = f"{sum(sample.use) / len(sample.use):.1f}" if sample.use else ""
        vram = ["" if size is None else str(size // MIB) for size in (sample.vram_used, sample.vram_total)]
        each = [f"{value:g}" for value in sample.use[: self.gpus]]
        return [mean, *vram, *each, *[""] * (self.gpus - len(each))]

    def run(self, interval_s: float, stop: threading.Event) -> None:
        """A row every ``interval_s`` until ``stop``."""
        before = cpu_times()
        while not stop.wait(interval_s):
            after = cpu_times()
            row = [
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                cpu_percent(before, after),
                load1(),
                *memory_mib(),
                *self.gpu_fields(),
            ]
            before = after
            # A full disk loses the row, not the sampler.
            with contextlib.suppress(OSError), self.csv.open("a", encoding="utf-8") as handle:
                handle.write(",".join(row) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample this node's utilization into a CSV.")
    parser.add_argument("--role", required=True, choices=("vllm", "judge", "agent"))
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--interval-s", type=float, required=True)
    parser.add_argument("--smi-timeout-s", type=float, required=True)
    args = parser.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda signum, frame: stop.set())
    monitor = Monitor(args.out_dir / f"{args.role}-{socket.gethostname()}.csv", args.smi_timeout_s)
    monitor.run(args.interval_s, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
