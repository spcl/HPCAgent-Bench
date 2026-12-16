#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Probe the host for the compilers + libraries hpcagent_bench/agent-bench can use; stdlib-only detection."""

import argparse
import enum
import functools
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from typing import Annotated, TypedDict

import pydantic
import yaml
from hpcagent_agent import yaml_file
from hpcagent_agent.coded import Coded

from hpcagent_bench import paths
from hpcagent_bench.cache_files import write_atomic
from hpcagent_bench.config_codes import Hardware

__all__ = [
    "DETECTORS",
    "TARGETS",
    "TOOLSET",
    "TOOLSET_ADAPTER",
    "VERSION_RE",
    "DetectResult",
    "Detector",
    "Evidence",
    "NameList",
    "PlatformInfo",
    "Report",
    "ToolEntry",
    "ToolSpec",
    "accel_roots",
    "as_names",
    "detect_binary",
    "detect_header",
    "detect_library",
    "detect_platform",
    "discover",
    "include_dirs",
    "ldconfig_index",
    "lib_dirs",
    "linux_distro",
    "main",
    "missing_for_target",
    "print_human",
    "so_version",
    "toolset",
]

TOOLSET = paths.ENVS_DIR / "toolset.yaml"
#: The platforms a tool can be required on.
TARGETS: tuple[Hardware, ...] = tuple(Hardware)
VERSION_RE = re.compile(r"\d+(?:\.\d+)+")


def as_names(raw: object) -> object:
    """A toolset field spelled as one name, as the one-name list; a list unchanged."""
    return [raw] if isinstance(raw, str) else raw


#: A toolset field that may be spelled as a single name or a list of them, always read as the list.
NameList = Annotated[tuple[str, ...], pydantic.BeforeValidator(as_names)]


class Detector(Coded):
    """How a tool of :data:`TOOLSET` is found (:data:`DETECTORS`)."""

    BINARY = enum.auto()
    LIBRARY = enum.auto()
    HEADER = enum.auto()


class ToolSpec(pydantic.BaseModel):
    """One tool of :data:`TOOLSET`: how it is detected, the names looked for, and the targets requiring it."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    detect: Detector
    #: Binary names in prefer-latest order, and the flags tried for a version.
    names: NameList = ()
    version_arg: NameList = ()
    #: Library lookups: pkg-config modules, shared objects, headers.
    pkgconfig: NameList = ()
    soname: NameList = ()
    header: NameList = ()
    required_on: tuple[Hardware, ...] = ()


#: :data:`TOOLSET`'s schema: category -> tool -> its spec.
TOOLSET_ADAPTER: pydantic.TypeAdapter[dict[str, dict[str, ToolSpec]]] = pydantic.TypeAdapter(
    dict[str, dict[str, ToolSpec]]
)


@functools.lru_cache(maxsize=1, typed=True)
def toolset() -> dict[str, dict[str, ToolSpec]]:
    """:data:`TOOLSET`, parsed once."""
    return yaml_file.load(TOOLSET, TOOLSET_ADAPTER)


class PlatformInfo(TypedDict):
    """The host the probe ran on, as the report records it."""

    system: str
    machine: str
    wsl: bool
    distro: str


class Evidence(TypedDict, total=False):
    """What a positive detection carries beyond the yes/no (path, version, resolving strategy, variants)."""

    path: str
    version: str | None
    via: str
    variants: list[str]


class DetectResult(Evidence):
    """One detector's answer: whether the tool is here, plus its evidence."""

    found: bool


class ToolEntry(DetectResult):
    """One detection filed under its tool name, with the requirement the toolset declares."""

    required_on: list[str]
    optional: bool


class Report(TypedDict):
    """The whole probe: the host, then every tool by category."""

    platform: PlatformInfo
    categories: dict[str, dict[str, ToolEntry]]


def detect_platform() -> PlatformInfo:
    """The operating system, machine, distribution and WSL flag of this host."""
    sysname = platform.system()
    info: PlatformInfo = {"system": sysname.lower(), "machine": platform.machine(), "wsl": False, "distro": ""}
    if sysname == "Darwin":
        info["distro"] = "macos " + platform.mac_ver()[0]
    elif sysname == "Linux":
        # WSL exposes "microsoft" in the kernel string.
        try:
            rel = pathlib.Path("/proc/version").read_text().lower()
            info["wsl"] = "microsoft" in rel
        except OSError:
            pass
        info["distro"] = linux_distro()
    else:
        info["distro"] = sysname.lower()
    return info


def linux_distro() -> str:
    """The Linux distribution and version from ``/etc/os-release``."""
    try:
        release = pathlib.Path("/etc/os-release").read_text()
    except OSError:
        return "linux"
    kv: dict[str, str] = {}
    for line in release.splitlines():
        key, sep, value = line.rstrip().partition("=")
        if sep:
            kv[key] = value
    name = (kv.get("ID", "linux")).strip('"')
    ver = (kv.get("VERSION_ID", "")).strip('"')
    return f"{name} {ver}".strip()


def accel_roots() -> list[str]:
    """CUDA + ROCm roots (which are usually NOT on the default loader path)."""
    roots = [os.environ[env] for env in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT") if os.environ.get(env)]
    roots += sorted((str(path) for path in pathlib.Path("/usr/local").glob("cuda*")), reverse=True)
    roots += [os.environ[env] for env in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH") if os.environ.get(env)]
    roots += sorted((str(path) for path in pathlib.Path("/opt").glob("rocm*")), reverse=True)
    return [r for r in roots if pathlib.Path(r).is_dir()]


@functools.lru_cache(maxsize=1, typed=True)
def lib_dirs() -> list[str]:
    """The library directories that exist on this host."""
    dirs = ["/usr/lib", "/usr/local/lib", "/lib", "/usr/lib64", "/lib64", "/opt/homebrew/lib", "/usr/local/opt"]
    dirs += [str(pathlib.Path(r, sub)) for r in accel_roots() for sub in ("lib", "lib64", "targets/x86_64-linux/lib")]
    dirs += [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    return [d for d in dirs if pathlib.Path(d).is_dir()]


@functools.lru_cache(maxsize=1, typed=True)
def include_dirs() -> list[str]:
    """The include directories that exist on this host."""
    dirs = ["/usr/include", "/usr/local/include", "/opt/homebrew/include"]
    dirs += [str(pathlib.Path(r, "include")) for r in accel_roots()]
    dirs += [p for p in os.environ.get("CPATH", "").split(os.pathsep) if p]
    return [d for d in dirs if pathlib.Path(d).is_dir()]


@functools.lru_cache(maxsize=1, typed=True)
def ldconfig_index() -> dict[str, str]:
    """soname -> path map from `ldconfig -p` (Linux glibc only; empty elsewhere)."""
    if not shutil.which("ldconfig"):
        return {}
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    index: dict[str, str] = {}
    for line in out.splitlines():
        # "\tlibcublas.so.12 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcublas.so.12"
        if "=>" not in line:
            continue
        name, _, path = line.strip().partition(" => ")
        soname = name.split(" ", 1)[0]
        index.setdefault(soname, path.strip())
    return index


def run_version(cmd: str, args: list[str] | None) -> str | None:
    """The version ``cmd`` prints for the first of ``args`` that yields one, or None."""
    for a in args or []:
        try:
            r = subprocess.run([cmd, a], capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        text = (r.stdout or "") + (r.stderr or "")
        m = VERSION_RE.search(text)
        if m:
            return m.group(0)
    return None


def detect_binary(spec: ToolSpec) -> DetectResult:
    """Find a tool's binaries on ``PATH`` and their version."""
    found: list[tuple[str, str]] = []
    for name in spec.names:
        path = shutil.which(name)
        if path:
            found.append((name, path))
    if not found:
        return {"found": False}
    chosen_path = found[0][1]  # names are in prefer-latest order
    return {
        "found": True,
        "path": chosen_path,
        "version": run_version(chosen_path, list(spec.version_arg)),
        "variants": [name for name, _ in found],
    }


def so_version(path: str) -> tuple[int, ...]:
    """The numbers in a shared object's file name, so ``.so.10`` ranks above ``.so.9``."""
    return tuple(int(part) for part in re.findall(r"\d+", pathlib.Path(path).name))


def detect_library(spec: ToolSpec) -> DetectResult:
    """Find a library through pkg-config, then headers and library files."""
    # 1) pkg-config (authoritative; gives a version)
    if shutil.which("pkg-config"):
        for pc in spec.pkgconfig:
            try:
                if subprocess.run(["pkg-config", "--exists", pc], timeout=10, check=False).returncode == 0:
                    ver = subprocess.run(
                        ["pkg-config", "--modversion", pc], capture_output=True, text=True, timeout=10, check=False
                    ).stdout.strip()
                    return {"found": True, "via": f"pkg-config:{pc}", "version": ver or None}
            except (OSError, subprocess.SubprocessError):
                pass
    # 2) shared object on the loader path / accel lib dirs
    ld = ldconfig_index()
    for so in spec.soname:
        for known, path in ld.items():
            if known == so or known.startswith(so + "."):
                return {"found": True, "via": "ldconfig", "path": path}
        for d in lib_dirs():
            hits = [str(path) for pattern in (so, so + ".*") for path in pathlib.Path(d).glob(pattern)]
            if hits:
                return {"found": True, "via": "libdir", "path": max(hits, key=so_version)}
    # 3) header on the include path
    for hdr in spec.header:
        for d in include_dirs():
            if (header := pathlib.Path(d, hdr)).exists():
                return {"found": True, "via": "header", "path": str(header)}
    return {"found": False}


def detect_header(spec: ToolSpec) -> DetectResult:
    """A header-only tool: found by its header alone, whatever else the entry names."""
    return detect_library(ToolSpec(detect=Detector.HEADER, header=spec.header))


DETECTORS: dict[Detector, Callable[[ToolSpec], DetectResult]] = {
    Detector.BINARY: detect_binary,
    Detector.LIBRARY: detect_library,
    Detector.HEADER: detect_header,
}


def discover() -> Report:
    """Detect every tool of the toolset on this host."""
    report: Report = {"platform": detect_platform(), "categories": {}}
    for cat, tools in toolset().items():
        out: dict[str, ToolEntry] = {}
        for tool, spec in tools.items():
            res = DETECTORS[spec.detect](spec)
            req_on = [hardware.text for hardware in spec.required_on]
            entry: ToolEntry = {**res, "required_on": req_on, "optional": not req_on}
            out[tool] = entry
        report["categories"][cat] = out
    return report


def missing_for_target(report: Report, target: Hardware) -> list[str]:
    """The tools ``target``'s device family requires that the report did not find."""
    miss: list[str] = []
    for cat in report["categories"].values():
        for tool, res in cat.items():
            if target.device.text in res.get("required_on", []) and not res["found"]:
                miss.append(tool)
    return miss


def print_human(report: Report) -> None:
    """Print the report for a reader."""
    p = report["platform"]
    wsl = " (WSL)" if p.get("wsl") else ""
    print(f"platform: {p['distro']}{wsl}  [{p['system']}/{p['machine']}]\n")
    for cat, tools in report["categories"].items():
        print(f"== {cat} ==")
        for tool, res in tools.items():
            mark = "OK " if res["found"] else "-- "
            tag = "" if res["optional"] else f"  (required: {','.join(res['required_on'])})"
            if res["found"]:
                detail = res.get("version") or res.get("via") or res.get("path") or ""
                variants = res.get("variants", [])
                vtxt = f"  [{', '.join(variants)}]" if len(variants) > 1 else ""
                print(f"  {mark}{tool:12} {detail}{vtxt}{tag}")
            else:
                print(f"  {mark}{tool:12} not found{tag}")
        print()
    for target in TARGETS:
        miss = missing_for_target(report, target)
        status = "complete" if not miss else f"MISSING {', '.join(miss)}"
        print(f"target {target.text:7}: {status}")


def main(argv: list[str] | None = None) -> int:
    """Command line: report the tools on this host; exit non-zero if one a target requires is missing."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="emit JSON")
    ap.add_argument("--yaml", action="store_true", help="emit YAML")
    ap.add_argument("-o", "--out", help="write machine output to a file")
    ap.add_argument(
        "--require", choices=Hardware.texts(), help="exit non-zero if a tool required for this target is missing"
    )
    args = ap.parse_args(argv)

    report = discover()

    if args.json or args.yaml or args.out:
        text = (
            json.dumps(report, indent=2)
            if args.json or (args.out and not args.yaml)
            else yaml.safe_dump(report, sort_keys=False)
        )
        if args.out:
            write_atomic(pathlib.Path(args.out), text.encode("utf-8"))
            print(f"wrote {args.out}", file=sys.stderr)
        else:
            print(text)
    else:
        print_human(report)

    if args.require:
        miss = missing_for_target(report, Hardware.parse(args.require))
        if miss:
            print(f"\nERROR: target {args.require} missing required tools: {', '.join(miss)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
