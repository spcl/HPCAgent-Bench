# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The GH200 (Daint) and CPU-only images are reached, promoted, verified and served by contract. Nothing here builds
an image."""

import os
import pathlib
import subprocess
import tomllib
from types import ModuleType

import pytest

from hpcagent_bench import paths
from tests.fresh_module import module_at

ROOT = paths.ROOT
CE = ROOT / "containers" / "images"
ARCH = os.uname().machine

#: Platform -> (EDF name, template, image) it renders, as images.env names them.
RENDERED = {
    "gh200": [
        (
            "hpcagent-bench-agent-gh200-latest",
            "judge-agent-cuda/agent.edf.toml.in",
            "hpcagent-bench-agent-nvidia-latest.sqsh",
        ),
        (
            "hpcagent-bench-judge-gh200-latest",
            "judge-agent-cuda/judge.edf.toml.in",
            "hpcagent-bench-judge-nvidia-latest.sqsh",
        ),
        ("hpcagent-bench-vllm-gh200-latest", "vllm-cuda/edf.toml.in", "hpcagent-bench-vllm-gh200-latest.sqsh"),
    ],
    "cpu": [
        (
            f"hpcagent-bench-agent-cpu-{ARCH}-latest",
            "judge-agent-cpu/agent.edf.toml.in",
            f"hpcagent-bench-agent-cpu-{ARCH}-latest.sqsh",
        ),
        (
            f"hpcagent-bench-judge-cpu-{ARCH}-latest",
            "judge-agent-cpu/judge.edf.toml.in",
            f"hpcagent-bench-judge-cpu-{ARCH}-latest.sqsh",
        ),
    ],
}


def install(tmp_path: pathlib.Path, platform: str, images: list[str]) -> subprocess.CompletedProcess[str]:
    """install_edfs.sh for ``platform`` against stand-in images under a throwaway SCRATCH."""
    ce, edf_dir = tmp_path / "ce", tmp_path / "edf"
    ce.mkdir(exist_ok=True)
    for image in images:
        (ce / image).write_bytes(b"sqsh")
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "SCRATCH": str(tmp_path),
        "CE_IMAGES": str(ce),
        "EDF_DIR": str(edf_dir),
        "CE_PLATFORM": platform,
    }
    return subprocess.run(["bash", str(CE / "install_edfs.sh")], capture_output=True, text=True, check=False, env=env)


@pytest.mark.parametrize(
    ("partitions", "gres", "platform"),
    [
        ("mi300*", "gpu:4", "amd"),
        ("normal*", "gpu:nvidia:4", {"x86_64": "nvidia-x86"}.get(os.uname().machine, "gh200")),
    ],
)
def test_a_login_node_takes_its_platform_from_slurm(
    tmp_path: pathlib.Path, partitions: str, gres: str, platform: str
) -> None:
    """A login node has no GPU device: the partitions Slurm schedules name the platform."""
    if pathlib.Path("/dev/kfd").exists() or pathlib.Path("/dev/nvidiactl").exists():
        pytest.skip("a GPU node answers from its devices")
    sinfo = tmp_path / "sinfo"
    sinfo.write_text(
        f'#!/bin/sh\ncase "$*" in *%P*) echo "{partitions}" ;; *) echo "{gres}" ;; esac\n', encoding="utf-8"
    )
    sinfo.chmod(0o755)
    done = subprocess.run(
        ["bash", "-c", f'source "{CE / "build_common.sh"}"; ce_platform'],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert done.stdout.strip() == platform


@pytest.mark.parametrize("platform", sorted(RENDERED))
def test_a_platform_renders_its_roles_onto_its_own_images_and_nothing_of_another(
    tmp_path: pathlib.Path, platform: str
) -> None:
    """A Daint checkout has no beverin images; rendering them there would only report failures."""
    done = install(tmp_path, platform, [image for _, _, image in RENDERED[platform]])
    assert done.returncode == 0, done.stderr
    for edf, _, image in RENDERED[platform]:
        rendered = tomllib.loads((tmp_path / "edf" / f"{edf}.toml").read_text(encoding="utf-8"))
        assert rendered["image"] == str(tmp_path / "ce" / image), (edf, rendered["image"])
        assert "<hpcagent_bench_edf_mounts>" not in rendered["mounts"], edf
    names = {path.stem for path in (tmp_path / "edf").glob("*.toml")}
    assert names == {edf for edf, _, _ in RENDERED[platform]}, names


def test_the_default_platform_still_renders_no_gh200_or_cpu_name(tmp_path: pathlib.Path) -> None:
    """The default (amd) platform renders none of the gh200 or cpu EDFs."""
    images = [image for roles in RENDERED.values() for _, _, image in roles]
    install(tmp_path, "amd", images)
    names = {path.stem for path in (tmp_path / "edf").glob("*.toml")}
    assert names.isdisjoint(edf for roles in RENDERED.values() for edf, _, _ in roles), names


def test_an_unknown_platform_is_refused(tmp_path: pathlib.Path) -> None:
    done = install(tmp_path, "mi250", [])
    assert done.returncode == 2
    assert "CE_PLATFORM must be amd, gh200, nvidia-x86 or cpu" in done.stderr


@pytest.mark.parametrize("platform", sorted(RENDERED))
def test_promotion_moves_exactly_the_candidates_the_builds_write(tmp_path: pathlib.Path, platform: str) -> None:
    """build.sh writes <live>-candidate.sqsh; a map that disagrees promotes nothing, or the wrong file."""
    ce = tmp_path / "ce"
    ce.mkdir()
    for _, _, image in RENDERED[platform]:
        candidate = ce / image.replace(".sqsh", "-candidate.sqsh")
        candidate.write_bytes(b"sqsh")
        (ce / f"{candidate.name}.digest").write_text("sha256:x\n", encoding="utf-8")
        (ce / f"{candidate.name}.verified").write_text("verified digest=sha256:x\n", encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SCRATCH": str(tmp_path), "CE_IMAGES": str(ce)}
    env |= {"CE_PLATFORM": platform, "EDF_DIR": str(tmp_path / "edf")}
    done = subprocess.run(
        ["bash", str(CE / "registry.sh"), "promote", "--all"], capture_output=True, text=True, check=False, env=env
    )
    assert done.returncode == 0, done.stdout + done.stderr
    for _, _, image in RENDERED[platform]:
        assert f"-> {image}" in done.stdout, done.stdout
        assert (ce / image).is_file(), image


@pytest.mark.parametrize("argv", [["promote"], ["promote", "judge-agnet-amd"], ["prune", "no-such-role"]])
def test_a_registry_action_with_no_or_an_unknown_role_fails(tmp_path: pathlib.Path, argv: list[str]) -> None:
    """A mistyped role read as "no candidate" and exited 0: the operator saw success and nothing moved."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SCRATCH": str(tmp_path), "CE_IMAGES": str(tmp_path)}
    done = subprocess.run(
        ["bash", str(CE / "registry.sh"), *argv], capture_output=True, text=True, check=False, env=env
    )
    assert done.returncode == 2, done.stdout + done.stderr


FAKE_TRIVY = """#!/bin/sh
# Records each `trivy image` reference; writes the JSON a remote scan would, with one HIGH finding.
if [ "$1" = convert ]; then echo "table"; exit 0; fi
for last; do :; done
out=""; prev=""
for arg; do [ "$prev" = --output ] && out="$arg"; prev="$arg"; done
echo "$last" >> "$SCAN_LOG"
printf '{"Metadata":{"RepoDigests":["%s@sha256:abc"]},"Results":[{"Vulnerabilities":[{"Severity":"HIGH"}]}]}' \\
    "${last%%:*}" > "$out"
"""


def test_scan_all_reads_every_published_tag_from_the_registry(tmp_path: pathlib.Path) -> None:
    """#269: both CPU architectures are scanned, and the x86_64 NVIDIA tags keep their name (no arch swap)."""
    bin_dir, log = tmp_path / "bin", tmp_path / "scanned"
    bin_dir.mkdir()
    (bin_dir / "trivy").write_text(FAKE_TRIVY, encoding="utf-8")
    (bin_dir / "trivy").chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "SCRATCH": str(tmp_path)}
    env |= {"CE_IMAGES": str(tmp_path / "ce"), "SCAN_LOG": str(log), "REGISTRY_REPO": "example.org/hb"}
    done = subprocess.run(
        ["bash", str(CE / "registry.sh"), "scan", "--all"], capture_output=True, text=True, check=False, env=env
    )
    assert done.returncode == 0, done.stdout + done.stderr
    tags = {line.removeprefix("example.org/hb:") for line in log.read_text(encoding="utf-8").split()}
    assert {"judge-cpu-x86_64-latest", "judge-cpu-aarch64-latest", "judge-nvidia-x86_64-latest"} <= tags, tags
    assert "judge-nvidia-aarch64-latest" not in tags, tags
    report = (tmp_path / "ce" / "cve" / "judge-amd-latest.scan.txt").read_text(encoding="utf-8")
    assert report.splitlines()[0] == "example.org/hb:judge-amd-latest@sha256:abc", report
    assert "judge-amd-latest@sha256:abc: CRITICAL 0 HIGH 1" in done.stdout, done.stdout


def load(path: pathlib.Path, name: str) -> ModuleType:
    return module_at(path, name)


@pytest.fixture(name="verify", scope="module")
def verify_fixture() -> ModuleType:
    return load(CE / "verify_image.py", "gh200_cpu_verify_image")


@pytest.mark.parametrize(("profile", "gated"), [("judge", True), ("judge-cuda", False), ("judge-cpu", False)])
def test_the_amd_judge_maps_one_hip_runtime_and_one_rccl(verify: ModuleType, profile: str, gated: bool) -> None:
    """An ML grading rank loads torch and an agent's /opt/rocm HIP library together: a torch bundling its own
    libamdhip64 and librccl crashed every ML grade, so the AMD judge image is held to one copy of each."""
    one = [check for check in verify.checks(profile) if check.kind == "one-hip"]
    assert [check.required for check in one] == ([True] if gated else []), one
    assert "libamdhip64" in verify.ONE_HIP_PROBE
    assert "librccl" in verify.ONE_HIP_PROBE


@pytest.mark.parametrize(("profile", "required"), [("judge", True), ("judge-cuda", False), ("judge-cpu", False)])
def test_the_library_registry_is_held_to_a_record_only_where_one_was_measured(
    verify: ModuleType, profile: str, required: bool
) -> None:
    registry = [check for check in verify.checks(profile) if check.kind == "library-registry"]
    assert [check.required for check in registry] == [required], registry


@pytest.mark.parametrize("gpu_only", ["ppcg", "cupy", "triton", "hipcc", "nvcc", "rocprofv3", "ncu"])
def test_the_cpu_profile_asks_for_nothing_gpu_only(verify: ModuleType, gpu_only: str) -> None:
    targets = {check.target for check in verify.checks("judge-agent-cpu")}
    assert gpu_only not in targets, gpu_only


@pytest.mark.parametrize(("profile", "checked"), [("judge", True), ("judge-cuda", False)])
def test_the_amd_judge_holds_likwid_and_the_gh200_judge_does_not_ask_for_it(
    verify: ModuleType, profile: str, checked: bool
) -> None:
    """likwid is part of the AMD image's profiler set (Ubuntu packages it for amd64 only, so the aarch64 GH200 image
    has none): the AMD judge's verify fails without likwid-perfctr, the GH200 judge's never asks for it."""
    targets = {check.target for check in verify.checks(profile) if check.kind == "profiler"}
    assert ("likwid-perfctr" in targets) is checked, targets


PAPI_COMPONENTS = """\
Available components and hardware information.
Compiled-in components:
Name:   perf_event              Linux perf_event CPU counters
Name:   rocm_smi                AMD GPU System Management Interface via rocm_smi_lib
Name:   rocm                    GPU events and metrics via AMD ROCm-PL API
   \\-> Disabled: no device
Name:   cuda                    CUDA events and metrics via NVIDIA CUpti interfaces
   \\-> Disabled: no device

Active components:
Name:   perf_event              Linux perf_event CPU counters
Name:   rocm_smi                AMD GPU System Management Interface via rocm_smi_lib
"""


@pytest.mark.parametrize(
    ("component", "device", "ok"), [("rocm", True, False), ("rocm", False, True), ("cuda", True, False)]
)
def test_a_papi_component_counts_only_when_active_and_by_its_exact_name(
    verify: ModuleType, monkeypatch: pytest.MonkeyPatch, component: str, device: bool, ok: bool
) -> None:
    """``rocm_smi`` active is not ``rocm`` active, and a disabled component fails where its GPU is present."""
    monkeypatch.setattr(verify.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(verify, "run", lambda cmd, timeout: (0, PAPI_COMPONENTS))
    monkeypatch.setattr(verify.os.path, "exists", lambda path: device)
    assert verify.papi_has_component(component)[0] is ok


@pytest.mark.parametrize("profile", ["judge", "judge-cuda", "judge-cpu"])
def test_every_profiler_check_runs_the_tool(verify: ModuleType, profile: str) -> None:
    """A profiler on PATH that exits non-zero (a wrapper missing its binary) fails its check."""
    profilers = [check for check in verify.checks(profile) if check.group == "profiler"]
    assert profilers and all(check.kind in ("profiler", "papi-component") for check in profilers), profilers
    assert all(check.target in verify.PROFILER_ARGS for check in profilers if check.kind == "profiler")


def test_a_profiler_that_exits_non_zero_fails(verify: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verify.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(verify, "run", lambda cmd, timeout: (1, "perf not found for kernel 6.6"))
    assert verify.profiler_runs("perf") == (False, "rc=1: perf not found for kernel 6.6")


def test_the_gh200_serving_profile_checks_the_engine_and_the_hook_fabric(verify: ModuleType) -> None:
    names = {check.name for check in verify.checks("vllm-cuda")}
    assert {"vllm", "triton", "libfabric", "libcxi", "torch"} <= names, names
    assert names.isdisjoint({"aiter", "flydsl", "rocBLAS"}), names


def test_the_library_registry_probe_finishes_and_names_what_links(verify: ModuleType) -> None:
    # A probe that dies reads as an image without libraries. A platform with no record returns what the probe found.
    passed, detail = verify.library_registry("unrecorded")
    assert not passed
    assert detail.startswith("no unrecorded record yet; record what links: {"), detail
