# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One table names the AMD GPU archs; builds, gates, EDF templates and the harness take them from there.
containers/images/gpu_arch.env maps a Slurm partition to the gfx arch of its GPUs and lists the targets a portable
AMD image carries."""

import pathlib
import re
import subprocess
import tomllib
from typing import TYPE_CHECKING

import pytest
from hpcagent_agent import gpu_targets

from hpcagent_bench import flags, languages_offload
from hpcagent_bench.paths import ROOT

if TYPE_CHECKING:
    from collections.abc import Iterator

CE = ROOT / "containers" / "images"
TABLE = CE / "gpu_arch.env"
GATE = ROOT / "containers" / "images" / "lib" / "device_arch_gate.sh"
CHECK = CE / "gpu_arch_check.sh"
SHELL_PATH = "/usr/bin:/bin"
#: The AMD image directories; each builds with ROCM_ARCH from the table.
AMD_IMAGES = ("judge-agent-amd", "sglang", "vllm")
#: How each AMD image looks its arch list up: portable images take every AMD_GPU_TARGETS arch (ce_amd_targets); sglang
#: takes the site's partition archs (ce_partition_targets).
TARGET_LOOKUP = {"judge-agent-amd": "ce_amd_targets", "vllm": "ce_amd_targets", "sglang": "ce_partition_targets"}
#: Image directories outside the table, with the reason.
NOT_AMD = {
    "judge-agent-cuda": "GH200 image built on another Alps cluster; its arch is a CUDA capability",
    "vllm-cuda": "GH200 inference image built on another Alps cluster; its arch is a CUDA capability",
    "judge-agent-cpu": "CPU-only image with no GPU code at all, built on whichever host architecture",
    "verifier": "a judge image of any platform plus the package; it compiles no device code",
}
#: AMD images that compile no device code: the vendor base's fat binary must CONTAIN the arch.
VENDOR_DEVICE_CODE = frozenset({"vllm"})
#: The arch variables an image ENV sets and an EDF template may restate.
ARCH_VARS = ("HCC_AMDGPU_TARGET", "PYTORCH_ROCM_ARCH", "GPU_ARCHS", "GPU_ARCH_LIST")
#: rocminfo with a CPU agent first and one GPU agent, whose arch is filled in.
ROCMINFO = """\
*******
Agent 1
*******
  Name:                    AMD EPYC 7A53 64-Core Processor
  Marketing Name:          AMD EPYC 7A53 64-Core Processor
*******
Agent 2
*******
  Name:                    {arch}
  Marketing Name:          AMD Instinct
      Name:                amdgcn-amd-amdhsa--{arch}:sramecc+:xnack-
"""
#: rocprim's arch-name table as it sits in a rocprim-using .so: metadata, not device code.
NAME_TABLE = ("gfx803 gfx900 gfx906 gfx908 gfx90a gfx942 gfx950 gfx1030", "gfx90a", "gfx942")
#: srun that answers the two in-image commands gpu_arch_check.sh runs, and logs each call.
STUB_SRUN = """#!/bin/sh
echo "$*" >> "$STUB_LOG"
case "$*" in
    *gpu-arch*) [ -z "$STUB_STAMP" ] || printf '%s\\n' "$STUB_STAMP" ;;
    *rocminfo*) printf '%s' "$STUB_ROCMINFO" ;;
    *) exit 99 ;;
esac
"""


def table() -> dict[str, str]:
    """gpu_arch.env's partition rows as {partition: arch}."""
    rows: dict[str, str] = {}
    for line in TABLE.read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep, f"not a table row: {line!r}"
        assert key.startswith("GPU_ARCH_") or key == "AMD_GPU_TARGETS", f"not a table row: {line!r}"
        if key == "AMD_GPU_TARGETS":
            continue
        assert key.removeprefix("GPU_ARCH_") not in rows, f"partition named twice: {line!r}"
        rows[key.removeprefix("GPU_ARCH_")] = value
    return rows


def targets() -> str:
    """gpu_arch.env's AMD_GPU_TARGETS: the ;-separated archs a portable AMD image carries."""
    found = [
        line.split("=", 1)[1]
        for line in TABLE.read_text(encoding="ascii").splitlines()
        if line.startswith("AMD_GPU_TARGETS=")
    ]
    assert len(found) == 1, found
    return found[0]


def build_partitions(image: str) -> list[str]:
    """The partition column of the images.env row named after an image directory: the hardware its build targets (the
    Slurm partition itself comes from the system or the experiment file)."""
    done = run(["bash", "-c", 'source "$1"; printf "%s\\n" "${CE_IMAGE_TABLE}"', "bash", str(CE / "images.env")], {})
    assert done.returncode == 0, done.stderr
    rows = [line.split() for line in done.stdout.splitlines() if line.strip()]
    return [row[4] for row in rows if row[0] == image and row[4] != "-"]


def run(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False, env={"PATH": SHELL_PATH, **env})


def code_lines(path: pathlib.Path) -> str:
    """The file without its comment lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_ce_partition_targets_exports_every_partition_arch_of_the_table() -> None:
    script = 'source "$1"; ce_partition_targets || exit $?; printf "%s %s\\n" "${ROCM_ARCH}" "${ROCM_ARCH_CSV}"'
    done = run(["bash", "-c", script, "bash", str(CE / "build_common.sh")], {})
    assert done.returncode == 0, done.stderr
    archs = sorted(set(table().values()))
    assert f"{';'.join(archs)} {','.join(archs)}" in done.stdout.splitlines()


def test_every_amd_image_builds_on_exactly_one_partition_the_table_names() -> None:
    images = {path.parent.name for path in CE.glob("*/image.sh")}
    assert images == set(AMD_IMAGES) | set(NOT_AMD), images
    rows = table()
    for image in AMD_IMAGES:
        partitions = build_partitions(image)
        assert len(partitions) == 1, (image, partitions)
        assert partitions[0] in rows, (image, partitions)
    for image in NOT_AMD:
        assert "ROCM_ARCH" not in (CE / image / "Dockerfile").read_text(encoding="utf-8"), image


@pytest.mark.parametrize("image", AMD_IMAGES)
def test_every_amd_image_takes_rocm_arch_from_the_table_refuses_none_stamps_it_and_overrides_the_base_env(
    image: str,
) -> None:
    build = code_lines(CE / image / "image.sh")
    lookup = TARGET_LOOKUP[image]
    assert re.search(rf"^\s*{lookup}$", build, re.MULTILINE), f"{image}/image.sh never looks the arch up with {lookup}"
    assert re.search(r"^\s*ce_build_args .*\bROCM_ARCH\b", build, re.MULTILINE)
    docker = code_lines(CE / image / "Dockerfile")
    assert re.findall(r"^ARG ROCM_ARCH\b.*$", docker, re.MULTILINE) == ["ARG ROCM_ARCH"]
    assert 'test -n "${ROCM_ARCH:-}" ||' in docker
    assert "printf '%s\\n' \"${ROCM_ARCH}\" > /opt/gpu-arch" in docker
    # spack, clang, cupy and hipcc take the list ,-separated: that derivation IS the table's value.
    comma_list = docker.replace('$(echo "${ROCM_ARCH}" | tr ";" ",")', "${ROCM_ARCH}")
    # A list has a ';' hipcc would hand to sh: image.sh passes the ,-form, which the image gates.
    assert re.search(r"^\s*ce_build_args .*\bROCM_ARCH_CSV\b", build, re.MULTILINE)
    assert 'test "${ROCM_ARCH_CSV}" = "$(echo "${ROCM_ARCH}" | tr ";" ",")"' in docker
    assert not re.search(r"HCC_AMDGPU_TARGET=\$\{ROCM_ARCH\}(\s|$)", docker, re.MULTILINE), (
        "HCC_AMDGPU_TARGET takes the ,-form"
    )
    comma_list = comma_list.replace("${ROCM_ARCH_CSV}", "${ROCM_ARCH}")
    for var in ARCH_VARS:
        values = {value.strip('"') for value in re.findall(rf"\b{var}=(\S+)", comma_list)}
        assert values == {"${ROCM_ARCH}"}, (image, var, values)
    assert "COPY containers/images/lib/device_arch_gate.sh /usr/local/bin/device_arch_gate.sh" in docker
    mode = "--contains" if image in VENDOR_DEVICE_CODE else "--exact"
    assert f'/usr/local/bin/device_arch_gate.sh {mode} "${{ROCM_ARCH}}"' in docker


def amd_rows() -> list[list[str]]:
    """images.env's AMD rows with an EDF, as their whitespace-split columns."""
    done = run(["bash", "-c", 'source "$1"; printf "%s\\n" "${CE_IMAGE_TABLE}"', "bash", str(CE / "images.env")], {})
    assert done.returncode == 0, done.stderr
    rows = (line.split() for line in done.stdout.splitlines())
    return [row for row in rows if row and row[2] == "amd" and row[8] != "-"]


def test_rendered_edf_arch_variables_equal_the_table_arch_of_their_partition(tmp_path: pathlib.Path) -> None:
    rows = amd_rows()
    ce, edf_dir = tmp_path / "ce", tmp_path / "edf"
    ce.mkdir()
    for row in rows:
        (ce / row[7]).write_bytes(b"sqsh")
    env = {
        "HOME": str(tmp_path),
        "SCRATCH": str(tmp_path),
        "CE_IMAGES": str(ce),
        "EDF_DIR": str(edf_dir),
        "CE_PLATFORM": "amd",
    }
    done = run(["bash", str(CE / "install_edfs.sh")], env)
    assert done.returncode == 0, done.stderr
    archs = table()
    checked = 0
    for row in rows:
        edf, template, partition = row[8], row[9], row[4]
        rendered = tomllib.loads((edf_dir / f"{edf}.toml").read_text(encoding="utf-8"))["env"]
        source = (CE / template).read_text(encoding="utf-8")
        for var in ARCH_VARS:
            if var in rendered:
                assert f'{var} = "${{GPU_ARCH}}"' in source, (template, var)
                assert rendered[var] == archs[partition], (edf, var, rendered[var])
                checked += 1
    assert checked >= 8, "no rendered EDF restates an arch variable; the test checks nothing"


def run_check(tmp_path: pathlib.Path, partition: str, stamp: str, gpu: str) -> subprocess.CompletedProcess[str]:
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "srun").write_text(STUB_SRUN, encoding="utf-8")
    (stub / "srun").chmod(0o755)
    env = {
        "PATH": f"{stub}:{SHELL_PATH}",
        "SLURM_JOB_PARTITION": partition,
        "STUB_LOG": str(tmp_path / "srun.log"),
        "STUB_STAMP": stamp,
        "STUB_ROCMINFO": ROCMINFO.format(arch=gpu),
    }
    return subprocess.run(["bash", str(CHECK), "the-edf"], capture_output=True, text=True, check=False, env=env)


def test_the_runtime_check_passes_when_the_gpu_is_the_partition_arch_and_one_of_the_image_targets(
    tmp_path: pathlib.Path,
) -> None:
    arch = table()["mi200"]
    done = run_check(tmp_path, "mi200", targets(), arch)
    assert done.returncode == 0, done.stderr
    assert f"the-edf on mi200: {arch}" in done.stdout
    calls = (tmp_path / "srun.log").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2, calls
    assert all("--overlap" in call and "--environment=the-edf" in call for call in calls), calls


@pytest.mark.parametrize("wrong", ["stamp", "gpu"])
def test_the_runtime_check_exits_2_and_prints_all_three_when_one_source_disagrees(
    tmp_path: pathlib.Path, wrong: str
) -> None:
    rows = table()
    right, other = rows["mi300"], rows["mi200"]
    stamp, gpu = (other, right) if wrong == "stamp" else (right, other)
    done = run_check(tmp_path, "mi300", stamp, gpu)
    assert done.returncode == 2
    assert f"gpu_arch.env[mi300] = {right}" in done.stderr
    assert f"/opt/gpu-arch = {stamp}" in done.stderr
    assert f"rocminfo = {gpu}" in done.stderr


@pytest.mark.parametrize("case", ["no-stamp", "unnamed-partition"])
def test_the_runtime_check_refuses_an_image_without_its_stamp(tmp_path: pathlib.Path, case: str) -> None:
    rows = table()
    if case == "no-stamp":
        done = run_check(tmp_path, "mi300", "", rows["mi200"])
    else:
        done = run_check(tmp_path, "normal", rows["mi300"], rows["mi300"])
    assert done.returncode == 2
    log = tmp_path / "srun.log"
    if case == "no-stamp":
        assert "no /opt/gpu-arch stamp" in done.stderr
        assert len(log.read_text(encoding="utf-8").splitlines()) == 1, "rocminfo ran without a stamp"
    else:
        assert "names no GPU arch for partition 'normal'" in done.stderr
        assert not log.exists()


@pytest.mark.parametrize(
    ("launcher", "check", "first_gpu_step"),
    [
        ("hpcagent_bench/cluster/run_cluster.sh", "\ncheck_gpu_arch\n", 'role_srun "${INFERENCE_NODES}"'),
        (
            "containers/images/verify_image.sbatch",
            'gpu_arch_check.sh" "${EDF}"',
            '"${step[@]}"',
        ),
        (
            "containers/inference/serve-private.sbatch",
            'gpu_arch_check.sh" "${EDF}"',
            'private_dir "${RUN_DIR}"',
        ),
    ],
)
def test_every_gpu_launcher_checks_the_arch_before_its_first_gpu_step(
    launcher: str, check: str, first_gpu_step: str
) -> None:
    text = (ROOT / launcher).read_text(encoding="utf-8")
    assert text.count(check) == 1, f"{launcher} must check the GPU arch exactly once"
    assert text.find(first_gpu_step) > text.find(check), f"{launcher} starts a GPU step before checking the arch"


def test_the_job_checks_the_arch_under_the_edfs_its_steps_run_under() -> None:
    """A registered judge EDF mounts the checkout that last rendered it (install_edfs.sh): the scicomp40 jobs of
    10-23 failed checking the arch under one whose checkout had been deleted, before any step of their own ran."""
    text = (ROOT / "hpcagent_bench/cluster/run_cluster.sh").read_text(encoding="utf-8")
    body = text[text.index("check_gpu_arch() {") : text.index("\ncheck_gpu_arch\n")]
    checks = re.findall(r'wrap_step (\S+) .*\n\s*bash "\$\{checker\}" "\$\{CONTAINER_ARGV\[0\]#--environment=\}"', body)
    assert checks == ["vllm-node", "judge-node"], body
    assert '"${checker}" "${JUDGE_CE_ENV}"' not in body and '"${checker}" "${INFERENCE_CE_ENV}"' not in body, body


def fake_so(path: pathlib.Path, *strings: str) -> pathlib.Path:
    """A stand-in shared object: an ELF magic and NUL-separated strings, the way `strings -a` sees them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"".join(s.encode("ascii") + b"\x00\x01\x00" for s in strings))
    return path


def gate(mode: str, arch: str, *paths: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return run(["bash", str(GATE), mode, arch, *map(str, paths)], {})


def test_the_gate_passes_device_code_for_exactly_the_arch_beside_host_objects_and_the_name_table(
    tmp_path: pathlib.Path,
) -> None:
    cupy = tmp_path / "cupy"
    fake_so(cupy / "cuda" / "cub.so", "hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-", *NAME_TABLE)
    fake_so(cupy / "random" / "_generator_api.so", "amdgcn-amd-amdhsa--gfx942")
    fake_so(cupy / "_core" / "core.so", "PyInit_core", "cupy._core.core")
    done = gate("--exact", "gfx942", cupy)
    assert done.returncode == 0, done.stderr
    assert "device_arch_gate --exact gfx942: OK" in done.stdout


def test_the_gate_names_the_file_that_carries_device_code_for_another_arch(tmp_path: pathlib.Path) -> None:
    right = fake_so(tmp_path / "ops" / "right.so", "amdgcn-amd---gfx90a", *NAME_TABLE)
    wrong = fake_so(tmp_path / "ops" / "wrong.so", "hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-")
    done = gate("--exact", "gfx90a", tmp_path / "ops")
    assert done.returncode == 1
    assert f"{wrong} carries device code for gfx942 expected only gfx90a" in done.stderr
    assert f"{right} carries" not in done.stderr


@pytest.mark.parametrize("mode", ["--exact", "--contains"])
def test_the_rocprim_name_table_alone_is_not_device_code(tmp_path: pathlib.Path, mode: str) -> None:
    table_only = fake_so(tmp_path / "thrust.so", *NAME_TABLE, *NAME_TABLE)
    done = gate(mode, "gfx90a", table_only)
    assert done.returncode == 1
    assert f"no device code for gfx90a in: {table_only}" in done.stderr


def test_contains_accepts_a_vendor_fat_binary_that_exact_refuses(tmp_path: pathlib.Path) -> None:
    fat = fake_so(
        tmp_path / "librocvendor.so.1.0",
        "amdgcn-amd-amdhsa--gfx90a",
        "amdgcn-amd-amdhsa--gfx942",
        "amdgcn-amd-amdhsa--gfx1030",
    )
    assert gate("--contains", "gfx90a", fat).returncode == 0
    assert gate("--contains", "gfx950", fat).returncode == 1
    exact = gate("--exact", "gfx90a", fat)
    assert exact.returncode == 1
    assert "gfx1030 gfx942" in exact.stderr


@pytest.mark.parametrize(
    ("argv", "rc", "message"),
    [
        (["--any", "gfx942", "{so}"], 2, "usage:"),
        (["--exact", "942", "{so}"], 2, "usage:"),
        (["--exact", "gfx942"], 2, "usage:"),
        (["--exact", "gfx942", "{missing}"], 1, "no such file or directory"),
        (["--exact", "gfx942", "{empty}"], 1, "no shared objects under"),
    ],
)
def test_the_gate_refuses_a_bad_mode_arch_or_path(
    tmp_path: pathlib.Path, argv: list[str], rc: int, message: str
) -> None:
    so = fake_so(tmp_path / "a.so", "amdgcn-amd-amdhsa--gfx942")
    (tmp_path / "empty").mkdir()
    paths = {"so": str(so), "missing": str(tmp_path / "missing.so"), "empty": str(tmp_path / "empty")}
    done = run(["bash", str(GATE), *(arg.format(**paths) for arg in argv)], {})
    assert done.returncode == rc
    assert message in done.stderr


@pytest.fixture(autouse=True)
def unprobed_gpu() -> "Iterator[None]":
    """Each test probes the GPU afresh: the target is read once per process."""
    gpu_targets.probed_sm.cache_clear()
    gpu_targets.probed_gfx.cache_clear()
    yield
    gpu_targets.probed_sm.cache_clear()
    gpu_targets.probed_gfx.cache_clear()


def fake_rocminfo(monkeypatch: pytest.MonkeyPatch, stdout: str | None, stamp: pathlib.Path) -> list[list[str]]:
    """rocminfo answers ``stdout``, or is absent when it is None; the image stamp is ``stamp``."""
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if stdout is None:
            raise FileNotFoundError(2, "No such file or directory", "rocminfo")
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(gpu_targets.subprocess, "run", fake_run)
    monkeypatch.setattr(gpu_targets, "IMAGE_GPU_ARCH", stamp)
    monkeypatch.delenv("HPCAGENT_BENCH_GFX", raising=False)
    gpu_targets.probed_gfx.cache_clear()
    return calls


@pytest.mark.parametrize("case", ["rocminfo-missing", "cpu-agent-only", "gpu-is-not-the-stamped-arch"])
def test_detect_gfx_raises_instead_of_guessing_when_rocminfo_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, case: str
) -> None:
    rows = table()
    stamp = tmp_path / "gpu-arch"
    if case == "rocminfo-missing":
        fake_rocminfo(monkeypatch, None, stamp)
        message = r"rocminfo failed.*HPCAGENT_BENCH_GFX"
    elif case == "cpu-agent-only":
        fake_rocminfo(monkeypatch, ROCMINFO.split("*******\nAgent 2", maxsplit=1)[0], stamp)
        message = "no gfx GPU agent"
    else:
        stamp.write_text(f"{rows['mi200']}\n", encoding="ascii")
        fake_rocminfo(monkeypatch, ROCMINFO.format(arch=rows["mi300"]), stamp)
        message = f"built for {rows['mi200']}.*GPU is {rows['mi300']}"
    with pytest.raises(RuntimeError, match=message):
        flags.detect_gfx()


@pytest.mark.parametrize(
    ("script", "message"),
    [("exit 9", "nvidia-smi failed"), ("true", "names no compute capability"), ("echo '[N/A]'", "names no compute")],
    ids=["query-fails", "prints-nothing", "no-capability"],
)
def test_an_nvidia_arch_that_cannot_be_read_is_refused_instead_of_guessed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, script: str, message: str
) -> None:
    """Reproducer: a failing nvidia-smi compiled for sm_80 without a word."""
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\n{script}\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.delenv("HPCAGENT_BENCH_SM", raising=False)
    with pytest.raises(flags.GpuArchUnknownError, match=f"{message}.*HPCAGENT_BENCH_SM"):
        flags.detect_sm()
    smi.write_text("#!/bin/sh\nprintf '9.0\\n12.0\\n'\n")
    assert flags.detect_sm() == "sm_90"


def test_detect_gfx_returns_the_first_gpu_agent_with_no_stamp_or_a_matching_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    arch = table()["mi300"]
    stamp = tmp_path / "gpu-arch"
    calls = fake_rocminfo(monkeypatch, ROCMINFO.format(arch=arch), stamp)
    assert flags.detect_gfx() == arch
    stamp.write_text(f"{arch}\n", encoding="ascii")
    assert flags.detect_gfx() == arch
    assert calls == [["rocminfo"]], "the GPU is read once per process"
    # Any arch of a multi-arch stamp is accepted.
    stamp.write_text(f"{targets()}\n", encoding="ascii")
    for other in table().values():
        fake_rocminfo(monkeypatch, ROCMINFO.format(arch=other), stamp)
        assert flags.detect_gfx() == other
    # HPCAGENT_BENCH_GFX overrides the probe without running rocminfo.
    probes = fake_rocminfo(monkeypatch, None, tmp_path / "no-stamp")
    monkeypatch.setenv("HPCAGENT_BENCH_GFX", "gfx1103")
    assert flags.detect_gfx() == "gfx1103"
    assert probes == []


def test_a_failed_amd_arch_detection_is_not_cached_as_an_offload_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    arch = table()["mi300"]
    answers: Iterator[str | RuntimeError] = iter([RuntimeError("no gfx GPU agent"), arch])

    def detect() -> str:
        answer = next(answers)
        if isinstance(answer, RuntimeError):
            raise answer
        return answer

    monkeypatch.setattr(flags, "detect_gfx", detect)
    monkeypatch.setattr(languages_offload, "offload_probe", lambda model, vendor, arch, *, run: True)
    monkeypatch.delenv(languages_offload.OFFLOAD_ARCH_ENV.format(vendor="AMD"), raising=False)
    languages_offload.offload_arch.cache_clear()
    with pytest.raises(RuntimeError, match="no gfx GPU agent"):
        languages_offload.offload_arch("openmp", "amd")
    assert languages_offload.offload_arch("openmp", "amd") == arch
    languages_offload.offload_arch.cache_clear()
