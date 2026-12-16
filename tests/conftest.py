# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared pytest fixtures and hooks for the whole suite (tests/ and tests/translators/)."""

import contextlib
import copy
import dataclasses
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from http.server import ThreadingHTTPServer
from types import MappingProxyType, ModuleType
from typing import Any

#: The suite reads the fixture site, never a campaign's: its studies, models and tags are tests/data/experiments/. Set
#: before any hpcagent_bench import, which reads the variable once (hpcagent_bench/paths.py). A campaign's workspace
#: repository runs its own tests through this conftest and names its site in HPCAGENT_BENCH_SUITE_SITE.
os.environ["HPCAGENT_BENCH_EXPERIMENTS_DIR"] = os.environ.get("HPCAGENT_BENCH_SUITE_SITE") or str(
    pathlib.Path(__file__).resolve().parent / "data" / "experiments"
)

import pytest
from _pytest._code.code import ExceptionChainRepr, ReprExceptionInfo
from hpcagent_agent import judge_key

from hpcagent_bench import flags, modules
from hpcagent_bench.categories import Language
from tests.dace_build_isolation import pin_per_worker_dace_build_folder
from tests.fresh_module import FRESHENED, module_at, restore_freshened
from tests.request_allowances import every_request_allowed as allowing_every_request
from tests.worker_slot import pin_worker_cpus, pin_worker_gpu

# The probe_flavor fixture is registered here rather than imported by each test module that takes it.
pytest_plugins = ["tests.probe_flavor"]

# Before the OpenMP environment, which sizes itself from the affinity, and before any module that loads a device
# runtime: each xdist worker is one slot, one GPU and its share of the cores (tests/worker_slot.py).
pin_worker_gpu()
pin_worker_cpus()
# The suite is the outermost launch of every process it starts, so it sets the OpenMP environment grading
# needs (flags.openmp_launch_env) before anything imports numpy, whose OpenBLAS loads the runtime that
# reads it once. xdist workers and spawned interpreters inherit it.
flags.enter_openmp_launch_env()
# The suite grades on the published development key, whose seeds anyone holding the repository derives; a deployment
# sets a key of its own (hpcagent_agent/judge_key.py). Both are explicit: no seed or token exists without a key.
os.environ[judge_key.JUDGE_KEY_ENV] = judge_key.PUBLIC_DEV_KEY
os.environ["HPCAGENT_BENCH_SEEDS_PUBLIC_OK"] = "1"
# A submit test runs against a stub sbatch: it must not chain a pack job after each agent job (submit_pack_job),
# which a test of it turns back on.
os.environ["PACK_AFTER"] = "0"

# Before any module that imports dace: the per-worker build folder is a process-wide pin.
pin_per_worker_dace_build_folder()

#: Where a standalone script may live. Scripts move between these (plot_score_change.py
#: landed in statistics/), and a test that PINS one directory does not fail as one red test:
#: importing at module scope makes it a COLLECTION error, which loses every test of that file.
#: Searched, so the next move costs nothing.
SCRIPT_DIRS: tuple[str, ...] = ("statistics", "helpers/scripts", "hpcagent_bench/cluster")


def script_path(name: str, root: pathlib.Path | None = None) -> pathlib.Path:
    """``<name>.py`` in whichever of :data:`SCRIPT_DIRS` holds it; raises naming all of them."""
    base = root if root is not None else paths.ROOT
    for directory in SCRIPT_DIRS:
        candidate = base / directory / f"{name}.py"
        if candidate.is_file():
            return candidate
    searched = ", ".join(f"{d}/{name}.py" for d in SCRIPT_DIRS)
    raise FileNotFoundError(f"no {name}.py under {base}; looked in {searched}")


def script_module(name: str, root: pathlib.Path | None = None) -> ModuleType:
    """``<name>.py`` imported as a module (see :func:`script_path`); the shared form of the per-file loaders."""
    return module_at(script_path(name, root))


from hpcagent_bench import config, osinfo, paths, perf_reports, run_file
from hpcagent_bench.api import RunConfig
from hpcagent_bench.config_schema import yaml_defaults
from hpcagent_bench.harness import gpu_profiling
from hpcagent_bench.harness.service_server import make_server
from hpcagent_bench.harness.tools import DEFAULT_RANK
from hpcagent_bench.openmp import context as omp_context
from hpcagent_bench.support.ordered import OrderedSet
from tests import seal_capability
from tests.own_process import ISOLATED_ENV

#: Every env var that could make ``record_identity.db_shard()`` see a rank: the explicit override plus
#: every launcher's own rank variable. A test asserting single-writer (unsharded) behaviour has to
#: clear all four, or a rank leaked from the host running pytest silently shards it instead.
RANK_ENV_VARS = ("HPCAGENT_BENCH_DB_SHARD", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK")


def device_and_tools_missing(
    device: pathlib.Path, tools: tuple[str, ...], which: Callable[[str], str | None] = shutil.which
) -> str:
    """The device node and tools this host lacks, comma-joined; "" when it has all of them."""
    missing = ([] if device.exists() else [str(device)]) + [tool for tool in tools if which(tool) is None]
    return ", ".join(missing)


def papi_missing() -> str:
    """ "" when libpapi loads on this host, else what is missing."""
    from tests import papi_probe

    return (
        ""
        if osinfo.IS_LINUX and papi_probe.PAPI_LIBRARY
        else "libpapi (ctypes.util.find_library('papi') found nothing)"
    )


def counters_missing() -> str:
    """ "" when this host can arm a CPU hardware counter, else what stands in the way."""
    from tests import papi_probe

    if papi_probe.CAN_COUNT:
        return ""
    return "an armable CPU hardware counter (no libpapi, a closed perf_event gate, or no countable event)"


def perf_missing() -> str:
    """ "" when perf can sample on this host, else perf's own refusal."""
    try:
        perf_reports.perf_check()
    except perf_reports.PerfUnavailable as refused:
        return f"perf sampling ({refused})"
    return ""


def amd_missing() -> str:
    return device_and_tools_missing(gpu_profiling.KFD_DEVICE, ("rocminfo", "rocprofv3", "rocprof-compute"))


#: What only a judge/agent image carries: the agent harnesses' interpreter prefix
#: (containers/images/judge-agent-*/Dockerfile, ``/opt/harness/<name>``).
JUDGE_IMAGE_MARKER = pathlib.Path("/opt/harness")


def judge_image_missing() -> str:
    """ "" inside the judge image on an AMD GPU node, else what is missing.

    For a test only the judge's own host can answer: device code timed on the GPU (/dev/kfd,
    rocminfo, hipcc and cupy -- never rocprofv3 or rocprof-compute), or a committed build line
    whose link tokens and library catalog follow what the image installs. On any other host the
    second compares the judge's answer against that host's and fails for a reason that is not a
    defect."""
    missing = device_and_tools_missing(gpu_profiling.KFD_DEVICE, ("rocminfo", "hipcc"))
    no_cupy = "" if importlib.util.find_spec("cupy") else "cupy (python module)"
    no_image = "" if JUDGE_IMAGE_MARKER.is_dir() else f"{JUDGE_IMAGE_MARKER} (a judge-agent image)"
    return ", ".join(part for part in (missing, no_cupy, no_image) if part)


def nvidia_missing() -> str:
    return device_and_tools_missing(gpu_profiling.NVIDIA_DEVICE, ("nsys", "ncu"))


def cupy_gpu_missing() -> str:
    """ "" when a GPU node (AMD or NVIDIA) has cupy installed, else what is missing; cupy is not imported."""
    devices = (gpu_profiling.KFD_DEVICE, gpu_profiling.NVIDIA_DEVICE)
    no_device = "" if any(device.exists() for device in devices) else "a GPU device node"
    no_cupy = "" if importlib.util.find_spec("cupy") else "cupy (python module)"
    return ", ".join(part for part in (no_device, no_cupy) if part)


def nvcc_missing() -> str:
    """ "" when nvcc is on PATH, else what is missing. Compile-only checks need the CUDA
    toolchain, not a device -- keep this separate from the "nvidia" group, which also demands
    ``/dev/nvidiactl``, ``nsys`` and ``ncu`` a syntax-only test does not use."""
    return "" if shutil.which("nvcc") else "nvcc (apt nvidia-cuda-toolkit) -- compile-only, no device needed"


def rocm_missing() -> str:
    """ "" when the ROCm SDK is installed, else what is missing. Compile-only, like ``nvcc``: a HIP
    build configures against HIP's CMake package (found where ``dace_framework.pin_gpu_toolchain``
    looks: ``ROCM_PATH``, else ``/opt/rocm``) and needs no device -- keep this separate from the
    "amd" group, which also demands ``/dev/kfd`` and the profilers a build never touches."""
    hip_cmake = pathlib.Path(os.environ.get("ROCM_PATH") or "/opt/rocm") / "lib" / "cmake" / "hip"
    return "" if hip_cmake.is_dir() else f"the ROCm SDK ({hip_cmake}) -- compile-only, no device needed"


def ppcg_missing() -> str:
    """ "" when this host can run the ppcg_hip column end to end, else what is missing.

    Asked through :func:`hpcagent_bench.polyhedral.ppcg.missing_tool` -- the SAME answer the column's
    own build gives -- so this group cannot select a test on a host the column would then decline,
    and cannot deselect one on a host where it would have run."""
    from hpcagent_bench.polyhedral import ppcg as ppcg_transform

    problem = ppcg_transform.missing_tool(Language.HIP)
    if problem:
        return problem
    return device_and_tools_missing(gpu_profiling.KFD_DEVICE, ("hipcc",))


def user_plugins_missing() -> str:
    """ "" when an installed user plugin carries a ``ci`` block (a plugin's own CI installs it)."""
    from hpcagent_agent import plugins as agent_plugins

    from hpcagent_bench import plugins

    found = agent_plugins.find(plugins.roots())
    return "" if any(plugin.manifest.ci for plugin in found) else "an installed user plugin with a ci block"


def full_width_missing() -> str:
    """ "" when OpenMP runs on every physical core this process owns (its affinity: a CI runner, a Slurm or
    taskset slice; one thread per core, as a timed child is pinned), else what it runs at."""
    threads, owned = os.environ.get("OMP_NUM_THREADS"), flags.ncores()
    return "" if threads == str(owned) else f"OMP_NUM_THREADS={threads} on {owned} cores"


@dataclasses.dataclass(frozen=True, slots=True)
class HardwareGroup:
    """A marker for tests that need real hardware: what they need, and a probe naming what is missing."""

    needs: str
    missing: Callable[[], str]


#: Hardware groups. Unmarked tests are the CPU group: they run everywhere, CI included, and assert
#: what a host WITHOUT the hardware answers. A marked test runs only when ``-m`` names its group.
HARDWARE_GROUPS: Mapping[str, HardwareGroup] = MappingProxyType(
    {
        "papi": HardwareGroup("libpapi loadable on Linux", papi_missing),
        "hw_counters": HardwareGroup(
            "an armable CPU hardware counter (a real PMU, an open perf_event gate)", counters_missing
        ),
        "perf": HardwareGroup("perf sampling (perf on PATH, perf_event_paranoid <= 2)", perf_missing),
        "timing": HardwareGroup(
            "the whole host at OMP_NUM_THREADS = its core count, otherwise idle: a timing ratio is noise on a shared"
            " runner (the canon speed gate, tests/test_canon_perf_gate.py; the reference's no-gain check)",
            full_width_missing,
        ),
        "amd": HardwareGroup("an AMD GPU (/dev/kfd) with rocminfo and rocprofv3", amd_missing),
        "judge_image": HardwareGroup(
            "the judge image (/opt/harness) on an AMD GPU node (/dev/kfd) with rocminfo, hipcc and cupy",
            judge_image_missing,
        ),
        "nvidia": HardwareGroup("an NVIDIA GPU (/dev/nvidiactl) with nsys", nvidia_missing),
        "cupy_gpu": HardwareGroup("a GPU (AMD or NVIDIA) and cupy", cupy_gpu_missing),
        "nvcc": HardwareGroup("the nvcc compiler on PATH -- compile-only, no device", nvcc_missing),
        "rocm": HardwareGroup("the ROCm SDK (HIP's CMake package) -- compile-only, no device", rocm_missing),
        "user_plugins": HardwareGroup(
            "user plugins installed with a ci block (HPCAGENT_BENCH_USER_PLUGIN_DIRS, a plugin's own CI)",
            user_plugins_missing,
        ),
        "ppcg": HardwareGroup(
            "the ppcg column's whole toolchain: ppcg, hipify-perl, hipcc and an AMD GPU (/dev/kfd)",
            ppcg_missing,
        ),
    }
)


def named_groups(markexpr: str) -> frozenset[str]:
    """The hardware groups a ``-m`` expression names, as whole words."""
    return frozenset(group for group in HARDWARE_GROUPS if re.search(rf"\b{re.escape(group)}\b", markexpr))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect every hardware test whose group the ``-m`` expression does not name."""
    named = named_groups(str(config.getoption("markexpr") or ""))
    dropped = [
        item
        for item in items
        if any(item.get_closest_marker(group) is not None and group not in named for group in HARDWARE_GROUPS)
    ]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        dropped_ids = {id(item) for item in dropped}
        items[:] = [item for item in items if id(item) not in dropped_ids]


def pytest_runtest_setup(item: pytest.Item) -> None:
    """A selected hardware test on a host without its hardware fails here, never skips.

    ``sealed`` is the one marker that SKIPS instead, and it is a different kind of claim: the
    hardware groups are opt-in through ``-m`` (asking for them on a host that lacks them is a
    mistake worth failing), while every ``sealed`` test is collected by default everywhere and a
    host with no unprivileged user namespaces is the ordinary case, not an operator error.
    """
    for group, hardware in HARDWARE_GROUPS.items():
        if item.get_closest_marker(group) is None:
            continue
        missing = hardware.missing()
        if missing:
            pytest.fail(f"-m selected the {group} group, but this host lacks: {missing}", pytrace=False)
    if item.get_closest_marker("sealed") is not None:
        refusal = seal_capability.userns_refusal()
        if refusal:
            pytest.skip(f"skip:no-userns: {refusal}")


def pytest_configure(config: pytest.Config) -> None:
    for group, hardware in HARDWARE_GROUPS.items():
        config.addinivalue_line(
            "markers",
            f"{group}: needs {hardware.needs}; deselected unless -m names {group}, and a selected test "
            "fails at setup on a host without it.",
        )
    config.addinivalue_line(
        "markers",
        "sealed: needs a host that can enter the grading seal -- unprivileged user, mount and pid "
        "namespaces (hpcagent_bench/seal.py). Collected everywhere; SKIPPED with the kernel's own "
        "refusal on a host that cannot, and selected with -m sealed by the mpi CI job's sealed phase, "
        "which fails when this host cannot enter the seal.",
    )
    config.addinivalue_line(
        "markers",
        "real_fuzz: keep the full (GPU-scale) fuzz size range -- opt out of the "
        "suite-wide small-size cap. Only for tests that validate the fuzz machinery itself.",
    )
    config.addinivalue_line(
        "markers",
        "smoke: fast end-to-end check of one feature (seconds to a few minutes, no Slurm, no GPU); "
        "collected and run by default, selected alone with -m smoke.",
    )
    config.addinivalue_line(
        "markers",
        "integration: end-to-end test that builds/runs a real artifact (native compile, "
        "heavier + slower than a unit test); still collected and run by default, not skipped.",
    )
    config.addinivalue_line(
        "markers",
        "dace_frontend: parses the whole generated corpus through the DaCe python "
        "frontend, one subprocess per kernel. Needs dace importable; minutes, not seconds.",
    )
    config.addinivalue_line(
        "markers",
        "dace_numeric: lowers, compiles and RUNS each generated DaCe program against "
        "the numpy reference, one subprocess per kernel. Needs dace importable and a C++ "
        "toolchain; minutes, not seconds.",
    )
    config.addinivalue_line(
        "markers",
        "dace_lowering: emits and LOWERS (to_sdfg) each level-3 kernel's generated DaCe port, one "
        "spawned child per kernel under a hard timeout. Needs dace importable; minutes, not seconds.",
    )
    config.addinivalue_line(
        "markers",
        "torch_agreement: runs every machine_learning port beside the upstream "
        "KernelBench PyTorch model it was ported from. Needs CPU torch importable and the "
        "third_party/KernelBench submodule checked out; minutes, not seconds.",
    )


#: Config keys every test's run file holds (:func:`suite_run_file`), set once per session by the fixtures below.
SESSION_CONFIG: dict[str, object] = {}
#: Config keys every test's run file holds unless the test is marked ``real_fuzz``.
SMALL_SIZES: dict[str, object] = {
    "fuzz.size_cap": 4096,
    "measurement.timing_backend": "min_of_k",
    "service.preset": "S",
    "mpi.leaderboard_preset": "S",
    "fuzz.anchor": "S",
    "fuzz.hidden_correctness_presets": ["S"] * 5,
}
#: Where the suite writes its run files: one fresh file per write, so a cached read never goes stale.
RUN_FILES = pathlib.Path(tempfile.mkdtemp(prefix="hpcagent-bench-run-files-"))
RUN_FILE_COUNT = iter(range(1 << 62))


def write_run_file(values: Mapping[str, object]) -> pathlib.Path:
    """A new run file whose ``config`` block is config.yaml's tree with ``values`` (dotted key -> value) over it, as
    the launcher writes one: every key, as JSON."""
    tree: dict[str, Any] = copy.deepcopy(yaml_defaults())
    for dotted, value in values.items():
        config.nest(tree, dotted, value)
    path = RUN_FILES / f"run-{next(RUN_FILE_COUNT)}.json"
    path.write_text(json.dumps({"config": tree}, sort_keys=True), encoding="utf-8")
    return path


def run_file_values() -> dict[str, object]:
    """The dotted keys of the run file ``$HPCAGENT_BENCH_RUN`` names, every key (none when it names none)."""
    path = config.run_path()
    return dict(config.run_leaves(config.run_config(path))) if path is not None else {}


def run_env(values: Mapping[str, object]) -> dict[str, str]:
    """The ``$HPCAGENT_BENCH_RUN`` of a child whose run file holds the current one's keys with ``values`` over them."""
    return {config.RUN_ENV: str(write_run_file({**run_file_values(), **values}))}


def launch_config(launch: Mapping[str, str]) -> dict[str, object]:
    """The config keys among a launch file's ``NAME=value`` pairs (a packet's resolved env), parsed by type."""
    dotted = {config.env_name(key): key for key in config.FIELDS}
    return {dotted[name]: run_file.launch_value(dotted[name], text) for name, text in launch.items() if name in dotted}


@pytest.fixture(autouse=True)
def suite_run_file(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test runs under a run file (``$HPCAGENT_BENCH_RUN``, the one channel of a key into a spawned child or a
    container): the session's keys and, by default, SMALL fuzz-drawn sizes.

    The real sweep draws up to ~10^8-element (GPU-scale) shapes; grading a Python-loop numpy reference at that size
    takes minutes, so an uncapped grade()/score_task_fuzzed test silently becomes a multi-minute hang. Pinning
    ``fuzz.size_cap`` small keeps the exact same code path but sub-second. The held-out cases draw their sizes around a
    DECLARED rung, so they are pinned to the smallest rung too, and so are ``fuzz.anchor`` (the final protocol's timed
    shapes), ``service.preset`` and ``mpi.leaderboard_preset`` (a judge or a scaling run that names no rung).
    ``timing_backend`` is pinned as well: the shipped ``mannwhitney_delta`` needs ``measurement.repeat`` samples, and
    the scoring-logic tests pass a small repeat. A test that is ABOUT a rung still names it (an override or its own
    run file wins). Tests that assert on the real large draws opt out with ``@pytest.mark.real_fuzz``."""
    small = {} if request.node.get_closest_marker("real_fuzz") else SMALL_SIZES
    monkeypatch.setenv(config.RUN_ENV, str(write_run_file({**SESSION_CONFIG, **small})))


#: The :func:`run_config` fixture: dotted key -> value over the current run file; returns the new file.
RunFileWriter = Callable[[Mapping[str, object]], pathlib.Path]


@pytest.fixture
def run_config(monkeypatch: pytest.MonkeyPatch, suite_run_file: None) -> RunFileWriter:
    """Set config keys (dotted key -> value) for this test, in this process and every child it starts: a new run file
    holding the current one's keys with ``values`` over them, named by ``$HPCAGENT_BENCH_RUN``. Returns its path.
    Built over the suite's run file (:func:`suite_run_file`), which would otherwise replace these keys."""

    def put(values: Mapping[str, object]) -> pathlib.Path:
        path = write_run_file({**run_file_values(), **values})
        monkeypatch.setenv(config.RUN_ENV, str(path))
        return path

    return put


@pytest.fixture(scope="session", autouse=True)
def toolchain_library_roots() -> Iterator[None]:
    """``grading.library_roots`` on a host whose BLAS sits outside the roots the library audit knows (a spack tree
    on a login node): the directories of the BLAS the judge links and of every library that one needs, or honest
    grades fail the audit there (docs/anti_cheat.md section 14). In the judge image these are under ``/opt`` and
    ``/usr`` already."""
    gcc = shutil.which("gcc")
    if gcc is None:
        yield
        return
    found = subprocess.run([gcc, "-print-file-name=libopenblas.so"], capture_output=True, text=True, check=False)
    blas = os.path.realpath(found.stdout.strip())
    listed = subprocess.run(["ldd", blas], capture_output=True, text=True, check=False)
    needed = listed.stdout if os.path.isabs(found.stdout.strip()) else ""
    files = [blas, *(line.split("=> ")[1].split()[0] for line in needed.splitlines() if "=> /" in line)]
    roots = OrderedSet(str(pathlib.Path(os.path.realpath(file)).parent) for file in files if needed)
    SESSION_CONFIG["grading.library_roots"] = list(roots)
    yield
    SESSION_CONFIG.pop("grading.library_roots", None)


@pytest.fixture(scope="session", autouse=True)
def judge_store_per_session() -> Iterator[None]:
    """The judge store (``cache.disk_results_dir``) in a directory of this session under the repo's ignored
    ``.scratch/``: a test that turns the store on never reads what another run left in ``$SCRATCH``, nor writes
    there."""
    root = paths.ROOT / ".scratch" / "test-judge-store"
    root.mkdir(parents=True, exist_ok=True)
    directory = pathlib.Path(tempfile.mkdtemp(dir=root))
    SESSION_CONFIG["cache.disk_results_dir"] = str(directory)
    yield
    SESSION_CONFIG.pop("cache.disk_results_dir", None)
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture(autouse=True)
def restore_config_overrides() -> Iterator[None]:
    """Give every test back the config overrides it started with.

    A ``config.set_override`` is process-global and no fixture undoes it -- ``monkeypatch`` cannot,
    it is not an env var. ``spec.resolve_preset`` pins ``fuzz.anchor`` (and ``seeds.fuzz``) as a
    side effect of parsing a preset token, so ONE test that resolves a preset re-anchored the fuzz
    sampler for every later test in that xdist worker: test_fuzz drew sizes around ``S`` while
    asserting bounds computed from ``XL`` and failed ``50000 <= 7``. It passed alone and failed in
    the suite, which is the same order-dependence :func:`restore_cpu_affinity` below exists for.

    A snapshot rather than a list of keys to clear, so the next global someone pins is covered
    too, and restoring rather than clearing so an override a session fixture set legitimately
    survives."""
    snapshot = config.OVERRIDES.snapshot()
    yield
    config.OVERRIDES.replace(snapshot)


#: The re-imports made while a test's fixtures were set up (a module-scoped fixture's included), kept across its call.
FRESHENED_AT_SETUP = pytest.StashKey[list[str]]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Set aside the re-imports the fixtures made (``tests.fresh_module.fresh``): only the test's own are undone.
    At the call, not as a second ``pytest_runtest_setup``: that name is the hardware gate's, which it would replace."""
    item.stash[FRESHENED_AT_SETUP] = list(FRESHENED)
    FRESHENED.clear()
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Iterator[None]:
    """Once every fixture is finalized (``monkeypatch`` has put the environment back), execute each module the test
    re-imported under its own environment once more. Left as the test built it, the submit tool keeps that test's
    spent marker, and every later test of the worker that submits is told it already did."""
    yield
    restore_freshened()
    FRESHENED.extend(item.stash.get(FRESHENED_AT_SETUP, []))


@pytest.fixture(scope="module", autouse=True)
def restore_module_config_overrides() -> Iterator[None]:
    """The same restore around each MODULE: a module-scoped fixture (a judge started with
    ``service.preset=S``) sets its overrides before any per-test snapshot is taken, so the per-test
    restore keeps them as the starting state, and without this they outlive the module into the
    next one on that worker (timed shapes drawn around ``S``: ``{"N": 4}``, ``{"N": 3}``, ...)."""
    snapshot = config.OVERRIDES.snapshot()
    yield
    config.OVERRIDES.replace(snapshot)


@pytest.fixture
def every_request_allowed() -> Iterator[None]:
    """The test runs under a setup that allows every gated request (:mod:`tests.request_allowances`)."""
    with allowing_every_request():
        yield


@pytest.fixture
def restored_environ() -> Iterator[None]:
    """``os.environ`` as it was before the test: ``service.serve()`` pins the judge's OpenMP context in the process
    environment for good, which a later test in the same worker would otherwise inherit."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _results_db_per_test(run_config: Callable[[Mapping[str, object]], pathlib.Path]) -> Iterator[None]:
    """Every test records into its own directory under the repo's ignored ``.scratch/``, deleted
    afterwards: the checkout root would keep a file another schema's test then trips over, and
    ``tmp_path`` is tmpfs on a login node, which ``record.db_path`` refuses. A checkout that is itself
    on tmpfs (a node-local test run) admits it: the DB is the test's scratch, not a result."""
    from hpcagent_bench.harness.record_identity import memory_backed_fstype

    root = paths.ROOT / ".scratch" / "test-results-db"
    root.mkdir(parents=True, exist_ok=True)
    directory = pathlib.Path(tempfile.mkdtemp(dir=root))
    run_config(
        {
            "record.db_path": str(directory / "hpcagent_bench.db"),
            "record.allow_memory_db": memory_backed_fstype(str(root)) is not None,
        }
    )
    yield
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture(autouse=True)
def _restore_cpu_affinity() -> Iterator[None]:
    """Give every test back the CPU affinity it started with.

    ``timing.pin_threads()`` narrows the PROCESS affinity to one thread per physical core, and any
    test that grades through ``harbor_verify.grade`` calls it. The narrowing then outlives that test: a
    later one in the same xdist worker sees a machine that looks bound, which is a different code
    path (:func:`flags.ncores` only consults ``SLURM_CPUS_PER_TASK`` when affinity still spans the
    node). That made results depend on test ORDER -- passing alone, failing in the suite."""
    if not modules.defines(os, "sched_getaffinity"):  # macOS / Windows have no affinity API
        yield
        return
    before = os.sched_getaffinity(0)
    yield
    if os.sched_getaffinity(0) != before:
        os.sched_setaffinity(0, before)


@pytest.fixture(autouse=True)
def no_numba_pool_left_launched() -> Iterator[None]:
    """Fail the test that launches numba's ``omp`` pool in its xdist worker.

    A numba child forked from a worker whose pool is launched is terminated with SIGTERM when it enters a
    parallel region (:func:`omp_context.numba_omp_pool_launched`), so ONE in-process ``parallel=True`` call
    breaks every later numba oracle leg on that worker, in whichever test the scheduler put there. Run
    such a kernel in a forked child, or mark the test :func:`tests.own_process.isolated`."""
    launched_before = omp_context.numba_omp_pool_launched()
    yield
    if not launched_before and not os.environ.get(ISOLATED_ENV) and omp_context.numba_omp_pool_launched():
        pytest.fail("this test launched numba's omp pool in the worker; fork the kernel or mark the test isolated")


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    """Close every matplotlib figure a test left open, whichever way it ended, so a test has no figure cleanup of its
    own. A test that never imported pyplot has no figure, and this does not import it for one."""
    yield
    if (pyplot := sys.modules.get("matplotlib.pyplot")) is not None:
        pyplot.close("all")


@pytest.fixture
def one_mib_thread_stacks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """OpenMP thread stacks of 1 MiB, for a test of a memory cap far under what the cap also reserves.

    The cap is raised by one ``OMP_STACKSIZE`` stack per thread the process may run, and at the launched
    512 MiB a many-core host's reserve alone would dwarf the budget such a test is about. The stack and
    the configured size move together, as a launch with 1 MiB stacks would have them."""
    monkeypatch.setenv("OMP_STACKSIZE", "1M")
    with config.overridden("limits.thread_stack_mb", 1), config.overridden("limits.thread_reserve_mb", 1):
        yield


#: Starts an in-process judge: ``make(cfg)`` -> ``(srv, url)``.
JudgeFactory = Callable[..., tuple[ThreadingHTTPServer, str]]


@contextlib.contextmanager
def judge_factory() -> Iterator[JudgeFactory]:
    """Factory that starts an in-process judge on an OS-assigned port.

    Call ``make(cfg)`` -> ``(srv, url)``; every server started is shut down when the block exits, so
    tests never write their own try/finally cleanup. ``rank`` is the judge's own rank (the
    ``serve --rank`` identity every request is checked against). A test file's ``__main__`` uses this
    directly; under pytest it is the :func:`make_judge` fixture.
    """
    servers: list[ThreadingHTTPServer] = []

    def make(cfg: RunConfig, rank: int = DEFAULT_RANK) -> tuple[ThreadingHTTPServer, str]:
        srv = make_server("127.0.0.1", 0, cfg, rank=rank)  # port 0 -> OS-assigned
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        yield make
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()


@pytest.fixture
def make_judge() -> Iterator[JudgeFactory]:
    with judge_factory() as make:
        yield make


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Print a failure's reason WHEN IT FAILS, rather than only in the end-of-run summary.

    pytest defers every traceback to the FAILURES section, which is written by
    ``pytest_terminal_summary`` after the session ends. Two endings this suite reaches routinely
    never get there: a job or step cap is a SIGKILL, and an xdist INTERNALERROR aborts the session
    outright. The failure is then a bare ``F`` with no reason attached, even when the test failed
    long before the job died.

    This is the argument the ``-v`` on the sweeps already makes, carried to the other half: the
    name has to be printed BEFORE the test runs, and the reason has to be printed WHEN it fails.
    Both halves have to survive a kill rather than a clean finish.
    """
    if report.failed and report.longrepr is not None:
        print(f"\n=== FAILED {report.nodeid} ({report.when}) ===\n{report.longrepr}\n", flush=True)


#: GitHub shows at most ten annotations of a step; one carries this many characters of failures.
ANNOTATION_CHARS = 3500
ANNOTATION_LIMIT = 10


def failure_lines(reporter: pytest.TerminalReporter) -> list[str]:
    """One ``<test id>: <first line of its error>`` per failed or errored test of this session."""
    lines = []
    for kind in ("failed", "error"):
        for report in reporter.stats.get(kind, []):
            longrepr = report.longrepr
            crash = longrepr.reprcrash if isinstance(longrepr, (ExceptionChainRepr, ReprExceptionInfo)) else None
            text = crash.message if crash is not None else str(longrepr)
            kept = [line.strip() for line in text.splitlines() if line.strip()]
            first, last = (kept[0], kept[-1]) if kept else ("", "")
            # A child's traceback opens with "Traceback": its last line is the error itself.
            shown = first[:300] if last == first else f"{first[:120]} ... {last[:400]}"
            lines.append(f"{report.nodeid}: {shown}")
    return lines


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """On a GitHub runner, name every failure in error annotations: a job's annotations are readable
    without its log, which is what a reader without repository access to the log has."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    lines = failure_lines(terminalreporter)
    chunks: list[str] = []
    for line in lines:
        if chunks and len(chunks[-1]) + len(line) < ANNOTATION_CHARS:
            chunks[-1] += "\n" + line
        else:
            chunks.append(line)
    for index, chunk in enumerate(chunks[:ANNOTATION_LIMIT]):
        escaped = chunk.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        terminalreporter.write_line(f"::error title={len(lines)} failed tests ({index + 1})::{escaped}")
