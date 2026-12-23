# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One node of the inference step: prepare the caches and the model snapshot, then become the engine.

    $HPCAGENT_BENCH_IMAGE_PYTHON RUN_DIR/plan/inference_node.py RUN_DIR/plan/inference.json

Runs by path under the engine image's interpreter, which has no ``hpcagent_bench``: the standard library, pydantic
(through ``plan_schema.py`` beside this file) and the image's ``huggingface_hub``. The host planned every setting
(:mod:`hpcagent_bench.launch.engine`). Only what needs this node's image, GPUs or disk is decided here. It ends in
``exec``, so Slurm's step signal reaches the engine, and the monitor and the JIT publisher stay in the step's cgroup.
"""

import contextlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import re
import resource
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, MutableMapping
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hpcagent_bench.launch.plan_schema import StepPlan

__all__ = [
    "aiter_cache",
    "jit_publish",
    "jit_seed",
    "main",
    "node_address",
    "resolve_snapshot",
    "short_shards",
    "temperature_overlay",
    "translate_devices",
]

HERE = pathlib.Path(__file__).resolve().parent
#: What the engine images bake: the tuned fused_moe configs, and aiter's prebuilt kernels with their GPU arch.
IMAGE_MOE_CONFIGS = pathlib.Path("/opt/moe-configs")
IMAGE_AITER = pathlib.Path("/opt/aiter-jit")
IMAGE_AITER_ARCH = pathlib.Path("/opt/aiter-jit-arch")
#: How long rank 0 waits for shards another process is still writing, and how often everyone looks.
SHARD_WAIT_S = 600.0
SHARD_POLL_S = 15.0
MARKER_POLL_S = 10.0
HEALTH_POLL_S = 30.0
#: aiter never breaks a lock whose holder ran on another host. No aiter build takes an hour.
STALE_LOCK_S = 3600.0
#: Folder levels of an aiter cache that hold locks. The trees below hold build output only.
LOCK_DEPTH = 4
#: The prefix of an entry a publisher is still copying, and the age at which one is a killed publisher's.
STAGE_PREFIX = ".jit-layer-staging"
STALE_STAGE_S = 86400.0


def plan_module() -> ModuleType:
    """``plan_schema.py`` beside this file, loaded by path: an image may start its interpreter with PYTHONSAFEPATH."""
    spec = importlib.util.spec_from_file_location("plan_schema", HERE / "plan_schema.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"no plan_schema.py beside {__file__}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scratch() -> pathlib.Path:
    return pathlib.Path(os.environ.get("TMPDIR") or "/tmp")


def remove(path: pathlib.Path) -> None:
    """``rm -rf``: a file, a link or a tree, absent or not. What cannot be removed stays."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def translate_devices(env: MutableMapping[str, str]) -> None:
    """ROCR_VISIBLE_DEVICES as HIP_VISIBLE_DEVICES: ray refuses the first, and with both set the runtime filters
    twice and the engine sees fewer devices than its tensor-parallel size."""
    if devices := env.pop("ROCR_VISIBLE_DEVICES", ""):
        env["HIP_VISIBLE_DEVICES"] = env.get("HIP_VISIBLE_DEVICES") or devices


def gpu_arch() -> str:
    """The first ``gfx`` name ``rocminfo`` prints, "" without ROCm."""
    try:
        listed = subprocess.run(["rocminfo"], capture_output=True, text=True, check=False).stdout
    except OSError:
        return ""
    found = re.search(r"gfx[0-9a-f]+", listed)
    return found[0] if found else ""


def aiter_cache(root: pathlib.Path, fallback: str, arch: str) -> dict[str, str]:
    """The persistent aiter JIT cache of this (aiter build, GPU arch), shared by every job, as the names pointing at
    it: aiter compiles kernels on first use, and the container's rootfs loses that work when the job ends.

    Seeded once from the image's prebuild, staged and renamed so racing ranks leave no half-seeded tree. A failed seed
    returns nothing, which keeps the image's prebuild: an empty cache would rebuild every kernel on the first
    request."""
    try:
        version = importlib.metadata.version("amd-aiter")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    name = f"aiter-{version}-{arch}" if version and arch else fallback
    cache = pathlib.Path(f"{root}/{name}")
    if not (cache / ".seeded").exists():
        seed_aiter(cache, arch)
    if not (cache / ".seeded").exists():
        print(f"aiter: seeding {cache} FAILED; using the in-image prebuild only", file=sys.stderr)
        return {}
    for depth in range(LOCK_DEPTH):
        for lock in cache.glob("*/" * depth + "lock*"):
            with contextlib.suppress(OSError):
                if lock.is_file() and time.time() - lock.stat().st_mtime > STALE_LOCK_S:
                    lock.unlink()
    print(f"aiter: persistent JIT cache {cache}")
    # GPU_ARCHS: aiter compiles for this list. The image names every arch it carries, and an asm-only module fails on
    # some of them.
    return {"AITER_JIT_DIR": str(cache), "AITER_ROOT_DIR": str(cache / "root"), "GPU_ARCHS": arch}


def seed_aiter(cache: pathlib.Path, arch: str) -> None:
    """Fill ``cache`` from the image's prebuild. Only a prebuild for this arch seeds: another's fails at load."""
    staged = cache.with_name(f"{cache.name}.seeding.{socket.gethostname()}.{os.getpid()}")
    try:
        built_for = IMAGE_AITER_ARCH.read_text().strip() if IMAGE_AITER_ARCH.is_file() else ""
        staged.mkdir(parents=True, exist_ok=True)
        if IMAGE_AITER.is_dir() and arch and built_for == arch:
            shutil.copytree(IMAGE_AITER, staged, symlinks=True, dirs_exist_ok=True)
        (staged / ".seeded").touch()
        staged.rename(cache)
    except (OSError, shutil.Error) as exc:
        print(f"aiter: {exc}", file=sys.stderr)
        remove(staged)


def short_shards(snapshot: pathlib.Path) -> list[str]:
    """The safetensors files whose size is not 8 + header + the last tensor's end: bytes still in flight or a
    truncated download (job 807005: SGLang read shards snapshot_download had returned, "file not fully covered")."""
    short = []
    for shard in sorted(snapshot.glob("*.safetensors")):
        with shard.open("rb") as stream:
            header_len = int.from_bytes(stream.read(8), "little")
            try:
                header = json.loads(stream.read(header_len))
            except ValueError:
                short.append(shard.name)
                continue
        end = max((entry["data_offsets"][1] for name, entry in header.items() if name != "__metadata__"), default=0)
        if 8 + header_len + end != shard.stat().st_size:
            short.append(shard.name)
    return short


def pinned(repo: str, revision: str) -> str:
    """``repo@revision``, or ``repo`` alone without a revision."""
    return f"{repo}@{revision}" if revision else repo


def fetch_snapshot(repo: str, revision: str) -> pathlib.Path:
    """The snapshot of ``repo`` at commit ``revision`` ("": the hub's current one) with every shard whole, downloaded
    where the cache lacks it."""
    from huggingface_hub import hf_hub_download, snapshot_download

    model, commit = pinned(repo, revision), revision or None
    try:
        # Checks every file, a complete cache downloads nothing.
        path = snapshot_download(repo_id=repo, revision=commit, max_workers=8)
    except Exception as refused:  # noqa: BLE001  # whatever the hub client raises offline: the cache as it is
        try:
            path = snapshot_download(repo_id=repo, revision=commit, local_files_only=True)
        except Exception as missing:
            raise SystemExit(f"model {model}: no download ({refused}) and not in the cache ({missing})") from missing
    snapshot = pathlib.Path(path)
    if revision and snapshot.name != revision:  # the hub cache names a snapshot's folder by its commit
        raise SystemExit(f"model {model}: the hub client returned another commit's snapshot, {snapshot}")
    deadline = time.monotonic() + SHARD_WAIT_S
    while (short := short_shards(snapshot)) and time.monotonic() < deadline:
        time.sleep(SHARD_POLL_S)
    for name in short:  # still short after the wait: fetch those shards again, once
        hf_hub_download(repo_id=repo, revision=commit, filename=name, force_download=True)
    if short := short_shards(snapshot):
        raise SystemExit(f"model {model}: shards still incomplete after a forced download: {', '.join(short)}")
    return snapshot


def resolve_snapshot(repo: str, revision: str, rank: int, step: str) -> pathlib.Path:
    """The local snapshot of ``repo`` at ``revision``: with a bare repo id the engine asks the hub during startup.
    Rank 0 fetches and writes a marker the others wait for, since concurrent downloads into the shared cache let a node
    load a shard another was still writing. HF_HOME is set before this imports the hub client, which reads it once."""
    from huggingface_hub import constants

    marker = pathlib.Path(constants.HF_HUB_CACHE) / f".hb-ready-{pinned(repo, revision).replace('/', '--')}-{step}"
    if rank == 0:
        snapshot = fetch_snapshot(repo, revision)
        marker.write_text(str(snapshot))
        return snapshot
    while not marker.is_file() or not marker.read_text():
        time.sleep(MARKER_POLL_S)
    return pathlib.Path(marker.read_text())


def temperature_overlay(snapshot: pathlib.Path, temperature: float, overlay: pathlib.Path) -> pathlib.Path:
    """A node-local view of ``snapshot`` whose generation config differs in ``temperature`` alone. The harness sends
    none, so both engines take it from there (SGLang fills it before ``--preferred-sampling-params`` applies)."""
    remove(overlay)
    overlay.mkdir(parents=True)
    for entry in snapshot.iterdir():
        if entry.name != "generation_config.json":
            (overlay / entry.name).symlink_to(entry.resolve())
    source = snapshot / "generation_config.json"
    config = json.loads(source.read_text()) if source.exists() else {}
    config["temperature"] = temperature
    (overlay / "generation_config.json").write_text(json.dumps(config, indent=2))
    return overlay


def node_address() -> str:
    """The IPv4 address this node's name resolves to, the one a keyed server's clients dial. Never a wildcard or
    loopback bind."""
    name = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    try:
        address = socket.gethostbyname(name)
    except OSError as exc:
        raise SystemExit(f"keyed endpoint: {name} does not resolve ({exc}); refusing to bind") from exc
    if address.startswith("127.") or address == "0.0.0.0":  # noqa: S104  # the refused bind
        raise SystemExit(f"keyed endpoint: {name} resolves to no routable IPv4 address ({address}); refusing to bind")
    return address


def copy_entry(source: pathlib.Path, target: pathlib.Path) -> bool:
    """Copy a file, link or tree with its mode and times, False (and nothing left) when it fails. Never ownership or
    xattrs, which containers and Lustre refuse to restore."""
    try:
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, target, symlinks=True, copy_function=copy_file)
        else:
            copy_file(source, target)
    except (OSError, shutil.Error):
        remove(target)
        return False
    return True


def copy_file(source: str | pathlib.Path, target: str | pathlib.Path) -> None:
    shutil.copyfile(source, target, follow_symlinks=False)
    if not os.path.islink(source):
        status = os.stat(source)
        os.chmod(target, status.st_mode & 0o7777)
        os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns))


def jit_seed(shared: pathlib.Path, local: pathlib.Path) -> None:
    """Copy the shared cache's entries into the node-local layer, never over an existing one."""
    local.mkdir(parents=True, exist_ok=True)
    if not shared.is_dir():
        return
    for entry in shared.iterdir():
        if entry.name.startswith(STAGE_PREFIX):
            with contextlib.suppress(OSError):
                if time.time() - entry.lstat().st_mtime > STALE_STAGE_S:
                    remove(entry)
        elif not os.path.lexists(local / entry.name):
            copy_entry(entry, local / entry.name)
    drop_dead_entries(local)


def drop_dead_entries(root: pathlib.Path) -> None:
    """vLLM's compile cache names inductor artifacts by absolute path. An entry compiled under another job's
    node-local layer would end the engine at startup (FileNotFoundError)."""
    for manifest in list(root.rglob("vllm_compile_cache.py")):
        named = re.findall(r"'(/[^']*)'", manifest.read_text(errors="replace"))
        if not all(os.path.exists(path) for path in named):
            remove(manifest.parent)


def jit_publish(local: pathlib.Path, shared: pathlib.Path) -> None:
    """Add the local entries the shared cache lacks. An existing entry is another engine's valid result, and rewriting
    it under a concurrent reader on NFS is what produced ESTALE."""
    if not local.is_dir():
        return
    shared.mkdir(parents=True, exist_ok=True)
    for entry in local.iterdir():
        target = shared / entry.name
        if entry.name.startswith(STAGE_PREFIX):
            continue
        if entry.is_dir() and not entry.is_symlink() and target.is_dir():
            jit_publish(entry, target)
        elif entry.exists() and not os.path.lexists(target):
            publish_entry(entry, target)


def publish_entry(entry: pathlib.Path, target: pathlib.Path) -> None:
    """Copy beside ``target`` under a staging name, then rename into place unless another publisher came first."""
    staged = target.with_name(f"{STAGE_PREFIX}.{socket.gethostname()}.{os.getpid()}.{target.name}")
    if copy_entry(entry, staged):
        if not os.path.lexists(target):
            with contextlib.suppress(OSError):
                staged.rename(target)
        remove(staged)


def answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=10):
            return True
    except (urllib.error.URLError, OSError):
        return False


def publish_loop(
    url: str,
    layers: Iterable[tuple[pathlib.Path, pathlib.Path]],
    interval_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Publish every (local, shared) layer each ``interval_s`` once the engine answers, until the step ends."""
    while not answers(url):
        sleep(HEALTH_POLL_S)
    while True:
        for local, shared in layers:
            try:
                jit_publish(local, shared)
            except OSError as exc:  # the next round tries again
                print(f"jit cache: {local}: {exc}", file=sys.stderr, flush=True)
        print("jit cache: published the node-local layer to the shared caches", flush=True)
        sleep(interval_s)


def layer_root(plan: "StepPlan", rank: int) -> pathlib.Path:
    """Keyed by run and rank, so jobs sharing a node never share a write layer."""
    return scratch() / f"hpcagent-bench-jit-{plan.run_id}-{rank}"


def layer_dirs(plan: "StepPlan", rank: int) -> dict[str, pathlib.Path]:
    names = () if plan.jit_layer is None else plan.jit_layer.names
    return {name: layer_root(plan, rank) / plan.cache_roots[name].parent.name.lstrip(".") for name in names}


def make_dirs(paths: Iterable[pathlib.Path]) -> None:
    """Create the cache directories. One that cannot be made is the engine's to report."""
    for path in paths:
        with contextlib.suppress(OSError):
            path.mkdir(parents=True, exist_ok=True)


def start_monitor(plan: "StepPlan") -> None:
    """The node's utilization sampler, never waited for: the step's end stops it."""
    argv = ["--role", "vllm", "--out-dir", str(plan.monitor_dir), "--interval-s", str(plan.monitor_interval_s)]
    subprocess.Popen([sys.executable, str(HERE / "node_monitor.py"), *argv, "--smi-timeout-s", str(plan.smi_timeout_s)])


def prepare_env(plan: "StepPlan", env: MutableMapping[str, str]) -> None:
    """Point the engine's caches and devices at this node, in ``env``."""
    translate_devices(env)
    # What this step owns, not the batch shell's whole node.
    env["OMP_THREAD_LIMIT"] = str(len(os.sched_getaffinity(0)))
    env["HF_HOME"] = str(plan.hf_home)
    configs = IMAGE_MOE_CONFIGS if IMAGE_MOE_CONFIGS.is_dir() else plan.moe_configs
    if configs.is_dir():
        env["VLLM_TUNED_CONFIG_FOLDER"] = str(configs)
    env.update({name: str(path) for name, path in plan.cache_roots.items()})
    env.update(aiter_cache(plan.aiter_root, plan.aiter_fallback, gpu_arch()))
    make_dirs(plan.cache_roots.values())
    if env.get("VLLM_API_KEY", "EMPTY") in ("", "EMPTY"):  # no key: vLLM would require the literal
        env.pop("VLLM_API_KEY", None)
    # vLLM reads it as the base of its internal ZMQ ports, and on a headless rank two sockets race for it.
    env.pop("VLLM_PORT", None)


def serve(plan_path: pathlib.Path) -> None:
    schema = plan_module()
    plan: StepPlan = schema.load(plan_path)
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    command = plan.command(rank)
    plan.log_dir.mkdir(parents=True, exist_ok=True)
    start_monitor(plan)
    # The process's own environment, which the exec hands over: huggingface_hub reads HF_HOME at import.
    prepare_env(plan, os.environ)
    step = f"{os.environ.get('SLURM_JOB_ID', 'local')}.{os.environ.get('SLURM_STEP_ID', os.getpid())}"
    model = resolve_snapshot(plan.model_repo, plan.model_revision, rank, step)
    if not model.is_dir():
        raise SystemExit(f"model {pinned(plan.model_repo, plan.model_revision)}: no snapshot at {model}")
    if plan.temperature is not None:
        model = temperature_overlay(model, plan.temperature, scratch() / f"hb-sampling-{plan.run_id}-{rank}")
    layers = layer_dirs(plan, rank)
    for name, local in layers.items():
        jit_seed(plan.cache_roots[name], local)
        os.environ[name] = str(local)
    if layers:
        print(f"jit cache: node-local layer {layer_root(plan, rank)}, published after {command.health_url} answers")
        subprocess.Popen([sys.executable, __file__, "publish", str(plan_path), str(rank)])
    os.environ.update(command.env)
    words = {schema.MODEL_PATH: str(model)}
    if schema.NODE_ADDRESS in command.argv:
        words[schema.NODE_ADDRESS] = node_address()
    argv = [sys.executable, *(words.get(word, word) for word in command.argv)]
    print(f"engine rank={rank} host={socket.gethostname()}: {' '.join(argv)}", flush=True)
    os.execve(argv[0], argv, os.environ)


def publish(plan_path: pathlib.Path, rank: int) -> None:
    plan: StepPlan = plan_module().load(plan_path)
    if plan.jit_layer is None:
        raise SystemExit(f"{plan_path} plans no JIT layer to publish")
    layers = [(local, plan.cache_roots[name]) for name, local in layer_dirs(plan, rank).items()]
    publish_loop(plan.command(rank).health_url, layers, plan.jit_layer.publish_interval_s)


def main(argv: list[str]) -> int:
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    match argv:
        case ["publish", plan, rank]:
            publish(pathlib.Path(plan), int(rank))
        case [plan]:
            serve(pathlib.Path(plan))
        case _:
            print("usage: inference_node.py <plan.json> | publish <plan.json> <rank>", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
