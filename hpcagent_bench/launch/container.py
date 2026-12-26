# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one container-runtime seam of the cluster launchers: how a step of a role runs in its container.

:func:`wrap` turns a role into the srun options and the command prefix of its step. Runtimes are ``ce``
(``srun --environment=<per-role EDF>``) and the exec rows of ``container_backends.txt`` (apptainer through ``run``,
since ``exec`` skips the launch hook, podman, docker). Every runtime keeps host networking, since roles talk over node
hostnames and ports. MPI gangs are Container Engine only (:func:`check_gang`): other runtimes lack the fabric hooks and
would fall back to TCP.

Knobs (runtime, GPU flags, mounts, limits, inference shape) arrive as :class:`Launch` fields. The paths a launch
computed (RUN_DIR, the shared folder, the checkout, ...) are read from :attr:`Launch.env`, the launcher's exported
environment, and a missing one is an error. Config keys come from the run file (:func:`config.current`).
"""

import dataclasses
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence

from hpcagent_agent import judge_key
from hpcagent_agent import plugins as agent_plugins

from hpcagent_bench import config, containers, fused, paths
from hpcagent_bench.config_codes import AgentRootfs

__all__ = [
    "AGENT_PAYLOAD_MOUNT",
    "JUDGE_PACKAGE_MOUNT",
    "PLUGIN_MOUNT",
    "RANK_ROLE",
    "ContainerError",
    "Launch",
    "Wrap",
    "agent_binds",
    "agent_plugin_binds",
    "backend_program",
    "check_gang",
    "derived_edf",
    "edf_file",
    "edf_with_checkout",
    "forwarded_names",
    "image_sha",
    "judge_store",
    "plugin_binds",
    "plugin_dirs",
    "role_binds",
    "role_mounts",
    "secret_binds",
    "site_bind",
    "wrap",
]

AGENT_PAYLOAD_MOUNT = "/opt/hpcagent-bench-agent"
#: Where the judge image's editable hpcagent_bench install looks for the package.
JUDGE_PACKAGE_MOUNT = "/opt/hpcagent-bench"
PLUGIN_MOUNT = "/opt/hpcagent-bench-plugins"

#: Names a podman/docker step forwards (``--env NAME``): what every role reads, then what one role alone reads. Other
#: host variables (CC, CPPFLAGS, ...) must stay out, so a new job key a role reads needs a line here. Only
#: HPCAGENT_BENCH_ keys may be set by a judge image ENV.
ENV_SHARED = (
    r"HPCAGENT_BENCH_.*|SLURM_.*|SLURMD_NODENAME|CLUSTER_ENV_FILE|CONTAINER_RUNTIME|SCRIPT_DIR"
    r"|RUN_DIR|RUN_ROOT|SCRATCH|FAST_SCRATCH|JIT_CACHE_ROOT|HF_HOME|SHARED_HOST_DIR|SHARED_MOUNT"
    r"|GENERATED_CACHE_(HOST|MOUNT)|SETUP|TUNER|KERNELS|KERNELS_FILE|LANGUAGE|PROBLEMS_FILE|CPF_.*|KNOWLEDGE"
    r"|GPUS_PER_NODE|GRADE_CPUS|COLOCATE|COLOCATE_.*|AGENT_.*|JUDGE_.*|INFERENCE_.*|VLLM_.*|LITELLM_PORT"
    r"|PYTHONHASHSEED|OMP_STACKSIZE|OMP_THREAD_LIMIT"
)
ENV_INFERENCE = r"SGLANG_.*|AITER_.*|NCCL_.*|SERVER_NCCL_NET_GDR_LEVEL"
ENV_JUDGE = r"SERPAPI_.*|WEBSEARCH_.*"
ENV_AGENT = (
    r"ANTHROPIC_.*|CLAUDE_.*|OPENAI_.*|LITELLM_.*|API_FORCE_IDLE_TIMEOUT|API_TIMEOUT_MS|CONTEXT_LENGTH"
    r"|AGENTS_PER_NODE|TOOL_TIMEOUT_SECONDS|PROMOTE_BUDGET_SECONDS"
)
#: Forwarded to every step, set or not: the step's rank and GPUs.
ALWAYS_FORWARDED = (
    "CLUSTER_ENV_FILE",
    "SLURM_CPUS_PER_TASK",
    "SLURM_LOCALID",
    "SLURM_NODEID",
    "SLURM_NTASKS",
    "SLURM_PROCID",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
)
#: The roles that sign or verify episode tokens or call the judge itself (merge-node replays the deferred /submits).
KEY_ROLES = ("judge", "agent", "tuner", "merge")
#: The MPI ranks of a gang: the judge's container without its key and its store. A rank runs the submission and needs
#: neither, so its seal is not all that keeps them from it.
RANK_ROLE = "judge-rank"
#: The JIT category subdirs the engine writes. Never the whole JIT_CACHE_ROOT, which also holds .cpf-prerender and
#: canon.db that a trust_remote_code serving stack must not rewrite.
JIT_CATEGORIES = (".home", ".xdg", ".aiter", ".vllm", ".triton", ".inductor", ".torch-ext")


class ContainerError(RuntimeError):
    """A step cannot be given its container: a missing fact, EDF, image, mount block or unknown runtime."""


@dataclasses.dataclass(frozen=True, slots=True)
class Launch:
    """What one launch tells every step: the runtime, its knobs and the environment the launcher exported."""

    runtime: str
    env: Mapping[str, str]
    #: Site GPU flags, passed verbatim: apptainer ``--rocm``/``--nv``, podman ``--device ...``, docker ``--gpus all``.
    gpu_flags: tuple[str, ...] = ()
    #: Paths mounted at their own place instead of the role's policy, when any is given.
    mounts: tuple[str, ...] = ()
    memory: str = ""
    cpus: str = ""
    inference_nodes: int | None = None
    inference_mode: str | None = None
    #: Extra names a podman/docker step forwards, for variables the caller removed from this process.
    forward: tuple[str, ...] = ()
    backends: pathlib.Path = containers.BACKENDS_PATH

    def need(self, name: str) -> str:
        value = self.env.get(name, "")
        if not value:
            raise ContainerError(f"{name} is unset: the launcher exports it before a step is wrapped")
        return value


@dataclasses.dataclass(frozen=True, slots=True)
class Wrap:
    """One step's container: the srun options, and the command words in front of the step's own argv."""

    srun_args: tuple[str, ...] = ()
    prefix: tuple[str, ...] = ()

    def argv(self) -> list[str]:
        return [*self.srun_args, *self.prefix]


def make_dir(path: str) -> bool:
    """``mkdir -p``, False where it cannot be made: a missing bind source stops the container start."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return False
    return True


def judge_store(launch: Launch) -> str:
    """The judge's store (``cache.disk_results_dir``, else ``$SCRATCH/<name>``), created mode 700 with a striped
    ``goldens/``; "" without either. On the host: the image may lack lfs."""
    # Imported here: its chain resolves the run file at import, outside the CLI's refusal of a bad value.
    from hpcagent_bench.harness import disk_cache

    store = config.current().cache.disk_results_dir
    if not store and launch.env.get("SCRATCH"):
        store = f"{launch.env['SCRATCH']}/{disk_cache.DIRNAME}"
    if not store:
        return ""
    for path in (store, f"{store}/goldens"):
        pathlib.Path(path).mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.which("lfs", path=launch.env.get("PATH")):
        # goldens.STRIPE_LAYOUT: new files inherit it. A filesystem that is not lustre refuses, which is fine.
        layout = ["-E", "64M", "-c", "1", "-S", "4M", "-E", "-1", "-c", "-1", "-S", "4M"]
        subprocess.run(["lfs", "setstripe", *layout, f"{store}/goldens"], capture_output=True, check=False)
    return store


def role_mounts(launch: Launch, role: str) -> list[str]:
    """The paths ``role``'s container mounts at their own place. The agent gets only staged material (no checkout: it
    holds the reference implementations it is graded against); the judge needs the tree."""
    if launch.mounts:
        return list(launch.mounts)
    env = launch.env
    # Match agent* (not just agent-node), so a misspelled role cannot fall through to the judge's mounts.
    if role.startswith("agent"):
        lease = env.get("INFERENCE_SERVICE_LEASE_DIR", "")
        return [launch.need("RUN_DIR"), *([lease] if lease else [])]
    if role.startswith(("vllm", "inference")):
        jit_root = launch.need("JIT_CACHE_ROOT")
        jit = [f"{jit_root}/{category}" for category in JIT_CATEGORIES]
        hf_home = env.get("HF_HOME") or f"{launch.need('FAST_SCRATCH')}/hf"
        # SCRIPT_DIR lets the step re-execute run_cluster.sh; containers/inference holds the chat template.
        return [
            *(path for path in jit if make_dir(path)),
            hf_home,
            launch.need("RUN_ROOT"),
            launch.need("SCRIPT_DIR"),
            f"{launch.need('HPCAGENT_BENCH_REPO')}/containers/inference",
        ]
    mounts = [launch.need("HPCAGENT_BENCH_REPO"), launch.need("RUN_ROOT")]
    if cache_dir := env.get("HPCAGENT_BENCH_CACHE_DIR", ""):
        os.makedirs(cache_dir, exist_ok=True)
        mounts.append(cache_dir)
    if not role.startswith("judge"):
        return mounts
    # Golden files and shared numba sources: secret-seed reference outputs, for the judge and never for a rank.
    if role != RANK_ROLE and (store := judge_store(launch)):
        mounts.append(store)
    served = [config.current().service.canonical_parallel_form_dir]
    if setups := env.get("HPCAGENT_BENCH_FUSED_SETUPS_DIR", ""):
        # A fused judge grades each setup under its own CPF cache, so it mounts them all.
        try:
            served += fused.cpf_views(setups)
        except fused.FusedRefusal as exc:
            raise ContainerError(f"cpf-views: {exc.message}") from exc
    for view in filter(None, served):
        os.makedirs(view, exist_ok=True)
        mounts.append(view)
    return mounts


def plugin_entries(launch: Launch) -> list[tuple[str, str, str]]:
    """Every plugin as ``(host, container mount, container plugin folder)``, the checkout's before the user's."""
    repo = pathlib.Path(launch.need("HPCAGENT_BENCH_REPO"))
    user = agent_plugins.user_folders(launch.env)
    try:
        lines = agent_plugins.entries(pathlib.Path(PLUGIN_MOUNT), [repo / "plugins"], user=user)
    except ValueError as exc:
        raise ContainerError(str(exc)) from exc
    return [tuple(line.split(":")) for line in lines]  # type: ignore[misc]


def plugin_binds(launch: Launch) -> list[str]:
    """What every role but the engines binds for the plugins, ``host:container``, so the agent serves the tools and
    the judge the routes of the same plugins."""
    return [f"{entry[0]}:{entry[1]}" for entry in plugin_entries(launch)]


def plugin_dirs(launch: Launch) -> str:
    """The plugins' container folders, ``:``-joined (``HPCAGENT_BENCH_PLUGIN_DIRS``)."""
    return ":".join(entry[2] for entry in plugin_entries(launch))


def plugin_agent_view(launch_dir: str, folder: pathlib.Path, name: str, entries: Sequence[str]) -> pathlib.Path:
    """Copy ``entries`` of ``folder`` into ``<launch_dir>/plugin-views/<name>`` (bound read-only like the rest of the
    launch directory). Built in a temporary and renamed into place, so parallel agent launches of one run never see
    half a view; the first to finish wins. Links are followed, as a bind would."""
    view = pathlib.Path(launch_dir) / "plugin-views" / name
    if view.is_dir():
        return view
    view.parent.mkdir(parents=True, exist_ok=True)
    staged = pathlib.Path(tempfile.mkdtemp(prefix=f"{view.name}.", dir=view.parent))
    try:
        for path in entries:
            source, target = folder / path, staged / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            else:
                shutil.copy2(source, target)
        staged.chmod(0o755)
    except (OSError, shutil.Error) as exc:
        shutil.rmtree(staged, ignore_errors=True)
        raise ContainerError(f"cannot copy the agent view of {folder}: {exc}") from exc
    try:
        staged.rename(view)
    except OSError:
        shutil.rmtree(staged, ignore_errors=True)
    return view


def agent_plugin_binds(launch: Launch) -> list[str]:
    """:func:`plugin_binds` for an agent: of each plugin's own folder, only what the agent side reads (manifest, tools,
    skill and prompt pages, subagents, harness runners, ``agent_paths``). The rest of the folder (routes, studies,
    answers) and of its repository stays with the judge. A plugin installing into the agent keeps its root, which its
    package is built from.

    With AGENT_LAUNCH_DIR set the view is copied there and bound once: a bind per file took an agent EDF to 22 mounts,
    which pyxis refuses. Without it each path is bound by itself."""
    binds: list[str] = []
    for host, mount, plugin in plugin_entries(launch):
        folder = pathlib.Path(host + plugin.removeprefix(mount))
        try:
            manifest = agent_plugins.read(folder)
            block = manifest.manifest.install
            if block is not None and "agent" in block.roles:
                binds.append(f"{host}:{mount}")
                continue
            view = agent_plugins.agent_view(manifest)
        except ValueError as exc:
            raise ContainerError(str(exc)) from exc
        if launch_dir := launch.env.get("AGENT_LAUNCH_DIR", ""):
            copied = plugin_agent_view(launch_dir, folder, pathlib.PurePosixPath(mount).name, view)
            binds.append(f"{copied}:{plugin}")
            continue
        binds += [f"{folder}/{path}:{plugin}/{path}" for path in view]
    return binds


def agent_binds(launch: Launch) -> list[str]:
    """An agent step's read-only ``src:dst`` binds: the checkout's tools, the launch directory, and the checkout's
    lock file so the launch venv installs the versions this job's judge runs."""
    repo = launch.need("HPCAGENT_BENCH_REPO")
    launch_dir = launch.need("AGENT_LAUNCH_DIR")
    return [
        f"{repo}/agent:{AGENT_PAYLOAD_MOUNT}",
        f"{launch_dir}:{launch_dir}",
        f"{repo}/uv.lock:{JUDGE_PACKAGE_MOUNT}/uv.lock",
        f"{repo}/pyproject.toml:{JUDGE_PACKAGE_MOUNT}/pyproject.toml",
    ]


def launch_hook_bind(checkout: str) -> str:
    """The checkout's launch hook over the image's ENTRYPOINT: an image built before a change to it runs the
    checkout's."""
    return f"{checkout}/containers/images/lib/launch_venv.sh:/opt/launch/launch_venv.sh"


def secret_binds(launch: Launch) -> list[str]:
    """The judge key's directory at :data:`judge_key.SECRETS_MOUNT`, read-only. A file and never a variable: a graded
    child reads its judge's environment in ``/proc/self/environ``, while the seal hides ``/run``."""
    secrets = launch.env.get(judge_key.SECRETS_DIR_ENV, "")
    return [f"{secrets}:{judge_key.SECRETS_MOUNT}:ro"] if secrets else []


def site_bind(launch: Launch) -> str:
    """The site directory at its own path, read-only: ``import hpcagent_bench`` reads it, so every container that runs
    the package needs it, wherever the user keeps it."""
    experiments = launch.env.get(paths.EXPERIMENTS_ENV, "")
    if not experiments:
        raise ContainerError(f"{paths.EXPERIMENTS_ENV} is unset: helpers/scripts/site_dir.sh exports it")
    return f"{experiments}:{experiments}:ro"


def role_binds(launch: Launch, role: str) -> list[str]:
    """Binds beside the shared folder and :func:`role_mounts` (``src:dst[:ro]``), the same under every runtime."""
    env = launch.env
    engine = role.startswith(("vllm", "inference"))
    agent = role.startswith("agent")
    binds: list[str] = []
    # The judge image's editable install points at /opt/hpcagent-bench with no code.
    if not agent and not engine:
        binds += [f"{launch.need('HPCAGENT_BENCH_REPO')}:{JUDGE_PACKAGE_MOUNT}", site_bind(launch)]
    if role.startswith(KEY_ROLES) and role != RANK_ROLE:
        binds += secret_binds(launch)
    # Plugins and launch hook are read-only: an agent able to write a tool would change what its job runs.
    if not engine:
        found = agent_plugin_binds(launch) if agent else plugin_binds(launch)
        binds += [f"{bind}:ro" for bind in found]
        binds.append(f"{launch_hook_bind(launch.need('HPCAGENT_BENCH_REPO'))}:ro")
        # Node /dev/shm with exec for the launch hook's per-node venv.
        binds.append("/dev/shm:/opt/node-shm")
    if agent:
        binds += [f"{bind}:ro" for bind in agent_binds(launch)]
        # Mount point for the seal's read-only skill pages; without it a skill setup runs none.
        shared = launch.need("SHARED_HOST_DIR")
        make_dir(f"{shared}/skills")
        binds.append(f"{shared}/skills:/skills:ro")
        # A pool setup's live servers, read-only: the driver re-reads them each episode. Not the generated cache:
        # an agent is staged only its own kernel's translation.
        if pool := env.get("INFERENCE_POOL_DIR", ""):
            make_dir(f"{pool}/servers")
            binds.append(f"{pool}/servers:{pool}/servers:ro")
    elif role.startswith("judge") and (generated := env.get("GENERATED_CACHE_HOST", "")):
        # The judge calls emit_reference_source to grade, so it needs the generated cache.
        make_dir(generated)
        binds.append(f"{generated}:{launch.need('GENERATED_CACHE_MOUNT')}")
    return binds


def edf_file(name: str, search: str) -> pathlib.Path:
    """The first ``<name>.toml`` in the ``:``-joined ``search`` path (EDF_PATH)."""
    for directory in search.split(":"):
        candidate = pathlib.Path(directory) / f"{name}.toml"
        if directory and candidate.is_file():
            return candidate
    raise ContainerError(f"EDF '{name}.toml' not found in {search}")


def image_sha(edf: pathlib.Path) -> str:
    """The digest in ``<sqsh>.sha256`` beside the squashfs ``edf`` names, "" without one. It keys the judge store and
    the ML track's torch caches."""
    found = re.search(r'^image *= *"(.*)"', edf.read_text(), flags=re.MULTILINE)
    digest = pathlib.Path(f"{found[1]}.sha256") if found else None
    if digest is None or not digest.is_file():
        return ""
    return digest.read_text().split(" ", 1)[0].strip()


MOUNTS_OPEN = re.compile(r"\s*mounts\s*=\s*\[\s*")
MOUNTS_CLOSE = re.compile(r"\s*\]\s*")
WORKDIR = re.compile(r"\s*workdir\s*=")
WRITABLE = re.compile(r"\s*writable\s*=")
TABLE = re.compile(r"\s*\[")
NCCL_NET = re.compile(r"\s*NCCL_NET(_PLUGIN)?\s*=")
COMM_HOOK = re.compile(r"\s*com\.hooks\.(cxi|aws_ofi_nccl)\.enabled\s*=")
HOOKS_OFF = ('com.hooks.cxi.enabled = "false"', 'com.hooks.aws_ofi_nccl.enabled = "false"')


def rewrite_edf(text: str, block: Sequence[str], hooks_off: bool, read_only: bool) -> str:
    """``text`` (a registered EDF) with its multi-line mounts block replaced by ``block``, its workdir dropped (the
    block names one), ``writable = false`` for an agent, and the comm hooks switched off where no collective crosses
    nodes. A line edit: CE reads the dotted ``com.hooks.*`` keys unquoted, which a TOML writer would quote."""
    out: list[str] = []
    in_mounts = hooks_done = False
    section = ""
    for line in text.splitlines():
        if MOUNTS_OPEN.fullmatch(line):
            in_mounts = True
            out += block
            continue
        if in_mounts:
            in_mounts = not MOUNTS_CLOSE.fullmatch(line)
            continue
        if WORKDIR.match(line):
            continue
        if read_only and WRITABLE.match(line):
            out.append("writable = false")
            continue
        if TABLE.match(line):
            if hooks_off and section == "annotations":
                out += HOOKS_OFF
                hooks_done = True
            section = re.sub(r"[\[\]\s]", "", line)
        if hooks_off and (
            (section == "env" and NCCL_NET.match(line)) or (section == "annotations" and COMM_HOOK.match(line))
        ):
            continue
        out.append(line)
    if hooks_off and not hooks_done:
        if section != "annotations":
            out.append("[annotations]")
        out += HOOKS_OFF
    return "".join(f"{line}\n" for line in out)


def derived_edf(launch: Launch, name: str, role: str) -> pathlib.Path:
    """Write ``<RUN_DIR>/edf/<name>.<role>.toml``, a per-run copy of the registered EDF ``name`` for ``role``, and
    return it. Renamed atomically under a role path: concurrent role steps may read the same EDF, and a half-written
    TOML would run the payload on the bare host.

    The mount block is replaced for every role: registered EDFs mount whole filesystems that would expose benchmarks to
    the agent. Comm hooks (cxi/aws_ofi_nccl) serve cross-node collectives only, and a single-node process fails init
    with them, so single-node and replica inference and agents switch them off. Agent containers are read-only: a
    writable CE rootfs is fuse-overlayfs, and one command copying up a large tree stalls every lookup."""
    hooks_off = role == "agent-node"
    if role == "vllm-node":
        if launch.inference_nodes is None or launch.inference_mode is None:
            raise ContainerError("vllm-node needs the inference node count and mode")
        hooks_off = launch.inference_nodes == 1 or launch.inference_mode == "replicas"
    run_dir = launch.need("RUN_DIR")
    source = edf_file(name, launch.need("EDF_PATH"))
    shared, shared_mount = launch.need("SHARED_HOST_DIR"), launch.need("SHARED_MOUNT")
    edf = pathlib.Path(run_dir) / "edf" / f"{name}.{role}.toml"
    edf.parent.mkdir(parents=True, exist_ok=True)
    make_dir(shared)
    if generated := launch.env.get("GENERATED_CACHE_HOST", ""):
        make_dir(generated)
    mounts = [f"{shared}:{shared_mount}", *role_binds(launch, role)]
    # Node /tmp is the read-only agent's only writable scratch before the seal.
    if role.startswith("agent"):
        mounts.append("/tmp:/tmp")
    # mkdir before naming: a missing bind source stops the container.
    for path in role_mounts(launch, role):
        make_dir(path)
        mounts.append(f"{path}:{path}")
    block = ["mounts = [", *(f'    "{mount}",' for mount in mounts), "]", f'workdir = "{run_dir}"']
    text = rewrite_edf(source.read_text(), block, hooks_off, read_only=role.startswith("agent"))
    # Refuse without the mount: the judge would see no submitted file.
    if f"{shared}:{shared_mount}" not in text:
        raise ContainerError(f"EDF {source} has no multi-line 'mounts = [' block to add {shared_mount} to")
    fd, tmp = tempfile.mkstemp(prefix=f"{edf.name}.", suffix=".tmp", dir=edf.parent)
    with os.fdopen(fd, "w") as handle:
        handle.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, edf)
    return edf


#: A path mounted read-write at its own place, as an EDF's mounts block spells it.
OWN_PLACE = re.compile(r'"(/[^":]*):\1"')


def unmounted(text: str, binds: Sequence[str]) -> list[str]:
    """The ``binds`` no read-write mount of the EDF ``text`` holds yet, once each. A mount more than needed counts:
    pyxis refuses an EDF of about 20."""
    held = [pathlib.PurePosixPath(found[1]) for found in OWN_PLACE.finditer(text)]
    missing = []
    for bind in map(pathlib.PurePosixPath, binds):
        if not any(bind.is_relative_to(path) for path in held):
            held.append(bind)
            missing.append(str(bind))
    return missing


def edf_with_checkout(
    launch: Launch,
    edf: pathlib.Path,
    checkout: str,
    out: pathlib.Path,
    *,
    rank: bool = False,
    binds: Sequence[str] = (),
) -> None:
    """Write ``out``, a copy of the judge EDF ``edf`` whose ``/opt/hpcagent-bench`` mount names ``checkout`` (mounted at
    its own path too), with the site directory, the judge key (golden prep and grade-under derive the seeds from it, a
    ``rank`` gets none), the plugins, the launch hook, any missing HPCAGENT_BENCH_DATA_ROOTS and the ``binds`` outside
    all of these."""
    text = edf.read_text()
    package = re.compile(rf'^([ \t]*)"[^"\n]*:{JUDGE_PACKAGE_MOUNT}",?', flags=re.MULTILINE)
    if not re.search(rf'"[^"\n]*:{JUDGE_PACKAGE_MOUNT}"', text):
        raise ContainerError(f"{edf} mounts nothing at {JUDGE_PACKAGE_MOUNT} (install_edfs.sh renders one that does)")
    extra = [f"{bind}:ro" for bind in [*plugin_binds(launch), launch_hook_bind(checkout)]]
    for fs in launch.env.get("HPCAGENT_BENCH_DATA_ROOTS", "").split():
        if f'"{fs}/:{fs}/"' not in text:
            extra.append(f"{fs}/:{fs}/")
    secrets = [] if rank else secret_binds(launch)
    # Without a site directory the package reads its example site, which the checkout holds.
    sites = [site_bind(launch)] if launch.env.get(paths.EXPERIMENTS_ENV) else []
    lines = [f"{checkout}:{JUDGE_PACKAGE_MOUNT}", f"{checkout}:{checkout}", *sites, *secrets, *extra]
    mounted = "\n".join([text, *(f'"{line}"' for line in lines)])
    lines += [f"{path}:{path}" for path in unmounted(mounted, binds)]
    rendered = package.sub(lambda m: "\n".join(f'{m[1]}"{line}",' for line in lines), text)
    tmp = pathlib.Path(f"{out}.tmp")
    tmp.write_text(rendered)
    tmp.replace(out)


def backend_program(programs: Sequence[str], path: str | None) -> str:
    """The first of a row's ``programs`` on PATH, else the first."""
    return next((program for program in programs if shutil.which(program, path=path)), programs[0])


def check_gang(runtime: str) -> None:
    """Refuse an MPI gang (JUDGE_GANG_NODES) outside the Container Engine."""
    if runtime != "ce":
        raise ContainerError(
            f"JUDGE_GANG_NODES needs CONTAINER_RUNTIME=ce (MPI ranks need the CE fabric hooks; {runtime} has none)"
        )


def forwarded_names(launch: Launch, role: str) -> list[str]:
    """Names a podman/docker step forwards: ``--env NAME`` reads the srun task environment, so later changes and
    SLURM_PROCID arrive and values never reach argv or disk."""
    allowed = [ENV_SHARED]
    if role.startswith(("vllm", "inference")):
        allowed.append(ENV_INFERENCE)
    elif role.startswith("judge"):
        allowed.append(ENV_JUDGE)
    elif role.startswith(("agent", "tuner")):
        allowed.append(ENV_AGENT)
    pattern = re.compile("|".join(allowed))
    names = {name for name in [*launch.env, *launch.forward] if pattern.fullmatch(name)}
    if role.startswith(("judge", "agent", "tuner")):
        # Packet settings from a plugin's [judge_mcp] meta, read by both judge and agent MCP server.
        try:
            settings = agent_plugins.judge_mcp_settings(launch.env)
        except ValueError as exc:
            raise ContainerError(str(exc)) from exc
        names |= settings & set(launch.env)
    # The judge key is a file (secret_binds).
    return sorted((names | set(ALWAYS_FORWARDED)) - {judge_key.JUDGE_KEY_ENV})


def wrap(launch: Launch, role: str, ce_env: str, image: str, extra: Sequence[str] = ()) -> Wrap:
    """The container of one step of ``role``. Under ``ce``, ``ce_env`` is an EDF name (derived per role) or an
    absolute ``.toml`` path used as is. Under an exec row, ``image`` is a ``.sif`` path or image reference bound with
    the shared folder, the role's mounts and binds and the ``extra`` paths; an agent also gets the runtime's
    ``agent_hostfs`` flags and, under ``isolation.agent_rootfs: read-only``, a read-only rootfs with scratch mounts."""
    if launch.runtime == "ce":
        if not ce_env:
            raise ContainerError(f"no EDF for {role}")
        if ce_env.startswith("/") and ce_env.endswith(".toml"):
            return Wrap(srun_args=(f"--environment={ce_env}",))
        return Wrap(srun_args=(f"--environment={derived_edf(launch, ce_env, role)}",))
    try:
        rows = containers.read_table(launch.backends)
    except OSError as exc:
        raise ContainerError(f"no backend table at {launch.backends}: {exc}") from exc
    row = rows.get(launch.runtime, {})
    if row.get("kind") != "exec":
        known = "|".join(["ce", *(name for name, fields in rows.items() if fields.get("kind") == "exec")])
        raise ContainerError(f"unknown CONTAINER_RUNTIME '{launch.runtime}' ({known})")
    if not image:
        raise ContainerError(f"CONTAINER_RUNTIME={launch.runtime} needs an image for {role}")
    volumes = []
    if shared := launch.env.get("SHARED_HOST_DIR", ""):
        volumes.append(f"{shared}:{launch.need('SHARED_MOUNT')}")
    volumes += [f"{path}:{path}" for path in role_mounts(launch, role)]
    volumes += [f"{path}:{path}" for path in extra]
    volumes += role_binds(launch, role)
    env_names: list[str] = []
    if row.get("inherits_env") != "1":
        for name in forwarded_names(launch, role):
            env_names += [row["env"], name]
    verb = row["verb"].split()
    # Resource limits ride OCI run verbs; SIF has neither and ce sizes via the EDF.
    if row["family"] == "oci":
        verb += ["--memory", launch.memory] if launch.memory else []
        verb += ["--cpus", launch.cpus] if launch.cpus else []
    rootfs: list[str] = []
    # Only an agent step gets the rootfs flags (judge images write their install tree).
    if role.startswith("agent"):
        rootfs += row.get("agent_hostfs", "").split()
        if config.current().isolation.agent_rootfs == AgentRootfs.READ_ONLY:
            rootfs += [row["rootfs_ro"]] if row.get("rootfs_ro") else []
            # A runtime with a tmpfs flag gets per-container tmpfs, apptainer binds host dirs. The exec keeps exec;
            # nosuid,nodev matches the seal's tmpfs hardening.
            if tmpfs := row.get("tmpfs"):
                for path in ("/tmp", "/dev/shm"):
                    rootfs += [tmpfs, f"{path}:rw,nosuid,nodev,exec"]
            else:
                for path in ("/tmp", "/dev/shm"):
                    rootfs += [row["bind"], f"{path}:{path}"]
    binds = [word for volume in volumes for word in (row["bind"], volume)]
    program = backend_program(row.get("programs", launch.runtime).split() or [launch.runtime], launch.env.get("PATH"))
    return Wrap(prefix=(program, *verb, *env_names, *launch.gpu_flags, *rootfs, *binds, image))
