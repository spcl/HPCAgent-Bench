# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The preparation of one staged setup, on its own allocation, before anything is served::

    python -m hpcagent_bench.launch prepare <staged env> [--check-only]

It stages the agent material and fills the generated-source cache, each in a container step, refuses a CPF-as-source
setup whose cache lacks a verified form, and writes the pack's manifest. A refusal costs seconds here, the weights of
the endpoint many minutes. Nothing that ``/score`` or ``/submit`` measures is prepared.

The staged env is the pair of the run file ``HPCAGENT_BENCH_RUN`` names: launcher-computed names come from it, every
config key from the run file. A fused wave (``SETUPS_FILE``) is split into the pair each setup's own job would have,
and each is prepared by its own process.
"""

import dataclasses
import hashlib
import os
import pathlib
import subprocess
import sys
from collections.abc import Mapping, Sequence

import pydantic
from hpcagent_agent import run_config

from hpcagent_bench import config, paths, problem_file, run_file, run_layout
from hpcagent_bench.cache_files import write_atomic
from hpcagent_bench.cluster import fused_split
from hpcagent_bench.cluster.stage_signature import reference_language
from hpcagent_bench.config_schema import Settings
from hpcagent_bench.cpf import cache as cpf_cache
from hpcagent_bench.cpf import prerender
from hpcagent_bench.harness import agent
from hpcagent_bench.launch import container, procs, site, slurm, topology
from hpcagent_bench.results import assignments, setup_identity
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.support.ordered import OrderedSet

__all__ = [
    "PackManifest",
    "PrepareError",
    "Setup",
    "generated_sources",
    "main",
    "pack_key",
    "sourced",
    "split_fused",
]

#: The languages a device form serves, beside every offload setup (submit.sh's device rule).
DEVICE_SETUP_LANGUAGES = ("hip", "cuda", "triton", "triton-device")
#: The shell's own names, which sourcing a file must not hand on.
SHELL_OWN = ("_", "SHLVL", "PWD", "OLDPWD")


class PrepareError(RuntimeError):
    """The setup cannot run: status 2, or 3 when its CPF cache lacks a form."""

    def __init__(self, message: str, status: int = 2) -> None:
        super().__init__(message)
        self.status = status


class PackManifest(pydantic.BaseModel):
    """``manifest.json`` of a pack: the setup it was prepared for."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    setup: str
    problems: str
    language: str
    kernels: int
    cpf_dir: str | None


def heading(text: str) -> None:
    print(f"\n===== prepare: {text} =====", flush=True)


def sourced(env_file: pathlib.Path, environ: Mapping[str, str]) -> dict[str, str]:
    """``environ`` with the assignments of ``env_file`` over it. The staged format is a bash file (quotes, ``${VAR}``
    and ``${VAR:?}``), so bash reads it."""
    script = 'set -a; . "$1" >&2 || exit; exec /usr/bin/env -0'
    done = subprocess.run(
        ["bash", "-c", script, "source", str(env_file)], env=dict(environ), stdout=subprocess.PIPE, check=False
    )
    if done.returncode:
        raise PrepareError(f"cannot source {env_file} (bash exited {done.returncode})")
    read = dict(entry.split("=", 1) for entry in os.fsdecode(done.stdout).split("\0") if entry)
    return {name: value for name, value in read.items() if name not in SHELL_OWN} | {
        name: environ[name] for name in SHELL_OWN if name in environ
    }


def without_config_names(environ: Mapping[str, str]) -> dict[str, str]:
    """``environ`` without the names of config keys: a process reads those from its run file alone."""
    names = OrderedSet(config.env_name(dotted) for dotted in config.FIELDS)
    return {name: value for name, value in environ.items() if name not in names}


@dataclasses.dataclass(frozen=True, slots=True)
class Setup:
    """One setup to prepare: its staged names, run file and what its steps inherit."""

    name: str
    problems: pathlib.Path
    language: str
    env: Mapping[str, str]
    run: pathlib.Path
    settings: Settings
    repo: pathlib.Path

    @property
    def target(self) -> cpf_cache.Target:
        gpu = self.env.get("HPCAGENT_BENCH_OFFLOAD") or self.language in DEVICE_SETUP_LANGUAGES
        return cpf_cache.Target.GPU if gpu else cpf_cache.Target.CPU

    @property
    def generated_cache(self) -> pathlib.Path:
        """Where the emitted reference sources go. An entry is keyed by the content of what it was emitted from."""
        return pathlib.Path(self.env.get("GENERATED_CACHE_HOST") or self.repo / ".cache" / "generated")

    @property
    def knowledge(self) -> tuple[pathlib.Path, ...]:
        """The knowledge base folders the setup stages. A container does not start on a missing one."""
        bases = tuple(pathlib.Path(base) for base in self.env.get("KNOWLEDGE", "").split(":") if base)
        if absent := [str(base) for base in bases if not base.is_dir()]:
            raise PrepareError(f"KNOWLEDGE names no folder at {', '.join(absent)}")
        return bases


def beside_site(name: str, environ: Mapping[str, str]) -> pathlib.Path:
    """``name``, which submit writes relative to the site directory."""
    return pathlib.Path(environ[paths.EXPERIMENTS_ENV]) / name


def staged_name(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "")
    if not value:
        raise PrepareError(f"the staged env must set {name}")
    return value


def read_setup(env_file: pathlib.Path) -> Setup:
    run = config.run_path()
    if run is None:
        raise PrepareError(f"no run file ({config.RUN_ENV})")
    repo = paths.repo_root()
    base = {**os.environ, **site.site_defaults(os.environ).exported, "HPCAGENT_BENCH_REPO": str(repo)}
    path = beside_site(str(env_file), base)
    if not path.is_file():
        raise PrepareError(f"no such env file: {path}")
    env = without_config_names(sourced(path, base))
    problems = beside_site(staged_name(env, "PROBLEMS_FILE"), env)
    if not problems.is_file() or not problems.stat().st_size:
        raise PrepareError(
            f"{problems} is missing or empty: submit the experiment again. No tag is guessed here, since a manifest "
            "would not show it"
        )
    return Setup(
        name=staged_name(env, "SETUP"),
        problems=problems,
        # A fused wave of several languages states none: each setup of it is read again with its own.
        language=env.get("LANGUAGE", "") if env.get("SETUPS_FILE") else staged_name(env, "LANGUAGE"),
        env=env,
        run=run,
        settings=config.current(),
        repo=repo,
    )


def split_fused(setup: Setup, env_file: pathlib.Path, setups_file: pathlib.Path) -> list[pathlib.Path]:
    """Split a fused wave under ``RUN_DIR/setups``: per setup its env and problems, the overlay the judge and the
    agent driver apply per worker (``.resolved``), the config keys it sets and its run file. The split env files."""
    if not setups_file.is_file() or not setups_file.stat().st_size:
        raise PrepareError(f"no setups file at {setups_file}")
    folder = pathlib.Path(staged_name(setup.env, "RUN_DIR")) / "setups"
    fused_split.split(env_file, setup.problems, setups_file, folder)
    # An overlay may name a key of the job's configuration (${HPCAGENT_BENCH_CPF_CACHE}).
    tree = run_file.resolved_tree(setup.run)
    keys = {config.env_name(key): run_config.shell_text(run_config.key_value(tree, key)) for key in config.FIELDS}
    split = sorted(folder.glob("*.env"))
    for path in split:
        owned = path.with_suffix(".keys").read_text(encoding="utf-8").split()
        unset = path.with_suffix(".unset").read_text(encoding="utf-8").split()
        # A value of the job must not stand in for a key the setup owns.
        base = {name: value for name, value in {**setup.env, **keys}.items() if name not in (*owned, *unset)}
        values = sourced(path, base)
        if broken := [name for name in owned if "\n" in values.get(name, "")]:
            raise PrepareError(f"setup {path.stem}: {broken[0]} resolves to several lines")
        resolved = path.with_suffix(".resolved")
        lines = [*(f"{name}={values.get(name, '')}" for name in owned), *(f"-{name}" for name in unset)]
        resolved.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        run_file.write_values(resolved, path.with_suffix(".config.json"))
        run_file.freeze(resolved, path.with_suffix(".run.json"), setup.run)
    return split


def prepare_fused(setup: Setup, env_file: pathlib.Path, check_only: bool) -> int:
    """Prepare every setup of a fused wave as its own job would be, its material under ``<shared>/setups/<setup>``."""
    split = split_fused(setup, env_file, beside_site(setup.env["SETUPS_FILE"], setup.env))
    shared = setup.env.get("SHARED_HOST_DIR", "")
    for path in split:
        heading(f"fused setup {path.stem}")
        dropped = ("SETUPS_FILE", *path.with_suffix(".unset").read_text(encoding="utf-8").split())
        env = {name: value for name, value in setup.env.items() if name not in dropped}
        env[config.RUN_ENV] = str(path.with_suffix(".run.json"))
        if shared:
            env["SHARED_HOST_DIR"] = f"{shared}/setups/{path.stem}"
        argv = [sys.executable, "-m", "hpcagent_bench.launch", "prepare", str(path)]
        status = subprocess.run([*argv, *(["--check-only"] if check_only else [])], env=env, check=False).returncode
        if status:
            return procs.exit_status(status)
    print(f"\n===== prepared fused wave: {setup.name} ({len(split)} setups) =====", flush=True)
    return 0


def step_edf(setup: Setup, launch: container.Launch) -> str:
    """The EDF file of the steps: a copy of the setup's judge EDF, since every step imports hpcagent_bench, that mounts
    this checkout and every folder a step reads or writes. An absolute path: pyxis resolves a bare name against the
    step's own HOME."""
    env = setup.env
    registered = container.edf_file(staged_name(env, "JUDGE_CE_ENV"), env.get("EDF_PATH", ""))
    written = [str(setup.generated_cache), *(env[name] for name in ("RUN_DIR", "SHARED_HOST_DIR") if env.get(name))]
    for path in written:
        pathlib.Path(path).mkdir(parents=True, exist_ok=True)
    # The shortest first: it holds the folders below it.
    binds = sorted([*written, str(setup.problems.parent), *map(str, setup.knowledge)], key=len)
    folder = pathlib.Path(env.get("RUN_DIR") or paths.scratch_dir()) / "edf"
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / f"prepare-{env.get('SLURM_JOB_ID') or os.getpid()}.toml"
    container.edf_with_checkout(launch, registered, str(setup.repo), copy, binds=binds)
    return str(copy)


class ContainerSteps:
    """Runs a setup's container steps, one node each, through the runtime its staged env names."""

    __slots__ = ("edf", "launch", "setup")

    def __init__(self, setup: Setup) -> None:
        env = dict(setup.env)
        # The plugins at their container paths: the image's launch hook reads the name before Python starts.
        if plugins := container.plugin_dirs(container.Launch(runtime="", env=env)):
            env["HPCAGENT_BENCH_PLUGIN_DIRS"] = plugins
        self.setup = setup
        self.launch = container.Launch(
            runtime=env.get("CONTAINER_RUNTIME") or "ce",
            env=env,
            gpu_flags=tuple(env.get("CONTAINER_GPU_FLAGS", "").split()),
            mounts=tuple(env.get("CONTAINER_MOUNTS", "").split()),
            memory=env.get("HPCAGENT_BENCH_CONTAINER_MEMORY", ""),
            cpus=env.get("HPCAGENT_BENCH_CONTAINER_CPUS", ""),
        )
        self.edf = step_edf(setup, self.launch) if self.launch.runtime == "ce" else ""

    def run(self, entry: Sequence[str], run: pathlib.Path, binds: Sequence[pathlib.Path]) -> None:
        """One step of ``python <entry>`` under run file ``run``. A failing step ends the preparation."""
        env = self.launch.env
        nodes: tuple[str, ...] = ()
        if env.get("HPCAGENT_BENCH_RUN_ID"):
            # A run of a fused allocation prepares on its own first node.
            nodes = (slurm.hostnames(staged_name(env, "SLURM_JOB_NODELIST"))[0],)
        on_node = env.get("SLURM_CPUS_ON_NODE", "")
        step = slurm.SrunStep(
            nodes=1,
            ntasks=1,
            nodelist=nodes,
            time=self.setup.settings.cluster.ce_step_time,
            mem="0",
            cpus_per_task=topology.domain_step_cores(topology.read(), int(on_node) if on_node else None),
            hint="nomultithread",
            partition=env.get("SLURM_JOB_PARTITION") or env.get("SBATCH_PARTITION") or None,
        )
        image = env.get("BENCH_IMAGE", "")
        wrap = container.wrap(self.launch, "prepare", self.edf, image, [str(bind) for bind in binds])
        command = ["env", f"{config.RUN_ENV}={run}", *slurm.trampoline(entry)]
        done = subprocess.run(slurm.step_command(step, wrap.srun_args, wrap.prefix, command), env=env, check=False)
        if done.returncode:
            status = procs.exit_status(done.returncode)
            raise PrepareError(f"the step {' '.join(entry[:3])} exited {status}", status)


def stage_material(setup: Setup, steps: ContainerSteps, shared: str) -> None:
    """The agent's whole world, staged in the image that grades it."""
    env = setup.env
    options = ["--language", setup.language, "--target", setup.target.text]
    if env.get("REPO_LAYOUT") == "1":
        options += ["--repo-layout", env.get("REPO_LAYOUT_LANGUAGE") or "c"]
    if setup.knowledge:
        options += ["--knowledge", ":".join(map(str, setup.knowledge))]
    entry = ["-m", "hpcagent_bench.launch.materialize", str(setup.repo), shared, str(setup.problems), *options]
    steps.run(entry, setup.run, [setup.problems.parent, *setup.knowledge])


def fill_generated_cache(setup: Setup, steps: ContainerSteps) -> None:
    """Emit the reference sources once, so no judge rank and no agent emits them again."""
    cache = setup.generated_cache
    out = setup.repo / ".cache" / "run" / f"generated-{setup.env.get('SLURM_JOB_ID') or 'local'}-{os.getpid()}.json"
    run = run_file.derive(setup.run, out, [f"references.generated_cache_dir={cache}"])
    entry = ["-m", "hpcagent_bench.launch", "generated-sources", str(setup.problems), setup.language]
    try:
        steps.run(entry, run, [cache, setup.problems.parent])
    finally:
        run.unlink()


def generated_sources(problems: pathlib.Path, language: str) -> int:
    """The container step of :func:`fill_generated_cache`. A kernel without a lowering is not fatal: it has no repo
    task."""
    hit = miss = failed = 0
    # A GPU or python-delivered setup starts from the C reference.
    reference = reference_language(language)
    root = agent.generated_cache_root()
    if root is None:
        configured = config.current().references.generated_cache_dir
        print(f"generated-sources: no folder at references.generated_cache_dir {configured!r}", file=sys.stderr)
        return 2
    for kernel in OrderedSet(sorted(problem.kernel for problem in problem_file.read_lines(problems))):
        try:
            spec = BenchSpec.load(kernel)
            source = paths.BENCHMARKS / spec.relative_path / f"{spec.module_name}_numpy.py"
            info = agent.emitted_bench_info(spec)
            existed = (root / agent.generated_cache_key(kernel, reference, source, info)).is_file()
            agent.emit_reference_source(kernel, reference)
        except Exception as exc:  # noqa: BLE001 -- whatever an emitter raises, the other kernels still fill
            failed += 1
            print(f"  no {reference.text} lowering for {kernel}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        hit, miss = (hit + 1, miss) if existed else (hit, miss + 1)
    print(f"  {hit} cached, {miss} emitted, {failed} unavailable")
    return 0


def check_forms(setup: Setup, problems: Sequence[problem_file.ProblemLine]) -> None:
    """Refuse a CPF-as-source setup whose cache cannot serve a verified form of every kernel: the form is the agent's
    starting source, which nothing can render on demand. Under ``cpf.verified_only`` such a kernel starts from the
    reference. The CPF tool needs no check: the judge renders a missing form on its first request."""
    cpf = setup.settings.cpf
    if setup.language not in cpf_cache.DIALECT:
        raise PrepareError(f"{cpf.dropin_dir} holds no form in {setup.language}", 3)
    absent = prerender.missing(
        pathlib.Path(cpf.dropin_dir),
        [problem.kernel for problem in problems],
        setup.language,
        "",
        setup.target,
        cpf.hints,
        verified=True,
        form=cpf.form,
    )
    listed = "\n".join(f"    {line}" for line in absent)
    if not absent:
        print(f"  CPF-as-source forms verified for all {len(problems)} kernels ({setup.language})")
    elif cpf.verified_only:
        print(
            f"  CPF-as-source: {len(absent)} of {len(problems)} kernels have no verified form and start from the "
            f"reference ({setup.language}):\n{listed}"
        )
    else:
        raise PrepareError(
            f"this setup's CPF cache {cpf.dropin_dir} cannot serve every kernel's CPF-as-source form verified.\n"
            "  Prepare them first: hpcagent-bench job submit hpcagent_bench/cluster/prepare.sbatch "
            f"--problems {setup.problems} --language {setup.language} --steps cpf\n{listed}",
            3,
        )


def pack_key(setup: Setup) -> str:
    """Names the pack by what was prepared, never by the job. The problems by content: a frozen-tree job reads them
    through its own copy's path."""
    problems = hashlib.sha256(setup.problems.read_bytes()).hexdigest()
    cpf = setup.settings.cpf
    served = setup.settings.service.canonical_parallel_form_dir
    parts = (problems, setup.language, served, setup.target.text, cpf.hints.text, cpf.form.text)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def write_manifest(setup: Setup, kernels: int) -> pathlib.Path:
    root = pathlib.Path(setup.env.get("PACK_ROOT") or setup.repo / ".cache" / "packs")
    path = root / f"{setup.language}-{pack_key(setup)}" / "manifest.json"
    manifest = PackManifest(
        setup=setup.name,
        problems=str(setup.problems),
        language=setup.language,
        kernels=kernels,
        cpf_dir=setup.settings.service.canonical_parallel_form_dir or None,
    )
    write_atomic(path, f"{manifest.model_dump_json(indent=2)}\n".encode())
    return path


def hold_to_plan(setup: Setup, env_file: pathlib.Path, problems: Sequence[problem_file.ProblemLine]) -> None:
    """Refuse a job of a study that is not what its assignment plan froze, before anything is prepared, then write the
    plan into the run directory."""
    named = setup.settings.record.assignments
    if not named:
        return
    heading(f"assignment plan ({named})")
    plan = assignments.load_plan(pathlib.Path(named))
    settings = setup_identity.of_run(setup.run, env_file, setup.env, setup.repo)
    assignments.check_job(plan, setup.name, settings, problems)
    if run_dir := setup.env.get("RUN_DIR"):
        persisted = assignments.persist(pathlib.Path(run_dir) / run_layout.ASSIGNMENTS_DB_NAME, plan)
        print(f"  {setup.name} as planned, {persisted.written + persisted.unchanged} assignments in {persisted.db}")


def prepare(setup: Setup, env_file: pathlib.Path, check_only: bool) -> None:
    problems = problem_file.read_lines(setup.problems)
    hold_to_plan(setup, env_file, problems)
    heading(f"problems ({setup.problems})")
    print(f"  {len(problems)} kernels")
    steps = ContainerSteps(setup)
    if shared := setup.env.get("SHARED_HOST_DIR", ""):
        heading(f"agent material -> {shared}")
        if not check_only:
            stage_material(setup, steps, shared)
    else:
        heading("agent material: no SHARED_HOST_DIR (run_cluster.sh sets it; skipping)")
    heading(f"generated sources -> {setup.generated_cache}")
    setup.generated_cache.mkdir(parents=True, exist_ok=True)
    if not check_only:
        fill_generated_cache(setup, steps)
    if served := setup.settings.service.canonical_parallel_form_dir:
        heading(f"canonical parallel form tool -> {served} (the judge renders a missing form on its first request)")
    else:
        heading("canonical parallel form: not enabled (control setup)")
    if dropin := setup.settings.cpf.dropin_dir:
        heading(f"canonical parallel form drop-in -> {dropin}")
        check_forms(setup, problems)
    heading("manifest")
    print(f"  {write_manifest(setup, len(problems))}: {len(problems)} kernels")
    print(f"\n===== prepared: {setup.name} =====", flush=True)


def main(env_file: pathlib.Path, check_only: bool = False) -> int:
    try:
        setup = read_setup(env_file)
        staged = beside_site(str(env_file), setup.env)
        if setup.env.get("SETUPS_FILE"):
            return prepare_fused(setup, staged, check_only)
        prepare(setup, staged, check_only)
    except PrepareError as exc:
        print(f"FATAL: prepare: {exc}", file=sys.stderr)
        return exc.status
    except (container.ContainerError, slurm.SlurmError, run_file.ExperimentFileError, ValueError) as exc:
        print(f"FATAL: prepare: {exc}", file=sys.stderr)
        return 2
    return 0
