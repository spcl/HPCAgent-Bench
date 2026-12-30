# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a job stages for its role steps when it starts: ``AGENT_LAUNCH_DIR`` (:func:`stage_agent_launch`) and, under
``RUN_DIR/plan``:

- ``run.json``: the job's run file with what the launch computed over it (:func:`role_keys`) and the ``job`` block
  (:func:`job_facts`). The judge reads it, and the agent step reads a cut of it.
- ``inference.json``: the engine plan, with the three files the engine image runs by path. They are copies, so an edit
  of the checkout never reaches a running step, and the plan folder shows what ran.

The launcher's shell still computes the allocation, so both read its exported environment. A missing name is an error.
"""

import pathlib
import re
import shutil
import tempfile
from collections.abc import Mapping

from hpcagent_agent import run_config
from hpcagent_agent.driver import harnesses
from hpcagent_agent.job_facts import JobFacts

from hpcagent_bench import config, run_file
from hpcagent_bench.config_schema import Settings
from hpcagent_bench.launch import engine, slurm
from hpcagent_bench.launch.model import Role

__all__ = [
    "PLAN_DIRNAME",
    "StageError",
    "derive_role_run",
    "job_facts",
    "plan_roles",
    "role_entry",
    "role_keys",
    "stage_agent_launch",
    "stage_engine",
]

PLAN_DIRNAME = "plan"
#: What an engine image runs by path: it has no ``hpcagent_bench``.
ENGINE_FILES = ("inference_node.py", "plan_schema.py")
#: What every role's image runs by path.
MONITOR_FILE = "node_monitor.py"


class StageError(RuntimeError):
    """The launcher's environment lacks a fact a role step needs."""


def need(env: Mapping[str, str], name: str) -> str:
    if value := env.get(name, ""):
        return value
    raise StageError(f"{name} is unset: the launcher exports it before it plans the roles")


def names(text: str, separator: str = ",") -> tuple[str, ...]:
    return tuple(part for part in text.split(separator) if part)


def run_id(env: Mapping[str, str]) -> str:
    """The run's name inside its allocation: a fused run's own, else the job's."""
    return env.get("HPCAGENT_BENCH_RUN_ID") or need(env, "SLURM_JOB_ID")


def optional_path(env: Mapping[str, str], name: str) -> pathlib.Path | None:
    return pathlib.Path(env[name]) if env.get(name) else None


def job_facts(env: Mapping[str, str]) -> JobFacts:
    """The ``job`` block, from what the batch shell exported once it split the allocation."""
    inference = names(env.get("INFERENCE_NODELIST", ""))
    return JobFacts(
        run_id=run_id(env),
        run_uid=need(env, "HPCAGENT_BENCH_RUN_UID"),
        run_dir=pathlib.Path(need(env, "RUN_DIR")),
        repo=pathlib.Path(need(env, "HPCAGENT_BENCH_REPO")),
        snapshot_commit=env.get("HPCAGENT_BENCH_SNAPSHOT_COMMIT", ""),
        image_sha=env.get("HPCAGENT_BENCH_IMAGE_SHA", ""),
        inference_nodes=inference,
        agent_nodes=names(need(env, "AGENT_NODELIST")),
        judge_nodes=names(need(env, "JUDGE_NODELIST")),
        gangs=tuple(names(gang) for gang in names(env.get("JUDGE_GANGS", ""), ";")),
        inference_master=env.get("VLLM_MASTER_HOST") or None,
        base_url=env.get("VLLM_BASE_URL", ""),
        replica_urls=names(env.get("VLLM_REPLICA_URLS", "")),
        judge_urls=names(need(env, "HPCAGENT_BENCH_JUDGE_URLS")),
        shared_dir_host=pathlib.Path(need(env, "SHARED_HOST_DIR")),
        shared_dir_mount=pathlib.Path(need(env, "SHARED_MOUNT")),
        agent_launch_dir=pathlib.Path(need(env, "AGENT_LAUNCH_DIR")),
        staged_problems=optional_path(env, "PROBLEMS_FILE"),
        fused_setups_dir=optional_path(env, "HPCAGENT_BENCH_FUSED_SETUPS_DIR"),
        generated_cache_host=pathlib.Path(need(env, "GENERATED_CACHE_HOST")),
        generated_cache_mount=pathlib.Path(need(env, "GENERATED_CACHE_MOUNT")),
        grade_cpus=int(need(env, "GRADE_CPUS")),
        judge_slots=int(need(env, "JUDGE_SLOTS")),
    )


def device_slots(facts: JobFacts, gpus_per_node: int) -> dict[str, object]:
    """The judge's device-slot pool, whatever the setup's own ``judge.gpus_per_node`` says: overlapping pools put two
    grades on one device. A node without GPUs grades on CPU slots. A gang grades one submission at a
    time."""
    if facts.gangs:
        return {"judge.gpus_per_node": 1}
    if gpus_per_node < 1:
        return {"judge.gpus_per_node": 0, "judge.cpu_slots_per_node": facts.judge_slots}
    return {"judge.gpus_per_node": facts.judge_slots}


def role_keys(facts: JobFacts, env: Mapping[str, str]) -> dict[str, object]:
    """The config keys the launch resolved for this job, over the setup's own: a role reads the value in force."""
    return {
        "inference.source": need(env, "INFERENCE_SOURCE"),
        "inference.nodes": len(facts.inference_nodes),
        # A hosted service or another job's endpoint names its own.
        "inference.served_model": need(env, "VLLM_SERVED_MODEL"),
        "inference.service.proxies": int(env.get("INFERENCE_SERVICE_PROXIES") or 0),
        "agent.nodes": len(facts.agent_nodes),
        "judge.port": int(need(env, "JUDGE_PORT")),
        "judge.slots": facts.judge_slots,
        "judge.grade_cpus": facts.grade_cpus,
        **device_slots(facts, int(need(env, "GPUS_PER_NODE"))),
        # The background warm-up (harness/judge_warmup.py): the judges split the problems by rank.
        "service.warm_problems": str(facts.staged_problems or ""),
        "service.warm_shards": len(facts.judge_nodes),
        # A fused wave of several languages has none of its own and warms service.warm_language's.
        **({"service.warm_language": env["LANGUAGE"]} if env.get("LANGUAGE") else {}),
    }


def derive_role_run(base: pathlib.Path, out: pathlib.Path, facts: JobFacts, keys: Mapping[str, object]) -> pathlib.Path:
    """Freeze ``out``, the run file of the role steps: ``base`` with ``keys`` over it and ``facts`` as its ``job``
    block. Returns ``out``."""
    return run_file.derive_values(base, out, keys, facts)


def settings_of(run: pathlib.Path) -> Settings:
    return config.resolve(run, config.NO_SCOPE, config.OverrideState(0, ()))


def stage_files(folder: pathlib.Path, *files: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copyfile(pathlib.Path(__file__).with_name(name), folder / name)


def stage_engine(run: pathlib.Path, env: Mapping[str, str], auth_config: pathlib.Path | None = None) -> pathlib.Path:
    """Write the engine plan of run file ``run`` and the files that carry it out. Returns the plan."""
    folder = pathlib.Path(need(env, "RUN_DIR")) / PLAN_DIRNAME
    settings = settings_of(run)
    serving = engine.Serving(
        image=settings.images.edf.inference or env.get("INFERENCE_CE_ENV") or need(env, "INFERENCE_IMAGE"),
        nodes=names(need(env, "INFERENCE_NODELIST")),
        gpus_per_node=int(need(env, "GPUS_PER_NODE")),
        run_dir=folder.parent,
        run_id=run_id(env),
        hf_home=optional_path(env, "HF_HOME") or pathlib.Path(need(env, "FAST_SCRATCH")) / "hf",
        jit_cache_root=pathlib.Path(need(env, "JIT_CACHE_ROOT")),
        repo=pathlib.Path(need(env, "HPCAGENT_BENCH_REPO")),
        auth_config=auth_config,
    )
    plan = engine.step_plan(settings, serving)
    stage_files(folder, *ENGINE_FILES, MONITOR_FILE)
    path = folder / "inference.json"
    path.write_text(plan.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return path


def plan_roles(base: pathlib.Path, env: Mapping[str, str]) -> pathlib.Path:
    """Stage every role of a services job. Returns the run file its role steps read."""
    facts = job_facts(env)
    folder = facts.run_dir / PLAN_DIRNAME
    stage_files(folder, MONITOR_FILE)
    run = derive_role_run(base, folder / "run.json", facts, role_keys(facts, env))
    if settings_of(run).inference.source == "node":
        stage_engine(run, env)
    return run


def stage_agent_launch(run: pathlib.Path, env_file: pathlib.Path, problems: pathlib.Path | None) -> None:
    """Fill ``AGENT_LAUNCH_DIR`` with all an agent step reads of ``experiments/``, from the role run file ``run``: its
    problems file, its run file and, in a fused wave, every setup's files as ``launch/prepare.py`` left them. ``.env``
    is the record of the launch that ``owed`` reads.

    An LLM agent gets the config keys its side reads and no other. A tuner runs the benchmark's own code in the judge
    image, so it gets them all."""
    facts = run_config.job_facts(run)
    whole = settings_of(run).agent.harness == harnesses.TUNER
    launch = facts.agent_launch_dir
    launch.parent.mkdir(parents=True, exist_ok=True)
    # Renamed into place, so no reader sees half of it.
    staged = pathlib.Path(tempfile.mkdtemp(prefix=f"{launch.name}.", dir=launch.parent))
    config_line = re.compile(rf"(export\s+)?({'|'.join(map(config.env_name, config.FIELDS))})=")
    lines = [line for line in env_file.read_text(encoding="utf-8").splitlines() if not config_line.match(line)]
    if problems is not None:
        shutil.copyfile(problems, staged / problems.name)
        # Named again: the last assignment is the staged copy, the one path every role reads.
        lines += ["", f"PROBLEMS_FILE={launch / problems.name}"]
    (staged / ".env").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    if whole:
        shutil.copyfile(run, staged / "run.json")
    else:
        run_file.write_agent_run(run, staged / "run.json")
    if facts.fused_setups_dir is not None:
        setups = staged / "setups"
        setups.mkdir()
        for path in sorted(facts.fused_setups_dir.iterdir()):
            if path.name.endswith(".config.json") and not whole:
                run_file.write_agent_values(path, setups / path.name)
            elif path.name.endswith((".config.json", ".resolved", ".env", ".jsonl")):
                shutil.copyfile(path, setups / path.name)
    # The files only: a requeued job removes the folders.
    for path in staged.rglob("*"):
        if path.is_file():
            path.chmod(path.stat().st_mode & ~0o222)
    if launch.exists():
        shutil.rmtree(launch)
    staged.rename(launch)


def role_entry(role: Role, run_dir: pathlib.Path) -> list[str]:
    """What the step of ``role`` runs inside its container."""
    folder = run_dir / PLAN_DIRNAME
    return slurm.trampoline(
        {
            Role.INFERENCE: [str(folder / "inference_node.py"), str(folder / "inference.json")],
            Role.JUDGE: ["-m", "hpcagent_bench.launch.roles.judge"],
            Role.AGENT: ["-m", "hpcagent_agent.node"],
        }[role]
    )
