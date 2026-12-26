# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch/stage.py: the run file and plan a job's role steps read, from what the batch shell exported."""

import json
import pathlib
import subprocess

import pytest
from hpcagent_agent import run_config as agent_run_config

from hpcagent_bench import config, run_file
from hpcagent_bench.launch import __main__ as launch_cli
from hpcagent_bench.launch import plan_schema, stage
from hpcagent_bench.launch.model import Role


def job_env(tmp_path: pathlib.Path, **changed: str) -> dict[str, str]:
    """What the batch shell of a three-node job exports before it plans the roles."""
    return {
        "SLURM_JOB_ID": "77",
        "HPCAGENT_BENCH_RUN_UID": "uid-1",
        "RUN_DIR": str(tmp_path / "runs" / "77"),
        "HPCAGENT_BENCH_REPO": "/repo",
        "INFERENCE_SOURCE": "node",
        "INFERENCE_CE_ENV": "engine-mi300",
        "INFERENCE_NODELIST": "n0",
        "AGENT_NODELIST": "n1",
        "JUDGE_NODELIST": "n2",
        "VLLM_MASTER_HOST": "n0",
        "VLLM_BASE_URL": "http://n0:8000/v1",
        "VLLM_REPLICA_URLS": "http://n0:8000/v1",
        "VLLM_SERVED_MODEL": "served",
        "HPCAGENT_BENCH_JUDGE_URLS": "http://n2:8800",
        "JUDGE_PORT": "8800",
        "JUDGE_SLOTS": "4",
        "GRADE_CPUS": "24",
        "GPUS_PER_NODE": "4",
        "SHARED_HOST_DIR": str(tmp_path / "shared"),
        "SHARED_MOUNT": "/shared",
        "AGENT_LAUNCH_DIR": str(tmp_path / "launch"),
        "PROBLEMS_FILE": str(tmp_path / "launch" / "p.jsonl"),
        "GENERATED_CACHE_HOST": "/gen",
        "GENERATED_CACHE_MOUNT": "/opt/generated",
        "FAST_SCRATCH": str(tmp_path / "fast"),
        "JIT_CACHE_ROOT": str(tmp_path / "jit"),
        **changed,
    }


def planned(tmp_path: pathlib.Path, env: dict[str, str], *keys: str) -> pathlib.Path:
    base = run_file.derive(None, tmp_path / "run.json", ["inference.model=org/model", *keys])
    return stage.plan_roles(base, env)


def values(run: pathlib.Path, *dotted: str) -> list[object]:
    tree = agent_run_config.config_tree(run)
    return [agent_run_config.key_value(tree, key) for key in dotted]


def test_the_role_run_file_holds_the_jobs_facts_over_the_setups_keys(tmp_path: pathlib.Path) -> None:
    run = planned(tmp_path, job_env(tmp_path), "judge.port=9999", "record.study=mine")
    assert run == tmp_path / "runs" / "77" / "plan" / "run.json"
    facts = agent_run_config.job_facts(run)
    assert (facts.run_id, facts.inference_nodes, facts.judge_urls) == ("77", ("n0",), ("http://n2:8800",))
    assert (facts.gangs, facts.fused_setups_dir) == ((), None)
    assert values(run, "judge.port", "inference.served_model", "record.study") == [8800, "served", "mine"]
    assert values(run, "service.warm_problems") == [str(tmp_path / "launch" / "p.jsonl")]


def test_a_served_setup_gets_its_engine_plan_and_the_files_its_image_runs(tmp_path: pathlib.Path) -> None:
    """The engine image mounts the run directory, not the checkout."""
    folder = planned(tmp_path, job_env(tmp_path, HPCAGENT_BENCH_RUN_ID="77k3")).parent
    assert {path.name for path in folder.iterdir()} == {
        "run.json",
        "inference.json",
        *stage.ENGINE_FILES,
        stage.MONITOR_FILE,
    }
    plan = plan_schema.load(folder / "inference.json")
    assert (plan.run_id, plan.model_repo, len(plan.ranks)) == ("77k3", "org/model", 1)
    assert plan.hf_home == tmp_path / "fast" / "hf"


def test_a_setup_without_a_server_of_its_own_plans_no_engine(tmp_path: pathlib.Path) -> None:
    env = job_env(tmp_path, INFERENCE_SOURCE="none", INFERENCE_NODELIST="", VLLM_MASTER_HOST="", VLLM_BASE_URL="")
    folder = planned(tmp_path, env).parent
    assert {path.name for path in folder.iterdir()} == {"run.json", stage.MONITOR_FILE}


@pytest.mark.parametrize(
    ("changed", "gpus", "cpu_slots"),
    [
        pytest.param({}, 4, None, id="one-per-slot"),
        pytest.param({"GPUS_PER_NODE": "0"}, 0, 4, id="node-without-gpus"),
        # The node's GPUs are the engine's, and one CPU slot gives a grade every core of the step's mask.
        pytest.param({"COLOCATE": "1", "JUDGE_SLOTS": "1"}, 0, 1, id="colocated"),
        pytest.param(
            {"JUDGE_GANGS": "n2,n3;n4,n5", "JUDGE_NODELIST": "n2,n4", "JUDGE_SLOTS": "1"}, 1, None, id="gangs"
        ),
    ],
)
def test_the_judges_slot_pool_is_the_nodes_whatever_the_setup_says(
    tmp_path: pathlib.Path, changed: dict[str, str], gpus: int, cpu_slots: int | None
) -> None:
    """Overlapping pools put two grades on one device."""
    run = planned(tmp_path, job_env(tmp_path, **changed), "judge.gpus_per_node=7")
    assert values(run, "judge.gpus_per_node", "judge.cpu_slots_per_node") == [gpus, cpu_slots]


def test_an_agent_step_gets_the_facts_and_its_workers_do_not(tmp_path: pathlib.Path) -> None:
    """The facts name the judges and host paths, which a worker must not read."""
    run = planned(tmp_path, job_env(tmp_path))
    agent = run_file.write_agent_run(run, tmp_path / "launch" / "run.json")
    assert agent_run_config.job_facts(agent) == agent_run_config.job_facts(run)
    worker = agent_run_config.derive(agent, tmp_path / "worker.json", {"agent.claude.model": "served"})
    assert "n2" not in worker.read_text()
    with pytest.raises(agent_run_config.RunFileError, match="no job block"):
        agent_run_config.job_facts(worker)


def test_a_missing_fact_is_named(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = job_env(tmp_path)
    del env["JUDGE_NODELIST"]
    with pytest.raises(stage.StageError, match="JUDGE_NODELIST is unset"):
        planned(tmp_path, env)


def test_the_cli_plans_a_serving_job_from_its_nodes_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve-only has no judge or agent, and its key goes in by SGLang's config."""
    env = job_env(tmp_path)
    for name in (
        "RUN_DIR",
        "INFERENCE_CE_ENV",
        "INFERENCE_NODELIST",
        "GPUS_PER_NODE",
        "FAST_SCRATCH",
        "JIT_CACHE_ROOT",
        "SLURM_JOB_ID",
    ):
        monkeypatch.setenv(name, env[name])
    monkeypatch.setenv("HPCAGENT_BENCH_REPO", "/repo")
    for name in ("HF_HOME", "HPCAGENT_BENCH_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    base = run_file.derive(None, tmp_path / "run.json", ["inference.model=org/model", "inference.engine=sglang"])
    assert launch_cli.main(["plan-roles", "--run", str(base), "--engine-only", "--auth-config", "/k.yaml"]) == 0
    argv = plan_schema.load(pathlib.Path(env["RUN_DIR"]) / "plan" / "inference.json").ranks[0].argv
    assert argv[argv.index("--config") + 1] == "/k.yaml"


@pytest.mark.parametrize("role", list(Role))
def test_a_role_starts_under_the_interpreter_its_container_names(role: Role, tmp_path: pathlib.Path) -> None:
    entry = stage.role_entry(role, tmp_path)
    python = {"PATH": "/usr/bin:/bin", "HPCAGENT_BENCH_IMAGE_PYTHON": "/bin/echo"}
    started = subprocess.run(entry, env=python, capture_output=True, text=True, check=True).stdout.split()
    assert (
        started
        == {
            Role.INFERENCE: [f"{tmp_path}/plan/inference_node.py", f"{tmp_path}/plan/inference.json"],
            Role.JUDGE: ["-m", "hpcagent_bench.launch.roles.judge"],
            Role.AGENT: ["-m", "hpcagent_agent.node"],
        }[role]
    )
    outside = subprocess.run(entry, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=False)
    assert outside.returncode != 0
    assert "step outside its container" in outside.stderr


def test_a_run_file_without_facts_names_none(tmp_path: pathlib.Path) -> None:
    run = run_file.derive(None, tmp_path / "run.json", [])
    assert set(json.loads(run.read_text())) == {"config"}
    assert config.resolve(run, config.NO_SCOPE, config.OverrideState(0, ())) is not None
