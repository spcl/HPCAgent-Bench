# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The launcher's run files (hpcagent_bench.run_file freeze, derive and shell): the one channel a job, a step and a
fused setup get their configuration through."""

import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import threading

import pytest
from hpcagent_agent import run_config as agent_run_config
from hpcagent_agent.driver import agent_driver, driver_records

from hpcagent_bench import config, fused, paths, run_file
from hpcagent_bench.cluster import env_spec, fused_split
from tests.conftest import write_run_file
from tests.problem_facts import problem


def frozen(path: pathlib.Path) -> dict[str, object]:
    """The dotted keys run file ``path`` resolves to."""
    return dict(config.run_leaves(config.run_config(path)))


def test_freeze_sets_the_named_keys_resets_a_cleared_one_and_ignores_other_lines(tmp_path: pathlib.Path) -> None:
    base = write_run_file({"limits.cores": 8, "record.model": "job-model"})
    resolved = tmp_path / "resolved"
    resolved.write_text(
        "HPCAGENT_BENCH_RECORD_SETUP=first\nHPCAGENT_BENCH_RECORD_SETUP=second\n-HPCAGENT_BENCH_LIMITS_CORES\n"
        "SETUP=not-a-key\nHPCAGENT_BENCH_GRADING_PRECISION_OVERRIDE_KERNELS=gemm,syrk\n",
        encoding="utf-8",
    )
    out = run_file.freeze(resolved, tmp_path / "run.json", base)
    values = frozen(out)
    assert values["record.setup"] == "second"
    assert values["limits.cores"] is None
    assert values["record.model"] == "job-model"
    assert values["grading.precision_override_kernels"] == ["gemm", "syrk"]
    assert not os.access(out, os.W_OK)


def test_freeze_writes_a_coded_value_as_its_text(tmp_path: pathlib.Path) -> None:
    """A coded key (``requests.grid``, ``requests.allow``) freezes to the text it was set with.

    Reproducer (dry-run compile of the gh200 example, 2026-12-16): the freeze raised "Object of type GridChooser is
    not JSON serializable" on a setup env that named ``requests.grid``."""
    resolved = tmp_path / "resolved"
    resolved.write_text(
        "HPCAGENT_BENCH_REQUESTS_GRID=task\nHPCAGENT_BENCH_REQUESTS_ALLOW=load,layout\n", encoding="utf-8"
    )
    values = frozen(run_file.freeze(resolved, tmp_path / "run.json"))
    assert (values["requests.grid"], values["requests.allow"]) == ("task", ["load", "layout"])


def test_freeze_replaces_a_requeued_steps_file(tmp_path: pathlib.Path) -> None:
    resolved = tmp_path / "resolved"
    resolved.write_text("HPCAGENT_BENCH_RECORD_SETUP=one\n", encoding="utf-8")
    out = run_file.freeze(resolved, tmp_path / "run.json")
    resolved.write_text("HPCAGENT_BENCH_RECORD_SETUP=two\n", encoding="utf-8")
    assert frozen(run_file.freeze(resolved, out))["record.setup"] == "two"


def test_freeze_refuses_an_invalid_value_naming_the_key(tmp_path: pathlib.Path) -> None:
    resolved = tmp_path / "resolved"
    resolved.write_text("HPCAGENT_BENCH_LIMITS_CORES=-3\n", encoding="utf-8")
    with pytest.raises(run_file.ExperimentFileError, match="HPCAGENT_BENCH_LIMITS_CORES"):
        run_file.freeze(resolved, tmp_path / "run.json")


def test_derive_sets_json_or_text_over_its_base_and_refuses_an_unknown_key(tmp_path: pathlib.Path) -> None:
    base = write_run_file({"record.model": "kept"})
    out = run_file.derive(base, tmp_path / "run.json", ["limits.cores=4", "record.setup=s1"])
    values = frozen(out)
    assert (values["limits.cores"], values["record.setup"], values["record.model"]) == (4, "s1", "kept")
    with pytest.raises(KeyError):
        run_file.derive(base, tmp_path / "bad.json", ["record.no_such_key=1"])


def test_the_agent_side_derive_sets_only_an_existing_key(tmp_path: pathlib.Path) -> None:
    base = write_run_file({})
    out = agent_run_config.derive(base, tmp_path / "agent.json", {"agent.effort": "high"})
    assert agent_run_config.value("agent.effort", "", {agent_run_config.RUN_ENV: str(out)}) == "high"
    assert not os.access(out, os.W_OK)
    with pytest.raises(agent_run_config.RunFileError, match="agent.no_such_key"):
        agent_run_config.derive(base, tmp_path / "bad.json", {"agent.no_such_key": "x"})


# Reproducer: two agents of a fused setup started at once, one read-only temporary name for both threads: rehearsal job
# 825312 lost every second agent of a setup without a word
def test_agents_that_derive_one_setups_run_file_at_once_all_get_it(tmp_path: pathlib.Path) -> None:
    base = write_run_file({})
    out = tmp_path / "setups" / "setup.run.json"
    agents = 16
    together = threading.Barrier(agents)

    def derive() -> pathlib.Path:
        together.wait()
        return agent_run_config.derive(base, out, {"agent.effort": "high"})

    with concurrent.futures.ThreadPoolExecutor(max_workers=agents) as pool:
        written = [future.result() for future in [pool.submit(derive) for unused in range(agents)]]

    assert written == [out] * agents
    assert [path.name for path in out.parent.iterdir()] == [out.name]
    assert agent_run_config.value("agent.effort", "", {agent_run_config.RUN_ENV: str(out)}) == "high"


def test_shell_declares_every_key_read_only_and_never_exported(tmp_path: pathlib.Path) -> None:
    run = write_run_file({"record.setup": "it's quoted", "limits.cores": 6})
    script = (
        f'eval "$({sys.executable} -m hpcagent_bench.run_file shell {run})"\n'
        'printf "%s|%s\\n" "${HPCAGENT_BENCH_RECORD_SETUP}" "${HPCAGENT_BENCH_LIMITS_CORES}"\n'
        "env | grep -c '^HPCAGENT_BENCH_RECORD_SETUP=' || true\n"
        "(HPCAGENT_BENCH_LIMITS_CORES=1) 2>/dev/null || echo readonly\n"
    )
    env = {key: value for key, value in os.environ.items() if key != "HPCAGENT_BENCH_RECORD_SETUP"}
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["it's quoted|6", "0", "readonly"]


#: Three setups of one fused job: each its own model, kernel list and resources.
SETUPS = {
    "s-qwen-c": {"HPCAGENT_BENCH_RECORD_MODEL": "qwen", "HPCAGENT_BENCH_SERVICE_WARM_PROBLEMS": "/p/qwen.jsonl"},
    "s-gpt-hip": {
        "HPCAGENT_BENCH_RECORD_MODEL": "gpt",
        "HPCAGENT_BENCH_SERVICE_WARM_PROBLEMS": "/p/gpt.jsonl",
        "HPCAGENT_BENCH_JUDGE_GPUS_PER_NODE": "4",
    },
    "s-claude-c": {
        "HPCAGENT_BENCH_RECORD_MODEL": "claude",
        "HPCAGENT_BENCH_SERVICE_WARM_PROBLEMS": "/p/claude.jsonl",
        "HPCAGENT_BENCH_LIMITS_CORES": "16",
    },
}


def test_each_fused_setup_resolves_its_own_keys_and_nothing_of_another(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fused job of three setups, as launch/prepare.py lays it out: fused_split writes each setup's overlay, and the
    keys the resolved overlay sets are frozen beside it. The judge lays them over its own run file per request and
    the agent driver over its node's for each worker, so every setup resolves its own model, kernels and resources,
    a key one setup sets never reaches another, and what the serving process computed at run time (a judge rank's DB
    shard, the node's effort) holds for every setup, as in a single-setup job."""
    job_env = tmp_path / "job.env"
    job_env.write_text("SETUP=wave\nHPCAGENT_BENCH_LIMITS_CORES=8\n", encoding="utf-8")
    problems = tmp_path / "problems.jsonl"
    problems.write_text(
        "".join(
            json.dumps({**problem(n, "gemm", "t"), "request_actions": {}, "env_file": s}) + "\n"
            for n, s in enumerate(SETUPS)
        ),
        encoding="utf-8",
    )
    setups_file = tmp_path / "setups.json"
    spec = {setup: {"env": [f"{key}={value}" for key, value in overlay.items()]} for setup, overlay in SETUPS.items()}
    setups_file.write_text(json.dumps({"setups": spec}), encoding="utf-8")
    fused_dir = tmp_path / "setups"
    fused_split.split(job_env, problems, setups_file, fused_dir)
    assert list(fused_split.SetupsFile.model_validate_json(setups_file.read_text()).setups) == list(SETUPS)
    for setup in SETUPS:
        keys = (fused_dir / f"{setup}.keys").read_text(encoding="utf-8").split()
        resolved = fused_dir / f"{setup}.resolved"
        resolved.write_text("".join(f"{key}={SETUPS[setup][key]}\n" for key in keys), encoding="utf-8")
        run_file.write_values(resolved, fused_dir / f"{setup}{fused.SETUP_CONFIG_SUFFIX}")
    monkeypatch.setenv(fused.SETUPS_DIR_ENV, str(fused_dir))
    fused.read_setup_config.cache_clear()
    judge_run = write_run_file({"limits.cores": 8, "record.study": "wave", "record.db_path": "/rank3/shard.db"})
    monkeypatch.setenv(config.RUN_ENV, str(judge_run))
    for setup in SETUPS:
        with config.scoped(fused.setup_config(setup)):
            current = config.current()
            assert current.record.model == SETUPS[setup]["HPCAGENT_BENCH_RECORD_MODEL"]
            assert current.service.warm_problems == SETUPS[setup]["HPCAGENT_BENCH_SERVICE_WARM_PROBLEMS"]
            assert (current.record.study, current.record.db_path) == ("wave", "/rank3/shard.db")
            assert current.judge.gpus_per_node == (4 if setup == "s-gpt-hip" else None)
            assert current.limits.cores == (16 if setup == "s-claude-c" else 8)
    node_run = write_run_file({"limits.cores": 8, "agent.effort": "high"})
    monkeypatch.setenv(config.RUN_ENV, str(node_run))
    monkeypatch.setenv("RUN_DIR", str(tmp_path / "run"))
    runs = {setup: agent_driver.setup_run_file(setup) for setup in SETUPS}
    assert len(set(runs.values())) == len(SETUPS)
    for setup, run in runs.items():
        values = frozen(run)
        assert values["record.model"] == SETUPS[setup]["HPCAGENT_BENCH_RECORD_MODEL"]
        assert values["agent.effort"] == "high"
        assert values["limits.cores"] == (16 if setup == "s-claude-c" else 8)
    # An LLM agent's node run file and setup keys hold the agent keys alone: a setup's other keys stay with the judge.
    agent_dir = tmp_path / "agent-setups"
    for setup in SETUPS:
        name = f"{setup}{fused.SETUP_CONFIG_SUFFIX}"
        run_file.write_agent_values(fused_dir / name, agent_dir / name)
    monkeypatch.setenv(fused.SETUPS_DIR_ENV, str(agent_dir))
    monkeypatch.setenv(config.RUN_ENV, str(run_file.write_agent_run(node_run, tmp_path / "agent.json")))
    monkeypatch.setenv("RUN_DIR", str(tmp_path / "agent-run"))
    for setup in SETUPS:
        tree = agent_run_config.config_tree(agent_driver.setup_run_file(setup))
        assert tree["record"]["model"] == SETUPS[setup]["HPCAGENT_BENCH_RECORD_MODEL"]
        assert "limits" not in tree and "warm_problems" not in tree["service"]


def test_a_fused_setup_that_names_no_mode_keeps_its_jobs_whatever_the_shell_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """# Reproducer: two arms sharing ``AGENT_AUTO_SUBMIT=off`` leave it out of their overlays. Each run file then held the
    shell's value, or the default ``best_scored``, which promotes unsent candidates."""
    monkeypatch.setenv("AGENT_AUTO_SUBMIT", "best_scored")
    base = write_run_file({"agent.auto_submit": "off", "agent.submission_mode": "icml-preview-off"})
    resolved = tmp_path / "resolved"
    resolved.write_text("AGENT_SUBMISSION_MODE=icml-preview-on\n", encoding="utf-8")
    values = frozen(run_file.freeze(resolved, tmp_path / "run.json", base))
    assert (values["agent.submission_mode"], values["agent.auto_submit"]) == ("icml-preview-on", "off")


def test_a_fused_setup_lays_its_own_submission_mode_and_auto_submit_over_the_job_run_file(
    tmp_path: pathlib.Path,
) -> None:
    """A study setup's overlay names both under their agent env names. The driver reads ``agent.auto_submit`` from
    the setup's run file, so a value left out there would promote a score the study preset never submits. A setup that
    names neither leaves the job's values standing."""
    resolved = tmp_path / "setup.resolved"
    resolved.write_text("AGENT_SUBMISSION_MODE=icml-preview-off\nAGENT_AUTO_SUBMIT=off\n", encoding="utf-8")
    values = run_file.write_values(resolved, tmp_path / "setup.config.json")
    assert json.loads(values.read_text(encoding="utf-8")) == {
        "agent.auto_submit": "off",
        "agent.submission_mode": "icml-preview-off",
    }
    resolved.write_text("SETUP=plain\n", encoding="utf-8")
    values = run_file.write_values(resolved, tmp_path / "plain.config.json")
    assert json.loads(values.read_text(encoding="utf-8")) == {}


def test_a_config_key_line_decides_the_frozen_mode_where_the_launch_names_no_agent_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT_SUBMISSION_MODE", raising=False)
    monkeypatch.delenv("AGENT_AUTO_SUBMIT", raising=False)
    resolved = tmp_path / "resolved"
    resolved.write_text(
        "HPCAGENT_BENCH_AGENT_SUBMISSION_MODE=blind\nHPCAGENT_BENCH_AGENT_AUTO_SUBMIT=off\n", encoding="utf-8"
    )
    values = frozen(run_file.freeze(resolved, tmp_path / "run.json"))
    assert (values["agent.submission_mode"], values["agent.auto_submit"]) == ("blind", "off")


def test_the_agent_run_file_holds_every_key_the_agent_side_names() -> None:
    """# Reproducer: an agent step's run file is cut to AGENT_KEYS; a key the agent package reads that is missing
    there raises RunFileError on a compute node. Every config key the package names (as a dotted literal, its shell
    name, or ``record.<identity key>``) must be one."""
    keys = {dotted for dotted, _ in config.leaves()}
    named = {f"record.{key}" for key in driver_records.IDENTITY_KEYS}
    for path in (paths.ROOT / "agent" / "hpcagent_agent").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        named |= {dotted for dotted in keys if f'"{dotted}"' in text or config.env_name(dotted) in text}
    assert named <= agent_run_config.AGENT_KEYS, sorted(named - agent_run_config.AGENT_KEYS)
    assert keys >= agent_run_config.AGENT_KEYS, sorted(agent_run_config.AGENT_KEYS - keys)


def frozen_job(tmp_path: pathlib.Path, *lines: str) -> dict[str, object]:
    """The dotted keys of the run file a job freezes from the resolved lines of its staged env."""
    resolved = tmp_path / "resolved"
    resolved.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return frozen(env_spec.freeze_job(resolved, tmp_path / "job.json"))


def test_a_pin_under_the_scripts_name_reaches_the_jobs_run_file(tmp_path: pathlib.Path) -> None:
    """# Reproducer: submit.sh, pipelines.py and retune pin INFERENCE_TEMPERATURE, INFERENCE_NODES or
    SGLANG_EXTRA_ARGS after the rendered keys. The run file kept the rendered value, so an engine planned from it would
    serve at another temperature than the row records."""
    got = frozen_job(
        tmp_path,
        "HPCAGENT_BENCH_INFERENCE_ENGINE=sglang",
        "HPCAGENT_BENCH_INFERENCE_TEMPERATURE=1.0",
        "HPCAGENT_BENCH_INFERENCE_EXTRA_ARGS=--rendered 1",
        "INFERENCE_TEMPERATURE=0.2",
        "INFERENCE_NODES=4",
        "SGLANG_EXTRA_ARGS=--retuned 2",
    )
    assert got["inference.temperature"] == 0.2
    assert got["inference.nodes"] == 4
    assert got["inference.extra_args"] == "--retuned 2"


def test_an_experiment_files_key_wins_over_the_rendered_script_name(tmp_path: pathlib.Path) -> None:
    """The experiment file's keys are pinned after the render, under the key's own name."""
    got = frozen_job(
        tmp_path,
        "INFERENCE_ENGINE=vllm",
        "VLLM_EXTRA_ARGS=--rendered 1",
        "HPCAGENT_BENCH_INFERENCE_EXTRA_ARGS=--file 2",
    )
    assert got["inference.extra_args"] == "--file 2"


def test_a_pinned_engine_variable_joins_the_engines_environment(tmp_path: pathlib.Path) -> None:
    got = frozen_job(
        tmp_path,
        "INFERENCE_ENGINE=vllm",
        'HPCAGENT_BENCH_INFERENCE_ENGINE_ENV={"NCCL_DEBUG":"WARN","VLLM_ROCM_USE_AITER":"0"}',
        "VLLM_ROCM_USE_AITER=1",
        "SGLANG_EXTRA_ARGS=--another engine's",
        "VLLM_PORT=8001",
    )
    assert got["inference.engine_env"] == {"NCCL_DEBUG": "WARN", "VLLM_ROCM_USE_AITER": "1"}
    assert (got["inference.extra_args"], got["inference.port"]) == ("", 8001)


def test_an_empty_script_name_leaves_a_key_that_takes_no_empty_value(tmp_path: pathlib.Path) -> None:
    got = frozen_job(tmp_path, "INFERENCE_REPLICAS=", "SGLANG_ATTENTION_BACKEND=", "INFERENCE_ENGINE=sglang")
    assert got["inference.replicas"] == 1
    assert got["inference.sglang.attention_backend"] == ""


def test_a_jobs_run_file_holds_no_key_and_no_identity_but_the_recorded_one(tmp_path: pathlib.Path) -> None:
    """The endpoint's key stays in the environment, and LANGUAGE is what the setup builds, not what its rows record."""
    got = frozen_job(tmp_path, "VLLM_API_KEY=sk-secret", "HPCAGENT_BENCH_RECORD_LANGUAGE=c-openmp-device", "LANGUAGE=c")
    assert "sk-secret" not in (tmp_path / "job.json").read_text(encoding="utf-8")
    assert got["record.language"] == "c-openmp-device"


def test_every_rendered_setup_freezes_what_it_froze_before_the_names_were_joined(tmp_path: pathlib.Path) -> None:
    """A render writes both names of a key at one value, so reading either changes nothing until something is pinned."""
    for index, target in enumerate(("experiment:qwen38", "experiment:qwen38pp", "experiment:oss120b")):
        text = env_spec.as_text(env_spec.render(target))
        resolved = tmp_path / "resolved"
        script = f"set -a; SCRATCH=/s\n{text}\nset +a\n" + "\n".join(
            f'printf "%s=%s\\n" {name} "${{{name}}}"' for name in dict.fromkeys(env_spec.render(target))
        )
        done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
        resolved.write_text(done.stdout, encoding="utf-8")
        joined = env_spec.freeze_job(resolved, tmp_path / f"joined-{index}")
        assert frozen(joined) == frozen(run_file.freeze(resolved, tmp_path / f"plain-{index}"))
