# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An agent step runs from a per-job launch directory and loads its tools from the payload bound at launch."""

import ast
import json
import os
import pathlib
import re
import shlex
import stat
import subprocess
import sys
from types import ModuleType

import pytest

from hpcagent_bench import config, paths
from tests.conftest import RunFileWriter
from tests.fresh_module import fresh

REPO = paths.ROOT
CLUSTER_DIR = REPO / "hpcagent_bench" / "cluster"
RUN_CLUSTER = CLUSTER_DIR / "run_cluster.sh"
LAUNCH_FILES_RE = re.compile(r"^AGENT_LAUNCH_FILES=\(([^)]*)\)$", re.MULTILINE)
PROBLEMS = "problems-setup-c.jsonl"


def shell_function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{$.*?^\}}$", RUN_CLUSTER.read_text(), re.MULTILINE | re.DOTALL)
    assert match, f"{name}() not found in {RUN_CLUSTER}"
    return match.group(0)


def launch_files() -> tuple[str, ...]:
    match = LAUNCH_FILES_RE.search(RUN_CLUSTER.read_text())
    assert match, "AGENT_LAUNCH_FILES not found in run_cluster.sh"
    return tuple(match.group(1).split())


def stager(script_dir: pathlib.Path, launch: pathlib.Path) -> list[str]:
    """The batch shell's lines stage_agent_launch runs with: its launch files, directories and host interpreter."""
    return [
        "set -euo pipefail",
        LAUNCH_FILES_RE.search(RUN_CLUSTER.read_text()).group(0),
        f"SCRIPT_DIR={shlex.quote(str(script_dir))}",
        f"AGENT_LAUNCH_DIR={shlex.quote(str(launch))}",
        f"HPCAGENT_BENCH_HOST_PYTHON={shlex.quote(sys.executable)}",
        shell_function("host_python"),
        shell_function("stage_agent_launch"),
    ]


def stage(script_dir: pathlib.Path, launch: pathlib.Path, env_file: pathlib.Path, problems: str) -> None:
    script = "\n".join(
        [
            *stager(script_dir, launch),
            f"stage_agent_launch {shlex.quote(str(env_file))} {shlex.quote(problems)}",
        ]
    )
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def staged_checkout(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The real experiments/ files, a setup env, its problems file, and another setup's files beside them."""
    launch = tmp_path / "runs" / ".agent-launch" / "7"
    env_file = tmp_path / ".env.setup-c"
    env_file.write_text("SETUP=setup-c\nPROBLEMS_FILE=problems-setup-c.jsonl\n")
    (tmp_path / PROBLEMS).write_text('{"id": 0, "kernel": "k", "language": "c", "task": "t"}\n')
    stage(CLUSTER_DIR, launch, env_file, str(tmp_path / PROBLEMS))
    return launch, env_file


def test_the_launch_directory_holds_what_an_agent_step_executes_and_nothing_else(tmp_path: pathlib.Path) -> None:
    """A file staged here is readable by every agent of the job; another setup's .env or problems file names kernels
    and treatments this setup must not see."""
    scripts = tmp_path / "experiments"
    scripts.mkdir()
    for name in (*launch_files(), ".env.other-setup", "problems-other-setup.jsonl", "submit-other.sh"):
        (scripts / name).write_text(f"# {name}\n")
    env_file = scripts / ".env.setup-c"
    env_file.write_text("SETUP=setup-c\n")
    (scripts / PROBLEMS).write_text("{}\n")
    launch = tmp_path / "launch"
    stage(scripts, launch, env_file, str(scripts / PROBLEMS))
    assert sorted(path.name for path in launch.iterdir()) == sorted((*launch_files(), ".env", "run.json", PROBLEMS))


def test_restaging_the_same_job_replaces_the_launch_directory(tmp_path: pathlib.Path) -> None:
    """A requeued job stages again over its earlier, read-only launch directory (fused setups/ included): the restage
    must exit 0 and leave the directory complete, with every file read-only."""
    scripts = tmp_path / "experiments"
    scripts.mkdir()
    for name in launch_files():
        (scripts / name).write_text(f"# {name}\n")
    env_file = scripts / ".env.setup-c"
    env_file.write_text("SETUP=setup-c\n")
    (scripts / PROBLEMS).write_text("{}\n")
    run_dir = tmp_path / "run"
    (run_dir / "setups").mkdir(parents=True)
    for name in ("a.resolved", "a.env", "a.jsonl"):
        (run_dir / "setups" / name).write_text(f"{name}\n")
    (run_dir / "setups" / "a.config.json").write_text("{}\n")
    launch = tmp_path / "runs" / ".agent-launch" / "7"
    script = "\n".join(
        [
            *stager(scripts, launch),
            f"RUN_DIR={shlex.quote(str(run_dir))}",
            f"stage_agent_launch {shlex.quote(str(env_file))} {shlex.quote(str(scripts / PROBLEMS))}",
        ]
    )
    for attempt in range(2):
        done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
        assert done.returncode == 0, (attempt, done.stderr)
    assert sorted(path.name for path in launch.iterdir()) == sorted(
        (*launch_files(), ".env", "run.json", PROBLEMS, "setups")
    )
    assert (launch / ".env").read_text().splitlines()[-1] == f"PROBLEMS_FILE={launch / PROBLEMS}"
    files = [path for path in launch.rglob("*") if path.is_file()]
    writable = [path.name for path in files if path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP)]
    assert not writable, writable
    stage(scripts, launch, env_file, "")
    assert PROBLEMS not in {path.name for path in launch.iterdir()}


def test_only_the_batch_shell_stages_the_launch_env() -> None:
    """Staging is not safe to race (one rm -rf, one rename), so no role step may reach it: every --vllm-node,
    --judge-node and --agent-node invocation exits before the one staging call."""
    script = RUN_CLUSTER.read_text()
    assert script.count('    stage_agent_launch "${ENV_FILE}"') == 1
    assert script.index('case "${1:-}" in\n    --vllm-node)') < script.index('    stage_agent_launch "${ENV_FILE}"')


def test_every_file_the_agent_step_reaches_beside_itself_is_staged() -> None:
    """A file the agent step opens next to run_cluster.sh or agent_driver.py that is missing from the launch
    directory fails only on a compute node, minutes into a job."""
    staged = set(launch_files())
    shell_refs = set(re.findall(r"\$\{SCRIPT_DIR\}/([\w.-]+)", shell_function("run_agent_node")))
    python_refs = set()
    for name in sorted(staged):
        if name.endswith(".py"):
            for node in ast.walk(ast.parse((CLUSTER_DIR / name).read_text())):
                modules = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                    if isinstance(node, ast.ImportFrom) and node.level == 0
                    else []
                )
                python_refs |= {f"{module}.py" for module in modules if (CLUSTER_DIR / f"{module}.py").is_file()}
    assert shell_refs | python_refs <= staged, sorted((shell_refs | python_refs) - staged)


def test_the_driver_reads_the_one_absolute_problems_path_the_stager_wrote(tmp_path: pathlib.Path) -> None:
    """Run as the agent step runs it (``-P``, cwd RUN_DIR, no checkout on sys.path): the staged .env names the
    staged problems file by its absolute path, and the driver reads that path as given, with no fallback to a
    directory of its own guessing."""
    launch, _ = staged_checkout(tmp_path)
    staged = dict(line.split("=", 1) for line in (launch / ".env").read_text().splitlines() if "=" in line)
    assert staged["PROBLEMS_FILE"] == str(launch / PROBLEMS)
    probe = "\n".join(
        [
            "from hpcagent_agent.driver import driver_problems",
            "assert [problem['kernel'] for problem in driver_problems.load_problems()] == ['k']",
        ]
    )
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME", "SCRIPT_DIR")}
    env["PROBLEMS_FILE"] = staged["PROBLEMS_FILE"]
    # The agent step's cwd is RUN_DIR, which holds no problems file of its own.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    done = subprocess.run(
        [sys.executable, "-P", "-c", probe], cwd=run_dir, env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def load_driver() -> ModuleType:
    return fresh("agent_driver")


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
def test_the_driver_reads_the_payload_the_launcher_bound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, bound: bool
) -> None:
    """A driver run from a checkout (tests, a host run) has no launcher; no image copy may stand in."""
    if bound:
        monkeypatch.setenv("HPCAGENT_BENCH_AGENT_DIR", str(tmp_path))
        assert load_driver().agent_runtime() == tmp_path
    else:
        monkeypatch.delenv("HPCAGENT_BENCH_AGENT_DIR", raising=False)
        # the same folder, whatever path names it: the judge image mounts the checkout at its own path
        assert load_driver().agent_runtime().samefile(REPO / "agent")


def test_a_read_only_snapshot_env_is_staged_with_its_problems_line(tmp_path: pathlib.Path) -> None:
    """Every job gets a read-only snapshot as its env (env_layers.sh snapshot_env). Copied with its mode, the staged
    .env refused the PROBLEMS_FILE line and the job died at launch."""
    env_file = tmp_path / "snapshot.env"
    env_file.write_text("SETUP=setup-c\n")
    env_file.chmod(0o400)
    (tmp_path / PROBLEMS).write_text("{}\n")
    launch = tmp_path / "launch"
    stage(CLUSTER_DIR, launch, env_file, str(tmp_path / PROBLEMS))
    assert (launch / ".env").read_text().splitlines()[-1] == f"PROBLEMS_FILE={launch / PROBLEMS}"
    assert not (launch / ".env").stat().st_mode & 0o222, "the staged env is still read-only once written"


def test_a_fused_waves_setups_are_staged_beside_the_env(tmp_path: pathlib.Path) -> None:
    """The resolved overlays, split envs and problems of every setup: the driver and judge read them there."""
    run_dir = tmp_path / "run"
    setups = run_dir / "setups"
    setups.mkdir(parents=True)
    for suffix in (".resolved", ".env", ".jsonl", ".keys", ".run.json"):
        (setups / f"setup-c{suffix}").write_text("x\n")
    (setups / "setup-c.config.json").write_text(json.dumps({"record.model": "m", "record.db_path": "/judge.db"}))
    env_file = tmp_path / "job.env"
    env_file.write_text("SETUP=owed-w1\n")
    (tmp_path / PROBLEMS).write_text("{}\n")
    launch = tmp_path / "launch"
    script = "\n".join(
        [
            *stager(CLUSTER_DIR, launch),
            f"RUN_DIR={shlex.quote(str(run_dir))}",
            f"stage_agent_launch {shlex.quote(str(env_file))} {shlex.quote(str(tmp_path / PROBLEMS))}",
        ]
    )
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert sorted(path.name for path in (launch / "setups").iterdir()) == [
        "setup-c.config.json",
        "setup-c.env",
        "setup-c.jsonl",
        "setup-c.resolved",
    ]
    # Cut like the agent's run file: the judge reads the full keys from RUN_DIR/setups.
    assert json.loads((launch / "setups" / "setup-c.config.json").read_text()) == {"record.model": "m"}


def test_an_agent_step_gets_the_agent_keys_alone(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    """# Reproducer: the staged run file and .env carried every config key of the job (judge paths, grading keys) to
    the agent step. An LLM agent's run file holds the keys the agent side reads, and its .env no config key."""
    run_config({"agent.claude.model": "probe-model", "record.db_path": str(tmp_path / "judge.db")})
    env_file = tmp_path / "setup.env"
    db_path, form = config.env_name("record.db_path"), config.env_name("cpf.form")
    env_file.write_text(f"SETUP=setup-c\n{db_path}=/judge/only.db\nexport {form}=x\n")
    launch = tmp_path / "launch"
    stage(CLUSTER_DIR, launch, env_file, "")
    staged = json.loads((launch / "run.json").read_text())["config"]
    assert staged["agent"]["claude"]["model"] == "probe-model"
    assert "db_path" not in staged["record"] and "limits" not in staged
    assert (launch / ".env").read_text() == "SETUP=setup-c\n"


def container_role(tmp_path: pathlib.Path, script_dir: pathlib.Path, role: str) -> tuple[list[str], str]:
    """``script_dir``'s run_cluster.sh as a role step runs it in a container that mounts no checkout and has no
    hpcagent_bench package: every image-python call it makes, one per line, and its stderr."""
    calls = tmp_path / f"{role}-calls"
    python = tmp_path / "image-python"
    python.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >>{shlex.quote(str(calls))}\n[[ "$1" != - ]] || exit 9\n'
    )
    python.chmod(0o755)
    gone = tmp_path / "not-mounted"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "HPCAGENT_BENCH_REPO": str(gone),
        "HPCAGENT_BENCH_HOST_PYTHON": str(gone / ".venv/bin/python"),
        "HPCAGENT_BENCH_IMAGE_PYTHON": str(python),
        "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(gone / "experiments"),
        "CLUSTER_ENV_FILE": str(script_dir / ".env"),
        "RUN_DIR": str(tmp_path / "run"),
        "AGENT_LAUNCH_DIR": str(script_dir),
        "OMP_STACKSIZE": "512M",
        "OMP_THREAD_LIMIT": "100000",
        "INFERENCE_NODES": "1",
        "AGENT_NODES": "1",
        "JUDGE_NODES": "1",
        "GPUS_PER_NODE": "4",
        "INFERENCE_CE_ENV": "serve",
        "AMD_CE_ENV": "agent",
        "JUDGE_CE_ENV": "judge",
        "VLLM_BASE_URL": "http://nid001:8000/v1",
        "JUDGE_BASE_URL": "http://nid002:8800",
        "HPCAGENT_BENCH_JUDGE_URLS": "http://nid002:8800",
        "VLLM_MODEL": "org/model",
        "FAST_SCRATCH": str(tmp_path / "fast"),
        "JIT_CACHE_ROOT": str(tmp_path / "jit"),
    }
    done = subprocess.run(
        ["bash", str(script_dir / "run_cluster.sh"), role],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return calls.read_text().splitlines() if calls.is_file() else [], done.stderr


def test_the_staged_agent_step_reaches_its_driver_without_the_checkout(tmp_path: pathlib.Path) -> None:
    """Reproducer: run_cluster.sh sourced site_dir.sh, slurm_time.sh and setup_nodes.sh and derived the OpenMP
    environment with the host interpreter in every role, so an agent container ended before its first line of work."""
    launch, unused = staged_checkout(tmp_path)
    calls, stderr = container_role(tmp_path, launch, "--agent-node")
    assert calls, stderr
    assert calls[-1] == "-m hpcagent_agent.driver.agent_driver", stderr


def test_the_serving_step_reaches_its_model_snapshot_without_the_checkout(tmp_path: pathlib.Path) -> None:
    """Reproducer: as above. A serving container mounts the cluster scripts' directory and nothing else of the
    checkout; its Python resolves the model snapshot (the ``-`` script, which the stub ends with 9)."""
    scripts = tmp_path / "cluster"
    scripts.mkdir()
    for path in CLUSTER_DIR.glob("*.sh"):
        (scripts / path.name).write_bytes(path.read_bytes())
        (scripts / path.name).chmod(0o755)
    (scripts / "node_monitor.sh").write_text("#!/usr/bin/env bash\n")  # samples until the step is cancelled
    calls, stderr = container_role(tmp_path, scripts, "--vllm-node")
    assert calls, stderr
    assert calls[-1] == "-", stderr
