# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""run_cluster.sh refuses an allocation that is not the sum of its roles' nodes. It runs from a temp copy against stub
``scontrol``, ``srun``, ``lscpu`` and ``lfs``, and a host python that only notes a preparation."""

import os
import pathlib
import shutil
import subprocess
import sys

from hpcagent_bench import paths
from tests.bash_stub import bash_stub

REPO = paths.ROOT
CLUSTER = REPO / "hpcagent_bench" / "cluster"

#: 4 sockets (one NUMA domain each) x 24 cores x 2 threads, every first thread numbered before any sibling. Answers the
#: three ``lscpu -p=<fields>`` spellings run_cluster.sh uses.
LSCPU = r"""
IFS=, read -r -a names <<<"${1#-p=}"
echo "# stub topology"
for cpu in $(seq 0 191); do
    core=$((cpu % 96)); socket=$((core / 24)); line=""
    for name in "${names[@]}"; do
        case "${name}" in CPU) v=${cpu} ;; CORE) v=${core} ;; SOCKET | NODE) v=${socket} ;; esac
        line="${line:+${line},}${v}"
    done
    echo "${line}"
done
"""


def clean_env(root: pathlib.Path, **knobs: str) -> dict[str, str]:
    """The caller's environment without Slurm variables or role knobs, stubs first on PATH."""
    drop = (
        "GRADE_CPUS",
        "CONTAINER_RUNTIME",
        "CONTAINER_MOUNTS",
    )
    env = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("SLURM_")}
    env.update(PATH=f"{root / 'bin'}:{env['PATH']}", STUB_MARKERS=str(root), **knobs)
    return env


def cluster_tree(root: pathlib.Path, nodes: dict[str, str]) -> pathlib.Path:
    """A temp checkout with run_cluster.sh, stub tools and EDFs, and an env file in experiments/; returns the env."""
    (root / "experiments").mkdir(parents=True)
    cluster = root / "hpcagent_bench" / "cluster"
    cluster.mkdir(parents=True)
    for name in ("run_cluster.sh", "env.sh", "env_layers.sh", "setup_nodes.sh", "inference_service.py"):
        shutil.copy2(CLUSTER / name, cluster / name)
    shutil.copytree(
        REPO / "helpers" / "scripts", root / "helpers" / "scripts", ignore=shutil.ignore_patterns("checks", "*.py")
    )
    bash_stub(
        root / "bin",
        "host-python",
        f'[[ "$*" != "-m hpcagent_bench.launch prepare "* ]] || exec touch "${{STUB_MARKERS}}/prepare-called"\n'
        f'exec {sys.executable} "$@"',
    )
    bash_stub(root / "bin", "srun", 'touch "${STUB_MARKERS}/srun-called"; exit 1')
    bash_stub(root / "bin", "scontrol", 'tr "," "\\n" <<<"$3"')
    bash_stub(root / "bin", "lfs", "exit 1")
    bash_stub(root / "bin", "lscpu", LSCPU)
    (root / "edf").mkdir()
    for name in (
        "hpcagent-bench-sglang-mi300-latest",
        "hpcagent-bench-agent-mi300-latest",
        "hpcagent-bench-judge-mi300-latest",
    ):
        (root / "edf" / f"{name}.toml").write_text(
            'image = "stub"\nmounts = [\n    "/stub:/stub",\n]\nworkdir = "/stub"\n'
        )
    env_file = root / "experiments" / ".env.stub"
    lines = {
        "INFERENCE_MODE": "replicas",
        "GPUS_PER_NODE": "4",
        "INFERENCE_CE_ENV": "hpcagent-bench-sglang-mi300-latest",
        "AMD_CE_ENV": "hpcagent-bench-agent-mi300-latest",
        "JUDGE_CE_ENV": "hpcagent-bench-judge-mi300-latest",
        "RUN_ROOT": str(root / "runs"),
        "VLLM_PORT": "8000",
        "VLLM_MASTER_PORT": "29500",
        "JUDGE_PORT": "8800",
        "LITELLM_PORT": "4000",
        **nodes,
    }
    env_file.write_text("".join(f"{key}={value}\n" for key, value in lines.items()))
    return env_file


def run_cluster(root: pathlib.Path, env_file: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """The copied run_cluster.sh as the batch step of a one-node job on nid000001."""
    env = clean_env(
        root,
        SLURM_JOB_ID="1",
        SLURM_JOB_NODELIST="nid000001",
        SLURM_CPUS_ON_NODE="192",
        CLUSTER_ENV_FILE=str(env_file),
        EDF_PATH=str(root / "edf"),
        HF_HOME=str(root / "hf"),
        JIT_CACHE_ROOT=str(root / "jit"),
        HPCAGENT_BENCH_GENERATED_CACHE_HOST=str(root / "generated"),
        HPCAGENT_BENCH_HOST_PYTHON=str(root / "bin" / "host-python"),
    )
    return subprocess.run(
        ["bash", str(root / "hpcagent_bench" / "cluster" / "run_cluster.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_an_allocation_that_is_not_the_roles_node_sum_is_refused(tmp_path: pathlib.Path) -> None:
    """A 1-node allocation for a 1+2+2 setup is refused before anything is prepared."""
    env_file = cluster_tree(tmp_path, {"INFERENCE_NODES": "1", "AGENT_NODES": "2", "JUDGE_NODES": "2"})
    result = run_cluster(tmp_path, env_file)
    assert result.returncode == 2, result.stderr
    assert "allocation has 1 nodes; roles require 5" in result.stderr
    assert not (tmp_path / "prepare-called").exists()
    assert not (tmp_path / "srun-called").exists()
