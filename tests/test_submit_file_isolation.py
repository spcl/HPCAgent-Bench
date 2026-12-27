# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""submit_common.sh's guards against a submission rewriting what a queued job reads, its budget scaling, and the
sbatch call submit_setup_job makes."""

import pathlib
import shutil
import subprocess
import sys

import pytest

from hpcagent_bench import paths
from tests.bash_stub import bash_stub
from tests.test_submit_waves import run_bash

BASH = shutil.which("bash")
assert BASH is not None

REPO = paths.ROOT
CLUSTER_DIR = REPO / "hpcagent_bench" / "cluster"


def run_probe(
    tmp_path: pathlib.Path, script: str, queue_body: str, sacct_body: str
) -> subprocess.CompletedProcess[str]:
    """Source submit_common.sh and run ``script`` against a stub squeue/sacct."""
    bash_stub(tmp_path / "bin", "squeue", queue_body)
    bash_stub(tmp_path / "bin", "sacct", sacct_body)
    probe = tmp_path / "probe.sh"
    probe.write_text(f"set -eu\n. {CLUSTER_DIR / 'submit_common.sh'}\n{script}\n")
    return subprocess.run(
        [BASH, str(probe)],
        env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "USER": "tester"},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


#: One PENDING job (id 999999) whose env (services.sbatch's argument) the tests below point at a candidate path.
QUEUE_ONE_JOB = "echo 999999"


def sacct_pointing_at(env_path: str) -> str:
    return f"printf '999999|sbatch --parsable --nodes=1 /repo/hpcagent_bench/cluster/services.sbatch {env_path}\\n'"


def test_a_kernels_file_subset_env_diverges_from_the_canonical_name(tmp_path: pathlib.Path) -> None:
    """setup_file_suffix at KERNELS_FILE unset is empty (canonical); set, it is never empty -- the whole mechanism a
    subset submission relies on to avoid the canonical filename."""
    path = f"{tmp_path / 'bin'}:/usr/bin:/bin"
    result = subprocess.run(
        [BASH, "-c", f'. {CLUSTER_DIR / "submit_common.sh"}; echo "[$(setup_file_suffix)]"'],
        env={"PATH": path},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.strip() == "[]"

    result = subprocess.run(
        [BASH, "-c", f'. {CLUSTER_DIR / "submit_common.sh"}; echo "[$(setup_file_suffix)]"'],
        env={"PATH": path, "KERNELS_FILE": "owed/setup-budget.txt"},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.strip() == "[-setup-budget]"


def test_dry_run_refuses_to_overwrite_a_file_a_pending_job_reads(tmp_path: pathlib.Path) -> None:
    """A candidate env path that a PENDING job reads as CLUSTER_ENV_FILE (sacct's SubmitLine, mocked here) is refused
    and left untouched, whatever SUBMITTING says."""
    target = tmp_path / ".env.llr40-qwen38pp-c"
    target.write_text("PENDING-JOBS-OWN-CONTENT\n")
    result = run_probe(
        tmp_path,
        f'refuse_if_queue_references "{target}"; echo "refuse_if_queue_references returned $?"',
        QUEUE_ONE_JOB,
        sacct_pointing_at(str(target)),
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "job 999999 is PENDING/RUNNING and reads it as CLUSTER_ENV_FILE" in result.stderr
    # the function only REFUSES; it never touches the file itself
    assert target.read_text() == "PENDING-JOBS-OWN-CONTENT\n"


def test_a_problems_file_referenced_through_a_pending_jobs_own_env_is_also_refused(tmp_path: pathlib.Path) -> None:
    """PROBLEMS_FILE inside the referenced env is a bare name relative to ITS OWN directory -- resolved against that,
    not matched by basename alone, so this only fires for the SAME file the queued job will actually read."""
    queued_env = tmp_path / ".env.other-setup"
    queued_env.write_text("PROBLEMS_FILE=problems-other-setup-owed.jsonl\n")
    problems = tmp_path / "problems-other-setup-owed.jsonl"
    result = run_probe(
        tmp_path,
        f'refuse_if_queue_references "{tmp_path}/.env.unrelated" "{problems}"',
        QUEUE_ONE_JOB,
        sacct_pointing_at(str(queued_env)),
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "reads it via" in result.stderr


def test_a_same_named_problems_file_in_a_different_directory_does_not_collide(tmp_path: pathlib.Path) -> None:
    """The false positive this fix must NOT introduce: a test's own tmp tree (or any other directory) can name a file
    identically to a real production problems file without the check firing -- only the resolved, same-directory
    path collides."""
    real_dir = tmp_path / "real-experiments"
    real_dir.mkdir()
    queued_env = real_dir / ".env.some-other-real-setup"
    queued_env.write_text("PROBLEMS_FILE=problems-git-scicomp-owed.jsonl\n")

    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    unrelated_problems = sandbox_dir / "problems-git-scicomp-owed.jsonl"
    result = run_probe(
        tmp_path,
        f'refuse_if_queue_references "{tmp_path}/.env.unrelated" "{unrelated_problems}"',
        QUEUE_ONE_JOB,
        sacct_pointing_at(str(queued_env)),
    )
    assert result.returncode == 0, result.stdout + result.stderr


def run_common(tmp_path: pathlib.Path, script: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Source submit_common.sh with the given knobs and run ``script`` against it."""
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "USER": "tester",
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
        **extra_env,
    }
    return subprocess.run(
        [BASH, "-c", f". {CLUSTER_DIR / 'submit_common.sh'}\n{script}"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize(
    ("agents", "limit", "status", "walltime", "note"),
    [
        ("20", "23", 2, "", ".env.some-setup: 40 kernels need --time 43:00:00, past the 23 h time limit: refused"),
        ("20", "", 0, "43:00:00", ""),
        ("40", "23", 0, "23:00:00", ""),
    ],
)
def test_a_setup_past_the_partition_limit_is_refused_never_capped(
    tmp_path: pathlib.Path, agents: str, limit: str, status: int, walltime: str, note: str
) -> None:
    """Two 20 h batches (40 kernels, 20 agents) plus staging are 43 h: a job capped at the 23 h limit would cut its
    second batch short while recording the full limit, so staging refuses it, naming the setup and the time it
    needs."""
    env = tmp_path / ".env.some-setup"
    env.write_text(f"AGENT_TIMEOUT_SECONDS=72000\nAGENTS_PER_NODE={agents}\nAGENT_NODES=1\n")
    result = run_common(
        tmp_path,
        f". {CLUSTER_DIR / 'setup_nodes.sh'}\njob_walltime {env} 40",
        {"STAGING_HOURS": "3", "HPCAGENT_BENCH_MAX_TIME_HOURS": limit},
    )
    assert result.returncode == status, result.stderr
    assert result.stdout.strip() == walltime
    assert note in result.stderr
    assert bool(result.stderr) == bool(note)


def run_submit_setup_job_probe(
    tmp_path: pathlib.Path, extra_env: dict[str, str], env_text: str = ""
) -> tuple[str, str, list[str]]:
    """Source setup_nodes.sh + submit_common.sh, call submit_setup_job against a stub sbatch that records every
    call's argv, and return (the agent job's argv, submit_setup_job's own stdout line for it, the argv of every
    other sbatch call)."""
    env_file = tmp_path / ".env.some-setup"
    env_file.write_text("INFERENCE_NODES=2\nAGENT_NODES=1\nAGENTS_PER_NODE=40\nJUDGE_NODES=1\n" + env_text)
    calls = tmp_path / "sbatch-calls"
    calls.mkdir()
    bash_stub(
        tmp_path / "bin",
        "sbatch",
        f'n=$(ls "{calls}" | wc -l); printf "%s\\n" "$@" > "{calls}/$n"\n'
        f'mkdir -p "{tmp_path}/sbatch-envs"; printf "REPO=%s PYTHON=%s\\n" "$HPCAGENT_BENCH_REPO" '
        f'"${{HPCAGENT_BENCH_HOST_PYTHON-unset}}" > "{tmp_path}/sbatch-envs/$n"\nprintf "99900$n\\n"\n',
    )
    probe = tmp_path / "probe.sh"
    probe.write_text(
        "set -eu\n"
        f". {CLUSTER_DIR / 'setup_nodes.sh'}\n"
        f". {CLUSTER_DIR / 'submit_common.sh'}\n"
        f'cd "{tmp_path}"\n'
        f'submit_setup_job "{env_file}" some-setup 01:00:00\n'
    )
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "USER": "tester",
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
        "SUBMITTING": "1",
        "HPCAGENT_BENCH_REPO": str(tmp_path),  # outside git: no uncommitted change to refuse
        "SBATCH_ACCOUNT": "project",
        "HPCAGENT_BENCH_JOB_GPUS_PER_NODE": "4",
        **extra_env,
    }
    # A hang guard, as test_submit_waves.run_bash's: submit_setup_job starts the host python three times (owed
    # check-limits, the system's sbatch options, the reservation fit), ~6 s on an idle login node.
    result = subprocess.run(
        [BASH, str(probe)], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    argvs = [(calls / str(n)).read_text() for n in range(len(list(calls.iterdir())))]
    agent = [argv for argv in argvs if any(line.endswith("/services.sbatch") for line in argv.splitlines())]
    assert len(agent) == 1, argvs
    line = next(text for text in result.stdout.splitlines() if text.startswith("submitted some-setup"))
    return agent[0], line, [argv for argv in argvs if argv not in agent]


def test_hold_1_asks_sbatch_for_hold(tmp_path: pathlib.Path) -> None:
    """HOLD=1 passes --hold to the same sbatch call that submits the job: a follow-up ``scontrol hold`` races the
    scheduler, and a job can start before it lands."""
    argv = run_submit_setup_job_probe(tmp_path, {"HOLD": "1"})[0]
    assert "--hold" in argv.splitlines()
    (tmp_path / "unheld").mkdir()
    argv = run_submit_setup_job_probe(tmp_path / "unheld", {})[0]
    assert "--hold" not in argv.splitlines()


@pytest.mark.parametrize(("knobs", "nice"), [({"NICE": "1000"}, "1000"), ({"HPCAGENT_BENCH_NICE": "100"}, "100")])
def test_the_job_is_submitted_at_nice_else_the_site_default(
    tmp_path: pathlib.Path, knobs: dict[str, str], nice: str
) -> None:
    """NICE reaches the submitting sbatch call; unset, the job default HPCAGENT_BENCH_NICE does."""
    argv = run_submit_setup_job_probe(tmp_path, knobs)[0]
    assert f"--nice={nice}" in argv.splitlines()


def test_an_agent_job_chains_only_the_pack_of_its_episodes_after_it(tmp_path: pathlib.Path) -> None:
    """Every /submit is its own final grade (mw4x5), so no grading job is chained on the agent job."""
    _, line, others = run_submit_setup_job_probe(
        tmp_path,
        {"NICE": "1000", "SCRATCH": str(tmp_path), "PACK_AFTER": "1"},
        "RUN_ROOT=${SCRATCH:?}/hpcagent-bench-runs/exp-20261118\n",
    )
    job = line.split("-> ", 1)[1].split()[0]
    assert len(others) == 1, others
    argv = others[0].splitlines()
    assert argv[-3:] == [
        str(CLUSTER_DIR / "pack.sbatch"),
        "--remove-loose",
        f"{tmp_path}/hpcagent-bench-runs/exp-20261118/{job}",
    ]
    assert {f"--dependency=afterany:{job}", "--nice=1000", "--account=project"} <= set(argv)
    assert not [option for option in argv if option.startswith("--gpus")], "a pack job is a CPU job"
    # its values ride sbatch's environment: Slurm cancels a job submitted with --export at its start
    assert not [option for option in argv if option.startswith("--export")], argv
    assert (tmp_path / "sbatch-envs" / "1").read_text() == f"REPO={tmp_path} PYTHON={sys.executable}\n"


def test_pack_after_0_chains_nothing_after_the_agent_job(tmp_path: pathlib.Path) -> None:
    _, _, others = run_submit_setup_job_probe(tmp_path, {"PACK_AFTER": "0"})
    assert others == []


def test_the_fused_job_runs_every_setup_on_one_allocation_and_packs_its_runs(tmp_path: pathlib.Path) -> None:
    """The default launch mode, allocation: two setups become two lines of one launch_fused.sbatch job, as wide as both and
    as long as the longer, after the prep jobs; each line waits for its own whole wall clock."""
    for name, nodes in (("a", 1), ("b", 2)):
        (tmp_path / f".env.{name}").write_text(
            f"INFERENCE_NODES={nodes}\nAGENT_NODES=1\nAGENTS_PER_NODE=40\nJUDGE_NODES=1\nRUN_ROOT=${{SCRATCH:?}}/runs/exp\n"
        )
    calls = tmp_path / "sbatch-calls"
    calls.mkdir()
    bash_stub(
        tmp_path / "bin",
        "sbatch",
        f'n=$(ls "{calls}" | wc -l); printf "%s\\n" "$@" > "{calls}/$n"\nprintf "99900$n\\n"\n',
    )
    probe = tmp_path / "probe.sh"
    probe.write_text(
        "set -eu\n"
        f". {CLUSTER_DIR / 'setup_nodes.sh'}\n"
        f". {CLUSTER_DIR / 'submit_common.sh'}\n"
        f'cd "{tmp_path}"\n'
        f'WAVE_ENVS=("{tmp_path}/.env.a" "{tmp_path}/.env.b") WAVE_SETUPS=(a b) WAVE_WALLTIMES=(02:00:00 05:00:00)\n'
        'plan_fused ""\nsubmit_fused "" "" "77:78"\n'
    )
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "USER": "tester",
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
        "SUBMITTING": "1",
        "HPCAGENT_BENCH_REPO": str(tmp_path),  # outside git: no frozen tree, the lines run this checkout
        "SBATCH_ACCOUNT": "project",
        "HPCAGENT_BENCH_JOB_GPUS_PER_NODE": "4",
        "SCRATCH": str(tmp_path),
        "HPCAGENT_BENCH_SCRATCH": str(tmp_path / "scratch"),
        "EXPERIMENT": "exp",
        "PACK_AFTER": "1",
        "FUSED_MIN_LEFT_SECONDS": "3600",
        "FUSED_START_MARGIN_SECONDS": "600",
        "FUSED_POLL_SECONDS": "30",
        "FUSED_RELEASE_GRACE_SECONDS": "1800",
        "FUSED_REASSIGN": "0",
        "FUSED_INBOX": "",
    }
    result = subprocess.run(
        [BASH, str(probe)], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launcher, pack = ((calls / str(n)).read_text().splitlines() for n in range(2))
    instances = pathlib.Path(launcher[-1])
    assert launcher[-2] == str(CLUSTER_DIR / "launch_fused.sbatch")
    # The longest walltime plus the start margin; the launcher's settings sit beside the lines.
    assert (instances.parent / "fused.json").is_file()
    assert {"--nodes=7", "--time=05:10:00", "--dependency=afterany:77:78", "--job-name=fused-exp"} <= set(launcher)
    assert [line.split()[:4] for line in instances.read_text().splitlines()] == [
        ["a", "3", str(tmp_path), "FUSED_LINE_MIN_LEFT=7200"],
        ["b", "4", str(tmp_path), "FUSED_LINE_MIN_LEFT=18000"],
    ]
    assert pack[-5:] == [str(CLUSTER_DIR / "pack.sbatch"), "--remove-loose", "--job", "999000", f"{tmp_path}/runs/exp"]
    assert "--dependency=afterany:999000" in pack
    # Slurm fails a job whose output folder is missing, and only a prepare job made this one.
    assert f"--output={tmp_path}/scratch/logs/runs-pack-%j.out" in pack
    assert (tmp_path / "scratch" / "logs").is_dir()


def plan_probe(tmp_path: pathlib.Path, body: str) -> subprocess.CompletedProcess[str]:
    """Two staged setups, and a plan_fused call in a sourced submit_common.sh."""
    for name, nodes in (("a", 1), ("b", 2)):
        (tmp_path / f".env.{name}").write_text(
            f"INFERENCE_NODES={nodes}\nAGENT_NODES=1\nAGENTS_PER_NODE=40\nJUDGE_NODES=1\nRUN_ROOT=${{SCRATCH:?}}/runs/exp\n"
        )
    probe = tmp_path / "plan-probe.sh"
    probe.write_text(
        "set -eu\n"
        f". {CLUSTER_DIR / 'setup_nodes.sh'}\n"
        f". {CLUSTER_DIR / 'submit_common.sh'}\n"
        f'cd "{tmp_path}"\n'
        f'WAVE_ENVS=("{tmp_path}/.env.a" "{tmp_path}/.env.b") WAVE_SETUPS=(a b) WAVE_WALLTIMES=(02:00:00 05:00:00)\n'
        f"{body}\n"
    )
    return subprocess.run(
        [BASH, str(probe)],
        env={
            "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
            "USER": "tester",
            "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
            "SUBMITTING": "1",
            "HPCAGENT_BENCH_REPO": str(tmp_path),
            "SBATCH_ACCOUNT": "project",
            "HPCAGENT_BENCH_JOB_GPUS_PER_NODE": "4",
            "SCRATCH": str(tmp_path),
            "EXPERIMENT": "exp",
            "FUSED_MIN_LEFT_SECONDS": "3600",
            "FUSED_START_MARGIN_SECONDS": "600",
            "FUSED_POLL_SECONDS": "30",
            "FUSED_RELEASE_GRACE_SECONDS": "1800",
            "FUSED_REASSIGN": "0",
            "FUSED_INBOX": "",
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_two_plans_in_the_same_second_get_different_instances_files(tmp_path: pathlib.Path) -> None:
    """The output directory comes from mktemp -d: a second plan cannot overwrite the first's instances file."""
    result = plan_probe(
        tmp_path,
        'plan_fused ""; echo "$FUSED_INSTANCES"; plan_fused ""; echo "$FUSED_INSTANCES"',
    )
    assert result.returncode == 0, result.stderr
    paths_named = [line for line in result.stdout.splitlines() if line.startswith("/") and "/.rendered/fused-" in line]
    assert len(paths_named) == 2 and paths_named[0] != paths_named[1], paths_named
    assert all(pathlib.Path(path).is_file() for path in paths_named)


def test_plan_fused_refuses_setups_from_different_code_trees(tmp_path: pathlib.Path) -> None:
    """A launcher tree belongs to every line: two different frozen trees are refused rather than the last
    line's tree choosing the launcher."""
    result = plan_probe(
        tmp_path,
        'job_code_tree() { case "$(basename "$2")" in a-*) echo /code/a ;; *) echo /code/b ;; esac; }\nplan_fused ""',
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "different code trees" in result.stderr


def mode_region() -> str:
    """submit.sh's mode resolution and pool refusal, lifted for a probe that does not stage any setups."""
    text = (CLUSTER_DIR / "submit.sh").read_text()
    return text.split("# scheduler.launch is the one mode boundary", 1)[1].split("# Only allocation mode plans", 1)[0]


def run_mode_region(
    tmp_path: pathlib.Path, mode: str, envs: list[pathlib.Path], setup: str = "a"
) -> subprocess.CompletedProcess[str]:
    first = envs[0] if envs else tmp_path / "none.env"
    probe = tmp_path / "mode-probe.sh"
    probe.write_text(
        "set -eu\n"
        f". {CLUSTER_DIR / 'env_layers.sh'}\n"
        f"LAUNCH={mode}\nJOINT_NAME=''\nWAVE_ENVS=({' '.join(str(path) for path in envs)})\n"
        f"WAVE_SETUPS=({setup})\nWAVE_WALLTIMES=(01:00:00)\nPARTED=()\n"
        f"total_nodes=1\nHPCAGENT_BENCH_HOST_PYTHON={sys.executable}\n"
        f"# scheduler.launch is the one mode boundary{mode_region()}"
    )
    del first
    return subprocess.run(
        [BASH, str(probe)],
        env={"PATH": "/usr/bin:/bin", "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(tmp_path)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_the_mode_region_refuses_an_unknown_mode_a_bad_joint_name_and_a_pool(tmp_path: pathlib.Path) -> None:
    bad_mode = run_mode_region(tmp_path, "both", [])
    assert bad_mode.returncode == 2 and "LAUNCH=both" in bad_mode.stderr
    probe = tmp_path / "joint-probe.sh"
    probe.write_text(
        "set -eu\n"
        f". {CLUSTER_DIR / 'env_layers.sh'}\n"
        f"LAUNCH=joint\nJOINT_NAME='../evil'\nWAVE_ENVS=()\nWAVE_SETUPS=()\nWAVE_WALLTIMES=()\nPARTED=()\n"
        f"# scheduler.launch is the one mode boundary{mode_region()}"
    )
    bad_name = subprocess.run([BASH, str(probe)], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert bad_name.returncode == 2 and "JOINT_NAME=../evil" in bad_name.stderr
    env = tmp_path / ".env.pool"
    env.write_text("INFERENCE_SOURCE=pool\nINFERENCE_POOL_DIR=/runs/pool/qwen\n")
    pooled = run_mode_region(tmp_path, "allocation", [env], setup="pool-setup")
    assert pooled.returncode == 2, pooled.stderr
    assert "/runs/pool/qwen" in pooled.stderr and "launch_fused.sbatch" in pooled.stderr
    assert run_mode_region(tmp_path, "waves", []).returncode == 0


def joint_setups(tmp_path: pathlib.Path, *setups: tuple[str, str]) -> list[str]:
    """The staged env of each (setup, model), of two problems on one agent node of two agents."""
    envs = []
    for name, model in setups:
        (tmp_path / f"{name}.jsonl").write_text('{"id": 1, "kernel": "t/k", "task": "x", "request_actions": {}}\n' * 2)
        envs.append(tmp_path / f".env.{name}")
        envs[-1].write_text(
            f"SETUP={name}\nHPCAGENT_BENCH_RECORD_SETUP={name}\nHPCAGENT_BENCH_RECORD_MODEL={model}\n"
            f"INFERENCE_SERVICE_MODEL={model}\nPROBLEMS_FILE={tmp_path / name}.jsonl\n"
            "AGENT_TIMEOUT_SECONDS=7200\nAGENT_NODES=1\nAGENTS_PER_NODE=2\nJUDGE_NODES=1\n"
        )
    return [str(env) for env in envs]


# Reproducer (never remove): a joint launch of several models was refused ("one job holds one value of ..."), and one
# setup's time limit stood for the problems of all of them (submit_common.sh fuse_by_model)
def test_a_joint_launch_fuses_the_setups_of_each_model(tmp_path: pathlib.Path) -> None:
    setups = (
        ("q-c", "qwen38"),
        ("k-c", "kimik31"),
        ("q-c-a+b", "qwen38"),
        ("d-c", "dsv41flash"),
        ("k-c-a+b", "kimik31"),
    )
    envs = joint_setups(tmp_path, *setups)
    body = (
        f"WAVE_ENVS=({' '.join(envs)}) WAVE_SETUPS=({' '.join(name for name, unused in setups)})\n"
        "WAVE_WALLTIMES=(05:00:00 05:00:00 05:00:00 05:00:00 05:00:00) STAGING_HOURS=3 TIME_LIMIT= JOINT_NAME=mixed\n"
        'fuse_by_model\nprintf "%s\\n" "${WAVE_SETUPS[@]}" "${WAVE_ENVS[@]}" "${WAVE_WALLTIMES[@]}" >lines'
    )
    done = run_bash(tmp_path, body)
    assert done.returncode == 0, done.stderr
    lines = (tmp_path / "lines").read_text().split()
    assert lines[:3] == ["mixed-qwen38", "mixed-kimik31", "d-c"]
    rendered = tmp_path / ".rendered"
    assert lines[3:6] == [str(rendered / "mixed-qwen38/job.env"), str(rendered / "mixed-kimik31/job.env"), envs[3]]
    # Four problems on two agents are two rounds of two hours, after three hours of staging.
    assert lines[6:] == ["07:00:00", "07:00:00", "05:00:00"]
    said = [line for line in done.stdout.splitlines() if line.startswith("joint: ")]
    assert said == [
        "joint: 2 setups (q-c q-c-a+b) as mixed-qwen38, 07:00:00",
        "joint: 2 setups (k-c k-c-a+b) as mixed-kimik31, 07:00:00",
    ]


def test_a_slurm_host_without_squeue_warns_once_and_a_local_host_stays_quiet(tmp_path: pathlib.Path) -> None:
    """No squeue on a Slurm host is not "no queue": warn once, name the host facts and the options; a host with no
    Slurm identity has nothing to say."""
    (tmp_path / "bin").mkdir(exist_ok=True)
    script = "refuse_if_queue_references x; refuse_if_queue_references y"
    slurm = run_common(tmp_path, script, {"SLURM_JOB_ID": "4242"})
    assert slurm.returncode == 0
    assert slurm.stderr.count("a Slurm host without squeue on PATH") == 1
    assert "SLURM_JOB_ID='4242'" in slurm.stderr
    assert "put squeue on PATH" in slurm.stderr and "unset both" in slurm.stderr
    local = run_common(tmp_path, script, {})
    assert local.returncode == 0, local.stderr
    assert local.stderr == ""
