# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The sharded job scripts (grade-under.sbatch, prepare.sbatch) and baseline.sbatch under stand-in ``srun``,
``scontrol`` and ``lscpu``: one step per shard, each placed where a task of one N-task step would run, re-deriving
its own thread limit, and no shard or column stopping another."""

import json
import os
import pathlib
import subprocess

import pytest

from hpcagent_bench import paths
from hpcagent_bench.cluster import jobs
from hpcagent_bench.harness import judge_scheduler, native_slot
from tests.bash_stub import bash_stub

REPO = paths.ROOT
CLUSTER = REPO / "hpcagent_bench" / "cluster"

#: Two sockets of four cores, two threads each: CPU c is core c % 8's sibling when c >= 8.
LSCPU = "\n".join(["# CPU,CORE,SOCKET", *(f"{cpu},{cpu % 8},{(cpu % 8) // 4}" for cpu in range(16))])

#: A whole-node thread limit the batch shell exports (env.sh), which no step may keep.
BATCH_THREAD_LIMIT = "999"


def run_job(
    tmp_path: pathlib.Path,
    script: str,
    *args: str,
    failing: str = "",
    ending: str = "exit 0",
    lscpu: str = LSCPU,
    scontrol: str = "echo nodeA; echo nodeB",
    srun_help: str = "--oom-kill-step",
    **extra_env: str,
) -> subprocess.CompletedProcess[str]:
    """``script args`` with 4 tasks of 2 cores on 2 nodes under stubs: ``srun`` logs its options to ``srun.log`` and
    runs its command; the interpreter logs its argv and launch environment to ``steps/<n>`` and exits 3 when its
    argv contains ``failing``."""
    stubs = tmp_path / "bin"
    steps = tmp_path / "steps"
    steps.mkdir()
    bash_stub(
        stubs,
        "srun",
        f'[[ "$1" == --help ]] && {{ echo "{srun_help}"; exit 0; }}\n'
        f'opts=(); while [[ "$1" == --* ]]; do opts+=("$1"); shift; done\necho "${{opts[*]}}" >>{tmp_path}/srun.log\n'
        'exec "$@"',
    )
    bash_stub(stubs, "scontrol", scontrol)
    bash_stub(stubs, "lscpu", f"cat <<'EOF'\n{lscpu}\nEOF")
    bash_stub(
        stubs,
        "python",
        f'log=$(mktemp {steps}/step.XXXXXX)\necho "argv $*" >"$log"\necho "threads ${{OMP_THREAD_LIMIT:-}}" >>"$log"\n'
        f'echo "cpus ${{SLURM_CPUS_PER_TASK:-}}" >>"$log"\n'
        f'echo "stack $(ulimit -S -s) $(ulimit -H -s)" >>"$log"\n'
        f'[[ -n "{failing}" && "$*" == *"{failing}"* ]] && exit 3\n{ending}',
    )
    environ = {
        **{name: value for name, value in os.environ.items() if not name.startswith(("SLURM_", "JUDGE_EDF"))},
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HPCAGENT_BENCH_REPO": str(REPO),
        "HPCAGENT_BENCH_PYTHON": str(stubs / "python"),
        "OMP_THREAD_LIMIT": BATCH_THREAD_LIMIT,
        "SLURM_JOB_ID": "1",
        "SLURM_JOB_NODELIST": "node[A-B]",
        "SLURM_NTASKS": "4",
        "SLURM_CPUS_PER_TASK": "2",
        "SLURM_CPUS_ON_NODE": "16",
        "SLURM_HINT": "nomultithread",
        **extra_env,
    }
    return subprocess.run(
        ["bash", str(CLUSTER / script), *args], cwd=tmp_path, env=environ, capture_output=True, text=True, check=False
    )


def step_logs(tmp_path: pathlib.Path) -> list[dict[str, str]]:
    return [
        dict(line.split(" ", 1) for line in path.read_text().splitlines())
        for path in sorted((tmp_path / "steps").iterdir())
    ]


@pytest.mark.parametrize("srun_help", ["--oom-kill-step", ""], ids=["oom-kill-step", "slurm-without-oom-kill-step"])
def test_grade_under_runs_every_shard_as_its_own_step_with_its_own_thread_limit_where_its_task_would_run(
    tmp_path: pathlib.Path, srun_help: str
) -> None:
    """Shard r of 4 on 2 nodes: node r // 2, GPU slot r % 2, the first thread of the slot's two cores. Every step
    survives a dead sibling whatever slurm.conf says (--kill-on-bad-exit=0 --oom-kill-step=0).

    The batch shell's whole-node OMP_THREAD_LIMIT would loosen every graded child's memory cap by the stacks of
    threads the shard does not own; the step re-derives it from its own cores, and reads its core count as its
    shard's, not the node's the --overlap step asks for.

    Slurm before 24.05 (ault's 20.11) rejects --oom-kill-step: an srun that does not list it launches every shard
    without it."""
    done = run_job(
        tmp_path, "grade-under.sbatch", str(tmp_path / "w.jsonl"), str(tmp_path / "out"), srun_help=srun_help
    )
    assert done.returncode == 0, done.stderr
    steps = sorted((tmp_path / "srun.log").read_text().splitlines())
    assert len(steps) == 4
    if not srun_help:
        assert not any("--oom-kill-step" in step for step in steps)
        return
    masks = {"0": "0x3", "1": "0xc"}  # slot 0: cores 0-1 (CPUs 0-1), slot 1: cores 2-3 (CPUs 2-3)
    for shard, node in enumerate(["nodeA", "nodeA", "nodeB", "nodeB"]):
        slot = str(shard % 2)
        step = next(line for line in steps if f"--nodelist={node}" in line and f"mask_cpu:{masks[slot]}" in line)
        assert "--kill-on-bad-exit=0" in step
        assert "--oom-kill-step=0" in step
        assert "--ntasks=1" in step
    argvs = sorted(log["argv"] for log in step_logs(tmp_path))
    assert argvs == [
        f"-m hpcagent_bench job --shard {shard} --shards 4 --slot {shard % 2} grade-under {tmp_path / 'w.jsonl'} "
        f"--out-dir {tmp_path / 'out'}"
        for shard in range(4)
    ]
    owned = str(len(os.sched_getaffinity(0)))
    for log in step_logs(tmp_path):
        assert log["threads"] == owned != BATCH_THREAD_LIMIT
        assert log["cpus"] == "2"
        soft, hard = log["stack"].split()
        assert soft == hard


@pytest.mark.parametrize("facts", ["false", "true"])
def test_a_container_step_keeps_the_cpf_key_configuration(tmp_path: pathlib.Path, facts: str) -> None:
    """A judge container strips the batch environment: the facts choice and DaCe pin reach its cache lookups through
    the step's run file, and a dace checkout the job names is imported ahead of the image's."""
    bash_stub(
        tmp_path / "bin",
        "srun",
        '[[ "$1" == --help ]] && exit 0\n'
        'while [[ "$1" == --* ]]; do shift; done\n'
        "exec env -u HPCAGENT_BENCH_CPF_PREMISES -u HPCAGENT_BENCH_CPF_DACE_COMMIT -u HPCAGENT_BENCH_DACE_CHECKOUT "
        '-u PYTHONPATH "$@"',
    )
    bash_stub(
        tmp_path / "bin",
        "python",
        'printf \'run=%s path=%s argv=%s\\n\' "${HPCAGENT_BENCH_RUN:-}" "${PYTHONPATH:-}" "$*"',
    )
    commit = "0123456789abcdef0123456789abcdef01234567"
    done = subprocess.run(
        ["bash", "-c", f". {CLUSTER / 'job_step.sh'}; JOB_STEP_EDF=container job_step -- probe"],
        env={
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "HPCAGENT_BENCH_IMAGE_PYTHON": str(tmp_path / "bin" / "python"),
            "HPCAGENT_BENCH_CPF_PREMISES": facts,
            "HPCAGENT_BENCH_CPF_DACE_COMMIT": commit,
            "HPCAGENT_BENCH_DACE_CHECKOUT": "/checkouts/dace",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    run, sep, rest = done.stdout.strip().removeprefix("run=").partition(" ")
    assert sep and rest == "path=/checkouts/dace argv=-m hpcagent_bench probe"
    cpf = json.loads(pathlib.Path(run).read_text(encoding="utf-8"))["config"]["cpf"]
    assert (cpf["premises"], cpf["dace_commit"]) == (facts == "true", commit)


def test_an_srun_without_oom_kill_step_launches_every_shard_without_it(tmp_path: pathlib.Path) -> None:
    """Slurm before 24.05 (ault's 20.11) rejects --oom-kill-step and would fail every step."""
    done = run_job(tmp_path, "grade-under.sbatch", str(tmp_path / "w.jsonl"), str(tmp_path / "out"), srun_help="")
    assert done.returncode == 0, done.stderr
    steps = (tmp_path / "srun.log").read_text().splitlines()
    assert len(steps) == 4
    assert not any("--oom-kill-step" in step for step in steps)


@pytest.mark.parametrize(
    ("failing", "signalled"),
    [("--shard 1 ", False), ("--shard ", False), ("", True)],
    ids=["one-failing-shard", "no-surviving-shard", "stopped-before-walltime"],
)
def test_a_failing_prepare_shard_stops_no_other_and_fails_the_job(
    tmp_path: pathlib.Path, failing: str, signalled: bool
) -> None:
    """One rank whose kernel fails exits 1; under KillOnBadExit=1 in one step that killed every rank still
    preparing. Each shard's own step finishes its share, and the job ends nonzero when any shard failed (the waves
    wait on it afterany). Slurm's early signal (--signal in the header) stops the job before the time limit's own
    kill, nonzero too: what is left undone fails the job."""
    if signalled:
        assert "#SBATCH --signal=B:USR1@" in (CLUSTER / "prepare.sbatch").read_text()
        wrapper = tmp_path / "signalled.sh"
        wrapper.write_text(f'bash {CLUSTER / "prepare.sbatch"} "$@" & pid=$!\nsleep 2\nkill -USR1 $pid\nwait $pid\n')
        done = run_job(tmp_path, str(wrapper), "--tag", "llr40", ending="exec >/dev/null 2>&1; sleep 4")
        assert done.returncode != 0
        assert "prepare: FAILED: stopped at the walltime" in done.stderr
        return
    done = run_job(tmp_path, "prepare.sbatch", "--tag", "llr40", "--language", "c", failing=failing)
    assert done.returncode != 0
    if failing == "--shard ":
        return
    # The shards' steps and nothing else: the OpenMP catalog their grades read ships in the image.
    assert len([log for log in step_logs(tmp_path) if "job --shard" in log["argv"]]) == 4
    assert not any("hpcagent_bench.openmp.catalog" in log["argv"] for log in step_logs(tmp_path))
    assert all("--kill-on-bad-exit=0" in line for line in (tmp_path / "srun.log").read_text().splitlines())


def test_a_node_too_small_for_its_shards_is_refused(tmp_path: pathlib.Path) -> None:
    """Two shards of two cores do not fit a node of two cores: refuse, never overlap two shards' cores."""
    small = "\n".join(["# CPU,CORE,SOCKET", "0,0,0", "1,1,0"])
    done = run_job(tmp_path, "grade-under.sbatch", str(tmp_path / "w.jsonl"), str(tmp_path / "o"), lscpu=small)
    assert done.returncode == 2
    assert "fewer than 2 x 2 cores" in done.stderr
    assert not (tmp_path / "srun.log").exists()


def test_a_core_mask_keys_a_core_by_socket_too(tmp_path: pathlib.Path) -> None:
    """lscpu --physical numbering, core ids repeating per socket, must not read socket 1 as SMT siblings of socket 0."""
    per_socket = "\n".join(f"{cpu},{cpu % 4},{cpu // 4}" for cpu in range(8))
    bash_stub(tmp_path / "bin", "lscpu", f"cat <<'EOF'\n{per_socket}\nEOF")
    done = subprocess.run(
        ["bash", "-c", f". {CLUSTER / 'job_step.sh'}; job_step_core_mask 1 4"],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout.strip()) == (0, "0xf0"), done.stderr


def test_a_step_loads_its_runtimes_at_its_widest_domains_cores(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An uneven split, one core of the first NUMA domain and every CPU of the second: the step's team is the second
    domain's physical cores, the count jobs.slot_width takes, so the wide slot's child narrows it rather than being
    refused for a runtime loaded at the first domain's one core."""
    domains = [sorted(cpus) for cpus in judge_scheduler.node_cpus().values() if cpus]
    if len(domains) < 2:
        pytest.skip("needs two NUMA domains")
    cpus = {domains[0][0], *domains[1]}
    bash_stub(tmp_path / "bin", "python", 'echo "${OMP_NUM_THREADS:-}"')
    step = f'. {CLUSTER / "job_step.sh"}; bash -c "${{JOB_STEP_SCRIPT}}" _'
    done = subprocess.run(
        ["taskset", "-c", ",".join(map(str, sorted(cpus))), "bash", "-c", step],
        env={**os.environ, "JOB_STEP_PYTHON": str(tmp_path / "bin" / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: cpus)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(jobs.slot_width()) == str(len(native_slot.grading_cpus(None)) - 1)


@pytest.mark.parametrize("shape", [{}, {"JUDGE_GANG_NODES": "2"}], ids=["shards", "gangs"])
def test_a_node_list_scontrol_could_not_read_ends_the_job_nonzero(
    tmp_path: pathlib.Path, shape: dict[str, str]
) -> None:
    """An empty list read as 0 % JUDGE_GANG_NODES == 0: zero gangs, nothing graded, exit 0."""
    work = (str(tmp_path / "w.jsonl"), str(tmp_path / "o"))
    done = run_job(tmp_path, "grade-under.sbatch", *work, scontrol="exit 1", **shape)
    assert done.returncode == 2, done.stderr
    assert "0 nodes" in done.stderr
    assert not (tmp_path / "srun.log").exists()


def test_a_failed_baseline_begin_or_finish_does_not_stop_the_next_column(tmp_path: pathlib.Path) -> None:
    """``set -e`` ended the sweep at the first column whose begin or finish step failed; every column runs, a
    column whose begin failed is skipped (its earlier rows were not dropped), and the job ends nonzero."""
    stubs = tmp_path / "bin"
    bash_stub(stubs, "srun", 'while [[ "$1" == --* ]]; do shift; done\nexec "$@"')
    fails = '[[ "$*" == *"--column numba "*"--phase begin"* || "$*" == *"--column cc "*"--phase finish"* ]] && exit 1'
    python = bash_stub(stubs, "python", f'echo "$*" >>{tmp_path / "ran"}\n{fails}\nexit 0')
    environ = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "BASELINE_COLUMNS": "numba cc dace_cpu_canon",
        "HPCAGENT_BENCH_PYTHON": str(python),
        "HPCAGENT_BENCH_REPO": str(REPO),
        "SLURM_JOB_ID": "1",
    }
    done = subprocess.run(
        ["bash", str(CLUSTER / "baseline.sbatch"), str(tmp_path / "out"), "--tag", "llr40"],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    ran = [
        (line.split("--column ")[1].split()[0], line.split("--phase ")[1].split()[0])
        for line in (tmp_path / "ran").read_text().splitlines()
        if "--column " in line
    ]
    assert ran == [
        ("numba", "begin"),
        ("cc", "begin"),
        ("cc", "run"),
        ("cc", "finish"),
        ("dace_cpu_canon", "begin"),
        ("dace_cpu_canon", "render"),
        ("dace_cpu_canon", "run"),
        ("dace_cpu_canon", "finish"),
    ]


def test_a_job_scripts_path_flags_are_made_absolute_in_either_spelling(tmp_path: pathlib.Path) -> None:
    """job_step_paths: the value of a named path flag, as ``--flag value`` or ``--flag=value``, becomes absolute (a
    container step starts in the image's workdir); every other word passes unchanged."""
    script = (
        f". {CLUSTER / 'job_step.sh'}\n"
        "job_step_paths --kernels-file --opt -- --kernels-file k.txt --opt=o.yaml --preset S --tag=llr40\n"
        'printf "%s\\n" "${JOB_STEP_ARGS[@]}"'
    )
    done = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "--kernels-file",
        str(tmp_path / "k.txt"),
        "--opt",
        str(tmp_path / "o.yaml"),
        "--preset",
        "S",
        "--tag=llr40",
    ]


def test_a_baseline_column_step_is_a_job_step_launch_with_absolute_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A column's kernels run on the image's interpreter, so each step is a job_step launch (in the judge image under
    JUDGE_EDF): ``-m hpcagent_bench job baseline``, the stack at its hard limit, the thread limit the step's own, a dead
    task taking no other down. A relative ``--kernels-file`` is made absolute, since a container step starts in the
    image's workdir. No step writes the OpenMP catalog: the image carries it."""
    monkeypatch.setenv("BASELINE_COLUMNS", "dace_cpu_canon")
    # An exported terminal width must not hijack the column list: COLUMNS is bash's own name for it.
    monkeypatch.setenv("COLUMNS", "137")
    done = run_job(tmp_path, "baseline.sbatch", str(tmp_path / "out"), "--kernels-file", "kernels.txt", "--preset", "S")
    assert done.returncode == 0, done.stderr
    logs = step_logs(tmp_path)
    assert not any("hpcagent_bench.openmp.catalog" in log["argv"] for log in logs)
    column = f"-m hpcagent_bench job baseline --column dace_cpu_canon --out-root {tmp_path / 'out'}"
    selection = f"--kernels-file {tmp_path / 'kernels.txt'} --preset S"
    assert sorted(log["argv"] for log in logs if "job baseline" in log["argv"]) == sorted(
        [f"{column} --phase {phase} {selection}" for phase in ("begin", "render", "run", "finish")]
    )
    owned = str(len(os.sched_getaffinity(0)))
    for log in logs:
        if "job baseline" in log["argv"]:
            assert log["threads"] == owned != BATCH_THREAD_LIMIT
            soft, hard = log["stack"].split()
            assert soft == hard
    steps = [line for line in (tmp_path / "srun.log").read_text().splitlines() if "--overlap" not in line]
    assert len(steps) == 4
    assert all("--kill-on-bad-exit=0" in line for line in steps)
