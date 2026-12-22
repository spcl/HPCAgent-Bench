# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch.slurm: the srun argv of every role shape, and the Slurm queries against fake binaries on PATH."""

import datetime
import pathlib
import stat

import pytest

from hpcagent_bench.launch import slurm
from hpcagent_bench.launch.model import Role


def test_service_and_agent_role_steps() -> None:
    inference = slurm.role_step(Role.INFERENCE, ["n1", "n2"], 64)
    assert inference.argv() == [
        "--nodes=2",
        "--ntasks=2",
        "--ntasks-per-node=1",
        "--nodelist=n1,n2",
        "--exclusive",
        "--kill-on-bad-exit=1",
        "--export=ALL",
        "--cpus-per-task=64",
        "--hint=nomultithread",
        "--job-name=hb-inference",
    ]
    # A failed agent node must not take the other agents down.
    assert "--kill-on-bad-exit=0" in slurm.role_step(Role.AGENT, ["n3"], 64).argv()
    judge = slurm.role_step(Role.JUDGE, ["n4"], 2 * 16).argv()
    assert {"--cpus-per-task=32", "--mem-bind=local", "--kill-on-bad-exit=1", "--job-name=hb-judge"} <= set(judge)


def test_colocate_step_binds_its_mask_and_drops_the_job_hint() -> None:
    step = slurm.colocate_step(Role.AGENT, "n1", "0xf0")
    assert step.argv() == [
        "--nodes=1",
        "--ntasks=1",
        "--ntasks-per-node=1",
        "--nodelist=n1",
        "--overlap",
        "--kill-on-bad-exit=0",
        "--export=ALL",
        "--mem=0",
        "--cpus-per-task=4",
        "--cpu-bind=mask_cpu:0xf0",
        "--job-name=hb-agent",
    ]
    assert slurm.without_hint({"SLURM_HINT": "nomultithread", "A": "1"}) == {"A": "1"}


def test_judge_container_step_overlaps_a_held_node_and_old_slurm_caps_memory() -> None:
    step = slurm.judge_container_step("n4", "merge")
    assert step.argv() == [
        "--nodes=1",
        "--ntasks=1",
        "--ntasks-per-node=1",
        "--nodelist=n4",
        "--overlap",
        "--export=ALL",
        "--hint=nomultithread",
        "--job-name=hb-merge",
    ]
    # The cap replaces a colocate step's --mem=0, as the shell's later --mem did.
    capped = slurm.mem_capped(slurm.colocate_step(Role.INFERENCE, "n1", "0x1"), 1000)
    assert [a for a in capped.argv() if a.startswith("--mem=")] == ["--mem=750M"]


def test_step_command_is_one_argv_through_the_trampoline() -> None:
    argv = slurm.step_command(
        slurm.judge_container_step("n1", "validate"),
        ["--container-image=x"],
        ["apptainer", "exec", "img.sif"],
        slurm.trampoline(["-m", "hpcagent_bench.cluster.validate_run", "/run dir"]),
    )
    assert argv[:2] == ["srun", "--nodes=1"]
    assert argv[argv.index("--job-name=hb-validate") + 1 :] == [
        "--container-image=x",
        "apptainer",
        "exec",
        "img.sif",
        "/bin/sh",
        "-c",
        'exec "${HPCAGENT_BENCH_IMAGE_PYTHON:?step outside its container}" "$@"',
        "hb",
        "-m",
        "hpcagent_bench.cluster.validate_run",
        "/run dir",
    ]


def fake(bin_dir: pathlib.Path, name: str, body: str) -> None:
    script = bin_dir / name
    script.write_text(f"#!/bin/bash\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def bin_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    path = tmp_path / "bin"
    path.mkdir()
    monkeypatch.setenv("PATH", f"{path}:/usr/bin:/bin")
    return path


def test_own_steps_by_name_inside_a_fused_slice(bin_dir: pathlib.Path) -> None:
    fake(
        bin_dir,
        "squeue",
        'printf "%s\\n" "7.batch|batch|n1" "7.0|hb-agent|n[1-2]" "7.1|hb-agent|n3" "7.2|hb-judge|n2"',
    )
    fake(bin_dir, "scontrol", '[[ "$3" == "n[1-2]" ]] && printf "n1\\nn2\\n" || printf "%s\\n" "$3"')
    steps = slurm.job_steps("7")
    assert [s.step_id for s in steps] == ["7.0", "7.1", "7.2"]
    assert steps[0].nodes == ("n1", "n2")
    assert slurm.own_step_ids(steps, "hb-agent", None) == ["7.0", "7.1"]
    # A fused child on n1,n2 never signals the other child's agent step on n3.
    assert slurm.own_step_ids(steps, "hb-agent", ["n1", "n2"]) == ["7.0"]
    assert slurm.own_step_ids(steps, None, ["n1", "n2"]) == ["7.0", "7.2"]


def test_job_end_epoch_reads_standard_time_and_refuses_an_unknown_end(bin_dir: pathlib.Path) -> None:
    fake(bin_dir, "squeue", '[[ "$SLURM_TIME_FORMAT" == standard ]] && echo 2026-12-21T10:30:00')
    want = int(datetime.datetime(2026, 12, 21, 10, 30).timestamp())
    assert slurm.job_end_epoch("7") == want
    fake(bin_dir, "squeue", "echo N/A")
    with pytest.raises(slurm.SlurmError, match="'N/A' as the end of job 7"):
        slurm.job_end_epoch("7")
    fake(bin_dir, "squeue", "echo 'slurm_load_jobs error' >&2; exit 1")
    with pytest.raises(slurm.SlurmError, match="exited 1: slurm_load_jobs error"):
        slurm.job_end_epoch("7")


def test_sbatch_retry_retries_transient_errors_only(bin_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
    count = tmp_path / "count"
    fake(
        bin_dir,
        "sbatch",
        f'echo x >>"{count}"\n'
        f'(( $(wc -l <"{count}") < 3 )) && {{ echo "Unable to contact slurm controller" >&2; exit 1; }}\n'
        'echo "42"',
    )
    assert slurm.sbatch_retry(["--parsable", "job.sbatch"], delays_s=(0, 0, 0)).strip() == "42"
    assert count.read_text().count("x") == 3
    fake(bin_dir, "sbatch", 'echo "Invalid account" >&2; exit 1')
    with pytest.raises(slurm.SlurmError, match="Invalid account"):
        slurm.sbatch_retry(["job.sbatch"], delays_s=(0,))


def test_srun_feature_probe(bin_dir: pathlib.Path) -> None:
    fake(bin_dir, "srun", 'echo "      --oom-kill-step     kill the step on OOM"')
    slurm.srun_has_oom_kill_step.cache_clear()
    assert slurm.srun_has_oom_kill_step()
    fake(bin_dir, "srun", 'echo "      --overlap"')
    slurm.srun_has_oom_kill_step.cache_clear()
    assert not slurm.srun_has_oom_kill_step()
    slurm.srun_has_oom_kill_step.cache_clear()
