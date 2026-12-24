# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch.slurm: the srun argv of a step, and the Slurm queries against fake binaries on PATH."""

import datetime
import pathlib
import stat

import pytest

from hpcagent_bench.launch import slurm


def test_step_command_is_one_argv_through_the_trampoline() -> None:
    argv = slurm.step_command(
        slurm.SrunStep(nodes=1, job_name="hb-validate"),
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
