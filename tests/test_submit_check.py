# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What stops a submission is reported whole, and by the dry run already."""

import pathlib
import subprocess

import pytest
from hpcagent_agent.judge_key import JUDGE_KEY_ENV, PUBLIC_DEV_KEY

from hpcagent_bench import config
from hpcagent_bench.cluster import submit_check
from hpcagent_bench.harness import hidden_seeds
from tests.env_render import rendered
from tests.test_submit_waves import run_bash

#: An account and GPUs per node: the job options no system names.
OPTIONS = {"SBATCH_ACCOUNT": "project", "HPCAGENT_BENCH_JOB_GPUS_PER_NODE": "4"}


@pytest.fixture
def checkout(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository whose submodule folder is empty."""
    root = tmp_path / "checkout"
    (root / "third_party" / "KernelBench").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitmodules").write_text('[submodule "k"]\n\tpath = third_party/KernelBench\n')
    return root


# Reproducer (never remove): a dry run said "prepared fused job" of a job whose submission was then refused for the
# judge key, and after that was fixed for an empty submodule (submit_common.sh submit_fused)
def test_a_dry_run_names_everything_a_submission_refuses(tmp_path: pathlib.Path, checkout: pathlib.Path) -> None:
    env = tmp_path / "setup.env"
    env.write_text("SETUP=a\n")
    done = run_bash(
        tmp_path,
        f"WAVE_ENVS=({env}) FUSED_NODE_COUNT=3 FUSED_TIME=04:30:00\nsubmit_fused '' ''",
        HPCAGENT_BENCH_REPO=str(checkout),
        SBATCH_ACCOUNT="",
    )
    assert done.returncode == 0, done.stderr
    assert "prepared fused job (3 nodes, 04:30:00) -- not submitted" in done.stdout
    reasons = [line for line in done.stderr.splitlines() if line.startswith("refusing to submit: ")]
    for reason in ("third_party/KernelBench is empty", "no account", f"{JUDGE_KEY_ENV} is not set"):
        assert any(reason in line for line in reasons), done.stderr
    assert "dry run: --submit is refused until every line above is fixed" in done.stderr


@pytest.mark.parametrize(("where", "refused"), [("env", True), ("joint", True), ("nowhere", False)])
def test_only_a_recording_setup_needs_a_key_of_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, where: str, refused: bool
) -> None:
    monkeypatch.setenv(JUDGE_KEY_ENV, PUBLIC_DEV_KEY)
    monkeypatch.delenv(hidden_seeds.PUBLIC_OK_ENV)
    records = f"{config.env_name('record.enabled')}=true"
    setups = tmp_path / "setups.json"
    setups.write_text(f'{{"a": {{"env": ["{records if where == "joint" else ""}"]}}}}')
    env = tmp_path / "job.env"
    env.write_text(f"SETUPS_FILE={setups}\n{records if where == 'env' else ''}\n")
    found = submit_check.refusals(tmp_path, None, [env], OPTIONS)
    assert [("published development key" in reason) for reason in found] == [True] * refused


def test_a_submission_bills_no_root_account(tmp_path: pathlib.Path) -> None:
    found = submit_check.refusals(tmp_path, None, [], OPTIONS | {"SBATCH_ACCOUNT": "root"})
    assert ["account root is not a project account" in reason for reason in found] == [True]


#: A hosted setup's staged lines. No address: a site keeps it in its own ``experiments.yaml``.
HOSTED = {
    "INFERENCE_SOURCE": "service",
    "INFERENCE_NODES": "0",
    "INFERENCE_SERVICE_PROVIDER": "p",
    "INFERENCE_SERVICE_MODEL": "m",
    "INFERENCE_SERVICE_TIER": "t",
    "INFERENCE_SERVICE_API": "openai",
    "INFERENCE_SERVICE_AUTH": "bearer",
    "INFERENCE_SERVICE_KEY_ENV": "POOL_API_KEY*",
}


def hosted_reasons(tmp_path: pathlib.Path, setups: dict[str, dict[str, str]], **environ: str) -> dict[str, str]:
    """Setup name -> why the end of a dry run says its submission is refused."""
    envs = []
    for name, over in setups.items():
        envs.append(tmp_path / f"{name}.env")
        envs[-1].write_text("".join(f"{key}={value}\n" for key, value in ({"SETUP": name} | HOSTED | over).items()))
    words = " ".join(map(str, envs))
    done = run_bash(
        tmp_path, f"WAVE_ENVS=({words}) FUSED_NODE_COUNT=3 FUSED_TIME=04:30:00\nsubmit_fused '' ''", **environ
    )
    assert done.returncode == 0, done.stderr
    assert not any(value in done.stdout + done.stderr for name, value in environ.items() if name.endswith(KEY_NAMES))
    lines = [line.removeprefix("refusing to submit: ").split(": ", 1) for line in done.stderr.splitlines()]
    return {line[0]: line[1] for line in lines if line[0] in setups}


KEY_NAMES = ("_KEY", "_KEY_1")


# Reproducer (never remove): a dry run listed no missing endpoint or key of a hosted setup, whose job then stopped in
# its allocation ("a service setup must set INFERENCE_SERVICE_BASE_URL", Tactics dry runs on 87a8ebdd61)
def test_a_hosted_setup_without_its_endpoint_or_key_is_refused_by_variable_name(tmp_path: pathlib.Path) -> None:
    url = {"INFERENCE_SERVICE_BASE_URL": "https://pool.example.org/v1"}
    reasons = hosted_reasons(
        tmp_path,
        {
            "nothing": {},
            "no-url": {"INFERENCE_SERVICE_KEY_ENV": "ONE_API_KEY"},
            "no-key": url,
            "ready": url | {"INFERENCE_SERVICE_KEY_ENV": "ONE_API_KEY"},
            "served": {"INFERENCE_SOURCE": "node"},
        },
        ONE_API_KEY="sk-one-c4n4ry",
    )
    assert set(reasons) == {"nothing", "no-url", "no-key"}
    where = "INFERENCE_SERVICE_BASE_URL (inference.service.base_url)"
    assert where in reasons["nothing"] and "no POOL_API_KEY or POOL_API_KEY_<n> is set" in reasons["nothing"]
    assert where in reasons["no-url"] and "API_KEY" not in reasons["no-url"]
    assert "POOL_API_KEY" in reasons["no-key"] and "BASE_URL" not in reasons["no-key"]


def test_a_submission_reads_the_keys_file_its_job_reads(
    tmp_path: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The second key ends in one ``=``, which ``IFS='=' read`` dropped. ``tmp_path`` is the site folder, where a keys file
    is refused."""
    keys = tmp_path_factory.mktemp("home") / "keys.env"
    keys.write_text("export POOL_API_KEY='sk-pool-c4n4ry'\nPOOL_API_KEY_1=c4n4ry-padded=\n")
    keys.chmod(0o400)
    hosted = {"pool": {"INFERENCE_SERVICE_BASE_URL": "https://pool.example.org/v1"}}
    assert hosted_reasons(tmp_path, hosted, INFERENCE_SERVICE_KEYS_FILE=str(keys)) == {}
    keys.chmod(0o444)
    refused = hosted_reasons(tmp_path, hosted, INFERENCE_SERVICE_KEYS_FILE=str(keys))
    assert "is readable by others" in refused["pool"]


# Reproducer (never remove): an address that only the submitting shell exported passed every check and never reached the
# proxies, whose empty api_base falls back to another provider's address, with the keys of this one (protocol.yaml service)
def test_an_exported_address_does_not_stand_in_for_the_model_blocks(tmp_path: pathlib.Path) -> None:
    env = tmp_path / "hosted.env"
    env.write_text(rendered("experiment:oss120bhosted") + "SETUP=hosted\n")
    done = run_bash(
        tmp_path,
        f"ask_service {env} --check-network",
        SCRATCH=str(tmp_path),
        FX_API_KEY="sk-fx-c4n4ry",
        INFERENCE_SERVICE_BASE_URL="https://exported.example.org/v1",
    )
    assert done.returncode == 1
    assert "a service setup must set INFERENCE_SERVICE_BASE_URL (inference.service.base_url)" in done.stderr


# Reproducer (never remove): two setups on one key started more agents than it serves, and a whole line held its nodes and
# waited for the other (submit_common.sh report_key_demand)
def test_a_launch_says_when_its_setups_start_more_agents_than_their_keys_serve(tmp_path: pathlib.Path) -> None:
    pool = {"INFERENCE_SERVICE_BASE_URL": "https://pool.example.org/v1", "AGENT_NODES": "2", "AGENTS_PER_NODE": "8"}
    capped = pool | {config.env_name("inference.service.key_parallel"): "10"}
    setups = {
        "a": capped,
        # Another variable, the same key.
        "b": capped | {"INFERENCE_SERVICE_KEY_ENV": "ALIAS_API_KEY"},
        "alone": capped | {"INFERENCE_SERVICE_KEY_ENV": "OTHER_API_KEY*"},
        "uncapped": pool,
        "no-key": capped | {"INFERENCE_SERVICE_KEY_ENV": "UNSET_API_KEY"},
        "served": {"INFERENCE_SOURCE": "node"},
    }
    envs = []
    for name, over in setups.items():
        envs.append(str(tmp_path / f"{name}.env"))
        text = "".join(f"{key}={value}\n" for key, value in ({"SETUP": name} | HOSTED | over).items())
        pathlib.Path(envs[-1]).write_text(text)
    keys = {"POOL_API_KEY": "sk-1", "POOL_API_KEY_1": "sk-2", "ALIAS_API_KEY": "sk-1"}
    keys |= {"OTHER_API_KEY": "sk-3", "OTHER_API_KEY_1": "sk-4"}
    done = run_bash(tmp_path, f"WAVE_ENVS=({' '.join(envs)})\nreport_key_demand", **keys)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "keys: a, b start 32 agents at once on keys that serve 20 (inference.service.key_parallel): 12 hold their nodes "
        "and wait"
    ]
