# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The experiment file's image choice names a setup's EDFs: ``resources.image_flavor: native`` moves the agent and
judge EDFs to the -native ones a native build renders (serving stays -latest), ``resources.image_release`` names the
frozen EDF of every role, and a non-base ``resources.hardware`` renames the base's -<hardware>- part."""

import json
import pathlib
import subprocess
import sys

import pytest

from hpcagent_bench import config, run_file
from hpcagent_bench.cluster.env_spec import KEY_OF_NAME, edf_names, freeze_job
from hpcagent_bench.paths import ROOT

CLUSTER = ROOT / "hpcagent_bench" / "cluster"
SETUP_ENV = {
    "HPCAGENT_BENCH_BASE_HARDWARE": "mi300",
    "AMD_CE_ENV": "hpcagent-bench-agent-mi300-latest",
    "JUDGE_CE_ENV": "hpcagent-bench-judge-mi300-mlscale-latest",
    "INFERENCE_CE_ENV": "hpcagent-bench-vllm-mi300-latest",
}


@pytest.mark.parametrize(
    ("hardware", "flavor", "release", "expected"),
    [
        pytest.param(
            "",
            "latest",
            "",
            (
                "hpcagent-bench-agent-mi300-latest",
                "hpcagent-bench-judge-mi300-mlscale-latest",
                "hpcagent-bench-vllm-mi300-latest",
            ),
            id="defaults_change_nothing",
        ),
        pytest.param(
            "",
            "native",
            "",
            (
                "hpcagent-bench-agent-mi300-native",
                "hpcagent-bench-judge-mi300-mlscale-native",
                "hpcagent-bench-vllm-mi300-latest",
            ),
            id="native_moves_agent_and_judge_but_not_serving",
        ),
        pytest.param(
            "",
            "native",
            "v10",
            (
                "hpcagent-bench-agent-mi300-native-v10",
                "hpcagent-bench-judge-mi300-mlscale-native-v10",
                "hpcagent-bench-vllm-mi300-latest-v10",
            ),
            id="release_names_the_frozen_edf_of_every_role",
        ),
        pytest.param(
            "mi200",
            "latest",
            "",
            (
                "hpcagent-bench-agent-mi200-latest",
                "hpcagent-bench-judge-mi200-mlscale-latest",
                "hpcagent-bench-vllm-mi200-latest",
            ),
            id="hardware_renames_the_base_part",
        ),
    ],
)
def test_the_image_choice_names_every_edf(hardware: str, flavor: str, release: str, expected: tuple[str, ...]) -> None:
    names = edf_names(SETUP_ENV, hardware, flavor, release)
    assert (names["AMD_CE_ENV"], names["JUDGE_CE_ENV"], names["INFERENCE_CE_ENV"]) == expected


@pytest.mark.parametrize(
    ("resources", "message"),
    [
        ({"image_flavor": "zen4"}, "image_flavor"),
        ({"image_flavor": "Native"}, "image_flavor"),
        ({"image_release": "latest"}, "image_release"),
    ],
    ids=["unknown-flavor", "flavor-spelling", "release-that-is-no-version"],
)
def test_an_unknown_image_choice_is_refused_by_the_experiment_file(resources: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run_file.Resources.model_validate(resources)


def test_staging_pins_the_named_edfs_into_the_setup_env(tmp_path: pathlib.Path) -> None:
    """submit_common's apply_edfs writes the names into the staged env and leaves every other line alone."""
    env_file = tmp_path / "setup.env"
    env_file.write_text("".join(f"{key}={value}\n" for key, value in SETUP_ENV.items()), encoding="utf-8")
    script = 'source "$1/env_layers.sh" && source "$1/pin_env_kv.sh" && source "$1/submit_common.sh" && apply_edfs "$2"'
    done = subprocess.run(
        ["bash", "-c", script, "bash", str(CLUSTER), str(env_file)],
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/bin:/bin",
            "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
            "CE_IMAGE_FLAVOR": "native",
            "CE_IMAGE_RELEASE": "v10",
        },
    )
    assert done.returncode == 0, done.stderr
    assert env_file.read_text(encoding="utf-8") == (
        "HPCAGENT_BENCH_BASE_HARDWARE=mi300\n"
        "AMD_CE_ENV=hpcagent-bench-agent-mi300-native-v10\n"
        "JUDGE_CE_ENV=hpcagent-bench-judge-mi300-mlscale-native-v10\n"
        "INFERENCE_CE_ENV=hpcagent-bench-vllm-mi300-latest-v10\n"
    )


def test_the_jobs_run_file_names_the_images_the_job_starts(tmp_path: pathlib.Path) -> None:
    """# Reproducer: staging pins the chosen images under the scripts' names after the rendered ``images.edf.*`` keys. The
    run file kept the rendered image, so the engine plan keyed its caches by an image the job did not start."""
    rendered = {config.env_name(KEY_OF_NAME[name]): image for name, image in SETUP_ENV.items() if "CE_ENV" in name}
    pinned = edf_names(SETUP_ENV, "mi300", "native", "v10")
    resolved = tmp_path / "resolved"
    resolved.write_text("".join(f"{k}={v}\n" for k, v in [*rendered.items(), *pinned.items()]), encoding="utf-8")
    run = json.loads(freeze_job(resolved, tmp_path / "job.json").read_text(encoding="utf-8"))
    images = run["config"]["images"]["edf"]
    assert (images["inference"], images["judge"], images["amd"]) == (
        pinned["INFERENCE_CE_ENV"],
        pinned["JUDGE_CE_ENV"],
        pinned["AMD_CE_ENV"],
    )
