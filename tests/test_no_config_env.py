# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""No Python file sets or reads a ``config.yaml`` key through its environment name.

The experiment file is the only configuration channel: a launched process reads its keys from the run file
``$HPCAGENT_BENCH_RUN`` names. A name derived from :data:`hpcagent_bench.config.FIELDS` (``HPCAGENT_BENCH_`` + the
dotted key upper-cased, ``.`` -> ``_``) in a file below is a leftover of the old channel."""

import pathlib
import re

import pytest

from hpcagent_bench import config, paths

#: The Python trees the gate reads.
TREES = ("hpcagent_bench", "agent", "helpers", "tests")

#: Files that may still name a config key's old environment name, each with the reason. The table empties as the
#: launcher, packets and cluster code move to the run file.
ALLOWED: dict[str, str] = {
    "hpcagent_bench/results/migrate.py": "reads and rewrites the env files stored by runs of the old channel",
    "hpcagent_bench/results/owed.py": "reads and writes the launch env file a repair relaunches from",
    "hpcagent_bench/cpf/cache.py": "names the packet-env keys cluster/make_problems.py and baseline.py still read",
    "hpcagent_bench/packets.py": "its env output is the launcher's setup env-file format",
}
#: Folders whose every file is launcher code that still composes env files.
ALLOWED_TREES: dict[str, str] = {
    "hpcagent_bench/cluster/": "the launcher still composes setup env files under the old names",
}
#: Why a test below still spells a key's environment name: it checks the launcher's env files (packets, protocol and
#: site layers, record_identity.sh), a shell script's reading of them, or an env file a past run stored.
LAUNCHER_ENV = "checks the launcher's env-file composition or a shell script reading it"
#: Tests of the launcher's, packets' and shell scripts' env-file names, which still spell the old names.
ALLOWED_TESTS: dict[str, str] = {
    "tests/test_config.py": "checks that an environment variable named after a key sets nothing",
    **dict.fromkeys(
        (
            f"tests/{name}.py"
            for name in (
                "test_agent_container_isolation",
                "test_baseline_db",
                "test_baseline_sweep",
                "test_cluster_launch_scripts",
                "test_code_tree",
                "test_container_launch",
                "test_container_runtime",
                "test_cpf_hints",
                "test_cpf_library_loads",
                "test_cpf_unspecialized",
                "test_display_names",
                "test_env_common_settings",
                "test_env_inventory",
                "test_env_layers",
                "test_experiment_file",
                "test_fused_driver",
                "test_fuse_setups",
                "test_grade_under",
                "test_grading_seal",
                "test_harness_identity",
                "test_inference_service_key_slots",
                "test_inference_service",
                "test_integration_sweep",
                "test_job_chain",
                "test_jobs",
                "test_job_step",
                "test_make_problems",
                "test_materialize_shared",
                "test_ml_submit_records",
                "test_no_hardcoded_paths",
                "test_owed",
                "test_packet_env",
                "test_packets",
                "test_packet_wiring",
                "test_place_single_node",
                "test_prepare_job_generated_cache",
                "test_record_tag_version",
                "test_request_actions",
                "test_results_migrate",
                "test_retune",
                "test_row_identity",
                "test_run_tuner",
                "test_scaling_grade",
                "test_score_inputs",
                "test_skill_applies",
                "test_skill_isolation_matrix",
                "test_skill_reminder",
                "test_submit_pipelines",
                "test_submit",
                "test_submit_waves",
            )
        ),
        LAUNCHER_ENV,
    ),
}


def env_names() -> re.Pattern[str]:
    """One pattern matching any config key's environment name as a whole word."""
    names = sorted((config.env_name(dotted) for dotted in config.FIELDS), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(names) + r")\b")


def python_files() -> list[pathlib.Path]:
    """Every Python file of :data:`TREES`."""
    return sorted(path for tree in TREES for path in (paths.ROOT / tree).rglob("*.py") if ".venv" not in path.parts)


def allowed(relative: str) -> bool:
    """Whether ``relative`` is on the allowlist."""
    return relative in ALLOWED or relative in ALLOWED_TESTS or relative.startswith(tuple(ALLOWED_TREES))


def test_no_file_names_a_config_key_through_its_environment_name() -> None:
    pattern = env_names()
    found: dict[str, list[str]] = {}
    for path in python_files():
        relative = path.relative_to(paths.ROOT).as_posix()
        if relative == "tests/test_no_config_env.py" or allowed(relative):
            continue
        hits = sorted({match[0] for match in pattern.finditer(path.read_text(encoding="utf-8"))})
        if hits:
            found[relative] = hits
    assert not found, "config keys named through their environment names (use config.current() / config.scoped):\n" + (
        "\n".join(f"{relative}: {', '.join(names)}" for relative, names in found.items())
    )


@pytest.mark.parametrize("relative", sorted({*ALLOWED, *ALLOWED_TESTS}))
def test_an_allowlisted_file_still_needs_its_entry(relative: str) -> None:
    """An entry whose file no longer names a config key's environment name is dropped from the table."""
    path = paths.ROOT / relative
    assert path.is_file(), f"{relative} is gone: drop its entry"
    assert env_names().search(path.read_text(encoding="utf-8")), f"{relative} names no config key: drop its entry"
