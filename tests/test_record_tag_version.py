# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""hpcagent_bench/cluster/record_identity.sh's record_tag_version(): the frozen version stamp a launcher
appends alongside record_identity's own columns, so two runs of "the same tag name" can be told
apart once the tag's file (experiments/tags/<tag>.yaml) moves between them.

The run itself is already frozen the moment PROBLEMS_FILE is written (every submit-*.sh test in
this suite proves that separately); this is the OTHER half -- pooling two runs by (study,
tag_version) instead of (study) alone must not silently merge two different kernel sets.
"""

import os
import pathlib
import subprocess
import sys

from hpcagent_bench import paths

REPO = paths.ROOT


def run_record_tag_version(tag: str, kernels: str, tmp_path: pathlib.Path) -> subprocess.CompletedProcess[str]:
    if kernels:
        (tmp_path / "tags").mkdir(exist_ok=True)
        (tmp_path / "tags" / "mytag.yaml").write_text(kernels)
    env_file = tmp_path / "env"
    env_file.write_text("EXISTING=1\n")
    script = (
        f'. "{REPO}/hpcagent_bench/cluster/record_identity.sh"; '
        f'record_tag_version "{env_file}" "{tag}"; rc=$?; '
        f'cat "{env_file}"; exit "${{rc}}"'
    )
    env = {
        **os.environ,
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
        "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(tmp_path),
    }
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60, check=False)


def test_a_registered_tag_gets_a_frozen_version_stamp(tmp_path: pathlib.Path) -> None:
    result = run_record_tag_version("mytag", "- kmp\n- dfa\n", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "EXISTING=1" in result.stdout
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("HPCAGENT_BENCH_RECORD_TAG_VERSION=")]
    assert len(lines) == 1, result.stdout
    stamped = lines[0].split("=", 1)[1]
    assert len(stamped) == 12
    # The stamp is byte-identical to calling the python resolver every other consumer uses directly.
    direct = subprocess.run(
        [sys.executable, "-m", "hpcagent_bench.tags", "version", "mytag"],
        capture_output=True,
        text=True,
        env={**os.environ, "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(tmp_path)},
        timeout=60,
        check=True,
    )
    assert stamped == direct.stdout.strip()


def test_a_tag_hpcagent_bench_tags_cannot_resolve_is_refused_not_silently_skipped(
    tmp_path: pathlib.Path,
) -> None:
    """record_tag_version itself always fails loudly for an unresolvable tag; callers that want
    best-effort chain ``|| true`` at the call site -- this function must never swallow the
    failure itself, or a caller that DOES want it fatal could never get that."""
    result = run_record_tag_version("no-such-tag-anywhere", "", tmp_path)
    assert result.returncode == 2
    assert "could not resolve a version" in result.stderr
    assert "EXISTING=1" in result.stdout
    assert "HPCAGENT_BENCH_RECORD_TAG_VERSION" not in result.stdout
