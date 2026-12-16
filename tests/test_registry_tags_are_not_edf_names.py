# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A registry tag and an EDF name are different namespaces that look alike."""

import subprocess

from hpcagent_bench import paths

REPO = paths.ROOT
IMAGES_ENV = REPO / "containers" / "images" / "images.env"
PROJECT_PREFIX = "hpcagent-bench-"


def _vars_matching(suffix: str) -> dict[str, str]:
    script = f'set -a; SCRATCH=/nonexistent; . "{IMAGES_ENV}"; set +a; env'
    out = subprocess.run(["env", "-i", "/bin/bash", "-c", script], capture_output=True, text=True, check=True).stdout
    found = {}
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.endswith(suffix):
            found[k] = v.strip()
    return found


def test_registry_tags_do_not_carry_the_edf_prefix() -> None:
    tags = _vars_matching("_TAG")
    assert tags, "images.env defined no *_TAG variables"
    wrong = {k: v for k, v in tags.items() if v.startswith(PROJECT_PREFIX)}
    assert not wrong, (
        "these are registry tags, not EDF names, and no such tag is published:\n  "
        + "\n  ".join(f"{k}={v}" for k, v in sorted(wrong.items()))
        + "\nPublished tags name one image each, e.g. agent-amd."
    )
    # The converse, so the two cannot be swapped in the other direction either.
    edfs = _vars_matching("_EDF_LATEST")
    assert edfs, "images.env defined no *_EDF_LATEST variables"
    bare = {k: v for k, v in edfs.items() if not v.startswith(PROJECT_PREFIX)}
    assert not bare, "EDF names must carry the project prefix:\n  " + "\n  ".join(
        f"{k}={v}" for k, v in sorted(bare.items())
    )
