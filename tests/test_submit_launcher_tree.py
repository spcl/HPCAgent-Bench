# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A launcher reads tags, packets and CPF views from the tree it is run from, never another one.

A job runs the tree its launcher lives in (``services.sbatch`` derives ``HPCAGENT_BENCH_REPO`` from its
own location), so a launcher that reads the tag, the packet env or the CPF cache gate from a
different checkout builds a setup env against code the job never runs. Submitting from a pinned
worktree while the live checkout lagged behind it is exactly that case: the gate imported a module the
live tree did not have yet and refused every CPF setup.
"""

import pathlib
import re
import shutil
import subprocess

import pytest

from hpcagent_bench import paths

CLUSTER_DIR = paths.ROOT / "hpcagent_bench" / "cluster"

#: The lines every launcher resolves its tree with: its own directory, then OPT, then the cd into experiments/.
TREE_LINES = re.compile(r"^(CLUSTER_DIR=.*|CHECKOUT=.*|OPT=.*|cd -- .*)$", re.MULTILINE)

LAUNCHERS = sorted(
    path.name for path in CLUSTER_DIR.glob("*.sh") if re.search(r"^OPT=", path.read_text(), re.MULTILINE)
)


def resolved_opt(tmp_path: pathlib.Path, launcher: str, env: dict[str, str]) -> str:
    """OPT as ``launcher``'s own tree lines leave it, run from a copy of the launcher in a fresh tree."""
    lines = TREE_LINES.findall((CLUSTER_DIR / launcher).read_text())
    probe = tmp_path / "repo" / "hpcagent_bench" / "cluster" / launcher
    probe.parent.mkdir(parents=True)
    (tmp_path / "repo" / "experiments").mkdir()
    probe.write_text("\n".join(["set -eu", *lines, 'printf "%s" "${OPT}"']) + "\n")
    bash = shutil.which("bash")
    assert bash is not None
    done = subprocess.run([bash, str(probe)], env=env, capture_output=True, text=True, check=True, cwd=tmp_path)
    return done.stdout


def site(tmp_path: pathlib.Path) -> dict[str, str]:
    """The site directory the launcher's ``cd`` goes to: the probe tree's own experiments/."""
    return {paths.EXPERIMENTS_ENV: str(tmp_path / "repo" / "experiments")}


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_a_launcher_reads_its_own_tree(tmp_path: pathlib.Path, launcher: str) -> None:
    """With OPT unset, OPT is the tree the launcher sits in, not a checkout under SCRATCH."""
    env = {"PATH": "/usr/bin:/bin", "SCRATCH": str(tmp_path / "scratch"), **site(tmp_path)}
    assert resolved_opt(tmp_path, launcher, env) == str(tmp_path / "repo")


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_an_exported_opt_still_wins(tmp_path: pathlib.Path, launcher: str) -> None:
    """A caller that exports OPT (a pinned worktree) keeps its explicit tree."""
    env = {"PATH": "/usr/bin:/bin", "SCRATCH": str(tmp_path / "scratch"), "OPT": "/pinned/tree", **site(tmp_path)}
    assert resolved_opt(tmp_path, launcher, env) == "/pinned/tree"
