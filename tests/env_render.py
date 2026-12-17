# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Base envs rendered the way a submitter stages them (hpcagent_bench/cluster/env_spec.py)."""

import pathlib
import shutil
import types

from hpcagent_bench import paths
from tests.fresh_module import fresh

REPO = paths.ROOT


def load_env_spec() -> types.ModuleType:
    """``hpcagent_bench.cluster.env_spec``, imported anew."""
    return fresh("hpcagent_bench.cluster.env_spec")


env_spec = load_env_spec()

#: Every ``<experiment>:<model>`` a submitter can render.
BASES: tuple[str, ...] = tuple(env_spec.targets())


def rendered(target: str | pathlib.Path) -> str:
    """``target`` (``<experiment>:<model>`` or an env file) flattened: one ``KEY=VALUE`` line per key."""
    return env_spec.as_text(env_spec.render(str(target)))


#: The suite's fixture site (tests/conftest.py names it in HPCAGENT_BENCH_EXPERIMENTS_DIR).
SITE_FIXTURE: pathlib.Path = REPO / "tests" / "data" / "experiments"

#: What a temp copy of the checkout needs to render any base, relative to the checkout (its site files:
#: :func:`copy_site`).
SPEC_INPUTS: tuple[str, ...] = (
    "hpcagent_bench/cluster/env_layers.sh",
    "hpcagent_bench/cluster/env_spec.py",
    "hpcagent_bench/cluster/protocol.yaml",
)


def copy_site(root: pathlib.Path) -> pathlib.Path:
    """The fixture site copied into ``root / "experiments"``, the site directory of a temp checkout; returns it."""
    site = root / "experiments"
    shutil.copytree(SITE_FIXTURE, site, dirs_exist_ok=True)
    return site
