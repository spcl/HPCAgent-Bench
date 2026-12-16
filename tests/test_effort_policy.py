# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which reasoning rung a setup runs at, and which one a client that cannot spell it is sent.

A rung is a measured condition, so it has to be decided once, from data, for every model -- not
spelled per model in .env files, where `high` for one model and `xhigh` for another hide that both
are the top of their own ladder. The policy is one rule over a declared ladder, and the clamp a
narrower client needs is the same rule over the part of the ladder that client can spell.
"""

import pathlib
import subprocess
import sys
import types
from collections.abc import Callable, Mapping

import pytest

from tests.fresh_module import DRIVER_DIR, fresh

#: The ``run_config`` fixture: set config keys for this test and its children.
RunConfig = Callable[[Mapping[str, object]], pathlib.Path]

SCRIPT = DRIVER_DIR / "effort.py"
#: A client that types the field as a Literal without ``max``; anything else fails validation.
LITERAL_RUNGS = frozenset({"low", "medium", "high", "xhigh", "none"})


@pytest.fixture(name="effort", scope="module")
def effort_fixture() -> types.ModuleType:
    return fresh("effort")


@pytest.mark.parametrize(
    ("declared", "client_spells_literal", "rung"),
    [
        ("low medium xhigh", False, "xhigh"),  # qwen38: its template accepts no `high` at all
        ("low medium high", False, "high"),  # oss120b: the ladder stops below xhigh
        ("", False, ""),  # qwen38pp: no ladder, so no field
        ("xhigh", False, "xhigh"),
        ("  low   medium   xhigh  ", False, "xhigh"),
        # A client that types the field as a Literal fails validation on a rung outside it, and the episode never
        # starts. The clamp is recorded in harness-end.json because it is a real difference between that setup
        # and the same setup under another harness.
        ("low medium high", True, "high"),  # oss120b: the whole ladder is spellable
        ("low medium xhigh", True, "xhigh"),  # qwen38: the SDK Literal spells xhigh (llm.py:548)
        ("max", True, ""),  # nothing of the ladder is spellable, so no field
    ],
)
def test_the_policy_takes_xhigh_where_a_ladder_has_it_and_its_top_rung_otherwise(
    effort: types.ModuleType, declared: str, client_spells_literal: bool, rung: str
) -> None:
    if client_spells_literal:
        assert effort.for_client(declared, LITERAL_RUNGS) == rung
    else:
        assert effort.resolve(declared) == rung


def test_a_model_with_no_ladder_is_sent_no_field_rather_than_a_guessed_rung(effort: types.ModuleType) -> None:
    """Moonshot documents reasoning_effort as a K3-only field, and a rung sent to a server that has
    none is not ignored -- it is a 400 on every request until the agent gives up."""
    assert effort.resolve("") == ""
    assert effort.for_client("", LITERAL_RUNGS) == ""


def test_an_unknown_policy_refuses_instead_of_falling_back_to_a_rung(effort: types.ModuleType) -> None:
    """A typo in agent.effort_policy that silently resolved to the top rung would report an experiment
    as run at a level nobody chose."""
    with pytest.raises(SystemExit):
        effort.resolve("low medium xhigh", "maximum")


@pytest.mark.parametrize(("ladder", "rung"), [("low medium xhigh", "xhigh"), ("low medium high", "high"), ("", "")])
def test_the_launcher_reads_the_same_rung_off_the_run_file(ladder: str, rung: str, run_config: RunConfig) -> None:
    """The launcher shells out to this module, so the CLI and the import must not drift apart."""
    run_file = run_config({"agent.effort_ladder": ladder})
    done = subprocess.run(
        [sys.executable, "-m", "hpcagent_agent.driver.effort"],
        env={"HPCAGENT_BENCH_RUN": str(run_file), "PYTHONPATH": str(SCRIPT.parents[2]), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == rung
