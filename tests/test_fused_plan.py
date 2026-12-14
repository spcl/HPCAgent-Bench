# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""cluster/fused_plan.py: one fused job's instances file and allocation."""

import io
import pathlib

import pytest

from hpcagent_bench.cluster import fused_plan


def row(name: str, nodes: int, walltime: str, words: str = "") -> str:
    return f"{name}\t{nodes}\t{walltime}\t/code\t{words}\t/site/.rendered/{name}.env\n"


def test_every_setup_at_once_takes_the_longest_walltime() -> None:
    lines = fused_plan.parse([row("a", 5, "19:00:00"), row("b", 3, "10:00:00")])
    assert fused_plan.allocation(lines, None, None) == (8, 19 * 3600)


def test_max_nodes_queues_the_rest_and_backfills_in_file_order() -> None:
    """On 6 nodes a (5) and c (1) start at once and b (5) waits for a. d (1) is behind b in the file but fits the node
    c frees at 4 h, so it runs 4-6 h. b runs 10-20 h."""
    lines = fused_plan.parse(
        [row("a", 5, "10:00:00"), row("b", 5, "10:00:00"), row("c", 1, "04:00:00"), row("d", 1, "02:00:00")]
    )
    assert fused_plan.makespan(lines, 6) == 20 * 3600


def test_a_setup_wider_than_the_allocation_is_refused() -> None:
    with pytest.raises(SystemExit, match="a need more than the allocation's 4 nodes"):
        fused_plan.allocation(fused_plan.parse([row("a", 5, "01:00:00")]), 4, None)


def test_a_makespan_past_the_time_limit_is_refused() -> None:
    lines = fused_plan.parse([row("a", 5, "19:00:00"), row("b", 5, "19:00:00")])
    with pytest.raises(SystemExit, match="take 38:00:00, past the 23 h time limit"):
        fused_plan.allocation(lines, 5, 23)


def test_each_line_carries_its_walltime_as_its_start_floor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A setup never starts without its whole wall clock: launch_fused.sbatch drops it instead. Its own words (the
    frozen tree's interpreter) follow."""
    monkeypatch.setattr("sys.stdin", io.StringIO(row("a", 2, "1-01:00:00", "HPCAGENT_BENCH_HOST_PYTHON=/code/py")))
    assert fused_plan.main([str(tmp_path / "instances.txt"), "--max-hours", "48"]) == 0
    assert (tmp_path / "instances.txt").read_text() == (
        "a 2 /code FUSED_LINE_MIN_LEFT=90000 HPCAGENT_BENCH_HOST_PYTHON=/code/py /site/.rendered/a.env\n"
    )
    assert capsys.readouterr().out == "nodes=2\ntime=25:00:00\n"
