# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""make_problems.py --select: one problems file for a kernel selection, which may span tracks.

Run as a real subprocess, the way every submit script calls it; the default-exclusion test runs in process, where a
stand-in manifest fact can be set.
"""

import json
import pathlib
import subprocess
import sys

import pytest

from hpcagent_bench import manifest_schema, paths, spec
from hpcagent_bench.cluster import make_problems

REPO = paths.ROOT
SCRIPT = REPO / "hpcagent_bench" / "cluster" / "make_problems.py"
LLR = "loop_level_reasoning/tsvc_2_s235/tsvc_2_s235"
SCICOMP = "scientific_computing/finite_state_machine/kmp/kmp"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONHASHSEED": "0",
        paths.EXPERIMENTS_ENV: str(paths.EXPERIMENTS_DIR),
    }
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env, check=False)


def problems(*args: str) -> list[dict[str, object]]:
    result = run(*args)
    assert result.returncode == 0, result.stderr
    return [json.loads(line) for line in result.stdout.splitlines()]


def test_one_call_spans_two_tracks_with_continuous_ids() -> None:
    """Work dirs are named by id. Two per-track files both start at 0, so their episodes collide
    unless someone renumbers one of them by hand."""
    rows = problems("--select", "tsvc_2_s235", "--select", "kmp", "--language", "c", "--repeat", "2")
    assert [row["id"] for row in rows] == [0, 1, 2, 3]
    assert [row["kernel"] for row in rows] == [LLR, LLR, SCICOMP, SCICOMP]
    assert problems("--select", "kmp,tsvc_2_s235", "--language", "c", "--repeat", "2") == rows
    # --limit counts kernels and keeps their whole repeat.
    limited = problems("--select", "tsvc_2_s235,kmp", "--language", "c", "--repeat", "3", "--limit", "2")
    assert [row["kernel"] for row in limited] == [LLR] * 3 + [SCICOMP] * 3


def test_a_language_the_judge_would_refuse_is_refused_here() -> None:
    result = run("--select", "kmp", "--language", "bogus")
    assert result.returncode == 2
    assert "unknown language 'bogus'" in result.stderr


def test_a_track_given_with_a_selection_still_filters_it() -> None:
    rows = problems("--track", "scientific_computing", "--select", "tsvc_2_s235,kmp", "--language", "c")
    assert [(row["id"], row["kernel"]) for row in rows] == [(0, SCICOMP)]


def test_a_kernels_file_line_may_be_a_selector(tmp_path: pathlib.Path) -> None:
    listing = tmp_path / "kernels.txt"
    listing.write_text("# the llr half\nloop_level_reasoning@fx40  # nine kernels\n")
    rows = problems("--kernels-file", str(listing), "--language", "c")
    assert len(rows) == 9
    assert all(str(row["kernel"]).startswith("loop_level_reasoning/") for row in rows), rows


def test_an_unresolvable_selector_is_fatal_and_named(tmp_path: pathlib.Path) -> None:
    """A stale name that is skipped writes a problems file for fewer kernels than asked, and the
    experiment then reports a number for a set nobody chose."""
    result = run("--select", "kmp,no_such_kernel_xyz", "--language", "c")
    assert result.returncode != 0, result.stdout
    assert not result.stdout, result.stdout
    assert "no_such_kernel_xyz" in result.stderr, result.stderr
    listing = tmp_path / "kernels.txt"
    listing.write_text("kmp\nstale_kernel_xyz  # renamed since\n")
    result = run("--track", "scientific_computing", "--kernels-file", str(listing), "--language", "c")
    assert result.returncode != 0, result.stdout
    assert not result.stdout, result.stdout
    assert "stale_kernel_xyz" in result.stderr, result.stderr


def test_the_legacy_track_and_tag_run_matches_its_selector_spelling() -> None:
    """Every running submit script calls --track/--tag. It must write the same file, and the same
    summary line, as the selector that names the same set."""
    legacy = run("--track", "loop_level_reasoning", "--tag", "fx40", "--language", "c")
    spelled = run("--select", "loop_level_reasoning@fx40", "--language", "c")
    assert legacy.returncode == 0, legacy.stderr + spelled.stderr
    assert spelled.returncode == 0, legacy.stderr + spelled.stderr
    assert legacy.stdout == spelled.stdout
    ids = [json.loads(line)["id"] for line in legacy.stdout.splitlines()]
    assert ids
    assert ids == list(range(len(ids)))
    summary = f"{len(ids)} problems on track 'loop_level_reasoning' tag 'fx40'"
    assert legacy.stderr.splitlines() == [summary], legacy.stderr


#: A graded LLR kernel that stands in for a constant-answer one (no manifest marks its answer constant today).
STAND_IN = "loop_level_reasoning/argmax_with_index/argmax_with_index"


def run_in_process(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> tuple[list[str], str]:
    """``make_problems.main`` in this process with :data:`STAND_IN`'s manifest fact read as ``constant``: the written
    kernels and stderr."""
    fact = manifest_schema.Degenerate(kind="constant", value=0.0)
    monkeypatch.setattr(spec, "degenerate_kernels", lambda: {"argmax_with_index": fact})
    monkeypatch.setattr(sys, "argv", ["make_problems.py", *args])
    assert make_problems.main() == 0
    out, err = capsys.readouterr()
    return [json.loads(line)["kernel"] for line in out.splitlines()], err


def test_a_constant_answer_kernel_is_skipped_by_a_tag_run_and_counted_unless_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``statistics.exclude_degenerate`` (default on): a tag run leaves a kernel whose manifest marks its answer
    constant out and says how many it skipped and which; selecting the kernel by name still writes its problem."""
    kernels, err = run_in_process(monkeypatch, capsys, "--track", "loop_level_reasoning", "--tag", "fx40")
    assert kernels
    assert STAND_IN not in kernels
    assert "skipped 1 kernel(s) whose answer ignores the input (degenerate constant): argmax_with_index;" in err
    kernels, _ = run_in_process(monkeypatch, capsys, "--select", "argmax_with_index", "--language", "c")
    assert kernels == [STAND_IN]
