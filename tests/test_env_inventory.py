# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The environment-name inventory (helpers/scripts/checks/check_env_vars.py) runs on this tree and measures what the
env cleanup keeps count of."""

import pathlib
import re

import pytest

from hpcagent_bench import paths
from tests.fresh_module import module_at

SCRIPT = paths.ROOT / "helpers" / "scripts" / "checks" / "check_env_vars.py"
COLUMNS = ["# name", "py", "sh", "first_py", "first_sh", "group"]


def test_the_inventory_of_this_tree(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The TSV has the six columns, names the knobs the cleanup tracks with sane read counts, and the F10-scope
    totals in the summary are the counts the script computes -- no historical numbers to drift out of date."""
    check = module_at(SCRIPT)
    py_counts, sh_counts, _, _ = check.inventory([paths.ROOT])
    scoped_py, _, _, _ = check.inventory([paths.ROOT / "hpcagent_bench", paths.ROOT / "agent"])
    distinct = len(scoped_py)
    project = sum(1 for name in scoped_py if check.is_project(name))
    shell_distinct = len(sh_counts)
    out = tmp_path / "env_vars.tsv"
    assert check.main(["--root", str(paths.ROOT), "--out", str(out)]) == 0

    rows = [line.split("\t") for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == COLUMNS
    table = {row[0]: row for row in rows[1:]}
    assert len(table) > 400

    run_dir = table["RUN_DIR"]
    assert 10 <= int(run_dir[1]) <= 20, "the F10 table says RUN_DIR reads 14 times in python"
    assert 60 <= int(run_dir[2]) <= 160, (
        "the F10 table counted RUN_DIR 92 times in shell (123 on 11-20, the launch stamp)"
    )
    assert run_dir[5] == "project"
    assert table["SLURM_JOB_ID"][5] == "vendor"
    for name in ("HPCAGENT_BENCH_RUN", "HPCAGENT_BENCH_REPO"):
        assert int(table[name][1]) + int(table[name][2]) >= 1, f"{name} must appear in the inventory"
        assert table[name][3] or table[name][4], f"{name} must carry a first-read location"

    summary = capsys.readouterr().err
    scoped = re.search(r"the F10 scope\): (\d+) distinct, (\d+) project", summary)
    assert scoped is not None, f"no F10-scope totals in the summary: {summary}"
    assert (int(scoped.group(1)), int(scoped.group(2))) == (distinct, project), summary
    shell = re.search(r"shell, whole tree: (\d+) distinct", summary)
    assert shell is not None
    assert int(shell.group(1)) == shell_distinct, summary


def test_the_project_split_is_prefix_and_name_based() -> None:
    """Vendor stacks and generic shell names are outside the cleanup's moving set; everything else is in it."""
    check = module_at(SCRIPT)
    for name in ("SLURM_JOB_ID", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "UV_INDEX", "LD_LIBRARY_PATH", "PATH"):
        assert not check.is_project(name)
    for name in ("RUN_DIR", "AGENT_EFFORT", "HPCAGENT_BENCH_NCORES", "JUDGE_TIMEOUT_SECONDS", "PROBLEMS_FILE"):
        assert check.is_project(name)
