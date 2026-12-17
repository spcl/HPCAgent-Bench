# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent_bench/stats/commands/kernel_speedups.py``: speedup per kernel, compilers and setups over one baseline."""

import pathlib

import pandas as pd
import pytest

from hpcagent_bench import paths
from hpcagent_bench.stats.commands import kernel_speedups as kernel_speedups_command
from tests.sqlite_closing import connect

REPO = paths.ROOT

plot = kernel_speedups_command


def test_a_canon_db_alone_draws_its_columns_over_the_baseline(tmp_path: pathlib.Path) -> None:
    """A canon DB alone: one row per named column, a kernel a column never timed at 1x."""
    canon_db = tmp_path / "canon.db"
    rows = [
        ("numba", "k1", 100.0),
        ("numba", "k2", 200.0),
        ("pluto", "k1", 50.0),
        ("pluto", "k2", 20.0),
        ("dace_cpu", "k1", 10.0),
    ]
    frame = pd.DataFrame([{"run": "r", "column": c, "kernel": k, "median_ms": ms, "validated": 1} for c, k, ms in rows])
    with connect(canon_db) as conn:
        frame.to_sql("canon", conn, index=False)
    out = tmp_path / "figures" / "compilers.pdf"
    written = plot.plot(plot.Options(canon_db=canon_db, canon_columns="pluto,dace_cpu", out=out))
    assert written == (out,)
    assert out.is_file()
    assert out.with_suffix(".png").is_file()
    kernels = pd.read_csv(out.with_name("compilers-kernels.csv"))
    pluto = kernels[kernels.framework == "pluto"].set_index("kernel")["speedup"]
    assert pluto.to_dict() == pytest.approx({"k1": 2.0, "k2": 10.0})
    dace = kernels[kernels.framework == "dace_cpu"].set_index("kernel")["speedup"]
    assert dace["k2"] == pytest.approx(1.0)  # never timed: entered at 1x, not dropped


def test_an_indented_comment_in_a_tag_file_is_not_a_kernel(tmp_path: pathlib.Path) -> None:
    """A phantom kernel would leave every setup incomplete over the tag."""
    tag = tmp_path / "tag.yaml"
    tag.write_text("  # dace_cpu still pending\n[]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no tag kernel named"):
        plot.main(["--tag-file", str(tag), "--out", str(tmp_path / "f.pdf")])
