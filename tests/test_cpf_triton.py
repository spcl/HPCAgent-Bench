# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/triton/cpf_triton.py builds the canonical render and the tile input from one canonicalize."""

import pathlib
import tempfile
from unittest import mock

from helpers.scripts.triton import cpf_triton


# Reproducer: lulesh's Triton generation canonicalized twice (over 20 minutes each) and ran past its 40-minute cell
def test_a_kernel_is_canonicalized_once_for_its_render_and_its_tile_input() -> None:
    from dace.transformation.passes.canonicalize import pipeline

    original = pipeline.canonicalize
    with (
        tempfile.TemporaryDirectory() as work,
        mock.patch.object(pipeline, "canonicalize", autospec=True, side_effect=original) as canonicalize,
    ):
        summary = cpf_triton.dump_kernel("tsvc_2_s271", pathlib.Path(work), 4)

    assert summary["canonical"] == "ok"
    assert "widths" in summary  # the tile input reached VectorizeGPU
    assert canonicalize.call_count == 1
