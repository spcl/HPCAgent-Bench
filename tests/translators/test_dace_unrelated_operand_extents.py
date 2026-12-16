# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kept helper combining operands whose extents dace cannot relate is refused, at the operation.

fv3_dycore's ``yppm_flux`` writes ``yflux[:, a:b, :nk] = np.where(..., q_jm1 + ..., ...)`` over ``(nx, ..)`` while ``q``
is declared over a minted ``yppm_flux_extent0``, and examinimd's ``_force_lj_neigh_arrays`` stores ``np.sum(fd, axis=1)``
over a minted extent into ``n_local``. dace solves a minted symbol from its own argument and relates it to nothing else,
so its broadcast check failed on both. A helper whose axes never meet a differently spelled one stays kept."""

import ast

import pytest

from hpcagent_bench import paths
from hpcagent_bench.emit_bridge import bench_info_tempfile
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.translators.numpyto_c.dace.emit import emit_dace
from hpcagent_bench.translators.numpyto_c.dace.helper_calls import unrelated_operand_extents
from hpcagent_bench.translators.numpyto_c.dace.render import RenderedProgram
from hpcagent_bench.translators.numpyto_common.frontend.kernel_ir import build_kernel_ir


def program(params: list[str], body: str) -> RenderedProgram:
    return RenderedProgram(
        name="h",
        params=params,
        body=ast.parse(body).body,
        symbol_names=[],
        symbol_defs=[],
        renames={},
        pinned={},
        needs_complex=False,
    )


def test_a_minted_extent_stored_into_a_differently_spelled_one_is_unrelated() -> None:
    rendered = program(["q: dc_float[h_extent0, 4]", "al: dc_float[nx, 4]"], "al[:, :] = q * 2.0\n")
    assert unrelated_operand_extents(rendered)


def test_equal_spellings_and_a_broadcast_axis_of_one_are_related() -> None:
    same = program(["q: dc_float[h_extent0, 4]", "al: dc_float[h_extent0, 4]"], "al[:, :] = q * 2.0\n")
    one = program(["q: dc_float[h_extent0, 4]", "b: dc_float[1, 4]"], "q[:, :] = q + b\n")
    assert not unrelated_operand_extents(same)
    assert not unrelated_operand_extents(one)


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("fv3_dycore", "extents dace cannot relate"),
        # examinimd's helper is refused first by the captured parameter (``n_owned`` is also spelled by its own
        # descriptors); its minted extent is what ``unrelated_operand_extents`` finds when that refusal does not fire.
        ("examinimd", "already spell"),
    ],
)
def test_the_kept_form_of_a_kernel_combining_a_minted_extent_with_another_is_refused(key: str, reason: str) -> None:
    spec = BenchSpec.load(key)
    numpy_py = paths.BENCHMARKS / spec.relative_path / f"{spec.module_name}_numpy.py"
    with bench_info_tempfile(spec) as bench_info:
        kir = build_kernel_ir(numpy_py, bench_info, None, None, True, False, True)
        with pytest.raises(NotImplementedError, match=reason):
            emit_dace(kir)
