# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The emit_io write path and its hand-override clobber guard. :func:`numpyto_common.emit_io.write_generated` owns
the single "if a file with the canonical name already exists, use it; otherwise emit" rule."""

import pathlib

import pytest

from hpcagent_bench.translators.numpyto_common.emit_io import AUTO_MARKER, is_generated, is_override, write_generated


def test_writes_to_new_path_and_stamps_marker(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "gemm_cupy.py"
    status = write_generated(out, "print(1)\n", source="gemm_numpy.py")
    assert status == "ok"
    assert out.exists()
    first_line = out.read_text().splitlines()[0]
    # the marker sits right after the comment lead, and names its source.
    assert first_line.startswith("# " + AUTO_MARKER)
    assert "gemm_numpy.py" in first_line
    assert "print(1)" in out.read_text()
    assert is_generated(out)
    assert not is_override(out)
    # a marked (generated) file is not protected: a re-run refreshes it in place
    assert write_generated(out, "print(2)\n", source="gemm_numpy.py") == "ok"
    body = out.read_text()
    assert "print(2)" in body
    assert "print(1)" not in body
    # parent directories are created
    nested = tmp_path / "sub" / "deeper" / "gemm_numba.py"
    assert not nested.parent.exists()
    assert write_generated(nested, "x = 1\n") == "ok"
    assert is_generated(nested)


@pytest.mark.parametrize(
    "original",
    [
        pytest.param("# my own file\nprint('mine')\n", id="ordinary-first-line"),
        pytest.param('"""uses the ' + AUTO_MARKER + ' token"""\ncode = 1\n', id="marker-mentioned-in-docstring"),
    ],
)
def test_hand_override_is_never_clobbered(tmp_path: pathlib.Path, original: str) -> None:
    """The clobber guard: a file present with an ordinary (non-marker) first line is a hand override --
    ``write_generated`` refuses it and leaves the bytes untouched."""
    out = tmp_path / "gemm_numba.py"
    out.write_text(original)
    assert is_override(out)
    assert not is_generated(out)

    status = write_generated(out, "print('GENERATED')\n", source="gemm_numpy.py")
    assert status == "override"
    assert out.read_text() == original  # not a single byte rewritten


def test_the_dace_marker_is_recognized_as_generated(tmp_path: pathlib.Path) -> None:
    """A file stamped by the DaCe emitter (its docstring marker on line 1) is generated, so it is refreshed rather
    than mistaken for a hand override."""
    out = tmp_path / "k_dace.py"
    out.write_text('"""DaCe program auto-generated from the numpy reference by numpyto_c.dace_emit."""\ncode = 1\n')
    assert is_generated(out)
    assert not is_override(out)
    assert write_generated(out, "code = 2\n") == "ok"
    assert "code = 2" in out.read_text()


def test_c_and_fortran_comment_leads(tmp_path: pathlib.Path) -> None:
    c_out = tmp_path / "kernel.c"
    assert write_generated(c_out, "int main(){ return 0; }\n", line_comment="// ") == "ok"
    assert c_out.read_text().splitlines()[0].startswith("// " + AUTO_MARKER)
    assert is_generated(c_out)
    # a marked C file refreshes, it does not clobber-protect.
    assert write_generated(c_out, "int main(){ return 1; }\n", line_comment="// ") == "ok"

    f_out = tmp_path / "kernel.f90"
    assert write_generated(f_out, "end program\n", line_comment="! ") == "ok"
    assert f_out.read_text().splitlines()[0].startswith("! " + AUTO_MARKER)
    assert is_generated(f_out)
