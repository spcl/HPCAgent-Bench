# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared output helper for the per-language emitter CLIs: one canonical file per
(kernel, framework), ``<short>_<framework>.<ext>``.

An existing file without :data:`AUTO_MARKER` on its first line is a hand-written override
and is never overwritten; generated files carry the marker and are refreshed on re-run.
"""

import ast
import pathlib

from hpcagent_bench.cache_files import write_atomic
from hpcagent_bench.translators.numpyto_common.naming import short_for

__all__ = [
    "AUTO_MARKER",
    "DACE_MARKERS",
    "assemble_python_module",
    "first_line",
    "generated_text",
    "is_generated",
    "is_override",
    "write_generated",
    "write_python_sibling",
]

#: Token written on the first line of every generated file. Absence of this
#: token (and of the DaCe emitter's marker below) in an existing file marks it a
#: hand-written override.
AUTO_MARKER = "hpcagent_bench-autogen"

#: The line-1 docstring ``numpyto_c.dace.emit`` stamps on a DaCe program: a file carrying it is generated.
DACE_MARKERS = ("auto-generated from the numpy reference",)


def assemble_python_module(header: str, preamble: str, source: str) -> str:
    """A Python sibling module: ``header`` docstring, ``preamble`` imports, then ``source`` verbatim
    except its ``from __future__`` imports, which move ahead of the preamble (legal only first).
    """
    lines = source.splitlines(keepends=True)
    future = {
        i
        for stmt in ast.parse(source).body
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
        for i in range(stmt.lineno - 1, stmt.end_lineno or stmt.lineno)
    }
    hoisted = "".join(lines[i].rstrip("\n") + "\n" for i in sorted(future))
    rest = "".join(line for i, line in enumerate(lines) if i not in future)
    return header + hoisted + preamble + rest


def first_line(path: pathlib.Path) -> str:
    """The file's first line, or ``""`` if it is empty/unreadable. Reading a
    small prefix is enough: every generator stamps its marker on line 1."""
    try:
        with path.open(errors="ignore") as fh:
            return fh.readline()
    except OSError:
        return ""


def is_generated(out_path: str | pathlib.Path) -> bool:
    """``True`` when ``out_path`` exists and its first line is a generation stamp immediately
    after the comment lead (``# `` / ``// `` / ``! ``), so a docstring merely mentioning the
    marker is not misclassified. The DaCe marker matches as a substring.
    """
    p = pathlib.Path(out_path)
    if not p.exists():
        return False
    first = first_line(p)
    body = first.lstrip()
    for lead in ("#", "//", "!"):
        if body.startswith(lead):
            body = body[len(lead) :].lstrip()
            break
    if body.startswith(AUTO_MARKER):
        return True
    return any(m in first for m in DACE_MARKERS)


def is_override(out_path: str | pathlib.Path) -> bool:
    """``True`` when ``out_path`` exists and is a hand-written override
    (present but with no generator marker on its first line)."""
    p = pathlib.Path(out_path)
    return p.exists() and not is_generated(p)


def write_generated(out_path: str | pathlib.Path, src: str, *, line_comment: str = "# ", source: str = "") -> str:
    """Write ``src`` to ``out_path`` with the auto marker prepended unless a hand-written override
    exists. :param line_comment: comment lead; :param source: originating file name;
    :returns: ``"override"`` or ``"ok"``.
    """
    p = pathlib.Path(out_path)
    if is_override(p):
        return "override"
    write_atomic(p, generated_text(src, line_comment=line_comment, source=source).encode())
    return "ok"


def generated_text(src: str, *, line_comment: str = "# ", source: str = "") -> str:
    """The text :func:`write_generated` writes for ``src``: the marker line, then ``src``."""
    note = (
        f"{line_comment}{AUTO_MARKER} -- generated from {source or 'the numpy reference'}; "
        f"edit the numpy reference and regenerate, or delete this line to keep "
        f"local edits as a hand override.\n"
    )
    return note + src


def write_python_sibling(
    kernel: pathlib.Path, out_dir: pathlib.Path, config: str | None, framework: str, src: str
) -> str:
    """Write ``src`` as the ``<short>[_<config>]_<framework>.py`` sibling of ``kernel``; :func:`write_generated`'s
    status.

    A sparse config names a distinct sub-benchmark (spmv_csr vs spmv_csc), so the filename carries the
    layout tag.
    """
    short = short_for(kernel)
    base = f"{short}_{config}" if config else short
    name = f"{base}_{framework}.py"
    return write_generated(out_dir / name, src, source=f"{short}_numpy.py")
