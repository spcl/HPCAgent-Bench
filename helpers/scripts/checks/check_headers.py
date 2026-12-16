#!/usr/bin/env python
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Enforce the copyright/SPDX header on core Python package files.

Scope: ``hpcagent_bench/`` excluding ``benchmarks/`` and ``translators/``, plus
``helpers/scripts/`` and ``tests/``. A shebang or PEP 263 coding line may precede the two-line
header. Existing headers with another year or author spelling are accepted; ``--fix`` inserts
the canonical 2026 header only when no header is present."""

import argparse
import pathlib
import re
import sys

from hpcagent_bench import paths
from hpcagent_bench.precommit_support import git_tracked

SPDX_LINE = "# SPDX-License-Identifier: GPL-3.0-or-later"
# What --fix writes into a headerless file (the canonical year).
HEADER = (
    "# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.",
    SPDX_LINE,
)
# A header is present when an ETH-Zurich copyright line is immediately followed by the SPDX line.
# Year and author spelling match loosely so existing headers are left untouched.
COPYRIGHT_RE = re.compile(r"^# Copyright \d{4} ETH Zurich and the [\w.-]+ authors\.$")

# Included roots and the sub-prefixes carved back out (their headers are deferred).
SCOPE_PREFIXES = ("hpcagent_bench/", "helpers/scripts/", "tests/")
EXCLUDE_PREFIXES = ("hpcagent_bench/benchmarks/", "hpcagent_bench/translators/")

CODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=]")


def in_scope(rel: str) -> bool:
    posix = rel.replace("\\", "/")
    if not posix.endswith(".py"):
        return False
    if any(posix.startswith(p) for p in EXCLUDE_PREFIXES):
        return False
    return any(posix.startswith(p) for p in SCOPE_PREFIXES)


def prefix_len(lines: list[str]) -> int:
    """Number of leading lines (shebang, then optional coding) the header goes after."""
    idx = 0
    if idx < len(lines) and lines[idx].startswith("#!"):
        idx += 1
    if idx < len(lines) and CODING_RE.match(lines[idx]):
        idx += 1
    return idx


def has_header(lines: list[str]) -> bool:
    idx = prefix_len(lines)
    seg = [line.rstrip("\n") for line in lines[idx : idx + 2]]
    return len(seg) == 2 and COPYRIGHT_RE.match(seg[0]) is not None and seg[1] == SPDX_LINE


def insert_header(path: pathlib.Path) -> bool:
    """Insert the header after any shebang/coding lines. Returns True when it wrote."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if has_header([ln.rstrip("\n") for ln in lines]):
        return False
    idx = prefix_len([ln.rstrip("\n") for ln in lines])
    # Preserve the newline style already used at the insertion point.
    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    block = [line + newline for line in HEADER]
    path.write_text("".join(lines[:idx] + block + lines[idx:]), encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix", action="store_true", help="insert the header in place instead of failing")
    ap.add_argument("files", nargs="*", help="explicit files to check (default: all tracked in-scope .py)")
    args = ap.parse_args(argv)

    candidates = args.files or git_tracked(cwd=paths.ROOT)
    targets = [rel for rel in sorted(set(candidates)) if in_scope(rel) and (paths.ROOT / rel).is_file()]

    offenders = []
    for rel in targets:
        path = paths.ROOT / rel
        if args.fix:
            if insert_header(path):
                offenders.append(rel)
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
            if not has_header(lines):
                offenders.append(rel)

    if args.fix:
        print(f"check-headers: inserted the header into {len(offenders)} of {len(targets)} in-scope file(s)")
        return 0
    if not offenders:
        print(f"check-headers: {len(targets)} in-scope file(s) OK")
        return 0
    print(f"check-headers: {len(offenders)} of {len(targets)} in-scope file(s) missing the copyright/SPDX header:\n")
    for rel in offenders:
        print(f"  {rel}")
    print("\nFix with:  python helpers/scripts/checks/check_headers.py --fix")
    return 1


if __name__ == "__main__":
    sys.exit(main())
