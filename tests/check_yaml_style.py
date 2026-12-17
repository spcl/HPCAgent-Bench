#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified YAML-style gate for every hpcagent_bench-owned YAML file."""

import argparse
import pathlib
import subprocess

import yaml

REPO = pathlib.Path(__file__).resolve().parent.parent

#: Path fragments whose YAML follows a foreign schema we must not restyle.
SKIP = ("/.github/", "compose")


def owned_yaml() -> list[pathlib.Path]:
    """Every tracked ``*.yaml`` / ``*.yml`` that is hpcagent_bench's own to style (the standalone-scan fallback used
    when no explicit files are given)."""
    out = subprocess.run(["git", "ls-files", "*.yaml", "*.yml"], cwd=REPO, capture_output=True, text=True, check=True)
    return in_scope(out.stdout.split())


def in_scope(rels: list[str]) -> list[pathlib.Path]:
    """Filter candidate repo-relative paths down to the ones this gate owns (drops the third-party-schema
    :data:`SKIP` list)."""
    return [REPO / rel for rel in rels if not any(s in f"/{rel}" for s in SKIP)]


def violations(path: pathlib.Path) -> list[str]:
    """Style problems in ``path`` (empty list == conforms)."""
    text = path.read_text()
    probs: list[str] = []
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as e:
        return [f"does not parse: {str(e).splitlines()[0]}"]
    lines = text.splitlines()
    if not lines or not lines[0].lstrip().startswith("#"):
        probs.append("missing a '#' header comment on line 1")
    for i, line in enumerate(lines, 1):
        if "\t" in line:
            probs.append(f"L{i}: tab character")
        if line != line.rstrip():
            probs.append(f"L{i}: trailing whitespace")
        stripped = line.lstrip(" ")
        # Only STRUCTURAL lines must align to 2 spaces; a comment-only line may be column-aligned to a value
        # (intentional) and is exempt.
        if stripped and not stripped.startswith("#"):
            indent = len(line) - len(stripped)
            if indent % 2:
                probs.append(f"L{i}: odd indent ({indent} spaces)")
    if not text.endswith("\n"):
        probs.append("no final newline")
    if text.endswith("\n\n"):
        probs.append("more than one trailing newline")
    return probs


def fix(path: pathlib.Path) -> bool:
    """Apply the lossless fixes (trailing whitespace, single final newline). Returns ``True`` if the file changed."""
    text = path.read_text()
    fixed = "\n".join(line.rstrip() for line in text.splitlines())
    fixed = fixed.rstrip("\n") + "\n" if fixed else fixed
    if fixed != text:
        path.write_text(fixed)
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix", action="store_true", help="auto-fix trailing whitespace + final newline (lossless)")
    ap.add_argument(
        "files",
        nargs="*",
        help="files to check (default: every tracked owned YAML); pre-commit passes the staged files here",
    )
    args = ap.parse_args(argv)

    # A staged DELETION is still passed as a positional arg by pre-commit; drop paths that no longer exist (the
    # standalone `git ls-files` scan never produces one, so this only matters on the explicit-files branch).
    files = [p for p in in_scope(args.files) if p.is_file()] if args.files else owned_yaml()
    changed = 0
    bad: dict[pathlib.Path, list[str]] = {}
    for f in files:
        if args.fix and fix(f):
            changed += 1
        probs = violations(f)
        if probs:
            bad[f] = probs

    if args.fix:
        print(f"yaml-style: fixed {changed} file(s)")
    for f, probs in sorted(bad.items()):
        print(f"  {f.relative_to(REPO)}:")
        for p in probs:
            print(f"    - {p}")
    print(f"yaml-style: {len(files)} files | {len(bad)} with violations")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
