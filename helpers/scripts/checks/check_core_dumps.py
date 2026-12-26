# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Require every shell entry point to floor core dumps, soft only.

The floor must be in the script (or in a `core_floor` it sources) because Slurm propagates the
submitter's rlimit. Covers ``*.sbatch``, ``*.sh``, shell shebangs and SBATCH-header emitters.
A non-zero ``ulimit -c`` needs a same-line ``# core-dumps-ok: <reason>`` marker. ``--fix`` inserts
the guard after the header; re-enables and emitters are reported only."""

import argparse
import pathlib
import re
import subprocess
import sys

#: The line every shell entry point must carry, and the comment that says why it is there.
GUARD = "ulimit -c 0"
#: Guard spellings: ``ulimit -c 0``, or ``ulimit -S -c 0`` so the hard limit stays for
#: :func:`hpcagent_bench.core_dumps.keep_for_judge`.
GUARDED = re.compile(r"\bulimit\s+(?:-S\s+)?-c\s+0\b")
#: A launcher may source the ONE floor in site_env.sh (site_dir.sh sources it back) or call it
#: directly instead of spelling another `ulimit -c` that would destroy the hard limit.
SOURCED_FLOOR = re.compile(r"(?:\A|[\n;&|])\s*\.\s+[^\n]*(?:site_env|site_dir)\.sh|^\s*core_floor\b", re.MULTILINE)


def guarded(text: str) -> bool:
    """Whether ``text`` floors the core limit here, or sources the one shared floor."""
    return GUARDED.search(text) is not None or SOURCED_FLOOR.search(text) is not None


BLOCK = """# A core dump lands in the crashing process's CWD (the checkout) and Slurm propagates the
# SUBMITTER's core limit, so the floor has to be set here.
ulimit -c 0
"""

#: Suffixes that are a shell entry point: something a human or a job runs, or sources into one.
SHELL_SUFFIXES = (".sbatch", ".sh")

#: Shell shebang for extensionless entry points such as `agent/hpcagent_agent/bin/hpcagent-bench-tool`.
SHELL_SHEBANG = re.compile(rb"^#!.*\b(?:ba|da|k|z|a)?sh\b")

#: A real submission header always names the job; `#SBATCH` alone also matches prose about it.
EMITTED_HEADER = "#SBATCH --job-name"

#: A ``ulimit -c`` whose operand is anything but 0 -- ``unlimited``, or a block count.
REENABLE = re.compile(r"\bulimit\s+(?:-[A-Za-z]*\s+)*-c\s+(?!0\b)(\S+)")

#: Same-line opt-out for a deliberate core dump, e.g. a probe that gdbs its own core under /tmp.
MARKER = "# core-dumps-ok:"


def repo_root() -> pathlib.Path:
    # Plain-python hook entry (no run_hook.sh env), where hpcagent_bench may be unimportable: no paths import.
    return pathlib.Path(__file__).resolve().parents[3]


def display(path: pathlib.Path) -> str:
    """Repo-relative when it can be, absolute otherwise -- a path argument may sit outside the tree."""
    try:
        return str(path.relative_to(repo_root()))
    except ValueError:
        return str(path)


def tracked(root: pathlib.Path, *globs: str) -> list[pathlib.Path]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", *globs], capture_output=True, text=True, check=False
    ).stdout.split()
    return [root / name for name in out]


def is_shell(path: pathlib.Path) -> bool:
    """A shell entry point by suffix, or by a shebang naming a shell."""
    if path.suffix in SHELL_SUFFIXES:
        return True
    with path.open("rb") as handle:
        return SHELL_SHEBANG.match(handle.readline(256)) is not None


def shell_scripts(paths: list[str]) -> list[pathlib.Path]:
    """Return filtered shell entry points, or every tracked shell entry point with no paths.

    With no paths, reads the first line of every tracked file to find extensionless scripts."""
    candidates = [pathlib.Path(p) for p in paths] if paths else tracked(repo_root())
    return [p for p in candidates if p.is_file() and is_shell(p)]


def emitters(paths: list[str]) -> list[pathlib.Path]:
    """Return ``.py``/``.sh`` files containing an emitted SBATCH header (never a quoted doc)."""
    candidates = [pathlib.Path(p) for p in paths] if paths else tracked(repo_root(), "*.py", "*.sh")
    found = []
    for path in candidates:
        if path.suffix not in (".py", ".sh") or not path.is_file() or path.name == pathlib.Path(__file__).name:
            continue
        if EMITTED_HEADER in path.read_text(encoding="utf-8", errors="ignore"):
            found.append(path)
    return found


def reenabled(path: pathlib.Path) -> list[tuple[int, str]]:
    """A shell entry point's unmarked ``ulimit -c <non-zero>`` lines: the guard string alone proves nothing."""
    hits = []
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        if REENABLE.search(line) and MARKER not in line:
            hits.append((number, line.strip()))
    return hits


def insertion_point(lines: list[str]) -> int:
    """Return the line index after shebang, leading comments, SBATCH header and leading ``set -``

    Placed after ``set -euo pipefail`` so the first real command keeps its failure semantics."""
    at = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if index == 0 and stripped.startswith("#!"):
            at = 1
        elif not stripped or stripped.startswith(("#", "set -")):
            at = index + 1
        else:
            break
    return at


def report(label: str, offenders: list[pathlib.Path], hint: str) -> None:
    names = "\n  ".join(display(p) for p in offenders)
    print(f"core-dumps: {len(offenders)} {label}:\n  {names}\n{hint}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fix", action="store_true", help="insert the guard instead of only reporting")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()

    offenders, rearmed = [], []
    for path in shell_scripts(args.paths):
        # ``reenabled``/``emitters`` read with errors="ignore"; here the text is also written back
        # under --fix, so surrogateescape keeps bytes the guard never touches exactly as they were.
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
        hits = reenabled(path)
        if hits:
            rearmed.append(path)
            print(f"core-dumps: {display(path)} re-enables core dumps:", file=sys.stderr)
            for number, line in hits:
                print(f"  {number}: {line}", file=sys.stderr)
        if guarded(text):
            continue
        if not args.fix:
            offenders.append(path)
            continue
        lines = text.splitlines(keepends=True)
        at = insertion_point(lines)
        pad = "" if at and not lines[at - 1].strip() else "\n"
        lines.insert(at, pad + BLOCK)
        path.write_text("".join(lines), encoding="utf-8", errors="surrogateescape")
        print(f"core-dumps: added the guard to {display(path)}")

    emitted = [p for p in emitters(args.paths) if not guarded(p.read_text(encoding="utf-8", errors="ignore"))]

    if offenders:
        report(
            "shell script(s) do not disable core dumps",
            offenders,
            "Run: python helpers/scripts/checks/check_core_dumps.py --fix",
        )
    if rearmed:
        report(
            "script(s) re-enable core dumps",
            rearmed,
            f"Set `{GUARD}`, or keep the dump and say why with a same-line `{MARKER} <reason>`.",
        )
    if emitted:
        report(
            "file(s) emit an SBATCH header without the guard",
            emitted,
            f"Add `{GUARD}` to the EMITTED script body (not the emitting file's own header).",
        )
    return 1 if offenders or rearmed or emitted else 0


if __name__ == "__main__":
    raise SystemExit(main())
