# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""release.sh dates the pending CHANGELOG section; the gate it runs is lifted from the script and run through bash.

The script cannot run end to end in a unit test (it needs a green main, PyPI credentials and a push), so each test
takes the EXACT heading block out of the script (never retyped) and runs only that against a fixture CHANGELOG.
"""

import datetime
import pathlib
import re
import subprocess
import tomllib

from hpcagent_bench import paths

RELEASE = paths.ROOT / "helpers" / "scripts" / "release.sh"


def changelog_gate() -> str:
    """The heading-selection block of release.sh, exactly as written there."""
    lines = RELEASE.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("if grep -q "))
    stop = next(i for i in range(start, len(lines)) if lines[i] == "fi")
    return "\n".join(lines[start : stop + 1])


def run_gate(directory: pathlib.Path, new: str) -> subprocess.CompletedProcess[str]:
    """The lifted gate with ``new`` set, in a directory holding a fixture CHANGELOG.md (``die`` is harness
    scaffolding: the script defines it above the lifted block)."""
    script = f'die() {{ echo "release.sh: $*" >&2; exit 1; }}\nnew={new}\n{changelog_gate()}'
    return subprocess.run(
        ["bash", "-c", script],
        cwd=directory,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def write_changelog(directory: pathlib.Path, heading: str) -> None:
    (directory / "CHANGELOG.md").write_text(f"# Changelog\n\n{heading}\n\n- pending.\n", encoding="utf-8")


def test_unreleased_heading_is_dated_to_the_next_patch(tmp_path: pathlib.Path) -> None:
    """``## Unreleased`` becomes the dated next-patch section (today this checkout's release would die without it)."""
    write_changelog(tmp_path, "## Unreleased")
    assert run_gate(tmp_path, "1.0.7").returncode == 0
    heading = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()[2]
    assert heading == f"## 1.0.7 ({datetime.date.today().isoformat()})"


def test_staged_versioned_heading_is_dated(tmp_path: pathlib.Path) -> None:
    """The previously required ``## X.Y.Z (unreleased)`` staging still releases."""
    write_changelog(tmp_path, "## 1.0.7 (unreleased)")
    assert run_gate(tmp_path, "1.0.7").returncode == 0
    heading = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()[2]
    assert heading == f"## 1.0.7 ({datetime.date.today().isoformat()})"


def test_neither_heading_dies_naming_both(tmp_path: pathlib.Path) -> None:
    """No pending section fails the gate with the two accepted spellings."""
    write_changelog(tmp_path, "## 1.0.6 (2026-12-07)")
    done = run_gate(tmp_path, "1.0.7")
    assert done.returncode != 0
    assert "## Unreleased" in done.stderr and "## 1.0.7 (unreleased)" in done.stderr


# Reproducer: release.sh dates the top heading to ``## X.Y.Z (YYYY-MM-DD)`` on the release commit itself; rejecting
# that heading made tag CI (v1.1.0 run 49169175908) fail unit[1] and skip the HF dataset release push.
def test_checkout_changelog_has_a_releasable_top_section() -> None:
    """The repo's own CHANGELOG opens with a heading the gate accepts (or the dated heading of the current release
    commit itself), so neither a tagged release commit nor the next release dies there."""
    with (paths.ROOT / "pyproject.toml").open("rb") as handle:
        old = tomllib.load(handle)["project"]["version"]
    major, minor, patch = (int(part) for part in old.split("."))
    # release.sh releases an untagged version as written, else the next patch; CI clones carry no tags, so both pass.
    # On the tagged release commit itself, release.sh has just dated ``## {old} (YYYY-MM-DD)``.
    staged = (f"## {old} (unreleased)", f"## {major}.{minor}.{patch + 1} (unreleased)", "## Unreleased")
    top = next(
        line
        for line in (paths.ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("## ")
    )
    released = bool(re.fullmatch(rf"## {re.escape(old)} \(\d{{4}}-\d{{2}}-\d{{2}}\)", top))
    assert top in staged or released, top
