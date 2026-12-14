# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime modules find their files through their own package (``paths.PACKAGE``, ``paths.TREE``, the agent's
``prompt_blocks.PROMPTS``) or the launcher's ``paths.repo_root()``, never through ``paths.ROOT``: that name is the
checkout's root, which a wheel install does not have. Tests, ``helpers/`` and the docs build may use it."""

import ast
import pathlib

from hpcagent_bench import paths

RUNTIME_TREES = (paths.ROOT / "hpcagent_bench", paths.ROOT / "agent" / "hpcagent_agent")

#: Modules (exact repo-relative paths) that may name ``paths.ROOT``, each with the reason it is dev-only. None today.
ALLOWED: dict[str, str] = {}


def root_uses(path: pathlib.Path) -> list[int]:
    """The lines of ``path`` naming ``paths.ROOT``, or importing ``ROOT`` from ``hpcagent_bench.paths``."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and node.attr == "ROOT" and isinstance(node.value, ast.Name):
            if node.value.id == "paths":
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module == "hpcagent_bench.paths":
            lines += [node.lineno for alias in node.names if alias.name == "ROOT"]
    return lines


def test_runtime_modules_do_not_use_the_checkout_root() -> None:
    found = {
        relative: lines
        for tree in RUNTIME_TREES
        for path in sorted(tree.rglob("*.py"))
        if (relative := path.relative_to(paths.ROOT).as_posix()) not in ALLOWED
        if (lines := root_uses(path))
    }
    assert not found, f"runtime modules use paths.ROOT (use paths.PACKAGE/TREE/repo_root or package resources): {found}"


def test_every_allowed_module_exists_and_still_needs_its_exception() -> None:
    stale = [name for name in ALLOWED if not root_uses(paths.ROOT / name)]
    assert not stale, f"allowlisted modules that no longer use paths.ROOT: {stale}"
