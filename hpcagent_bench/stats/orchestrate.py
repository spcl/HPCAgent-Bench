# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-figure failure isolation for a command that draws several figures.

One bad figure must not stop the others: each builder runs on its own, a failure is logged with its name, and the
command exits non-zero if any failed. Nothing is swallowed into a partial figure.
"""

import logging
import pathlib
from collections.abc import Callable, Mapping

__all__ = ["LOG", "run", "run_or_exit"]

LOG = logging.getLogger(__name__)


def run(builders: Mapping[str, Callable[[], pathlib.Path]]) -> tuple[list[pathlib.Path], list[str]]:
    """Call every builder, returning ``(written paths, failed names)`` in input order. A builder that raises is
    logged as ``FAILED: <name>: <error>`` and its neighbours still run."""
    written: list[pathlib.Path] = []
    failed: list[str] = []
    for name, build in builders.items():
        try:
            written.append(build())
        except Exception as exc:  # one figure's failure is isolated; the error is logged, not hidden
            failed.append(name)
            LOG.error("FAILED: %s: %s", name, exc)
    return written, failed


def run_or_exit(builders: Mapping[str, Callable[[], pathlib.Path]]) -> list[pathlib.Path]:
    """As :func:`run`, raising ``SystemExit(1)`` when any figure failed so the CLI reports the failure."""
    written, failed = run(builders)
    if failed:
        raise SystemExit(f"{len(failed)} figure(s) failed: {', '.join(failed)}")
    return written
