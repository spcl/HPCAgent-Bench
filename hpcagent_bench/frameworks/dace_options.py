# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Opt-in SDFG-pipeline residual shared by the DaCe framework and ``dace emit`` (defaults off).

This module is imported by modules that import dace, so it must never import dace itself."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

__all__ = [
    "DACE_MAXIMAL_ENV",
    "MAXIMAL_FUSION_CAP",
    "DacePipelineOptions",
    "env_flag",
    "from_env",
    "iterate_to_fixpoint",
    "parse_flag",
]

#: Environment flag for the maximal-fusion stage: repeat (FuseMaps, MapCollapse, StateFusionExtended) until the
#: SDFG's hash is stable instead of the fixed two (FuseMaps, MapCollapse) rounds.
DACE_MAXIMAL_ENV = "HPCAGENT_BENCH_DACE_MAXIMAL"

#: Upper bound on maximal-fusion rounds. The fixpoint normally arrives well before this; the cap exists so a
#: pass pair that never settles (a hash that keeps changing without converging) terminates regardless.
MAXIMAL_FUSION_CAP = 8

#: The flag spellings :func:`parse_flag` accepts, lowercased.
TRUTHY = frozenset({"1", "true", "yes", "on"})
FALSY = frozenset({"", "0", "false", "no", "off"})


def parse_flag(text: str | None, *, default: bool = False) -> bool:
    """``text`` as a boolean flag (empty string is off, ``default`` is ``None``); anything else raises."""
    if text is None:
        return default
    lowered = text.strip().lower()
    if lowered in TRUTHY:
        return True
    if lowered in FALSY:
        return False
    raise ValueError(f"invalid boolean flag {text!r}; expected one of {', '.join(sorted(TRUTHY | FALSY))}")


def env_flag(name: str, *, default: bool = False, environ: Mapping[str, str] | None = None) -> bool:
    """:func:`parse_flag` over the value ``name`` is bound to (the process environment unless ``environ``)."""
    return parse_flag((os.environ if environ is None else environ).get(name), default=default)


@dataclass(frozen=True, slots=True)
class DacePipelineOptions:
    """Opt-in pipeline residuals (off by default, keeping the shipped pipeline byte for byte)."""

    #: Fusion to a fixed point instead of the fixed two rounds.
    maximal: bool = False


def from_env(environ: Mapping[str, str] | None = None) -> DacePipelineOptions:
    """The options the environment turns on (:data:`DACE_MAXIMAL_ENV`)."""
    return DacePipelineOptions(maximal=env_flag(DACE_MAXIMAL_ENV, environ=environ))


def iterate_to_fixpoint(round_fn: Callable[[], object], fingerprint_fn: Callable[[], object], *, cap: int) -> int:
    """Run ``round_fn`` until ``fingerprint_fn()`` stops changing, at most ``cap`` rounds; returns rounds run."""
    if cap <= 0:
        return 0
    previous = fingerprint_fn()
    for rounds in range(1, cap + 1):
        round_fn()
        current = fingerprint_fn()
        if current == previous:
            return rounds
        previous = current
    return cap
