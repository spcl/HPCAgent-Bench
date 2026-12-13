# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The opt-in SDFG-pipeline residual shared by the DaCe framework and the ``dace emit`` command: the
fusion-to-a-fixpoint stage (:data:`DACE_MAXIMAL_ENV`). It defaults OFF -- the shipped pipelines are measured with
the fixed :data:`~hpcagent_bench.frameworks.dace_framework.PARALLEL_FUSION_ROUNDS` rounds, so an environment that
merely defines the variable, or a config that leaves it empty, changes nothing.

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
    """``text`` as a boolean flag: ``1/true/yes/on``, ``0/false/no/off`` and the empty string (``export VAR=``
    means off), ``default`` for ``None``. Anything else raises, so a typo'd value fails loudly instead of
    silently reading as off."""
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
    """The opt-in pipeline residual, as :func:`from_env` parses it and the ``dace emit`` CLI flag overrides it.
    OFF: a :class:`~hpcagent_bench.frameworks.dace_framework.PipelineContext` built from the
    defaults runs the shipped pipeline, byte for byte."""

    #: Fusion to a fixed point instead of the fixed two rounds.
    maximal: bool = False


def from_env(environ: Mapping[str, str] | None = None) -> DacePipelineOptions:
    """The options the environment turns on (:data:`DACE_MAXIMAL_ENV`)."""
    return DacePipelineOptions(maximal=env_flag(DACE_MAXIMAL_ENV, environ=environ))


def iterate_to_fixpoint(round_fn: Callable[[], object], fingerprint_fn: Callable[[], object], *, cap: int) -> int:
    """Run ``round_fn`` (one optimization round) until ``fingerprint_fn()`` -- the artifact's hash -- stops
    changing, at most ``cap`` rounds: the first round always runs, and a round that leaves the fingerprint where
    the previous round left it ends the loop.

    :returns: how many rounds ran (``0`` only when ``cap`` is not positive, in which case nothing runs)."""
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
