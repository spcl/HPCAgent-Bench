# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A role step's plan (``RUN_DIR/plan/<role>.json``): what each rank of the step runs and with which env.

The host writes it, the in-step entry reads it. The engine image has no ``hpcagent_bench``, so
``inference_node.py`` loads this file by path: it imports pydantic and the standard library only.
"""

import pathlib
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr

__all__ = ["JitLayer", "RankCommand", "StepPlan", "load"]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class RankCommand(Frozen):
    """One rank's program: its argv and the env passed to that program only."""

    rank: Annotated[StrictInt, Field(ge=0)]
    argv: tuple[StrictStr, ...] = Field(min_length=1)
    env: dict[StrictStr, StrictStr]


class JitLayer(Frozen):
    """The node-local JIT cache layer: seeded from the shared root, published back while the engine runs."""

    shared_root: pathlib.Path
    node_root: pathlib.Path
    publish_interval_s: Annotated[StrictInt, Field(ge=1)]


class StepPlan(Frozen):
    """Every rank of one role step, plus the node-local settings the in-step entry applies before ``exec``."""

    role: StrictStr
    ranks: tuple[RankCommand, ...] = Field(min_length=1)
    monitor_interval_s: Annotated[StrictInt, Field(ge=1)]
    smi_timeout_s: Annotated[StrictInt, Field(ge=1)]
    #: Cache directories by the env name that points at each (TRITON_CACHE_DIR, ...), created before the exec.
    cache_roots: dict[StrictStr, pathlib.Path]
    model_repo: StrictStr | None
    temperature: StrictFloat | None
    jit_layer: JitLayer | None

    def command(self, rank: int) -> RankCommand:
        """The program of ``rank``; a rank the plan does not list is an error."""
        for command in self.ranks:
            if command.rank == rank:
                return command
        raise ValueError(f"step plan for {self.role} has no rank {rank} (ranks {[c.rank for c in self.ranks]})")


def load(path: pathlib.Path) -> StepPlan:
    return StepPlan.model_validate_json(path.read_bytes())
