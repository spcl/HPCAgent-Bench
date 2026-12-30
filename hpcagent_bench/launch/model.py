# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The launcher's typed files: one pydantic model per file, shared by its writer and its readers.

- :class:`~hpcagent_agent.job_facts.JobFacts` is the ``job`` block of the derived run file: what the batch process
  computes at job start. The agent image reads it too, so the agent package defines it.
- :class:`FusedConfig` sits beside a fused instances file and carries the ``scheduler.fused_*`` values.
"""

import enum
import pathlib
from typing import Annotated

from hpcagent_agent.job_facts import JobFacts
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt

__all__ = ["FusedConfig", "JobFacts", "Role", "load_fused_config"]

type NodeCount = Annotated[StrictInt, Field(ge=0)]
type Positive = Annotated[StrictInt, Field(ge=1)]


class Role(enum.Enum):
    """A role step of a services job. The value names the step: ``srun --job-name=hb-<value>``."""

    INFERENCE = "inference"
    AGENT = "agent"
    JUDGE = "judge"


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class FusedConfig(Frozen):
    """The fused launcher's settings (``scheduler.fused_*``), written by ``fused_plan`` beside the instances file."""

    min_left_seconds: Positive
    #: Seconds between polls. A float so a test can poll in fractions of a second.
    poll_seconds: Annotated[StrictFloat, Field(gt=0, le=60)]
    #: How long free nodes wait for an inbox file before they are released.
    release_grace_seconds: NodeCount
    reassign: StrictBool
    #: The inbox directory for further lines files, None for no inbox.
    inbox: pathlib.Path | None


def load_fused_config(path: pathlib.Path) -> FusedConfig:
    return FusedConfig.model_validate_json(path.read_bytes())
