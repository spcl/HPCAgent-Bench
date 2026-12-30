# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An agent episode's ``tokens.json`` (:class:`EpisodeRecord`): the driver writes it (``driver_records.write_cost_record``)
and the results readers ingest it. :class:`EpisodeRecord` names every key the driver writes, so a renamed key is
refused, not read missing."""

import enum
from typing import Annotated

import pydantic

from hpcagent_agent.coded import Coded
from hpcagent_agent.driver.capture import CaptureClosure

__all__ = [
    "RETIRED_LIMIT_KEYS",
    "Count",
    "EpisodeRecord",
    "KnowledgeRecord",
    "NetworkRecord",
    "RecordDevice",
    "RecordIdentity",
    "RecordLimits",
    "RecordResources",
    "blank_as_none",
]


class RecordDevice(Coded):
    """Where a setup measures: ``record.device``, stored as ``setups.device``."""

    SEPARATOR = enum.nonmember("-")

    CPU = enum.auto()
    GPU = enum.auto()
    CPU_MULTINODE = enum.auto()
    GPU_MULTINODE = enum.auto()

    @property
    def host_only(self) -> bool:
        """Whether a setup on this device never grades on a GPU."""
        match self:
            case RecordDevice.CPU | RecordDevice.CPU_MULTINODE:
                return True
            case RecordDevice.GPU | RecordDevice.GPU_MULTINODE:
                return False


#: A count the driver may write as a float (an estimate): kept as its integer part.
Count = Annotated[int, pydantic.BeforeValidator(lambda raw: int(raw) if isinstance(raw, float) else raw)]


def blank_as_none(raw: object) -> object:
    """``None`` for an empty field, else ``raw`` unchanged."""
    return raw or None


class RecordIdentity(pydantic.BaseModel):
    """The setup identity the driver ran under (its ``HPCAGENT_BENCH_RECORD_*`` env, '' where unset)."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    study: str
    model: str
    language: str
    #: '' (unset) reads as None.
    device: Annotated[RecordDevice | None, pydantic.BeforeValidator(blank_as_none)]
    packet: str
    harness: str
    tag_version: str
    #: '' = the served default, as the merging process's ``record.temperature`` reads it.
    temperature: str


class RecordResources(pydantic.BaseModel):
    """Resource limits the episode ran under (job-launch CLI, pinned by staged setup env; ``''`` where unset), stored as
    JSON in ``episodes.resources``.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    #: The job's node memory (an sbatch option; recorded through ``HPCAGENT_BENCH_RECORD_MEM``).
    mem: str = ""
    agent_memory_gb: str = ""
    agent_cpus: str = ""
    container_memory: str = ""
    container_cpus: str = ""


#: Keys of a limits block written before limits became fixed per experiment (the removed resubmission): read past.
RETIRED_LIMIT_KEYS = ("token_scale", "time_scale", "resubmission", "reply_cap_resumes")


class RecordLimits(pydantic.BaseModel):
    """The limits the driver enforced on the episode (``driver_records.limits_record``): 0 = no cap."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    max_tokens: Count
    max_output_tokens: Count
    timeout_seconds: Count
    #: The bound of the infrastructure repair (``AGENT_CRASH_ATTEMPTS``).
    crash_attempts: Count | None = None
    #: The reply cap every request was sent (``CLAUDE_CODE_MAX_OUTPUT_TOKENS``), and what the harness submits for an
    #: episode with no /submit of its own (``AGENT_AUTO_SUBMIT``: ``best_scored``, ``off``; '' = not recorded).
    reply_cap: Count | None = None
    auto_submit: str = ""
    #: ``common`` or ``experiment`` (a token limit the experiment overrode), ``extended`` (a timed-out episode
    #: continued to a longer time limit, ``owed run --class extend``); '' where the render stamped none.
    source: str = ""

    @pydantic.model_validator(mode="before")
    @classmethod
    def drop_retired(cls, data: object) -> object:
        """An older record's :data:`RETIRED_LIMIT_KEYS`, dropped, so its episode still reads."""
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if key not in RETIRED_LIMIT_KEYS}
        return data


class NetworkRecord(pydantic.BaseModel):
    """A record's ``agent_network`` block (``hpcagent_agent.network_policy.record``)."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    #: none | allowlist | open, as the setup asked.
    policy: str
    #: namespace | tools | off: how far the driver enforced it for this episode.
    enforcement: str
    allowed: tuple[str, ...] = ()
    withheld_tools: tuple[str, ...] = ()


class KnowledgeRecord(pydantic.BaseModel):
    """A record's ``knowledge`` block (``hpcagent_agent.knowledge.episode_record``): which base, and how much of it
    the agent retrieved over all attempts."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    name: str
    version: str
    licence: str
    content_hash: str
    calls: Count = 0
    returned_chars: Count = 0

    @property
    def identity(self) -> str:
        """``<name>@<version>#<first 12 hex of the content hash>``: what a setup or an episode row names."""
        return f"{self.name}@{self.version}#{self.content_hash.removeprefix('sha256:')[:12]}"


class EpisodeRecord(pydantic.BaseModel):
    """``tokens.json`` as the driver writes it: every key named, an unknown one refused."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    episode_id: str = ""
    kernel: str | None = None
    problem: int | str | None = None
    worker: int | None = None
    #: Set by a fused wave: the setup whose identity the episode takes, and its env file.
    setup: str = ""
    env_file: str = ""
    identity: RecordIdentity | None = None
    resources: RecordResources | None = None
    #: The reasoning effort the model got (``harnesses.Harness.effort``), "" for a request without one, stored as
    #: ``$.effort`` of ``episodes.resources``. None for a harness without a model and on an older record.
    effort: str | None = None
    #: The agent rootfs isolation the launch applied (``isolation.agent_rootfs``, the driver's stamp; '' = a
    #: launch older than the key), ``episodes.agent_rootfs``.
    agent_rootfs: str = ""
    #: None in a record written before the driver stated them: the limits are then not known, never assumed.
    limits: RecordLimits | None = None
    #: The returncode of the attempt before the final one; None for a single attempt.
    previous_attempt_returncode: Count | None = None
    #: A rerun's stamp (``ProblemLine.launch``, ``previous_result``); None and '' where the launch stamped none.
    launch: Count | None = None
    previous_result: str = ""
    launch_kind: str = ""
    #: How the rerun launched the episode: ``fresh`` (from nothing) or ``resume`` (its session continued); '' = a first launch.
    launch_mode: str = ""
    #: The attempts earlier launches of the episode lost to infrastructure (``ProblemLine.infra_attempts``).
    infra_attempts: Count | None = None
    tokens: Count | None = None
    output_source: str = ""
    output_delta_shape: str = ""
    effective: float | None = None
    returncode: Count | None = None
    result: str = ""
    turns: Count | None = None
    wall_ms: Count | None = None
    api_ms: Count | None = None
    #: Wall-clock seconds the episode ran over every launch, throttled waits left out (``wall_ms`` covers the last
    #: CLI process alone); None on an older record.
    spent_seconds: Count | None = None
    attempts: Count = 1
    final_attempt_start_ms: Count | None = None
    fresh_input: Count | None = None
    cached_input: Count | None = None
    output: Count | None = None
    thinking_estimate: Count | None = None
    #: The part of ``fresh_input`` that is estimated: the context of compactions in a process that was killed before it
    #: reported them. None on a record written before estimates, where such a compaction is missing.
    compaction_estimate: Count | None = None
    tokens_billed: Count | None = None
    tokens_effective: Count | None = None
    tokens_billed_crashed: Count | None = None
    tokens_effective_crashed: Count | None = None
    #: What earlier attempts lost to infrastructure spent, never in the cost, and the final attempt's cause
    #: (``driver_records.AttemptCause``); None and '' on a record written before causes.
    tokens_effective_void: Count | None = None
    #: The components of the crashed and the void tokens; None on a record written before them.
    tokens_crashed_fresh_input: Count | None = None
    tokens_crashed_cached_input: Count | None = None
    tokens_crashed_output: Count | None = None
    tokens_void_fresh_input: Count | None = None
    tokens_void_cached_input: Count | None = None
    tokens_void_output: Count | None = None
    cause: str = ""
    #: The requests in flight at the failures it resumed from (reported, never cost), the resumes and fresh
    #: relaunches infrastructure cost it, and the configured repair mode; None, None, None and '' on an older record.
    tokens_effective_lost: Count | None = None
    tokens_lost_fresh_input: Count | None = None
    tokens_lost_cached_input: Count | None = None
    tokens_lost_output: Count | None = None
    resumes: Count | None = None
    fresh_relaunches: Count | None = None
    #: How many of ``resumes`` and ``fresh_relaunches`` earlier launches of a continued episode already charged; None
    #: for a new episode and on an older record.
    restored_repairs: Count | None = None
    #: How many of ``fresh_relaunches`` followed a request its service refused or lost (``service_wait``), which costs no
    #: attempt; None when none did and on an older record.
    uncharged_relaunches: Count | None = None
    crash_relaunch: str = ""
    #: Sessions the driver continued after the harness ended on a reply cut at the reply cap; None on an older record.
    reply_cap_continuations: Count | None = None
    #: Seconds the episode's service kept it (``service_wait``): the waits and the requests it left unanswered. Its
    #: deadline moved by them. None on an older record.
    throttled_seconds: float | None = None
    #: The NAME of the environment variable holding the service key the episode leased (never its value); '' on a
    #: local endpoint or a record written before per-key leases.
    inference_key: str = ""
    #: An extended episode's harness submission (``owed run --class extend``): ``earlier`` when it was the best score of
    #: the leg before the extension, ``extension`` when of the extension; None for any other episode.
    promoted_leg: str | None = None
    #: The prompt overlays the episode's prompt was resolved from, in order (``driver_records.prompt_layers``); empty on
    #: a record written before it.
    prompt_layers: tuple[str, ...] = ()
    #: What the agent could reach; None on a record written before these blocks existed.
    agent_network: NetworkRecord | None = None
    #: What a study launch's captured candidates should hold (``driver.capture``); None for any other launch.
    capture: CaptureClosure | None = None
    #: One base, or a list when the setup names several (``agent.knowledge`` as a list).
    knowledge: KnowledgeRecord | tuple[KnowledgeRecord, ...] | None = None

    def knowledge_bases(self) -> tuple[KnowledgeRecord, ...]:
        """The record's knowledge bases, none to many."""
        if self.knowledge is None:
            return ()
        return (self.knowledge,) if isinstance(self.knowledge, KnowledgeRecord) else self.knowledge
