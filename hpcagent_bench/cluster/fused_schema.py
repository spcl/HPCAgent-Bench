# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one vocabulary of launch_fused.sbatch's events and state.json.

The launcher writes these records, ``fused_health`` reads them, and their tests check both against the sets
here: a new event kind, drop reason or note has to be named in one place before a reader can rely on it.
"""

import enum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

__all__ = [
    "INTENDED_NOTES",
    "DropReason",
    "Event",
    "EventKind",
    "LineKind",
    "StateRecord",
    "StateRun",
    "WarnReason",
]


class EventKind(enum.Enum):
    """The ``event`` field of every line of events.jsonl."""

    QUEUED = "queued"
    START = "start"
    END = "end"
    DROPPED = "dropped"
    RELEASED = "released"
    SERVER = "server"
    WARN = "warn"


class DropReason(enum.Enum):
    """The ``reason`` of a ``dropped`` event: a line that never started fails the job."""

    NO_POOL = "no-pool"
    BAD_SERVE = "bad-serve"
    DUPLICATE_POOL = "duplicate-pool"
    BAD_KIND = "bad-kind"
    BAD_LINE_MIN_LEFT = "bad-line-min-left"
    LINE_MIN_LEFT = "line-min-left"
    MIN_LEFT = "min-left"
    AFTER_DROPPED = "after-dropped"
    LAUNCHER_ENDED = "launcher-ended"
    TOO_WIDE = "too-wide"
    UNKNOWN_AFTER = "unknown-after"
    CLAIM_EXHAUSTED = "claim-exhausted"
    UNREADABLE = "unreadable"
    SERVER_LOST = "server-lost"


class WarnReason(enum.Enum):
    """The ``reason`` of a ``warn`` event: what ``source`` said, or could not say, about the job."""

    TIME_UNKNOWN = "time-unknown"
    #: Slurm took ``nodes`` out of the job: a node failure the job survived (``--no-kill``).
    NODE_LOST = "node-lost"
    UNAVAILABLE = "unavailable"


class LineKind(enum.Enum):
    """The explicit ``kind`` of a launcher line (written by fused_plan / a hand-written instances file)."""

    SETUP = "setup"
    COMMAND = "command"
    SERVER = "server"


#: Notes a run leaves in FUSED_NOTE_FILE that make a non-zero (or an immediate) exit what was meant to happen.
INTENDED_NOTES = frozenset({"claimed", "handed-off", "cancelled", "stopped"})
#: The keys, beside those every event has, that an event of a kind states.
REQUIRED = {
    EventKind.START: ("name", "run_id", "nodes", "attempt", "kind", "supersedes"),
    EventKind.END: ("name", "run_id", "nodes", "status", "note"),
    EventKind.DROPPED: ("name",),
}


class Event(BaseModel):
    """One line of events.jsonl as the launcher writes it (every value a string; ``t`` is an ISO time) and
    ``fused_health`` reads it. The launcher's own keys (``name``, ``run_id``, ``nodes``, ...) ride along as extras."""

    model_config = ConfigDict(extra="allow", frozen=True)

    t: str
    job: str
    event: EventKind
    reason: DropReason | WarnReason | None = None
    kind: LineKind | None = None

    @model_validator(mode="after")
    def reason_fits_the_event(self) -> Self:
        """A ``dropped`` event states a :class:`DropReason`, a ``warn`` event a :class:`WarnReason`, no other any."""
        wanted = {EventKind.DROPPED: DropReason, EventKind.WARN: WarnReason}.get(self.event, type(None))
        if not isinstance(self.reason, wanted):
            raise ValueError(f"reason {self.reason!r} does not fit a {self.event.value} event")
        return self

    @model_validator(mode="after")
    def extras_are_strings(self) -> Self:
        """The launcher writes every value as a string."""
        for key, value in (self.model_extra or {}).items():
            if not isinstance(value, str):
                raise ValueError(f"{key} is not a string: {value!r}")
        return self

    @model_validator(mode="after")
    def states_what_its_kind_needs(self) -> Self:
        stated = self.fields()
        if missing := [key for key in REQUIRED.get(self.event, ()) if key not in stated]:
            raise ValueError(f"a {self.event.value} event without {', '.join(missing)}")
        return self

    def fields(self) -> dict[str, str]:
        """Every key of the line with its string value."""
        return {key: str(value) for key, value in self.model_dump(mode="json", exclude_none=True).items()}


class StateRun(BaseModel):
    """One running line of state.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    run_id: str
    #: Comma-separated node names.
    nodes: str
    #: Epoch seconds the run started.
    since: int
    attempt: int
    server: bool


class StateRecord(BaseModel):
    """state.json, rewritten whole every launcher round (``write_state``) and read by ``fused_health``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Epoch seconds of the write.
    t: int
    job: str
    #: Whether the job keeps its idle nodes (never releases them).
    hold: bool
    #: Comma-separated free node names.
    free: str
    #: Queued line names.
    queued: tuple[str, ...]
    running: tuple[StateRun, ...]
