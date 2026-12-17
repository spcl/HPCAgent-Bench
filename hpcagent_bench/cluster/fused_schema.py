# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one vocabulary of launch_fused.sbatch's events and state.json.

The launcher writes these records, ``fused_health`` reads them, and their tests check both against the sets
here: a new event kind, drop reason or note has to be named in one place before a reader can rely on it.
"""

from collections.abc import Mapping

__all__ = [
    "DROP_REASONS",
    "EVENT_KINDS",
    "INTENDED_NOTES",
    "LINE_KINDS",
    "STATE_KEYS",
    "validate_event",
]

#: The ``event`` field of every line of events.jsonl.
EVENT_KINDS = frozenset({"queued", "start", "end", "dropped", "released", "server", "warn"})
#: The ``reason`` of a ``dropped`` event: a line that never started fails the job.
DROP_REASONS = frozenset(
    {
        "no-pool",
        "bad-serve",
        "duplicate-pool",
        "bad-kind",
        "bad-line-min-left",
        "line-min-left",
        "min-left",
        "too-wide",
        "unknown-after",
        "claim-exhausted",
    }
)
#: The explicit ``kind`` of a launcher line (written by fused_plan / a hand-written instances file).
LINE_KINDS = frozenset({"setup", "command", "server"})
#: Notes a run leaves in FUSED_NOTE_FILE that make a non-zero (or an immediate) exit what was meant to happen.
INTENDED_NOTES = frozenset({"claimed", "handed-off", "cancelled", "stopped"})
#: The top-level keys of state.json.
STATE_KEYS = frozenset({"t", "job", "hold", "free", "queued", "running"})


def validate_event(event: Mapping[str, str]) -> str:
    """What is wrong with ``event``, or "" when it is one the launcher and health agree on."""
    kind = event.get("event", "")
    if kind not in EVENT_KINDS:
        return f"unknown event {kind!r}"
    if kind == "dropped" and event.get("reason", "") not in DROP_REASONS:
        return f"unknown drop reason {event.get('reason', '')!r}"
    if "kind" in event and event["kind"] not in LINE_KINDS:
        return f"unknown line kind {event['kind']!r}"
    for key in ("t", "job"):
        if key not in event:
            return f"missing {key}"
    return ""
