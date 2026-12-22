# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The companion export of the assignment ledger (ICML B6): one outcome per (planned assignment, requested policy), so
a delivery that was verified stays readable while another policy's grade is unresolved. The ledger's all-choices
``strict`` flag (:mod:`assignment_ledger`) is unchanged.

The request file names the policies and the frozen gate policy revision. A launched search that delivered nothing
failed, whatever ended it, except at the relaunch limit: infrastructure ended that one, so its outcome is unknown. The requested measurement context of an assignment is that revision and the one ``final`` draw set
reserved for its (block, task). Only final replays of the chosen bundle in this context are aggregated, over every
timing block: one decision when they agree, unresolved when they do not. A replay of another draw set or revision
never fills a missing one.

    hpcagent-bench results ledger DB --out LEDGER.json --outcomes REQUEST.yaml OUTCOMES.json
"""

import enum
import sqlite3
from collections.abc import Mapping, Sequence

import pydantic
from hpcagent_agent.coded import Coded
from hpcagent_agent.driver.driver_records import AttemptCause

from hpcagent_bench.harness import results_schema
from hpcagent_bench.harness.study_rows import Name
from hpcagent_bench.results.assignment_ledger import (
    AssignmentRow,
    FieldMapEntry,
    Strict,
    extract,
    integer,
    rows,
    table_rows,
)

__all__ = [
    "OUTCOME_FIELD_MAP",
    "GradeLink",
    "Measurement",
    "OutcomeReason",
    "OutcomeRequest",
    "PolicyCount",
    "PolicyOutcome",
    "PolicyOutcomes",
    "Reference",
    "outcomes",
]

#: Every group of exported fields (docs/results_db.md, "Study assignments").
OUTCOME_FIELD_MAP: tuple[FieldMapEntry, ...] = tuple(
    FieldMapEntry(
        logical=logical,
        source=source,
        native=native,
        unit=unit,
        unknown=unknown,
        assumption=assumption,
        introduced="study tables",
    )
    for logical, source, native, unit, unknown, assumption in (
        ("assignment_id", "assignments", "assignment_id", "id", "never missing", "joins the ledger"),
        ("policy_id", "request", "policies", "name", "never missing", ""),
        ("choice", "choices", "policy_version, event_id, bundle_id, absence_reason", "id", "None", ""),
        ("lock_ms", "choices", "lock_ms", "epoch ms", "None without a choice", ""),
        ("draw_set_id", "draw_sets", "draw_set_id", "id", "None unless exactly one", "final set of (block_id, task)"),
        ("gate_policy_revision", "request", "gate_policy_revision", "id", "never missing", ""),
        ("measurements", "replays", "replay_id, request_id, timing_block, decision, reason", "id", "()", "in context"),
        ("measurements.grade", "grades | episodes", "natural key", "id", "never missing", "stable across merges"),
        ("measurements.reference", "grades", "baseline, denominator, baseline_ns", "ns", "None = not recorded", ""),
        ("decision", "replays", "decision", "name", "None = no agreed decision", ""),
        ("success", "derived", "decision | absence_reason", "bool", "None = unknown, never False", ""),
    )
)


class OutcomeReason(Coded):
    """Why an outcome is what it is."""

    #: A validated or failed decision of the requested measurements.
    GRADED = enum.auto()
    #: Confirmed non-delivery: a launched assignment with no answer, no recorder fault and no lost infrastructure.
    NO_DELIVERY = enum.auto()
    #: A choice of no answer that does not confirm that nothing was delivered.
    ABSENCE_UNCONFIRMED = enum.auto()
    #: Infrastructure ended the search's last allowed attempt (``relaunch_limit``).
    LOST_TO_INFRASTRUCTURE = enum.auto()
    #: A planned assignment with no launch and no choice.
    NOT_STARTED = enum.auto()
    #: A launched assignment with no locked choice under this policy.
    NO_CHOICE = enum.auto()
    #: No final draw set is reserved for the assignment's (block, task).
    NO_DRAW_SET = enum.auto()
    #: Several final draw sets are reserved for the assignment's (block, task).
    AMBIGUOUS_DRAW_SET = enum.auto()
    #: No final replay of the chosen bundle in the requested context.
    NO_REQUESTED_GRADE = enum.auto()
    #: The replays of the requested context disagree.
    CONFLICTING_GRADES = enum.auto()
    #: The replays agree on a decision that settles nothing (unverified, infra fault, unsupported).
    UNVERIFIED_GRADE = enum.auto()


class OutcomeRequest(Strict):
    """What to export: the request file."""

    policies: tuple[Name, ...] = pydantic.Field(min_length=1)
    gate_policy_revision: Name

    @pydantic.field_validator("policies")
    @classmethod
    def distinct(cls, policies: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(policies)) != len(policies):
            raise ValueError(f"a policy is requested twice: {', '.join(policies)}")
        return policies


class GradeLink(Strict):
    """The natural key of a grade row, which a merge keeps (its rowid it does not)."""

    run_uid: str
    job: int
    label: str
    kernel: str
    ts_ms: int
    kind: str


class Reference(Strict):
    """The reference the grade was measured against; None = not recorded."""

    baseline: str | None
    denominator: str | None
    baseline_ns: float | None


class Measurement(Strict):
    """One final replay of the requested context; policies that chose the same bundle list the same ones."""

    replay_id: str
    request_id: str
    timing_block: str
    decision: str
    reason: str
    grade: GradeLink
    reference: Reference


class PolicyOutcome(Strict):
    """One (assignment, policy): the locked choice, its requested measurements and what they settle. ``success`` is
    None while unknown."""

    assignment_id: str
    policy_id: str
    policy_version: str | None
    event_id: str | None
    lock_ms: int | None
    bundle_id: str | None
    absence_reason: str | None
    draw_set_id: str | None
    gate_policy_revision: str
    measurements: tuple[Measurement, ...]
    decision: str | None
    success: bool | None
    reason: OutcomeReason

    @pydantic.field_serializer("reason")
    def reason_text(self, reason: OutcomeReason) -> str:
        return reason.text


class PolicyCount(Strict):
    """The denominator of one requested policy."""

    policy_id: str
    planned: int


class PolicyOutcomes(Strict):
    """Every planned assignment under every requested policy."""

    counts: tuple[PolicyCount, ...]
    outcomes: tuple[PolicyOutcome, ...]


def measurement_of(replay: Mapping[str, object], grade: Mapping[str, object]) -> Measurement:
    baseline_ns = grade["baseline_ns"]
    return Measurement(
        replay_id=str(replay["replay_id"]),
        request_id=str(replay["request_id"]),
        timing_block=str(replay["timing_block"]),
        decision=str(replay["decision"]),
        reason=str(replay["reason"]),
        grade=GradeLink(
            run_uid=str(grade["run_uid"]),
            job=integer(grade["job"]),
            label=str(grade["label"]),
            kernel=str(grade["kernel"]),
            ts_ms=integer(grade["ts_ms"]),
            kind=str(grade["kind"]),
        ),
        reference=Reference(
            baseline=str(grade["baseline"]) or None,
            denominator=str(grade["denominator"]) or None,
            baseline_ns=float(str(baseline_ns)) if baseline_ns else None,
        ),
    )


def settled(measurements: Sequence[Measurement]) -> tuple[str | None, bool | None, OutcomeReason]:
    """(decision, success, reason) of the requested measurements of one chosen bundle."""
    decisions = {one.decision for one in measurements}
    if not decisions:
        return None, None, OutcomeReason.NO_REQUESTED_GRADE
    if len(decisions) > 1:
        return None, None, OutcomeReason.CONFLICTING_GRADES
    decision = decisions.pop()
    if decision not in ("validated", "failed"):
        return decision, None, OutcomeReason.UNVERIFIED_GRADE
    return decision, decision == "validated", OutcomeReason.GRADED


def outcome(
    request: OutcomeRequest,
    row: AssignmentRow,
    policy: str,
    choice: Mapping[str, object] | None,
    draw_sets: Sequence[str],
    replays: Sequence[tuple[Mapping[str, object], Measurement]],
    recorder_fault: bool,
) -> PolicyOutcome:
    """The outcome of ``row`` under ``policy``: ``draw_sets`` are the final sets of its (block, task), ``replays`` its
    replay rows with their measurements."""
    draw_set = draw_sets[0] if len(draw_sets) == 1 else None
    bundle = str(choice["bundle_id"]) if choice is not None else ""
    absence = str(choice["absence_reason"]) if choice is not None else ""
    wanted = ("final", bundle, draw_set, request.gate_policy_revision)
    measured = tuple(
        measurement
        for replay, measurement in replays
        if bundle
        and (replay["purpose"], replay["bundle_id"], replay["draw_set_id"], replay["policy_revision"]) == wanted
    )
    decision: str | None = None
    success: bool | None = None
    if choice is None:
        reason = OutcomeReason.NO_CHOICE if row.launches else OutcomeReason.NOT_STARTED
    elif absence:
        if not row.launches or recorder_fault:
            reason = OutcomeReason.ABSENCE_UNCONFIRMED
        elif absence == AttemptCause.RELAUNCH_LIMIT.text:
            reason = OutcomeReason.LOST_TO_INFRASTRUCTURE
        else:
            success, reason = False, OutcomeReason.NO_DELIVERY
    elif draw_set is None:
        reason = OutcomeReason.AMBIGUOUS_DRAW_SET if draw_sets else OutcomeReason.NO_DRAW_SET
    else:
        decision, success, reason = settled(measured)
    return PolicyOutcome(
        assignment_id=row.assignment_id,
        policy_id=policy,
        policy_version=None if choice is None else str(choice["policy_version"]),
        event_id=None if choice is None else str(choice["event_id"]) or None,
        lock_ms=None if choice is None else integer(choice["lock_ms"]),
        bundle_id=bundle or None,
        absence_reason=absence or None,
        draw_set_id=draw_set,
        gate_policy_revision=request.gate_policy_revision,
        measurements=measured,
        decision=decision,
        success=success,
        reason=reason,
    )


def outcomes(conn: sqlite3.Connection, request: OutcomeRequest) -> PolicyOutcomes:
    """The outcomes of the results DB ``conn`` under ``request``, over the ledger's planned assignments."""
    planned = extract(conn).assignments
    present = results_schema.table_names(conn)
    choices = {(row["assignment_id"], row["policy_id"]): row for row in table_rows(conn, "choices", present)}
    reserved: dict[tuple[object, object], list[str]] = {}
    for row in table_rows(conn, "draw_sets", present):
        if row["purpose"] == "final":
            reserved.setdefault((row["block_id"], row["task"]), []).append(str(row["draw_set_id"]))
    faulted = {
        row["assignment_id"] for row in table_rows(conn, "captures", present) if row["status"] == "observer_fault"
    }
    replayed = table_rows(conn, "replays", present)
    grades = {
        row["id"]: row
        for row in rows(
            conn,
            "SELECT g.id, g.run_uid, e.job, e.label, g.kernel, g.ts_ms, g.kind, g.baseline, g.denominator, "
            "g.baseline_ns FROM grades g JOIN episodes e ON e.id = g.episode_id",
        )
    }
    measured: dict[object, list[tuple[Mapping[str, object], Measurement]]] = {}
    for replay in sorted(replayed, key=lambda row: str(row["replay_id"])):
        measured.setdefault(replay["assignment_id"], []).append(
            (replay, measurement_of(replay, grades[replay["grade_id"]]))
        )
    return PolicyOutcomes(
        counts=tuple(PolicyCount(policy_id=policy, planned=len(planned)) for policy in request.policies),
        outcomes=tuple(
            outcome(
                request,
                row,
                policy,
                choices.get((row.assignment_id, policy)),
                reserved.get((row.block_id, row.task), []),
                measured.get(row.assignment_id, []),
                row.assignment_id in faulted,
            )
            for row in planned
            for policy in request.policies
        ),
    )
