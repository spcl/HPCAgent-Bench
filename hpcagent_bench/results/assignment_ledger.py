# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The assignment ledger (ICML B6): one typed row per planned assignment, left-joined to its launches, attempts,
costs, choices and replay grades through stable ids, plus a machine-readable exclusion ledger keyed by the original
record and its reason. W2 reads :attr:`Ledger.strict` and the assignment rows.

The joins, in order: launches are the ``episodes`` rows of the assignment's ``(setup, task, repeat)`` (its
``(setup, kernel, slot)``); spend is aggregated once per assignment from its launches before any choice or replay is
joined; a replay adds a measurement, never an assignment or spend. Nothing here picks a launch, an attempt or a
grade: an assignment's outcome comes from its recorded choice and that choice's replay decisions only.

:data:`FIELD_MAP` publishes every exported field: its source, native name, unit, how a missing value is stored and
what reading it assumes. A value the source stores as its "not recorded" sentinel is exported as None, never as 0.

    hpcagent-bench results ledger DB --out LEDGER.json [--report REPORT.md]
"""

import collections
import enum
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import pydantic
from hpcagent_agent.coded import Coded

from hpcagent_bench.harness import results_schema

__all__ = [
    "FIELD_MAP",
    "AssignmentRow",
    "ChoiceOutcome",
    "Exclusion",
    "FieldMapEntry",
    "Launch",
    "Ledger",
    "LedgerIntegrityError",
    "Reason",
    "Spend",
    "extract",
    "report",
]


class Strict(pydantic.BaseModel):
    """Unknown keys refused, immutable."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


class FieldMapEntry(Strict):
    """One exported field: where it comes from, its unit, how "not known" is stored and read, and since when."""

    logical: str
    source: str
    native: str
    unit: str
    unknown: str
    assumption: str
    introduced: str


#: Every field the ledger exports (docs/results_db.md, "Study assignments").
FIELD_MAP: tuple[FieldMapEntry, ...] = tuple(
    FieldMapEntry(
        logical=logical,
        source=source,
        native=native,
        unit=unit,
        unknown=unknown,
        assumption=assumption,
        introduced=introduced,
    )
    for logical, source, native, unit, unknown, assumption, introduced in (
        ("assignment_id", "assignments", "assignment_id", "id", "never missing", "", "study tables"),
        ("study_revision", "assignments", "study_revision", "id", "never missing", "", "study tables"),
        ("panel", "assignments", "panel", "name", "''", "", "study tables"),
        ("task", "assignments", "task", "kernel", "never missing", "", "study tables"),
        ("task_hash", "assignments", "task_hash", "sha256", "''", "", "study tables"),
        ("condition", "assignments", "condition", "name", "never missing", "", "study tables"),
        ("repeat", "assignments", "repeat", "count", "never missing", "", "study tables"),
        ("block_id", "assignments", "block_id", "id", "never missing", "", "study tables"),
        ("setup", "assignments", "setup", "name", "never missing", "joins episodes.setup", "study tables"),
        ("feedback_policy", "assignments", "feedback_policy", "name", "''", "B1 arm", "study tables"),
        ("budget_id", "assignments", "budget_id", "id", "''", "", "study tables"),
        ("launch.job", "episodes", "job", "Slurm id", "0 = a local run", "", "13"),
        ("launch.label", "episodes", "label", "name", "never missing", "", "13"),
        ("launch.launch", "episodes", "launch", "count", "NULL = not stamped", "", "23"),
        ("launch.launch_kind", "episodes", "launch_kind", "name", "'' = a first launch or not stamped", "", "27"),
        (
            "launch.result",
            "episodes",
            "result",
            "name",
            "None when returncode is NULL (no tokens.json)",
            "the record is the one source of an ending",
            "13",
        ),
        (
            "launch.attempts",
            "episodes",
            "relaunches",
            "count",
            "None when returncode is NULL",
            "attempts = relaunches + 1",
            "13",
        ),
        ("launch.time_limit_s", "episodes", "time_limit_s", "s", "NULL = not recorded (before 22)", "", "22"),
        (
            "launch.wall_ms",
            "episodes",
            "wall_ms",
            "ms",
            "0 or returncode NULL = not measured",
            "may cover the final attempt only (the driver's attempt-span fallback)",
            "13",
        ),
        (
            "spend.fresh_input",
            "costs | episodes",
            "fresh_input | fresh_input_tokens",
            "tokens",
            "NULL, unknown completeness, or a launch without record",
            "costs rows (search attribution) when the assignment has any, else the episodes columns summed over launches",
            "13 / study tables",
        ),
        (
            "spend.cached_input",
            "costs | episodes",
            "cached_input | cached_input_tokens",
            "tokens",
            "as fresh_input",
            "",
            "13 / study tables",
        ),
        (
            "spend.output",
            "costs | episodes",
            "output | output_tokens",
            "tokens",
            "as fresh_input",
            "reasoning included",
            "13 / study tables",
        ),
        (
            "spend.effective",
            "episodes",
            "effective_tokens + crashed_effective_tokens",
            "weighted tokens",
            "None in ledger mode (weights apply later)",
            "the historical accounting mode's cost, unchanged",
            "13",
        ),
        ("choice.*", "choices", "policy_id, bundle_id, absence_reason", "id", "no row = no choice", "", "study tables"),
        (
            "choice.decision",
            "replays",
            "decision",
            "name",
            "no final replay = None",
            "only replays of the chosen bundle with purpose final",
            "study tables",
        ),
        ("measurements", "replays", "replay_id", "count", "0", "never an assignment, attempt or spend", "study tables"),
    )
)


class Reason(Coded):
    """Why a record is excluded from the strict view or left unresolved; every reason keeps its row in the ledger."""

    #: A planned assignment with no launch: in the denominator, outcome and spend unknown.
    NOT_STARTED = enum.auto()
    #: A launch with no ``tokens.json`` record: its ending and spend are unknown, never zero.
    LAUNCH_WITHOUT_RECORD = enum.auto()
    #: An episode of a planned setup whose (kernel, slot) the plan does not hold.
    UNPLANNED_LAUNCH = enum.auto()
    #: A study row (attempt, cost, capture, choice, replay) naming an assignment the plan does not hold.
    ORPHAN_EVIDENCE = enum.auto()
    #: A cost row of unknown completeness: its assignment's spend is unknown.
    UNKNOWN_COST = enum.auto()
    #: An assignment with no locked choice under any policy.
    NO_CHOICE = enum.auto()
    #: A choice of no answer (its absence reason is in the choice).
    NO_ANSWER = enum.auto()
    #: A chosen bundle with no final replay grade.
    NO_FINAL_GRADE = enum.auto()
    #: A chosen bundle whose final replays disagree.
    CONFLICTING_GRADES = enum.auto()
    #: A final replay that is not validated (unverified, infra fault, unsupported).
    UNVERIFIED_GRADE = enum.auto()


class LedgerIntegrityError(ValueError):
    """A join the ledger must refuse: a launch whose attempts name two assignments, or another assignment."""


class Exclusion(Strict):
    """One excluded or unresolved record: its table, natural key and reason."""

    record: str
    key: str
    reason: Reason
    detail: str = ""

    @pydantic.field_serializer("reason")
    def reason_text(self, reason: Reason) -> str:
        return reason.text


class Launch(Strict):
    """One episode of an assignment, as recorded; None = not recorded."""

    job: int
    label: str
    launch: int | None
    launch_kind: str
    result: str | None
    attempts: int | None
    time_limit_s: int | None
    wall_ms: int | None


class Spend(Strict):
    """An assignment's spend, aggregated once over its launches; a None component is not known."""

    mode: Literal["ledger", "episodes", "none"]
    fresh_input: int | None
    cached_input: int | None
    output: int | None
    effective: int | None


class ChoiceOutcome(Strict):
    """A locked choice and the decision of the final replays of its bundle."""

    policy_id: str
    bundle_id: str
    absence_reason: str
    decisions: tuple[str, ...]
    decision: str | None


class AssignmentRow(Strict):
    """One planned assignment, always exported, whatever ran."""

    assignment_id: str
    study_revision: str
    panel: str
    task: str
    task_hash: str
    condition: str
    repeat: int
    block_id: str
    setup: str
    feedback_policy: str
    budget_id: str
    launches: tuple[Launch, ...]
    attempts: int | None
    spend: Spend
    choices: tuple[ChoiceOutcome, ...]
    measurements: int
    strict: bool


class Ledger(Strict):
    """The ledger of one results DB: every assignment, the exclusions and the measurement count."""

    assignments: tuple[AssignmentRow, ...]
    exclusions: tuple[Exclusion, ...]

    @property
    def strict(self) -> tuple[AssignmentRow, ...]:
        """The assignments admitted to the strict view (every choice settled by a validated or failed final grade)."""
        return tuple(row for row in self.assignments if row.strict)


#: The columns of an episode the ledger reads.
LAUNCH_COLUMNS = (
    "run_uid, job, label, setup, kernel, slot, launch, launch_kind, result, returncode, relaunches, time_limit_s, wall_ms, "
    "fresh_input_tokens, cached_input_tokens, output_tokens, effective_tokens, crashed_effective_tokens"
)
#: The study tables holding evidence keyed by an assignment id.
EVIDENCE_TABLES = ("attempts", "costs", "captures", "choices", "replays")


def rows(conn: sqlite3.Connection, query: str, args: Sequence[object] = ()) -> list[dict[str, object]]:
    cursor = conn.execute(query, tuple(args))
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor]


def table_rows(conn: sqlite3.Connection, table: str, present: set[str]) -> list[dict[str, object]]:
    """Every row of ``table``; none when the file predates it (a study table is created on demand)."""
    return rows(conn, f"SELECT * FROM {table}") if table in present else []


def key_text(row: Mapping[str, object], table: str) -> str:
    return "/".join(str(row[name]) for name in results_schema.NATURAL_KEYS[table][1])


def integer(value: object) -> int:
    if not isinstance(value, int):
        raise TypeError(f"expected an integer, got {value!r}")
    return value


def optional(value: object) -> int | None:
    return None if value is None else integer(value)


def launch_of(episode: Mapping[str, object]) -> Launch:
    """The episode as a launch; its record's fields are None when it has no record (returncode NULL)."""
    recorded = episode["returncode"] is not None
    wall = integer(episode["wall_ms"])
    return Launch(
        job=integer(episode["job"]),
        label=str(episode["label"]),
        launch=optional(episode["launch"]),
        launch_kind=str(episode["launch_kind"]),
        result=str(episode["result"]) if recorded else None,
        attempts=integer(episode["relaunches"]) + 1 if recorded else None,
        time_limit_s=optional(episode["time_limit_s"]),
        wall_ms=wall if recorded and wall else None,
    )


def summed(values: Iterable[object]) -> int | None:
    """The sum, None when any term is None."""
    total = 0
    for value in values:
        if value is None:
            return None
        total += integer(value)
    return total


def spend_of(costs: Sequence[Mapping[str, object]], episodes: Sequence[Mapping[str, object]]) -> Spend:
    """The search spend of one assignment: its ``costs`` rows when it has any (an unknown charge makes its components
    unknown; an excluded one is left out), else its launches' episode columns (a launch without record makes it
    unknown); no launch and no cost row: nothing known."""
    if costs:
        charged = [row for row in costs if row["attribution"] == "search" and row["completeness"] != "excluded"]
        unknown = any(row["completeness"] == "unknown" for row in charged)
        components = {
            name: None if unknown else summed(row[name] for row in charged)
            for name in ("fresh_input", "cached_input", "output")
        }
        return Spend(mode="ledger", effective=None, **components)
    if not episodes:
        return Spend(mode="none", fresh_input=None, cached_input=None, output=None, effective=None)
    recorded = all(row["returncode"] is not None for row in episodes)

    def total(*columns: str) -> int | None:
        return sum(integer(row[name]) for row in episodes for name in columns) if recorded else None

    return Spend(
        mode="episodes",
        fresh_input=total("fresh_input_tokens"),
        cached_input=total("cached_input_tokens"),
        output=total("output_tokens"),
        effective=total("effective_tokens", "crashed_effective_tokens"),
    )


def choice_outcome(choice: Mapping[str, object], replays: Sequence[Mapping[str, object]]) -> ChoiceOutcome:
    """``choice`` and the decisions of the final replays of its bundle (one decision when they all agree)."""
    bundle = str(choice["bundle_id"])
    decisions = tuple(
        sorted({str(r["decision"]) for r in replays if r["purpose"] == "final" and r["bundle_id"] == bundle})
    )
    return ChoiceOutcome(
        policy_id=str(choice["policy_id"]),
        bundle_id=bundle,
        absence_reason=str(choice["absence_reason"]),
        decisions=decisions if bundle else (),
        decision=decisions[0] if bundle and len(decisions) == 1 else None,
    )


def choice_exclusions(assignment: str, outcome: ChoiceOutcome) -> list[Exclusion]:
    """Why ``outcome`` does not settle its assignment under the strict view; none when it does."""
    key = f"{assignment}/{outcome.policy_id}"
    if not outcome.bundle_id:
        return [Exclusion(record="choices", key=key, reason=Reason.NO_ANSWER, detail=outcome.absence_reason)]
    if not outcome.decisions:
        return [Exclusion(record="choices", key=key, reason=Reason.NO_FINAL_GRADE)]
    if outcome.decision is None:
        return [
            Exclusion(record="choices", key=key, reason=Reason.CONFLICTING_GRADES, detail=",".join(outcome.decisions))
        ]
    if outcome.decision not in ("validated", "failed"):
        return [Exclusion(record="choices", key=key, reason=Reason.UNVERIFIED_GRADE, detail=outcome.decision)]
    return []


def by_assignment(table: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = collections.defaultdict(list)
    for row in table:
        grouped[str(row["assignment_id"])].append(row)
    return grouped


def extract(conn: sqlite3.Connection) -> Ledger:
    """The ledger of the results DB ``conn`` (any connection, read-only is enough). Raises
    :class:`LedgerIntegrityError` for a launch whose attempt rows name another assignment than its own."""
    present = results_schema.table_names(conn)
    planned = rows(conn, "SELECT * FROM assignments ORDER BY setup, task, repeat") if "assignments" in present else []
    ids = {str(row["assignment_id"]) for row in planned}
    slots = {(row["setup"], row["task"], row["repeat"]): str(row["assignment_id"]) for row in planned}
    setups = sorted({str(row["setup"]) for row in planned})
    marks = ", ".join("?" * len(setups))
    episodes = rows(conn, f"SELECT {LAUNCH_COLUMNS} FROM episodes WHERE setup IN ({marks}) ORDER BY job, label", setups)
    exclusions: list[Exclusion] = []
    launches: dict[str, list[dict[str, object]]] = collections.defaultdict(list)
    owner: dict[tuple[object, object, object], str] = {}
    for episode in episodes:
        found = slots.get((episode["setup"], episode["kernel"], episode["slot"]))
        if found is None:
            exclusions.append(
                Exclusion(record="episodes", key=key_text(episode, "episodes"), reason=Reason.UNPLANNED_LAUNCH)
            )
            continue
        launches[found].append(episode)
        owner[(episode["run_uid"], episode["job"], episode["label"])] = found
        if episode["returncode"] is None:
            exclusions.append(
                Exclusion(record="episodes", key=key_text(episode, "episodes"), reason=Reason.LAUNCH_WITHOUT_RECORD)
            )
    evidence = {table: table_rows(conn, table, present) for table in EVIDENCE_TABLES}
    for attempt in evidence["attempts"]:
        owning = owner.get((attempt["run_uid"], attempt["job"], attempt["label"]))
        if owning is not None and owning != attempt["assignment_id"]:
            raise LedgerIntegrityError(
                f"attempt {key_text(attempt, 'attempts')} names {attempt['assignment_id']}, its launch is {owning}"
            )
    for table, table_list in evidence.items():
        exclusions += [
            Exclusion(record=table, key=key_text(row, table), reason=Reason.ORPHAN_EVIDENCE)
            for row in table_list
            if row["assignment_id"] not in ids
        ]
    grouped = {table: by_assignment(table_list) for table, table_list in evidence.items()}
    exported: list[AssignmentRow] = []
    for plan in planned:
        assignment = str(plan["assignment_id"])
        own = launches.get(assignment, [])
        costs = grouped["costs"].get(assignment, [])
        if not own:
            exclusions.append(Exclusion(record="assignments", key=assignment, reason=Reason.NOT_STARTED))
        exclusions += [
            Exclusion(
                record="costs",
                key=key_text(row, "costs"),
                reason=Reason.UNKNOWN_COST,
                detail=str(row["unknown_reason"]),
            )
            for row in costs
            if row["completeness"] == "unknown"
        ]
        outcomes = tuple(
            choice_outcome(choice, grouped["replays"].get(assignment, []))
            for choice in sorted(grouped["choices"].get(assignment, []), key=lambda row: str(row["policy_id"]))
        )
        unsettled = [found for outcome in outcomes for found in choice_exclusions(assignment, outcome)]
        if not outcomes:
            unsettled.append(Exclusion(record="assignments", key=assignment, reason=Reason.NO_CHOICE))
        exclusions += unsettled
        launched = tuple(launch_of(episode) for episode in own)
        exported.append(
            AssignmentRow(
                assignment_id=assignment,
                study_revision=str(plan["study_revision"]),
                panel=str(plan["panel"]),
                task=str(plan["task"]),
                task_hash=str(plan["task_hash"]),
                condition=str(plan["condition"]),
                repeat=integer(plan["repeat"]),
                block_id=str(plan["block_id"]),
                setup=str(plan["setup"]),
                feedback_policy=str(plan["feedback_policy"]),
                budget_id=str(plan["budget_id"]),
                launches=launched,
                attempts=summed(launch.attempts for launch in launched) if launched else None,
                spend=spend_of(costs, own),
                choices=outcomes,
                measurements=len(grouped["replays"].get(assignment, [])),
                strict=bool(own) and not unsettled,
            )
        )
    return Ledger(assignments=tuple(exported), exclusions=tuple(exclusions))


def report(ledger: Ledger) -> str:
    """A short Markdown report of ``ledger``: the denominator, the strict view, spend coverage and the exclusions."""
    planned = len(ledger.assignments)
    started = sum(bool(row.launches) for row in ledger.assignments)
    known = [row.spend.output for row in ledger.assignments if row.spend.output is not None]
    reasons = collections.Counter(exclusion.reason.text for exclusion in ledger.exclusions)
    lines = [
        "# Assignment ledger",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| planned assignments | {planned} |",
        f"| started | {started} |",
        f"| strict view | {len(ledger.strict)} |",
        f"| launches | {sum(len(row.launches) for row in ledger.assignments)} |",
        f"| replay measurements | {sum(row.measurements for row in ledger.assignments)} |",
        f"| output tokens, known assignments | {sum(known)} over {len(known)} |",
        f"| output tokens unknown | {planned - len(known)} |",
        "",
        "| exclusion reason | records |",
        "|---|---|",
        *(f"| {reason} | {count} |" for reason, count in sorted(reasons.items())),
    ]
    return "\n".join(lines) + "\n"
