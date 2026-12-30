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
import itertools
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NamedTuple

import pydantic
from hpcagent_agent.coded import Coded

from hpcagent_bench.harness import results_schema
from hpcagent_bench.harness.attempt_costs import NO_PROMPT_COUNT

__all__ = [
    "FIELD_MAP",
    "AssignmentRow",
    "CapUsage",
    "CaptureHistory",
    "CaptureHistory",
    "ChoiceOutcome",
    "ClockSegment",
    "Exclusion",
    "FieldMapEntry",
    "Launch",
    "Ledger",
    "LedgerIntegrityError",
    "ObservedSpend",
    "Reason",
    "SearchClock",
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
        (
            "launch.effort",
            "episodes",
            "$.effort of resources",
            "name",
            "None: no model, or a record before 1.2.1",
            "'' = a request without an effort",
            "48",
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
            "NULL when any launch lacks it (observed.incomplete says why)",
            "per launch, its search request charges when they cover it, else its record's counters (final attempt), never both",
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
            "observed.*",
            "costs | episodes",
            "as spend.*",
            "tokens",
            "None without usage evidence",
            "the observed subtotal; a lower bound while observed.incomplete names a reason",
            "study tables",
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
        (
            "clock.segments",
            "attempts | costs",
            "start_utc_ms, stop_utc_ms, clock_domain | elapsed_ms of the attempt's span charge",
            "ms",
            "NULL = not observed (a lost terminal event, an older driver)",
            "one per attempt, ordered by UTC start; measured_ms is monotonic inside its clock domain",
            "study tables",
        ),
        (
            "clock.attempts_ms",
            "costs",
            "elapsed_ms (span, search)",
            "ms",
            "None unless every attempt's span was measured",
            "monotonic time inside attempts, judge waits included once",
            "study tables",
        ),
        (
            "clock.between_ms",
            "attempts",
            "next start_utc_ms - stop_utc_ms, inside one launch",
            "ms",
            "None unless every anchor is known and no gap is negative",
            "resume and relaunch delays, on the UTC anchors",
            "study tables",
        ),
        (
            "clock.downtime_ms",
            "attempts",
            "next start_utc_ms - stop_utc_ms, from one launch to the next",
            "ms",
            "as between_ms",
            "outside the episode clock and so outside search_ms (an extension or a rerun waiting for its job)",
            "study tables",
        ),
        (
            "launch.cap.used_ms",
            "attempts | costs | episodes",
            "attempts + gaps of the launch + (first start - start_ms of a resumed launch) - throttled_seconds",
            "ms",
            "None when a term is None",
            "what the wall-clock limiter charged: throttled waits moved its deadline",
            "study tables",
        ),
        (
            "launch.cap.overrun_ms",
            "derived",
            "max(0, used_ms - time_limit_s)",
            "ms",
            "None without a limit or a used_ms",
            "the time to end the agent past its deadline",
            "study tables",
        ),
        (
            "launch.cap.tokens_used",
            "episodes",
            "billed_tokens + lost_*_tokens",
            "tokens",
            "None without a record, or when a fresh relaunch hides which attempt lost a request",
            "the token limits are per attempt: the final one, its resumed legs included",
            "24",
        ),
        (
            "clock.search_ms",
            "attempts | costs",
            "attempts_ms + between_ms",
            "ms",
            "None when either is None (never filled from a configured timeout)",
            "each launch's first attempt start through its submission or cutoff",
            "study tables",
        ),
        (
            "clock.final_grade_ms",
            "costs",
            "elapsed_ms (span, final_grade)",
            "ms",
            "None without a final-grade span",
            "never part of search_ms",
            "study tables",
        ),
        (
            "captures.turn_bundles",
            "captures",
            "count(distinct bundle_id) where boundary = turn",
            "bundles",
            "a lower bound unless captures.complete",
            "a cutoff folder and an observer fault count in no turn",
            "study tables",
        ),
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


class CapUsage(Strict):
    """What a launch's limits allowed and what they charged (design/05-cost.md, cap usage); None = not known.
    ``throttled_ms`` is the waiting the limiter excluded, ``cause`` why the final attempt ended."""

    time_limit_s: int | None
    used_ms: float | None
    throttled_ms: float | None
    overrun_ms: float | None
    token_limit: int | None
    tokens_used: int | None
    output_token_limit: int | None
    cause: str


class Launch(Strict):
    """One episode of an assignment, as recorded; None = not recorded."""

    job: int
    label: str
    launch: int | None
    launch_kind: str
    result: str | None
    attempts: int | None
    effort: str | None
    time_limit_s: int | None
    wall_ms: int | None
    cap: CapUsage


class Spend(Strict):
    """The whole-assignment search spend, a component None when not known in full (:class:`ObservedSpend` then holds
    what was observed): ``ledger`` from the B3 request charges, ``episodes`` from the launches' token counters,
    ``mixed`` from both, each launch and component read from one of them only."""

    mode: Literal["ledger", "episodes", "mixed", "none"]
    fresh_input: int | None
    cached_input: int | None
    output: int | None
    effective: int | None


class ObservedSpend(Strict):
    """The observed part of an assignment's search spend, a lower bound where :attr:`incomplete` says why a total is
    not known; None = no usage evidence for the component."""

    fresh_input: int | None
    cached_input: int | None
    output: int | None
    incomplete: tuple[str, ...]


class ClockSegment(Strict):
    """One attempt's run: its UTC anchors, its clock domain and the monotonic length measured there; None = not
    observed."""

    job: int
    label: str
    attempt: int
    clock_domain: str
    start_utc_ms: int | None
    stop_utc_ms: int | None
    measured_ms: float | None


class SearchClock(Strict):
    """An assignment's elapsed search (design/05-cost.md): the monotonic time inside its attempts plus the UTC gaps
    between the attempts of one launch; the downtime from a launch to the next (outside the episode clock) and the
    final grade stand apart. ``coverage`` is ``complete`` only when every term is known; otherwise
    ``gaps`` names what is missing, the segments stay and the totals that need a missing term are None.
    ``clock_jumps`` counts attempts whose UTC anchors disagree with their measured span by more than
    :data:`CLOCK_JUMP_MS` (the span stands)."""

    coverage: Literal["complete", "partial", "none"]
    gaps: tuple[str, ...]
    segments: tuple[ClockSegment, ...]
    attempts_ms: float | None
    between_ms: int | None
    downtime_ms: int | None
    search_ms: float | None
    clock_jumps: int
    final_grade_ms: float | None


class CaptureHistory(Strict):
    """The candidates captured over an assignment's launches (``captures``): its completed turns, the distinct bundles
    among them, its explicit submissions, its cutoff folders (a diagnostic, in no turn count) and its observer faults.
    ``complete`` only when every launch left captures and none of them a fault, so no turns then means the agent
    wrote nothing; ``reasons`` names what is missing."""

    turns: int
    turn_bundles: int
    submits: int
    cutoffs: int
    faults: int
    complete: bool
    reasons: tuple[str, ...]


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
    observed: ObservedSpend
    clock: SearchClock
    captures: CaptureHistory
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
    "launch_mode, turns, cause, start_ms, throttled_seconds, token_limit, output_token_limit, billed_tokens, "
    "lost_fresh_input_tokens, lost_cached_input_tokens, lost_output_tokens, fresh_relaunches, "
    "fresh_input_tokens, cached_input_tokens, output_tokens, effective_tokens, crashed_effective_tokens, "
    "json_extract(NULLIF(resources, ''), '$.effort') AS effort"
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


def tokens_charged(episode: Mapping[str, object]) -> int | None:
    """The final attempt's tokens as its token limits count them, requests lost in flight included; None when a fresh
    relaunch hides which attempt lost them."""
    lost = sum(optional(episode[f"lost_{part}_tokens"]) or 0 for part in ("fresh_input", "cached_input", "output"))
    if lost and optional(episode["fresh_relaunches"]):
        return None
    return integer(episode["billed_tokens"]) + lost


def cap_usage(episode: Mapping[str, object], segments: Sequence[ClockSegment]) -> CapUsage:
    """The :class:`CapUsage` of ``episode``, whose attempts are ``segments`` in UTC order. A resumed launch's clock
    starts at what its episode had already run (``episodes.start_ms`` lies that far back)."""
    recorded = episode["returncode"] is not None
    limit = optional(episode["time_limit_s"])
    throttled_s = real(episode["throttled_seconds"])
    inside, between = measured_total(segments), gap_total(segments)
    started = optional(episode["start_ms"])
    carried: int | None = 0
    if episode["launch_mode"] == "resume":
        first = segments[0].start_utc_ms if segments else None
        carried = None if first is None or started is None else first - started
    used = None
    if recorded and inside is not None and between is not None and carried is not None and throttled_s is not None:
        used = carried + inside + between - throttled_s * 1000
    return CapUsage(
        time_limit_s=limit,
        used_ms=used,
        throttled_ms=None if throttled_s is None else throttled_s * 1000,
        overrun_ms=max(0.0, used - limit * 1000) if used is not None and limit else None,
        token_limit=optional(episode["token_limit"]),
        tokens_used=tokens_charged(episode) if recorded else None,
        output_token_limit=optional(episode["output_token_limit"]),
        cause=str(episode["cause"]),
    )


def launch_of(episode: Mapping[str, object], segments: Sequence[ClockSegment]) -> Launch:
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
        effort=None if episode["effort"] is None else str(episode["effort"]),
        time_limit_s=optional(episode["time_limit_s"]),
        wall_ms=wall if recorded and wall else None,
        cap=cap_usage(episode, segments),
    )


def summed(values: Iterable[object]) -> int | None:
    """The sum, None when any term is None."""
    total = 0
    for value in values:
        if value is None:
            return None
        total += integer(value)
    return total


#: The token components of a spend, and the ones that split one prompt: read together from one source, because the
#: provider's split and the transcript fold's (docs/token_accounting.md) may differ.
COMPONENTS = ("fresh_input", "cached_input", "output")
PROMPT_SPLIT = ("fresh_input", "cached_input")


class Usage(NamedTuple):
    """Component counts read from one source (``mode`` "" = no usage evidence), the components whose count is short
    of the whole, and why."""

    mode: Literal["ledger", "episodes", ""]
    counts: Mapping[str, int | None]
    short: frozenset[str]
    reasons: tuple[str, ...]
    #: The components the provider left out of a request. The launch's record is summed from the same responses, so it
    #: cannot supply them.
    unreported: frozenset[str] = frozenset()

    def of(self, names: Sequence[str]) -> int:
        return sum(self.counts[name] or 0 for name in names)

    def covers(self, names: Sequence[str]) -> bool:
        return bool(self.mode) and self.short.isdisjoint(names)


def known_sum(values: Iterable[object]) -> int | None:
    """The sum of the known values; None without one."""
    known = [integer(value) for value in values if value is not None]
    return sum(known) if known else None


def launch_key(row: Mapping[str, object]) -> tuple[object, object]:
    return (row["job"], row["label"])


def launch_chains(episodes: Sequence[Mapping[str, object]]) -> list[list[Mapping[str, object]]]:
    """The launches grouped by session: a ``resume`` launch continues the one before it, and its record counts the
    restored transcript again, so a chain's last record covers the whole chain."""
    chains: list[list[Mapping[str, object]]] = []
    for episode in sorted(episodes, key=lambda row: (optional(row["launch"]) or 1, integer(row["job"]))):
        if chains and episode["launch_mode"] == "resume":
            chains[-1].append(episode)
        else:
            chains.append([episode])
    return chains


#: Why a launch leaves its assignment's spend short.
UNCOVERED_LAUNCH = "a launch without record or request charges"


def record_usage(chain: Sequence[Mapping[str, object]]) -> Usage:
    """The token counters of ``chain``'s latest record. They are the final attempt's, so tokens an earlier attempt
    spent leave them short; a record that took turns and counted nothing holds no usage evidence."""
    recorded = [row for row in chain if row["returncode"] is not None]
    reasons = [UNCOVERED_LAUNCH] if len(recorded) < len(chain) else []
    counts: dict[str, int | None] = dict.fromkeys(COMPONENTS)
    if recorded:
        last = recorded[-1]
        counts = {name: integer(last[f"{name}_tokens"]) for name in COMPONENTS}
        if not any(counts.values()) and integer(last["turns"]):
            counts = dict.fromkeys(COMPONENTS)
            reasons.append("a record without token counts")
        elif integer(last["crashed_effective_tokens"]):
            reasons.append("an earlier attempt whose token split the record lacks")
    counted = counts["output"] is not None
    return Usage("episodes" if counted else "", counts, frozenset(COMPONENTS if reasons else ()), tuple(reasons))


def request_usage(chain: Sequence[Mapping[str, object]], charges: Sequence[Mapping[str, object]]) -> Usage:
    """The search request ``charges`` of ``chain``, each once, excluded ones left out. An unknown charge or a launch
    without one leaves every component short, a missing count its own component."""
    charged = [row for row in charges if row["completeness"] != "excluded"]
    observed = [row for row in charged if row["completeness"] == "observed"]
    counts = {name: known_sum(row[name] for row in observed) for name in COMPONENTS}
    missing = [name for name in COMPONENTS if any(row[name] is None for row in observed)]
    whole: list[str] = []
    if len(observed) < len(charged):
        whole.append("a request charge of unknown completeness")
    if len(chain) > 1 and not {launch_key(row) for row in chain} <= {launch_key(row) for row in charged}:
        whole.append(UNCOVERED_LAUNCH)
    reasons = (*whole, *(f"a request without its {name} count" for name in missing))
    unreported = {"output"} & set(missing)
    if any(row["unknown_reason"] == NO_PROMPT_COUNT for row in observed):
        unreported |= set(PROMPT_SPLIT)
    short = frozenset(COMPONENTS if whole else missing) | unreported
    return Usage("ledger" if observed else "", counts, short, reasons, frozenset(unreported))


def chosen_usage(requests: Usage, record: Usage, names: Sequence[str]) -> Usage:
    """The one source the components ``names`` are read from. Requests that cover them win unless they total less
    than the record (a compaction's own request is in the counters only), then a record that covers them, then
    the requests when they cover one of them, then whichever observed more. A component the provider left out of a
    request stays short whichever source observed more of it."""
    if not requests.unreported.isdisjoint(names):
        if requests.of(names) >= record.of(names):
            return requests
        return record._replace(short=record.short | set(names), reasons=(*record.reasons, *requests.reasons))
    if requests.covers(names) and requests.of(names) >= record.of(names):
        return requests
    if record.covers(names) or not (requests.mode or requests.reasons):
        return record
    if not record.mode or any(requests.covers((name,)) for name in names):
        return requests
    return requests if requests.of(names) >= record.of(names) else record


def spend_of(
    costs: Sequence[Mapping[str, object]], episodes: Sequence[Mapping[str, object]]
) -> tuple[Spend, ObservedSpend]:
    """The search spend of one assignment and its observed part. Its prompt split and its output are each read, per
    launch chain, from the search request charges or from the record's counters (:func:`chosen_usage`), never from
    both. Spans and charges of another attribution are no token evidence."""
    requests: dict[tuple[object, object], list[Mapping[str, object]]] = collections.defaultdict(list)
    for row in costs:
        if row["charge_kind"] == "request" and row["attribution"] == "search":
            requests[launch_key(row)].append(row)
    chains = launch_chains(episodes)
    reasons: list[str] = []
    unplaced = requests.pop((None, ""), [])
    parts: list[tuple[list[Mapping[str, object]], list[Mapping[str, object]]]] = [
        (chain, [row for episode in chain for row in requests.pop(launch_key(episode), [])]) for chain in chains
    ]
    # A charge whose launch has no episode row is a launch of its own.
    parts += [([], charges) for charges in requests.values()]
    if unplaced and len(parts) <= 1:
        chain, charges = parts[0] if parts else ([], [])
        parts = [(chain, [*charges, *unplaced])]
    elif unplaced:
        reasons.append("a request charge that names no launch")
    totals: dict[str, list[int | None]] = {name: [] for name in COMPONENTS}
    short: set[str] = set(COMPONENTS if reasons else ())
    modes: set[str] = set()
    unreported = False
    for chain, charges in parts:
        ledger, record = request_usage(chain, charges), record_usage(chain)
        unreported |= bool(ledger.unreported)
        for names in (PROMPT_SPLIT, ("output",)):
            usage = chosen_usage(ledger, record, names)
            modes |= {usage.mode} - {""}
            short |= usage.short & set(names)
            if not usage.short.isdisjoint(names):
                reasons += usage.reasons
            for name in names:
                totals[name].append(usage.counts[name])
    observed = {name: known_sum(values) for name, values in totals.items()}
    effective = None
    if modes == {"episodes"} and not unreported and all(row["returncode"] is not None for row in episodes):
        effective = sum(
            integer(chain[-1]["effective_tokens"]) + integer(chain[-1]["crashed_effective_tokens"]) for chain in chains
        )
    return (
        Spend(
            mode="none" if not modes else "mixed" if len(modes) > 1 else "ledger" if "ledger" in modes else "episodes",
            effective=effective,
            **{name: None if name in short else count for name, count in observed.items()},
        ),
        ObservedSpend(incomplete=tuple(dict.fromkeys(reasons)), **observed),
    )


#: How far an attempt's UTC anchors may disagree with its monotonic span before it counts as a clock jump: a second,
#: well above the reading delay between the two clocks.
CLOCK_JUMP_MS = 1_000


def real(value: object) -> float | None:
    """A REAL column's value; None stays None."""
    if value is None:
        return None
    if not isinstance(value, int | float):
        raise TypeError(f"expected a number, got {value!r}")
    return float(value)


def span_sum(costs: Sequence[Mapping[str, object]], attribution: str) -> float | None:
    """The summed ``elapsed_ms`` of the span charges of ``attribution``; None without one or with an unknown one."""
    spans = [
        real(row["elapsed_ms"]) for row in costs if row["charge_kind"] == "span" and row["attribution"] == attribution
    ]
    known = [span for span in spans if span is not None]
    return sum(known) if spans and len(known) == len(spans) else None


def segment_of(row: Mapping[str, object], measured: Mapping[tuple[object, ...], float | None]) -> ClockSegment:
    key = (row["job"], row["label"], row["attempt"])
    return ClockSegment(
        job=integer(row["job"]),
        label=str(row["label"]),
        attempt=integer(row["attempt"]),
        clock_domain=str(row["clock_domain"]),
        start_utc_ms=optional(row["start_utc_ms"]),
        stop_utc_ms=optional(row["stop_utc_ms"]),
        measured_ms=measured.get(key),
    )


def jumped(segment: ClockSegment) -> bool:
    """Whether ``segment``'s UTC anchors disagree with its measured span by more than :data:`CLOCK_JUMP_MS`."""
    if segment.start_utc_ms is None or segment.stop_utc_ms is None or segment.measured_ms is None:
        return False
    return abs(segment.stop_utc_ms - segment.start_utc_ms - segment.measured_ms) > CLOCK_JUMP_MS


def segments_of(
    attempts: Sequence[Mapping[str, object]], costs: Sequence[Mapping[str, object]]
) -> tuple[ClockSegment, ...]:
    """One assignment's attempts with their measured spans, in UTC order (an attempt without an anchor last)."""
    measured: dict[tuple[object, ...], float | None] = {
        (row["job"], row["label"], row["attempt"]): real(row["elapsed_ms"])
        for row in costs
        if row["charge_kind"] == "span" and row["attribution"] == "search"
    }
    return tuple(
        sorted(
            (segment_of(row, measured) for row in attempts),
            key=lambda one: (one.start_utc_ms is None, one.start_utc_ms or 0, one.job, one.label, one.attempt),
        )
    )


def of_launch(segments: Sequence[ClockSegment], job: object, label: object) -> tuple[ClockSegment, ...]:
    return tuple(one for one in segments if (one.job, one.label) == (job, label))


def measured_total(segments: Sequence[ClockSegment]) -> float | None:
    """The monotonic time inside ``segments``; None without any or with an unmeasured one."""
    spans = [one.measured_ms for one in segments if one.measured_ms is not None]
    return sum(spans) if segments and len(spans) == len(segments) else None


def gap_total(segments: Sequence[ClockSegment]) -> int | None:
    """The UTC gaps between consecutive ``segments``; None without any, with a missing anchor or a negative gap."""
    total = 0
    for before, after in itertools.pairwise(segments):
        if before.stop_utc_ms is None or after.start_utc_ms is None or after.start_utc_ms < before.stop_utc_ms:
            return None
        total += after.start_utc_ms - before.stop_utc_ms
    return total if segments else None


def search_clock(
    segments: Sequence[ClockSegment], costs: Sequence[Mapping[str, object]], unrecorded: bool
) -> SearchClock:
    """The :class:`SearchClock` of one assignment's ``segments`` and ``costs`` rows; ``unrecorded`` when a launch of
    it has no record (its last attempts may be missing)."""
    gaps: list[str] = ["a launch without record"] if unrecorded else []
    if not segments:
        gaps.append("no attempt recorded")
    attempts_ms = measured_total(segments)
    if segments and attempts_ms is None:
        gaps.append("an attempt without a measured span")
    anchored = all(one.start_utc_ms is not None and one.stop_utc_ms is not None for one in segments)
    whole = gap_total(segments)
    launches = dict.fromkeys((one.job, one.label) for one in segments)
    inside = [gap_total(of_launch(segments, job, label)) for job, label in launches]
    between = summed(inside) if segments and whole is not None else None
    if not anchored:
        gaps.append("an attempt without UTC anchors")
    elif segments and between is None:
        gaps.append("attempts overlap in UTC")
    return SearchClock(
        coverage="none" if not segments else "partial" if gaps else "complete",
        gaps=tuple(gaps),
        segments=tuple(segments),
        attempts_ms=attempts_ms,
        between_ms=between,
        downtime_ms=None if whole is None or between is None else whole - between,
        search_ms=None if gaps or attempts_ms is None or between is None else attempts_ms + between,
        clock_jumps=sum(jumped(one) for one in segments),
        final_grade_ms=span_sum(costs, "final_grade"),
    )


def capture_history(
    captures: Sequence[Mapping[str, object]], launches: Sequence[Mapping[str, object]]
) -> CaptureHistory:
    """The captures of an assignment that ran ``launches``."""
    sound = [row for row in captures if row["status"] != "observer_fault"]
    turns = [row for row in sound if row["boundary"] == "turn"]
    captured = {(row["job"], row["label"]) for row in captures}
    missing = [f"launch {row['job']}/{row['label']} left no captures" for row in launches]
    reasons = [text for text, row in zip(missing, launches, strict=True) if (row["job"], row["label"]) not in captured]
    reasons += [str(row["reason"]) for row in captures if row["status"] == "observer_fault"]
    return CaptureHistory(
        turns=len(turns),
        turn_bundles=len({row["bundle_id"] for row in turns if row["bundle_id"]}),
        submits=sum(row["boundary"] == "submit" for row in sound),
        cutoffs=sum(row["boundary"] == "cutoff" for row in sound),
        faults=len(captures) - len(sound),
        complete=bool(launches) and not reasons,
        reasons=tuple(sorted(set(reasons))),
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
            if row["charge_kind"] == "request" and row["completeness"] == "unknown"
        ]
        outcomes = tuple(
            choice_outcome(choice, grouped["replays"].get(assignment, []))
            for choice in sorted(grouped["choices"].get(assignment, []), key=lambda row: str(row["policy_id"]))
        )
        unsettled = [found for outcome in outcomes for found in choice_exclusions(assignment, outcome)]
        if not outcomes:
            unsettled.append(Exclusion(record="assignments", key=assignment, reason=Reason.NO_CHOICE))
        exclusions += unsettled
        spend, observed = spend_of(costs, own)
        segments = segments_of(grouped["attempts"].get(assignment, []), costs)
        launched = tuple(launch_of(episode, of_launch(segments, episode["job"], episode["label"])) for episode in own)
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
                spend=spend,
                observed=observed,
                clock=search_clock(
                    segments,
                    costs,
                    any(episode["returncode"] is None for episode in own),
                ),
                captures=capture_history(grouped["captures"].get(assignment, []), own),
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
        f"| search time known | {sum(row.clock.search_ms is not None for row in ledger.assignments)} |",
        "",
        "| exclusion reason | records |",
        "|---|---|",
        *(f"| {reason} | {count} |" for reason, count in sorted(reasons.items())),
    ]
    return "\n".join(lines) + "\n"
