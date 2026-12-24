# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICML B3 (design/05-cost.md): a study launch's attempts and charges reach the study tables when its job is merged,
and the assignment ledger reconciles them into an elapsed search with the final grade apart.

Every fixture runs the real path: the driver's ledger writer, a worker's usage lines or claude transcript, the
planned assignments in the run dir, ``merge_results.merge`` and ``assignment_ledger.extract``."""

import contextlib
import json
import pathlib
import sqlite3

import pytest
from hpcagent_agent.driver import driver_records, token_cost
from hpcagent_agent.harness import runner_common

from hpcagent_bench.harness import results_db, results_schema
from hpcagent_bench.harness.study_rows import Attempt, Cost, record
from hpcagent_bench.results import assignment_ledger, assignments, migrate
from hpcagent_bench.run_layout import ASSIGNMENTS_DB_NAME
from tests.study_plans import arm, task
from tests.test_extract_llr40_episode_rows import KERNEL, job, merged, write_record

#: The fixture's time zero (epoch ms) and its driver's monotonic reading then (s).
T0 = 1_789_000_000_000
MONO0 = 500.0
SETUP = "setup-a"
PLAN = assignments.AssignmentPlan.model_validate(
    {
        "study_revision": "icml-b3-r1",
        "panel": "pilot",
        "budget_id": "cap-30min",
        "frozen_ms": 1_000,
        "repeats": 1,
        "policies": ["delivery"],
        "conditions": [
            arm("on", SETUP),
        ],
        "tasks": [task(KERNEL, known=False)],
    }
)
ASSIGNMENT = assignments.expand(PLAN)[0].assignment_id


def mark(at_s: float) -> driver_records.SpanMark:
    """Both clocks ``at_s`` seconds after the fixture's time zero."""
    return driver_records.SpanMark(T0 + round(at_s * 1000), MONO0 + at_s)


def ledger_line(
    worker_dir: pathlib.Path,
    attempt: int,
    span: tuple[float, float],
    *,
    resumed: bool = False,
    resume_of: int | None = None,
    launch: int | None = None,
    stopped: driver_records.SpanMark | None = None,
) -> None:
    """One line of the driver's attempt ledger, written by the driver's own writer."""
    driver_records.append_attempt(
        worker_dir / token_cost.ATTEMPTS_NAME,
        attempt,
        T0,
        1 if resumed else 0,
        resumed,
        False,
        driver_records.AttemptCause.INFRA if resumed else driver_records.AttemptCause.AGENT,
        resumed,
        started=mark(span[0]),
        stopped=stopped or mark(span[1]),
        launch=launch,
        resume_of=resume_of,
    )


def usage_lines(worker_dir: pathlib.Path, *lines: dict[str, object]) -> None:
    """A runner's usage.jsonl (``runner_common.usage_line`` lines and the driver's resume markers)."""
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (worker_dir / token_cost.USAGE_NAME).write_text(text, encoding="utf-8")


#: The one launch's record: its label, a clean end and the token counters of :data:`SPEC_REQUEST`.
RECORD: dict[str, object] = {
    "episode_id": f"{SETUP}.n0.p0.w0",
    "returncode": 0,
    "fresh_input": 300,
    "cached_input": 700,
    "output": 100,
}


def study_job(tmp_path: pathlib.Path, **record: object) -> tuple[pathlib.Path, pathlib.Path]:
    """A job dir whose run planned :data:`PLAN`, and the worker dir of its one launch (record fields ``record``)."""
    job_dir = job(tmp_path)
    assignments.persist(job_dir / ASSIGNMENTS_DB_NAME, PLAN)
    worker_dir = write_record(job_dir, 0, **{**RECORD, **record}).parent
    return job_dir, worker_dir


def costs(db: pathlib.Path) -> dict[str, dict[str, object]]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        return {str(row["charge_key"]): dict(row) for row in conn.execute("SELECT * FROM costs")}


def attempts(db: pathlib.Path) -> list[dict[str, object]]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM attempts ORDER BY attempt")]


def ledger_row(db: pathlib.Path) -> assignment_ledger.AssignmentRow:
    with results_db.reading(db) as conn:
        ledger = assignment_ledger.extract(conn)
    return next(row for row in ledger.assignments if row.assignment_id == ASSIGNMENT)


def requests(db: pathlib.Path) -> list[dict[str, object]]:
    return [row for row in costs(db).values() if row["charge_kind"] == "request"]


#: The spec's request: 1,000 prompt tokens of which 700 cached, 100 generated of which 40 reasoning.
SPEC_REQUEST = {"input": 300, "cached_input": 700, "output": 60, "reasoning": 40, "ts_ms": T0 + 1_000}


def interrupted(tmp_path: pathlib.Path) -> pathlib.Path:
    """The spec's interrupted fixture: attempt 1 runs 0-8 s and crashes, its resume runs 11-20 s and is accepted;
    one request (the spec's) in attempt 1. Returns the merged DB."""
    job_dir, worker_dir = study_job(tmp_path)
    ledger_line(worker_dir, 1, (0, 8), resumed=True)
    ledger_line(worker_dir, 2, (11, 20), resume_of=1)
    usage_lines(worker_dir, SPEC_REQUEST, {token_cost.USAGE_RESUME_KEY: 2})
    return merged(job_dir)


def test_the_spec_request_charges_f300_c700_o100_and_1100_in_all(tmp_path: pathlib.Path) -> None:
    """design/05-cost.md: 1,000 input including 700 cached and 100 output including 40 reasoning is F=300, C=700,
    O=100 (reasoning a subset of O), 1,100 in all; the provider's own split, not the perfect-prefix fold (which
    would read this first request as 1,000 fresh)."""
    db = interrupted(tmp_path)

    (charge,) = requests(db)
    assert (charge["fresh_input"], charge["cached_input"], charge["output"], charge["reasoning"]) == (300, 700, 100, 40)
    assert (charge["completeness"], charge["attempt"], charge["source"]) == ("observed", 1, "usage.jsonl")
    spend = ledger_row(db).spend
    assert spend.mode == "ledger"
    assert (spend.fresh_input, spend.cached_input, spend.output) == (300, 700, 100)
    assert (spend.fresh_input or 0) + (spend.cached_input or 0) + (spend.output or 0) == 1_100


def test_the_interrupted_fixture_searches_twenty_seconds_with_the_final_grade_apart(tmp_path: pathlib.Path) -> None:
    """design/05-cost.md: start 0, attempt one to 8 s, resume at 11 s, acceptance at 20 s, final grading to 25 s.
    Search is 20 s: 17 s inside attempts, 3 s between. A 2 s judge wait inside attempt one leaves 20 as 20; the 5 s
    final grade is reported apart."""
    db = interrupted(tmp_path)
    with contextlib.closing(results_schema.open_db(db)) as conn, conn:
        for key, attribution, elapsed in (("judge/wait", "judge", 2_000.0), ("final/grade", "final_grade", 5_000.0)):
            record(
                conn,
                Cost(
                    assignment_id=ASSIGNMENT,
                    charge_key=key,
                    charge_kind="span",
                    attribution=attribution,  # type: ignore[arg-type]
                    completeness="observed",
                    elapsed_ms=elapsed,
                ),
            )

    clock = ledger_row(db).clock
    assert (clock.coverage, clock.gaps) == ("complete", ())
    assert (clock.attempts_ms, clock.between_ms, clock.search_ms) == (17_000.0, 3_000, 20_000.0)
    assert clock.final_grade_ms == 5_000.0
    assert clock.clock_jumps == 0
    rows = attempts(db)
    assert [(row["attempt"], row["resume_of"], row["start_utc_ms"], row["stop_utc_ms"]) for row in rows] == [
        (1, None, T0, T0 + 8_000),
        (2, 1, T0 + 11_000, T0 + 20_000),
    ]
    assert {row["assignment_id"] for row in rows} == {ASSIGNMENT}


def test_the_ledger_exports_a_machine_readable_reconciliation_for_a_clean_and_an_interrupted_launch(
    tmp_path: pathlib.Path,
) -> None:
    """The deliverable: ``hpcagent-bench results ledger`` writes each assignment's clock and spend as JSON. The clean
    launch is one attempt 0-20 s; the interrupted one is the spec fixture."""
    clean_job, clean_worker = study_job(tmp_path / "clean")
    ledger_line(clean_worker, 1, (0, 20))
    usage_lines(clean_worker, SPEC_REQUEST)
    readings = {}
    for name, db in (("clean", merged(clean_job)), ("interrupted", interrupted(tmp_path / "interrupted"))):
        out = tmp_path / f"{name}.json"
        assert migrate.main(["ledger", str(db), "--out", str(out)]) == 0
        (row,) = json.loads(out.read_text(encoding="utf-8"))["assignments"]
        readings[name] = (
            row["clock"]["search_ms"],
            row["clock"]["attempts_ms"],
            row["clock"]["between_ms"],
            len(row["clock"]["segments"]),
            row["spend"]["output"],
        )

    assert readings == {"clean": (20_000.0, 20_000.0, 0, 1, 100), "interrupted": (20_000.0, 17_000.0, 3_000, 2, 100)}


def test_a_clock_discontinuity_keeps_the_measured_span_and_flags_the_jump(tmp_path: pathlib.Path) -> None:
    """The wall clock steps an hour forward inside attempt one (UTC 0 -> 3,608 s, monotonic 8 s). The measured 8 s
    stands, the gap to the resume is read on the stepped UTC (3 s), and the jump is counted, not absorbed."""
    job_dir, worker_dir = study_job(tmp_path)
    stepped = driver_records.SpanMark(T0 + 3_608_000, MONO0 + 8)
    ledger_line(worker_dir, 1, (0, 8), resumed=True, stopped=stepped)
    driver_records.append_attempt(
        worker_dir / token_cost.ATTEMPTS_NAME,
        2,
        T0,
        0,
        False,
        False,
        driver_records.AttemptCause.AGENT,
        started=driver_records.SpanMark(T0 + 3_611_000, MONO0 + 11),
        stopped=driver_records.SpanMark(T0 + 3_620_000, MONO0 + 20),
        launch=None,
        resume_of=1,
    )

    clock = ledger_row(merged(job_dir)).clock

    assert clock.clock_jumps == 1
    assert (clock.attempts_ms, clock.between_ms, clock.search_ms) == (17_000.0, 3_000, 20_000.0)


def test_a_partial_request_is_kept_as_an_excluded_charge(tmp_path: pathlib.Path) -> None:
    """A request in flight when attempt one died consumed its prompt: it is recorded (its prompt, no output) and
    excluded, as the limits and the cost card treat it; the spend is the completed request's alone."""
    job_dir, worker_dir = study_job(tmp_path)
    ledger_line(worker_dir, 1, (0, 8), resumed=True)
    ledger_line(worker_dir, 2, (11, 20), resume_of=1)
    lost = {token_cost.USAGE_RESUME_KEY: 2, "lost": "in_flight", "input": 1_200, "cached_input": 0, "output": 0}
    usage_lines(worker_dir, SPEC_REQUEST, lost)
    db = merged(job_dir)

    by_completeness = {row["completeness"]: row for row in requests(db)}

    assert sorted(by_completeness) == ["excluded", "observed"]
    assert by_completeness["excluded"]["attempt"] == 1
    assert by_completeness["excluded"]["unknown_reason"].startswith("lost in flight")
    spend = ledger_row(db).spend
    assert (spend.fresh_input, spend.cached_input, spend.output) == (300, 700, 100)


def test_a_lost_terminal_event_still_charges_each_request_once(tmp_path: pathlib.Path) -> None:
    """A claude transcript whose stream repeats its final assistant event and never writes the closing result: the
    request is charged once with the provider's cache read (a repeated final stream event adds zero)."""
    job_dir, worker_dir = study_job(tmp_path)
    ledger_line(worker_dir, 1, (0, 20))
    usage = {"input_tokens": 200, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 700}
    event = {"type": "assistant", "message": {"id": "msg_1", "usage": usage | {"output_tokens": 100}}}
    (worker_dir / "claude.log").write_text(json.dumps(event) + "\n" + json.dumps(event) + "\n", encoding="utf-8")

    (charge,) = requests(merged(job_dir))

    assert (charge["fresh_input"], charge["cached_input"], charge["output"]) == (300, 700, 100)
    assert charge["reasoning"] is None, "the Messages API reports no reasoning apart: not an observed 0"


def test_a_null_cache_read_in_a_claude_transcript_is_unknown(tmp_path: pathlib.Path) -> None:
    """An engine that sends ``cache_read_input_tokens: null`` observed no cache read: F and C stay unknown."""
    job_dir, worker_dir = study_job(tmp_path)
    ledger_line(worker_dir, 1, (0, 20))
    usage = {"input_tokens": 1_000, "cache_read_input_tokens": None, "output_tokens": 100}
    event = {"type": "assistant", "message": {"id": "msg_1", "usage": usage}}
    (worker_dir / "claude.log").write_text(json.dumps(event) + "\n", encoding="utf-8")

    (charge,) = requests(merged(job_dir))

    assert (charge["fresh_input"], charge["cached_input"], charge["output"]) == (None, None, 100)


def test_a_provider_without_cache_details_leaves_fresh_and_cached_unknown(tmp_path: pathlib.Path) -> None:
    """A provider that sent no cache detail (``cached_input`` null in its usage line): F and C are unknown, never
    the whole prompt as fresh and 0 cached; the output stays observed. The assignment's split then comes from the
    launch's record."""
    job_dir, worker_dir = study_job(tmp_path)
    ledger_line(worker_dir, 1, (0, 20))
    usage_lines(worker_dir, {"input": 1_000, "cached_input": None, "output": 100, "reasoning": None})
    db = merged(job_dir)

    (charge,) = requests(db)

    assert (charge["fresh_input"], charge["cached_input"], charge["output"], charge["reasoning"]) == (
        None,
        None,
        100,
        None,
    )
    spend = ledger_row(db).spend
    assert spend.mode == "mixed", "the prompt split is the record's transcript fold, the output the provider's"
    assert (spend.fresh_input, spend.cached_input, spend.output) == (300, 700, 100)


def reported_calls(tmp_path: pathlib.Path, *usages: dict[str, object]) -> assignment_ledger.AssignmentRow:
    """The ledger row of a search whose provider sent ``usages``, its record summed from the same lines."""
    lines = [dict(runner_common.openai_usage(usage)) for usage in usages]
    counted = token_cost.usage_lines_cost([json.dumps(line) + "\n" for line in lines])
    record = {name: counted[name] for name in ("fresh_input", "cached_input", "output", "turns")}
    job_dir, worker_dir = study_job(tmp_path, **record)
    ledger_line(worker_dir, 1, (0, 20))
    usage_lines(worker_dir, *lines)
    return ledger_row(merged(job_dir))


def call(prompt: int, cached: int | None, **completion: int) -> dict[str, object]:
    return {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}, **completion}


# Reproducer: the ICML review's runs reported 18 output tokens and no incomplete field for each of the first two.
@pytest.mark.parametrize("second", [call(600, 0), {}])
def test_an_output_count_the_provider_left_out_makes_the_output_unknown(
    tmp_path: pathlib.Path, second: dict[str, object]
) -> None:
    row = reported_calls(tmp_path, call(500, 0, completion_tokens=18), second)
    assert (row.spend.output, row.observed.output) == (None, 18)
    assert "a request without its output count" in row.observed.incomplete


def test_a_response_without_usage_makes_the_prompt_split_unknown(tmp_path: pathlib.Path) -> None:
    row = reported_calls(tmp_path, call(500, 0, completion_tokens=18), {})
    assert (row.spend.fresh_input, row.spend.cached_input) == (None, None)
    assert row.observed.fresh_input == 500


def test_an_output_count_of_zero_is_a_count(tmp_path: pathlib.Path) -> None:
    row = reported_calls(tmp_path, call(500, 0, completion_tokens=18), call(600, 0, completion_tokens=0))
    assert row.spend.output == 18
    assert row.observed.incomplete == ()


def test_the_limiter_charges_the_whole_launch_less_the_throttled_wait(tmp_path: pathlib.Path) -> None:
    """The wall-clock limiter runs one clock over the launch (20 s here, the 3 s resume delay included) and moves its
    deadline by a throttled wait (1 s): 19 s charged against a 15 s limit is 4 s over. The token limits count the
    request lost in flight, the cost does not."""
    job_dir, worker_dir = study_job(
        tmp_path,
        limits={"max_tokens": 9_000, "max_output_tokens": 0, "timeout_seconds": 15},
        throttled_seconds=1.0,
        tokens_billed=1_100,
        tokens_lost_fresh_input=1_200,
        cause="limit",
    )
    ledger_line(worker_dir, 1, (0, 8), resumed=True)
    ledger_line(worker_dir, 2, (11, 20), resume_of=1)

    (launch,) = ledger_row(merged(job_dir)).launches

    cap = launch.cap
    assert (cap.time_limit_s, cap.used_ms, cap.throttled_ms, cap.overrun_ms) == (15, 19_000.0, 1_000.0, 4_000.0)
    assert (cap.token_limit, cap.tokens_used, cap.cause) == (9_000, 2_300, "limit")


def test_the_wait_for_an_extensions_job_is_downtime_and_its_clock_goes_on(tmp_path: pathlib.Path) -> None:
    """notes/KIMI.md: 8 s, then an hour until the extension's job starts, then 10 s. The search is 18 s, the hour is
    downtime, and the extension's limiter counts on from the 8 s its episode had run."""
    hour = 3_600
    db = tmp_path / "results.db"
    assignments.persist(db, PLAN)
    with contextlib.closing(results_schema.open_db(db)) as conn, conn:
        results_db.ensure_setup(conn, results_db.Setup(SETUP, "c", "cpu"))
        for job_id, attempt, begin, length, mode in ((9, 1, 0, 8, ""), (10, 2, hour, 10, "resume")):
            label = f"{SETUP}.n0.p0.w0"
            episode = results_db.ensure_episode(conn, SETUP, label, job_id, 1)
            started = T0 + (begin - (8 if mode else 0)) * 1000
            conn.execute(
                "UPDATE episodes SET kernel = ?, returncode = 124, throttled_seconds = 0, time_limit_s = 30, "
                "launch_mode = ?, start_ms = ? WHERE id = ?",
                (KERNEL, mode, started, episode),
            )
            anchors = {"start_utc_ms": T0 + begin * 1000, "stop_utc_ms": T0 + (begin + length) * 1000}
            key = {"job": job_id, "label": label, "attempt": attempt, "assignment_id": ASSIGNMENT}
            record(conn, Attempt(run_uid="0", **key, **anchors))
            record(
                conn,
                Cost(
                    **key,
                    charge_key=f"span/{job_id}",
                    charge_kind="span",
                    attribution="search",
                    completeness="observed",
                    elapsed_ms=length * 1000.0,
                ),
            )

    row = ledger_row(db)

    assert (row.clock.coverage, row.clock.search_ms, row.clock.between_ms) == ("complete", 18_000.0, 0)
    assert row.clock.downtime_ms == (hour - 8) * 1000
    assert [launch.cap.used_ms for launch in row.launches] == [8_000.0, 18_000.0]


def test_an_extension_with_zero_resumes_charges_only_its_own_attempt(tmp_path: pathlib.Path) -> None:
    """notes/KIMI.md: a timed-out episode extended in a new launch (``launch_kind`` extend, ``resumes`` 0) restores
    its ledger and transcript. Its rows are its own attempt alone, which continues the restored attempt one; the
    restored request is the first launch's, never charged again here."""
    job_dir, worker_dir = study_job(tmp_path, launch=2, launch_kind="extend", resumes=0)
    ledger_line(worker_dir, 1, (0, 8))
    ledger_line(worker_dir, 2, (100, 110), resume_of=1, launch=2)
    usage_lines(
        worker_dir,
        SPEC_REQUEST,
        {token_cost.USAGE_RESUME_KEY: 2},
        {"input": 50, "cached_input": 1_000, "output": 10, "reasoning": 0},
    )
    db = merged(job_dir)

    rows = attempts(db)
    assert [(row["attempt"], row["resume_of"], row["launch_kind"]) for row in rows] == [(2, 1, "extend")]
    (charge,) = requests(db)
    assert (charge["attempt"], charge["fresh_input"], charge["cached_input"], charge["output"]) == (2, 50, 1_000, 10)


def test_a_launch_of_no_planned_assignment_writes_no_study_rows(tmp_path: pathlib.Path) -> None:
    """A run without a plan (every run before the study) keeps its tables empty: no attempt or charge is invented."""
    job_dir = job(tmp_path)
    worker_dir = write_record(job_dir, 0, episode_id=f"{SETUP}.n0.p0.w0").parent
    ledger_line(worker_dir, 1, (0, 20))
    usage_lines(worker_dir, SPEC_REQUEST)
    db = merged(job_dir)

    assert (attempts(db), costs(db)) == ([], {})


def test_an_older_ledger_line_leaves_its_span_unknown_and_the_search_unreconstructed(tmp_path: pathlib.Path) -> None:
    """A ledger line from a driver before the span fields: the attempt is recorded without UTC anchors, its span
    charge is unknown with its reason, and the search time stays None (never filled from the timeout)."""
    job_dir, worker_dir = study_job(tmp_path)
    line = {"attempt": 1, "start_ms": T0, "end_ms": T0 + 20_000, "returncode": 0, "cause": "agent"}
    (worker_dir / token_cost.ATTEMPTS_NAME).write_text(json.dumps(line) + "\n", encoding="utf-8")
    db = merged(job_dir)

    (row,) = attempts(db)
    assert (row["start_utc_ms"], row["stop_utc_ms"]) == (None, None)
    (span,) = [charge for charge in costs(db).values() if charge["charge_kind"] == "span"]
    assert span["completeness"] == "unknown" and span["unknown_reason"]
    clock = ledger_row(db).clock
    assert clock.coverage == "partial"
    assert clock.search_ms is None and clock.attempts_ms is None


def test_a_launch_without_record_leaves_the_search_unknown_and_keeps_its_segments(tmp_path: pathlib.Path) -> None:
    """A launch whose driver died before its record: the attempt that was recorded stays a segment, the search time
    is None, and the gap is named."""
    db = tmp_path / "results.db"
    assignments.persist(db, PLAN)
    with contextlib.closing(results_schema.open_db(db)) as conn, conn:
        results_db.ensure_setup(conn, results_db.Setup(SETUP, "c", "cpu"))
        episode = results_db.ensure_episode(conn, SETUP, f"{SETUP}.n0.p0.w0", 9, 1)
        conn.execute("UPDATE episodes SET kernel = ? WHERE id = ?", (KERNEL, episode))
        record(
            conn,
            Attempt(
                run_uid="0",
                job=9,
                label=f"{SETUP}.n0.p0.w0",
                attempt=1,
                assignment_id=ASSIGNMENT,
                start_utc_ms=T0,
                stop_utc_ms=T0 + 8_000,
            ),
        )

    clock = ledger_row(db).clock

    assert clock.coverage == "partial"
    assert "a launch without record" in clock.gaps
    assert clock.search_ms is None
    assert [(one.attempt, one.start_utc_ms) for one in clock.segments] == [(1, T0)]
