# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``extract_llr40.read_db`` carries the RECORDED packet (``setups.packet``) onto every observation,
the same way it carries ``harness`` -- so a downstream reader never has to parse the setup name to know
which packet a setup ran.
"""

import contextlib
import pathlib

import pytest

from hpcagent_bench.harness import record_identity, results_db, results_schema
from hpcagent_bench.results import cheats
from hpcagent_bench.results import extract as extract_llr40
from tests.results_seed import STAMP as GRADE_STAMP


def one_submission(db_path: pathlib.Path, episode_id: str, packet: str) -> None:
    """One credited grade of ``episode_id``, its setup recorded under ``packet``, no timed cells."""
    setup = record_identity.setup_of(episode_id)
    with contextlib.closing(results_schema.open_db(db_path)) as conn:
        results_db.ensure_setup(
            conn, results_db.Setup(setup, "c", "cpu", study="llr-focus40", model="qwen38", packet=packet)
        )
        run = results_db.ensure_episode(conn, setup, episode_id, results_schema.LOCAL_JOB)
        values = {
            "preset": "fuzzed",
            "datatype": "float64",
            "source_mode": "restricted",
            "baseline": "c",
            "build_ok": 1,
            "correct": 1,
            "speedup": 2.0,
            "credited_speedup": 2.0,
            "suspect": 0,
        }
        results_db.add_grade(conn, run, "k", "submit", ts_ms=10, values=GRADE_STAMP | values)
        conn.commit()


def submission_rows(db_path: pathlib.Path) -> list[dict]:
    db = extract_llr40.Database(db_path, "621383", db_path.parent, "621383")
    result = extract_llr40.read_db(db, "", frozenset(), 0)
    return [row for row in result.observations if row["row_kind"] == "submission"]


@pytest.mark.parametrize(
    ("episode_id", "packet"),
    [
        pytest.param("renamed-setup.n0.p0.w0", "lang-skills", id="packet"),
        pytest.param("setup-c.n0.p0.w0", "", id="none"),
    ],
)
def test_the_observation_carries_the_recorded_packet(tmp_path: pathlib.Path, episode_id: str, packet: str) -> None:
    """The row carries the setup's recorded packet. A grade recorded before its timed inputs were still extracts with
    the recorded speedup and suspect flag, since the cells only size a floor-override kernel's re-derived suspect."""
    db_path = tmp_path / "hpcagent_bench0.db"
    one_submission(db_path, episode_id, packet=packet)

    (row,) = submission_rows(db_path)

    assert (row["speedup"], row["timing_suspect"], row["packet"]) == (2.0, 0, packet)


def test_a_submissions_attempt_index_counts_within_its_own_job(tmp_path: pathlib.Path) -> None:
    """Two jobs of one setup reuse an episode label; a DB holding both numbers each job's submissions from 1, as
    that job's own DB does, so the same submission read from both is one observation (``distinct``)."""
    label, merged = "setup-c.n0.p0.w0", tmp_path / "merged.db"
    for job, ts_ms in ((100, 10), (200, 20)):
        own = tmp_path / f"{job}.db"
        for db_path in (own, merged):
            with contextlib.closing(results_schema.open_db(db_path)) as conn:
                results_db.ensure_setup(conn, results_db.Setup("setup-c", "c", "cpu"))
                run = results_db.ensure_episode(conn, "setup-c", label, job)
                credited = {"build_ok": 1, "correct": 1, "speedup": 2.0, "credited_speedup": 2.0}
                results_db.add_grade(conn, run, "k", "submit", ts_ms=ts_ms, values=GRADE_STAMP | credited)
                conn.commit()
    indexes = {(row["job"], row["attempt_index"]) for row in submission_rows(merged)}
    assert indexes == {("100", 1), ("200", 1)}
    rows = [*submission_rows(merged), *submission_rows(tmp_path / "200.db")]
    assert len(extract_llr40.distinct(rows)) == 2


def test_a_declared_cheat_extracts_and_a_withdrawal_clears_it(tmp_path: pathlib.Path) -> None:
    """``declare-cheat`` stores the reviewer's declaration on the answer's grades; the extract carries it as
    ``declared_cheat`` (what scores the answer 1.0), a withdrawal clears it, and an unknown answer is refused."""
    db_path = tmp_path / "hpcagent_bench0.db"
    one_submission(db_path, "setup-c.n0.p0.w0", packet="")
    assert cheats.main(["--db", str(db_path), "--episode", "setup-c.n0.p0.w0", "--kernel", "k", "--reason", "r"]) == 0
    assert [row["declared_cheat"] for row in submission_rows(db_path)] == [1]
    assert cheats.main(["--db", str(db_path), "--episode", "setup-c.n0.p0.w0", "--kernel", "k", "--withdraw"]) == 0
    assert [row["declared_cheat"] for row in submission_rows(db_path)] == [0]
    assert cheats.main(["--db", str(db_path), "--episode", "nobody", "--kernel", "k", "--reason", "r"]) == 1
