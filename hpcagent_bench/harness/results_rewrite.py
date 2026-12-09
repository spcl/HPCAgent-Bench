# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrites of stored grades: removing a database, rebuilding one without losing graded units, declared cheats and the collapse of superseded final grades."""

import contextlib
import enum
import os
import pathlib
import sqlite3
from collections.abc import Collection, Iterator, Sequence

from hpcagent_agent.coded import Coded

from hpcagent_bench.harness.results_db import (
    GradedUnit,
    finished_db,
    grade_sources,
    graded_units,
    reading,
    store_source,
    unhashed_sources,
    upsert,
)
from hpcagent_bench.harness.results_schema import NATURAL_KEYS, SUBMIT_KINDS, TABLES, NoResultsError, Value, table_names

__all__ = [
    "GRADE_BY_KEY",
    "GRADE_CHILDREN",
    "SIDECAR_SUFFIXES",
    "DataLossError",
    "ProtocolChange",
    "answer_grades",
    "collapse_finals",
    "copy_grade",
    "copy_one_grade",
    "declare_cheat",
    "declared_cheats",
    "final_row_groups",
    "held_rows",
    "held_units",
    "move_grade_children",
    "rebuilding",
    "remove_db",
    "withdraw_cheat",
]


#: The SQLite files that travel with a database file: its rollback journal and its WAL pair.
SIDECAR_SUFFIXES: tuple[str, ...] = ("-journal", "-wal", "-shm")


def remove_db(path: pathlib.Path) -> None:
    """Delete the database file ``path`` and its :data:`SIDECAR_SUFFIXES` files, where present."""
    for suffix in ("", *SIDECAR_SUFFIXES):
        pathlib.Path(str(path) + suffix).unlink(missing_ok=True)


class DataLossError(ValueError):
    """A rebuilt results database would drop a grade or a graded unit its destination holds."""


def held_units(path: pathlib.Path) -> set[GradedUnit]:
    """:func:`graded_units` of the results database ``path``; empty when it is absent or holds no results."""
    if not path.exists():
        return set()
    try:
        with reading(path) as conn:
            return graded_units(conn)
    except NoResultsError:
        return set()


#: A grade by natural key, as the grade-keyed tables' rows name it: its episode's ``(job, label)``, its own key and the
#: ``ts_ms`` of the grade it re-timed.
GRADE_BY_KEY = (
    "r.job, r.label, g.kernel, g.ts_ms, g.kind, o.ts_ms",
    "JOIN episodes r ON r.id = g.episode_id LEFT JOIN grades o ON o.id = g.of_grade_id",
)


def held_rows(path: pathlib.Path) -> dict[str, set[tuple[Value, ...]]]:
    """Every row of every :data:`TABLES` table of the results database ``path``, its surrogate ids replaced by natural
    keys (a source by its hash), so two files compare row by row whatever ids their writers gave. Read through
    :func:`reading`, an older file with its added columns at their default."""
    key, joins = GRADE_BY_KEY
    with reading(path) as conn:
        present = table_names(conn)

        rows: dict[str, set[tuple[Value, ...]]] = {}
        for table in (name for name in TABLES if name in present):
            own = [str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")]
            ids = {"id", "episode_id", "of_grade_id", "grade_id"}
            columns = ", ".join(f'c."{name}"' for name in own if name not in ids)
            if table == "sources":
                query = "SELECT hash FROM sources"
            elif table == "grades":
                query = f"SELECT {key}, {columns} FROM grades c JOIN grades g ON g.id = c.id {joins}"
            elif "grade_id" in own:
                query = f"SELECT {key}, {columns} FROM {table} c JOIN grades g ON g.id = c.grade_id {joins}"
            else:
                query = f"SELECT {columns} FROM {table} c"
            rows[table] = {tuple(row) for row in conn.execute(query)}
    return rows


@contextlib.contextmanager
def rebuilding(dest: str | pathlib.Path) -> Iterator[pathlib.Path]:
    """Yield a scratch file to build ``dest``'s replacement in. It replaces ``dest`` only once built whole, with every
    source hashing to its key and every grade and graded unit ``dest`` held (:func:`graded_units`); otherwise ``dest``
    stays as it was (:class:`DataLossError` when the build lacks what ``dest`` holds), so no rebuild removes the only
    copy of a grade."""
    target = pathlib.Path(dest)
    scratch = target.with_name(f"{target.name}.tmp")
    remove_db(scratch)
    try:
        yield scratch
        with reading(scratch) as conn:
            built, unhashed = graded_units(conn), unhashed_sources(conn)
        lost = sorted(held_units(target) - built)
        if lost or unhashed:
            raise DataLossError(
                f"{target} left as it was: the rebuild lacks {len(lost)} grade(s) or graded unit(s) it holds "
                f"{lost[:1]} and {len(unhashed)} source(s) do not hash to their key {unhashed[:1]}"
            )
        for suffix in SIDECAR_SUFFIXES:
            pathlib.Path(str(target) + suffix).unlink(missing_ok=True)
        os.replace(scratch, target)
    finally:
        remove_db(scratch)


def copy_grade(src: pathlib.Path, grade_id: int, dest: sqlite3.Connection) -> int:
    """Copy grade ``grade_id`` of ``src`` into ``dest`` with its setup, run, sources, requests and the grade it
    re-timed; returns its id in ``dest``."""
    with reading(src, finished=finished_db(src)) as conn:
        chain = [grade_id]
        of = conn.execute("SELECT of_grade_id FROM grades WHERE id = ?", (grade_id,)).fetchone()
        if of is None:
            raise KeyError(f"{src} holds no grade {grade_id}")
        if of[0] is not None:
            # A final grade or regrade re-times a submission, never another re-time: one hop reaches it.
            kind = conn.execute("SELECT kind FROM grades WHERE id = ?", (of[0],)).fetchone()[0]
            if kind in ("final", "regrade"):
                raise ValueError(f"{src}: grade {grade_id} re-times grade {of[0]}, itself a {kind}")
            chain.insert(0, int(of[0]))
        copied: dict[int, int] = {}
        for one in chain:
            copied[one] = copy_one_grade(conn, one, dest, copied)
    return copied[grade_id]


def copy_one_grade(conn: sqlite3.Connection, grade_id: int, dest: sqlite3.Connection, copied: dict[int, int]) -> int:
    """:func:`copy_grade` of one grade whose original, if any, ``copied`` already maps."""
    grade = dict(conn.execute("SELECT * FROM grades WHERE id = ?", (grade_id,)).fetchone())
    run = dict(conn.execute("SELECT * FROM episodes WHERE id = ?", (grade["episode_id"],)).fetchone())
    setup = dict(conn.execute("SELECT * FROM setups WHERE setup = ?", (run["setup"],)).fetchone())
    upsert(dest, "setups", *NATURAL_KEYS["setups"], setup)
    run.pop("id")
    grade.pop("id")
    grade["episode_id"] = upsert(dest, "episodes", *NATURAL_KEYS["episodes"], run, fill=True)
    of = grade.get("of_grade_id")
    grade["of_grade_id"] = None if of is None else copied[int(of)]
    new = upsert(dest, "grades", *NATURAL_KEYS["grades"], grade)
    for part, (language, text, digest) in grade_sources(conn, grade_id).items():
        store_source(dest, new, part, language, text)
    for entry in conn.execute("SELECT * FROM grade_requests WHERE grade_id = ? ORDER BY position", (grade_id,)):
        upsert(dest, "grade_requests", *NATURAL_KEYS["grade_requests"], {**dict(entry), "grade_id": new})
    return new


#: The tables keyed by a grade, children first.
GRADE_CHILDREN: tuple[str, ...] = (
    "scaling_points",
    "scaling_grades",
    "grade_cells",
    "grade_requests",
    "grade_sources",
)


class ProtocolChange(Coded):
    """What a regrade under protocol B does to a submission's final grade recorded under protocol A != B."""

    SEPARATOR = enum.nonmember("-")

    #: Keep the old row and write a new one (rows under two stamps are never pooled).
    NEW_ROW = enum.auto()
    #: Delete the old row: the regrade rewrites it.
    REPLACE = enum.auto()


def final_row_groups(rows: Sequence[tuple[int, str, int]], on_change: ProtocolChange) -> list[list[int]]:
    """One submission's ``final`` rows ``(id, stamp, ts_ms)`` as the groups that each collapse to ONE row.

    Rows under one stamp group together; an unstamped row joins the newest stamped group; under ``REPLACE`` all rows
    are one group. Each group is ordered winner first (stamped before unstamped, then newest)."""
    ranked = sorted(rows, key=lambda row: (bool(row[1]), row[2], row[0]), reverse=True)
    if on_change is ProtocolChange.REPLACE or not ranked[0][1]:
        return [[row[0] for row in ranked]]
    groups: dict[str, list[int]] = {}
    for row_id, stamp, ts in ranked:
        groups.setdefault(stamp or ranked[0][1], []).append(row_id)
    return list(groups.values())


def declared_cheats(conn: sqlite3.Connection) -> set[int]:
    """The ids of the grades a reviewer declared a cheat (``declared_cheats``); none in a file without the table."""
    if "declared_cheats" not in table_names(conn):
        return set()
    return {int(grade_id) for (grade_id,) in conn.execute("SELECT grade_id FROM declared_cheats")}


def answer_grades(conn: sqlite3.Connection, label: str, kernel: str, job: str | None = None) -> list[int]:
    """The /submit grades of episode ``label`` on ``kernel`` (in ``job``, which a label repeated across jobs needs).
    Raises :class:`ValueError` when none or several jobs match."""
    kinds = ", ".join("?" * len(SUBMIT_KINDS))
    rows = conn.execute(
        f"SELECT g.id, r.job FROM grades g JOIN episodes r ON r.id = g.episode_id "
        f"WHERE r.label = ? AND g.kernel = ? AND g.kind IN ({kinds})",
        (label, kernel, *SUBMIT_KINDS),
    ).fetchall()
    matched = [(int(grade_id), str(found)) for grade_id, found in rows if job is None or found == job]
    jobs = sorted({found for grade_id, found in matched})
    if not jobs:
        raise ValueError(f"no /submit grade of episode {label!r} on {kernel!r}" + (f" in job {job!r}" if job else ""))
    if len(jobs) > 1:
        raise ValueError(f"episode {label!r} ran in jobs {jobs}: name one with --job")
    return [grade_id for grade_id, found in matched]


def declare_cheat(conn: sqlite3.Connection, grades: Sequence[int], reason: str, by: str, now_ms: int) -> None:
    """Declare each of ``grades`` a cheat for ``reason`` (required), by reviewer ``by`` at ``now_ms``; a repeated
    declaration replaces the earlier one."""
    if not reason.strip():
        raise ValueError("a declared cheat needs a reason")
    conn.executemany(
        "INSERT OR REPLACE INTO declared_cheats (grade_id, reason, declared_by, declared_ms) VALUES (?, ?, ?, ?)",
        [(grade_id, reason, by, now_ms) for grade_id in grades],
    )
    conn.commit()


def withdraw_cheat(conn: sqlite3.Connection, grades: Sequence[int]) -> None:
    """Withdraw the declarations of ``grades``."""
    conn.executemany("DELETE FROM declared_cheats WHERE grade_id = ?", [(grade_id,) for grade_id in grades])
    conn.commit()


def move_grade_children(conn: sqlite3.Connection, source: int, target: int) -> None:
    """Move every :data:`GRADE_CHILDREN` row of grade ``source`` to grade ``target`` (which holds none).

    Copy parents first, then delete children first: re-keying in place would break the scaling foreign key."""
    for table in reversed(GRADE_CHILDREN):
        names = ", ".join(str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})") if row[1] != "grade_id")
        conn.execute(
            f"INSERT INTO {table} (grade_id, {names}) SELECT ?, {names} FROM {table} WHERE grade_id = ?",
            (target, source),
        )
    for table in GRADE_CHILDREN:
        conn.execute(f"DELETE FROM {table} WHERE grade_id = ?", (source,))


def collapse_finals(
    conn: sqlite3.Connection, apart: Collection[str], on_change: ProtocolChange = ProtocolChange.NEW_ROW
) -> int:
    """Rewrite each submission's ``final`` rows into one row per protocol; returns the rows removed.

    A group's winner's values move into its oldest row id. Rows stamped one of ``apart`` are left alone; the caller
    commits."""
    by_submission: dict[int, list[tuple[int, str, int]]] = {}
    for row_id, of_grade, stamp, ts in conn.execute(
        "SELECT id, of_grade_id, timing_reduction, ts_ms FROM grades WHERE kind = 'final' AND of_grade_id IS NOT NULL"
    ):
        if stamp in apart:
            continue
        by_submission.setdefault(int(of_grade), []).append((int(row_id), str(stamp or ""), int(ts)))
    columns = [str(row[1]) for row in conn.execute("PRAGMA table_info(grades)") if row[1] != "id"]
    removed = 0
    for rows in by_submission.values():
        for ranked in final_row_groups(rows, on_change):
            if len(ranked) < 2:
                continue
            winner, keep = ranked[0], min(ranked)
            stale = [i for i in ranked if i != winner]
            doomed = [i for i in ranked if i != keep]
            marks = ", ".join("?" * len(stale))
            for table in GRADE_CHILDREN:
                conn.execute(f"DELETE FROM {table} WHERE grade_id IN ({marks})", stale)
            values = conn.execute(f"SELECT {', '.join(columns)} FROM grades WHERE id = ?", (winner,)).fetchone()
            if winner != keep:
                move_grade_children(conn, winner, keep)
            conn.executemany("DELETE FROM grades WHERE id = ?", [(i,) for i in doomed])
            if winner != keep:
                assignments = ", ".join(f"{name} = ?" for name in columns)
                conn.execute(f"UPDATE grades SET {assignments} WHERE id = ?", (*values, keep))
            removed += len(doomed)
    return removed
