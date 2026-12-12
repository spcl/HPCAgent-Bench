# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The results database (schema ``hb-results-v1.0``): open, write and read setups, episodes, grades and their sources.

The schema lives in :mod:`hpcagent_bench.harness.results_schema`, merging in :mod:`hpcagent_bench.harness.results_merge` and the grade rewrites in :mod:`hpcagent_bench.harness.results_rewrite`."""

import contextlib
import dataclasses
import os
import pathlib
import sqlite3
from collections.abc import Iterator, Mapping, Sequence

from relayout.requests import expr_json, operation_json

from hpcagent_bench import run_layout
from hpcagent_bench.cache_files import sha256_hex
from hpcagent_bench.harness import db_json
from hpcagent_bench.harness.requests_api import Requests
from hpcagent_bench.harness.results_schema import (
    ADDED,
    BUSY_TIMEOUT_S,
    CALL_KINDS,
    DEFAULT_HARNESS,
    GRID_KIND,
    LIBRARY_KIND,
    NATURAL_KEYS,
    REQUEST_VALUE_FIELDS,
    RUN_UID_ENV,
    SCHEMA_VERSION,
    UNKNOWN_RUN_UID,
    NoResultsError,
    Value,
    check_schema,
    column_defaults,
    schema_version,
)

__all__ = [
    "GradedUnit",
    "Setup",
    "add_cells",
    "add_grade",
    "add_requests",
    "add_scaling",
    "call_index",
    "connect_ro",
    "ensure_episode",
    "ensure_setup",
    "finished_db",
    "grade_sources",
    "graded_units",
    "insert",
    "open_ro",
    "reading",
    "request_rows",
    "requests_from_rows",
    "requests_of_row",
    "ro_uri",
    "run_uid",
    "source_hash",
    "stamp_start",
    "store_prompt",
    "store_source",
    "unhashed_sources",
    "upsert",
]


def requests_of_row(row: Mapping[str, Value] | sqlite3.Row) -> Requests:
    """The :class:`Requests` a grade row (a column dict or a :class:`sqlite3.Row`) recorded."""
    return Requests.from_recorded(str(row["requests"] or ""))


def request_rows(requests: Requests) -> list[dict[str, Value]]:
    """The ``grade_requests`` rows of ``requests`` (without ``grade_id``), in request order."""
    rows: list[dict[str, Value]] = [{"kind": LIBRARY_KIND, "value": name} for name in requests.startup.load]
    if requests.startup.grid is not None:
        grid = [expr_json(extent) for extent in requests.startup.grid]
        rows.append({"kind": GRID_KIND, "value": db_json.REQUEST_GRID.dumps(grid)})
    for op in requests.operations:
        fields = operation_json(op)
        kind = str(fields.pop("action"))
        array = fields.pop("array", "")
        value = fields.pop(REQUEST_VALUE_FIELDS[kind], "") if kind in REQUEST_VALUE_FIELDS else ""
        params = db_json.REQUEST_PARAMS.dumps(fields) if fields else ""
        rows.append({"kind": kind, "array": str(array), "value": str(value), "params": params})
    return [{"position": position, **row} for position, row in enumerate(rows)]


def add_requests(conn: sqlite3.Connection, grade_id: int, requests: Requests) -> None:
    """The ``grade_requests`` rows of ``grade_id``, which asked for ``requests`` (:func:`request_rows`)."""
    for row in request_rows(requests):
        insert(conn, "grade_requests", {"grade_id": grade_id, **row})


def requests_from_rows(conn: sqlite3.Connection, grade_id: int) -> Requests:
    """The :class:`Requests` a grade's ``grade_requests`` rows hold: the inverse of :func:`request_rows`."""
    load: list[str] = []
    grid: list[int | str] | None = None
    operations: list[dict[str, object]] = []
    rows = conn.execute(
        "SELECT kind, array, value, params FROM grade_requests WHERE grade_id = ? ORDER BY position", (grade_id,)
    )
    for kind, array, value, params in rows:
        if kind == LIBRARY_KIND:
            load.append(str(value))
        elif kind == GRID_KIND:
            grid = list(db_json.REQUEST_GRID.loads(value))
        else:
            fields: dict[str, object] = {"action": kind, **db_json.REQUEST_PARAMS.loads(params)}
            if array:
                fields["array"] = array
            if kind in REQUEST_VALUE_FIELDS:
                fields[REQUEST_VALUE_FIELDS[kind]] = value
            operations.append(fields)
    startup: dict[str, object] = {"load": load} if load else {}
    if grid is not None:
        startup["grid"] = grid
    return Requests.validate({"startup": startup, "operations": operations})


def finished_db(path: str | pathlib.Path) -> bool:
    """Whether ``path`` is a job's merged DB and its merge completed, which ``ro_uri``'s ``finished`` may state:
    the job's end built the file whole, and :data:`~hpcagent_bench.run_layout.MERGE_FAILED_NAME` stands from the
    job's start until then."""
    target = pathlib.Path(path)
    return target.name == run_layout.MERGED_DB_NAME and not (target.parent / run_layout.MERGE_FAILED_NAME).exists()


def ro_uri(path: str | pathlib.Path, finished: bool = False) -> str:
    """The URI that reads the SQLite file ``path``.

    By default SQLite's ``mode=ro``: the locking protocol, safe beside any writer, even one that opens later. A short
    writer's close checkpoints into the file and removes the ``-wal``, so a missing ``-wal`` says nothing about writers.
    On a WAL file that protocol leaves a ``-shm`` and an empty ``-wal``, and needs a writable directory. ``finished`` is
    the caller's statement that nothing writes ``path`` any more: without ``-wal`` content the file alone is the
    database, and ``immutable`` reads it with no lock and nothing left beside it. Rows in a ``-wal`` a dead writer left
    are only reachable by the protocol.

    The URI comes from :meth:`pathlib.Path.as_uri`, which escapes ``#`` and ``%`` in the path."""
    target = pathlib.Path(path).resolve()
    with contextlib.suppress(FileNotFoundError):
        finished = finished and target.with_name(f"{target.name}-wal").stat().st_size == 0
    return f"{target.as_uri()}?{'immutable=1' if finished else 'mode=ro'}"


def connect_ro(
    path: str | pathlib.Path, *, timeout: float = BUSY_TIMEOUT_S, finished: bool = False
) -> sqlite3.Connection:
    """A read-only connection to any SQLite file ``path`` (:func:`ro_uri`), with no schema check."""
    return sqlite3.connect(ro_uri(path, finished), uri=True, timeout=timeout)


def open_ro(path: str | pathlib.Path, finished: bool = False) -> sqlite3.Connection:
    """A read-only connection to the results database ``path`` with :class:`sqlite3.Row` rows."""
    if not pathlib.Path(path).is_file():
        raise FileNotFoundError(path)
    conn = connect_ro(path, finished=finished)
    conn.row_factory = sqlite3.Row
    try:
        if not check_schema(conn, str(path)):
            raise NoResultsError(f"{path} holds no results")
        version = schema_version(conn)
        if version < SCHEMA_VERSION:  # a finished file is read as it is, never upgraded: the columns later
            # versions added to grades and episodes (results_db.ADDED) read at their declared default, as an upgrade
            # or a merge stores them: a text one as '', a numeric one without a default (an episode's limits, its
            # launch, a grade's strict floor) as NULL, not recorded and never a guessed value
            later = [
                statement.split() for added in range(version + 1, SCHEMA_VERSION + 1) for statement in ADDED[added]
            ]
            for table in ("grades", "episodes"):
                defaults = column_defaults(table)
                added = "".join(f", {defaults[words[5]]} AS {words[5]}" for words in later if words[2] == table)
                conn.execute(f"CREATE TEMP VIEW {table} AS SELECT *{added} FROM main.{table}")
    except BaseException:
        conn.close()
        raise
    return conn


@contextlib.contextmanager
def reading(path: str | pathlib.Path, finished: bool = False) -> Iterator[sqlite3.Connection]:
    """:func:`open_ro`, closed on exit."""
    conn = open_ro(path, finished)
    with contextlib.closing(conn):
        yield conn


def insert(conn: sqlite3.Connection, table: str, values: Mapping[str, Value]) -> int:
    """Insert one row of named columns; return its rowid. A ``None`` value takes the column's default."""
    values = {name: value for name, value in values.items() if value is not None}
    columns = ", ".join(values)
    marks = ", ".join("?" * len(values))
    cursor = conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(values.values()))
    return int(cursor.lastrowid or 0)


def upsert(
    conn: sqlite3.Connection,
    table: str,
    target: str,
    key: Sequence[str],
    values: Mapping[str, Value],
    *,
    fill: bool = False,
) -> int:
    """Insert ``values`` unless a row already holds its natural key; return that row's rowid.

    With ``fill``, the existing row's columns still at their default take ``values``'; ``target`` is the conflict
    target and ``key`` its columns, never updated."""
    values = {name: value for name, value in values.items() if value is not None}
    columns = list(values)
    marks = ", ".join("?" * len(columns))
    defaults = column_defaults(table)
    filled = [
        f"{name} = CASE WHEN {table}.{name} IS {defaults[name]} THEN excluded.{name} ELSE {table}.{name} END"
        for name in columns
        if fill and name not in key
    ]
    action = ", ".join(filled) or f"{columns[0]} = {table}.{columns[0]}"
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks}) "
        f"ON CONFLICT ({target}) DO UPDATE SET {action} RETURNING rowid"
    )
    return int(conn.execute(sql, tuple(values.values())).fetchone()[0])


# ---- writing ------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class Setup:
    """One experimental condition (an ``setups`` table row; ``setup`` is the stored column name)."""

    setup: str
    language: str
    device: str
    harness: str = DEFAULT_HARNESS
    study: str | None = None
    model: str | None = None
    packet: str = ""
    temperature: float = 1.0
    tag_version: str = ""
    #: The plugins the judge loaded; None = not recorded.
    plugins: str | None = None


def ensure_setup(conn: sqlite3.Connection, setup: Setup) -> None:
    """Record ``setup``; the first writer fixes it."""
    upsert(conn, "setups", "setup", ("setup",), dataclasses.asdict(setup))


def run_uid(environ: Mapping[str, str] = os.environ) -> str:
    """The ``run_uid`` a row written now carries: the job's (:data:`RUN_UID_ENV`, ``run_cluster.sh``), else
    :data:`UNKNOWN_RUN_UID` (:mod:`hpcagent_bench.results.run_identity`)."""
    return environ.get(RUN_UID_ENV, "").strip() or UNKNOWN_RUN_UID


def ensure_episode(conn: sqlite3.Connection, setup: str, label: str, job: int, slot: int = 1) -> int:
    """The id of episode ``(job, label)`` of ``setup``, created on first sight; ``slot`` is its designed agent."""
    values: dict[str, Value] = {"setup": setup, "job": job, "label": label, "slot": slot, "run_uid": run_uid()}
    return upsert(conn, "episodes", *NATURAL_KEYS["episodes"], values)


def store_prompt(conn: sqlite3.Connection, text: str) -> str:
    """Store a prompt or served tool list once (``prompts``); return its sha256."""
    digest = source_hash(text)
    conn.execute("INSERT OR IGNORE INTO prompts (hash, text) VALUES (?, ?)", (digest, text))
    return digest


def stamp_start(conn: sqlite3.Connection, episode_id: int, digest: str) -> None:
    """Record ``digest`` as episode ``episode_id``'s start source hash unless one is recorded already."""
    conn.execute(
        "UPDATE episodes SET start_source_hash = ? WHERE id = ? AND start_source_hash = ''", (digest, episode_id)
    )


def call_index(conn: sqlite3.Connection, episode_id: int, kernel: str) -> int:
    """The 1-based index the next agent call on ``kernel`` in run ``episode_id`` gets."""
    kinds = ", ".join("?" * len(CALL_KINDS))
    sql = f"SELECT COUNT(*) FROM grades WHERE episode_id = ? AND kernel = ? AND kind IN ({kinds})"
    return int(conn.execute(sql, (episode_id, kernel, *CALL_KINDS)).fetchone()[0]) + 1


def add_grade(
    conn: sqlite3.Connection, episode_id: int, kernel: str, kind: str, *, ts_ms: int, values: Mapping[str, Value]
) -> tuple[int, int]:
    """Insert one grade and return ``(grade id, ts_ms)``; a same-millisecond twin moves to the next free ms. Its
    ``run_uid`` is this process's run (:func:`run_uid`) unless ``values`` names one.

    Its ``requests`` are validated first (ValueError) and stored as JSON and ``grade_requests`` rows."""
    requests = requests_of_row(values) if "requests" in values else Requests()
    while True:
        row = {
            "episode_id": episode_id,
            "kernel": kernel,
            "kind": kind,
            "ts_ms": ts_ms,
            "run_uid": run_uid(),
            **values,
            "requests": requests.recorded_json() or None,
        }
        try:
            grade_id = insert(conn, "grades", row)
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" not in str(exc):
                raise
            ts_ms += 1
            continue
        add_requests(conn, grade_id, requests)
        return grade_id, ts_ms


def source_hash(text: str) -> str:
    """The ``sources.hash`` key of ``text``: the sha256 of its UTF-8 bytes."""
    return sha256_hex(text.encode("utf-8"))


def store_source(conn: sqlite3.Connection, grade_id: int, part: str, language: str, text: str) -> str:
    """Store the ``part`` (``host`` / ``device``) source ``grade_id`` built; return its sha256."""
    digest = source_hash(text)
    conn.execute("INSERT OR IGNORE INTO sources (hash, text) VALUES (?, ?)", (digest, text))
    upsert(
        conn,
        "grade_sources",
        "grade_id, part",
        ("grade_id", "part"),
        {"grade_id": grade_id, "part": part, "language": language, "hash": digest},
    )
    return digest


def add_cells(conn: sqlite3.Connection, grade_id: int, cells: Sequence[Mapping[str, Value]]) -> None:
    """The timed inputs of ``grade_id``, numbered in order."""
    for index, cell in enumerate(cells):
        insert(conn, "grade_cells", {"grade_id": grade_id, "cell": index, **cell})


def add_scaling(
    conn: sqlite3.Connection,
    grade_id: int,
    law: Mapping[str, Value],
    points: Sequence[Mapping[str, Value]],
) -> int:
    """One scaling law of ``grade_id`` on one input and its points, replacing what the grade held for them;
    returns the number of points."""
    mode, label = law["mode"], law.get("input") or ""
    key = (grade_id, mode, label)
    conn.execute("DELETE FROM scaling_points WHERE grade_id = ? AND mode = ? AND input = ?", key)
    conn.execute("DELETE FROM scaling_grades WHERE grade_id = ? AND mode = ? AND input = ?", key)
    insert(conn, "scaling_grades", {"grade_id": grade_id, **law, "input": label})
    for point in points:
        insert(conn, "scaling_points", {"grade_id": grade_id, "mode": mode, "input": label, **point})
    return len(points)


# ---- reading ------------------------------------------------------------------------------------


def grade_sources(conn: sqlite3.Connection, grade_id: int) -> dict[str, tuple[str, str, str]]:
    """``part -> (language, text, sha256)`` of what ``grade_id`` built."""
    rows = conn.execute(
        "SELECT gs.part, gs.language, s.text, s.hash FROM grade_sources gs JOIN sources s USING (hash) "
        "WHERE gs.grade_id = ?",
        (grade_id,),
    )
    return {str(part): (str(language), str(text), str(digest)) for part, language, text, digest in rows}


#: One grade and one unit it graded: ``(job, episode label, kernel, ts_ms, kind, part, sha256)``, keyed by the episode's
#: identity rather than a row id. ``part`` is a ``grade_sources`` part, ``library`` for a prebuilt library, or ``''``
#: (with no hash) for a grade that stored neither.
type GradedUnit = tuple[int, str, str, int, str, str, str]


def graded_units(conn: sqlite3.Connection) -> set[GradedUnit]:
    """Every grade of ``conn`` with each unit it graded (:data:`GradedUnit`)."""
    rows = conn.execute(
        "SELECT r.job, r.label, g.kernel, g.ts_ms, g.kind, coalesce(gs.part, ''), coalesce(gs.hash, '') "
        "FROM grades g JOIN episodes r ON r.id = g.episode_id LEFT JOIN grade_sources gs ON gs.grade_id = g.id "
        "UNION SELECT r.job, r.label, g.kernel, g.ts_ms, g.kind, 'library', g.library_hash "
        "FROM grades g JOIN episodes r ON r.id = g.episode_id WHERE g.library != ''"
    )
    return {
        (int(job), str(label), str(kernel), int(ts), str(kind), str(part), str(digest))
        for job, label, kernel, ts, kind, part, digest in rows
    }


def unhashed_sources(conn: sqlite3.Connection) -> list[str]:
    """The hashes ``grade_sources`` of ``conn`` names whose text is missing or is not the text the hash names."""
    rows = conn.execute("SELECT DISTINCT gs.hash, s.text FROM grade_sources gs LEFT JOIN sources s USING (hash)")
    return sorted(str(digest) for digest, text in rows if text is None or source_hash(str(text)) != digest)
