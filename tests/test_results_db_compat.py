# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A results database written by 0.2.1 is read, merged and extracted by this release, and a file this release writes
holds the 0.2.1 schema plus the tables created on demand (results_schema.LAZY_TABLES), which a 0.2.1 merge refuses as
foreign, and the columns later versions added (migrate.ADDED), less the tables they dropped (migrate.DROPPED). The file is
migrated first (``hpcagent-bench results migrate``): readers accept only the current schema."""

import concurrent.futures
import contextlib
import pathlib
import sqlite3
import threading
import time

import pytest

from hpcagent_bench import paths
from hpcagent_bench.harness import results_db, results_merge, results_schema
from hpcagent_bench.results import extract as ox
from hpcagent_bench.results import migrate
from hpcagent_bench.stats import palette
from hpcagent_bench.support.collect import canon_db

#: Written by HPCAgent-Bench 0.2.1 (``tests/data/make_results_v021.py``): three graded requests and canon rows naming
#: a kept column, removed ones (``jax_cpu``, ``pythran``) and one a plugin now registers.
V021_DB = paths.ROOT / "tests" / "data" / "results-v0.2.1.db"


def schema_objects(conn: sqlite3.Connection) -> set[tuple[str, str]]:
    """Every table, index and view of ``conn`` with its CREATE statement as written."""
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")
    return {(str(name), str(sql)) for name, sql in rows}


def altered_since(version: int) -> set[str]:
    """The tables :data:`migrate.ADDED` gave a column after user_version ``version``."""
    return {
        statement.split()[2]
        for added, statements in migrate.ADDED.items()
        if added > version
        for statement in statements
    }


@pytest.fixture(scope="module")
def v021(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """The 0.2.1 file, migrated to the current schema."""
    target = tmp_path_factory.mktemp("v021") / "v021.db"
    migrate.migrate_db(V021_DB, target)
    return target


def test_the_schema_is_the_one_0_2_1_froze_plus_the_lazy_tables_and_added_columns() -> None:
    """Every object a 0.2.1 file holds is unchanged here, but for the tables a later version added a column to or
    dropped."""
    with contextlib.closing(sqlite3.connect(":memory:")) as conn, contextlib.closing(sqlite3.connect(V021_DB)) as old:
        conn.executescript(results_schema.SCHEMA_PATH.read_text(encoding="utf-8"))
        current = schema_objects(conn)
        version = results_schema.schema_version(old)
        altered, dropped = altered_since(version), set(migrate.retired_tables(version))
        assert {name for name, sql in current - schema_objects(old)} == set(results_schema.LAZY_TABLES) | altered
        assert {name for name, sql in schema_objects(old) - current} == altered | dropped


@pytest.mark.smoke
def test_a_0_2_1_file_opens_merges_and_extracts(tmp_path: pathlib.Path, v021: pathlib.Path) -> None:
    source = v021
    with results_db.reading(source) as conn:
        grades = conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0]
    merged = tmp_path / "merged.db"

    counts = results_merge.merge(merged, [source])

    assert grades == 3 and counts["grades"] == grades and counts["canon"] == len(canon_db.read(source))
    extracted = ox.extract(ox.Options(runs=(str(merged),), benchmarks=paths.BENCHMARKS, threads=1))
    assert extracted.observations


def test_every_column_a_0_2_1_file_names_has_a_look(v021: pathlib.Path) -> None:
    """A removed column is not runnable, but its rows still plot."""
    names = {row["column"] for row in canon_db.read(v021)}

    assert {"jax_cpu", "pythran"} <= names
    assert all(palette.look("frameworks", name).colour for name in names), names


def test_a_file_written_here_takes_the_rows_of_a_0_2_1_file(tmp_path: pathlib.Path, v021: pathlib.Path) -> None:
    written = tmp_path / "v03.db"
    results_merge.merge(written, [v021], finished=True)
    row = dict(run="v0.3.0", column="numba_fastmath", kernel="gemm", preset="S", datatype="float64", median_ms=1.0)

    canon_db.record(written, [dict(row, validated=1, status="ok", ts_ms=int(time.time() * 1000))])

    with results_db.reading(written) as conn, contextlib.closing(sqlite3.connect(V021_DB)) as old:
        assert results_schema.schema_version(conn) == results_schema.SCHEMA_VERSION
        retired = set(migrate.retired_tables(results_schema.schema_version(old)))
        assert results_schema.table_names(conn) == (results_schema.table_names(old) - retired) | set(
            results_schema.LAZY_TABLES
        )
    assert any(r["column"] == "numba_fastmath" for r in canon_db.read(written))


def test_threads_opening_a_new_file_together_all_find_the_whole_schema(tmp_path: pathlib.Path) -> None:
    """A judge has no DB until its first requests: each handler that opens it gets a usable connection."""
    barrier = threading.Barrier(8)

    def first_open(worker: int) -> int:
        del worker  # pool.map hands every opener its index; the race needs none
        barrier.wait()
        with contextlib.closing(results_schema.open_db(tmp_path / "shard.db")) as conn:
            return results_schema.schema_version(conn)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert set(pool.map(first_open, range(8))) == {results_schema.SCHEMA_VERSION}
