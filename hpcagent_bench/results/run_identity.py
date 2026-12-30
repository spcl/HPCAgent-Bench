# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run identity: per-run uid in results rows and RUN.json folder records.

Rows name runs by uid, never path; ``locate`` searches configured roots, env roots, ``$SCRATCH`` and
``$HOME``; archived runs are found via ``archives.jsonl`` beside their tar.
"""

import argparse
import contextlib
import os
import pathlib
import sqlite3
import sys
import tarfile
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence

import filelock
import pydantic

from hpcagent_bench import experiments, run_layout
from hpcagent_bench.cache_files import write_atomic
from hpcagent_bench.harness import results_schema
from hpcagent_bench.results import data_guard, inventory
from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.support.zst import zst_tar

__all__ = [
    "ARCHIVE_INDEX",
    "ROOTS_ENV",
    "SEARCH_DEPTH",
    "SKIPPED_DIRS",
    "TABLES",
    "UNKNOWN_UID",
    "ArchivedRun",
    "RunRecord",
    "add_verbs",
    "adopt",
    "ensure",
    "fill_rows",
    "index_archive",
    "locate",
    "locate_archived",
    "main",
    "read",
    "run",
    "run_dbs",
    "search_roots",
]

#: ``run_uid`` default for unknown/pre-40 rows.
UNKNOWN_UID = results_schema.UNKNOWN_RUN_UID
#: Extra search folders (os.pathsep) before SCRATCH/HOME.
ROOTS_ENV = "HPCAGENT_BENCH_RUN_ROOTS"
#: Tables carrying ``run_uid``.
TABLES = ("episodes", "grades", "canon")
#: Search depth below a root (4 covers SCRATCH/.../experiment/run).
SEARCH_DEPTH = 4
#: Archive index filename (one ArchivedRun per line).
ARCHIVE_INDEX = "archives.jsonl"
#: Folders search never enters.
SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "site-packages",
        "__pycache__",
        ".cache",
        "spack",
        "spack-buildcache",
        ".dacecache",
        "agents",
        "shared",
        "judge",
        "episodes",
    }
)


class RunRecord(pydantic.BaseModel):
    """Run folder record."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    #: Record layout version.
    version: int = 1
    run_uid: str = pydantic.Field(min_length=1)
    #: Run root and run id the folder was created with.
    experiment: str = ""
    run_id: str = ""
    slurm_job_id: str = ""
    created_s: int = 0
    #: Whether ``runs adopt`` wrote this record.
    adopted: bool = False


class ArchivedRun(pydantic.BaseModel):
    """One archived run in :data:`ARCHIVE_INDEX`."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    run_uid: str = pydantic.Field(min_length=1)
    archive: str
    member: str


def read(run_dir: pathlib.Path) -> RunRecord | None:
    """Record of ``run_dir``; None when it has none. A malformed one raises."""
    try:
        data = (run_dir / run_layout.RUN_RECORD_NAME).read_bytes()
    except FileNotFoundError:
        return None
    return RunRecord.model_validate_json(data)


def write(run_dir: pathlib.Path, record: RunRecord) -> None:
    """Atomically write ``record`` into the existing folder ``run_dir``."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"no run folder {run_dir}")
    write_atomic(run_dir / run_layout.RUN_RECORD_NAME, (record.model_dump_json(indent=2) + "\n").encode())


def new_record(run_dir: pathlib.Path, environ: Mapping[str, str], *, adopted: bool = False) -> RunRecord:
    """New record with fresh uid for ``run_dir``."""
    stamp = inventory.launch_stamp(run_dir)
    job = stamp.slurm_job_id if stamp else environ.get("SLURM_JOB_ID", "")
    run_id = stamp.run_id if stamp else environ.get("HPCAGENT_BENCH_RUN_ID", "") or job
    created = stamp.started_s if stamp else int(time.time())
    return RunRecord(
        run_uid=uuid.uuid4().hex,
        experiment=run_dir.resolve().parent.name,
        run_id=run_id or run_dir.name,
        slurm_job_id=job,
        created_s=created,
        adopted=adopted,
    )


def ensure(run_dir: pathlib.Path, environ: Mapping[str, str] = os.environ, *, adopted: bool = False) -> RunRecord:
    """Record of ``run_dir``, creating it if absent."""
    record = read(run_dir)
    if record is None:
        record = new_record(run_dir, environ, adopted=adopted)
        write(run_dir, record)
    return record


def search_roots(environ: Mapping[str, str] = os.environ) -> list[pathlib.Path]:
    """Search roots for :func:`locate`, deduplicated."""
    named = [
        experiments.runs_root(),
        *(pathlib.Path(one) for one in environ.get(ROOTS_ENV, "").split(os.pathsep) if one),
    ]
    named += [pathlib.Path(environ[name]) for name in ("SCRATCH", "HOME") if environ.get(name)]
    roots: list[pathlib.Path] = []
    for root in named:
        if root.is_dir() and root.resolve() not in {seen.resolve() for seen in roots}:
            roots.append(root)
    return roots


def folders(root: pathlib.Path, depth: int) -> Iterator[pathlib.Path]:
    """Folders under ``root`` at ``depth``, breadth first."""
    level = [root]
    for remaining in range(depth, -1, -1):
        below: list[pathlib.Path] = []
        for folder in level:
            yield folder
            if remaining == 0 or (folder / run_layout.RUN_RECORD_NAME).is_file():
                continue
            with contextlib.suppress(OSError):
                below += sorted(
                    child
                    for child in folder.iterdir()
                    if child.name not in SKIPPED_DIRS and not child.is_symlink() and child.is_dir()
                )
        level = below


def locate(
    run_uid: str,
    hint: pathlib.Path | str | None = None,
    roots: Sequence[pathlib.Path] | None = None,
    depth: int = SEARCH_DEPTH,
) -> pathlib.Path | None:
    """Folder of run ``run_uid``, or None."""
    if hint is not None:
        hinted = pathlib.Path(hint)
        if run_uid == UNKNOWN_UID:
            return hinted if hinted.is_dir() else None
        record = read(hinted)
        if record is not None and record.run_uid == run_uid:
            return hinted
    if run_uid == UNKNOWN_UID:
        return None
    for root in search_roots() if roots is None else roots:
        for folder in folders(root, depth):
            record = read(folder)
            if record is not None and record.run_uid == run_uid:
                return folder
    return None


def archived_records(archive: pathlib.Path) -> Iterator[tuple[str, RunRecord | None]]:
    """Run folders in a tar with their records, in one streaming read."""
    markers = {run_layout.MERGED_DB_NAME, run_layout.LAUNCH_STAMP_NAME}
    unrecorded: OrderedSet[str] = OrderedSet()
    recorded: set[str] = set()
    with contextlib.ExitStack() as stack:
        if archive.name.endswith((".zst", ".zstd")):
            tar = stack.enter_context(zst_tar(archive, "r"))
        else:
            tar = stack.enter_context(tarfile.open(archive, mode="r|*"))
        for member in tar:
            path = pathlib.PurePosixPath(member.name)
            folder = str(path.parent)
            if member.isdir() and path.name == run_layout.JUDGE_DIRNAME or member.isfile() and path.name in markers:
                unrecorded.add(folder)
            if not member.isfile() or path.name != run_layout.RUN_RECORD_NAME:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            record = RunRecord.model_validate_json(handle.read())
            recorded.add(folder)
            yield folder, record
    for folder in unrecorded:
        if folder not in recorded:
            yield folder, None


def read_index(folder: pathlib.Path) -> list[ArchivedRun]:
    """The lines of ``folder``'s archive index (written whole); none without one."""
    try:
        lines = (folder / ARCHIVE_INDEX).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [ArchivedRun.model_validate_json(line) for line in lines]


def index_archive(archive: pathlib.Path) -> list[ArchivedRun]:
    """Index runs in ``archive`` beside it; returns found runs. The index is read and replaced under a lock, so two
    archives indexed at once into one folder keep each other's lines."""
    records = list(archived_records(archive))
    index = archive.parent / ARCHIVE_INDEX
    with filelock.FileLock(index.with_name(index.name + ".lock")):
        earlier = read_index(archive.parent)
        given = {entry.member: entry.run_uid for entry in earlier if entry.archive == archive.name}
        found = [
            ArchivedRun(
                run_uid=record.run_uid if record is not None else given.get(member) or uuid.uuid4().hex,
                archive=archive.name,
                member=member,
            )
            for member, record in records
        ]
        kept = [entry for entry in earlier if entry.archive != archive.name]
        lines = "".join(entry.model_dump_json() + "\n" for entry in (*kept, *found))
        write_atomic(index, lines.encode())
    return found


def locate_archived(
    run_uid: str, roots: Sequence[pathlib.Path] | None = None, depth: int = SEARCH_DEPTH
) -> tuple[pathlib.Path, str] | None:
    """``(tar, member)`` for archived run ``run_uid``, or None."""
    if run_uid == UNKNOWN_UID:
        return None
    for root in search_roots() if roots is None else roots:
        for folder in folders(root, depth):
            for entry in read_index(folder):
                if entry.run_uid == run_uid and (folder / entry.archive).is_file():
                    return folder / entry.archive, entry.member
    return None


def run_dbs(run_dir: pathlib.Path) -> list[pathlib.Path]:
    """Results DBs held by a run folder."""
    found = [run_dir / run_layout.MERGED_DB_NAME]
    found += sorted((run_dir / run_layout.JUDGE_DIRNAME).glob(f"{run_layout.RANK_DIR_PREFIX}*/*.db"))
    return [db for db in found if db.is_file()]


def fill_rows(db: pathlib.Path, run_uid: str, where: Mapping[str, str] | None = None) -> int:
    """Fill unknown ``run_uid`` rows in ``db``; returns count."""
    changed = 0
    with contextlib.closing(results_schema.open_db(db, journal="DELETE")) as conn, conn:
        present = results_schema.table_names(conn)
        for table in TABLES:
            if table not in present or (where is not None and table not in where):
                continue
            condition = f" AND ({where[table]})" if where is not None else ""
            cursor = conn.execute(
                f"UPDATE {table} SET run_uid = ? WHERE run_uid = ?{condition}", (run_uid, UNKNOWN_UID)
            )
            changed += cursor.rowcount
    return changed


def is_run(folder: pathlib.Path) -> bool:
    """Whether ``folder`` is a run directory."""
    return any(
        (folder / name).exists()
        for name in (run_layout.LAUNCH_STAMP_NAME, run_layout.MERGED_DB_NAME, run_layout.JUDGE_DIRNAME)
    )


def adopt(roots: Sequence[pathlib.Path], dbs: Sequence[pathlib.Path] = ()) -> list[tuple[pathlib.Path, RunRecord, int]]:
    """Adopt run folders: create records and fill uids in their DBs and ``dbs``. A canon row names its experiment alone,
    so it gets a uid only from the one run in its experiment's folder."""
    runs = [root for root in roots if is_run(root)]
    runs += [
        child
        for root in roots
        if not is_run(root)
        for child in sorted(root.iterdir())
        if child.is_dir() and is_run(child)
    ]
    adopted: list[tuple[pathlib.Path, RunRecord, int]] = []
    for run_dir in runs:
        with data_guard.unsealed(run_dir):
            record = ensure(run_dir, {}, adopted=True)
            filled = sum(fill_rows(db, record.run_uid) for db in run_dbs(run_dir))
        adopted.append((run_dir, record, filled))
    per_experiment: dict[str, list[RunRecord]] = {}
    for _, record, _ in adopted:
        per_experiment.setdefault(record.experiment, []).append(record)
    for db in dbs:
        for index, (run_dir, record, filled) in enumerate(adopted):
            siblings = [folder for folder in run_dir.resolve().parent.iterdir() if is_run(folder)]
            where: dict[str, str] = {}
            if record.run_id.isdigit():
                job = int(record.run_id)
                where["episodes"] = f"job = {job}"
                where["grades"] = f"episode_id IN (SELECT id FROM episodes WHERE job = {job})"
            if len(per_experiment[record.experiment]) == 1 and len(siblings) == 1:
                where["canon"] = "run = " + sqlite_text(record.experiment)
            else:
                print(
                    f"runs adopt: {record.experiment} has several runs: the canon rows of {db} do not say which one "
                    f"wrote them and get no uid from {run_dir}",
                    file=sys.stderr,
                )
            if where:
                adopted[index] = (run_dir, record, filled + fill_rows(db, record.run_uid, where))
    return adopted


def sqlite_text(value: str) -> str:
    """``value`` as an SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def add_verbs(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the run-identity verbs of ``hpcagent-bench runs`` to ``sub``."""
    ensure_ = sub.add_parser("ensure", help="print a run folder's uid, writing its RUN.json first if it has none")
    ensure_.add_argument("run_dir", type=pathlib.Path)
    locate_ = sub.add_parser("locate", help="print the folder of the run with this uid")
    locate_.add_argument("run_uid")
    locate_.add_argument("--hint", type=pathlib.Path, help="a path the run may still be at (a row's run_root)")
    locate_.add_argument("--root", type=pathlib.Path, action="append", help="search only these folders; repeatable")
    index_ = sub.add_parser("index", help="list the runs a tar holds in the archives.jsonl beside it")
    index_.add_argument("archives", type=pathlib.Path, nargs="+")
    adopt_ = sub.add_parser("adopt", help="give runs from before results schema 40 a uid and fill their rows")
    adopt_.add_argument("roots", type=pathlib.Path, nargs="+", help="run folders or experiment roots of them")
    adopt_.add_argument(
        "--db",
        type=pathlib.Path,
        action="append",
        default=[],
        help="a database outside the runs whose rows name them (pooled, canon); repeatable",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command line of the run-identity verbs alone (run_cluster.sh)."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    add_verbs(parser.add_subparsers(dest="command", required=True))
    return run(parser.parse_args(argv))


def run(args: argparse.Namespace) -> int:
    """Run the verb ``args`` names."""
    match args.command:
        case "ensure":
            print(ensure(args.run_dir).run_uid)
            return 0
        case "locate":
            found = locate(args.run_uid, args.hint, args.root)
            if found is not None:
                print(found)
                return 0
            packed = locate_archived(args.run_uid, args.root)
            if packed is not None:
                print(f"{packed[0]}:{packed[1]}")
                return 0
            print(f"runs locate: no run folder or indexed archive holds uid {args.run_uid}", file=sys.stderr)
            return 1
        case "index":
            for archive in args.archives:
                for entry in index_archive(archive):
                    print(f"{entry.run_uid} {archive}:{entry.member}")
            return 0
        case _:
            try:
                adopted = adopt(args.roots, args.db)
            except (OSError, sqlite3.Error, results_schema.SchemaVersionError) as failed:
                print(f"runs adopt: {failed}", file=sys.stderr)
                return 1
            for run_dir, record, filled in adopted:
                print(f"{record.run_uid} {run_dir} rows={filled}")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
