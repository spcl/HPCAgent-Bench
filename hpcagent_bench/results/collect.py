# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect an experiment's recorded data into one self-describing directory, verify it, archive it.

Copy-only: sources are read-only, overlapping outputs are refused, DBs are copied as consistent snapshots. A copy holds
every episode's logs, its Claude Code sessions and the extract of its transcripts
(:mod:`hpcagent_bench.results.transcripts`, with ``--full-transcripts`` also the stream logs and the other harnesses'
transcripts whole), the whole archive of every packed episode (:mod:`hpcagent_bench.harness.artifacts`) and every
file a re-grade reads: prebuilt libraries, agent libraries. Files with the name of a secret (:data:`SECRET_GLOBS`) are
left out. File contents are not searched: sessions and episode archives hold raw tool output, which can show a key that
was in the agent's environment.

Verify checks every file by hash, every graded source and library by its own hash, every episode archive against its
index, and that every recorded episode has a transcript extract that holds its transcript. ``archive
--remove-sources`` removes the collected roots, whole.

    hpcagent-bench collect copy --out $DATA          # run roots + their DBs, transcripts as extracts
    hpcagent-bench collect copy --full-transcripts --out $DATA   # ... and every transcript file whole
    hpcagent-bench collect verify $DATA              # re-hash every file, quick_check every DB
    hpcagent-bench collect archive $DATA             # verify, then $DATA.tar.zst
    hpcagent-bench collect archive --remove-sources $DATA   # ... check the tar, then remove the collected roots
    hpcagent-bench collect bundle MANIFEST --out DIR  # a paper's sources, one verified tar each (results.bundle)
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import enum
import fnmatch
import json
import multiprocessing
import os
import pathlib
import re
import shutil
import sqlite3
import stat
import sys
import tarfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import NamedTuple

from hpcagent_agent.coded import Coded
from hpcagent_agent.driver.capture import BLOBS_DIRNAME
from hpcagent_agent.driver.driver_env import MCP_SERVER_NAME
from hpcagent_agent.records import ArchiveWorker, McpConfig
from hpcagent_agent.tools.http_json import IDENTITY_ENV

from hpcagent_bench import experiments, paths
from hpcagent_bench.cache_files import file_sha256, sync
from hpcagent_bench.harness import deferred, record_identity, results_db, results_rewrite, results_schema, sandbox
from hpcagent_bench.harness.episodes import EpisodeRecord
from hpcagent_bench.results import data_guard, run_identity, transcripts
from hpcagent_bench.run_layout import (
    AGENTS_DIRNAME,
    CAPTURES_DIRNAME,
    CLAUDE_SESSIONS,
    EPISODES_DIRNAME,
    EPISODES_INDEX,
    JUDGE_DIRNAME,
    MERGE_FAILED_NAME,
    MERGED_DB_NAME,
    RANK_DIR,
    SPENT_DIRNAME,
    TOKENS_NAME,
    TRANSCRIPT_DIRS,
    WORKER_GLOB,
    WORKSPACES_ARCHIVE,
    run_path,
)
from hpcagent_bench.support.zst import ZstdError, file_print, tar_prints, zst_tar

__all__ = [
    "DB_SUFFIXES",
    "RUN_FILE_GLOBS",
    "SECRET_GLOBS",
    "SKIP_DIRS",
    "SKIP_DIR_GLOBS",
    "SOURCES",
    "SUMS",
    "TRANSCRIPTS",
    "DataSource",
    "Graded",
    "Home",
    "Need",
    "Plan",
    "Root",
    "Survey",
    "Worker",
    "archive",
    "archive_damage",
    "archive_folders",
    "archive_job",
    "archive_problems",
    "archived_workers",
    "build_parser",
    "check_roots",
    "copy",
    "copy_db",
    "copy_file",
    "covers",
    "descended",
    "env_script",
    "extract_kept",
    "extract_of",
    "files_of",
    "full_copy",
    "graded",
    "graded_of",
    "graded_problems",
    "holds_transcript",
    "in_copy",
    "in_session",
    "in_spool",
    "in_worker",
    "is_db",
    "job_dir_of",
    "listed_roots",
    "main",
    "missing_transcripts",
    "needed_jobs",
    "open_files_under",
    "over_extracts",
    "plan",
    "quick_check",
    "remove_sources",
    "roots_of",
    "secret",
    "skipped_dir",
    "stranded",
    "surveyed",
    "uncopied",
    "verify",
    "walk",
    "wanted",
    "worker_of",
    "workers",
    "write_extract",
    "write_sums",
]


class DataSource(Coded):
    """Which kind of source a collected root is; its spelling is its directory under ``<out>``."""

    RUNS = enum.auto()
    DB = enum.auto()


#: Directory names never descended into: agent homes, model and build caches, environments.
SKIP_DIRS = frozenset(
    {
        "home",
        ".cache",
        "vllm",
        "dacecache",
        "__pycache__",
        ".git",
        ".frozen",
        ".frozen-store",
        ".venv",
        "venv",
        "site-packages",
        "node_modules",
    }
)
#: Directory-name patterns never descended into.
SKIP_DIR_GLOBS = ("rocprof_out*", "dacecache-*", "dbg*", ".*.partial")
#: SQLite database files (their -wal/-shm sidecars are folded in by the backup).
DB_SUFFIXES = frozenset({".db", ".sqlite"})
#: Run-root files kept besides the DBs and the episodes' worker directories (the merge-failed marker too, or a
#: partial ``results.db`` reads as merged, and which queued ``/submit``s are graded, or a copy reads all as pending).
RUN_FILE_GLOBS = (
    "*.resolved",
    "*.json",
    "*.jsonl",
    "*.csv",
    "prompt.txt",
    MERGE_FAILED_NAME,
    f"*{deferred.QUEUE_SUFFIX}{deferred.DONE_SUFFIX}",
)
#: File names never collected: what holds a key or a token (launch env files, the MCP and
#: litellm configs, an agent's Claude config and credentials).
SECRET_GLOBS = (
    ".env",
    ".env.*",
    "mcp.json",
    "litellm.yaml",
    ".claude.json*",
    ".credentials.json",
    "credentials*",
    ".netrc",
    "auth.json",
    "*secret*",
    "*api*key*",
    "*.pem",
    "*.key",
)

#: The end of a tar's name.
TAR_NAME = re.compile(r"\.(tar(\.\w+)?|tgz|tzst)$")

SUMS = "SHA256SUMS"
SOURCES = "SOURCES.tsv"
#: How a copy holds the episodes' transcripts: ``extract`` (the default) or ``full`` (``--full-transcripts``, and a
#: copy without this file, made before extracts).
TRANSCRIPTS = "TRANSCRIPTS"

#: ``(source root, its copy)``: where the files of one collected root land.
type Home = tuple[pathlib.Path, pathlib.Path]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Root:
    """One source root and where its copy lands."""

    kind: DataSource
    path: pathlib.Path

    @property
    def dest(self) -> pathlib.PurePosixPath:
        """The root's directory in the collection."""
        return pathlib.PurePosixPath(self.kind.text, self.path.name)


def is_db(rel: pathlib.PurePath) -> bool:
    """Whether ``rel`` names a database."""
    return rel.suffix in DB_SUFFIXES


def skipped_dir(name: str) -> bool:
    """Whether a directory named ``name`` is skipped."""
    return name in SKIP_DIRS or any(fnmatch.fnmatch(name, g) for g in SKIP_DIR_GLOBS)


def secret(name: str) -> bool:
    """Whether a file named ``name`` may hold a secret."""
    return any(fnmatch.fnmatch(name.lower(), g) for g in SECRET_GLOBS)


def in_worker(rel: pathlib.PurePath) -> pathlib.PurePosixPath | None:
    """``rel`` below an episode's worker directory (``agents/node-N/problem-P-worker-W``, the folder every harness
    writes its transcript and logs in); None for a path elsewhere."""
    layout = WORKER_GLOB.split("/")
    parts = rel.parts
    for at in range(len(parts) - len(layout) + 1):
        if all(fnmatch.fnmatch(part, glob) for part, glob in zip(parts[at:], layout, strict=False)):
            return pathlib.PurePosixPath(*parts[at + len(layout) :])
    return None


def descended(kind: DataSource, rel_dir: pathlib.PurePath) -> bool:
    """Whether a walk of a root of ``kind`` enters the directory ``rel_dir``: not a skipped one, or in a judge's spool,
    or on the way to or inside a transcript folder of a worker directory."""
    if kind is DataSource.RUNS and in_spool(rel_dir):
        return True
    inner = in_worker(rel_dir) if kind is DataSource.RUNS else None
    if inner is not None and any(inner.is_relative_to(t) or t.is_relative_to(inner) for t in TRANSCRIPT_DIRS):
        return True
    return not any(skipped_dir(part) for part in rel_dir.parts)


def wanted(kind: DataSource, rel: pathlib.PurePath) -> bool:
    """Whether the file at ``rel`` (relative to its root) is collected for a root of ``kind``: every file of a
    judge's spool, whatever its name; else never a secret; every file of an episode's worker directory outside skipped
    folders, its transcript folders included; the DBs."""
    if kind is DataSource.RUNS and in_spool(rel):
        return True
    if secret(rel.name):
        return False
    if kind is DataSource.RUNS and in_session(rel):
        return True
    if any(skipped_dir(part) for part in rel.parts[:-1]):
        return False
    if is_db(rel) or (kind is DataSource.RUNS and in_worker(rel) is not None):
        return True
    match kind:
        case DataSource.RUNS:
            return not {"observations", CAPTURES_DIRNAME, SPENT_DIRNAME}.isdisjoint(rel.parts[:-1]) or any(
                fnmatch.fnmatch(rel.name, g) for g in RUN_FILE_GLOBS
            )
        case DataSource.DB:
            return False


def in_spool(rel: pathlib.PurePath) -> bool:
    """Whether ``rel`` is or lies in the spool of a judge's queue (:func:`deferred.spool_dir`), which alone holds the
    libraries and headers of a queued ``/submit``."""
    return any(part.endswith(f"{deferred.QUEUE_SUFFIX}{deferred.SPOOL_SUFFIX}") for part in rel.parts)


def in_session(rel: pathlib.PurePath) -> bool:
    """Whether ``rel`` lies in the Claude Code sessions (:data:`CLAUDE_SESSIONS`) of an episode's worker directory."""
    inner = in_worker(rel)
    return inner is not None and inner.is_relative_to(CLAUDE_SESSIONS)


def worker_of(rel: pathlib.PurePosixPath) -> pathlib.PurePosixPath | None:
    """The worker directory ``rel`` lies in, relative to the same root; None for a path outside one."""
    inner = in_worker(rel)
    return None if inner is None else pathlib.PurePosixPath(*rel.parts[: len(rel.parts) - len(inner.parts)])


@dataclasses.dataclass(frozen=True, slots=True)
class Worker:
    """One episode's worker directory of a root: its harness, and the transcript files its extract is read from."""

    rel: pathlib.PurePosixPath
    harness: str
    sources: tuple[pathlib.PurePosixPath, ...]


def workers(root: Root, files: Iterable[pathlib.PurePosixPath]) -> list[Worker]:
    """The worker directories ``files`` of ``root`` lie in, each with its harness (:func:`transcripts.harness_of`)
    and, for a harness with an extractor, its transcript files that are no secret."""
    found: list[Worker] = []
    for rel in sorted({w for file in files if (w := worker_of(file)) is not None}):
        path = root.path / rel
        harness = transcripts.harness_of(path)
        read = transcripts.sources(path, harness) if harness in transcripts.EXTRACTORS else []
        sources = tuple(rel / source.relative_to(path).as_posix() for source in read if not secret(source.name))
        found.append(Worker(rel, harness, sources))
    return found


@dataclasses.dataclass(frozen=True, slots=True)
class Plan:
    """What a copy takes of one root: its files (``place in the copy -> file of the root``, both relative), the workers
    it writes an extract for, and why it refuses the root."""

    files: dict[pathlib.PurePosixPath, pathlib.PurePosixPath]
    extracts: list[Worker]
    refused: list[str]


def archive_folders(top: pathlib.Path) -> list[pathlib.Path]:
    """The absolute path of every folder under ``top`` that holds an episode archive or the index of a job's archives,
    whatever the folders above it are named. The leftovers of a pack that was cut off (``.<label>.partial``) are none."""
    from hpcagent_bench.harness import artifacts  # Lazy: artifacts imports this module.

    found: list[pathlib.Path] = []
    for directory, dirs, files in data_guard.walked(top.absolute()):
        if AGENTS_DIRNAME in dirs and any(directory.glob(WORKER_GLOB)):
            dirs[:] = [name for name in dirs if name == EPISODES_DIRNAME]  # a job: no other job lies in it
        dirs[:] = sorted(name for name in dirs if not fnmatch.fnmatch(name, ".*.partial"))
        if artifacts.EPISODE_JSON in files or (directory.name == EPISODES_DIRNAME and EPISODES_INDEX in files):
            found.append(directory)
    return found


def archive_job(folder: pathlib.Path) -> pathlib.Path:
    """The run directory of a folder of :func:`archive_folders`."""
    return folder.parent if folder.name == EPISODES_DIRNAME else folder.parents[2]


def archive_damage(folders: Iterable[pathlib.Path], threads: int) -> list[str]:
    """What is wrong with the episode archives in ``folders`` (:func:`archive_folders`): a member that is missing or
    does not have the sha256 its job's index states, an archive no index lists, an index that does not parse."""
    from hpcagent_bench.harness import artifacts  # Lazy: artifacts imports this module.

    def damage(job: pathlib.Path) -> list[str]:
        try:
            return artifacts.verify_run(job)
        except ValueError as exc:
            return [f"{job / EPISODES_DIRNAME / EPISODES_INDEX}: {exc}"]

    jobs = sorted({archive_job(folder) for folder in folders})
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        return [problem for problems in pool.map(damage, jobs) for problem in problems]


def archived_workers(top: pathlib.Path, folders: Iterable[pathlib.Path]) -> dict[pathlib.PurePosixPath, pathlib.Path]:
    """The episode archive among ``folders`` of each worker directory, relative to the root ``top``, that has one."""
    from hpcagent_bench.harness import artifacts  # Lazy: artifacts imports this module.

    found: dict[pathlib.PurePosixPath, pathlib.Path] = {}
    for folder in folders:
        if folder.name != EPISODES_DIRNAME:
            worker = ArchiveWorker.model_validate_json((folder / artifacts.EPISODE_JSON).read_bytes()).worker
            found[pathlib.PurePosixPath(archive_job(folder).relative_to(top).as_posix()) / worker] = folder
    return found


def covers(extract: pathlib.Path, root: Root, worker: Worker) -> bool:
    """Whether the archived ``extract`` was read from every transcript file ``worker`` still has loose, as it is now."""
    read = transcripts.sources_read(extract)
    return all(
        read.get(source.relative_to(worker.rel).as_posix()) == file_sha256(root.path / source)
        for source in worker.sources
    )


def stranded(job_dir: pathlib.Path) -> set[pathlib.PurePosixPath]:
    """The worker directories of ``job_dir``, relative to it, with a file of :data:`TRANSCRIPT_DIRS` that is only in
    the job's workspaces.tar: up to release 1.2.0 the end of a job moved the OpenHands state there."""
    from hpcagent_bench.harness import artifacts  # Lazy: artifacts imports this module.

    try:
        members = artifacts.workspace_members(job_dir)
    except tarfile.TarError as exc:
        raise SystemExit(f"{job_dir / WORKSPACES_ARCHIVE}: {exc}") from None
    found: set[pathlib.PurePosixPath] = set()
    for member in members:
        rel = pathlib.PurePosixPath(member.name)
        inner, worker = in_worker(rel), worker_of(rel)
        if inner is None or worker is None or not member.isreg() or (job_dir / rel).is_file():
            continue
        if any(inner.is_relative_to(folder) for folder in TRANSCRIPT_DIRS):
            found.add(worker)
    return found


def plan(root: Root, *, full: bool, threads: int = 8) -> Plan:
    """:class:`Plan` of ``root``: every collected file (:func:`walk`) but, unless ``full``, the logs an extract
    replaces, and every file of every episode archive. A Claude Code session file stays whole: it is small and holds
    the tool results no extract does.

    The extract of a packed episode is the archive's own, unless the worker directory holds a transcript file the
    archive does not (an episode that went on after the pack). An archive with no extract (a harness without an
    extractor, a runner that failed before its first call) stands alone: none is made from the files the pack left.
    Refused: a damaged archive, and among the workers with no archive one of a harness with no extractor unless
    ``full``, one with transcript files only in the job's workspaces.tar, and one whose agent ran and whose transcript
    is gone."""
    files = {rel: rel for rel in walk(root)}
    if root.kind is not DataSource.RUNS:
        return Plan(files, [], [])
    top = root.path.absolute()
    folders = archive_folders(top)
    if cut := [folder for folder in folders if not data_guard.within(archive_job(folder), top)]:
        return Plan(files, [], [f"{folder}: its job's folder is not in the root {top}" for folder in cut])
    if damaged := archive_damage(folders, threads):
        return Plan(files, [], damaged)
    for folder in folders:
        for file in sorted(path for path in folder.iterdir() if path.is_file()):
            rel = pathlib.PurePosixPath(file.relative_to(top).as_posix())
            files[rel] = rel
    found = {worker.rel: worker for worker in workers(root, files)}
    if not full:
        for source in (source for worker in found.values() for source in worker.sources if not in_session(source)):
            files.pop(source, None)
    archived = archived_workers(top, folders)
    for rel, folder in archived.items():
        extract = folder / transcripts.EXTRACT_NAME
        if extract.is_file() and (rel not in found or covers(extract, root, found[rel])):
            files[rel / transcripts.EXTRACT_NAME] = pathlib.PurePosixPath(extract.relative_to(top).as_posix())
            found.pop(rel, None)
    jobs = {rel.parents[2] for rel in found if rel not in archived}
    moved = {job / worker for job in jobs for worker in stranded(root.path / job)}
    extracts: list[Worker] = []
    refused: list[str] = []
    for rel, worker in found.items():
        path = root.path / rel
        extracted = worker.harness in transcripts.EXTRACTORS
        lost = transcripts.lost(path, worker.harness, worker.sources)
        if rel in archived:
            if extracted and not lost:
                extracts.append(worker)
        elif not extracted:
            if not full:
                refused.append(
                    f"{path}: harness {worker.harness!r} has no transcript extractor; collect with --full-transcripts"
                )
        elif rel in moved:
            refused.append(
                f"{path}: part of its transcript is only in {WORKSPACES_ARCHIVE}. `hpcagent-bench runs pack "
                f"{root.path / rel.parents[2]}` puts it in an episode archive, which a copy takes whole"
            )
        elif lost:
            refused.append(f"{path}: its agent ran, and its transcript is neither here nor in an episode archive")
        else:
            extracts.append(worker)
    return Plan(files, extracts, refused)


def extract_of(root: Root, worker: Worker) -> bytes:
    """The uncompressed extract of ``worker`` of ``root`` as it is now."""
    path = root.path / worker.rel
    return transcripts.extract(path, worker.harness, [root.path / source for source in worker.sources])


def write_extract(root: Root, worker: Worker, dest: pathlib.Path) -> None:
    """Write a worker's compressed transcript extract under ``dest``."""
    target = dest / worker.rel / transcripts.EXTRACT_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(transcripts.compress(extract_of(root, worker)))


def extract_kept(root: Root, worker: Worker, dest: pathlib.Path) -> bool:
    """Whether the copy under ``dest`` holds the extract ``worker`` of ``root`` gives now."""
    kept = dest / worker.rel / transcripts.EXTRACT_NAME
    return kept.is_file() and transcripts.decompress(kept.read_bytes()) == extract_of(root, worker)


def over_extracts[T](
    task: Callable[[Root, Worker, pathlib.Path], T], jobs: Sequence[tuple[Root, Worker, pathlib.Path]], processes: int
) -> list[T]:
    """``task`` of each ``(root, worker, its copy's root)``, in processes: an extract is parsed JSON, bound by one
    interpreter's lock in threads."""
    if not jobs:
        return []
    context = multiprocessing.get_context("forkserver")
    with concurrent.futures.ProcessPoolExecutor(max(1, processes), mp_context=context) as pool:
        return list(pool.map(task, *zip(*jobs, strict=True), chunksize=1))


def is_job(directory: pathlib.Path) -> bool:
    """Whether ``directory`` is a run directory: it has a results DB or an episode's worker directory."""
    return (directory / MERGED_DB_NAME).is_file() or any(directory.glob(WORKER_GLOB))


def holds_results(kind: DataSource, top: pathlib.Path) -> bool:
    """Whether a run directory, or in a root of databases any database, lies at or below ``top``."""
    return any(
        is_job(directory) if kind is DataSource.RUNS else any(is_db(pathlib.PurePath(name)) for name in files)
        for directory, unused_dirs, files in data_guard.walked(top)
    )


def regular(file: pathlib.Path) -> bool:
    """Whether ``file`` is a regular file, no link; False for one that is gone. One that cannot be read raises."""
    try:
        return stat.S_ISREG(file.lstat().st_mode)
    except FileNotFoundError:
        return False


def walk(root: Root) -> Iterator[pathlib.PurePosixPath]:
    """Every collected file of ``root``, relative to it, pruning skipped directories. Those names say what a folder of
    a job is: above the jobs, a folder with such a name (a study called ``dbg-rehearsal``) is pruned only when it
    holds no results, and the paths below it are judged from there."""
    top = pathlib.PurePosixPath()
    #: Each directory still to visit: the folder its path is judged from, and whether a job holds it.
    visit = {top: (top, is_job(root.path))}
    for directory, dirs, files in data_guard.walked(root.path):
        here = pathlib.PurePosixPath(directory.relative_to(root.path).as_posix())
        base, in_job = visit.pop(here)
        inner = here.relative_to(base)
        for name in dirs:
            if descended(root.kind, inner / name):
                visit[here / name] = (base, in_job or is_job(directory / name))
            elif not in_job and holds_results(root.kind, directory / name):
                visit[here / name] = (here / name, is_job(directory / name))
        dirs[:] = sorted(name for name in dirs if here / name in visit)
        for name in sorted(files):
            if wanted(root.kind, inner / name) and regular(directory / name):
                yield here / name


def copy_db(src: pathlib.Path, dst: pathlib.Path) -> None:
    """A consistent snapshot of ``src`` at ``dst`` (read-only), else a copy with its -wal/-shm sidecars."""
    try:
        with (
            contextlib.closing(results_db.connect_ro(src, timeout=60, finished=results_db.finished_db(src))) as source,
            contextlib.closing(sqlite3.connect(dst)) as target,
        ):
            source.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")  # one self-contained file, no -wal/-shm
    except sqlite3.Error:
        dst.unlink(missing_ok=True)
        for suffix in ("", "-wal", "-shm"):
            side = src.with_name(src.name + suffix)
            if side.is_file():
                shutil.copy2(side, dst.with_name(dst.name + suffix))


def copy_file(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copy one file; a database is copied through SQLite."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if is_db(dst):
        copy_db(src, dst)
    else:
        shutil.copy2(src, dst)


def roots_of(args: argparse.Namespace) -> list[Root]:
    """The roots the command line names: run roots, then database roots."""
    roots = [Root(kind=DataSource.RUNS, path=pathlib.Path(p)) for p in args.runs or [experiments.runs_root()]]
    roots += [Root(kind=DataSource.DB, path=pathlib.Path(p)) for p in args.db_root]
    return roots


def check_roots(roots: Sequence[Root], out: pathlib.Path) -> None:
    """Refuse missing roots, two roots landing on one destination, and an output overlapping a root."""
    seen: dict[pathlib.PurePosixPath, pathlib.Path] = {}
    for root in roots:
        if not root.path.is_dir():
            raise SystemExit(f"{root.kind.text} root {root.path} is not a directory")
        if root.dest in seen:
            raise SystemExit(f"{root.path} and {seen[root.dest]} both land on {root.dest}; collect them separately")
        seen[root.dest] = root.path
    try:
        data_guard.check_output(out, [r.path for r in roots])
    except data_guard.ProtectedPathError as exc:
        raise SystemExit(str(exc)) from exc
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; collect into a fresh directory")


def env_script(roots: Sequence[Root]) -> str:
    """``env.sh`` for the unpacked copy: the extractor's run roots."""
    lines = ['DATA=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)', "export DATA"]
    runs = [r for r in roots if r.kind is DataSource.RUNS]
    if runs:
        lines.append(f'export RUNS="$DATA/{runs[0].dest}"')
    return "\n".join(lines) + "\n"


@dataclasses.dataclass(frozen=True, slots=True)
class Need:
    """A file a re-grade reads besides its results DB, at the path it reads it (:func:`~hpcagent_bench.run_layout.run_path`)."""

    path: pathlib.Path
    #: Its sha256; ``""`` for an agent folder, whose grades recorded only a digest of its files' times.
    sha256: str
    what: str

    def files(self) -> list[pathlib.Path]:
        """The files of this need where it is: the file, or an agent folder's ``lib``/``include``."""
        if self.sha256:
            return [self.path] if self.path.is_file() else []
        listings = [data_guard.listed(self.path / sub) for sub in data_guard.ARCHIVE_KEEP]
        return sorted(file for listing in listings for file in listing.files if file.is_file())

    def met(self, kept: pathlib.Path | None) -> bool:
        """Whether a copy holds this need at ``kept``."""
        if kept is None:
            return False
        if self.sha256:
            return kept.is_file() and file_sha256(kept) == self.sha256
        return sandbox.library_digest(kept) != ""


@dataclasses.dataclass(frozen=True, slots=True)
class Graded:
    """What a re-grade of one results DB's grades reads (:func:`graded`)."""

    #: Sources a grade names whose stored text is missing or does not hash to its key.
    unhashed: list[str]
    needs: list[Need]
    #: ``(job, label)`` of every episode it records.
    episodes: list[tuple[int, str]] = dataclasses.field(default_factory=list)


def graded(db: pathlib.Path, *, finished: bool) -> Graded:
    """What a re-grade of the results DB ``db`` reads besides its rows: every prebuilt library a grade ran, every agent
    folder whose ``lib``/``include`` a grade linked and, for a job's DB, every file of a captured program. Raises SchemaVersionError (NoResultsError: no results at all)."""
    with results_db.reading(db, finished=finished) as conn:
        unhashed = results_db.unhashed_sources(conn)
        libraries = conn.execute("SELECT DISTINCT library, library_hash FROM grades WHERE library != ''").fetchall()
        folders = conn.execute("SELECT DISTINCT agent_root FROM grades WHERE agent_libs != ''").fetchall()
        episodes = [(int(job), str(label)) for job, label in conn.execute("SELECT DISTINCT job, label FROM episodes")]
        bundles = conn.execute("SELECT bundle_id, manifest FROM bundles ORDER BY bundle_id").fetchall()
    needs = [Need(run_path(str(lib), db), str(digest), f"library {lib}") for lib, digest in libraries]
    needs += [Need(run_path(str(root), db), "", f"agent libraries {root}") for (root,) in folders]
    if (job_dir := job_dir_of(db)) is not None:
        blobs = job_dir / CAPTURES_DIRNAME / BLOBS_DIRNAME
        captured = {
            str(file["sha256"]): f"file {file['path']} of captured program {bundle_id}"
            for bundle_id, manifest in bundles
            for file in json.loads(manifest)["files"]
        }
        needs += [Need(blobs / digest, digest, what) for digest, what in captured.items()]
    return Graded(unhashed, needs, episodes)


def job_dir_of(db: pathlib.Path) -> pathlib.Path | None:
    """The job directory a run's results DB lies in (its ``results.db``, a judge rank's shard); None for another."""
    if db.name == MERGED_DB_NAME:
        return db.parent
    if RANK_DIR.fullmatch(db.parent.name) and db.parent.parent.name == JUDGE_DIRNAME:
        return db.parents[2]
    return None


def worker_label(worker: pathlib.Path) -> str | None:
    """The episode label a worker directory belongs to: its record's (``tokens.json``), else the one the MCP config its
    attempt started with names (an episode its job's end cut off before the record); None when neither does. A file
    that is there and malformed raises."""
    tokens = worker / TOKENS_NAME
    if tokens.is_file() and (label := EpisodeRecord.model_validate_json(tokens.read_text(encoding="utf-8")).episode_id):
        return label
    config = worker / "mcp.json"
    if not config.is_file():
        return None
    server = McpConfig.model_validate_json(config.read_text(encoding="utf-8")).mcpServers.get(MCP_SERVER_NAME)
    return (server.env.get(dict(IDENTITY_ENV)["episode_id"]) or None) if server else None


def worker_dirs(job_dir: pathlib.Path, labels: Iterable[str]) -> dict[str, pathlib.Path]:
    """The worker directory (``agents/node-N/problem-P-worker-W``, where its harness wrote its transcript and logs) of
    each of ``labels`` in ``job_dir``; a label of no driver episode is left out.

    The driver names the folder for the problem's id and the label for the problem's place in the node's list. The two
    differ in a job of a subset of problems (an owed rerun, an mlscale node), so the folder whose record
    (``tokens.json``, else the MCP config the attempt started with) names the label is its folder; the composed name
    stands only for a folder none claims."""
    recorded: dict[str, pathlib.Path] = {}
    for worker in sorted(job_dir.glob(WORKER_GLOB)):
        if (label := worker_label(worker)) is not None:
            recorded[label] = worker
    claimed = set(recorded.values())
    found: dict[str, pathlib.Path] = {}
    for label in labels:
        match = record_identity.LABEL.fullmatch(label)
        if match is None:
            continue
        composed = (
            job_dir / AGENTS_DIRNAME / f"node-{match['node']}" / f"problem-{match['problem']}-worker-{match['worker']}"
        )
        if label in recorded:
            found[label] = recorded[label]
        elif composed not in claimed:
            found[label] = composed
    return found


def missing_transcripts(
    db: pathlib.Path, episodes: Iterable[tuple[int, str]], *, full: bool = True
) -> list[pathlib.Path]:
    """For the episodes the job DB ``db`` records in its own job: the worker directories that hold no file, the
    extracts that hold no transcript (:func:`holds_transcript`), and unless ``full`` (a copy of transcript extracts) the
    extracts that are missing, but for an episode whose archive in the copy has none."""
    from hpcagent_bench.harness import artifacts  # Lazy: artifacts imports this module.

    job_dir = job_dir_of(db)
    if job_dir is None or (job := record_identity.job_of_dir(job_dir)) == results_schema.LOCAL_JOB:
        return []
    archives = artifacts.index(job_dir)
    missing: set[pathlib.Path] = set()
    for label, folder in worker_dirs(job_dir, (label for episode_job, label in episodes if episode_job == job)).items():
        extract = folder / transcripts.EXTRACT_NAME
        optional = full or (label in archives and transcripts.EXTRACT_NAME not in archives[label].members)
        if not any(path.is_file() for path in folder.rglob("*")):
            missing.add(folder)
        elif (extract.is_file() or not optional) and not holds_transcript(folder):
            missing.add(extract)
    return sorted(missing)


def holds_transcript(worker: pathlib.Path) -> bool:
    """Whether the extract in the worker directory ``worker`` of a copy reads, and was read from a transcript if the
    agent ran (:func:`transcripts.lost`)."""
    try:
        read = transcripts.sources_read(worker / transcripts.EXTRACT_NAME)
    except ValueError:
        return False
    return not transcripts.lost(worker, transcripts.harness_of(worker), read)


def full_copy(out: pathlib.Path) -> bool:
    """Whether the copy ``out`` holds the transcript files whole (:data:`TRANSCRIPTS`)."""
    marker = out / TRANSCRIPTS
    return not marker.is_file() or marker.read_text().strip() == "full"


def in_copy(file: pathlib.Path, homes: Sequence[Home]) -> pathlib.Path | None:
    """Where ``file`` lands in a copy of the roots ``homes``; None when no root holds it."""
    real = data_guard.real(file)
    return next((dest / real.relative_to(home) for home, dest in homes if data_guard.within(real, home)), None)


def needed_jobs(
    roots: Sequence[Root], dbs: Iterable[pathlib.Path], out: pathlib.Path
) -> dict[pathlib.Path, pathlib.Path]:
    """``copy -> file`` of every file a grade of the results DBs ``dbs`` needs (:func:`graded`) that lies in one
    of ``roots``, at its place in that root: where a re-grade of the copy looks for it."""
    homes = [(data_guard.real(root.path), out / root.dest) for root in roots]
    found: dict[pathlib.Path, pathlib.Path] = {}
    for db in dbs:
        try:
            needs = graded(db, finished=results_db.finished_db(db)).needs
        except (results_schema.SchemaVersionError, sqlite3.DatabaseError):
            continue  # not a results DB: verify reports it
        for file in (file for need in needs for file in need.files()):
            if (kept := in_copy(file, homes)) is not None:
                found[kept] = file
    return found


def copy(roots: Sequence[Root], out: pathlib.Path, *, threads: int = 8, full_transcripts: bool = False) -> int:
    """Copy every collected file of ``roots`` and every file their grades need (:func:`graded`) under ``out``, and
    write each episode's transcript extract in its worker directory there (:func:`plan`; with ``full_transcripts``
    beside the transcript files themselves); write SOURCES.tsv, TRANSCRIPTS, env.sh, SHA256SUMS. Refused
    (SystemExit, nothing written) for every reason :func:`plan` names."""
    check_roots(roots, out)
    plans = {root: plan(root, full=full_transcripts, threads=threads) for root in roots}
    if refused := [line for p in plans.values() for line in p.refused]:
        raise SystemExit("nothing collected:\n" + "\n".join(refused))
    out.mkdir(parents=True, exist_ok=True)
    jobs = {out / r.dest / rel: r.path.absolute() / file for r in roots for rel, file in plans[r].files.items()}
    jobs |= needed_jobs(roots, [src for dst, src in jobs.items() if is_db(dst)], out)
    over_extracts(write_extract, [(r, w, out / r.dest) for r in roots for w in plans[r].extracts], threads)
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda job: copy_file(job[1], job[0]), jobs.items()))
    (out / TRANSCRIPTS).write_text("full\n" if full_transcripts else "extract\n")
    (out / SOURCES).write_text("".join(f"{r.kind.text}\t{r.dest}\t{r.path.resolve()}\n" for r in roots))
    (out / "env.sh").write_text(env_script(roots))
    commit = paths.git_head(paths.repo_root())
    (out / "COMMIT").write_text(f"{commit or 'unknown'}\n")
    write_sums(out, threads=threads)
    return len(jobs)


def files_of(out: pathlib.Path) -> list[pathlib.Path]:
    """Every collected file under ``out`` except the checksum file."""
    return sorted(p for p in data_guard.listed(out).files if p.name != SUMS)


def write_sums(out: pathlib.Path, *, threads: int = 8) -> None:
    """Write the SHA-256 checksum file of everything under ``out``."""
    files = files_of(out)
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        digests = list(pool.map(file_sha256, files))
    (out / SUMS).write_text(
        "".join(f"{d}  {p.relative_to(out).as_posix()}\n" for d, p in zip(digests, files, strict=True))
    )


def verify(out: pathlib.Path, *, threads: int = 8) -> list[str]:
    """Problems with a collected directory: checksum mismatches, missing/extra files, corrupt DBs, episode archives
    that are not what their index states (:func:`archive_damage`), graded answers and transcripts it lacks."""
    sums = out / SUMS
    if not sums.is_file():
        return [f"{sums} missing"]
    lines = [line.partition("  ") for line in sums.read_text().splitlines() if line]
    expected = {rel: digest for digest, sep, rel in lines if sep}
    present = {p.relative_to(out).as_posix(): p for p in files_of(out)}
    problems = [f"malformed {SUMS} line: {digest}" for digest, sep, _ in lines if not sep]
    problems += [f"missing {rel}" for rel in sorted(expected.keys() - present.keys())]
    problems += [f"not in {SUMS}: {rel}" for rel in sorted(present.keys() - expected.keys())]
    common = sorted(expected.keys() & present.keys())
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        digests = list(pool.map(lambda rel: file_sha256(present[rel]), common))
    problems += [f"checksum {rel}" for rel, got in zip(common, digests, strict=True) if got != expected[rel]]
    for rel in common:
        if is_db(pathlib.PurePath(rel)):
            problems += [f"sqlite {rel}: {msg}" for msg in quick_check(present[rel])]
    if damaged := archive_damage(archive_folders(out), threads):
        return problems + damaged
    return problems + graded_problems(out)


def graded_of(out: pathlib.Path) -> tuple[dict[pathlib.Path, Graded], list[str]]:
    """:func:`graded` of every results DB of the copy ``out``, and the DBs it could not read."""
    found: dict[pathlib.Path, Graded] = {}
    problems: list[str] = []
    for db in (path for path in files_of(out) if is_db(path)):
        try:
            found[db] = graded(db, finished=True)
        except results_schema.NoResultsError:
            continue
        except (results_schema.SchemaVersionError, sqlite3.DatabaseError) as exc:
            problems.append(f"graded sources of {db.relative_to(out).as_posix()} not checked: {exc}")
    return found, problems


def graded_problems(out: pathlib.Path) -> list[str]:
    """What a re-grade of the copy ``out`` would not find, per results DB: a source whose text is missing or does not
    hash to its key, a need (:func:`graded`) the copy does not hold, and an episode of a job DB whose worker directory
    (its transcript and logs) is not in the copy; the bytes of what is there are checked against SHA256SUMS."""
    homes = [(root.path, dest) for root, dest in listed_roots(out)] if (out / SOURCES).is_file() else []
    full = full_copy(out)
    found, problems = graded_of(out)
    for db, entry in found.items():
        rel = db.relative_to(out).as_posix()
        problems += [f"source {digest} of {rel}: missing, or its text does not hash to it" for digest in entry.unhashed]
        problems += [
            f"transcript of an episode of {rel}: {folder.relative_to(out).as_posix()} not in the copy"
            for folder in missing_transcripts(db, entry.episodes, full=full)
        ]
        for need in entry.needs:
            inside = data_guard.within(data_guard.real(need.path), data_guard.real(out))
            if not need.met(need.path if inside else in_copy(need.path, homes)):
                problems.append(
                    f"{need.what} of {rel}: not in the copy" + (f" with sha256 {need.sha256}" if need.sha256 else "")
                )
    return problems


def quick_check(db: pathlib.Path) -> list[str]:
    """The problems SQLite's quick check finds in ``db``; empty if it is sound."""
    try:
        # A collected directory has no writer, and a sidecar in it would fail the next verify.
        with contextlib.closing(results_db.connect_ro(db, finished=True)) as conn:
            result = [row[0] for row in conn.execute("PRAGMA quick_check")]
    except sqlite3.Error as exc:
        return [str(exc)]
    return [] if result == ["ok"] else result


def archive(out: pathlib.Path) -> pathlib.Path:
    """``out`` as a zstd tar next to it, which has its name only once it read back equal (:func:`archive_problems`;
    SystemExit otherwise). ``out`` itself stays."""
    target = out.with_name(out.name + ".tar.zst")
    partial = target.with_name(f"{target.name}.partial")
    with zst_tar(partial, "w") as tar:
        tar.add(out, arcname=out.name)
    sync(partial)
    if problems := archive_problems(out, partial):
        raise SystemExit("\n".join(problems))
    partial.rename(target)
    sync(target.parent)
    return target


def archive_problems(out: pathlib.Path, target: pathlib.Path) -> list[str]:
    """Why the zstd tar ``target`` is not a whole copy of ``out``: a file of ``out`` it does not hold, a file whose
    bytes differ; a tar that cannot be read is one problem."""
    try:
        held = tar_prints(target)
    except (OSError, EOFError, tarfile.TarError, ZstdError) as exc:
        return [f"{target} does not match {out}: {exc}"]
    files = {f"{out.name}/{path.relative_to(out).as_posix()}": path for path in data_guard.listed(out).files}
    differs = [name for name, path in files.items() if name in held and held[name] != file_print(path)]
    return [f"{target} differs from {out} at {name}" for name in differs] + [
        f"{target} lacks {name}" for name in files if name not in held
    ]


def listed_roots(out: pathlib.Path) -> list[tuple[Root, pathlib.Path]]:
    """Every root ``out`` was collected from (its SOURCES.tsv) with where its copy lies."""
    lines = (line.split("\t") for line in (out / SOURCES).read_text().splitlines() if line)
    return [(Root(kind=DataSource.parse(kind), path=pathlib.Path(path)), out / dest) for kind, dest, path in lines]


class Survey(NamedTuple):
    """What a root holds besides what a copy takes, that its removal has to ask about."""

    #: The run directories in the root.
    runs: list[pathlib.Path]
    #: The tars outside them, and in one any but its own workspaces.tar.
    tars: list[pathlib.Path]


def surveyed(root: pathlib.Path) -> Survey:
    """The :class:`Survey` of ``root``: a tar has the name of one, or an ``archives.jsonl`` beside it names it."""
    found = Survey([], [])
    for directory, dirs, files in data_guard.walked(root):
        indexed = {entry.archive for entry in run_identity.read_index(directory)}
        found.tars.extend(
            directory / name
            for name in sorted(files)
            if name != WORKSPACES_ARCHIVE and (name in indexed or TAR_NAME.search(name))
        )
        if run_identity.is_run(directory) or is_job(directory):
            found.runs.append(directory)
            dirs.clear()
    return found


def uncopied(out: pathlib.Path, *, threads: int = 8) -> list[str]:
    """What removing the roots of ``out`` would lose, checked against the roots as they are now: a file collect takes
    that the copy lacks or holds other bytes of, an episode archive the copy lacks, whatever the kind of its root, or
    whose sha256 is not its index's, a transcript extract the copy lacks or that differs from the one the
    root gives now (a transcript that went on growing), an episode of a harness without an extractor in a copy of
    extracts, a row of a results DB its copy lacks or holds other values of (:func:`results_rewrite.held_rows`: an
    episode's ingest or a canon row after the copy is as much a loss as a grade), a copy of one that no longer
    opens, a file a grade needs (:func:`graded`) that the copy does not hold with its sha256, a tar (:func:`surveyed`),
    which no copy holds and which may be the only copy of an earlier run."""
    listed = listed_roots(out)
    full = full_copy(out)
    homes = [(data_guard.real(root.path), dest) for root, dest in listed]
    problems: list[str] = []
    for root, dest in listed:
        planned = plan(root, full=full, threads=threads)
        problems += planned.refused
        problems += [f"{tar}: a tar is not collected; move it out of the root" for tar in surveyed(root.path).tars]
        if root.kind is not DataSource.RUNS:
            problems += [
                f"{folder}: a {root.kind.text} root's episode archives are not collected"
                for folder in archive_folders(root.path)
            ]
        current = over_extracts(extract_kept, [(root, worker, dest) for worker in planned.extracts], threads)
        problems += [
            f"{root.path / worker.rel}: its transcript extract is not in the copy as it is now"
            for worker, held in zip(planned.extracts, current, strict=True)
            if not held
        ]
        for rel, file in planned.files.items():
            src, kept = root.path / file, dest / rel
            if not kept.is_file() or (not is_db(rel) and file_sha256(src) != file_sha256(kept)):
                problems.append(f"{src}: not in the copy as it is now")
                continue
            if not is_db(rel):
                continue
            try:
                held = results_rewrite.held_rows(src)
            except results_schema.NoResultsError:
                held = {}  # a SQLite file with no results tables: nothing to compare
            except (results_schema.SchemaVersionError, sqlite3.DatabaseError) as exc:
                problems.append(f"{src}: rows not compared ({exc})")
                continue
            if held:
                try:
                    copied = results_rewrite.held_rows(kept)
                except (results_schema.SchemaVersionError, sqlite3.DatabaseError) as exc:
                    problems.append(f"{kept}: copy unreadable ({exc})")
                    continue
                problems += [
                    f"{src}: {len(lost)} {table} row(s) not in the copy"
                    for table, rows in held.items()
                    if (lost := rows - copied.get(table, set()))
                ]
            try:
                needs = graded(src, finished=results_db.finished_db(src)).needs
            except results_schema.NoResultsError:
                continue
            except (results_schema.SchemaVersionError, sqlite3.DatabaseError) as exc:
                problems.append(f"{src}: the files its grades need are not checked ({exc})")
                continue
            problems += [
                f"{need.what} of {src}: not in the copy" for need in needs if not need.met(in_copy(need.path, homes))
            ]
    return problems


def remove_sources(out: pathlib.Path, *, threads: int = 8) -> list[pathlib.Path]:
    """Remove the roots ``out`` was collected from, whole (:func:`data_guard.remove`), and return them. Only for a copy that passed :func:`verify` and is archived (:func:`archive_problems`);
    refused (SystemExit) while :func:`uncopied` finds anything, while Slurm still lists a job of a run in them, and for a protected root itself (collect and remove its
    runs one by one)."""
    roots = [root.path for root, _ in listed_roots(out)]
    protected = set(data_guard.protected_roots())
    if refused := [root for root in roots if data_guard.real(root) in protected]:
        raise SystemExit(f"{', '.join(map(str, refused))}: a protected root itself is not removed")
    if problems := uncopied(out, threads=threads):
        raise SystemExit("nothing removed:\n" + "\n".join(problems))
    from hpcagent_bench.harness import artifacts  # Lazy: artifacts imports this module.

    if running := [run for root in roots for run in surveyed(root).runs if artifacts.job_running(run)]:
        raise SystemExit("nothing removed: the Slurm job of a run is still in squeue:\n" + "\n".join(map(str, running)))
    if held := open_files_under(roots):
        # A writer still running (on NFS its open file also blocks the removal half-way).
        raise SystemExit("nothing removed: a process holds files of the roots open:\n" + "\n".join(held))
    # All or nothing: every root is first renamed aside (atomic), and a failed rename puts the others back.
    staged: list[tuple[pathlib.Path, pathlib.Path]] = []
    try:
        for root in roots:
            aside = root.with_name(f".{root.name}.removing-{os.getpid()}")
            root.rename(aside)
            staged.append((root, aside))
    except OSError as exc:
        for root, aside in reversed(staged):
            aside.rename(root)
        raise SystemExit(f"nothing removed: {exc}") from None
    for _, aside in staged:
        data_guard.remove(aside)
    return roots


def open_files_under(roots: Sequence[pathlib.Path]) -> list[str]:
    """Files under ``roots`` that a process on this host holds open (``/proc/<pid>/fd``; this process included)."""
    homes = [data_guard.real(root) for root in roots]
    held: set[str] = set()
    for fds in pathlib.Path("/proc").glob("[0-9]*/fd"):
        try:
            entries = list(fds.iterdir())
        except OSError:  # another user's process, or one that exited
            continue
        for fd in entries:
            try:
                link = os.readlink(fd)
            except OSError:  # closed meanwhile
                continue
            if link.startswith("/") and any(pathlib.Path(link).is_relative_to(home) for home in homes):
                held.add(f"{link} (pid {fds.parent.name})")
    return sorted(held)


def build_parser() -> argparse.ArgumentParser:
    """The parser of ``hpcagent-bench collect``."""
    ap = argparse.ArgumentParser(prog="hpcagent-bench collect", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="action", required=True)
    cp = sub.add_parser("copy", help="copy the sources into a fresh directory and checksum it")
    cp.add_argument("--out", required=True, type=pathlib.Path, help="fresh output directory")
    cp.add_argument(
        "--runs",
        action="append",
        default=[],
        metavar="DIR",
        help="run root; repeatable (default the experiment runs root)",
    )
    cp.add_argument("--db-root", action="append", default=[], metavar="DIR", help="directory of SQLite DBs; repeatable")
    cp.add_argument(
        "--full-transcripts",
        action="store_true",
        help="keep every transcript file whole (Claude Code stream logs and sessions, mini-SWE-agent trajectories, "
        "OpenHands events and state, runner checkpoints) besides its extract; by default only the extract (reasoning, "
        "text, tool calls, tool results as id + length + sha256, usage, timestamps, attempts) and Claude Code's "
        "session files",
    )
    ar = sub.add_parser("archive", help="verify, then tar")
    ar.add_argument(
        "--remove-sources",
        action="store_true",
        help="once the tar is checked against the copy, remove the collected roots",
    )
    bp = sub.add_parser("bundle", help="bundle a manifest's sources into one folder of verified tars")
    bp.add_argument(
        "manifest", type=pathlib.Path, help="the bundle manifest (TOML, docs/data_collection.md#paper-bundles)"
    )
    bp.add_argument("--out", required=True, type=pathlib.Path, help="the bundle folder (created; resumed if present)")
    bp.add_argument("--only", action="append", default=[], metavar="NAME", help="bundle only this source; repeatable")
    bp.add_argument("--threads", type=int, default=8)
    for p in (cp, sub.add_parser("verify", help="re-check a copy"), ar):
        p.add_argument("--threads", type=int, default=8)
        if p is not cp:
            p.add_argument("out", type=pathlib.Path)
    return ap


def main(argv: Iterable[str] | None = None) -> int:
    """Command line of ``hpcagent-bench collect``: copy, verify or archive results."""
    args = build_parser().parse_args(None if argv is None else list(argv))
    match args.action:
        case "bundle":
            # Deferred: bundle builds on this module (an import cycle at the top).
            from hpcagent_bench.results import bundle  # pylint: disable=import-outside-toplevel

            return bundle.main(args)
        case "copy":
            n = copy(roots_of(args), args.out, threads=args.threads, full_transcripts=args.full_transcripts)
            print(f"collected {n} files into {args.out}")
            return 0
        case "verify" | "archive":
            problems = verify(args.out, threads=args.threads)
            for problem in problems:
                print(problem, file=sys.stderr)
            if problems:
                return 1
            print(f"verified {args.out}")
            if args.action == "archive":
                target = archive(args.out)
                run_identity.index_archive(target)  # the runs it holds stay findable by uid (runs locate)
                if not args.remove_sources:
                    print(f"archived {target}; the sources are untouched")
                    return 0
                print(
                    f"archived {target}; removed {', '.join(map(str, remove_sources(args.out, threads=args.threads)))}"
                )
            return 0
    raise AssertionError(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
