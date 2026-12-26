# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Assemble a paper's data into one folder: one verified tar per source, an index, checksums and a README.

    hpcagent-bench collect bundle paper.toml --out $SCRATCH/paper-data

The manifest names each source once, with the folder (``phase``) and the tar name (``name``) it gets
(docs/data_collection.md, Paper bundles).

A ``runs`` source is collected by :func:`collect.copy` (DBs, submissions, every episode's transcript extract: reasoning
and tool calls, and the whole archive of a packed episode) and archived by :func:`collect.archive`; with ``remove`` its
root goes through :func:`collect.remove_sources` once the tar is in the bundle and in its index. A ``db`` source is a directory of SQLite
DBs, collected the same way. A ``tar`` source, an archive made earlier, is hard-linked (same file system) or copied and compared byte for
byte; with ``copy = false`` it stays where it is (a tar on the project store) and is only checksummed and indexed. A
source already in ``INDEX.tsv`` with its tar present is skipped, so a bundle is filled one source at a time and
resumed after a failure. Every source that fails is named at the
end; the others are bundled.
"""

import argparse
import dataclasses
import enum
import os
import pathlib
import shutil
import sqlite3
import sys
import tomllib
from collections.abc import Iterable

import pydantic
from hpcagent_agent.coded import Coded

from hpcagent_bench.cache_files import file_sha256, sync, write_atomic
from hpcagent_bench.harness.artifacts import PACK_ERRORS
from hpcagent_bench.results import collect, data_guard, run_identity
from hpcagent_bench.results.collect import DataSource

__all__ = [
    "INDEX",
    "README",
    "STAGING",
    "SUMS",
    "IndexRow",
    "Kind",
    "Manifest",
    "Source",
    "bundle",
    "load",
    "main",
    "read_index",
]

#: One line per bundled source (:class:`IndexRow`).
INDEX = "INDEX.tsv"
#: ``sha256sum -c`` file of every tar in the bundle.
SUMS = "SHA256SUMS"
README = "README.md"
#: Where a source is copied and archived before its tar moves into its phase folder.
STAGING = ".staging"
#: What fails one source and leaves the others.
FAILURES = (*PACK_ERRORS, sqlite3.Error)


class Kind(Coded):
    """What a source is; its spelling is its key in the manifest."""

    RUNS = enum.auto()
    DB = enum.auto()
    TAR = enum.auto()


@dataclasses.dataclass(frozen=True, slots=True)
class Source:
    """One manifest entry."""

    phase: str
    name: str
    kind: Kind
    path: pathlib.Path
    remove: bool
    copy: bool
    note: str

    @property
    def tar_name(self) -> str:
        """The tar's file name in its phase folder: an existing archive keeps its suffix."""
        if self.kind is not Kind.TAR:
            return f"{self.name}.tar.zst"
        suffix = "".join(self.path.suffixes[-2:]) if self.path.name.endswith((".tar.zst", ".tar.xz", ".tar.gz")) else ""
        return self.name + (suffix or self.path.suffix)

    @property
    def rel(self) -> str:
        """The tar's path in the bundle."""
        return f"{self.phase}/{self.tar_name}"


@dataclasses.dataclass(frozen=True, slots=True)
class Manifest:
    """A parsed manifest."""

    title: str
    description: str
    sources: tuple[Source, ...]


class SourceEntry(pydantic.BaseModel):
    """One ``[[source]]`` table of a manifest file, as written."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid", strict=True)

    phase: str
    name: str
    runs: str | None = None
    db: str | None = None
    tar: str | None = None
    remove: bool = False
    copy_tar: bool = pydantic.Field(default=True, alias="copy")
    note: str = ""


class ManifestFile(pydantic.BaseModel):
    """A manifest file, as written."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid", strict=True)

    title: str = ""
    description: str = ""
    source: list[SourceEntry] = []


def expand(text: str) -> pathlib.Path:
    """A manifest path with ``$VAR`` and ``~`` expanded; an unset variable is refused."""
    path = os.path.expanduser(os.path.expandvars(text))
    if "$" in path:
        raise SystemExit(f"bundle: {text}: an environment variable it names is not set")
    return pathlib.Path(path)


def load(manifest: pathlib.Path) -> Manifest:
    """Parse ``manifest``: every source names exactly one of ``runs``, ``db``, ``tar``; names are unique per phase."""
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    try:
        parsed = ManifestFile.model_validate(data)
    except pydantic.ValidationError as exc:
        raise SystemExit(f"bundle: {manifest}: {exc}") from None
    sources: list[Source] = []
    for entry in parsed.source:
        paths = {Kind.RUNS: entry.runs, Kind.DB: entry.db, Kind.TAR: entry.tar}
        named = [(kind, path) for kind, path in paths.items() if path is not None]
        if len(named) != 1:
            raise SystemExit(f"bundle: {manifest}: source {entry.name} needs exactly one of {', '.join(Kind.texts())}")
        ((kind, path),) = named
        if entry.remove and kind is Kind.TAR:
            raise SystemExit(f"bundle: {manifest}: source {entry.name}: an existing tar is never removed")
        if not entry.copy_tar and kind is not Kind.TAR:
            raise SystemExit(f"bundle: {manifest}: source {entry.name}: only an existing tar stays in place")
        sources.append(Source(entry.phase, entry.name, kind, expand(path), entry.remove, entry.copy_tar, entry.note))
    seen: set[str] = set()
    for source in sources:
        if source.rel in seen:
            raise SystemExit(f"bundle: {manifest}: {source.rel} is named twice")
        seen.add(source.rel)
    return Manifest(parsed.title or manifest.stem, parsed.description, tuple(sources))


class IndexRow(pydantic.BaseModel):
    """One line of :data:`INDEX`, its columns in this order."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    phase: str
    name: str
    kind: Kind
    source: str
    #: The tar's path in the bundle (:attr:`Source.rel`).
    tar: str
    bytes: int
    sha256: str
    #: Where the tar is: its path in the bundle, or the absolute path of an earlier tar indexed in place.
    location: str


def read_index(out: pathlib.Path) -> dict[str, IndexRow]:
    """``INDEX.tsv`` by tar path."""
    path = out / INDEX
    if not path.is_file():
        return {}
    header, *lines = (line.split("\t") for line in path.read_text().splitlines() if line)
    rows = [IndexRow.model_validate(dict(zip(header, line, strict=True))) for line in lines]
    return {row.tar: row for row in rows}


def write_index(out: pathlib.Path, rows: dict[str, IndexRow]) -> None:
    """``INDEX.tsv`` and ``SHA256SUMS`` of the bundled tars, in path order."""
    ordered = [rows[rel] for rel in sorted(rows)]
    lines = ["\t".join(IndexRow.model_fields)]
    lines += ["\t".join(map(str, row.model_dump(mode="json").values())) for row in ordered]
    write_atomic(out / INDEX, "".join(f"{line}\n" for line in lines).encode())
    write_atomic(out / SUMS, "".join(f"{row.sha256}  {row.location}\n" for row in ordered).encode())


def collect_source(source: Source, staging: pathlib.Path, threads: int) -> pathlib.Path:
    """Copy and archive a ``runs`` or ``db`` source under ``staging``; the verified tar. The copy stays beside it."""
    copy_dir = staging / source.name
    if copy_dir.exists():  # a copy left by an interrupted bundle: start it again
        shutil.rmtree(copy_dir)
    kind = DataSource.RUNS if source.kind is Kind.RUNS else DataSource.DB
    collect.copy([collect.Root(kind=kind, path=source.path)], copy_dir, threads=threads)
    if problems := collect.verify(copy_dir, threads=threads):
        raise SystemExit("\n".join(problems))
    return collect.archive(copy_dir)


def finish(source: Source, row: IndexRow, out: pathlib.Path, threads: int) -> None:
    """Once the tar of a collected ``source`` is in the index: remove its root when ``remove`` asks for it, with the tar
    and the index on disk before that, then the copy the tar was made from."""
    copy_dir = out / STAGING / source.name
    try:
        if source.remove:
            tar = out / row.location
            for path in (tar, tar.parent, out / INDEX, out):
                sync(path)
            collect.remove_sources(copy_dir, threads=threads)
    finally:
        shutil.rmtree(copy_dir)  # the tar holds it whole (archive_problems)


def copy_tar(source: Source, staging: pathlib.Path) -> pathlib.Path:
    """An existing archive under ``staging``: a hard link on the same file system (no second copy of a large tar),
    else a copy compared byte for byte."""
    target = staging / source.tar_name
    target.unlink(missing_ok=True)
    try:
        os.link(source.path, target)
    except OSError:
        shutil.copyfile(source.path, target)
        if file_sha256(target) != file_sha256(source.path):
            target.unlink()
            raise SystemExit(f"{source.path}: the copy does not read back equal") from None
    return target


def bundle_one(source: Source, out: pathlib.Path, threads: int) -> IndexRow:
    """Bundle ``source`` into ``out/<phase>/`` (an earlier tar with ``copy = false`` stays where it is); its index
    row."""
    if not source.path.exists():
        raise SystemExit(f"{source.path} does not exist")
    if source.kind is Kind.TAR and not source.copy:
        final, location = source.path.resolve(), str(source.path.resolve())
    else:
        staging = out / STAGING
        staging.mkdir(parents=True, exist_ok=True)
        staged = copy_tar(source, staging) if source.kind is Kind.TAR else collect_source(source, staging, threads)
        final, location = out / source.rel, source.rel
        final.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(final)
        if source.kind is not Kind.TAR:
            run_identity.index_archive(final)  # its runs stay findable by uid (runs locate)
    return IndexRow(
        phase=source.phase,
        name=source.name,
        kind=source.kind,
        source=str(source.path),
        tar=source.rel,
        bytes=final.stat().st_size,
        sha256=file_sha256(final),
        location=location,
    )


def readme(manifest: Manifest, rows: dict[str, IndexRow]) -> str:
    """The bundle's README: what each phase folder holds and how to use a tar."""
    lines = [f"# {manifest.title}", ""]
    if manifest.description:
        lines += [manifest.description, ""]
    lines += [
        "One tar per source, listed in `INDEX.tsv` (phase, name, kind, source, tar, bytes, sha256, location); check",
        "them with `sha256sum -c SHA256SUMS`. A `runs` or `db` tar is a `hpcagent-bench collect` copy: every results",
        "and judge DB, every graded submission and library, and each episode's transcript extract (reasoning, text,",
        "every tool call; tool results as id, length and sha256), and a packed episode's whole archive",
        "(`hpcagent-bench runs unpack` restores its logs and workspace). Use one with",
        "",
        "```bash",
        "tar -I zstd -xf <phase>/<name>.tar.zst && hpcagent-bench collect verify <name> && . <name>/env.sh",
        "```",
        "",
    ]
    for phase in sorted({source.phase for source in manifest.sources}):
        lines += [f"## {phase}", "", "| tar | kind | GB | note |", "|---|---|---|---|"]
        for source in (s for s in manifest.sources if s.phase == phase):
            row = rows.get(source.rel)
            size = f"{row.bytes / 1e9:.2f}" if row else "not yet"
            where = "" if source.copy else f" (in place: `{source.path}`)"
            lines.append(f"| `{source.tar_name}` | {source.kind.text} | {size} | {source.note}{where} |")
        lines.append("")
    return "\n".join(lines)


def bundle(manifest: Manifest, out: pathlib.Path, *, only: Iterable[str] = (), threads: int = 8) -> list[str]:
    """Bundle every source of ``manifest`` not yet in ``out`` (only those named in ``only``, when given); the
    failures, one line each. ``INDEX.tsv``, ``SHA256SUMS`` and ``README.md`` are rewritten after each source."""
    out.mkdir(parents=True, exist_ok=True)
    rows = read_index(out)
    wanted = set(only)
    failures: list[str] = []
    for source in manifest.sources:
        if wanted and source.name not in wanted:
            continue
        if source.rel in rows and (out / rows[source.rel].location).is_file():
            if source.remove and data_guard.present(source.path):
                failures.append(
                    f"{source.rel}: bundled before, and {source.path} is still there: delete its line from {INDEX} to "
                    "bundle it as it is now and remove it"
                )
                continue
            print(f"bundle: {source.rel} already bundled")
            continue
        print(f"bundle: {source.rel} <- {source.path}", flush=True)
        try:
            rows[source.rel] = bundle_one(source, out, threads)
            write_index(out, rows)
            if source.kind is not Kind.TAR:
                finish(source, rows[source.rel], out, threads)
        except FAILURES as failed:
            failures.append(f"{source.rel}: {failed}")
            print(f"bundle: {source.rel} FAILED: {failed}", file=sys.stderr, flush=True)
            continue
        (out / README).write_text(readme(manifest, rows))
    (out / README).write_text(readme(manifest, rows))
    with_staging = out / STAGING
    if with_staging.is_dir() and not any(with_staging.iterdir()):
        with_staging.rmdir()
    return failures


def main(args: argparse.Namespace) -> int:
    """Run ``collect bundle``."""
    failures = bundle(load(args.manifest), args.out, only=args.only, threads=args.threads)
    for line in failures:
        print(line, file=sys.stderr)
    return 1 if failures else 0
