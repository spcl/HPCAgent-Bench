# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Assemble a paper's data into one folder: one verified tar per source, an index, checksums and a README.

    hpcagent-bench collect bundle paper.toml --out $SCRATCH/paper-data

The manifest names each source once, with the folder (``phase``) and the tar name (``name``) it gets:

    title = "ICLR 2027: HPCAgent-Bench"
    [[source]]
    phase = "camera-ready"
    name = "cr-llr80-20261209"
    runs = "$SCRATCH/hpcagent-bench-runs/cr-llr80-20261209"   # a run root, loose or packed
    remove = true                                              # then removed once its tar verifies
    note = "LLR80, Kimi-K3.1 + GLM-5.3"

A ``runs`` source is collected by :func:`collect.copy` (DBs, submissions, every episode's transcript extract: reasoning
and tool calls), its packed episodes unpacked first, and archived by :func:`collect.archive`; with ``remove`` its root
goes through :func:`collect.remove_sources` (the one removal of run data), without it the files unpacked for the copy
are removed again (the episode archives hold them). A ``db`` source is a directory of SQLite DBs, collected the same
way. A ``tar`` source, an archive made earlier, is hard-linked (same file system) or copied and compared byte for
byte; with ``copy = false`` it stays where it is (a tar on the project store) and is only checksummed and indexed. A
source already in ``INDEX.tsv`` with its tar present is skipped, so a bundle is filled one source at a time and
resumed after a failure. Every source that fails is named at the
end; the others are bundled.
"""

import argparse
import contextlib
import dataclasses
import os
import pathlib
import shutil
import sys
import tomllib
from collections.abc import Iterable, Iterator, Sequence

import pydantic

from hpcagent_bench import run_layout
from hpcagent_bench.cache_files import file_sha256
from hpcagent_bench.harness import artifacts
from hpcagent_bench.results import collect, data_guard, run_identity
from hpcagent_bench.results.collect import DataSource

__all__ = ["INDEX", "KINDS", "README", "STAGING", "SUMS", "Manifest", "Source", "bundle", "load", "main", "read_index"]

#: One line per bundled source: phase, name, kind, source path, tar (relative to the bundle), bytes, sha256, and where
#: the tar is: its path in the bundle, or the absolute path of an earlier tar indexed in place (``copy = false``).
INDEX = "INDEX.tsv"
#: ``sha256sum -c`` file of every tar in the bundle.
SUMS = "SHA256SUMS"
README = "README.md"
#: Where a source is copied and archived before its tar moves into its phase folder.
STAGING = ".staging"
KINDS = ("runs", "db", "tar")


@dataclasses.dataclass(frozen=True, slots=True)
class Source:
    """One manifest entry."""

    phase: str
    name: str
    kind: str
    path: pathlib.Path
    remove: bool
    copy: bool
    note: str

    @property
    def tar_name(self) -> str:
        """The tar's file name in its phase folder: an existing archive keeps its suffix."""
        if self.kind != "tar":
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
        paths = {"runs": entry.runs, "db": entry.db, "tar": entry.tar}
        named = [(kind, path) for kind, path in paths.items() if path is not None]
        if len(named) != 1:
            raise SystemExit(f"bundle: {manifest}: source {entry.name} needs exactly one of {', '.join(KINDS)}")
        ((kind, path),) = named
        if entry.remove and kind == "tar":
            raise SystemExit(f"bundle: {manifest}: source {entry.name}: an existing tar is never removed")
        if not entry.copy_tar and kind != "tar":
            raise SystemExit(f"bundle: {manifest}: source {entry.name}: only an existing tar stays in place")
        sources.append(Source(entry.phase, entry.name, kind, expand(path), entry.remove, entry.copy_tar, entry.note))
    seen: set[str] = set()
    for source in sources:
        if source.rel in seen:
            raise SystemExit(f"bundle: {manifest}: {source.rel} is named twice")
        seen.add(source.rel)
    return Manifest(parsed.title or manifest.stem, parsed.description, tuple(sources))


def read_index(out: pathlib.Path) -> dict[str, list[str]]:
    """``INDEX.tsv`` by tar path."""
    path = out / INDEX
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:] if line] if path.is_file() else []
    return {row[4]: row for row in rows}


def write_index(out: pathlib.Path, rows: dict[str, list[str]]) -> None:
    """``INDEX.tsv`` and ``SHA256SUMS`` of the bundled tars, in path order."""
    header = "phase\tname\tkind\tsource\ttar\tbytes\tsha256\tlocation\n"
    ordered = [rows[rel] for rel in sorted(rows)]
    (out / INDEX).write_text(header + "".join("\t".join(row) + "\n" for row in ordered))
    (out / SUMS).write_text("".join(f"{row[6]}  {row[7]}\n" for row in ordered))


def packed_jobs(root: pathlib.Path) -> list[pathlib.Path]:
    """Every job directory under ``root`` (a run root or one job) holding packed episodes."""
    return sorted(
        index.parent.parent for index in root.rglob(f"{run_layout.EPISODES_DIRNAME}/{run_layout.EPISODES_INDEX}")
    )


def entries(job: pathlib.Path) -> set[pathlib.Path]:
    """Every file, link and directory under ``job``."""
    found: set[pathlib.Path] = set()
    for top, dirs, files in os.walk(job):
        found.update(pathlib.Path(top, name) for name in (*dirs, *files))
    return found


@contextlib.contextmanager
def unpacked(jobs: Sequence[pathlib.Path]) -> Iterator[None]:
    """Unpack the packed episodes of ``jobs`` for a copy, and afterwards remove exactly what the unpack added (the
    episode archives hold it), so each job is left as packed as it was."""
    before = {job: entries(job) for job in jobs}
    try:
        for job in jobs:
            artifacts.unpack_run(job)
        yield
    finally:
        for job, kept in before.items():
            if not job.exists():  # removed with its root (remove = true)
                continue
            with data_guard.unsealed(job):
                added = sorted(entries(job) - kept, key=lambda path: len(path.parts), reverse=True)
                for path in added:  # deepest first: a directory is empty once its entries are gone
                    if path.is_dir() and not path.is_symlink():
                        path.rmdir()
                    else:
                        path.unlink()


def collect_source(source: Source, staging: pathlib.Path, threads: int) -> pathlib.Path:
    """Copy and archive a ``runs`` or ``db`` source under ``staging``; the verified tar. With ``remove`` the source
    root is removed once the tar matches the copy (:func:`collect.remove_sources`)."""
    copy_dir = staging / source.name
    if copy_dir.exists():  # a copy left by an interrupted bundle: start it again
        shutil.rmtree(copy_dir)
    kind = DataSource.RUNS if source.kind == "runs" else DataSource.DB
    with unpacked(packed_jobs(source.path) if kind is DataSource.RUNS else []):
        collect.copy([collect.Root(kind=kind, path=source.path)], copy_dir, threads=threads)
        if problems := collect.verify(copy_dir, threads=threads):
            raise SystemExit("\n".join(problems))
        target = collect.archive(copy_dir)
        if problems := collect.archive_problems(copy_dir, target):
            raise SystemExit("\n".join(problems))
        if source.remove:
            # While unpacked: the root is checked against the copy as it is now (collect.uncopied), transcripts and all.
            collect.remove_sources(copy_dir, threads=threads)
    shutil.rmtree(copy_dir)  # the tar holds it whole (archive_problems)
    return target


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


def bundle_one(source: Source, out: pathlib.Path, threads: int) -> list[str]:
    """Bundle ``source`` into ``out/<phase>/`` (an earlier tar with ``copy = false`` stays where it is); its index
    row."""
    if not source.path.exists():
        raise SystemExit(f"{source.path} does not exist")
    if source.kind == "tar" and not source.copy:
        final, location = source.path.resolve(), str(source.path.resolve())
    else:
        staging = out / STAGING
        staging.mkdir(parents=True, exist_ok=True)
        staged = copy_tar(source, staging) if source.kind == "tar" else collect_source(source, staging, threads)
        final, location = out / source.rel, source.rel
        final.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(final)
        if source.kind != "tar":
            run_identity.index_archive(final)  # its runs stay findable by uid (runs locate)
    return [
        source.phase,
        source.name,
        source.kind,
        str(source.path),
        source.rel,
        str(final.stat().st_size),
        file_sha256(final),
        location,
    ]


def readme(manifest: Manifest, rows: dict[str, list[str]]) -> str:
    """The bundle's README: what each phase folder holds and how to use a tar."""
    lines = [f"# {manifest.title}", ""]
    if manifest.description:
        lines += [manifest.description, ""]
    lines += [
        "One tar per source, listed in `INDEX.tsv` (phase, name, kind, source, tar, bytes, sha256, location); check",
        "them with `sha256sum -c SHA256SUMS`. A `runs` or `db` tar is a `hpcagent-bench collect` copy: every results",
        "and judge DB, every graded submission and library, and each episode's transcript extract (reasoning, text,",
        "every tool call; tool results as id, length and sha256). Use one with",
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
            size = f"{int(row[5]) / 1e9:.2f}" if row else "not yet"
            where = "" if source.copy else f" (in place: `{source.path}`)"
            lines.append(f"| `{source.tar_name}` | {source.kind} | {size} | {source.note}{where} |")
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
        if source.rel in rows and (out / rows[source.rel][7]).is_file():
            print(f"bundle: {source.rel} already bundled")
            continue
        print(f"bundle: {source.rel} <- {source.path}", flush=True)
        try:
            rows[source.rel] = bundle_one(source, out, threads)
        except (SystemExit, OSError) as failed:
            failures.append(f"{source.rel}: {failed}")
            print(f"bundle: {source.rel} FAILED: {failed}", file=sys.stderr, flush=True)
            continue
        write_index(out, rows)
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
