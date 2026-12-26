# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading the episode archives of a packed run directory: where each lies and the log a tar of it holds.
:mod:`hpcagent_bench.harness.artifacts` writes them. This module imports none of it, so the merge
(:mod:`hpcagent_bench.harness.episodes`) reads a packed log too."""

import io
import pathlib
import tarfile

import pydantic
from hpcagent_agent.records import ArchiveWorker, parse_log

from hpcagent_bench import run_layout
from hpcagent_bench.harness.record_identity import setup_of
from hpcagent_bench.support.zst import ZstdError, zst_tar

__all__ = [
    "EPISODE_JSON",
    "LOGS",
    "WORKER",
    "IndexEntry",
    "archived_log",
    "archived_workers",
    "episode_archive",
    "index",
]

EPISODE_JSON = "episode.json"
LOGS = "logs.tar.zst"
WORKER = "worker.tar.zst"


class IndexEntry(pydantic.BaseModel):
    """One line of ``episodes/index.jsonl``: an episode archive, its end and the sha256 of each member."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    label: str
    setup: str
    version: int = pydantic.Field(validation_alias="schema", serialization_alias="schema")
    path: str
    result: str | None
    bytes: int
    members: dict[str, str]


def index(run_dir: pathlib.Path) -> dict[str, IndexEntry]:
    """``episodes/index.jsonl`` by label, a later line winning (:func:`hpcagent_agent.records.parse_log`)."""
    path = run_dir / run_layout.EPISODES_DIRNAME / run_layout.EPISODES_INDEX
    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    return {entry.label: entry for entry in parse_log(lines, IndexEntry)}


def episode_archive(run_dir: pathlib.Path, label: str) -> pathlib.Path | None:
    """The archive folder of episode ``label`` of ``run_dir``. None for an episode never packed. Exits when the index
    lists one that is gone."""
    folder = run_dir / run_layout.EPISODES_DIRNAME / setup_of(label) / label
    if (folder / EPISODE_JSON).is_file():
        return folder
    if label in index(run_dir):
        raise SystemExit(f"episode archive {folder} is indexed and holds no {EPISODE_JSON}")
    return None


def archived_workers(run_dir: pathlib.Path) -> dict[pathlib.PurePosixPath, pathlib.Path]:
    """The archive folder of each packed episode of ``run_dir``, by its run-relative worker directory."""
    folders = [run_dir / entry.path for entry in index(run_dir).values()]
    return {
        pathlib.PurePosixPath(ArchiveWorker.model_validate_json((folder / EPISODE_JSON).read_bytes()).worker): folder
        for folder in folders
    }


def archived_log(directory: pathlib.Path, name: str) -> list[str] | None:
    """The lines of the worker's transcript file ``name`` in the archive ``directory``, from :data:`LOGS` or, for a
    harness with no transcript extractor, :data:`WORKER`. None when the episode left no such file. Exits naming the
    episode when the archive does not read."""
    try:
        episode = ArchiveWorker.model_validate_json((directory / EPISODE_JSON).read_bytes())
        holder = LOGS if LOGS in episode.files else WORKER
        if holder not in episode.files:
            return None
        with zst_tar(directory / holder, "r") as tar:
            for member in tar:
                if member.name == f"{episode.worker}/{name}" and (data := tar.extractfile(member)) is not None:
                    return io.TextIOWrapper(io.BytesIO(data.read()), encoding="utf-8", errors="replace").readlines()
    except (OSError, EOFError, ValueError, tarfile.TarError, ZstdError) as failed:
        raise SystemExit(f"{name} of packed episode {directory.name} is unreadable: {failed}") from failed
    return None
