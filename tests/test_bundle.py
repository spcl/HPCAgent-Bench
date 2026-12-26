# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench collect bundle``: a manifest's run roots, DB roots and earlier tars become one folder of verified
tars with an index, checksums and a README; a root is removed only when asked and only after its tar verifies; a
packed run stays packed; a bundle resumes where it stopped."""

import hashlib
import pathlib

import pytest

from hpcagent_bench.harness import artifacts
from hpcagent_bench.results import bundle, collect, transcripts
from tests import test_artifacts

#: The transcript files of the packed episode, in its worker directory.
LOGS = {name.removeprefix(f"{test_artifacts.WORKER}/") for name in test_artifacts.LOGS}


def restored(tar_file: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    """The folder ``tar_file`` is unpacked into."""
    with artifacts.zst_tar(tar_file, "r") as tar:
        tar.extractall(tmp_path / "restored", filter="data")
    return tmp_path / "restored"


def write_manifest(path: pathlib.Path, entries: str) -> pathlib.Path:
    path.write_text(f'title = "Test paper"\ndescription = "Every run of the test paper."\n{entries}')
    return path


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_rows(out: pathlib.Path) -> dict[str, bundle.IndexRow]:
    return bundle.read_index(out)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ('[[source]]\nphase = "p"\nname = "a"\nruns = "/x"\ntar = "/y"\n', "one of runs, db, tar"),
        ('[[source]]\nphase = "p"\nruns = "/x"\n', r"source\.0\.name"),
        ('[[source]]\nphase = "p"\nname = "a"\nruns = "/x"\nremove = "false"\n', r"source\.0\.remove"),
        ('[[source]]\nphase = "p"\nname = "a"\nruns = "/x"\nremoved = false\n', r"source\.0\.removed"),
        ('[[source]]\nphase = "p"\nname = "a"\ntar = "/y.tar"\nremove = true\n', "never removed"),
        ('[[source]]\nphase = "p"\nname = "a"\nruns = "/x"\ncopy = false\n', "stays in place"),
        ('[[source]]\nphase = "p"\nname = "a"\nruns = "/x"\n[[source]]\nphase = "p"\nname = "a"\ndb = "/y"\n', "twice"),
        ('[[source]]\nphase = "p"\nname = "a"\nruns = "$HB_TEST_UNSET_ROOT/x"\n', "not set"),
    ],
)
def test_a_manifest_names_each_source_once_by_exactly_one_kind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, entry: str, message: str
) -> None:
    """A source with two kinds or no name, a removed earlier tar, a tar named twice and an unset variable are refused.
    So are a ``remove`` that is no boolean ("false" would delete the runs) and a misspelled key."""
    monkeypatch.delenv("HB_TEST_UNSET_ROOT", raising=False)
    with pytest.raises(SystemExit, match=message):
        bundle.load(write_manifest(tmp_path / "m.toml", entry))


def test_a_packed_run_is_collected_and_left_packed(tmp_path: pathlib.Path) -> None:
    """Collecting a packed run leaves it as packed as it was: the run keeps only what ``runs pack --remove-loose`` keeps,
    and the tar holds the episode's extract where a loose episode has it, read from its log and its session."""
    run = test_artifacts.run_dir(tmp_path / "runs", "900")
    artifacts.pack_run(run, remove_loose=True)
    packed = test_artifacts.tree(run)
    manifest = bundle.load(
        write_manifest(tmp_path / "m.toml", f'[[source]]\nphase = "p"\nname = "r"\nruns = "{tmp_path}/runs"\n')
    )
    out = tmp_path / "bundle"
    assert bundle.bundle(manifest, out) == []
    assert test_artifacts.tree(run) == packed
    copied = restored(out / "p" / "r.tar.zst", tmp_path) / "r/runs/runs/900"
    assert set(transcripts.sources_read(copied / test_artifacts.WORKER / transcripts.EXTRACT_NAME)) == LOGS


def test_an_earlier_tar_is_linked_and_a_missing_source_fails_alone(tmp_path: pathlib.Path) -> None:
    """An earlier archive keeps its suffix and its bytes; a source that does not exist is named in the failures and
    stops no other."""
    earlier = tmp_path / "old-runs.tar.zst"
    earlier.write_bytes(b"\x28\xb5\x2f\xfd" + bytes(range(200)))
    manifest = bundle.load(
        write_manifest(
            tmp_path / "m.toml",
            f'[[source]]\nphase = "paper"\nname = "gone"\ntar = "{tmp_path}/gone.tar"\n'
            f'[[source]]\nphase = "paper"\nname = "old"\ntar = "{earlier}"\n',
        )
    )
    out = tmp_path / "bundle"
    (failure,) = bundle.bundle(manifest, out)
    assert failure.startswith("paper/gone.tar: ")
    assert sha(out / "paper" / "old.tar.zst") == sha(earlier)
    assert set(index_rows(out)) == {"paper/old.tar.zst"}
    assert (out / "paper" / "old.tar.zst").stat().st_ino == earlier.stat().st_ino, "a hard link, not a second copy"
    assert "| `gone.tar` | tar | not yet |" in (out / bundle.README).read_text()


def test_a_packed_run_bundled_with_remove_is_removed_after_its_tar_verifies(tmp_path: pathlib.Path) -> None:
    """``remove`` on a packed run: the root goes once its tar verifies. The tar was left with an empty extract and no
    episode archive, so the logs were lost. It gives back every byte of the episode."""
    run = test_artifacts.run_dir(tmp_path / "runs", "900")
    artifacts.pack_run(run, remove_loose=True)
    manifest = bundle.load(
        write_manifest(
            tmp_path / "m.toml", f'[[source]]\nphase = "p"\nname = "r"\nruns = "{tmp_path}/runs"\nremove = true\n'
        )
    )
    out = tmp_path / "bundle"
    assert bundle.bundle(manifest, out) == []
    assert not (tmp_path / "runs").exists()
    copied = restored(out / "p" / "r.tar.zst", tmp_path) / "r/runs/runs/900"
    assert set(transcripts.sources_read(copied / test_artifacts.WORKER / transcripts.EXTRACT_NAME)) == LOGS
    whole = tmp_path / "episode"
    artifacts.unpack_episode(copied / test_artifacts.EPISODE_DIR, whole)
    assert test_artifacts.tree(whole) == test_artifacts.digests(test_artifacts.LOOSE | test_artifacts.ARCHIVED)


def test_a_packed_run_with_a_damaged_archive_is_neither_bundled_nor_removed(tmp_path: pathlib.Path) -> None:
    """An episode archive that is not what its index states fails its source by name, and ``remove`` leaves the root."""
    run = test_artifacts.run_dir(tmp_path / "runs", "900")
    (directory,) = artifacts.pack_run(run, remove_loose=True)
    (directory / artifacts.LOGS).write_bytes(b"damaged")
    before = test_artifacts.tree(run)
    manifest = bundle.load(
        write_manifest(
            tmp_path / "m.toml", f'[[source]]\nphase = "p"\nname = "r"\nruns = "{tmp_path}/runs"\nremove = true\n'
        )
    )
    (failure,) = bundle.bundle(manifest, tmp_path / "bundle")
    assert f"{directory / artifacts.LOGS} sha256 differs from the index" in failure
    assert test_artifacts.tree(run) == before


def test_an_earlier_tar_with_copy_false_is_indexed_where_it_is(tmp_path: pathlib.Path) -> None:
    """``copy = false``: the tar stays where it is; INDEX and SHA256SUMS name its absolute path and sha256."""
    earlier = tmp_path / "store" / "paper-runs.tar.zst"
    earlier.parent.mkdir()
    earlier.write_bytes(bytes(range(256)))
    manifest = bundle.load(
        write_manifest(
            tmp_path / "m.toml", f'[[source]]\nphase = "paper"\nname = "runs"\ntar = "{earlier}"\ncopy = false\n'
        )
    )
    out = tmp_path / "bundle"
    assert bundle.bundle(manifest, out) == []
    assert not (out / "paper").exists()
    (row,) = index_rows(out).values()
    assert (row.tar, row.bytes, row.sha256, row.location) == ("paper/runs.tar.zst", 256, sha(earlier), str(earlier))
    assert (out / bundle.SUMS).read_text() == f"{sha(earlier)}  {earlier}\n"
    assert "(in place: " in (out / bundle.README).read_text()


def removing(tmp_path: pathlib.Path, *names: str) -> bundle.Manifest:
    """The manifest of the run roots ``names`` under ``tmp_path``, each to be removed."""
    entry = '[[source]]\nphase = "p"\nname = "{0}"\nruns = "{1}/{0}"\nremove = true\n'
    text = "".join(entry.format(name, tmp_path) for name in names)
    return bundle.load(write_manifest(tmp_path / "m.toml", text))


def test_a_root_is_removed_only_when_its_tar_is_placed_and_indexed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """# Reproducer: the root went first, and a bundle killed after it left the only copy in ``.staging``, in no index.
    A root that stays is named by the next bundle, whose tar may be older than it."""
    run = test_artifacts.run_dir(tmp_path / "r", "900")
    artifacts.pack_run(run, remove_loose=True)
    out = tmp_path / "bundle"

    def killed(copy: pathlib.Path, *, threads: int) -> None:
        (row,) = index_rows(out).values()
        assert sha(out / row.location) == row.sha256
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(collect, "remove_sources", killed)
        bundle.bundle(removing(tmp_path, "r"), out)
    assert run.is_dir()
    (failure,) = bundle.bundle(removing(tmp_path, "r"), out)
    assert "bundled before" in failure and run.is_dir()
    (out / bundle.INDEX).unlink()
    assert bundle.bundle(removing(tmp_path, "r"), out) == []
    assert not run.exists() and not (out / bundle.STAGING).exists()


def test_a_source_with_a_malformed_file_stops_no_other(tmp_path: pathlib.Path) -> None:
    """# Reproducer: a truncated ``tokens.json`` ended the bundle with a ValidationError."""
    bad = test_artifacts.run_dir(tmp_path / "bad", "900")
    (bad / test_artifacts.WORKER / "tokens.json").write_text("{")
    artifacts.pack_run(test_artifacts.run_dir(tmp_path / "good", "901"))
    (failure,) = bundle.bundle(removing(tmp_path, "bad", "good"), tmp_path / "bundle")
    assert failure.startswith("p/bad.tar.zst: ")
    assert set(index_rows(tmp_path / "bundle")) == {"p/good.tar.zst"}
    assert bad.is_dir() and not (tmp_path / "good").exists()
