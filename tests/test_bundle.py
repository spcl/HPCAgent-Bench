# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench collect bundle``: a manifest's run roots, DB roots and earlier tars become one folder of verified
tars with an index, checksums and a README; a root is removed only when asked and only after its tar verifies; a
packed run is packed again after its copy; a bundle resumes where it stopped."""

import hashlib
import pathlib

import pytest

from hpcagent_bench.harness import artifacts
from hpcagent_bench.results import bundle
from tests import test_artifacts


def write_manifest(path: pathlib.Path, entries: str) -> pathlib.Path:
    path.write_text(f'title = "Test paper"\ndescription = "Every run of the test paper."\n{entries}')
    return path


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_rows(out: pathlib.Path) -> dict[str, list[str]]:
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
    """A packed run is unpacked for the copy and left as packed as it was: the run keeps only what ``runs pack
    --remove-loose`` keeps, and the tar holds the episode's extract."""
    run = test_artifacts.run_dir(tmp_path / "runs", "900")
    artifacts.pack_run(run, remove_loose=True)
    packed = test_artifacts.tree(run)
    manifest = bundle.load(
        write_manifest(tmp_path / "m.toml", f'[[source]]\nphase = "p"\nname = "r"\nruns = "{tmp_path}/runs"\n')
    )
    out = tmp_path / "bundle"
    assert bundle.bundle(manifest, out) == []
    assert test_artifacts.tree(run) == packed
    with artifacts.zst_tar(out / "p" / "r.tar.zst", "r") as tar:
        names = tar.getnames()
    assert any(name.endswith(f"{test_artifacts.WORKER}/transcript.extract.jsonl.zst") for name in names)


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
    """``remove`` on a packed run: the root goes once its tar verifies; the tar holds the episode's extract."""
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
    with artifacts.zst_tar(out / "p" / "r.tar.zst", "r") as tar:
        assert any(name.endswith("transcript.extract.jsonl.zst") for name in tar.getnames())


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
    assert row[4:] == ["paper/runs.tar.zst", "256", sha(earlier), str(earlier)]
    assert (out / bundle.SUMS).read_text() == f"{sha(earlier)}  {earlier}\n"
    assert "(in place: " in (out / bundle.README).read_text()
