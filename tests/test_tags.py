# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""hpcagent_bench.tags: a study tag is the file ``tags/<tag>.yaml`` listing its kernel names.

Every test points ``tags.TAGS_DIRS`` at its own temp folder and clears ``tags.index``'s cache, so
none of them read or write the real tag folder and none race a concurrently running test.
"""

import pathlib
from collections.abc import Iterator

import pytest

from hpcagent_bench import tags
from hpcagent_bench.spec import KERNELS, BenchSpec


@pytest.fixture(autouse=True)
def temp_tags(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """An empty tag folder for this test; the index cache is cleared before and after it."""
    monkeypatch.setattr(tags, "TAGS_DIRS", (tmp_path,))
    tags.index.cache_clear()
    yield tmp_path
    tags.index.cache_clear()


def write_tag(folder: pathlib.Path, name: str, text: str) -> None:
    (folder / f"{name}.yaml").write_text(text)
    tags.index.cache_clear()


def names_of(keys: list[str]) -> set[str]:
    return {key.rsplit("/", 1)[-1] for key in keys}


def test_a_tag_file_resolves_to_the_path_keys_of_its_kernel_names(temp_tags: pathlib.Path) -> None:
    write_tag(temp_tags, "mytag", "# a tag\n- kmp  # a note\n\n- dfa\n")
    keys = tags.resolve("mytag")
    assert keys == sorted(keys)
    assert names_of(keys) == {"kmp", "dfa"}
    assert all(KERNELS.path_key(key) == key for key in keys)


@pytest.mark.parametrize(
    ("text", "fragments"),
    [
        pytest.param(
            "- kmp\n- argmax_valu\n- dfaa\n",
            ["mytag.yaml", "'argmax_valu'", "argmax_value", "'dfaa'", "dfa"],
            id="every-miss",
        ),
        # A track is not a kernel name: the track once stood for all of its kernels.
        pytest.param(
            "- kmp\n- scientific_computing\n",
            ["unknown kernel name 'scientific_computing'"],
            id="a-track-is-no-kernel-name",
        ),
    ],
)
def test_an_unknown_kernel_name_lists_every_miss_with_close_matches(
    temp_tags: pathlib.Path, text: str, fragments: list[str]
) -> None:
    write_tag(temp_tags, "mytag", text)
    with pytest.raises(KeyError) as exc:
        tags.resolve("mytag")
    message = exc.value.args[0]
    for fragment in fragments:
        assert fragment in message


@pytest.mark.parametrize(
    ("name", "text", "error", "match"),
    [
        pytest.param("mytag", "[]\n", ValueError, "names no kernels", id="a-file-naming-no-kernels"),
        pytest.param("mytag", "kmp\n", ValueError, "mytag.yaml", id="a-file-that-is-no-list"),
        pytest.param(
            "mytag",
            "- 3\n- [kmp]\n",
            ValueError,
            r"mytag.yaml:\n  0: Input should be a valid string",
            id="a-file-naming-the-field",
        ),
        pytest.param("no-such-tag", None, KeyError, "no-such-tag", id="a-tag-without-a-file"),
    ],
)
def test_a_file_naming_no_kernels_is_refused(
    temp_tags: pathlib.Path, name: str, text: str | None, error: type[Exception], match: str
) -> None:
    if text is not None:
        write_tag(temp_tags, name, text)
    with pytest.raises(error, match=match):
        tags.resolve(name)


def test_the_index_maps_each_kernel_to_every_tag_listing_it(temp_tags: pathlib.Path) -> None:
    write_tag(temp_tags, "b", "- kmp\n")
    write_tag(temp_tags, "a", "- kmp\n- dfa\n")
    assert tags.names() == ["a", "b"]
    assert tags.tags_of("kmp") == ("a", "b")
    assert tags.tags_of("dfa") == ("a",)
    assert tags.tags_of("heat_3d") == ()


def test_a_spec_s_study_tags_are_the_tag_files_listing_it(temp_tags: pathlib.Path) -> None:
    write_tag(temp_tags, "mytag", "- kmp\n")
    assert BenchSpec.load("kmp").study_tags == ("mytag",)
    assert BenchSpec.load("dfa").study_tags == ()


def test_the_at_tag_filter_reads_the_tag_file_and_narrows_to_the_base(temp_tags: pathlib.Path) -> None:
    write_tag(temp_tags, "mytag", "- kmp\n- dfa\n- fuse_diamond\n")
    assert KERNELS.select("all@mytag") == ["dfa", "fuse_diamond", "kmp"]
    assert KERNELS.select("scientific_computing@mytag") == ["dfa", "kmp"]
    with pytest.raises(KeyError, match="carries the tag"):
        KERNELS.select_keys("all@no-such-tag")


def test_tag_falls_back_to_a_track_and_refuses_anything_else(temp_tags: pathlib.Path) -> None:
    assert tags.kernels_of("llr") == tuple(tags.track_kernels("loop_level_reasoning"))
    with pytest.raises(KeyError, match="matched no kernels"):
        tags.kernels_of("no-such-tag")


def test_a_track_names_its_kernels_not_its_category_folders() -> None:
    """scientific_computing nests kernels under category folders; the track once listed the folders
    (dense_linear_algebra, ...) as its kernels, and every track-wide sweep skipped all 170 kernels."""
    kernels = set(tags.kernels_of("scientific_computing"))
    assert {"householder_qr", "lanczos_reorth", "mixed_precision_ir"} <= kernels
    assert not kernels & {"dense_linear_algebra", "sparse_linear_algebra", "structured_grids"}


def test_version_is_stable_for_the_same_file_and_changes_when_it_moves(temp_tags: pathlib.Path) -> None:
    write_tag(temp_tags, "mytag", "- kmp\n- dfa\n")
    first = tags.version("mytag")
    write_tag(temp_tags, "mytag", "- dfa\n- kmp\n# reordered, same set\n")
    assert tags.version("mytag") == first
    write_tag(temp_tags, "mytag", "- kmp\n- dfa\n- heat_3d\n")
    assert tags.version("mytag") != first


def test_save_writes_a_readable_tag_file_and_refuses_an_existing_name(
    monkeypatch: pytest.MonkeyPatch, temp_tags: pathlib.Path
) -> None:
    keys = tags.kernel_keys(["kmp", "dfa"], "test")
    tags.save("frozen", keys, "a note")
    assert tags.resolve("frozen") == keys
    assert tags.tags_of("kmp") == ("frozen",)
    with pytest.raises(ValueError, match="already exists"):
        tags.save("frozen", keys, "again")


@pytest.mark.parametrize(
    ("argv", "code", "stream", "expected"),
    [
        pytest.param(["resolve", "mytag"], 0, "out", "dfa,kmp", id="a-tag"),
        pytest.param(["resolve", "no-such-tag"], 2, "err", "no-such-tag", id="an-unknown-tag"),
        pytest.param(["resolve", "--kernels", "kmp,dfa"], 0, "out", "dfa,kmp", id="kernel-names-directly"),
        pytest.param(["resolve", "--kernels-file", "{listing}"], 0, "out", "argmax_value,kmp", id="a-kernels-file"),
        pytest.param(
            ["resolve", "--kernels", "kmp,argmax_valu"],
            2,
            "err",
            "did you mean: argmax_value",
            id="an-unknown-kernel-name",
        ),
        pytest.param(
            ["resolve", "llr-focus40", "--kernels", "kmp"], 2, "err", "exactly one of", id="an-ambiguous-selection"
        ),
    ],
)
def test_cli_resolve_prints_sorted_names_and_refuses_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
    temp_tags: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    code: int,
    stream: str,
    expected: str,
) -> None:
    write_tag(temp_tags, "mytag", "- kmp\n- dfa\n")
    listing = temp_tags / "mine.list"
    listing.write_text("# my subset\nkmp  # a note\nloop_level_reasoning/argmax_value/argmax_value\n")
    monkeypatch.setattr("sys.argv", ["tags.py", *(arg.format(listing=listing) for arg in argv)])
    assert tags.main() == code
    captured = capsys.readouterr()
    if stream == "out":
        assert captured.out.strip() == expected
    else:
        assert expected in captured.err
