# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/user_plugins.py: a pins file is a YAML mapping of plugin name to a release or a commit, validated
by one model, and ``bump`` rewrites it with its comment block kept."""

import pathlib
import re

import pytest
from hpcagent_agent import yaml_file

from helpers.scripts import user_plugins
from hpcagent_bench import paths

PINS = """# Pins of the study's plugins.
# A plugin without a release is pinned to a commit.
tactics:
  package: dace-tactics
  version: "0.1.2"
  folder: plugin/tactics
alloy:
  package: dace-alloy
  repository: https://example.org/dace-alloy.git
  commit: abc123
  folder: alloy/hb_plugin
"""


def write(tmp_path: pathlib.Path, text: str) -> pathlib.Path:
    path = tmp_path / "pins.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_pin_is_a_release_or_a_commit(tmp_path: pathlib.Path) -> None:
    pins = user_plugins.pins(write(tmp_path, PINS), [])
    assert (pins["tactics"].version, pins["tactics"].commit) == ("0.1.2", None)
    assert (pins["alloy"].version, pins["alloy"].commit) == (None, "abc123")
    assert list(user_plugins.pins(write(tmp_path, PINS), ["alloy"])) == ["alloy"]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("a: {package: p, folder: f}\n", "a"),
        ("a: {package: p, version: '1', commit: c, repository: r, folder: f}\n", "a"),
        ("a: {package: p, version: '1'}\n", "a.folder"),
        ("a: {package: p, version: '1', folder: f, extra: x}\n", "a.extra"),
        ("a: {package: p, version: 1.0, folder: f}\n", "a.version"),
    ],
)
def test_a_pin_that_is_no_release_or_commit_is_refused_by_file_and_field(
    tmp_path: pathlib.Path, text: str, field: str
) -> None:
    path = write(tmp_path, text)
    with pytest.raises(yaml_file.YamlFileError, match=rf"pins\.yaml:\n  {field}: "):
        user_plugins.all_pins(path)


def test_a_workspace_path_pin_is_staged_from_the_pins_file(tmp_path: pathlib.Path) -> None:
    plugin = tmp_path / "cpf-ablations"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("name: cpf-ablations\n", encoding="utf-8")
    pins = write(tmp_path, "cpf-ablations:\n  path: cpf-ablations\n")
    assert user_plugins.checkout(pins, tmp_path / "checkout", []) == str(plugin.resolve())
    assert user_plugins.all_pins(plugin) == {"cpf-ablations": user_plugins.Pin(path=".")}
    # Reproducer (never remove): a plugin folder named directly was looked for in its parent (submit.sh, run.plugins)
    assert user_plugins.checkout(plugin, tmp_path / "checkout", []) == str(plugin.resolve())


def plugin_repository(folder: pathlib.Path, *texts: str) -> list[str]:
    """A git repository at ``folder`` with one commit of ``plugin.yaml`` per text; returns the commits."""
    folder.mkdir()
    user_plugins.git("init", "-q", cwd=folder)
    commits = []
    for text in texts:
        (folder / "plugin.yaml").write_text(text, encoding="utf-8")
        user_plugins.git("add", "plugin.yaml", cwd=folder)
        user_plugins.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c", cwd=folder)
        commits.append(user_plugins.git("rev-parse", "HEAD", cwd=folder))
    return commits


def commit_pin(tmp_path: pathlib.Path, repository: pathlib.Path, commit: str) -> pathlib.Path:
    return write(tmp_path, f"p: {{repository: {repository}, commit: {commit}, folder: .}}\n")


def test_another_pin_never_changes_the_folder_a_running_job_reads(tmp_path: pathlib.Path) -> None:
    first, second = plugin_repository(tmp_path / "one", "name: old\n", "name: new\n")
    (elsewhere,) = plugin_repository(tmp_path / "two", "name: fork\n")
    dest = tmp_path / "checkout"
    old = pathlib.Path(user_plugins.checkout(commit_pin(tmp_path, tmp_path / "one", first), dest, []))
    new = pathlib.Path(user_plugins.checkout(commit_pin(tmp_path, tmp_path / "one", second), dest, []))
    fork = pathlib.Path(user_plugins.checkout(commit_pin(tmp_path, tmp_path / "two", elsewhere), dest, []))
    read = [(folder / "plugin.yaml").read_text(encoding="utf-8") for folder in (old, new, fork)]
    assert read == ["name: old\n", "name: new\n", "name: fork\n"]
    again = user_plugins.checkout(commit_pin(tmp_path, tmp_path / "one", first), dest, [])
    assert again == str(old)
    assert sorted(path.name for path in (dest / "p").iterdir()) == sorted({old.name, new.name, fork.name})


def test_a_checkout_edited_by_hand_is_refused(tmp_path: pathlib.Path) -> None:
    (commit,) = plugin_repository(tmp_path / "one", "name: old\n")
    pins = commit_pin(tmp_path, tmp_path / "one", commit)
    folder = pathlib.Path(user_plugins.checkout(pins, tmp_path / "checkout", []))
    (folder / "plugin.yaml").write_text("name: edited\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="files differ from the pinned commit"):
        user_plugins.checkout(pins, tmp_path / "checkout", [])


def test_bump_keeps_a_commit_pin(tmp_path: pathlib.Path) -> None:
    path = write(tmp_path, PINS)
    before = user_plugins.all_pins(path)["alloy"]
    user_plugins.bump(path, ["alloy"])  # asks PyPI for nothing
    assert user_plugins.all_pins(path)["alloy"] == before


def test_a_path_pin_without_a_manifest_stops_the_run(tmp_path: pathlib.Path) -> None:
    (tmp_path / "empty").mkdir()
    pins = write(tmp_path, "probe:\n  path: empty\n")
    with pytest.raises(SystemExit, match=r"empty: path pin 'probe' has no plugin.yaml"):
        user_plugins.checkout(pins, tmp_path / "checkout", [])


def test_a_path_pin_cannot_also_name_a_release(tmp_path: pathlib.Path) -> None:
    pins = write(tmp_path, "probe:\n  path: here\n  version: '1'\n")
    with pytest.raises(yaml_file.YamlFileError, match=r"probe: Value error, a workspace path pin names no version"):
        user_plugins.all_pins(pins)


def test_a_name_the_file_does_not_hold_stops_the_run(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit, match=r"no plugin \['nope'\]"):
        user_plugins.pins(write(tmp_path, PINS), ["nope"])


def test_written_pins_read_back_with_the_comment_block_kept(tmp_path: pathlib.Path) -> None:
    path = write(tmp_path, PINS)
    pins = user_plugins.all_pins(path)
    user_plugins.write_pins(path, pins)
    assert path.read_text(encoding="utf-8").startswith("# Pins of the study's plugins.\n# A plugin without a release")
    assert user_plugins.all_pins(path) == pins


def test_the_pins_file_comes_from_the_argument_never_from_the_environment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_PINS", str(write(tmp_path, PINS)))
    with pytest.raises(SystemExit) as stopped:
        user_plugins.main(["bump"])
    assert stopped.value.code == 2
    assert "--pins" in capsys.readouterr().err


def test_every_documented_invocation_runs_the_script_with_the_checkouts_interpreter() -> None:
    """The script imports hpcagent_agent at module top, so a bare ``python`` may not find it: the docs run it with
    ``$HPCAGENT_BENCH_HOST_PYTHON``."""
    invocation = re.compile(r'(\S*python\S*|"?\$\{?HPCAGENT_BENCH_HOST_PYTHON\}?"?)\s+\S*user_plugins\.py')
    calls = [
        (path, match.group(0))
        for path in (paths.ROOT / "docs").rglob("*.md")
        for match in invocation.finditer(path.read_text(encoding="utf-8"))
    ]
    assert calls, "the scan found no invocation"
    bare = [f"{path}: {call}" for path, call in calls if "HPCAGENT_BENCH_HOST_PYTHON" not in call]
    assert bare == []
