# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/user_plugins.py: a pins file is a YAML mapping of plugin name to a release or a commit, validated by
one model, and ``bump`` rewrites it with its comment block kept."""

import pathlib

import pytest
from hpcagent_agent import yaml_file

from helpers.scripts import user_plugins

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


def test_a_name_the_file_does_not_hold_stops_the_run(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit, match=r"no plugin \['nope'\]"):
        user_plugins.pins(write(tmp_path, PINS), ["nope"])


def test_written_pins_read_back_with_the_comment_block_kept(tmp_path: pathlib.Path) -> None:
    path = write(tmp_path, PINS)
    pins = user_plugins.all_pins(path)
    user_plugins.write_pins(path, pins)
    assert path.read_text(encoding="utf-8").startswith("# Pins of the study's plugins.\n# A plugin without a release")
    assert user_plugins.all_pins(path) == pins
