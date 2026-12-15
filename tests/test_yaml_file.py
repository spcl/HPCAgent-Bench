# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""hpcagent_agent.yaml_file: a configuration file is parsed and validated in one place, and a refusal names the file
and the field."""

import pathlib

import pydantic
import pytest
from hpcagent_agent import yaml_file


class Entry(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    name: str
    count: int = 1


ENTRIES = pydantic.TypeAdapter(dict[str, Entry])


def write(tmp_path: pathlib.Path, text: str) -> pathlib.Path:
    path = tmp_path / "entries.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_file_that_meets_its_model_loads(tmp_path: pathlib.Path) -> None:
    loaded = yaml_file.load(write(tmp_path, "a: {name: x}\nb: {name: y, count: 3}\n"), ENTRIES)
    assert {key: entry.count for key, entry in loaded.items()} == {"a": 1, "b": 3}


@pytest.mark.parametrize(
    ("text", "field", "why"),
    [
        ("a: {name: x, count: many}\n", "a.count", "valid integer"),
        ("a: {count: 2}\n", "a.name", "Field required"),
        ("a: {name: x, colour: red}\n", "a.colour", "Extra inputs"),
        ("- not a mapping\n", "(whole file)", "valid dictionary"),
    ],
)
def test_a_refusal_names_the_file_and_the_field(tmp_path: pathlib.Path, text: str, field: str, why: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(yaml_file.YamlFileError) as raised:
        yaml_file.load(path, ENTRIES)
    message = str(raised.value)
    assert message.startswith(f"{path}:")
    assert f"{field}: " in message
    assert why in message


def test_a_key_written_twice_is_refused_not_resolved_to_the_last(tmp_path: pathlib.Path) -> None:
    path = write(tmp_path, "a: {name: x}\na: {name: y}\n")
    with pytest.raises(yaml_file.YamlFileError, match=r"entries\.yaml.*key 'a' twice"):
        yaml_file.load(path, ENTRIES)


def test_a_missing_or_unparsable_file_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    with pytest.raises(yaml_file.YamlFileError, match=r"nowhere\.yaml"):
        yaml_file.load(tmp_path / "nowhere.yaml", ENTRIES)
    with pytest.raises(yaml_file.YamlFileError, match=r"entries\.yaml"):
        yaml_file.load(write(tmp_path, "a: [unclosed\n"), ENTRIES)


def test_a_merge_key_brings_its_pairs(tmp_path: pathlib.Path) -> None:
    text = "base: &x {name: x, count: 5}\nb: {<<: *x, name: y}\n"
    loaded = yaml_file.load(write(tmp_path, text), pydantic.TypeAdapter(dict[str, dict[str, object]]))
    assert loaded["b"] == {"name": "y", "count": 5}, "a written key overrides the merged one"


def test_a_key_written_twice_is_refused_also_beside_a_merge(tmp_path: pathlib.Path) -> None:
    for text in ("a: {name: x, name: y}\n", "base: &x {count: 5}\nb: {<<: *x, name: x, name: y}\n"):
        with pytest.raises(yaml_file.YamlFileError, match="twice in one mapping"):
            yaml_file.load(write(tmp_path, text), ENTRIES)


def test_a_key_that_is_no_scalar_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    with pytest.raises(yaml_file.YamlFileError, match="entries.yaml.*must be a scalar"):
        yaml_file.load(write(tmp_path, "? [a, b]\n: {name: x}\n"), ENTRIES)


def test_a_file_that_is_not_utf8_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "entries.yaml"
    path.write_bytes("a: {name: caf\xe9}\n".encode("latin-1"))
    with pytest.raises(yaml_file.YamlFileError, match="entries.yaml"):
        yaml_file.load(path, ENTRIES)
