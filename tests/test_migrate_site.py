# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``experiment migrate-site`` converts an env-form site to the config form, and a site file with an unknown or
mistyped key is refused naming the file and the field."""

import pathlib

import pydantic
import pytest
import yaml

from hpcagent_bench.cluster import migrate_site, site_schema

OLD = """\
# keep this comment
site:
  JUDGE_SLOTS_PER_NODE: 4
experiment:
  budget:
    env:
      AGENT_TIMEOUT_SECONDS: 7200
      SUBMIT_REPEAT: 10
"""


def test_the_converter_renames_launch_names_to_dotted_keys_and_keeps_comments(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(OLD, encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 0
    text = new.read_text(encoding="utf-8")
    assert "# keep this comment" in text
    site = site_schema.Site.model_validate(yaml.safe_load(text))
    assert site.site == {"judge.slots": 4}
    assert site.experiment["budget"].config == {"agent.timeout_s": 7200, "cluster.repeat": 10}


def test_the_converter_refuses_an_unknown_name_with_its_line_and_writes_nothing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(OLD.replace("SUBMIT_REPEAT", "SUBMIT_REPEATT"), encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    assert "old.yaml:8: SUBMIT_REPEATT" in capsys.readouterr().err
    assert not new.exists()


def test_the_converter_never_overwrites(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(OLD, encoding="utf-8")
    new.write_text("keep", encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    assert new.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ({"agent.timout_s": 1}, "agent.timout_s"),
        ({"agent.crash_attempts": 9}, "agent.crash_attempts"),
        ({"cluster.repeat": "many"}, "cluster.repeat"),
    ],
)
def test_a_misspelled_key_or_an_invalid_value_is_refused_naming_the_field(table: dict[str, object], match: str) -> None:
    with pytest.raises(pydantic.ValidationError, match=match):
        site_schema.Site.model_validate({"experiment": {"x": {"config": table}}})


def test_the_converter_turns_a_spaced_effort_ladder_into_a_list(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(
        "model:\n  m:\n    env:\n      HPCAGENT_BENCH_AGENT_EFFORT_LADDER: low medium xhigh\n", encoding="utf-8"
    )
    assert migrate_site.main([str(old), str(new)]) == 0
    site = site_schema.Site.model_validate(yaml.safe_load(new.read_text(encoding="utf-8")))
    assert site.model["m"].config == {"agent.effort_ladder": ["low", "medium", "xhigh"]}


def hardware_with(host: str) -> str:
    return (
        "hardware:\n  gh200:\n    env:\n      HPCAGENT_BENCH_SYSTEM: daint.alps\n"
        f"      HPCAGENT_BENCH_LOGIN_HOST: {host}\n      GRADE_CPUS: 72\n"
    )


def test_a_login_host_the_system_entry_holds_is_dropped(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(hardware_with("daint"), encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 0
    assert "login" not in new.read_text(encoding="utf-8")


def test_a_login_host_the_system_entry_does_not_hold_is_refused_naming_systems_yaml(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(hardware_with("elsewhere"), encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    err = capsys.readouterr().err
    assert "systems.yaml" in err
    assert "daint.alps" in err
    assert not new.exists()


def test_the_converter_names_a_plugin_variable_it_refuses(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text("experiment:\n  e:\n    env:\n      TACTICS_TOOL_TEXTS: /x/tools.yaml\n", encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    assert "TACTICS_TOOL_TEXTS" in capsys.readouterr().err
    assert not new.exists()
