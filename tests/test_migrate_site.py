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


#: Two models under one site: ``q`` on sglang, ``o`` on vLLM (config.yaml's engine).
TWO_ENGINES = """\
site:
  JUDGE_NODES: 1
model:
  q:
    extends: [replicas, sglang]
    env:
      VLLM_MODEL: org/q
  o:
    extends: [replicas]
    env:
      VLLM_MODEL: org/o
experiment:
  e:
    env:
      SUBMIT_REPEAT: 1
"""


@pytest.mark.parametrize(
    ("beside", "line", "key"),
    [
        ("  JUDGE_NODES: 1\n", "  VLLM_DISTRIBUTED_TIMEOUT_SECONDS: 9000\n", "inference.dist_timeout_s"),
        ("      SUBMIT_REPEAT: 1\n", '      VLLM_EXTRA_ARGS: "--max-num-seqs 64"\n', "inference.extra_args"),
    ],
    ids=["site", "experiment"],
)
def test_a_setting_of_one_engine_never_reaches_a_model_the_other_serves(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], beside: str, line: str, key: str
) -> None:
    """The old launch ignored a ``VLLM_*`` setting under sglang. The key both engines share would apply it."""
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    text = TWO_ENGINES.replace(beside, beside + line)
    old.write_text(text, encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    number, name = text.splitlines().index(line.rstrip("\n")) + 1, line.split(":")[0].strip()
    err = capsys.readouterr().err
    assert f"old.yaml:{number}: {name}: vllm's alone, and as {key} it would reach e:q, which sglang serves" in err
    assert not new.exists()


def test_a_setting_of_one_engine_on_the_models_it_serves_is_converted(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(
        TWO_ENGINES.replace("org/q\n", "org/q\n      SGLANG_EXTRA_ARGS: --q\n").replace(
            "org/o\n", "org/o\n      VLLM_EXTRA_ARGS: --o\n"
        ),
        encoding="utf-8",
    )
    assert migrate_site.main([str(old), str(new)]) == 0
    site = site_schema.Site.model_validate(yaml.safe_load(new.read_text(encoding="utf-8")))
    assert [site.model[name].config["inference.extra_args"] for name in ("q", "o")] == ["--q", "--o"]


def test_a_hardware_that_switches_the_engine_inherits_no_flags_of_the_other(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = tmp_path / "old.yaml"
    old.write_text(
        TWO_ENGINES.replace("org/q\n", "org/q\n      SGLANG_EXTRA_ARGS: --q\n")
        + "hardware:\n  gh200:\n    models:\n      q:\n        INFERENCE_ENGINE: vllm\n",
        encoding="utf-8",
    )
    assert migrate_site.main([str(old), str(tmp_path / "new.yaml")]) == 2
    assert "SGLANG_EXTRA_ARGS: sglang's alone" in (err := capsys.readouterr().err)
    assert "e:q on gh200, which vllm serves" in err


@pytest.mark.parametrize(
    ("entry", "refusal"),
    [
        ("VLLM_EXTRA_ARGS: >-\n    --a 1\n    --b 2", "old.yaml:2: VLLM_EXTRA_ARGS: a value over several lines"),
        ("AITER_X: one\n    two", "old.yaml:2: AITER_X: a value over several lines"),
        ("VLLM_MODEL:", "old.yaml:2: VLLM_MODEL: no value"),
    ],
    ids=["block-scalar", "continued", "empty"],
)
def test_a_value_the_converter_cannot_read_whole_is_refused_and_writes_nothing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], entry: str, refusal: str
) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(f"site:\n  {entry}\n  JUDGE_NODES: 1\n", encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    assert refusal in capsys.readouterr().err
    assert not new.exists()


def test_a_result_that_is_no_site_file_is_not_written(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(OLD + "unknown_table: {}\n", encoding="utf-8")
    assert migrate_site.main([str(old), str(new)]) == 2
    assert not new.exists()


def test_a_hardware_that_only_names_its_system_and_a_quoted_hash_are_converted(tmp_path: pathlib.Path) -> None:
    old, new = tmp_path / "old.yaml", tmp_path / "new.yaml"
    old.write_text(
        "hardware:\n  gh200:\n    env:\n      HPCAGENT_BENCH_SYSTEM: daint.alps\n"
        'site:\n  VLLM_EXTRA_ARGS: "--t \\"a # b\\" --c"  # why\n  VLLM_MODEL: "0x10"\n',
        encoding="utf-8",
    )
    assert migrate_site.main([str(old), str(new)]) == 0
    text = new.read_text(encoding="utf-8")
    site = site_schema.Site.model_validate(yaml.safe_load(text))
    assert (site.hardware["gh200"].config, site.hardware["gh200"].system) == ({}, "daint.alps")
    assert site.site == {"inference.extra_args": '--t "a # b" --c', "inference.model": "0x10"}
    assert "  # why" in text
