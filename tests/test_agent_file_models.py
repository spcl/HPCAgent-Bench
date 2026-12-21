# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent-side file formats are pydantic models shared by their writer and reader: each round-trips, and a
malformed file raises instead of reading as empty."""

import json
import pathlib

import pydantic
import pytest
from hpcagent_agent import run_config
from hpcagent_agent.driver import driver_env, driver_problems
from hpcagent_agent.tools import hpcagent_bench_tool, http_json


def test_the_driver_writes_the_request_actions_the_tools_read() -> None:
    offer = {"startup": ["load", "grid"], "operations": ["distribute", "cast"], "cast_to": ["fp32"]}
    env = driver_env.request_actions_env({driver_env.REQUEST_ACTIONS_KEY: offer})
    read = http_json.request_actions(env)
    assert (read.startup, read.operations, read.cast_to) == (("load", "grid"), ("distribute", "cast"), ("fp32",))
    assert read.distributed


def test_a_request_offer_with_an_unknown_member_is_refused_by_writer_and_reader() -> None:
    """Reproducer: the reader once ignored a renamed member and offered nothing."""
    with pytest.raises(pydantic.ValidationError):
        driver_env.request_actions_env({driver_env.REQUEST_ACTIONS_KEY: {"startup": [], "operation": ["cast"]}})
    with pytest.raises(ValueError, match="JSON object of name lists"):
        http_json.request_actions({http_json.REQUEST_ACTIONS_ENV: '{"operation": ["cast"]}'})
    with pytest.raises(ValueError, match="JSON object of name lists"):
        http_json.request_actions({http_json.REQUEST_ACTIONS_ENV: '{"startup": "load"}'})


def test_default_load_round_trips_and_refuses_a_non_list(monkeypatch: pytest.MonkeyPatch) -> None:
    env = driver_env.default_load_env({driver_env.DEFAULT_LOAD_KEY: ["openblas", "fftw"]})
    monkeypatch.setenv(http_json.DEFAULT_LOAD_ENV, env[http_json.DEFAULT_LOAD_ENV])
    assert http_json.default_load() == ("openblas", "fftw")
    monkeypatch.setenv(http_json.DEFAULT_LOAD_ENV, '{"a": 1}')
    with pytest.raises(ValueError, match="JSON list of library names"):
        http_json.default_load()


def test_a_run_file_round_trips_through_derive_and_a_malformed_one_raises(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"config": {"agent": {"effort": "low"}}}), encoding="utf-8")
    derived = run_config.derive(run, tmp_path / "out.json", {"agent.effort": "high"})
    assert run_config.value("agent.effort", None, {run_config.RUN_ENV: str(derived)}) == "high"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"config": ["not", "a", "map"]}), encoding="utf-8")
    with pytest.raises(run_config.RunFileError):
        run_config.config_tree(bad)
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"config": {}, "confg": {}}), encoding="utf-8")
    with pytest.raises(run_config.RunFileError):
        run_config.config_tree(extra)


def test_setup_values_are_a_flat_mapping(tmp_path: pathlib.Path) -> None:
    assert run_config.SetupValues.model_validate_json('{"agent.effort": "low"}').root == {"agent.effort": "low"}
    with pytest.raises(pydantic.ValidationError):
        run_config.SetupValues.model_validate_json("[1]")


def test_a_problem_file_line_is_a_task_string_or_an_object_else_refused(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "problems.jsonl"
    path.write_text('"optimize it"\n{"kernel": "gemm", "id": 7}\n{"kernel": "x"}\n', encoding="utf-8")
    assert driver_problems.load_problem_file(path) == [
        {"id": 0, "task": "optimize it"},
        {"kernel": "gemm", "id": 7},
        {"kernel": "x", "id": 2},
    ]
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        driver_problems.load_problem_file(path)


def test_the_pool_reader_skips_a_server_that_stopped_but_refuses_a_malformed_file(tmp_path: pathlib.Path) -> None:
    servers = tmp_path / "servers"
    servers.mkdir()
    (servers / "a.json").write_text('{"replicas": ["http://h1:8000/"], "served_model": "m"}', encoding="utf-8")
    assert driver_problems.pool_urls(str(tmp_path)) == ["http://h1:8000"]
    (servers / "b.json").write_text('{"replica": []}', encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        driver_problems.pool_urls(str(tmp_path))


@pytest.mark.parametrize(
    ("argv", "stdin_text", "message"),
    [(["{not json"], None, "not valid JSON"), (["[1]"], None, "must be a JSON object"), ([], "", None)],
)
def test_the_tool_payload_is_an_object(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], stdin_text: str | None, message: str | None
) -> None:
    monkeypatch.setattr("sys.stdin", type("S", (), {"read": lambda self: stdin_text, "isatty": lambda self: False})())
    parsed = hpcagent_bench_tool.parse_payload(argv)
    if message is None:
        assert parsed == {}
    else:
        assert isinstance(parsed, str)
        assert message in parsed
