# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""hpcagent_agent/node.py: one agent node's run file, model endpoint and driver, run with stub programs."""

import json
import os
import pathlib
import signal
import sys
from collections.abc import Iterator

import pytest
import yaml
from hpcagent_agent import node, run_config

from hpcagent_bench import config, run_file
from tests.test_launch_stage import job_env, planned, values

#: Stands for the image's interpreter: the driver writes its environment and exits 5, the sampler idles.
PYTHON = """#!{python}
import json, os, sys, time
if "hpcagent_agent.driver.agent_driver" in sys.argv:
    json.dump(dict(os.environ), open({saw!r}, "w"))
    sys.exit(5)
time.sleep(60)
"""
#: Stands for LiteLLM: answers every request until it is stopped, and says it ran.
LITELLM = """#!{python}
import http.server, pathlib, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class Ok(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *args): pass
server = http.server.HTTPServer(("127.0.0.1", port), Ok)
pathlib.Path({ran!r}).open("a").write(f"{{port}}\\n")
server.serve_forever()
"""
KEYED = "sk-the-jobs-key"


@pytest.fixture(name="programs", autouse=True)
def programs_fixture(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The stubs on PATH and as the interpreter, no model credential inherited, the signal handlers put back."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    texts = {
        "python": PYTHON.format(python=sys.executable, saw=str(tmp_path / "saw.json")),
        "litellm": LITELLM.format(python=sys.executable, ran=str(tmp_path / "litellm-ran")),
    }
    for name, text in texts.items():
        (stubs / name).write_text(text)
        (stubs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{stubs}:{os.environ['PATH']}")
    monkeypatch.setattr(node.sys, "executable", str(stubs / "python"))
    for name in ("VLLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "TUNER"):
        monkeypatch.delenv(name, raising=False)
    before = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in before.items():
        signal.signal(signum, handler)


def agent_step(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *keys: str, rank: int = 0, **changed: str
) -> dict[str, str]:
    """Run the node as the agent step does, and return the environment its driver got."""
    # A second step of one test writes the same paths, which a job's processes read once.
    config.resolve.cache_clear()
    run_config.config_tree.cache_clear()
    env = {**job_env(tmp_path), "SHARED_MOUNT": str(tmp_path / "shared"), **changed}
    run = planned(tmp_path, env, *keys)
    run = run_file.write_agent_run(run, tmp_path / "launch" / "run.json")
    monkeypatch.setenv(run_config.RUN_ENV, str(run))
    monkeypatch.setenv("SLURM_PROCID", str(rank))
    assert node.main([]) == 5, "the step's status is not the driver's"
    saw = json.loads((tmp_path / "saw.json").read_text())
    assert isinstance(saw, dict)
    return saw


def test_a_direct_node_hands_its_agents_the_served_name_and_no_job_facts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine answers its served name alone. The workers read the driver's run file, so it names no judge."""
    env = agent_step(tmp_path, monkeypatch, 'agent.effort_ladder=["low","high"]')
    run = pathlib.Path(env[run_config.RUN_ENV])
    assert run == tmp_path / "runs" / "77" / "agents" / "node-0" / "run.json"
    assert values(run, "agent.claude.model", "agent.effort") == ["served", "high"]
    assert "n2" not in run.read_text()
    assert (env["JUDGE_URL"], env["AGENT_NODE_RANK"]) == ("http://n2:8800", "0")
    assert (env["ANTHROPIC_AUTH_TOKEN"], env["ANTHROPIC_API_KEY"]) == ("EMPTY", "EMPTY")
    assert "ANTHROPIC_BASE_URL" not in env, "the driver deals the replicas itself"
    assert not (tmp_path / "litellm-ran").exists()


def test_the_idle_walls_follow_the_nodes_load_unless_the_setup_names_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = ("inference.context_length=8192", "agent.workers=4")
    derived = agent_step(tmp_path, monkeypatch, *load)
    expected = str(node.stream_idle_timeout.derive_ms(8192, 4))
    assert derived["CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS"] == derived["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] == expected
    # The CLI reads "0" as falsy and then passes ``timeout: false`` to Bun's fetch.
    assert derived["API_FORCE_IDLE_TIMEOUT"] == "0"
    named = agent_step(tmp_path, monkeypatch, *load, "agent.claude.stream_idle_timeout_ms=600000")
    assert named["CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS"] == expected
    assert named["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] == "600000"


def test_a_litellm_node_dials_its_own_proxy_and_stops_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, free_tcp_port: int
) -> None:
    monkeypatch.setenv("VLLM_API_KEY", KEYED)
    env = agent_step(
        tmp_path, monkeypatch, "agent.llm_mode=litellm", f"inference.litellm_port={free_tcp_port}"
    )  # fmt: skip
    assert env["ANTHROPIC_BASE_URL"] == f"http://127.0.0.1:{free_tcp_port}"
    assert env["ANTHROPIC_API_KEY"] == "EMPTY", "the proxy's key, not the engine's"
    written = (tmp_path / "runs" / "77" / "agents" / "node-0" / "litellm.yaml").read_text()
    assert KEYED not in written
    assert yaml.safe_load(written)["model_list"][0]["litellm_params"]["api_key"] == "os.environ/VLLM_API_KEY"
    assert not node.alive(f"http://127.0.0.1:{free_tcp_port}/")


@pytest.mark.parametrize(
    ("auth", "kept"),
    [("x-api-key", {"ANTHROPIC_API_KEY"}), ("bearer", {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"})],
)
def test_a_service_node_runs_a_proxy_per_key_and_sends_the_key_the_service_takes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, free_tcp_port: int, auth: str, kept: set[str]
) -> None:
    """A first-party Anthropic service rejects the CLI's bearer pairing."""
    monkeypatch.setenv("VLLM_API_KEY", KEYED)
    service = {
        "INFERENCE_SOURCE": "service",
        "INFERENCE_NODELIST": "",
        "VLLM_MASTER_HOST": "",
        "INFERENCE_SERVICE_PROXIES": "1",
    }
    keys = (f"inference.service.auth={auth}", f"inference.litellm_port={free_tcp_port}")
    env = agent_step(tmp_path, monkeypatch, *keys, "inference.service.base_url=https://svc/v1", **service)
    assert {name for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN") if env.get(name) == KEYED} == kept
    assert (tmp_path / "litellm-ran").read_text() == f"{free_tcp_port}\n"


@pytest.mark.parametrize(
    ("agent_nodes", "rank", "expected"),
    [("a0", 0, ("r0", "r1")), ("a0,a1", 1, ("r1",)), ("a0,a1,a2", 2, ("r0",))],
)
def test_a_node_keeps_to_one_replica_when_there_is_a_node_per_replica(
    tmp_path: pathlib.Path, agent_nodes: str, rank: int, expected: tuple[str, ...]
) -> None:
    """Its turns then keep the replica's prefix cache."""
    env = job_env(tmp_path, VLLM_REPLICA_URLS="r0,r1", AGENT_NODELIST=agent_nodes)
    run = planned(tmp_path, env)
    assert node.node_replicas(node.Node(run, run_config.job_facts(run), rank)) == expected


def test_the_agents_read_the_knowledge_bases_staged_for_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "shared" / "knowledge" / "manual"
    base.mkdir(parents=True)
    (base / "knowledge.yaml").write_text("name: manual\n")
    env = agent_step(tmp_path, monkeypatch)
    assert values(pathlib.Path(env[run_config.RUN_ENV]), "agent.knowledge") == [str(base)]


def test_a_fused_wave_reads_its_setups_as_staged_for_an_agent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RUN_DIR/setups holds the judge's keys, which an agent step must not read."""
    env = agent_step(tmp_path, monkeypatch, HPCAGENT_BENCH_FUSED_SETUPS_DIR=str(tmp_path / "runs" / "77" / "setups"))
    assert env["HPCAGENT_BENCH_FUSED_SETUPS_DIR"] == str(tmp_path / "launch" / "setups")


def test_a_tuner_node_starts_no_model_client(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNER", "noop")
    none = {"INFERENCE_SOURCE": "none", "INFERENCE_NODELIST": "", "VLLM_MASTER_HOST": "", "VLLM_BASE_URL": ""}
    env = agent_step(tmp_path, monkeypatch, "agent.harness=tuner", **none)
    assert env[run_config.RUN_ENV] == str(tmp_path / "launch" / "run.json")
    assert not [name for name in env if name.startswith("ANTHROPIC_")]


def test_a_run_file_without_job_facts_is_no_agent_steps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(run_config.RUN_ENV, str(run_file.derive(None, tmp_path / "run.json", [])))
    with pytest.raises(run_config.RunFileError, match="no job block"):
        node.main([])
