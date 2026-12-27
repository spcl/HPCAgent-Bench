# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""hpcagent_agent/node.py: one agent node's run file, model endpoint and driver, run with stub programs."""

import contextlib
import json
import os
import pathlib
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator

import pytest
import yaml
from hpcagent_agent import node, run_config
from hpcagent_agent.driver import driver_prompt, effort, key_slots

from hpcagent_bench import config, run_file
from hpcagent_bench.cluster import env_spec, experiment
from hpcagent_bench.launch import stage
from tests.test_launch_stage import job_env, planned, values

#: Stands for the image's interpreter: the driver writes its environment and exits 5, the sampler idles.
PYTHON = """#!{python}
import json, os, sys, time
if "hpcagent_agent.driver.agent_driver" in sys.argv:
    json.dump(dict(os.environ), open({saw!r}, "w"))
    sys.exit(5)
time.sleep(60)
"""
#: Stands for LiteLLM: answers whoever holds its master key until it is stopped, and says it ran with which keys.
LITELLM = """#!{python}
import http.server, os, pathlib, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
master = os.environ.get("VLLM_API_KEY", "")
class Ok(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        asked = self.headers.get("Authorization", "")
        self.send_response(200 if not master or asked == "Bearer " + master else 400); self.end_headers()
    def log_message(self, *args): pass
server = http.server.HTTPServer(("127.0.0.1", port), Ok)
keys = sorted(name + "=" + value for name, value in os.environ.items() if name.startswith("LITELLM_UPSTREAM_"))
pathlib.Path({ran!r}).open("a").write(" ".join([str(port), *keys]) + "\\n")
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
    return node_step(tmp_path, monkeypatch, planned(tmp_path, env, *keys), rank)


def node_step(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, run: pathlib.Path, rank: int = 0
) -> dict[str, str]:
    """Run the node on role run file ``run``, and return the environment its driver got."""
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
    assert values(run, "agent.claude.model") == ["served"]
    assert effort.current(env) == "high"
    assert "n2" not in run.read_text()
    assert (env["JUDGE_URL"], env["AGENT_NODE_RANK"]) == ("http://n2:8800", "0")
    assert (env["ANTHROPIC_AUTH_TOKEN"], env["ANTHROPIC_API_KEY"]) == ("EMPTY", "EMPTY")
    assert "ANTHROPIC_BASE_URL" not in env, "the driver deals the replicas itself"
    assert not (tmp_path / "litellm-ran").exists()


@pytest.mark.parametrize(
    ("named", "ladder", "sent"),
    [
        ("low", "[low, medium, xhigh]", "low"),
        ('""', "[low, medium, xhigh]", "unset"),
        ("none", "[low, medium, xhigh]", "none"),
        ("null", "[low, medium, xhigh]", "xhigh"),
        ("null", "[]", "unset"),
    ],
)
def test_the_effort_an_experiment_file_names_is_what_its_agents_run_at(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, named: str, ladder: str, sent: str
) -> None:
    """From the file's config block through the job's, the node's and a fused setup's run file to the claude
    environment. The ladder decides for a null effort alone. The CLI sends ``high`` without the variable, and no
    effort for ``unset``."""
    config.resolve.cache_clear()
    run_config.config_tree.cache_clear()
    overlay, resolved = tmp_path / "overlay.yaml", tmp_path / "resolved"
    overlay.write_text(f"config:\n  agent: {{effort: {named}, effort_ladder: {ladder}}}\n", encoding="utf-8")
    quoted = [f"{name}={value}" for name, value in map(assigned, experiment.overlay_settings(overlay))]
    resolved.write_text("\n".join([*quoted, "VLLM_MODEL=org/model"]) + "\n", encoding="utf-8")
    job = env_spec.freeze_job(resolved, tmp_path / "job.json")
    env = node_step(tmp_path, monkeypatch, stage.plan_roles(job, job_env(tmp_path, SHARED_MOUNT=str(tmp_path / "s"))))
    monkeypatch.setenv(run_config.RUN_ENV, env[run_config.RUN_ENV])
    launched = driver_prompt.agent_environment({"kernel": "gemm", "language": "c"}, "http://j", 0, 0, 0)
    assert launched.get("CLAUDE_CODE_EFFORT_LEVEL", "") == sent


def assigned(line: str) -> tuple[str, str]:
    """A launch line as the job's shell resolves it."""
    name, unused, text = line.partition("=")
    return name, "".join(shlex.split(text))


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


@pytest.fixture(name="port_pair")
def port_pair_fixture() -> int:
    """The first of two neighbouring free ports, for the proxies of two key slots."""
    while True:
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = int(first.getsockname()[1])
            with contextlib.suppress(OSError, OverflowError):
                second.bind(("127.0.0.1", port + 1))
                return port


SERVICE = {
    "INFERENCE_SOURCE": "service",
    "INFERENCE_NODELIST": "",
    "VLLM_MASTER_HOST": "",
    "INFERENCE_SERVICE_PROXIES": "2",
}


def service_step(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, port: int) -> dict[str, str]:
    """An agent node on a service with the keys ``sk-up-0`` and ``sk-up-1``: the environment its driver got."""
    monkeypatch.setenv("VLLM_API_KEY", KEYED)
    for slot in range(2):
        monkeypatch.setenv(f"LITELLM_UPSTREAM_KEY_{slot}", f"sk-up-{slot}")
    keys = (f"inference.litellm_port={port}", "inference.service.base_url=https://svc/v1")
    return agent_step(tmp_path, monkeypatch, *keys, **SERVICE)


# Reproducer (never remove): every proxy, the driver and through it any process of the node read all keys of the pool in
# their environment (node.start_service_proxies)
def test_a_service_node_runs_a_proxy_per_key_and_no_other_process_holds_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, port_pair: int
) -> None:
    env = service_step(tmp_path, monkeypatch, port_pair)
    assert sorted((tmp_path / "litellm-ran").read_text().splitlines()) == [
        f"{port_pair + slot} LITELLM_UPSTREAM_AUTHORIZATION_{slot}=Bearer sk-up-{slot} "
        f"LITELLM_UPSTREAM_KEY_{slot}=sk-up-{slot}"
        for slot in range(2)
    ]
    assert not [name for name, value in env.items() if "sk-up-" in value]
    assert env[key_slots.DIGESTS_ENV].split(",") == [key_slots.digest(f"sk-up-{slot}") for slot in range(2)]
    # The agents hold the key of the loopback proxies alone.
    assert (env["ANTHROPIC_API_KEY"], env["ANTHROPIC_AUTH_TOKEN"]) == (KEYED, KEYED)


# Reproducer (never remove): a proxy that an earlier line of the job left on the port answered the liveness check, so the
# agents of this line were sent to another setup's service (node.start_service_proxies)
def test_a_port_that_another_jobs_proxy_holds_is_not_ready(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, free_tcp_port: int
) -> None:
    other = subprocess.Popen(
        ["litellm", "--port", str(free_tcp_port)],
        env={**os.environ, "VLLM_API_KEY": "sk-another-line"},
        stderr=subprocess.DEVNULL,
    )
    try:
        while not node.alive(f"http://127.0.0.1:{free_tcp_port}/", "sk-another-line"):
            time.sleep(0.05)
        monkeypatch.setenv("VLLM_API_KEY", KEYED)
        monkeypatch.setenv("LITELLM_UPSTREAM_KEY_0", "sk-up-0")
        keys = (f"inference.litellm_port={free_tcp_port}", "inference.service.base_url=https://svc/v1")
        env = {**job_env(tmp_path), **SERVICE, "INFERENCE_SERVICE_PROXIES": "1"}
        run = planned(tmp_path, env, *keys)
        step = node.Node(run, run_config.job_facts(run), 0)
        step.folder.mkdir(parents=True)
        try:
            assert not node.start_service_proxies(step)
        finally:
            step.close()
    finally:
        other.kill()
        other.wait()


# Reproducer (never remove): the slots were asked one after the other under one deadline, so a proxy that ran without
# answering used it up: the others counted as down and the node gave up (node.start_service_proxies)
@pytest.mark.parametrize(("answering", "started"), [({1}, True), (set(), False)])
def test_a_proxy_that_does_not_answer_leaves_the_other_keys_in_use(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answering: set[int],
    started: bool,
) -> None:
    monkeypatch.setattr(node, "PROXY_TIMEOUT_S", 0.2)
    monkeypatch.setattr(node, "PROXY_POLL_S", 0.01)
    monkeypatch.setattr(node, "litellm", lambda config, port: ["sleep", "60"])
    monkeypatch.setattr(
        node, "alive", lambda url, token: url in [f"http://127.0.0.1:{4000 + k}/v1/models" for k in answering]
    )
    for slot in range(2):
        monkeypatch.setenv(f"LITELLM_UPSTREAM_KEY_{slot}", f"sk-up-{slot}")
    keys = ("inference.litellm_port=4000", "inference.service.base_url=https://svc/v1")
    run = planned(tmp_path, {**job_env(tmp_path), **SERVICE}, *keys)
    step = node.Node(run, run_config.job_facts(run), 0)
    step.folder.mkdir(parents=True)
    try:
        assert node.start_service_proxies(step) is started
    finally:
        step.close()
    said = capsys.readouterr().err
    assert {slot for slot in range(2) if f"key slot {slot}'s proxy did not start" in said} == {0, 1} - answering


# Reproducer (never remove): a proxy that died was never started again, so every later episode of its key failed
# (node.keep_running)
def test_a_proxy_that_ends_is_started_again(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(node, "PROXY_RESTART_S", 0.01)
    run = planned(tmp_path, job_env(tmp_path))
    step = node.Node(run, run_config.job_facts(run), 0)
    log = tmp_path / "litellm-k0.log"
    argv = ["/bin/sh", "-c", 'echo "$SLOT"']
    env = {"SLOT": "k0"}
    proxy = node.SlotProxy(argv, log, env, step.start(argv, log, env))
    keeper = threading.Thread(target=node.keep_running, args=(step, [proxy]))
    keeper.start()
    deadline = time.monotonic() + 20
    while log.read_text().count("k0\n") < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    step.closing.set()
    keeper.join()
    step.close()
    assert log.read_text().count("k0\n") >= 3, "a restart also keeps what the first one wrote"


# Reproducer (never remove): a proxy with an open request to a service that hangs did not end, and the node waited for it
# without a limit, past the time the job had left to grade and merge (Node.close)
def test_a_helper_that_does_not_end_is_killed(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(node, "HELPER_END_S", 0.1)
    run = planned(tmp_path, job_env(tmp_path))
    step, log = node.Node(run, run_config.job_facts(run), 0), tmp_path / "litellm-k0.log"
    held = step.start(["/bin/sh", "-c", 'trap "" TERM; echo up; while :; do sleep 0.1; done'], log)
    while "up" not in log.read_text():
        time.sleep(0.01)
    step.close()
    assert held.returncode == -signal.SIGKILL


def test_a_service_proxy_without_an_address_is_refused() -> None:
    """LiteLLM would send the key to the provider's own address."""
    with pytest.raises(SystemExit, match="inference.service.base_url"):
        node.service_config("m", "openai", "", 0)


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


# Reproducer (never remove, Beverin 826840): scancel's TERM reached the node process alone. It waited for a driver that
# knew of nothing, and the job's end killed every agent without a record (Node.stop)
def test_a_stop_of_the_node_process_reaches_its_driver(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    told = tmp_path / "told"
    driver = tmp_path / "bin" / "python"
    driver.write_text(
        f'#!/bin/sh\ncase "$*" in *agent_driver*) ;; *) exec sleep 60 ;; esac\n'
        f"trap 'echo >{told}; exit 7' TERM\nkill -TERM {os.getpid()}\nwhile :; do sleep 0.05; done\n"
    )
    run = run_file.write_agent_run(planned(tmp_path, job_env(tmp_path)), tmp_path / "launch" / "run.json")
    monkeypatch.setenv(run_config.RUN_ENV, str(run))
    monkeypatch.setenv("SLURM_PROCID", "0")
    assert node.main([]) == 7
    assert told.exists()
