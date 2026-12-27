# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A setup whose inference comes from a hosted service: the ``INFERENCE_SERVICE_*`` block resolves to URL, model and
key variable, harnesses are matched to the wire shape, and the key value reaches the worker and nothing else."""

import http.server
import json
import os
import pathlib
import subprocess
import sys
import threading
import types
from collections.abc import Callable, Iterator
from typing import ClassVar

import pydantic
import pytest
import yaml
from hpcagent_agent import node
from hpcagent_agent.harness import runner_common as runner_common_module

from hpcagent_bench import config, paths
from hpcagent_bench.harness.agent import anthropic_usage, http_chat_json
from tests.conftest import RunFileWriter, write_run_file
from tests.env_render import rendered
from tests.fresh_module import fresh

CLUSTER_DIR = paths.ROOT / "hpcagent_bench" / "cluster"

#: A key value no other string in these cases spells, so a leak search cannot match by accident.
SECRET = "sk-test-1nf3r3nc3-s3rv1c3-l34k-c4n4ry"


#: The request header each service auth scheme authenticates with (what a Claude client sends).
AUTH_HEADERS = {"bearer": "Authorization", "x-api-key": "x-api-key"}
#: The Messages API version a client sends; the fake service refuses a request without one.
ANTHROPIC_VERSION = "2023-06-01"


def messages_url(base_url: str) -> str:
    """The Anthropic Messages endpoint under a base URL declared with its ``/v1`` path."""
    return f"{base_url.rstrip('/')}/messages"


@pytest.fixture(name="service")
def service_fixture() -> types.ModuleType:
    return fresh("inference_service")


@pytest.fixture(name="runner_common")
def runner_common_fixture() -> types.ModuleType:
    """The module as imported: it reads no environment, and a reload in place would give every holder of its
    ``EndReason`` a stale class (``run_tuner``'s ``reason is EndReason.FINISHED`` then fails)."""
    return runner_common_module


@pytest.fixture(name="miniswe")
def miniswe_fixture(run_config: RunFileWriter) -> None:
    """The job's run file names the mini-SWE runner, which speaks the OpenAI wire format itself."""
    run_config({"agent.harness": "miniswe"})


def openai_setup(**overrides: str) -> dict[str, str]:
    """An OpenAI-shaped service setup's environment, as its ``.env`` sets it."""
    setup = {
        "INFERENCE_SOURCE": "service",
        "INFERENCE_NODES": "0",
        "INFERENCE_SERVICE_PROVIDER": "openai",
        "INFERENCE_SERVICE_BASE_URL": "https://api.openai.com/v1",
        "INFERENCE_SERVICE_MODEL": "gpt-6-astra",
        "INFERENCE_SERVICE_TIER": "standard",
        "INFERENCE_SERVICE_API": "openai",
        "INFERENCE_SERVICE_AUTH": "bearer",
        "INFERENCE_SERVICE_KEY_ENV": "OPENAI_API_KEY",
        "OPENAI_API_KEY": SECRET,
    }
    setup.update(overrides)
    return setup


def anthropic_setup(**overrides: str) -> dict[str, str]:
    """An Anthropic-shaped service setup's environment, as its ``.env`` sets it."""
    setup = {
        "INFERENCE_SOURCE": "service",
        "INFERENCE_NODES": "0",
        "INFERENCE_SERVICE_PROVIDER": "anthropic",
        "INFERENCE_SERVICE_BASE_URL": "https://api.anthropic.com/v1",
        "INFERENCE_SERVICE_MODEL": "claude-fable-5-1",
        "INFERENCE_SERVICE_TIER": "standard",
        "INFERENCE_SERVICE_API": "anthropic",
        "INFERENCE_SERVICE_AUTH": "x-api-key",
        "INFERENCE_SERVICE_KEY_ENV": "ANTHROPIC_API_KEY",
        "ANTHROPIC_API_KEY": SECRET,
    }
    setup.update(overrides)
    return setup


def muse_setup(**overrides: str) -> dict[str, str]:
    """The Muse Spark contributor-tier setup, Meta's Anthropic-shaped surface with bearer auth."""
    setup = {
        "INFERENCE_SOURCE": "service",
        "INFERENCE_NODES": "0",
        "INFERENCE_SERVICE_PROVIDER": "meta",
        "INFERENCE_SERVICE_BASE_URL": "https://api.meta.ai/v1",
        "INFERENCE_SERVICE_MODEL": "muse-spark-1.3-contributor",
        "INFERENCE_SERVICE_TIER": "contributor",
        "INFERENCE_SERVICE_API": "anthropic",
        "INFERENCE_SERVICE_AUTH": "bearer",
        "INFERENCE_SERVICE_KEY_ENV": "GATEWAY_API_KEY",
        "GATEWAY_API_KEY": SECRET,
    }
    setup.update(overrides)
    return setup


# which source a setup selects


def test_a_setup_that_names_no_source_still_starts_its_own_server(service: types.ModuleType) -> None:
    """Every setup written before this mode existed declares no source and must keep its server."""
    assert service.source({}) == service.Source.NODE
    assert service.source({"INFERENCE_SOURCE": "node"}) == service.Source.NODE
    # A typo in the one key that decides whether a job allocates GPUs must not resolve silently.
    with pytest.raises(SystemExit, match="INFERENCE_SOURCE"):
        service.source({"INFERENCE_SOURCE": "hosted"})


@pytest.mark.usefixtures("miniswe")
def test_a_service_setup_points_every_consumer_at_the_service(service: types.ModuleType) -> None:
    """The launcher composes ONE endpoint triple; the service block has to land in that triple or the agent driver,
    the runners and the claude CLI would each need their own knob."""
    exported = service.launcher_env(service.from_environ(openai_setup()))
    assert exported["VLLM_BASE_URL"] == "https://api.openai.com/v1"
    assert exported["VLLM_REPLICA_URLS"] == "https://api.openai.com/v1"
    assert exported["VLLM_SERVED_MODEL"] == "gpt-6-astra"
    # No node serves this setup, so nothing may inherit a hostname that would resolve to one.
    assert exported["VLLM_MASTER_HOST"] == ""


def test_a_service_setup_that_still_claims_an_inference_node_is_refused(service: types.ModuleType) -> None:
    """A setup that asks for a GPU node it will never use sizes its allocation for a server that is never started,
    and the allocation check in services.sbatch would pass it."""
    with pytest.raises(SystemExit, match="INFERENCE_NODES"):
        service.from_environ(openai_setup(INFERENCE_NODES="1"))


@pytest.mark.parametrize(
    "missing", ["INFERENCE_SERVICE_BASE_URL", "INFERENCE_SERVICE_MODEL", "INFERENCE_SERVICE_KEY_ENV"]
)
def test_an_incomplete_service_block_names_the_key_it_is_missing(service: types.ModuleType, missing: str) -> None:
    setup = openai_setup()
    del setup[missing]
    with pytest.raises(SystemExit, match=missing):
        service.from_environ(setup)


def test_a_key_variable_that_is_not_set_fails_before_any_agent_starts(service: types.ModuleType) -> None:
    """A whole setup running against a 401 for its wall clock is the failure this check exists for."""
    setup = openai_setup()
    del setup["OPENAI_API_KEY"]
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        service.from_environ(setup)


@pytest.mark.parametrize(
    ("names", "values"),
    [
        pytest.param("RESEARCH_KEY,RESEARCH_KEY_0", ("k" * 12, "k" * 12), id="two_names_one_key"),
        pytest.param("RESEARCH_KEY_0,RESEARCH_KEY_0", ("k" * 12, "k" * 12), id="one_name_twice"),
    ],
)
def test_a_key_serves_one_slot_only(service: types.ModuleType, names: str, values: tuple[str, str]) -> None:
    """Two slots on one key halve neither its load nor its rate limit; the setup is refused, the value unnamed."""
    setup = openai_setup(
        INFERENCE_SERVICE_KEY_ENV=names,
        RESEARCH_KEY=values[0],
        RESEARCH_KEY_0=values[1],
    )
    with pytest.raises(SystemExit, match="same key as RESEARCH_KEY") as refusal:
        service.from_environ(setup)
    assert "k" * 12 not in str(refusal.value)


# the wire shape decides what may run against it


@pytest.mark.parametrize(
    ("setup", "harness"),
    [
        # mini-SWE speaks /v1/chat/completions; against a Messages-only service every request 404s, and the setup burns
        # its wall clock discovering that.
        pytest.param(anthropic_setup, "miniswe", id="anthropic_shaped_service_refuses_an_openai_runner"),
    ],
)
def test_a_service_refuses_a_harness_that_speaks_the_other_wire_shape(
    service: types.ModuleType, run_config: RunFileWriter, setup: Callable[..., dict[str, str]], harness: str
) -> None:
    run_config({"agent.harness": harness})
    with pytest.raises(SystemExit, match=harness):
        service.from_environ(setup())


def test_the_exporting_step_reads_the_harness_the_launcher_shell_no_longer_exports(
    tmp_path: pathlib.Path,
) -> None:
    """# Reproducer: run_cluster.sh evals its run file as ``declare -r +x``, which takes the setup's harness out of
    the environment, so a mini-SWE setup on an OpenAI service was proxied as a claude one."""
    run = write_run_file({"agent.harness": "miniswe"})
    script = (
        f'eval "$({sys.executable} -m hpcagent_bench.run_file shell {run})"\n'
        f"{sys.executable} {CLUSTER_DIR / 'inference_service.py'} --export\n"
    )
    env = {**os.environ, **openai_setup(), "HPCAGENT_BENCH_AGENT_HARNESS": "miniswe", config.RUN_ENV: str(run)}
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env=env)
    assert "INFERENCE_SERVICE_PROXIES=0\n" in done.stdout


def test_meta_serves_both_shapes_so_the_setup_chooses(service: types.ModuleType, run_config: RunFileWriter) -> None:
    """Muse Spark answers on both surfaces; the setup's declared shape is what picks one."""
    assert service.from_environ(muse_setup()).api == service.Api.ANTHROPIC
    run_config({"agent.harness": "miniswe"})
    assert service.from_environ(muse_setup(INFERENCE_SERVICE_API="openai")).api == service.Api.OPENAI


@pytest.mark.parametrize(("auth", "sent"), [("x-api-key", None), ("bearer", {"Authorization", "x-api-key"})])
def test_a_proxy_authenticates_as_its_anthropic_service_takes_the_key(auth: str, sent: set[str] | None) -> None:
    """LiteLLM knows an Anthropic key as x-api-key alone, a gateway that takes a bearer key refuses that, and
    api.anthropic.com answers a bearer-plus-key pairing with 401."""
    written = yaml.safe_load(node.service_config("m", "anthropic", "https://gw/v1", 0, auth))
    headers = written["model_list"][0]["litellm_params"].get("extra_headers")
    assert (headers if headers is None else set(headers)) == sent


# the key travels by NAME, never by value


def test_the_shell_block_is_shell_safe_and_holds_no_key(service: types.ModuleType) -> None:
    """The launcher evals this block, so a value must never be able to become shell code -- and the key is not in it
    at all, only the name of the variable holding it."""
    # run_cluster.sh copies the key by indirection (``${!INFERENCE_KEY_ENV}``), so the secret never passes through this
    # process, its stdout, or the eval that reads it.
    exported = service.launcher_env(service.from_environ(openai_setup()))
    assert exported["INFERENCE_KEY_ENV"] == "OPENAI_API_KEY"
    assert all(SECRET not in value for value in exported.values())
    block = service.shell_block(service.launcher_env(service.from_environ(muse_setup())))
    assert SECRET not in block
    assert "VLLM_SERVED_MODEL=muse-spark-1.3-contributor" in block
    assert "VLLM_MASTER_HOST=''" in block
    injected = service.shell_block({"VLLM_SERVED_MODEL": "a; rm -rf $HOME"})
    assert injected == "VLLM_SERVED_MODEL='a; rm -rf $HOME'"


@pytest.mark.usefixtures("miniswe")
def test_a_tls_service_under_a_closed_agent_network_is_refused_at_launch_with_the_override(
    service: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    run_config: RunFileWriter,
) -> None:
    """The default agent network (``agent.network: none``) relays plain http endpoints only. A hosted service is
    https, so its agents would have no model: the launcher says so on the batch host, with the line that opens it."""
    setup = openai_setup()
    closed = {**setup, config.RUN_ENV: str(run_config({"agent.network": "none"}))}
    with pytest.raises(SystemExit) as refused:
        service.check_network(service.from_environ(setup), closed)
    message = str(refused.value)
    assert "'https://api.openai.com/v1'" in message
    assert "agent.network=none gives each agent a network of its own" in message
    assert "add the one line agent.network: open to its experiment file" in message
    assert message.endswith("Refusing to launch.")
    opened = {**setup, config.RUN_ENV: str(run_config({"agent.network": "open"}))}
    service.check_network(service.from_environ(setup), opened)
    gateway = {**closed, "INFERENCE_SERVICE_BASE_URL": "http://gw:4000/v1"}
    service.check_network(service.from_environ(gateway), gateway)
    # The flag the launcher passes; a setup that serves its own model is not asked.
    for name in [key for key in os.environ if key.startswith("INFERENCE_")]:
        monkeypatch.delenv(name)
    run_config({"agent.network": "none"})
    assert service.main(["--check-network"]) == 0
    for key, value in setup.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit, match="Refusing to launch"):
        service.main(["--check-network"])
    run_config({"agent.network": "open"})
    assert service.main(["--check-network"]) == 0
    assert capsys.readouterr().out == ""


def test_the_launcher_checks_the_agent_network_before_it_exports_the_service(service: types.ModuleType) -> None:
    """Static: ``eval "$(... --export)"`` does not stop the script when the command fails, so the refusal has to be
    on a line that ends in ``|| exit 1``."""
    script = (CLUSTER_DIR / "run_cluster.sh").read_text(encoding="utf-8").replace("\\\n", " ")
    checks = [line for line in script.splitlines() if "--check-network" in line and "inference_service.py" in line]
    assert len(checks) == 1
    assert checks[0].rstrip().endswith("|| exit 1")
    assert "--check-model" in checks[0]
    assert "--export)" in checks[0]


# provenance


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        pytest.param(
            muse_setup(),
            {
                "source": "service",
                "provider": "meta",
                "model": "muse-spark-1.3-contributor",
                "tier": "contributor",
                "api": "anthropic",
                "base_url": "https://api.meta.ai/v1",
                "key_env": "GATEWAY_API_KEY",
            },
            id="service",
        ),
        pytest.param(
            {
                "INFERENCE_ENGINE": "sglang",
                "INFERENCE_CE_ENV": "hpcagent-bench-sglang-mi300-latest",
                "VLLM_MODEL": "Qwen/Q",
            },
            {
                "source": "node",
                "engine": "sglang",
                "ce_env": "hpcagent-bench-sglang-mi300-latest",
                "model": "Qwen/Q",
            },
            id="server",
        ),
    ],
)
def test_the_run_records_the_provider_model_and_tier(
    service: types.ModuleType, tmp_path: pathlib.Path, setup: dict[str, str], expected: dict[str, str]
) -> None:
    """Which service answered, at which tier, is the service setup's counterpart to the engine and image a server
    setup records -- without it a contributor-tier run is indistinguishable from a standard-tier one in the
    archive."""
    service.record(tmp_path, setup)
    written = json.loads((tmp_path / service.RECORD_NAME).read_text(encoding="utf-8"))
    assert {key: written[key] for key in expected} == expected


# fake services: the request a service setup actually sends, and what its usage folds to


class RecordingHandler(http.server.BaseHTTPRequestHandler):
    """Base for the two fake services: records the last request and answers a canned body."""

    seen: ClassVar[dict[str, object]] = {}
    body: ClassVar[dict[str, object]] = {}
    required: ClassVar[tuple[str, ...]] = ()
    path_wanted: ClassVar[str] = "/"

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        headers = {name.lower(): value for name, value in self.headers.items()}
        type(self).seen = {"path": self.path, "headers": headers, "payload": payload}
        missing = [header for header in type(self).required if not self.headers.get(header)]
        if missing or self.path != type(self).path_wanted:
            self.send_response(400)
            self.end_headers()
            return
        encoded = json.dumps(type(self).body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 -- the overridden method's own signature
        return


class FakeOpenAIService(RecordingHandler):
    """``POST /v1/chat/completions``, refusing anything without a bearer key."""

    required = ("Authorization",)
    path_wanted = "/v1/chat/completions"
    body: ClassVar[dict[str, object]] = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 400,
            "total_tokens": 1400,
            "prompt_tokens_details": {"cached_tokens": 900},
            "completion_tokens_details": {"reasoning_tokens": 250},
        },
    }


class FakeAnthropicService(RecordingHandler):
    """``POST /v1/messages``, refusing anything without the key header and the version header."""

    required = ("x-api-key", "anthropic-version")
    path_wanted = "/v1/messages"
    body: ClassVar[dict[str, object]] = {
        "content": [{"type": "text", "text": "ok"}],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 400,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 50,
        },
    }


@pytest.fixture(name="fake_openai")
def fake_openai_fixture() -> Iterator[tuple[str, type[FakeOpenAIService]]]:
    yield from serve(FakeOpenAIService)


@pytest.fixture(name="fake_anthropic")
def fake_anthropic_fixture() -> Iterator[tuple[str, type[FakeAnthropicService]]]:
    yield from serve(FakeAnthropicService)


def serve(handler: type[RecordingHandler]) -> Iterator[tuple[str, type[RecordingHandler]]]:
    handler.seen = {}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class FakeUsage(pydantic.BaseModel):
    """What the Anthropic SDK hands :func:`anthropic_usage`: its ``Usage``, a pydantic model of the counters."""

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int


@pytest.mark.usefixtures("miniswe")
def test_an_openai_service_setup_sends_its_key_and_its_model(
    service: types.ModuleType, runner_common: types.ModuleType, fake_openai: tuple[str, type[FakeOpenAIService]]
) -> None:
    """The endpoint, the model name and the key all come from the resolved service block, and the fake refuses a
    request that carries no bearer key at all."""
    root, handler = fake_openai
    setup = openai_setup(INFERENCE_SERVICE_BASE_URL=f"{root}/v1")
    exported = service.launcher_env(service.from_environ(setup))
    body = http_chat_json(
        f"{exported['VLLM_BASE_URL']}/chat/completions",
        {"model": exported["VLLM_SERVED_MODEL"], "messages": [{"role": "user", "content": "hi"}]},
        {"Authorization": f"Bearer {setup[exported['INFERENCE_KEY_ENV']]}"},
        10.0,
        "fake service unreachable",
    )
    assert handler.seen["headers"]["authorization"] == f"Bearer {SECRET}"
    assert handler.seen["payload"]["model"] == "gpt-6-astra"
    # The four counts the token watcher sums are disjoint and account for the whole call.
    line = runner_common.openai_usage(body["usage"])
    assert line == {"input": 100, "cached_input": 900, "output": 150, "reasoning": 250}
    assert sum(line.values()) == body["usage"]["total_tokens"]


def test_an_anthropic_service_setup_sends_the_key_header_the_launcher_chose(
    service: types.ModuleType, fake_anthropic: tuple[str, type[FakeAnthropicService]]
) -> None:
    """The fake rejects a request missing either the key header or the version header, so reaching it at all proves
    the setup's auth choice matches the service's."""
    root, handler = fake_anthropic
    setup = anthropic_setup(INFERENCE_SERVICE_BASE_URL=f"{root}/v1")
    resolved = service.from_environ(setup)
    exported = service.launcher_env(resolved)
    body = http_chat_json(
        f"{messages_url(exported['VLLM_BASE_URL'])}",
        {"model": exported["VLLM_SERVED_MODEL"], "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        {AUTH_HEADERS[resolved.auth.text]: SECRET, "anthropic-version": ANTHROPIC_VERSION},
        10.0,
        "fake service unreachable",
    )
    assert handler.seen["headers"]["x-api-key"] == SECRET
    assert handler.seen["payload"]["model"] == "claude-fable-5-1"
    # The Messages API reports the prompt as three disjoint counts; the fold must keep all three.
    folded = anthropic_usage(FakeUsage(**body["usage"]))
    assert folded.input_tokens == 1050
    assert folded.cached_tokens == 900
    assert folded.cache_creation_tokens == 50
    assert folded.output_tokens == 400


def test_the_muse_spark_setup_reaches_metas_messages_surface_with_a_bearer_key(
    service: types.ModuleType, fake_anthropic: tuple[str, type[FakeAnthropicService]]
) -> None:
    """Meta's Messages endpoint takes the same wire format behind a bearer key rather than x-api-key, which is why
    the auth spelling is per service and not per shape."""
    root, handler = fake_anthropic
    resolved = service.from_environ(muse_setup(INFERENCE_SERVICE_BASE_URL=f"{root}/v1"))
    assert AUTH_HEADERS[resolved.auth.text] == "Authorization"
    exported = service.launcher_env(resolved)
    http_chat_json(
        messages_url(exported["VLLM_BASE_URL"]),
        {"model": exported["VLLM_SERVED_MODEL"], "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        {"Authorization": f"Bearer {SECRET}", "x-api-key": SECRET, "anthropic-version": ANTHROPIC_VERSION},
        10.0,
        "fake service unreachable",
    )
    assert handler.seen["headers"]["authorization"] == f"Bearer {SECRET}"
    assert handler.seen["payload"]["model"] == "muse-spark-1.3-contributor"


def test_a_service_setup_writes_no_key_into_the_usage_file(
    service: types.ModuleType, runner_common: types.ModuleType, tmp_path: pathlib.Path
) -> None:
    """The three files a run leaves behind -- provenance, usage, the staged setup env -- are the ones an archive
    keeps, so none of them may carry the key."""
    usage = runner_common.UsageLog(path=tmp_path / "usage.jsonl")
    usage.append(runner_common.openai_usage(FakeOpenAIService.body["usage"]))
    service.record(tmp_path, openai_setup())
    for name in ("usage.jsonl", service.RECORD_NAME):
        assert SECRET not in (tmp_path / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["oss120bgateway"])
def test_every_example_setup_resolves_when_its_key_is_set(
    service: types.ModuleType, run_config: RunFileWriter, name: str
) -> None:
    """Each shipped example must be a WORKING setup, not a template: reading its env plus the one variable it names
    has to produce a resolved service."""
    text = rendered(f"experiment:{name}")
    setup = dict(line.split("=", 1) for line in text.splitlines() if line and not line.startswith("#") and "=" in line)
    setup = {key: value.strip('"') for key, value in setup.items()}
    setup[setup["INFERENCE_SERVICE_KEY_ENV"]] = SECRET
    resolved = service.from_environ(setup)
    assert resolved.tier
    assert SECRET not in service.shell_block(service.launcher_env(resolved))
    # A hosted example launches as shipped: isolated agents reach its https endpoint through the proxies.
    service.check_network(resolved, {**setup, config.RUN_ENV: str(run_config({"agent.network": "none"}))})


def test_a_service_setup_never_leaks_its_key_into_the_staged_setup_env() -> None:
    """The setup env is copied into the run tree and read by every role; the key is named there, not written there,
    so rotating it never means editing a committed file."""
    text = rendered("experiment:oss120bgateway")
    assert "GATEWAY_API_KEY=" not in text.replace("INFERENCE_SERVICE_KEY_ENV=GATEWAY_API_KEY", "")
    # The LiteLLM proxy config outlives the job, so it names the variable for LiteLLM to read, never its value.
    config = yaml.safe_load(node.replica_config("alias", "served", ["http://n0:8000/v1"], keyed=True))
    assert config["model_list"][0]["litellm_params"]["api_key"] == "os.environ/VLLM_API_KEY"


@pytest.mark.usefixtures("miniswe")
def test_an_unreachable_service_fails_loudly(service: types.ModuleType) -> None:
    """A closed port must raise rather than return an empty body an agent would treat as a reply."""
    setup = openai_setup(INFERENCE_SERVICE_BASE_URL="http://127.0.0.1:1/v1")
    exported = service.launcher_env(service.from_environ(setup))
    with pytest.raises(RuntimeError, match="unreachable"):
        http_chat_json(f"{exported['VLLM_BASE_URL']}/chat/completions", {}, {}, 2.0, "service unreachable")


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        (["a", "fx/openai/gpt-oss-120b"], None),
        (["fx/openai/gpt-oss-120b-mini"], "does not list fx/openai/gpt-oss-120b among its 1 models"),
        ([], "among its 0 models"),
    ],
)
def test_a_service_setup_launches_only_when_its_exact_model_is_listed(
    service: types.ModuleType, ids: list[str], reason: str | None
) -> None:
    """A near name (the mini variant) is another model: the identifier must match exactly."""
    listing = service.ModelList.model_validate({"object": "list", "data": [{"id": i, "object": "model"} for i in ids]})
    got = service.missing_model(listing, "fx/openai/gpt-oss-120b")
    assert got == reason if reason is None else reason in str(got)


def test_every_model_the_claude_cli_picks_itself_is_pinned_to_the_setup_model(service: types.ModuleType) -> None:
    """Unpinned, the CLI's side requests name a Claude model; a router answers that with a model the setup never
    declared, which on OpenRouter is billed."""
    text = rendered("experiment:oss120bgateway")
    setup = dict(line.split("=", 1) for line in text.splitlines() if line and not line.startswith("#") and "=" in line)
    setup = {key: value.strip('"') for key, value in setup.items()}
    setup[setup["INFERENCE_SERVICE_KEY_ENV"]] = SECRET
    exported = service.launcher_env(service.from_environ(setup))
    assert {name: exported.get(name) for name in service.CLAUDE_MODEL_PINS} == dict.fromkeys(
        service.CLAUDE_MODEL_PINS, setup["INFERENCE_SERVICE_MODEL"]
    )


def test_the_launcher_exports_every_pinned_model_variable(service: types.ModuleType) -> None:
    """Static: an assigned-but-unexported pin never reaches the agents."""
    script = (CLUSTER_DIR / "run_cluster.sh").read_text(encoding="utf-8")
    branch = script[script.index('if [[ "${INFERENCE_SOURCE}" == "service" ]]; then') :]
    branch = branch[: branch.index("\nelif ")]
    exports = " ".join(line for line in branch.replace("\\\n", " ").splitlines() if "export" in line)
    for name in service.CLAUDE_MODEL_PINS:
        assert name in exports, name


# pool servers (launch_fused.sbatch FUSED_REASSIGN)


def pool_server_env(run_id: str, replicas: str, model: str = "openai/gpt-oss-120b") -> dict[str, str]:
    """What serve-only.sbatch SERVE_POOL=<pool> passes once its replicas answered."""
    return {
        "HPCAGENT_BENCH_RUN_ID": run_id,
        "VLLM_REPLICA_URLS": replicas,
        "VLLM_SERVED_MODEL": "oss120b",
        "VLLM_MODEL": model,
        "INFERENCE_CE_ENV": "vllm-0.21",
    }


def test_a_pool_setup_reaches_every_replica_of_every_live_server(
    service: types.ModuleType, tmp_path: pathlib.Path
) -> None:
    """Two servers in the pool: the setup's endpoint list is all their replicas, and it starts no server of its own."""
    service.write_pool_server(tmp_path, pool_server_env("901", "http://n1:8000/v1,http://n1:8001/v1"))
    service.write_pool_server(tmp_path, pool_server_env("905", "http://n4:8000/v1"))
    setup = {"INFERENCE_SOURCE": "pool", "INFERENCE_POOL_DIR": str(tmp_path), "VLLM_MODEL": "openai/gpt-oss-120b"}
    exported = service.pool_launcher_env({**setup, "INFERENCE_NODES": "0"})
    assert exported["VLLM_REPLICA_URLS"] == "http://n1:8000/v1,http://n1:8001/v1,http://n4:8000/v1"
    assert exported["VLLM_SERVED_MODEL"] == "oss120b"
    with pytest.raises(SystemExit, match="INFERENCE_NODES=0"):
        service.pool_launcher_env({**setup, "INFERENCE_NODES": "1"})
    assert service.provenance(setup).source is service.Source.POOL


@pytest.mark.parametrize("case", ["empty", "another-checkpoint"])
def test_an_empty_pool_is_refused(service: types.ModuleType, tmp_path: pathlib.Path, case: str) -> None:
    """A row records the setup's model; a server in the pool that serves another one would make that record false."""
    if case == "empty":
        with pytest.raises(SystemExit, match="no live server"):
            service.pool_launcher_env({"INFERENCE_POOL_DIR": str(tmp_path), "INFERENCE_NODES": "0"})
    else:
        service.write_pool_server(tmp_path, pool_server_env("901", "http://n1:8000/v1", model="Qwen/Qwen3.8-235B"))
        with pytest.raises(SystemExit, match="refusing to record it"):
            service.pool_servers(tmp_path, "openai/gpt-oss-120b")


@pytest.mark.usefixtures("miniswe")
@pytest.mark.parametrize(("refusals", "refused"), [((429, 503), False), ((401,), True)])
def test_a_throttled_service_is_asked_again_and_a_refused_key_ends_the_launch(
    service: types.ModuleType, refusals: tuple[int, ...], refused: bool
) -> None:
    """A 429 or 5xx on the model list is waited out (user 12-01: never cancel on throttling); a 401 refuses."""
    answers = list(refusals)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802  # the stdlib's handler name
            code = answers.pop(0) if answers else 200
            body = json.dumps({"data": [{"id": "gpt-6-astra"}]}).encode() if code == 200 else b"{}"
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802  # the stdlib's handler name
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            del args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    waits: list[float] = []
    setup = openai_setup(INFERENCE_SERVICE_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1")
    try:
        if refused:
            with pytest.raises(SystemExit, match="no key opens gpt-6-astra .*OPENAI_API_KEY: cannot list the models"):
                service.check_model(service.from_environ(setup), setup, sleep=waits.append)
        else:
            service.check_model(service.from_environ(setup), setup, sleep=waits.append)
    finally:
        server.shutdown()
    assert waits == ([] if refused else [30.0, 60.0])
