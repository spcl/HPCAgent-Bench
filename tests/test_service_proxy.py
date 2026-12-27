# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The key-slot proxy that an agent node starts for a proxied service, run for real: the pinned LiteLLM, the
launcher's own config, one Anthropic-format tool call through it."""

import collections.abc
import contextlib
import http.server
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import tomllib
import urllib.error
import urllib.request

import pytest
from hpcagent_agent import node

from hpcagent_bench import paths

LIVE_KEY_ENV = "SWISSAI_API_KEY"
#: What the claude CLI names its session with, and what some Anthropic gateways route by.
SESSION_HEADER = "x-claude-code-session-id"
#: The upstream replies the mock replays, one file per path LiteLLM calls.
FIXTURES = paths.ROOT / "tests" / "data" / "service_proxy"
LIVE_BASE_URL = os.environ.get("SWISSAI_BASE_URL", "")
LIVE_MODEL = os.environ.get("SWISSAI_MODEL", "fx/openai/gpt-oss-120b")
#: The Anthropic-format request every case sends: one tool, one instruction to call it.
ADD_REQUEST = {
    "max_tokens": 512,
    "tools": [
        {
            "name": "add",
            "description": "Add two integers.",
            "input_schema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        }
    ],
    "messages": [{"role": "user", "content": "Use the add tool to add 17 and 25."}],
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def launcher_config(model: str, base_url: str, slot: int, api: str = "openai") -> str:
    """The slot config exactly as an agent node writes it."""
    return node.service_config(model, api, base_url, slot, "bearer")


def proxy_command() -> list[str]:
    """The pinned proxy stack of the judge-proxy group, the versions the images install."""
    pins = tomllib.loads((paths.ROOT / "pyproject.toml").read_text())["dependency-groups"]["judge-proxy"]
    uv = shutil.which("uv")
    assert uv is not None, "uv runs the pinned LiteLLM"
    litellm = next(pin for pin in pins if pin.startswith("litellm"))
    extras = [arg for pin in pins if pin != litellm for arg in ("--with", pin)]
    return [uv, "tool", "run", "--from", litellm, *extras, "litellm"]


@contextlib.contextmanager
def slot_proxy(
    tmp_path: pathlib.Path, model: str, base_url: str, upstream_key: str, api: str = "openai"
) -> collections.abc.Iterator[tuple[str, str]]:
    """Start key slot 0's proxy as the launcher does; yield its URL and master key."""
    master_key = f"sk-proxy-{secrets.token_hex(24)}"
    config = tmp_path / "litellm-k0.yaml"
    config.write_text(launcher_config(model, base_url, 0, api))
    port = free_port()
    keys = {
        f"{node.UPSTREAM_KEY_PREFIX}0": upstream_key,
        f"{node.UPSTREAM_AUTHORIZATION_PREFIX}0": f"Bearer {upstream_key}",
    }
    environ = {**os.environ, **keys, "VLLM_API_KEY": master_key}
    log = (tmp_path / "litellm-k0.log").open("w")
    proxy = subprocess.Popen(
        [*proxy_command(), "--config", str(config), "--host", "127.0.0.1", "--port", str(port)],
        env=environ,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 300
        while True:
            assert proxy.poll() is None, f"the proxy exited: {(tmp_path / 'litellm-k0.log').read_text()[-2000:]}"
            assert time.monotonic() < deadline, "the proxy did not come up in 300 s"
            with contextlib.suppress(OSError):
                urllib.request.urlopen(f"{url}/health/liveliness", timeout=5).close()
                break
            time.sleep(1)
        yield url, master_key
    finally:
        proxy.terminate()
        proxy.wait(timeout=30)
        log.close()


def messages(
    url: str, model: str, token: str | None, extra: dict[str, object] | None = None, session: str = ""
) -> tuple[int, dict[str, object]]:
    headers = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
    if session:
        headers[SESSION_HEADER] = session
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps({"model": model, **ADD_REQUEST, **(extra or {})}).encode()
    request = urllib.request.Request(f"{url}/v1/messages", data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=180) as answer:
            return int(answer.status), json.loads(answer.read())
    except urllib.error.HTTPError as refused:
        return int(refused.code), {}


def tool_inputs(reply: dict[str, object]) -> list[object]:
    content = reply.get("content")
    assert isinstance(content, list), reply
    return [block["input"] for block in content if isinstance(block, dict) and block.get("type") == "tool_use"]


def assert_no_key_in(directory: pathlib.Path, key: str) -> None:
    holders = [path.name for path in directory.iterdir() if path.is_file() and key in path.read_text(errors="replace")]
    assert not holders, f"the key is written to {holders}"


def fixture_name(path: str) -> str:
    """The fixture file of an upstream path: ``/v1/chat/completions`` is ``chat-completions.json``."""
    return path.removeprefix("/v1/").strip("/").replace("/", "-") + ".json"


class MockService(http.server.BaseHTTPRequestHandler):
    """An OpenAI-format service that replays the recorded reply of each path LiteLLM calls (FIXTURES) and answers a
    path without one with 404, so a LiteLLM that changes its upstream call fails here first."""

    seen: list[tuple[str, str]] = []
    bodies: list[dict[str, object]] = []

    def do_POST(self) -> None:  # noqa: N802 -- the name http.server dispatches to
        MockService.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        MockService.seen.append((self.path, self.headers.get("Authorization", "")))
        fixture = FIXTURES / fixture_name(self.path)
        recorded = json.loads(fixture.read_text()) if fixture.is_file() else {"status": 404, "body": {}}
        body = json.dumps(recorded["body"]).encode()
        self.send_response(int(recorded["status"]))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 -- the signature http.server calls
        del format, args


class RecordingRelay(http.server.BaseHTTPRequestHandler):
    """Forwards the proxy's upstream calls to the live service; with ``record_into`` set, writes each JSON reply as
    the fixture MockService replays."""

    record_into: pathlib.Path | None = None

    def do_POST(self) -> None:  # noqa: N802 -- the name http.server dispatches to
        request = self.rfile.read(int(self.headers["Content-Length"]))
        forward = urllib.request.Request(
            LIVE_BASE_URL + self.path.removeprefix("/v1"),
            data=request,
            headers={
                "Content-Type": "application/json",
                "Authorization": self.headers.get("Authorization", ""),
            },
        )
        try:
            with urllib.request.urlopen(forward, timeout=300) as answer:
                status, kind, body = int(answer.status), answer.headers.get("Content-Type", ""), answer.read()
        except urllib.error.HTTPError as refused:
            status, kind, body = int(refused.code), refused.headers.get("Content-Type", ""), refused.read()
        if RecordingRelay.record_into is not None and kind.startswith("application/json"):
            (RecordingRelay.record_into / fixture_name(self.path)).write_text(
                json.dumps(
                    {
                        "source": f"recorded from {LIVE_MODEL} by the live test of tests/test_service_proxy.py",
                        "path": self.path,
                        "status": status,
                        "body": json.loads(body),
                    },
                    indent=2,
                )
                + "\n"
            )
        self.send_response(status)
        self.send_header("Content-Type", kind or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 -- the signature http.server calls
        del format, args


@contextlib.contextmanager
def serving(handler: type[http.server.BaseHTTPRequestHandler]) -> collections.abc.Iterator[str]:
    """Serve ``handler`` on a loopback port; yield its ``/v1`` base URL."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()


@pytest.mark.integration
def test_the_launcher_proxy_turns_an_openai_service_into_anthropic_tool_calls(tmp_path: pathlib.Path) -> None:
    """The pinned proxy starts on the launcher's config, refuses a caller without the job's master key, sends the
    slot's key upstream, and returns the service's tool call as an Anthropic tool_use block."""
    upstream_key = f"sk-slot0-{secrets.token_hex(8)}"
    MockService.seen = []
    with (
        serving(MockService) as base_url,
        slot_proxy(tmp_path, "mock-model", base_url, upstream_key) as (url, master_key),
    ):
        # Refused before any upstream call; LiteLLM 1.106 answers the refusal with 500, not 401.
        assert messages(url, "mock-model", None)[0] >= 400
        assert not MockService.seen
        status, reply = messages(url, "mock-model", master_key)
    assert status == 200, reply
    assert tool_inputs(reply) == [{"a": 17, "b": 25}]
    assert MockService.seen == [("/v1/chat/completions", f"Bearer {upstream_key}")]
    assert_no_key_in(tmp_path, upstream_key)


# Reproducer (never remove): the proxy sent the max of Kimi K3.1 as xhigh, which its service refuses (node.service_config)
@pytest.mark.integration
@pytest.mark.parametrize(("rung", "received"), [("xhigh", "xhigh"), ("max", "max"), ("", "medium")])
def test_the_launcher_proxy_passes_the_xhigh_rung_through(tmp_path: pathlib.Path, rung: str, received: str) -> None:
    """Regression: LiteLLM clamped the claude CLI's adaptive xhigh request to reasoning_effort high, which a Qwen3.8
    service refuses. The ladder (effort.py) picks the rung, so the service receives it. A request without one gets
    LiteLLM's own medium, which the episode's record then states (``driver_launch.claude_effort``)."""
    MockService.seen, MockService.bodies = [], []
    with (
        serving(MockService) as base_url,
        slot_proxy(tmp_path, "mock-model", base_url, "sk-slot0") as (url, master_key),
    ):
        status, reply = messages(
            url,
            "mock-model",
            master_key,
            {"thinking": {"type": "adaptive"}, **({"output_config": {"effort": rung}} if rung else {})},
        )
    assert status == 200, reply
    assert [body.get("reasoning_effort") for body in MockService.bodies] == [received]


class ThrottledService(MockService):
    """The mock service, refusing its first ``throttled`` calls with HTTP 429 and ``Retry-After: 1``."""

    throttled = 0

    def do_POST(self) -> None:  # noqa: N802 -- the name http.server dispatches to
        if ThrottledService.throttled <= 0:
            super().do_POST()
            return
        ThrottledService.throttled -= 1
        self.rfile.read(int(self.headers["Content-Length"]))
        MockService.seen.append((self.path, "429"))
        body = json.dumps({"error": {"message": "rate limited", "type": "rate_limit_error"}}).encode()
        self.send_response(429)
        self.send_header("Retry-After", "1")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def rate_limit_retries() -> int:
    """The 429 retries the launcher's slot config grants (``RateLimitErrorRetries``)."""
    retries = re.search(r"RateLimitErrorRetries: (\d+)", launcher_config("mock-model", "http://unused/v1", 0))
    assert retries is not None, "the slot config no longer bounds the rate-limit retries"
    return int(retries.group(1))


@pytest.mark.integration
@pytest.mark.parametrize("beyond", [0, 1], ids=["within-retries", "beyond-retries"])
def test_the_launcher_proxy_waits_out_throttling_only_up_to_its_retries(tmp_path: pathlib.Path, beyond: int) -> None:
    """The proxy waits Retry-After and retries a 429 as often as the config grants, so that much throttling never
    reaches the agent; one 429 more reaches the client, so no throttled request outlives its caller."""
    retries = rate_limit_retries()
    MockService.seen = []
    ThrottledService.throttled = retries + beyond
    with (
        serving(ThrottledService) as base_url,
        slot_proxy(tmp_path, "mock-model", base_url, "sk-slot0") as (url, master_key),
    ):
        status, reply = messages(url, "mock-model", master_key)
    if beyond:
        assert status == 429, reply
        assert [auth for _, auth in MockService.seen] == ["429"] * (retries + 1)
        return
    assert status == 200, reply
    assert tool_inputs(reply) == [{"a": 17, "b": 25}]
    assert [auth for _, auth in MockService.seen] == ["429"] * retries + ["Bearer sk-slot0"]


class GatewayService(http.server.BaseHTTPRequestHandler):
    """An Anthropic-format gateway: refuses a request without its session header, and answers the queued statuses first."""

    seen: list[dict[str, str]] = []
    queued: list[int] = []

    def do_POST(self) -> None:  # noqa: N802 -- the name http.server dispatches to
        self.rfile.read(int(self.headers["Content-Length"]))
        names = ("authorization", "x-api-key", SESSION_HEADER)
        GatewayService.seen.append({"path": self.path, **{name: self.headers.get(name, "") for name in names}})
        status = GatewayService.queued.pop(0) if GatewayService.queued else 200
        status = status if self.headers.get(SESSION_HEADER) else 400
        ok = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "gateway-model",
            "content": [{"type": "text", "text": "42"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "cache_read_input_tokens": 900, "output_tokens": 50},
        }
        refusal = {"type": "error", "error": {"type": "authentication_error", "message": "no"}}
        body = json.dumps(ok if status == 200 else refusal).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 -- the signature http.server calls
        del format, args


# Reproducer (never remove): the proxy sent an Anthropic gateway x-api-key alone, and after one refused request it answered
# every agent of the key with 429 for five seconds (node.service_config)
@pytest.mark.integration
def test_the_launcher_proxy_serves_an_anthropic_gateway_with_one_bearer_key(tmp_path: pathlib.Path) -> None:
    """The session header and both spellings of the key arrive, the job's own key does not, the usage comes back as sent,
    and a refused request reaches the one agent that sent it."""
    upstream_key = f"sk-slot0-{secrets.token_hex(8)}"
    GatewayService.seen, GatewayService.queued = [], [401]
    with (
        serving(GatewayService) as base_url,
        slot_proxy(tmp_path, "gateway-model", base_url, upstream_key, "anthropic") as (url, master_key),
    ):
        statuses = [messages(url, "gateway-model", master_key, session=f"s{index}")[0] for index in range(2)]
        status, reply = messages(url, "gateway-model", master_key, session="s2")
    assert (statuses, status) == ([401, 200], 200)
    assert GatewayService.seen == [
        {
            "path": "/v1/messages",
            "authorization": f"Bearer {upstream_key}",
            "x-api-key": upstream_key,
            SESSION_HEADER: f"s{index}",
        }
        for index in range(3)
    ]
    usage = reply["usage"]
    assert isinstance(usage, dict)
    assert [usage[name] for name in ("input_tokens", "cache_read_input_tokens", "output_tokens")] == [100, 900, 50]
    assert_no_key_in(tmp_path, upstream_key)


@pytest.mark.integration
@pytest.mark.skipif(
    not (os.environ.get(LIVE_KEY_ENV) and LIVE_BASE_URL),
    reason=f"live: needs {LIVE_KEY_ENV} and SWISSAI_BASE_URL in the environment",
)
def test_live_service_answers_a_tool_call_through_the_launcher_proxy(tmp_path: pathlib.Path) -> None:
    """The hosted service behind the same proxy: one tool call, then one claude CLI turn if the CLI is here."""
    key = os.environ[LIVE_KEY_ENV]
    RecordingRelay.record_into = FIXTURES if os.environ.get("SWISSAI_RECORD") else None
    with serving(RecordingRelay) as relay_url, slot_proxy(tmp_path, LIVE_MODEL, relay_url, key) as (url, master_key):
        status, reply = messages(url, LIVE_MODEL, master_key)
        RecordingRelay.record_into = None
        assert status == 200, reply
        assert tool_inputs(reply) == [{"a": 17, "b": 25}]
        claude = shutil.which("claude")
        if claude is not None:
            environ = {name: value for name, value in os.environ.items() if name != LIVE_KEY_ENV}
            environ.pop("ANTHROPIC_API_KEY", None)
            environ.update(
                {
                    "ANTHROPIC_BASE_URL": url,
                    "ANTHROPIC_AUTH_TOKEN": master_key,
                    "ANTHROPIC_MODEL": LIVE_MODEL,
                    "ANTHROPIC_SMALL_FAST_MODEL": LIVE_MODEL,
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                }
            )
            turn = subprocess.run(
                [
                    claude,
                    "--bare",
                    "--print",
                    "Run the shell command: echo smoke-ok. Then reply with its output only.",
                    "--model",
                    LIVE_MODEL,
                    "--allowedTools",
                    "Bash",
                    "--permission-mode",
                    "bypassPermissions",
                    "--output-format",
                    "json",
                ],
                cwd=tmp_path,
                env=environ,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            result = json.loads(turn.stdout)
            assert result["is_error"] is False, turn.stderr[-2000:]
            assert "smoke-ok" in str(result["result"])
    assert_no_key_in(tmp_path, key)
    assert_no_key_in(FIXTURES, key)
