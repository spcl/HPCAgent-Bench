#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Network-free test for hpcagent_bench/harness/judge_web_search.py."""

import json
import os
import subprocess
import sys
import threading
import types
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest
from hpcagent_agent import run_config as agent_run_config

from hpcagent_bench import config, paths
from tests.conftest import RunFileWriter

ROOT = paths.ROOT
TOOL = ROOT / "hpcagent_bench" / "harness" / "judge_web_search.py"


def load_web_search() -> types.ModuleType:
    """The module ``hpcagent_bench/cluster/judge_service.py`` imports, so
    ``isinstance(exc, web_search.NotProvisionedError)`` checks the same class the router would catch."""
    from hpcagent_bench.harness import judge_web_search

    return judge_web_search


class FakeHandler(BaseHTTPRequestHandler):
    serpapi_payload: ClassVar[dict[str, Any]] = {
        "organic_results": [
            {
                "title": "Crawl4AI docs",
                "link": "https://example.test/crawl4ai",
                "snippet": "AsyncWebCrawler converts pages to markdown.",
            },
            {
                "title": "vLLM docs",
                "link": "https://example.test/vllm",
                "snippet": "vLLM serves OpenAI-compatible chat completions.",
            },
        ]
    }
    llm_payload: ClassVar[dict[str, Any]] = {
        "choices": [
            {
                "message": {
                    "content": "Use AsyncWebCrawler to collect markdown, then summarize with vLLM.\n\nSources:\n- https://example.test/crawl4ai"
                }
            }
        ]
    }

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/search.json"):
            self._json(self.serpapi_payload)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert body["model"] == "fake-vllm"
            assert "messages" in body
            self._json(self.llm_payload)
            return
        self.send_error(404)

    def _json(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def answered_through_fakes(run_config: RunFileWriter) -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    # The endpoint is the launcher's (env); the model a setup names wins over it.
    run = run_config(
        {"websearch.serpapi_url": f"http://127.0.0.1:{port}/search.json", "websearch.llm.model": "fake-vllm"}
    )
    env = os.environ.copy()
    env.update(
        {
            agent_run_config.RUN_ENV: str(run),
            "SERPAPI_API_KEY": "fake",
            "WEBSEARCH_LLM_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "WEBSEARCH_LLM_MODEL": "the-jobs-own-model",
            "WEBSEARCH_FAKE_CRAWL_JSON": json.dumps(
                {
                    "https://example.test/crawl4ai": "Crawl4AI provides AsyncWebCrawler and markdown output.",
                    "https://example.test/vllm": "vLLM has OpenAI-compatible chat completions endpoints.",
                }
            ),
        }
    )

    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--query",
                "How should web search work?",
                "--max-results",
                "2",
                "--max-pages",
                "2",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()

    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        return proc.returncode

    payload = json.loads(proc.stdout)
    assert payload["query"] == "How should web search work?"
    assert "AsyncWebCrawler" in payload["answer"]
    assert len(payload["search_results"]) == 2
    assert len(payload["crawled_pages"]) == 2
    assert payload["crawled_pages"][0]["success"] is True
    print("web_search fake SerpAPI/vLLM test passed")
    return 0


def test_web_search_tool_answers_via_fake_serpapi_crawl_and_llm(run_config: RunFileWriter) -> None:
    """hpcagent_bench/harness/judge_web_search.py end to end, against a local fake HTTP server."""
    assert answered_through_fakes(run_config) == 0


#: Every ``experiments/.env.*`` ships this empty (98/98 setups), so this is the config every experiment setup actually
#: runs search under today.
UNPROVISIONED_ENV = {"SERPAPI_API_KEY": "", "WEBSEARCH_LLM_BASE_URL": "", "WEBSEARCH_LLM_MODEL": ""}


@pytest.mark.parametrize(
    ("setting", "call"),
    [
        pytest.param(
            UNPROVISIONED_ENV,
            lambda ws: ws.call_serpapi("how do I use crawl4ai", config.current().websearch.serpapi_url, 3, 5.0),
            id="serpapi-key",
        ),
        # The LLM synthesis leg is provisioning too: a setup with a SerpAPI key but no configured judge-local LLM is
        # just as unprovisioned as one with neither.
        pytest.param(
            {"WEBSEARCH_LLM_BASE_URL": "", "WEBSEARCH_LLM_MODEL": "fake-model"},
            lambda ws: ws.call_llm("query", [], config.current().websearch.llm, 5.0),
            id="llm-base-url",
        ),
        pytest.param(
            {"WEBSEARCH_LLM_BASE_URL": "http://127.0.0.1:1/v1", "WEBSEARCH_LLM_MODEL": ""},
            lambda ws: ws.call_llm("query", [], config.current().websearch.llm, 5.0),
            id="llm-model",
        ),
    ],
)
def test_missing_serpapi_key_raises_not_provisioned_not_a_bare_runtime_error(
    monkeypatch: pytest.MonkeyPatch, setting: dict[str, str], call: Callable[[types.ModuleType], object]
) -> None:
    """``hpcagent_bench/cluster/judge_service.py`` tells a 'never configured' 503 apart from a 'this call failed' 502
    by ``isinstance(exc, NotProvisionedError)``."""
    web_search = load_web_search()
    for key, value in setting.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(web_search.NotProvisionedError):
        call(web_search)
    # It IS a RuntimeError too: main()'s existing except clause must keep catching it.
    with pytest.raises(RuntimeError):
        call(web_search)


def test_a_real_search_failure_is_still_a_plain_runtime_error(
    monkeypatch: pytest.MonkeyPatch, run_config: RunFileWriter
) -> None:
    """The distinction only means something if a genuine failure of a PROVISIONED search does NOT also raise
    ``NotProvisionedError`` -- else every 502 would misreport as a 503."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original_payload = FakeHandler.serpapi_payload
    try:
        FakeHandler.serpapi_payload = {"organic_results": []}
        web_search = load_web_search()
        monkeypatch.setenv("SERPAPI_API_KEY", "fake")
        run_config({"websearch.serpapi_url": f"http://127.0.0.1:{server.server_address[1]}/search.json"})
        monkeypatch.setenv("WEBSEARCH_LLM_BASE_URL", "http://127.0.0.1:1/v1")
        monkeypatch.setenv("WEBSEARCH_LLM_MODEL", "fake-model")
        with pytest.raises(RuntimeError) as excinfo:
            web_search.run_web_search("query", config.current().websearch, max_results=3, timeout=5.0)
        assert not isinstance(excinfo.value, web_search.NotProvisionedError)
    finally:
        FakeHandler.serpapi_payload = original_payload
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("setting", "cause"),
    [
        # A hand-run debugging path, same contract as the service: the distinction travels into the JSON error body, not
        # just the exit code.
        pytest.param(UNPROVISIONED_ENV, "not_provisioned", id="not-provisioned"),
        pytest.param({agent_run_config.RUN_ENV: "/nonexistent/run.json"}, None, id="bad-setting"),
    ],
)
def test_cli_marks_a_not_provisioned_refusal_with_a_cause(setting: dict[str, str], cause: str | None) -> None:
    env = os.environ.copy()
    env.update(setting)
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--query", "anything"], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 2, proc.stderr
    body = json.loads(proc.stderr)
    assert body["ok"] is False
    if cause is not None:
        assert body["cause"] == cause


def test_a_failed_crawl_batch_is_refused_naming_the_pages_not_retried_page_by_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    ws = load_web_search()
    calls: list[str] = []

    class Crawler:
        def __init__(self, config: object) -> None:
            pass

        async def __aenter__(self) -> "Crawler":
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        def arun_many(self, urls: list[str], config: object) -> object:
            raise ConnectionError("browser died")

        async def arun(self, url: str, config: object) -> object:
            calls.append(url)
            raise AssertionError("the batch failure was retried page by page")

    def anything(*args: object, **kwargs: object) -> object:
        return None

    stub = types.SimpleNamespace(
        AsyncWebCrawler=Crawler,
        BrowserConfig=anything,
        CacheMode=types.SimpleNamespace(BYPASS=0),
        CrawlerRunConfig=anything,
        BM25ContentFilter=anything,
        DefaultMarkdownGenerator=anything,
    )
    for name in ("crawl4ai", "crawl4ai.content_filter_strategy", "crawl4ai.markdown_generation_strategy"):
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.delenv("WEBSEARCH_FAKE_CRAWL_JSON", raising=False)
    results = [ws.SearchResult(title="t", url="https://example.test/a", snippet="s")]
    with pytest.raises(
        RuntimeError, match=r"Crawl4AI failed on 1 page\(s\) \(https://example.test/a\): ConnectionError"
    ):
        asyncio.run(ws.crawl_with_crawl4ai(results, "q", 1, 100, config.current().websearch))
    assert calls == []
