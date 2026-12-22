#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Process-oriented WebSearch tool: SerpAPI, Crawl4AI and an OpenAI-compatible LLM synthesis, printed as JSON.
Standard library only at import: the tools image loads this file by path with nothing on ``sys.path``. The settings
are the ``websearch`` config section; the keys (``SERPAPI_API_KEY``, ``WEBSEARCH_LLM_API_KEY``) are read from the
environment."""

import argparse
import asyncio
import contextlib
import dataclasses
import inspect
import json
import os
import pathlib
import sys
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncIterable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

__all__ = [
    "MAX_CHARS_PER_PAGE",
    "CrawledPage",
    "NotProvisionedError",
    "SearchResult",
    "build_llm_messages",
    "call_llm",
    "call_serpapi",
    "collect_arun_many",
    "crawl_with_crawl4ai",
    "discover_env_file",
    "get_json",
    "load_env_file",
    "main",
    "markdown_references",
    "markdown_text",
    "post_json",
    "result_dict",
    "run_web_search",
    "search_provisioned",
]

if TYPE_CHECKING:
    from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
    from crawl4ai.models import CrawlResult

    from hpcagent_bench.config_schema import Websearch, WebsearchLlm


@dataclass(slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass(slots=True)
class CrawledPage:
    title: str
    url: str
    snippet: str
    content: str
    references: str
    success: bool
    error: str = ""


class NotProvisionedError(RuntimeError):
    """This run has no working search (a credential or endpoint was never configured): callers answer it with a
    distinct status so the agent can tell "not offered" from "broke this time"."""


#: The characters of one crawled page the answer reads.
MAX_CHARS_PER_PAGE = 6000


def load_env_file(path: pathlib.Path) -> None:
    """Set the unset environment variables a ``.env`` file assigns."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def discover_env_file(explicit: str | None) -> None:
    """Load the first ``.env`` file found: ``explicit``, the working directory, then the package parent."""
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    candidates.append(pathlib.Path.cwd() / ".env")
    candidates.append(pathlib.Path(__file__).resolve().parents[1] / ".env")
    for path in candidates:
        if path.exists():
            load_env_file(path)
            return


def post_json(
    url: str, payload: dict[str, Any], timeout: float, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    """POST ``payload`` as JSON and return the JSON answer; an HTTP error is a ``RuntimeError``."""
    data = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        with exc:
            body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def get_json(url: str, params: dict[str, str], timeout: float) -> dict[str, Any]:
    """GET ``url`` with ``params`` and return the JSON answer."""
    query = urllib.parse.urlencode(params)
    sep = "&" if "?" in url else "?"
    req = urllib.request.Request(f"{url}{sep}{query}", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def search_provisioned(serpapi_url: str) -> bool:
    """Whether this run can search: SerpAPI needs its key, a local stand-in none."""
    keyed = bool(os.environ.get("SERPAPI_API_KEY", "").strip())
    return keyed or "localhost" in serpapi_url or "127.0.0.1" in serpapi_url


def call_serpapi(query: str, serpapi_url: str, max_results: int, timeout: float) -> list[SearchResult]:
    if not search_provisioned(serpapi_url):
        raise NotProvisionedError("SERPAPI_API_KEY must be set")
    api_key = os.environ.get("SERPAPI_API_KEY", "").strip()

    payload = get_json(
        serpapi_url,
        {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "num": str(max_results),
        },
        timeout,
    )

    organic = payload.get("organic_results") or payload.get("results") or []
    results: list[SearchResult] = []
    for item in organic:
        url = str(item.get("link") or item.get("url") or "").strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=str(item.get("title") or url),
                url=url,
                snippet=str(item.get("snippet") or item.get("description") or ""),
            )
        )
        if len(results) >= max_results:
            break
    return results


def markdown_text(markdown: object) -> str:
    """The most distilled text of a page's markdown: crawl4ai's fit, cited or raw markdown, or the string itself."""
    from crawl4ai.models import MarkdownGenerationResult  # deferred: optional search stack

    if isinstance(markdown, MarkdownGenerationResult):
        return markdown.fit_markdown or markdown.markdown_with_citations or markdown.raw_markdown or ""
    return str(markdown or "")


def markdown_references(markdown: object) -> str:
    """The reference list of a page's markdown; empty for a plain string."""
    from crawl4ai.models import MarkdownGenerationResult  # deferred: optional search stack

    return markdown.references_markdown or "" if isinstance(markdown, MarkdownGenerationResult) else ""


async def collect_arun_many(
    crawler: "AsyncWebCrawler", urls: list[str], config: "CrawlerRunConfig"
) -> list["CrawlResult"]:
    """Crawl ``urls`` and collect the results, whatever form ``arun_many`` returns."""
    crawled = crawler.arun_many(urls, config=config)
    if inspect.isawaitable(crawled):
        crawled = await crawled
    if isinstance(crawled, AsyncIterable):
        return [item async for item in crawled]
    return list(crawled)


async def crawl_with_crawl4ai(
    results: Iterable[SearchResult], query: str, max_pages: int, max_chars: int, settings: "Websearch"
) -> list[CrawledPage]:
    fake = os.environ.get("WEBSEARCH_FAKE_CRAWL_JSON", "").strip()
    if fake:
        mapping = json.loads(fake)
        pages: list[CrawledPage] = []
        for result in list(results)[:max_pages]:
            content = str(mapping.get(result.url, ""))
            pages.append(
                CrawledPage(
                    result.title,
                    result.url,
                    result.snippet,
                    content[:max_chars],
                    "",
                    bool(content),
                    "" if content else "no fake crawl content for url",
                )
            )
        return pages

    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
        from crawl4ai.content_filter_strategy import BM25ContentFilter
        from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
    except Exception as exc:
        raise RuntimeError(
            "crawl4ai is required for live crawling; uv sync --extra cpu and playwright install chromium"
        ) from exc

    semaphore_count = settings.crawl_concurrency or min(max(max_pages, 1), 3)
    markdown_generator = DefaultMarkdownGenerator(
        content_filter=BM25ContentFilter(
            user_query=query,
            bm25_threshold=settings.bm25_threshold,
            language=settings.bm25_language,
        ),
        options={
            "citations": True,
            "ignore_images": True,
            "body_width": 0,
        },
    )
    run_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        markdown_generator=markdown_generator,
        page_timeout=settings.page_timeout_ms,
        check_robots_txt=settings.check_robots_txt,
        excluded_tags=["nav", "aside", "footer", "form", "script", "style"],
        semaphore_count=semaphore_count,
    )
    browser_config = BrowserConfig(headless=True, verbose=False)
    pages = []
    selected = list(results)[:max_pages]
    by_url = {result.url: result for result in selected}
    async with AsyncWebCrawler(config=browser_config) as crawler:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                crawl_results = await collect_arun_many(crawler, [result.url for result in selected], run_config)
        except Exception as exc:  # noqa: BLE001 -- re-raised naming the pages
            raise RuntimeError(
                f"Crawl4AI failed on {len(selected)} page(s) ({', '.join(by_url)}): {type(exc).__name__}: {exc}"
            ) from exc

    seen_urls = set()
    for crawled in crawl_results:
        url = crawled.url or ""
        source = by_url.get(url) or next((candidate for candidate in selected if candidate.url == url), None)
        if source is None:
            source = SearchResult(title=url or "unknown", url=url, snippet="")
        seen_urls.add(source.url)
        if crawled.success:
            markdown = crawled.markdown
            content = markdown_text(markdown)[:max_chars]
            references = markdown_references(markdown)
            pages.append(CrawledPage(source.title, source.url, source.snippet, content, references, True))
        else:
            pages.append(
                CrawledPage(
                    source.title,
                    source.url,
                    source.snippet,
                    "",
                    "",
                    False,
                    crawled.error_message or "crawl failed",
                )
            )

    for result in selected:
        if result.url not in seen_urls:
            pages.append(
                CrawledPage(result.title, result.url, result.snippet, "", "", False, "crawl did not return a result")
            )
    return pages


def build_llm_messages(query: str, pages: list[CrawledPage]) -> list[dict[str, str]]:
    """The chat messages asking the model to answer ``query`` from the crawled pages."""
    context_blocks = []
    for idx, page in enumerate(pages, 1):
        if page.content:
            context_blocks.append(
                textwrap.dedent(f"""
            [Source {idx}]
            Title: {page.title}
            URL: {page.url}
            Snippet: {page.snippet}
            Content:
            {page.content}
            References:
            {page.references}
            """).strip()
            )
    context = "\n\n".join(context_blocks) if context_blocks else "No crawled page content was available."
    return [
        {
            "role": "system",
            "content": (
                "Answer the user's web search query using only the provided sources. "
                "Be concise, technical, and include source URLs in a short Sources section."
            ),
        },
        {
            "role": "user",
            "content": f"Query: {query}\n\nSources:\n{context}",
        },
    ]


def call_llm(query: str, pages: list[CrawledPage], settings: "WebsearchLlm", timeout: float) -> str:
    """Ask the chat model to answer ``query`` from the crawled pages. An empty ``base_url`` or ``model`` is the job's
    own inference endpoint, which the launcher names in ``WEBSEARCH_LLM_BASE_URL`` / ``_MODEL``."""
    base = (settings.base_url or os.environ.get("WEBSEARCH_LLM_BASE_URL", "")).strip().rstrip("/")
    model = (settings.model or os.environ.get("WEBSEARCH_LLM_MODEL", "")).strip()
    if not base:
        raise NotProvisionedError("websearch.llm.base_url is empty and the job names no inference endpoint")
    if not model:
        raise NotProvisionedError("websearch.llm.model is empty and the job names no served model")

    headers: dict[str, str] = {}
    api_key = os.environ.get("WEBSEARCH_LLM_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    token_field = settings.token_field
    max_tokens = settings.max_tokens
    payload = {
        "model": model,
        "messages": build_llm_messages(query, pages),
        token_field: max_tokens,
    }
    if settings.reasoning_effort:
        payload["reasoning_effort"] = settings.reasoning_effort
    if settings.verbosity:
        payload["verbosity"] = settings.verbosity
    if settings.temperature is not None:
        payload["temperature"] = settings.temperature
    url = f"{base}/chat/completions"
    response = post_json(url, payload, timeout, headers)
    try:
        answer = str(response["choices"][0]["message"]["content"] or "")
        if not answer.strip():
            finish_reason = response["choices"][0].get("finish_reason")
            if finish_reason == "length":
                current_limit = payload.get("max_completion_tokens", payload.get("max_tokens", max_tokens))
                if not isinstance(current_limit, (int, float, str)):
                    raise ValueError(f"the output limit {current_limit!r} is not a number")
                retry_limit = int(current_limit) * settings.empty_retry_multiplier
                if "max_completion_tokens" in payload:
                    payload["max_completion_tokens"] = retry_limit
                elif "max_tokens" in payload:
                    payload["max_tokens"] = retry_limit
                else:
                    payload[token_field] = retry_limit
                response = post_json(url, payload, timeout, headers)
                answer = str(response["choices"][0]["message"]["content"] or "")
            if not answer.strip():
                raise RuntimeError(f"LLM returned an empty answer: {response}")
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected LLM response shape: {response}") from exc
    return answer


def result_dict(query: str, answer: str, results: list[SearchResult], pages: list[CrawledPage]) -> dict[str, Any]:
    """The search answer with its sources, results and pages."""
    return {
        "query": query,
        "answer": answer,
        "sources": [
            {"title": page.title, "url": page.url, "success": page.success, "error": page.error} for page in pages
        ],
        "search_results": [dataclasses.asdict(result) for result in results],
        "crawled_pages": [dataclasses.asdict(page) for page in pages],
    }


def run_web_search(
    query: str,
    settings: "Websearch",
    max_results: int | None = None,
    max_pages: int | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    seconds = timeout if timeout is not None else settings.timeout_s
    result_count = max_results if max_results is not None else settings.max_results
    page_count = max_pages if max_pages is not None else settings.max_pages

    search_results = call_serpapi(query, settings.serpapi_url, result_count, seconds)
    if not search_results:
        raise RuntimeError("SerpAPI returned no usable organic results")
    pages = asyncio.run(crawl_with_crawl4ai(search_results, query, page_count, MAX_CHARS_PER_PAGE, settings))
    if not any(page.content.strip() for page in pages):
        raise RuntimeError("Crawl4AI did not return any non-empty page content")
    answer = call_llm(query, pages, settings.llm, seconds)
    return result_dict(query, answer, search_results, pages)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one WebSearch query via SerpAPI, Crawl4AI, and vLLM/OpenAI chat.")
    parser.add_argument("--query", required=True, help="Question/query to answer.")
    parser.add_argument("--env-file", help="Optional .env path. Defaults to ./env then judge/.env.")
    parser.add_argument("--max-results", type=int)
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--text", action="store_true", help="Print only the synthesized answer.")
    args = parser.parse_args()

    discover_env_file(args.env_file)
    try:
        from hpcagent_bench import config  # deferred: the image load check imports this file with nothing installed

        output = run_web_search(args.query, config.current().websearch, args.max_results, args.max_pages, args.timeout)
    except Exception as exc:  # noqa: BLE001 -- the CLI's contract is the JSON error object, whatever failed
        body: dict[str, Any] = {"ok": False, "error": str(exc), "query": args.query}
        if isinstance(exc, NotProvisionedError):
            body["cause"] = "not_provisioned"
        print(json.dumps(body, indent=2), file=sys.stderr)
        return 2

    if args.text:
        print(output["answer"])
    else:
        print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
