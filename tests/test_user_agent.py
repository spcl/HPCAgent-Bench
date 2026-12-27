# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every request of ours that can reach a hosted model service passes a web firewall that refuses Python's default name."""

import http.server
import threading
import urllib.request
from collections.abc import Callable, Iterator

import pytest
from hpcagent_agent import node
from hpcagent_agent.driver import driver_problems, service_wait

from hpcagent_bench.harness import agent, judge_web_search


class Firewall(http.server.BaseHTTPRequestHandler):
    """Refuses a request under Python's default name, and answers any other with ``{}``."""

    def do_GET(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        named = not self.headers["User-Agent"].startswith("Python-urllib")
        self.send_response(200 if named else 403)
        self.end_headers()
        self.wfile.write(b"{}" if named else b"error code: 1010")

    do_POST = do_GET

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # the overridden method's own signature
        return


@pytest.fixture(name="service", scope="module")
def service_fixture() -> Iterator[str]:
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Firewall) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/v1"
        server.shutdown()


def posted(url: str) -> bool:
    with urllib.request.urlopen(agent.post_request(url, {}, {}), timeout=10) as answer:
        return answer.status == 200


# Reproducer (never remove): the gateway of the rehearsal of 12-27 answered 403, "error code: 1010", to a request of ours with
# a good key (user_agent.USER_AGENT). A refused engine check counts as an answer, so it is not among them.
@pytest.mark.parametrize(
    "request_of_ours",
    [
        pytest.param(node.alive, id="proxy"),
        pytest.param(lambda url: driver_problems.wait_for_engine("m", url, 1.0) is None, id="engine"),
        pytest.param(lambda url: judge_web_search.post_json(url, {}, 10.0) == {}, id="search_model"),
        pytest.param(lambda url: judge_web_search.get_json(url, {}, 10.0) == {}, id="search"),
        pytest.param(posted, id="agent"),
    ],
)
def test_a_request_of_ours_passes_the_firewall_of_a_service(
    service: str, request_of_ours: Callable[[str], bool]
) -> None:
    assert request_of_ours(service)


def test_the_question_for_a_token_names_itself(service: str, monkeypatch: pytest.MonkeyPatch) -> None:
    named: list[str | None] = []
    opened = urllib.request.urlopen

    def opening(request: urllib.request.Request, timeout: float) -> object:
        named.append(request.get_header("User-agent"))
        return opened(request, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", opening)
    assert service_wait.generates(service)
    assert named == ["hpcagent-bench"]
