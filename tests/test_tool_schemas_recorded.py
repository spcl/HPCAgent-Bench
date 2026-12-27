# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools on pydantic input models show the agent the same ``tools/list`` bytes as their hand-written schemas (key
order included), still validate, and accept the old CPF dialect spellings."""

import json
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

import pytest
from hpcagent_agent.tools import registry

from tests.fresh_module import fresh

pytestmark = pytest.mark.usefixtures("c_task")

#: The ``run_config`` fixture: set config keys for this test and its children.
RunConfig = Callable[[Mapping[str, object]], pathlib.Path]

#: ``canonical_parallel_form.INPUT_SCHEMA`` as 123060f79 wrote it by hand, with the GPU dialect stated correctly.
RECORDED_CPF: dict[str, Any] = {
    "type": "object",
    "properties": {
        "dialect": {
            "type": "string",
            "description": "Which dialect to render the form in: 'c' or 'c++' on a CPU task. A GPU task gets "
            "the device form in its own language, hip or cuda, whatever it asks. Optional; defaults to the "
            "run's language when that is c or c++, and c++ for any other CPU language. The parallelism facts "
            "are the same either way.",
            "enum": ["c", "c++", "hip"],
        },
    },
    "required": [],
    # An argument the schema does not name is refused, never dropped (a misspelling would vanish silently).
    "additionalProperties": False,
}
#: ``search.INPUT_SCHEMA`` as 123060f79 wrote it by hand, with the bounds 04bcac402 added.
RECORDED_SEARCH: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Question or search query.", "minLength": 1},
        "context": {"type": "string", "description": "Optional task context to guide the search."},
        "limit": {
            "type": "integer",
            "description": "Optional requested number of results.",
            "maximum": 20,
            "minimum": 1,
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}


def test_tools_list_shows_the_recorded_schemas_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch, run_config: RunConfig
) -> None:
    with monkeypatch.context() as packet:
        packet.setenv("HPCAGENT_BENCH_PACKET_TOOLS", "canonical_parallel_form,search")
        # `search` is open-world: served only where the setup's network policy is open.
        run_config({"agent.network": "open"})
        server = fresh("mcp_server")
        listed = {
            tool.name: json.dumps(tool.model_dump(mode="json", by_alias=True)["inputSchema"])
            for tool in server.tool_definitions(server.tools())
        }
    fresh("mcp_server")  # back to the session's state: the module outlives this test in sys.modules
    assert listed["canonical_parallel_form"] == json.dumps(RECORDED_CPF)
    assert listed["search"] == json.dumps(RECORDED_SEARCH)


@pytest.mark.parametrize(("asked", "sent"), [("C++", "c++"), ("cpp", "c++"), (" HIP ", "hip"), ("c", "c")])
def test_a_dialect_is_read_whatever_its_case_and_cpp_is_cxx(
    monkeypatch: pytest.MonkeyPatch, asked: str, sent: str
) -> None:
    tool = fresh("canonical_parallel_form")
    queries: list[dict[str, str]] = []
    monkeypatch.setattr(tool.http_json, "assigned_kernel", lambda payload: "k")
    monkeypatch.setattr(tool.http_json, "get_judge", lambda path, query: queries.append(query) or {"verdict": "ok"})
    answer = registry.REGISTRY["canonical_parallel_form"].run({"dialect": asked})
    assert answer["verdict"] == "ok"
    assert queries == [{"language": sent, "hints": "proofs"}]


def test_an_unknown_dialect_and_a_search_without_a_query_are_still_refused() -> None:
    fresh("canonical_parallel_form")
    fresh("search")
    cpf, search = registry.REGISTRY["canonical_parallel_form"].run, registry.REGISTRY["search"].run
    assert cpf({"dialect": "fortran"})["ok"] is False
    assert search({"limit": 3})["ok"] is False
    assert search({"query": "q", "limit": "many"})["ok"] is False
