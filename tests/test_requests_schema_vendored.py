# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent tool's vendored ``requests`` JSON schema is byte for byte what relayout's pinned models generate."""

import json

import pytest
from relayout.requests import requests_schema

from hpcagent_bench import paths
from hpcagent_bench.harness.requests_api import (
    REQUESTS_ADAPTER,
    SDFG_ONLY_FIELDS,
    Requests,
    judge_schema,
    requests_schema_text,
    self_contained,
)

VENDORED = paths.ROOT / "agent/hpcagent_agent/tools/requests_schema.json"


def test_the_agent_tool_ships_the_generated_request_schema() -> None:
    """Regenerate with
    ``python -c "import pathlib; from hpcagent_bench.harness.requests_api import requests_schema_text as t; pathlib.Path('agent/hpcagent_agent/tools/requests_schema.json').write_text(t())"``."""
    assert VENDORED.read_text() == requests_schema_text()


def test_the_requests_field_schema_is_relayouts() -> None:
    """The pydantic field the envelope declares describes exactly the request relayout parses, with every ``$ref``
    resolved: the agent tools nest it under a ``requests`` property, where a root ``$ref`` dangles."""
    schema = REQUESTS_ADAPTER.json_schema()
    assert schema == judge_schema(self_contained(requests_schema()))
    assert "$ref" not in json.dumps(schema)
    assert "$defs" not in schema


def test_the_judges_schema_leaves_out_every_field_only_an_sdfg_caller_honours() -> None:
    """relayout's schema carries resident, keep_layout and schedule_cleanup, which only its SDFG path applies; the
    agent must not see a field the judge cannot honour."""
    assert set(SDFG_ONLY_FIELDS) <= set(requests_schema()["properties"])
    assert not set(SDFG_ONLY_FIELDS) & set(json.loads(requests_schema_text())["properties"])


@pytest.mark.parametrize(
    "raw", [{"resident": ["A"]}, {"keep_layout": ["matmul"]}, {"schedule_cleanup": True}], ids=SDFG_ONLY_FIELDS
)
def test_a_request_setting_an_sdfg_only_field_is_refused_by_name(raw: dict[str, object]) -> None:
    """Silently dropping the field would grade a layout the agent did not ask for."""
    (name,) = raw
    with pytest.raises(ValueError, match=name):
        Requests.validate(raw)


def test_the_judge_offers_the_complex_actions_without_compute_and_refuses_it_by_name() -> None:
    """``compute`` types a DaCe tasklet's arithmetic, which a compiled kernel has none of."""
    branches = json.loads(requests_schema_text())["properties"]["operations"]["items"]["oneOf"]
    fields = {branch["properties"]["action"]["const"]: set(branch["properties"]) for branch in branches}
    assert fields["unzip_complex"] == {"action", "arrays"}
    assert fields["zip_complex"] == {"action", "arrays"}
    with pytest.raises(ValueError, match="compute 'complex' of unzip_complex"):
        Requests.validate({"operations": [{"action": "unzip_complex", "compute": "complex"}]})
