# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An episode leases the least-busy service key under its per-node cap, and waits when every key is at its cap."""

import contextlib
import threading

import pytest
from hpcagent_agent.driver import key_slots


def test_leases_spread_over_the_keys_and_wait_at_the_cap() -> None:
    slots = key_slots.KeySlots(("K0", "K1"), cap=1)
    with contextlib.ExitStack() as held:
        assert [held.enter_context(slots.lease()), held.enter_context(slots.lease())] == [0, 1]
        waited: list[int] = []
        waiter = threading.Thread(target=lambda: waited.append(slots.lease().__enter__()))
        waiter.start()
        waiter.join(timeout=0.3)
        assert waiter.is_alive() and not waited  # both keys at their cap
    waiter.join(timeout=5)
    assert waited == [0]


def test_the_setup_cap_is_split_over_the_agent_nodes() -> None:
    environ = {
        "INFERENCE_SERVICE_PROXIES": "2",
        "INFERENCE_KEY_ENV": "SWISSAI_RESEARCH_API_KEY_1, SWISSAI_RESEARCH_API_KEY_2",
        "INFERENCE_SERVICE_KEY_AGENTS": "20",
        "AGENT_NODES": "3",
    }
    slots = key_slots.from_environ(environ)
    assert slots is not None
    assert (slots.names, slots.cap) == (("SWISSAI_RESEARCH_API_KEY_1", "SWISSAI_RESEARCH_API_KEY_2"), 7)
    assert key_slots.from_environ({"INFERENCE_SERVICE_PROXIES": "0"}) is None
    with pytest.raises(SystemExit, match="names 1 keys for 2 proxies"):
        key_slots.from_environ({**environ, "INFERENCE_KEY_ENV": "K0"})
