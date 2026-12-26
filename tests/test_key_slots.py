# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An episode leases the least-busy service key under its per-node cap, and waits when every key is at its cap."""

import contextlib
import hashlib
import pathlib
import threading

import pytest
from hpcagent_agent import run_config as agent_run_config
from hpcagent_agent.driver import key_slots

from tests.conftest import RunFileWriter


def launched(environ: dict[str, str], run_config: RunFileWriter, **keys: object) -> dict[str, str]:
    """``environ`` of a process whose run file holds the config ``keys`` (dotted names with ``_`` for ``.``)."""
    named = {name.replace("__", "."): value for name, value in keys.items()}
    return {**environ, agent_run_config.RUN_ENV: str(run_config(named))}


def test_leases_spread_over_the_keys_and_wait_at_the_cap() -> None:
    slots = key_slots.KeySlots(("K0", "K1"), cap=1)
    with contextlib.ExitStack() as held:
        assert [
            held.enter_context(slots.lease(threading.Event())),
            held.enter_context(slots.lease(threading.Event())),
        ] == [0, 1]
        waited: list[int] = []
        waiter = threading.Thread(target=lambda: waited.append(slots.lease(threading.Event()).__enter__()))
        waiter.start()
        waiter.join(timeout=0.3)
        assert waiter.is_alive() and not waited  # both keys at their cap
    waiter.join(timeout=5)
    assert waited == [0]


# Reproducer: an episode waiting for a key started after the job had stopped the agents, and held the step
def test_an_episode_waiting_for_a_key_gives_up_once_the_job_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(key_slots, "LEASE_POLL_SECONDS", 0.01)
    slots = key_slots.KeySlots(("K0",), cap=1)
    stop = threading.Event()
    with slots.lease(stop):
        threading.Timer(0.1, stop.set).start()
        with slots.lease(stop) as waited:
            assert waited is None
    assert slots.leased == [0]


def test_the_setup_cap_is_split_over_the_agent_nodes(run_config: RunFileWriter) -> None:
    environ = launched(
        {
            "INFERENCE_SERVICE_PROXIES": "2",
            "INFERENCE_KEY_ENV": "SWISSAI_RESEARCH_API_KEY_1, SWISSAI_RESEARCH_API_KEY_2",
            "AGENT_NODES": "3",
        },
        run_config,
        inference__service__key_agents=20,
    )
    slots = key_slots.from_environ(environ)
    assert slots is not None
    assert (slots.names, slots.cap) == (("SWISSAI_RESEARCH_API_KEY_1", "SWISSAI_RESEARCH_API_KEY_2"), 7)
    # Exact: 7 + 7 + 6 = 20, never 21.
    shares = [key_slots.from_environ({**environ, "AGENT_NODE_RANK": str(rank)}).cap for rank in range(3)]
    assert shares == [7, 7, 6]
    assert key_slots.from_environ({"INFERENCE_SERVICE_PROXIES": "0"}) is None
    with pytest.raises(SystemExit, match="names 1 keys for 2 proxies"):
        key_slots.from_environ({**environ, "INFERENCE_KEY_ENV": "K0"})


def test_the_service_cap_is_shared_by_every_holder_of_a_key(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    """Two setups (two drivers, as two jobs on other nodes would be) on the same two keys, 1 request per key: the
    third episode waits until one of the two leases frees, wherever it is held."""
    environ = launched(
        {
            "INFERENCE_SERVICE_PROXIES": "2",
            "INFERENCE_KEY_ENV": "K0,K1",
            "LITELLM_UPSTREAM_KEY_0": "sk-a",
            "LITELLM_UPSTREAM_KEY_1": "sk-b",
            "INFERENCE_SERVICE_LEASE_DIR": str(tmp_path),
        },
        run_config,
        inference__service__key_parallel=1,
    )
    first, second = key_slots.from_environ(environ), key_slots.from_environ(environ)
    assert first is not None and second is not None
    with first.lease(threading.Event()) as slot:
        assert slot == 0
        with second.lease(threading.Event()) as other:
            assert other == 1  # key 0's one lease is held by the other setup
            assert second.claim() is None and first.claim() is None
        with second.lease(threading.Event()) as other:
            assert other == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        hashlib.sha256(key.encode()).hexdigest()[:16] for key in ("sk-a", "sk-b")
    )


def test_a_service_cap_without_a_lease_dir_stops_the_driver(run_config: RunFileWriter) -> None:
    environ = launched(
        {"INFERENCE_SERVICE_PROXIES": "1", "INFERENCE_KEY_ENV": "K0"}, run_config, inference__service__key_parallel=10
    )
    with pytest.raises(SystemExit, match="needs INFERENCE_SERVICE_LEASE_DIR"):
        key_slots.from_environ(environ)


def test_a_fused_wave_holds_the_node_cap_in_files_shared_by_its_processes(
    tmp_path: pathlib.Path, run_config: RunFileWriter
) -> None:
    """A fused wave runs each episode in a process of its own (two KeySlots here)."""
    environ = launched(
        {"INFERENCE_SERVICE_PROXIES": "2", "INFERENCE_KEY_ENV": "K0,K1"}, run_config, inference__service__key_agents=1
    )
    first, second, third = (
        key_slots.from_environ(environ, local_root=tmp_path / "setup", first=index) for index in (1, 2, 3)
    )
    assert first is not None and second is not None and third is not None
    with first.lease(threading.Event()) as slot, second.lease(threading.Event()) as other:
        assert (slot, other) == (1, 0)
        assert third.claim() is None
    claimed = third.claim()
    assert claimed is not None and claimed[0] == 1
