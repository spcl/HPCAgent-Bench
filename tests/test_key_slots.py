# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An episode leases the least-busy service key under its caps, waits when every key is at one, and leaves a key the
service throttles or refuses."""

import contextlib
import errno
import pathlib
import threading
import time

import pytest
from hpcagent_agent import run_config as agent_run_config
from hpcagent_agent.driver import key_slots

from tests.conftest import RunFileWriter


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(key_slots, "LEASE_POLL_SECONDS", 0.02)


def launched(tmp_path: pathlib.Path, run_config: RunFileWriter, keys: int = 2, **config: object) -> dict[str, str]:
    """The driver's environment in a run of ``keys`` proxied keys, whose run file holds the ``config`` keys (dotted
    names with ``__`` for ``.``)."""
    named = {name.replace("__", "."): value for name, value in config.items()}
    return {
        "RUN_DIR": str(tmp_path / "run"),
        "INFERENCE_SERVICE_PROXIES": str(keys),
        "INFERENCE_KEY_ENV": ",".join(f"K{slot}" for slot in range(keys)),
        "INFERENCE_SERVICE_LEASE_DIR": str(tmp_path / "leases"),
        key_slots.DIGESTS_ENV: ",".join(key_slots.digest(f"sk-{slot}") for slot in range(keys)),
        agent_run_config.RUN_ENV: str(run_config(named)),
    }


def slots_of(environ: dict[str, str], setup: str = "", first: int = 0) -> key_slots.KeySlots:
    slots = key_slots.from_environ(environ, setup, first)
    assert slots is not None
    return slots


def never() -> threading.Event:
    return threading.Event()


def held(stack: contextlib.ExitStack, slots: key_slots.KeySlots) -> key_slots.Lease:
    lease = stack.enter_context(slots.lease(never()))
    assert lease is not None
    return lease


def test_leases_spread_over_the_keys_and_wait_at_the_cap(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    slots = slots_of(launched(tmp_path, run_config, inference__service__key_agents=1))
    with contextlib.ExitStack() as first, contextlib.ExitStack() as second:
        assert [held(first, slots).slot, held(second, slots).slot] == [0, 1]
        waited: list[int] = []
        waiter = threading.Thread(target=lambda: waited.append(slots.lease(never()).__enter__().slot))
        waiter.start()
        sign_of_life = tmp_path / "run" / "key-slots" / key_slots.WAITING_NAME
        while waiter.is_alive() and not sign_of_life.is_file():
            time.sleep(0.01)
        waiter.join(timeout=0.1)
        assert waiter.is_alive() and not waited  # both keys at their cap
        second.close()  # key 1 alone frees, key 0 stays at its cap
        waiter.join(timeout=60)
        assert waited == [1]


# Reproducer: an episode waiting for a key started after the job had stopped the agents, and held the step
def test_an_episode_waiting_for_a_key_gives_up_once_the_job_stops(
    tmp_path: pathlib.Path, run_config: RunFileWriter
) -> None:
    slots = slots_of(launched(tmp_path, run_config, keys=1, inference__service__key_agents=1))
    stop = threading.Event()
    with slots.lease(stop):
        threading.Timer(0.1, stop.set).start()
        with slots.lease(stop) as waited:
            assert waited is None
    assert slots.leased == [0]


# Reproducer (never remove): a cap below the node count was exceeded, since every node took at least one of it: 1 over 3
# nodes served 1 + 1 + 1 (key_slots.node_share)
def test_the_setups_cap_holds_over_all_its_nodes(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    environ = launched(tmp_path, run_config, keys=1, inference__service__key_agents=2)
    nodes = [slots_of({**environ, "AGENT_NODES": "3", "AGENT_NODE_RANK": str(rank)}, "a") for rank in range(3)]
    other = slots_of(environ, "b")
    with contextlib.ExitStack() as stack:
        held(stack, nodes[0]), held(stack, nodes[1])
        assert nodes[2].claim() is None and nodes[0].claim() is None
        # Another setup of the same wave has a cap of its own.
        held(stack, other), held(stack, other)
        assert other.claim() is None
    assert key_slots.from_environ({"INFERENCE_SERVICE_PROXIES": "0"}) is None
    with pytest.raises(SystemExit, match="names 1 keys for 2 proxies"):
        key_slots.from_environ({**environ, "INFERENCE_SERVICE_PROXIES": "2"})


def test_the_service_cap_is_shared_by_every_holder_of_a_key(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    """Two lines of a job (two runs, as two jobs on other nodes would be) on the same two keys, one episode per key: the
    third episode waits until one of the two leases frees, wherever it is held."""
    environ = launched(tmp_path, run_config, inference__service__key_parallel=1)
    first, second = slots_of(environ), slots_of({**environ, "RUN_DIR": str(tmp_path / "other-run")})
    with contextlib.ExitStack() as stack:
        assert held(stack, first).slot == 0
        with second.lease(never()) as other:
            assert other is not None and other.slot == 1  # key 0's one lease is held by the other line
            assert second.claim() is None and first.claim() is None
        with second.lease(never()) as other:
            assert other is not None and other.slot == 1
    assert sorted(path.name for path in (tmp_path / "leases").iterdir()) == sorted(
        key_slots.digest(key) for key in ("sk-0", "sk-1")
    )


@pytest.mark.parametrize("missing", ["INFERENCE_SERVICE_LEASE_DIR", key_slots.DIGESTS_ENV])
def test_a_service_cap_that_cannot_be_shared_stops_the_driver(
    tmp_path: pathlib.Path, run_config: RunFileWriter, missing: str
) -> None:
    environ = launched(tmp_path, run_config, inference__service__key_parallel=10)
    del environ[missing]
    with pytest.raises(SystemExit, match=missing):
        key_slots.from_environ(environ)


def test_the_processes_of_a_fused_wave_stripe_over_the_keys_under_one_cap(
    tmp_path: pathlib.Path, run_config: RunFileWriter
) -> None:
    """A fused wave runs each episode in a process of its own (one KeySlots each here)."""
    environ = launched(tmp_path, run_config, inference__service__key_agents=1)
    first, second, third = (slots_of(environ, "setup", index) for index in (1, 2, 3))
    with first.lease(never()) as one, second.lease(never()) as other:
        assert one is not None and other is not None
        assert (one.slot, other.slot) == (1, 0)
        assert third.claim() is None
    claimed = third.claim()
    assert claimed is not None and claimed[0] == 1


# Reproducer (never remove): a key that answers 401 ends its episodes at once, so it was always the least busy one and
# drew the whole queue (KeySlots.claim)
def test_a_refused_key_serves_no_episode_of_the_run(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    environ = launched(tmp_path, run_config)
    slots, elsewhere = slots_of(environ), slots_of(environ)
    with slots.lease(never()) as lease:
        assert lease is not None and lease.slot == 0
        slots.refuse(0)
        assert lease.move(never()) and lease.slot == 1
        assert lease.used == ["K0", "K1"]
        assert slots.leased == [0, 1]
        # Another process of the run, on this node or another, leaves the key too.
        with elsewhere.lease(never()) as other:
            assert other is not None and other.slot == 1
        slots.refuse(1)
        assert not lease.move(never())
    with elsewhere.lease(never()) as none:
        assert none is None


@pytest.mark.parametrize(
    ("episode", "since", "answered", "out"),
    [
        pytest.param("b", 61.0, False, True, id="another_after_the_rest"),
        pytest.param("a", 61.0, False, False, id="the_same_again"),
        pytest.param("b", -5.0, True, False, id="another_in_flight"),
        pytest.param("b", 61.0, True, False, id="answered_after_the_rest"),
        pytest.param("b", 60.0 + key_slots.DOUBT_SECONDS + 5, False, False, id="long_after"),
    ],
)
def test_a_key_is_out_once_it_refused_another_episode_after_its_rest(
    tmp_path: pathlib.Path, run_config: RunFileWriter, episode: str, since: float, answered: bool, out: bool
) -> None:
    """``a`` is refused now and its key rests 60 s; the next refusal ends a leg that began ``since`` seconds from now."""
    environ = launched(tmp_path, run_config)
    slots, elsewhere = slots_of(environ), slots_of(environ)
    now = time.time()
    assert not slots.doubt(0, "a", now - 100, answered=True, seconds=60.0)
    assert 0 < slots.resting(0) <= 60
    assert elsewhere.doubt(0, episode, now + since, answered=answered, seconds=60.0) is out
    assert slots.refused(0) is out


def test_the_episodes_refused_in_one_moment_do_not_lengthen_the_rest(
    tmp_path: pathlib.Path, run_config: RunFileWriter
) -> None:
    slots = slots_of(launched(tmp_path, run_config, keys=1))
    now = time.time()
    slots.doubt(0, "a", now - 100, answered=True, seconds=60.0)
    slots.doubt(0, "b", now - 100, answered=True, seconds=6000.0)
    assert slots.resting(0) <= 60


# Reproducer (never remove): a request sent before the key's rest and refused after it set no new rest, so the episode asked
# again at once and a second short outage took the key out for the run (key_slots.KeySlots.doubt)
def test_a_second_refusal_after_the_rest_is_followed_by_a_rest_too(
    tmp_path: pathlib.Path, run_config: RunFileWriter
) -> None:
    slots = slots_of(launched(tmp_path, run_config, keys=1))
    now = time.time()
    assert not slots.doubt(0, "a", now - 5000, answered=True, seconds=-100.0)  # its rest ended 100 s ago
    assert not slots.doubt(0, "b", now - 500, answered=True, seconds=60.0)
    assert slots.resting(0) > 0
    assert slots.doubt(0, "b", now + 61, answered=False, seconds=60.0), "refused once more, it is out"


def test_a_throttled_key_rests_while_another_serves(tmp_path: pathlib.Path, run_config: RunFileWriter) -> None:
    slots = slots_of(launched(tmp_path, run_config, inference__service__key_agents=1))
    with slots.lease(never()) as lease:
        assert lease is not None
        slots.rest(0, 60.0)
        slots.rest(0, 0.1)  # a shorter rest never cuts a longer one
        assert lease.move(never()) and lease.slot == 1
        # Key 0 rests, key 1 is at its cap: the episode keeps its hold and goes on once its own key has rested.
        started = time.time()
        slots.rest(1, 0.2)
        assert lease.move(never()) and lease.slot == 1
        assert time.time() - started >= 0.19 and slots.resting(1) == 0
        assert slots.leased == [0, 1]


# Reproducer (never remove): an OSError on the second lease (a full quota) left the first one held for good and ended the
# episode as an agent fault (KeySlots.claim)
def test_a_file_system_that_refuses_a_lease_counts_as_a_busy_key(
    tmp_path: pathlib.Path,
    run_config: RunFileWriter,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    caps = {"inference__service__key_agents": 1, "inference__service__key_parallel": 1}
    slots = slots_of(launched(tmp_path, run_config, keys=1, **caps))
    real = key_slots.os.open

    def quota(path: pathlib.Path, flags: int, mode: int = 0o777) -> int:
        if (tmp_path / "leases") in pathlib.Path(path).parents:
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        return real(path, flags, mode)

    with monkeypatch.context() as patched:
        patched.setattr(key_slots.os, "open", quota)
        assert slots.claim() is None
    assert "Disk quota exceeded" in capsys.readouterr().err
    claimed = slots.claim()
    assert claimed is not None and claimed[0] == 0
