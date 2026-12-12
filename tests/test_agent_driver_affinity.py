# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""agent_driver.py: how the agent node's CPUs are shared out between its agents.

The agent step owns the whole node, and an agent inheriting that full mask leaves which CPUs 40 of
them land on to the scheduler's guess. The setup measures wall clock, so the guess is not
free -- and the CLI plus its MCP servers are real processes, not just sockets waiting on HTTP.

The share is dealt round-robin. These tests pin the three properties that makes it worth having:
the shares are disjoint, they use the whole node, and they stay even. They also pin the refusal --
with fewer CPUs than agents there is no share to give, and crowding several agents onto one CPU
would be worse than leaving the scheduler to it.

And they pin the DIVISOR, which is where this first went wrong: dealing over ``AGENTS_PER_NODE``
rather than the agents the node actually runs gave each of 40 agents two CPUs of 192 and left 112
idle, with every property above still holding.
"""

import ast
import contextlib
import os
import pathlib
import resource
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from types import ModuleType

import pytest
from hpcagent_agent.driver import driver_records, driver_sandbox

from tests.fresh_module import DRIVER_DIR, fresh


@pytest.fixture(name="driver")
def driver_fixture() -> ModuleType:
    return fresh("agent_driver")


@pytest.fixture(name="node")
def node_fixture(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    """A beverin agent node's mask: 4 sockets x 24 cores x 2 threads."""

    def mask(count: int) -> None:
        monkeypatch.setattr(os, "sched_getaffinity", lambda target_pid: set(range(count)))

    return mask


def test_the_node_is_dealt_disjointly_completely_evenly_and_across_sockets(
    driver: types.ModuleType, node: Callable[[int], None]
) -> None:
    """Disjoint and complete: an agent that shares a CPU is contending with a peer, and a CPU no
    agent holds is a quarter of a socket the setup paid for and did not use.

    Even: 40 into 192 leaves a remainder; the shares may differ by one CPU and no more, or the agents
    that sort last are systematically slower than the ones that sort first.

    Spread: consecutive CPU ids are siblings and same-socket neighbours. A contiguous block would put
    the early workers on socket 0 and hand whole sockets to whoever sorted last; dealing spreads
    every worker instead."""
    node(192)
    shares = [driver_sandbox.agent_cpus(i, 40) for i in range(40)]
    flat = [cpu for share in shares for cpu in share]
    assert len(flat) == len(set(flat)), "two agents were dealt the same CPU"
    assert sorted(flat) == list(range(192)), "some CPUs went to no agent"
    sizes = {len(share) for share in shares}
    assert max(sizes) - min(sizes) <= 1, f"uneven shares: {sorted(sizes)}"
    assert len(shares[0]) > 1
    assert shares[0] != list(range(shares[0][0], shares[0][0] + len(shares[0]))), "share is a contiguous block"
    assert len({cpu // 48 for cpu in shares[0]}) > 1, "share never leaves one socket"


@pytest.mark.parametrize(("cpus", "agents"), [(8, 40), (192, 0)], ids=["fewer_cpus_than_agents", "no_agents"])
def test_there_is_no_share_to_give_when_the_node_cannot_be_divided(
    driver: types.ModuleType, node: Callable[[int], None], cpus: int, agents: int
) -> None:
    """With fewer CPUs than agents, dealing anyway would put several agents on one CPU, which is
    worse than the mask they already inherit -- so the caller is told to leave the process alone.
    A nonsense worker count is refused rather than divided by."""
    node(cpus)
    assert driver_sandbox.agent_cpus(0, agents) == []


def test_an_unreadable_mask_is_not_fatal(driver: types.ModuleType) -> None:
    """A platform without affinity, or a mask the step may not read, must not take the setup down --
    every agent still runs, just wherever the scheduler puts it.

    Restored by hand rather than through monkeypatch: pytest's own teardown reads the affinity mask,
    so a fixture-scoped patch that raises takes the teardown down with it.
    """

    def boom(target_pid: int) -> None:
        raise OSError("no affinity here")

    saved = os.sched_getaffinity
    os.sched_getaffinity = boom
    try:
        result = driver_sandbox.agent_cpus(0, 40)
    finally:
        os.sched_getaffinity = saved
    assert result == []


@pytest.mark.parametrize(
    ("exited", "cpus", "logged"),
    [(True, [0, 1], "could not pin"), (False, [], "")],
    ids=["process_already_exited", "no_cpus"],
)
def test_no_cpus_means_no_syscall_and_no_log_noise(
    driver: types.ModuleType, tmp_path: pathlib.Path, exited: bool, cpus: list[int], logged: str
) -> None:
    """``pin`` runs on a child that may have died during startup: it logs and returns, since an agent that
    cannot be pinned is not an agent that must be abandoned. The unpinned path is the normal one on a small
    machine; it must not write a warning per agent into a transcript that readers parse."""

    class Dead:
        pid = -1

    log_path = tmp_path / "claude.log"
    if exited:
        with subprocess.Popen([sys.executable, "-c", "pass"]) as dead:
            dead.wait()
            with log_path.open("w") as log:
                driver_sandbox.pin(dead, cpus, 0, log)
    else:
        with log_path.open("w") as log:
            driver_sandbox.pin(Dead(), cpus, 0, log)
    text = log_path.read_text()
    assert logged in text if logged else text == ""


def test_the_node_is_dealt_over_the_agents_it_runs_not_the_pool_it_declares() -> None:
    """The bug every other test in this file passed through.

    ``AGENTS_PER_NODE`` sizes the thread pool for the BIGGEST setup; a node is handed only the
    problems striped onto it, which is fewer. Dealing over the pool size gave each of 40 agents
    ``cpus[i::120]`` -- two CPUs of 192, 112 idle -- and the shares were still disjoint, still even,
    still spread, so nothing here caught it. Read at the call site because that is where the
    divisor is chosen; ``agent_cpus`` itself was always correct for whatever it was given."""
    tree = ast.parse((DRIVER_DIR / "agent_driver.py").read_text())
    submits = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "submit"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "run_agent"
    ]
    assert len(submits) == 1, f"expected one run_agent submit, found {len(submits)}"
    divisor = submits[0].args[-1]
    assert isinstance(divisor, ast.Call), (
        f"run_agent's agent count is {ast.unparse(divisor)}; it must be len(local_problems) -- "
        "AGENTS_PER_NODE is the pool size, not the number of agents this node runs"
    )
    assert isinstance(divisor.func, ast.Name), (
        f"run_agent's agent count is {ast.unparse(divisor)}; it must be len(local_problems) -- "
        "AGENTS_PER_NODE is the pool size, not the number of agents this node runs"
    )
    assert divisor.func.id == "len", (
        f"run_agent's agent count is {ast.unparse(divisor)}; it must be len(local_problems) -- "
        "AGENTS_PER_NODE is the pool size, not the number of agents this node runs"
    )
    assert isinstance(divisor.args[0], ast.Name), (
        f"run_agent's agent count is {ast.unparse(divisor)}; it must be len(local_problems) -- "
        "AGENTS_PER_NODE is the pool size, not the number of agents this node runs"
    )
    assert divisor.args[0].id == "local_problems", (
        f"run_agent's agent count is {ast.unparse(divisor)}; it must be len(local_problems) -- "
        "AGENTS_PER_NODE is the pool size, not the number of agents this node runs"
    )


@pytest.mark.parametrize(("agents", "share"), [(40, 4), (12, 16), (120, 1)])
def test_a_shipped_setup_gets_the_node_divided_by_its_own_agent_count(
    driver: types.ModuleType, node: Callable[[int], None], agents: int, share: int
) -> None:
    """The three shapes the experiment actually submits: 40 focus40 agents, a 12-worker kimi batch,
    and the full 120 pool. Each agent holds at least the floor of the division -- 4 CPUs, not 2."""
    node(192)
    assert min(len(driver_sandbox.agent_cpus(i, agents)) for i in range(agents)) == share


def test_a_pinned_agent_holds_at_most_its_memory_share(driver: types.ModuleType, tmp_path: pathlib.Path) -> None:
    """One agent's runaway test program must not exhaust the node every agent shares: ``pin`` caps the private
    memory of the agent's process (what it forks inherits the limit)."""
    cap = 512 * 2**20
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as process:
        with (tmp_path / "claude.log").open("w") as log:
            driver_sandbox.pin(process, [], cap, log)
        assert resource.prlimit(process.pid, resource.RLIMIT_DATA) == (cap, cap)
        process.kill()


def test_pinning_a_process_with_no_pid_leaves_the_caller_alone(
    driver: types.ModuleType, tmp_path: pathlib.Path
) -> None:
    """The driver tests' fake processes carry pid 0, which ``prlimit`` and ``sched_setaffinity`` read as the
    CALLER: the test worker capped its own heap at one agent's share and failed every large allocation after."""
    limits = resource.getrlimit(resource.RLIMIT_DATA)
    mask = os.sched_getaffinity(0)
    with (tmp_path / "claude.log").open("w") as log:
        driver_sandbox.pin(types.SimpleNamespace(pid=0), sorted(mask)[:1], 512 * 2**20, log)
    assert resource.getrlimit(resource.RLIMIT_DATA) == limits
    assert os.sched_getaffinity(0) == mask


def test_the_memory_share_divides_the_node_over_its_agents_unless_named(
    driver: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(driver_records.AGENT_MEMORY_CAP_ENV, raising=False)
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    assert driver_sandbox.agent_memory_cap(4) == int(ram * driver_sandbox.AGENT_MEMORY_SHARE) // 4
    monkeypatch.setenv(driver_records.AGENT_MEMORY_CAP_ENV, "2")
    assert driver_sandbox.agent_memory_cap(4) == 2 * 2**30
    monkeypatch.setenv(driver_records.AGENT_MEMORY_CAP_ENV, "0")
    assert driver_sandbox.agent_memory_cap(4) == 0


def test_the_agent_cpus_flag_caps_the_share(
    driver: types.ModuleType, node: Callable[[int], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--agent-cpus holds each agent to that many CPUs of its round-robin deal -- still disjoint, the remainder
    left for whoever else shares the node. 0, unset or garbage leaves the deal whole."""
    node(192)
    monkeypatch.setenv(driver_records.AGENT_CPUS_ENV, "2")
    shares = [driver_sandbox.agent_cpus(i, 4) for i in range(4)]
    assert [len(share) for share in shares] == [2, 2, 2, 2]
    flat = [cpu for share in shares for cpu in share]
    assert len(flat) == len(set(flat)), "two agents were dealt the same CPU"
    assert driver_sandbox.agent_cpus(0, 4) == [0, 4], "the cap takes the front of the deal"
    monkeypatch.setenv(driver_records.AGENT_CPUS_ENV, "0")
    assert len(driver_sandbox.agent_cpus(0, 4)) == 48
    monkeypatch.setenv(driver_records.AGENT_CPUS_ENV, "many")
    assert len(driver_sandbox.agent_cpus(0, 4)) == 48
    monkeypatch.delenv(driver_records.AGENT_CPUS_ENV)
    assert len(driver_sandbox.agent_cpus(0, 4)) == 48


#: An agent process that starts one memory hog (200 MiB written, so resident) and waits; prints the hog's pid.
HOG_PARENT = (
    "import subprocess, sys, time\n"
    "hog = subprocess.Popen([sys.executable, '-c', \"b = b'x' * (200 << 20); import time; time.sleep(60)\"])\n"
    "print(hog.pid, flush=True)\n"
    "time.sleep(60)\n"
)


def start_hog_tree(driver: types.ModuleType) -> tuple[subprocess.Popen[bytes], int]:
    """The agent process and its hog's pid, once the hog holds its 200 MiB."""
    process = subprocess.Popen([sys.executable, "-c", HOG_PARENT], stdout=subprocess.PIPE)
    assert process.stdout is not None
    hog = int(process.stdout.readline())
    while driver_sandbox.anonymous_bytes(hog) < 200 << 20:
        time.sleep(0.05)
    return process, hog


def test_the_process_tree_holds_the_agents_descendants(driver: types.ModuleType) -> None:
    process, hog = start_hog_tree(driver)
    try:
        assert driver_sandbox.process_tree(process.pid)[0] == process.pid
        assert hog in driver_sandbox.process_tree(process.pid)
    finally:
        process.kill()
        os.kill(hog, signal.SIGKILL)


def test_a_node_short_of_memory_kills_the_agents_largest_process_over_its_share(
    driver: types.ModuleType, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each process is under the per-process cap; together they pass the agent's share. Under pressure the largest
    (the hog) is killed and the agent itself lives on."""
    monkeypatch.setattr(driver_sandbox, "MEMORY_POLL_SECONDS", 0.05)
    monkeypatch.setattr(driver_sandbox, "node_memory_in_use", lambda: 1.0)
    process, hog = start_hog_tree(driver)
    try:
        with (tmp_path / "claude.log").open("w") as log:
            watcher = threading.Thread(target=driver_sandbox.watch_memory, args=(process, 100 << 20, log), daemon=True)
            watcher.start()
            deadline = time.monotonic() + 20
            while (
                hog in driver_sandbox.process_tree(process.pid)
                and driver_sandbox.anonymous_bytes(hog) > 0
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            assert driver_sandbox.anonymous_bytes(hog) == 0
            assert process.poll() is None
        assert f"killed its largest (pid {hog}" in (tmp_path / "claude.log").read_text()
    finally:
        process.kill()
        with contextlib.suppress(ProcessLookupError):
            os.kill(hog, signal.SIGKILL)


def test_a_node_with_room_leaves_an_agent_over_its_share_alone(
    driver: types.ModuleType, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Below the pressure share the watcher reads one file per poll and kills nothing."""
    monkeypatch.setattr(driver_sandbox, "MEMORY_POLL_SECONDS", 0.05)
    monkeypatch.setattr(driver_sandbox, "node_memory_in_use", lambda: 0.0)
    process, hog = start_hog_tree(driver)
    try:
        with (tmp_path / "claude.log").open("w") as log:
            threading.Thread(target=driver_sandbox.watch_memory, args=(process, 100 << 20, log), daemon=True).start()
            time.sleep(0.5)
        assert driver_sandbox.anonymous_bytes(hog) >= 200 << 20
    finally:
        process.kill()
        os.kill(hog, signal.SIGKILL)


def test_the_node_memory_in_use_is_a_share(driver: types.ModuleType) -> None:
    assert 0.0 < driver_sandbox.node_memory_in_use() < 1.0
