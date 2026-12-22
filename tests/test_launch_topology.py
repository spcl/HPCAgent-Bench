# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch.topology over synthetic ``lscpu -p`` outputs, and its masks against the shell launcher's awk on the same
outputs (the parity harness of slice L0; it goes with run_cluster.sh)."""

import pathlib
import stat
import subprocess

import pytest

from hpcagent_bench import paths
from hpcagent_bench.launch import topology
from hpcagent_bench.launch.model import Role

CLUSTER = paths.ROOT / "hpcagent_bench" / "cluster"


def lscpu_text(sockets: int, cores: int, threads: int, domains_per_socket: int) -> str:
    """``lscpu -p=CPU,CORE,SOCKET,NODE`` as Linux numbers a node: every core's first thread, then the siblings."""
    total = sockets * cores
    lines = ["# CPU,Core,Socket,Node"]
    for thread in range(threads):
        for core in range(total):
            socket = core // cores
            node = socket * domains_per_socket + (core % cores) * domains_per_socket // cores
            lines.append(f"{thread * total + core},{core},{socket},{node}")
    return "\n".join(lines) + "\n"


#: (sockets, cores per socket, threads per core, NUMA domains per socket)
SHAPES = {
    "two-socket-smt2-nps4": (2, 64, 2, 4),
    "four-socket-smt2": (4, 24, 2, 1),
    "one-socket-no-smt": (1, 72, 1, 1),
}
#: The masks job_step.sh's awk gave slots 0 and 1 of half a domain each.
SHARD_MASKS = {
    "two-socket-smt2-nps4": ("0xff", "0xff00"),
    "four-socket-smt2": ("0xfff", "0xfff000"),
    "one-socket-no-smt": ("0xfffffffff", "0xfffffffff000000000"),
}


@pytest.mark.parametrize(
    ("shape", "physical", "per_domain", "domains"),
    [("two-socket-smt2-nps4", 128, 16, 8), ("four-socket-smt2", 96, 24, 4), ("one-socket-no-smt", 72, 72, 1)],
)
def test_core_counts(shape: str, physical: int, per_domain: int, domains: int) -> None:
    cpus = topology.parse(lscpu_text(*SHAPES[shape]))
    assert topology.physical_cores(cpus) == physical
    assert topology.cores_per_domain(cpus) == per_domain
    assert topology.domains(cpus) == domains
    # A whole-node step owns the physical cores; a job given half the threads owns half of them.
    assert topology.node_step_cores(cpus, None) == physical
    assert topology.node_step_cores(cpus, len(cpus) // 2) == max(physical // 2, 1)


def test_a_node_without_numa_is_one_domain_and_slots_never_exceed_gpus() -> None:
    cpus = topology.parse("# CPU,Core,Socket,Node\n0,0,0,\n1,1,0,\n")
    assert topology.domains(cpus) == 1
    four_domains = topology.parse(lscpu_text(1, 8, 1, 4))
    assert topology.judge_slots(four_domains, 0) == 4
    assert topology.judge_slots(four_domains, 2) == 2


def test_colocate_masks_split_a_small_node() -> None:
    # Two sockets of four cores, SMT2: the judge takes socket 1's first two cores, the agent all of socket 0.
    cpus = topology.parse(lscpu_text(2, 4, 2, 1))
    assert topology.colocate_mask(cpus, Role.JUDGE, 2) == "0x30"
    assert topology.colocate_mask(cpus, Role.AGENT, 2) == "0xf"
    assert topology.colocate_mask(cpus, Role.INFERENCE, 2) == "0xc0"
    assert topology.mask_cores("0xc0") == 2
    with pytest.raises(ValueError, match="no CPUs left for the inference step"):
        topology.colocate_mask(topology.parse(lscpu_text(1, 4, 1, 1)), Role.INFERENCE, 2)


def test_a_shard_mask_keys_a_core_by_socket_too() -> None:
    """lscpu --physical numbering repeats core ids per socket: socket 1 is no SMT sibling of socket 0."""
    per_socket = "\n".join(f"{cpu},{cpu % 4},{cpu // 4},{cpu // 4}" for cpu in range(8))
    assert topology.shard_mask(topology.parse(per_socket), 1, 4) == "0xf0"


def test_shard_mask_refuses_more_slots_than_cores() -> None:
    cpus = topology.parse(lscpu_text(2, 4, 2, 1))
    assert topology.shard_mask(cpus, 1, 4) == "0xf0"
    with pytest.raises(ValueError, match="fewer than 3 slots x 4"):
        topology.shard_mask(cpus, 2, 4)


def shell_function(path: pathlib.Path, name: str) -> str:
    """The text of shell function ``name`` of ``path``, through its closing brace at column 0."""
    lines = path.read_text().splitlines()
    start = lines.index(f"{name}() {{")
    stop = lines.index("}", start)
    return "\n".join(lines[start : stop + 1])


@pytest.fixture
def fake_lscpu(tmp_path: pathlib.Path) -> pathlib.Path:
    """A bin dir whose ``lscpu -p=CPU,CORE,SOCKET`` prints the first three columns of ``$LSCPU_FIXTURE``."""
    script = tmp_path / "lscpu"
    script.write_text('#!/bin/sh\ncut -d, -f1-3 "$LSCPU_FIXTURE"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def shell(bin_dir: pathlib.Path, fixture: pathlib.Path, script: str) -> str:
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "LSCPU_FIXTURE": str(fixture)}
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.parametrize("shape", SHAPES)
def test_masks_match_the_shell_launcher(shape: str, fake_lscpu: pathlib.Path, tmp_path: pathlib.Path) -> None:
    text = lscpu_text(*SHAPES[shape])
    fixture = tmp_path / "lscpu.csv"
    fixture.write_text(text)
    cpus = topology.parse(text)
    # Half a domain, so every role keeps cores on the one-socket shape too.
    grade_cpus = topology.cores_per_domain(cpus) // 2
    colocate = shell_function(CLUSTER / "run_cluster.sh", "colocate_mask")
    flags = {Role.JUDGE: "--judge-node", Role.AGENT: "--agent-node", Role.INFERENCE: "--vllm-node"}
    for role, flag in flags.items():
        want = shell(fake_lscpu, fixture, f"GRADE_CPUS={grade_cpus}\n{colocate}\ncolocate_mask {flag}")
        assert topology.colocate_mask(cpus, role, grade_cpus) == want, role
    assert tuple(topology.shard_mask(cpus, slot, grade_cpus) for slot in range(2)) == SHARD_MASKS[shape]
