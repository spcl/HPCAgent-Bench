# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The node's CPU topology from ``lscpu -p``: core counts, NUMA domains and the cpu masks of overlapping steps.

Every function but :func:`read` is pure over the parsed rows, so tests feed recorded ``lscpu -p`` outputs.
"""

import dataclasses
import subprocess
from collections.abc import Sequence

from hpcagent_bench.launch.model import Role

__all__ = [
    "COLOCATE_AGENT_CORES",
    "Cpu",
    "colocate_mask",
    "cores_per_domain",
    "domain_step_cores",
    "domains",
    "judge_slots",
    "node_step_cores",
    "parse",
    "physical_cores",
    "read",
    "shard_mask",
]

#: The ``lscpu -p`` columns :func:`parse` reads, in this order.
FIELDS = "CPU,CORE,SOCKET,NODE"
#: Cores the agent step gets on a colocated node (one thread each).
COLOCATE_AGENT_CORES = 8


@dataclasses.dataclass(frozen=True, slots=True)
class Cpu:
    """One logical CPU (hardware thread) of the node."""

    cpu: int
    core: int
    socket: int
    node: int


def parse(text: str) -> tuple[Cpu, ...]:
    """The rows of ``lscpu -p=CPU,CORE,SOCKET,NODE``. A machine without NUMA prints an empty NODE: domain 0."""
    rows = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu, core, socket, node = line.split(",")
        rows.append(Cpu(int(cpu), int(core), int(socket), int(node) if node else 0))
    if not rows:
        raise ValueError("lscpu -p printed no CPU rows")
    return tuple(rows)


def read() -> tuple[Cpu, ...]:
    """This node's CPUs. ``lscpu`` missing or failing is an error: no core count is guessed."""
    out = subprocess.run(["lscpu", f"-p={FIELDS}"], capture_output=True, text=True, check=True).stdout
    return parse(out)


def physical_cores(cpus: Sequence[Cpu]) -> int:
    """Whole-node physical cores, SMT siblings excluded."""
    return len({(c.core, c.socket) for c in cpus})


def cores_per_domain(cpus: Sequence[Cpu]) -> int:
    """Physical cores of the first NUMA domain with CPUs: the cores one graded submission runs on."""
    first = min(c.node for c in cpus)
    return len({c.core for c in cpus if c.node == first})


def domains(cpus: Sequence[Cpu]) -> int:
    return len({c.node for c in cpus})


def judge_slots(cpus: Sequence[Cpu], gpus_per_node: int) -> int:
    """Grading slots per node: one per NUMA domain, at most one per GPU (two slots on a device time contended)."""
    slots = domains(cpus)
    return min(slots, gpus_per_node) if gpus_per_node >= 1 else slots


def node_step_cores(cpus: Sequence[Cpu], cpus_on_node: int | None) -> int:
    """Physical cores a whole-node step owns, for ``--cpus-per-task``.

    ``cpus_on_node`` is ``SLURM_CPUS_ON_NODE`` (hardware threads), None outside a job: then the node's threads.
    """
    logical = len(cpus)
    threads = logical if cpus_on_node is None else cpus_on_node
    return max(threads * physical_cores(cpus) // logical, 1)


def domain_step_cores(cpus: Sequence[Cpu], cpus_on_node: int | None) -> int:
    """Physical cores of a step that stays inside one NUMA domain: the judge refuses CPUs split unevenly over two."""
    return min(cores_per_domain(cpus), node_step_cores(cpus, cpus_on_node))


def hex_mask(cpu_ids: Sequence[int]) -> str:
    """``srun --cpu-bind=mask_cpu`` form of a CPU set: ``0x`` and hex digits, no leading zeros beyond one."""
    return hex(sum(1 << c for c in set(cpu_ids)))


def colocate_mask(cpus: Sequence[Cpu], role: Role, grade_cpus: int) -> str:
    """The ``mask_cpu`` of ``role`` on a colocated node: one thread per core, the last socket's first
    ``grade_cpus`` cores for the judge, the socket below's first :data:`COLOCATE_AGENT_CORES` for the agent
    (the same socket on a one-socket node), the rest for inference. A role left without cores is an error."""
    last = max(c.socket for c in cpus)
    below = last - 1 if last > 0 else last
    owner: dict[int, Role] = {}
    taken = dict.fromkeys(Role, 0)
    mine = []
    for c in cpus:
        if c.core in owner:
            continue
        if c.socket == last and taken[Role.JUDGE] < grade_cpus:
            owner[c.core] = Role.JUDGE
        elif c.socket == below and taken[Role.AGENT] < COLOCATE_AGENT_CORES:
            owner[c.core] = Role.AGENT
        else:
            owner[c.core] = Role.INFERENCE
        taken[owner[c.core]] += 1
        if owner[c.core] == role:
            mine.append(c.cpu)
    if not mine:
        raise ValueError(f"colocate: no CPUs left for the {role.value} step")
    return hex_mask(mine)


def shard_mask(cpus: Sequence[Cpu], slot: int, cores_per_slot: int) -> str:
    """The ``mask_cpu`` of grading slot ``slot``: the first thread of the slot's block of ``cores_per_slot``
    cores, cores taken socket-major. A node with fewer than ``(slot + 1) * cores_per_slot`` cores is an error."""
    firsts: dict[tuple[int, int], int] = {}
    for c in sorted(cpus, key=lambda c: (c.socket, c.core, c.cpu)):
        firsts.setdefault((c.socket, c.core), c.cpu)
    ordered = list(firsts.values())
    if len(ordered) < (slot + 1) * cores_per_slot:
        raise ValueError(f"the node has {len(ordered)} cores, fewer than {slot + 1} slots x {cores_per_slot}")
    return hex_mask(ordered[slot * cores_per_slot : (slot + 1) * cores_per_slot])
