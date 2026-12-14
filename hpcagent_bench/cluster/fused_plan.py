#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The instances file and the allocation of one fused experiment job (launch_fused.sbatch).

    fused_plan.py <instances> [--max-nodes N] [--max-hours H] < lines

Each stdin line is one staged setup, tab-separated: ``<name> <nodes> <walltime> <checkout> <words> <env file>``,
``<words>`` the line's own space-separated ``KEY=VALUE`` words (may be empty). The instances file gets one launcher
line per setup, in input order, each with ``FUSED_LINE_MIN_LEFT`` set to its walltime: a setup never starts without
its whole wall clock. The allocation is ``--max-nodes`` nodes (every setup at
once when unset) and the makespan of the launcher's own greedy schedule on them: whenever nodes free up, every
queued line that fits starts, in file order. Prints ``nodes=<N>`` and ``time=<HH:MM:SS>``. A setup wider than the
allocation, or a makespan past ``--max-hours``, is refused.
"""

import argparse
import heapq
import pathlib
import sys
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, PositiveInt

from hpcagent_bench.cluster.reservations import clock_of, seconds_of


class Line(BaseModel):
    """One staged setup: a launcher line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    nodes: PositiveInt
    seconds: PositiveInt
    checkout: pathlib.Path
    words: tuple[str, ...]
    env: pathlib.Path

    def text(self) -> str:
        """The instances-file line."""
        words = " ".join((f"FUSED_LINE_MIN_LEFT={self.seconds}", *self.words))
        return f"{self.name} {self.nodes} {self.checkout} {words} {self.env}\n"


def parse(rows: Sequence[str]) -> list[Line]:
    """The setups of the tab-separated ``rows``."""
    lines = []
    for row in rows:
        name, nodes, walltime, checkout, words, env = row.rstrip("\n").split("\t")
        lines.append(
            Line(
                name=name,
                nodes=int(nodes),
                seconds=seconds_of(walltime),
                checkout=pathlib.Path(checkout),
                words=tuple(words.split()),
                env=pathlib.Path(env),
            )
        )
    return lines


def makespan(lines: Sequence[Line], nodes: int) -> int:
    """Seconds until the last of ``lines`` ends on ``nodes`` nodes, scheduled as launch_fused.sbatch does: at every
    end, each queued line that fits the free nodes starts, in file order."""
    queue = list(lines)
    running: list[tuple[int, int]] = []  # heap of (end, nodes)
    free, now = nodes, 0
    while queue:
        waiting = []
        for line in queue:
            if line.nodes <= free:
                free -= line.nodes
                heapq.heappush(running, (now + line.seconds, line.nodes))
            else:
                waiting.append(line)
        queue = waiting
        if queue:
            now, freed = heapq.heappop(running)
            free += freed
            while running and running[0][0] == now:
                free += heapq.heappop(running)[1]
    return max(running)[0]


def allocation(lines: Sequence[Line], max_nodes: int | None, max_hours: int | None) -> tuple[int, int]:
    """The fused job's nodes and seconds; refuses a setup wider than the nodes and a makespan past ``max_hours``."""
    if not lines:
        raise SystemExit("fused_plan: no setup to plan")
    nodes = sum(line.nodes for line in lines) if max_nodes is None else max_nodes
    wide = [line.name for line in lines if line.nodes > nodes]
    if wide:
        raise SystemExit(f"fused_plan: {', '.join(wide)} need more than the allocation's {nodes} nodes (max_nodes)")
    seconds = makespan(lines, nodes)
    if max_hours is not None and seconds > max_hours * 3600:
        raise SystemExit(
            f"fused_plan: {len(lines)} setups on {nodes} nodes take {clock_of(seconds)}, past the {max_hours} h time "
            "limit: raise max_nodes, or split the experiment"
        )
    return nodes, seconds


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: write the instances file, print the allocation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instances", type=pathlib.Path)
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--max-hours", type=int)
    args = parser.parse_args(argv)
    lines = parse(sys.stdin.readlines())
    nodes, seconds = allocation(lines, args.max_nodes, args.max_hours)
    args.instances.write_text("".join(line.text() for line in lines), encoding="utf-8")
    sys.stdout.write(f"nodes={nodes}\ntime={clock_of(seconds)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
