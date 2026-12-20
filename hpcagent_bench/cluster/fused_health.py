# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench health``: current problems of a fused job, from the launcher's event/state logs.

Reports only each line's latest attempt (requeued/superseded failures clear). FAIL: latest attempt exited
non-zero or line dropped unstarted. WARN: idle free nodes while lines queue, stuck running lines with low
node load, unvalidated canon rows, per-key rate-limit/auth errors.
"""

import argparse
import collections
import dataclasses
import datetime
import json
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence

from hpcagent_bench.cluster.fused_schema import INTENDED_NOTES, validate_event

__all__ = [
    "Attempt",
    "Limits",
    "Problem",
    "Running",
    "State",
    "attempts",
    "canon_problems",
    "idle_problems",
    "key_problems",
    "latest",
    "line_problems",
    "main",
    "node_load_problems",
    "read_events",
    "read_events_with_problems",
    "read_state",
    "read_state_with_problems",
    "report",
    "stuck_problems",
]

#: Lines in a per-key proxy log that each record one rate-limit or one auth error.
RATE_LIMIT = re.compile(r"raise RateLimitError\(")
AUTH = re.compile(r"raise (?:AuthenticationError|PermissionDeniedError)\(")
#: A state.json older than this belongs to a launcher that has stopped.
STALE_SECONDS = 600.0


@dataclasses.dataclass(slots=True)
class Attempt:
    """One start of a line and, once it ended, how."""

    name: str
    attempt: int
    run_id: str
    nodes: str
    kind: str
    started: float
    supersedes: tuple[str, ...]
    ended: float | None = None
    status: int | None = None
    note: str = ""

    @property
    def state(self) -> str:
        """``running``, ``done``, ``failed``, or the note of a run that stopped as intended."""
        if self.status is None:
            return "running"
        if self.note in INTENDED_NOTES:
            return self.note
        return "done" if self.status == 0 else "failed"


@dataclasses.dataclass(frozen=True, slots=True)
class Problem:
    """One current problem: ``level`` is FAIL or WARN."""

    level: str
    text: str


@dataclasses.dataclass(frozen=True, slots=True)
class Running:
    """One run state.json lists as running."""

    name: str
    nodes: tuple[str, ...]
    since: float
    server: bool


@dataclasses.dataclass(frozen=True, slots=True)
class State:
    """The launcher's state.json: when it was written, its free nodes, queued line names and running runs."""

    t: float = 0.0
    free: tuple[str, ...] = ()
    queued: tuple[str, ...] = ()
    running: tuple[Running, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class Limits:
    """When a free node counts as idle and a running command line as stuck."""

    idle_minutes: float = 30.0
    stuck_minutes: float = 60.0
    stuck_load: float = 1.5


DEFAULT_LIMITS = Limits()


def split_nodes(text: str) -> tuple[str, ...]:
    """The node names of a comma-separated list."""
    return tuple(node for node in text.split(",") if node)


def read_state_with_problems(log_dir: pathlib.Path) -> tuple[State, list[Problem]]:
    """``log_dir``'s state.json and any problem with the file: a corrupt record is reported, never raised."""
    # A second launcher in one job writes its own state.*.json: report the union, never just the main one.
    paths = [log_dir / "state.json", *sorted(log_dir.glob("state.*.json"))]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        return State(), []
    states: list[State] = []
    problems: list[Problem] = []
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            running = tuple(
                Running(
                    str(entry["name"]), split_nodes(str(entry["nodes"])), float(entry["since"]), bool(entry["server"])
                )
                for entry in raw.get("running", [])
            )
            states.append(
                State(float(raw["t"]), split_nodes(str(raw.get("free", ""))), tuple(raw.get("queued", [])), running)
            )
        except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
            problems.append(Problem("WARN", f"{path}: unreadable state record ({exc})"))
    free: list[str] = []
    queued: list[str] = []
    running: list[Running] = []
    for state in states:
        free.extend(node for node in state.free if node not in free)
        queued.extend(name for name in state.queued if name not in queued)
        running.extend(entry for entry in state.running if entry not in running)
    return State(max((state.t for state in states), default=0.0), tuple(free), tuple(queued), tuple(running)), problems


def read_state(log_dir: pathlib.Path) -> State:
    """``log_dir``'s state.json; an empty state without one or with a corrupt record."""
    return read_state_with_problems(log_dir)[0]


def stamp(text: str) -> float:
    """The epoch seconds of an ISO time, honouring its offset: date -Is stamps a launcher in its own TZ while
    state.json's ``t`` is epoch; a local-time parse shifted every duration by the TZ difference."""
    return datetime.datetime.fromisoformat(text).timestamp()


def read_events_with_problems(log_dir: pathlib.Path) -> tuple[list[dict[str, str]], list[Problem]]:
    """The launcher's events, in order. A torn last line (the launcher writing), a corrupt record or an event
    outside the shared vocabulary is reported as a WARN, never raised."""
    # The main launcher and a second one (state/events suffixed by its first index or step) share the log dir.
    paths = [log_dir / "events.jsonl", *sorted(log_dir.glob("events.*.jsonl"))]
    events: list[dict[str, str]] = []
    problems: list[Problem] = []
    for path in (path for path in paths if path.is_file()):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        whole = lines if text.endswith("\n") else lines[:-1]
        for number, line in enumerate(whole, start=1):
            if not line:
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("not an event record")
                event = {str(key): str(value) for key, value in event.items()}
            except (ValueError, TypeError) as exc:
                problems.append(Problem("WARN", f"{path}:{number}: unreadable event ({exc})"))
                continue
            bad = validate_event(event)
            if bad:
                problems.append(Problem("WARN", f"{path}:{number}: {bad}"))
                continue
            events.append(event)
    return events, problems


def read_events(log_dir: pathlib.Path) -> list[dict[str, str]]:
    """The launcher's usable events, in order."""
    return read_events_with_problems(log_dir)[0]


def attempts(events: Iterable[Mapping[str, str]]) -> list[Attempt]:
    """Every start, in order, with the end that matched its run id."""
    by_run: dict[str, Attempt] = {}
    for event in events:
        kind = event.get("event")
        if kind == "start":
            by_run[event["run_id"]] = Attempt(
                name=event["name"],
                attempt=int(event.get("attempt") or 1),
                run_id=event["run_id"],
                nodes=event.get("nodes", ""),
                kind=event.get("kind", "command"),
                started=stamp(event["t"]),
                supersedes=tuple(name for name in event.get("supersedes", "").split(",") if name),
            )
        elif kind == "end" and event.get("run_id") in by_run:
            run = by_run[event["run_id"]]
            run.ended = stamp(event["t"])
            run.status = int(event.get("status") or 0)
            run.note = event.get("note", "")
        elif kind == "server" and by_run:
            # The start event just before belongs to this pool server.
            list(by_run.values())[-1].kind = "server"
    return list(by_run.values())


def latest(runs: Sequence[Attempt]) -> dict[str, Attempt]:
    """The latest attempt of each line name."""
    newest: dict[str, Attempt] = {}
    for run in runs:
        if run.name not in newest or run.started >= newest[run.name].started:
            newest[run.name] = run
    return newest


def superseded(newest: Mapping[str, Attempt]) -> set[str]:
    """The names a line that did not fail replaces."""
    return {name for run in newest.values() if run.state != "failed" for name in run.supersedes}


def line_problems(events: Sequence[Mapping[str, str]]) -> list[Problem]:
    """FAIL for every line whose latest attempt failed, and every line dropped unstarted, unless replaced."""
    newest = latest(attempts(events))
    replaced = superseded(newest)
    problems = [
        Problem(
            "FAIL",
            f"{run.name}: attempt {run.attempt} (run {run.run_id}) ended with status {run.status} on {run.nodes}",
        )
        for run in newest.values()
        if run.state == "failed" and run.name not in replaced
    ]
    for event in events:
        name = event.get("name", "")
        if event.get("event") == "dropped" and name not in newest and name not in replaced:
            problems.append(Problem("FAIL", f"{name}: never started ({event.get('reason', '')})"))
    return problems


def idle_problems(events: Sequence[Mapping[str, str]], state: State, now: float, limits: Limits) -> list[Problem]:
    """WARN per free node without a run for ``limits.idle_minutes`` while lines wait."""
    if not state.queued or not state.free:
        return []
    last_use: dict[str, float] = {}
    first = stamp(events[0]["t"]) if events else now
    for event in events:
        if event.get("event") in ("start", "end"):
            for node in event.get("nodes", "").split(","):
                last_use[node] = stamp(event["t"])
    problems = []
    for node in state.free:
        idle = (now - last_use.get(node, first)) / 60
        if idle >= limits.idle_minutes:
            problems.append(Problem("WARN", f"{node}: idle {idle:.0f} min while {len(state.queued)} line(s) wait"))
    return problems


def node_loads(nodes: Iterable[str]) -> dict[str, float]:
    """``CPULoad`` of each node as ``scontrol`` reports it; empty without scontrol or on failure."""
    names = sorted(set(nodes))
    if not names or shutil.which("scontrol") is None:
        return {}
    shown = subprocess.run(
        ["scontrol", "-o", "show", "node", ",".join(names)], capture_output=True, text=True, check=False, timeout=60
    )
    loads = {}
    for line in shown.stdout.splitlines():
        name = re.search(r"NodeName=(\S+)", line)
        load = re.search(r"CPULoad=([0-9.]+)", line)
        if name and load:
            loads[name.group(1)] = float(load.group(1))
    return loads


def node_load_problems(nodes: Iterable[str], loads: Mapping[str, float]) -> list[Problem]:
    """WARN naming scontrol whenever a stuck check could not read a node's load: silently skipping it made
    every stuck line look healthy."""
    names = sorted(set(nodes))
    if not names:
        return []
    if shutil.which("scontrol") is None:
        return [Problem("WARN", f"scontrol unavailable: cannot check the load of {', '.join(names)}")]
    missing = [name for name in names if name not in loads]
    if missing:
        return [Problem("WARN", f"scontrol gave no CPULoad for {', '.join(missing)}: stuck checks skipped there")]
    return []


def stuck_problems(
    state: State, runs: Mapping[str, Attempt], loads: Mapping[str, float], now: float, limits: Limits
) -> list[Problem]:
    """WARN per command line running ``limits.stuck_minutes`` whose every node reports a load of at most
    ``limits.stuck_load``."""
    problems = []
    for entry in state.running:
        run = runs.get(entry.name)
        if entry.server or run is None or run.kind != "command":
            continue
        minutes = (now - entry.since) / 60
        nodes = entry.nodes
        if minutes < limits.stuck_minutes or not nodes or any(node not in loads for node in nodes):
            continue
        if all(loads[node] <= limits.stuck_load for node in nodes):
            shown = ", ".join(f"{node} {loads[node]:.1f}" for node in nodes)
            problems.append(Problem("WARN", f"{run.name}: running {minutes:.0f} min at load {shown}"))
    return problems


def run_dirs(roots: Iterable[pathlib.Path], run_ids: Iterable[str]) -> dict[str, pathlib.Path]:
    """The run directory of each run id under ``roots`` (``<root>/<experiment>/<run id>``)."""
    wanted = set(run_ids)
    found: dict[str, pathlib.Path] = {}
    for root in roots:
        for experiment in root.iterdir() if root.is_dir() else ():
            for run_id in wanted - found.keys():
                if (experiment / run_id).is_dir():
                    found[run_id] = experiment / run_id
    return found


def canon_problems(databases: Iterable[pathlib.Path]) -> list[Problem]:
    """WARN per database and column with ``canon`` rows that ran but failed validation."""
    problems = []
    for path in databases:
        if not path.is_file():
            problems.append(Problem("WARN", f"{path}: no such database: canon checks skipped"))
            continue
        try:
            with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5) as con:
                rows = con.execute(
                    "select column, count(*), group_concat(distinct kernel) from canon "
                    "where validated = 0 and status = 'ok' group by column"
                ).fetchall()
        except sqlite3.Error as exc:
            problems.append(Problem("WARN", f"{path}: unreadable canon table ({exc})"))
            continue
        for column, count, kernels in rows:
            names = sorted(str(kernels).split(","))
            more = f" (+{len(names) - 5})" if len(names) > 5 else ""
            problems.append(
                Problem("WARN", f"{path}: {count} {column} row(s) failed validation: {', '.join(names[:5])}{more}")
            )
    return problems


def key_problems(dirs: Mapping[str, pathlib.Path]) -> list[Problem]:
    """WARN per run and key slot with rate-limit or auth errors in its proxy logs."""
    problems = []
    for run_id, run_dir in sorted(dirs.items()):
        counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
        logs = sorted(run_dir.glob("agents/node-*/litellm-k*.log"))
        if not logs:
            problems.append(
                Problem("WARN", f"run {run_id}: no proxy logs under {run_dir}/agents/node-*/litellm-k*.log")
            )
        for log in logs:
            slot = log.stem.removeprefix("litellm-")
            text = log.read_text(encoding="utf-8", errors="replace")
            counts[slot][0] += len(RATE_LIMIT.findall(text))
            counts[slot][1] += len(AUTH.findall(text))
        for slot, (limited, refused) in sorted(counts.items()):
            if refused:
                problems.append(Problem("FAIL", f"run {run_id} key slot {slot}: {refused} auth error(s)"))
            if limited:
                problems.append(Problem("WARN", f"run {run_id} key slot {slot}: {limited} rate-limit error(s)"))
    return problems


def report(
    log_dir: pathlib.Path,
    runs_roots: Sequence[pathlib.Path],
    databases: Sequence[pathlib.Path],
    limits: Limits = DEFAULT_LIMITS,
    now: float | None = None,
) -> tuple[list[Problem], list[str]]:
    """The current problems and one summary line per state."""
    now = time.time() if now is None else now
    events, event_problems = read_events_with_problems(log_dir)
    state, state_problems = read_state_with_problems(log_dir)
    runs = attempts(events)
    newest = latest(runs)
    problems = line_problems(events) + event_problems + state_problems
    # A launcher rewrites state.json every round (30 s by default). Stale state with work still listed means
    # the launcher died and left its last running list behind: that is a FAIL, not "no checks to run".
    active = bool(state.running or state.queued)
    age = now - state.t
    stale = active and age >= STALE_SECONDS
    live = bool(state.running) and not stale
    if stale:
        problems.append(
            Problem(
                "FAIL",
                f"state.json is {age:.0f}s old with {len(state.running)} running and {len(state.queued)} queued line(s): "
                "the launcher died",
            )
        )
    elif active:
        if state.queued and not state.running:
            problems.append(
                Problem(
                    "WARN", f"state.json: {len(state.queued)} line(s) queued with no running line: the launcher is idle"
                )
            )
        if state.running:
            problems += idle_problems(events, state, now, limits)
            nodes = [node for entry in state.running for node in entry.nodes]
            loads = node_loads(nodes)
            problems += stuck_problems(state, newest, loads, now, limits)
            problems += node_load_problems(nodes, loads)
    dirs = run_dirs(runs_roots, [run.run_id for run in newest.values()])
    if newest and not runs_roots:
        problems.append(Problem("WARN", "--runs-root not given: cannot check key logs of the started runs"))
    found = [*databases, *(db for run_dir in dirs.values() for db in sorted(run_dir.glob("*.db")))]
    if not found:
        problems.append(Problem("WARN", "--db not given and no results database in --runs-root: canon checks skipped"))
    problems += canon_problems(found)
    problems += key_problems(dirs)
    replaced = superseded(newest)
    states = collections.Counter(
        "superseded" if name in replaced and run.state == "failed" else run.state for name, run in newest.items()
    )
    summary = [
        f"lines: {', '.join(f'{count} {name}' for name, count in sorted(states.items())) or 'none started'}"
        + (f", {len(state.queued)} queued" if state.queued else ""),
    ]
    if live:
        summary.append(f"free nodes: {','.join(state.free) or 'none'}")
    return problems, summary


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report; exit 1 when there is a current problem."""
    parser = argparse.ArgumentParser(prog="hpcagent-bench health", description="the current problems of a fused job")
    parser.add_argument("log_dir", type=pathlib.Path, help="the fused job's logs folder (<instances dir>/logs)")
    parser.add_argument(
        "--runs-root",
        type=pathlib.Path,
        action="append",
        default=[],
        help="required for the key-log and per-run canon checks: where run dirs live",
    )
    parser.add_argument(
        "--db",
        type=pathlib.Path,
        action="append",
        default=[],
        help="required for canon checks without --runs-root: an extra results database",
    )
    parser.add_argument("--idle-minutes", type=float, default=30.0)
    parser.add_argument("--stuck-minutes", type=float, default=60.0)
    parser.add_argument("--stuck-load", type=float, default=1.5)
    parser.add_argument("--history", action="store_true", help="also list every attempt of every line")
    args = parser.parse_args(argv)
    limits = Limits(args.idle_minutes, args.stuck_minutes, args.stuck_load)
    problems, summary = report(args.log_dir, args.runs_root, args.db, limits)
    for problem in problems:
        print(f"{problem.level} {problem.text}")
    for line in summary:
        print(line)
    if args.history:
        for run in attempts(read_events(args.log_dir)):
            print(f"  {run.name} attempt {run.attempt} run {run.run_id} {run.state} {run.nodes}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
