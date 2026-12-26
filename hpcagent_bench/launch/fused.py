# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The fused launcher: one allocation running many independent runs under ``HPCAGENT_BENCH_RUN_ID=<job id><k>``.

    sbatch --nodes=<n> --time=<hh:mm:ss> hpcagent_bench/cluster/launch_fused.sbatch <instances>

Each line of ``<instances>`` gets a node slice as its own job would, and ended runs free nodes for queued lines. The
settings are the :class:`~hpcagent_bench.launch.model.FusedConfig` in ``fused.json`` beside the instances file
(``fused_plan`` writes it). ``FUSED_NODES`` and ``FUSED_FIRST_INDEX`` are operator transport for a second launcher
inside the same allocation. Lines (``#`` comments) start in file order as nodes free::

    <name> <nodes> <checkout> [KEY=VALUE ...] KIND=setup <env file>    one setup (services.sbatch)
    <name> <nodes> <checkout> [KEY=VALUE ...] KIND=command -- <cmd>    a command run in <checkout>
    @hold                                                             release no node
    @serve <name> <nodes> <checkout> KIND=server SERVE_POOL=<pool> ... -- <command>

``FUSED_AFTER=<names>`` waits for prior lines, ``FUSED_SUPERSEDES=<names>`` marks replaced ones and
``FUSED_LINE_MIN_LEFT=<seconds>`` is a per-line start floor. Events and state use the vocabulary of
:mod:`hpcagent_bench.cluster.fused_schema`. ``INFERENCE_SOURCE=pool`` setups use live ``INFERENCE_POOL_DIR`` servers
started from the matching ``@serve`` template; servers are replaced or stopped with their users, and ``reassign`` adds
servers for the pools with the most unstarted pool-demand episodes.
"""

import contextlib
import dataclasses
import datetime
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import time

from hpcagent_bench.cluster import fused_health
from hpcagent_bench.launch import model, procs, slurm

__all__ = ["CONFIG_NAME", "Launcher", "QueuedLine", "main", "parse_line"]

#: The launcher settings file beside an instances file.
CONFIG_NAME = "fused.json"
#: Polls in a row without an answer from squeue after which a launcher with nothing running gives up on its queue
#: (ten minutes at the default ``scheduler.fused_poll_seconds``).
ROUNDS_WITHOUT_TIME = 20
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
#: The longest note a run may leave.
NOTE_BYTES = 64


@dataclasses.dataclass(frozen=True, slots=True)
class QueuedLine:
    """One launcher line. ``argv`` is the command after ``--``, ``env_file`` the setup's env file otherwise."""

    name: str
    nodes: int
    checkout: str
    #: The leading KEY=VALUE words, every one of them exported to the run.
    exports: dict[str, str]
    argv: tuple[str, ...] = ()
    env_file: str = ""

    @property
    def kind(self) -> str:
        """The line's KIND (setup, command, server), "" when it states none: such a line is dropped, not guessed."""
        return self.exports.get("KIND", "")

    def names(self, key: str) -> list[str]:
        return [name for name in self.exports.get(key, "").split(",") if name]


def parse_line(text: str) -> QueuedLine:
    """``<name> <nodes> <checkout> [KEY=VALUE ...] (<env file> | -- <cmd>)``; ``nodes`` is 0 for a malformed line."""
    words = text.split()
    name = words[0] if words else "unnamed"
    if len(words) < 4 or not words[1].isdecimal():
        return QueuedLine(name, 0, "", {})
    rest = words[3:]
    exports: dict[str, str] = {}
    while rest and ASSIGNMENT.match(rest[0]):
        word = rest.pop(0).partition("=")
        exports[word[0]] = word[2]
    argv = tuple(rest[1:]) if rest[:1] == ["--"] else ()
    env_file = rest[0] if rest and rest[0] != "--" else ""
    return QueuedLine(name, int(words[1]), words[2], exports, argv, env_file)


@dataclasses.dataclass(slots=True)
class Run:
    """One started line. ``popen`` is None when it could not be spawned, and ``spawn_status`` then says why."""

    line: QueuedLine
    name: str
    run_id: str
    nodes: list[str]
    since: int
    popen: subprocess.Popen[bytes] | None
    spawn_status: int = 0
    #: The pool this run serves, "" for a run that is no server.
    server_pool: str = ""
    #: The pool this run's setup is served from, "" for none.
    user_pool: str = ""
    #: A server the launcher stopped: its exit is no failure.
    retired: bool = False

    def status(self) -> int | None:
        if self.popen is None:
            return self.spawn_status
        code = self.popen.poll()
        return None if code is None else procs.exit_status(code)


def stamp() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def say(text: str) -> None:
    print(f"{stamp()} {text}", flush=True)


def complain(text: str) -> None:
    print(f"{stamp()} {text}", file=sys.stderr, flush=True)


class Launcher:
    """One launch of an instances file over the job's nodes."""

    __slots__ = (
        "attempts",
        "auto_free",
        "batch_host",
        "claims",
        "config",
        "dropped",
        "ended",
        "env",
        "event_failed",
        "events",
        "recorded",
        "free",
        "hold_nodes",
        "idle_since",
        "index",
        "instances",
        "job",
        "logs",
        "queue",
        "runs",
        "serve_count",
        "state",
        "taken",
        "templates",
        "rounds_without_time",
        "total_nodes",
        "warned_time_unknown",
    )

    def __init__(self, instances: pathlib.Path) -> None:
        env = os.environ
        self.instances = instances
        self.config = model.load_fused_config(instances.parent / CONFIG_NAME)
        self.job = env.get("SLURM_JOB_ID", "")
        if not self.job:
            raise slurm.SlurmError("SLURM_JOB_ID is unset: not inside an allocation")
        self.logs = instances.parent / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        # A second launcher in the same job (a step on freed nodes) keeps its own state and events: one launcher
        # must never overwrite the other's record of what is running.
        step = env.get("SLURM_STEP_ID", "")
        first = env.get("FUSED_FIRST_INDEX", "")
        tag = f".{step or f'first{first}'}" if step or first else ""
        self.events = self.logs / f"events{tag}.jsonl"
        self.state = self.logs / f"state{tag}.json"
        self.event_failed = False
        #: Every event of this launcher, as written to its log.
        self.recorded: list[dict[str, str]] = []
        # A step launcher on FUSED_NODES does not own or release its nodes.
        self.auto_free = not env.get("FUSED_NODES")
        self.batch_host = env.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
        nodelist = env.get("FUSED_NODES") or env.get("SLURM_JOB_NODELIST", "")
        if not nodelist:
            raise slurm.SlurmError("SLURM_JOB_NODELIST is unset: not inside an allocation")
        try:
            self.free = slurm.hostnames(nodelist)
        except slurm.SlurmError as exc:
            self.event("warn", source="scontrol", reason="unavailable")
            raise slurm.SlurmError(f"scontrol cannot list {nodelist}; refusing to start: {exc}") from exc
        self.total_nodes = len(self.free)
        #: The environment every run starts from.
        self.env = dict(env)
        if step:
            # Inside a step (srun --overlap), SLURM_CPUS_ON_NODE is the step's CPU count: expose the job's per-node
            # count, and do not hand the step's CPU binding to the role sruns.
            cpus, nodes = slurm.run(["squeue", "-h", "-j", self.job, "-o", "%C %D"]).split()
            self.env["SLURM_CPUS_ON_NODE"] = str(int(cpus) // int(nodes))
            for name in ("", "_LIST", "_TYPE", "_VERBOSE"):
                self.env.pop(f"SLURM_CPU_BIND{name}", None)
        #: The lines that never started.
        self.dropped: list[str] = []
        #: The @serve templates (pool -> line), started by fill and reassign, never queued.
        self.templates: dict[str, QueuedLine] = {}
        self.serve_count: dict[str, int] = {}
        self.queue: list[QueuedLine] = []
        #: Every line name taken so far, and those whose run ended: FUSED_AFTER's two sets.
        self.taken: set[str] = set()
        self.ended: set[str] = set()
        self.runs: list[Run] = []
        self.attempts: dict[str, int] = {}
        self.hold_nodes = False
        self.idle_since = 0.0
        self.warned_time_unknown = False
        #: Rounds in a row in which squeue could not tell the time left.
        self.rounds_without_time = 0
        if self.config.inbox is not None:
            (self.config.inbox / "taken").mkdir(parents=True, exist_ok=True)
        # Every launcher claims its run ids under a shared directory: without one, two launchers of the same job
        # would hand two lines the same run id (and write into the same run directory).
        self.index = int(first or 1) - 1
        scratch = env.get("SCRATCH") or env.get("HPCAGENT_BENCH_SCRATCH")
        if not scratch:
            raise slurm.SlurmError("SCRATCH and HPCAGENT_BENCH_SCRATCH are unset: no folder to claim run ids in")
        self.claims = pathlib.Path(scratch) / ".hpcagent-bench-run-ids" / self.job
        self.claims.mkdir(parents=True, exist_ok=True)

    def event(self, what: str, /, **fields: str) -> None:
        record = {"t": stamp(), "job": os.environ.get("SLURM_JOB_ID", ""), "event": what, **fields}
        self.recorded.append(record)
        try:
            with self.events.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError as exc:
            complain(f"launch_fused: could not append a {what} event to {self.events}: {exc}")
            self.event_failed = True

    def drop_line(self, name: str, reason: str, detail: str = "") -> None:
        """A line that will never start fails the job; the event carries the reason."""
        say(f"never started ({detail or reason}): {name}")
        self.event("dropped", name=name, reason=reason)
        self.dropped.append(name)

    def take_lines(self, path: pathlib.Path) -> None:
        """Queue runs and register @serve templates; malformed, duplicated or oversized lines are dropped."""
        lines = path.read_text(encoding="utf-8").splitlines()
        raw = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
        for text in raw:
            if text.strip() == "@hold":
                self.auto_free = False
            elif text.startswith("@serve "):
                self.take_server(text.removeprefix("@serve "))
        for text in raw:
            if text.strip() == "@hold" or text.startswith("@serve "):
                continue
            line = parse_line(text)
            if line.kind not in ("setup", "command") and line.nodes:
                self.drop_line(line.name, "bad-kind")
            elif not set(line.names("FUSED_AFTER")) <= self.taken:
                self.drop_line(line.name, "unknown-after", "FUSED_AFTER names a line no earlier line is")
            elif 1 <= (need := self.need(line)) <= self.total_nodes:
                self.queue.append(line)
                self.taken.add(line.name)
                self.event("queued", name=line.name, nodes=str(need), kind=line.kind)
            else:
                self.drop_line(line.name, "too-wide", f"{need} nodes, the launcher has {self.total_nodes}")

    def take_server(self, text: str) -> None:
        words = text.split()
        if len(words) < 3 or not words[1].isdecimal():
            self.drop_line(words[0] if words else "unnamed", "bad-serve")
            return
        line = parse_line(text)
        pool = line.exports.get("SERVE_POOL", "")
        if line.exports.get("KIND") != "server":
            self.drop_line(words[0], "bad-kind")
        elif not pool:
            self.drop_line(words[0], "no-pool")
        elif pool in self.templates:
            self.drop_line(words[0], "duplicate-pool")
        else:
            self.serve_count[pool] = 0
            self.templates[pool] = line
            # Remove stale server files from other jobs.
            own = re.compile(rf"{re.escape(self.job)}[0-9]{{2,}}\.json")
            for stale in pathlib.Path(pool, "servers").glob("*.json"):
                if not own.fullmatch(stale.name):
                    say(f"removed {stale}: another job's server")
                    stale.unlink(missing_ok=True)

    def read_inbox(self) -> None:
        """Take newly dropped lines files oldest first."""
        inbox = self.config.inbox
        if inbox is None:
            return
        found = []
        for path in inbox.glob("*"):
            if path.name.startswith("."):
                continue
            # Whoever filled the inbox may take a file back between the listing and the stat.
            with contextlib.suppress(FileNotFoundError):
                if path.is_file():
                    found.append((path.stat().st_mtime, path))
        for entry in sorted(found):
            path = entry[1]
            taken = inbox / "taken" / f"{time.strftime('%Y%m%d-%H%M%S')}-{path.name}"
            try:
                path.rename(taken)
            except OSError as exc:
                complain(f"launch_fused: cannot take {path}: {exc}")
                continue
            say(f"inbox: {taken}")
            try:
                self.take_lines(taken)
            except (OSError, UnicodeDecodeError) as exc:
                # The other runs of the allocation go on, and the job still ends as failed.
                self.drop_line(path.name, "unreadable", f"{taken}: {exc}")

    def line_pool(self, line: QueuedLine) -> str:
        """The pool of an INFERENCE_SOURCE=pool setup line, else ""."""
        env_file = pathlib.Path(line.env_file)
        if not line.env_file or not env_file.is_file():
            return ""
        entries = env_file.read_text().splitlines()
        if "INFERENCE_SOURCE=pool" not in entries:
            return ""
        pools = [entry.partition("=")[2] for entry in entries if entry.startswith("INFERENCE_POOL_DIR=")]
        return pools[-1] if pools else ""

    def servers(self, pool: str) -> list[Run]:
        """The pool's servers that run and are not being stopped."""
        return [run for run in self.runs if run.server_pool == pool and not run.retired]

    def needs_server(self, line: QueuedLine) -> str:
        """The pool needing a server started with this setup line, else ""."""
        pool = self.line_pool(line)
        return pool if pool in self.templates and not self.servers(pool) else ""

    def need(self, line: QueuedLine) -> int:
        """Nodes for the line's own run plus any needed server (0 for a malformed line)."""
        if not line.nodes:
            return 0
        pool = self.needs_server(line)
        return line.nodes + (self.templates[pool].nodes if pool else 0)

    def claim_run_id(self) -> str:
        """A run id no launcher of this job has used, "" after 100 taken ones."""
        for attempt in range(100):
            self.index += 1
            run_id = f"{self.job}{self.index:02d}"
            try:
                (self.claims / run_id).mkdir()
            except FileExistsError:
                continue
            return run_id
        return ""

    def start(self, line: QueuedLine, name: str = "") -> Run | None:
        """Launch ``line`` on the first free nodes it needs; None when it was dropped."""
        name = name or line.name
        if line.kind not in ("setup", "command", "server"):
            self.drop_line(name, "bad-kind")
            return None
        run_id = self.claim_run_id()
        if not run_id:
            complain(f"could not claim a run id after 100 tries under {self.claims}")
            self.drop_line(name, "claim-exhausted")
            return None
        nodes, self.free = self.free[: line.nodes], self.free[line.nodes :]
        slice_nodes = ",".join(nodes)
        self.attempts[name] = self.attempts.get(name, 0) + 1
        say(f"start {name} run_id={run_id} nodes={slice_nodes}")
        self.event(
            "start",
            name=name,
            run_id=run_id,
            nodes=slice_nodes,
            attempt=str(self.attempts[name]),
            kind=line.kind,
            supersedes=line.exports.get("FUSED_SUPERSEDES", ""),
        )
        run = Run(line, name, run_id, nodes, int(time.time()), None, user_pool=self.line_pool(line))
        self.spawn(run)
        self.runs.append(run)
        return run

    def spawn(self, run: Run) -> None:
        """The run's process, with the node slice as its whole allocation; srun still places steps inside this job."""
        line, count = run.line, str(run.line.nodes)
        # Setup envs resolve PROBLEMS_FILE relative to the site directory, as submit does.
        experiments = self.env.get("HPCAGENT_BENCH_EXPERIMENTS_DIR", "")
        if not experiments:
            raise slurm.SlurmError("HPCAGENT_BENCH_EXPERIMENTS_DIR is unset: the submitter sets it")
        argv, workdir = list(line.argv), line.checkout
        if line.env_file:
            script = f"{line.checkout}/hpcagent_bench/cluster/services.sbatch"
            argv = ["bash", script, str(pathlib.Path(line.env_file).resolve())]
            workdir = experiments
        env = self.env | {
            "FUSED_NOTE_FILE": str(self.logs / f"{run.run_id}-{run.name}.{self.config.note_file}"),
            "HPCAGENT_BENCH_RUN_ID": run.run_id,
            "SLURM_JOB_NODELIST": ",".join(run.nodes),
            "SLURM_NODELIST": ",".join(run.nodes),
            "SLURM_JOB_NUM_NODES": count,
            "SLURM_NNODES": count,
            "SLURM_NTASKS": count,
            "SLURM_NPROCS": count,
            "SLURM_TASKS_PER_NODE": f"1(x{count})",
            "SLURM_JOB_NAME": run.name,
            "HPCAGENT_BENCH_REPO": line.checkout,
            "CLUSTER_SCRIPT_DIR": f"{line.checkout}/hpcagent_bench/cluster",
            "SLURM_SUBMIT_DIR": experiments,
        }
        env |= line.exports
        base = self.logs / f"{run.run_id}-{run.name}"
        with open(f"{base}.out", "wb") as out, open(f"{base}.err", "wb") as err:
            # The statuses a shell reports: 2 without the working directory, 127 without the program.
            if not os.path.isdir(workdir) or not argv:
                err.write(f"launch_fused: no directory {workdir} or no command\n".encode())
                run.spawn_status = 2
                return
            try:
                run.popen = subprocess.Popen(argv, env=env, cwd=workdir, stdout=out, stderr=err)
            except OSError as exc:
                err.write(f"launch_fused: {exc}\n".encode())
                run.spawn_status = 127 if isinstance(exc, FileNotFoundError) else 126

    def start_server(self, pool: str) -> bool:
        """One more server of the pool from its @serve line, named ``<name>-<count>``."""
        template = self.templates[pool]
        self.serve_count[pool] += 1
        run = self.start(template, f"{template.name}-{self.serve_count[pool]}")
        if run is None:
            return False
        run.server_pool = pool
        self.event("server", name=run.name, pool=pool)
        return True

    def time_left(self) -> int | None:
        """Seconds to the allocation's end, None when squeue cannot tell. No caller substitutes a floor."""
        try:
            return int(slurm.job_end_epoch(self.job) - time.time())
        except slurm.SlurmError:
            return None

    def warn_time_left(self) -> None:
        self.rounds_without_time += 1
        if self.warned_time_unknown:
            return
        self.warned_time_unknown = True
        complain("squeue could not tell the time left: starting nothing (no floor stands in for it)")
        self.event("warn", source="squeue", reason="time-unknown")

    def stop_servers(self, pool: str) -> None:
        """TERM the pool's servers when no running setup uses it."""
        for run in self.servers(pool):
            say(f"stop {run.name}: no running setup serves from {pool}")
            if run.popen is not None:
                run.popen.terminate()
            run.retired = True

    def reassign(self) -> None:
        """Stop unused pool servers, replace lost servers and, under ``reassign``, add a server to the pool with the
        most unstarted episodes when idle (one loading server per pool). Sets ``hold_nodes`` while nodes wait."""
        self.hold_nodes = False
        min_left = self.config.min_left_seconds
        best, best_demand = "", 0
        for pool, template in self.templates.items():
            users = [run for run in self.runs if run.user_pool == pool]
            if not users:
                self.stop_servers(pool)
                continue
            fits = template.nodes <= len(self.free)
            if not self.servers(pool):
                left = self.time_left()
                if fits and left is not None and left >= min_left:
                    say(f"replace the server of {pool}: it ended under {len(users)} running setup(s)")
                    self.start_server(pool)
                else:
                    if left is None:
                        self.warn_time_left()
                    self.hold_nodes = True
                continue
            if not (self.config.reassign and not self.queue and fits):
                continue
            reports = [pathlib.Path(pool, "runs", run.run_id, "pool-demand") for run in users]
            demand = sum(pool_demand(report) for report in reports)
            if demand or not all(report.is_dir() for report in reports):
                self.hold_nodes = True
            available = len(list(pathlib.Path(pool, "servers").glob(f"{self.job}*.json")))
            if demand > best_demand and len(self.servers(pool)) <= available:
                best, best_demand = pool, demand
        # A server replaced after `best` was picked may have taken the nodes it fitted on.
        if not best or self.templates[best].nodes > len(self.free):
            return
        left = self.time_left()
        if left is None:
            self.warn_time_left()
        elif left >= min_left:
            say(f"reassign: {best_demand} unstarted episode(s) for {best}")
            self.start_server(best)
            self.hold_nodes = True

    def fill(self) -> None:
        """Start every fitting queued run in file order, starting a pool server first when needed."""
        left = self.time_left()
        if left is None:
            self.warn_time_left()
            return
        self.rounds_without_time = 0
        min_left = self.config.min_left_seconds
        if left < min_left:
            if self.queue:
                say(f"dropping {len(self.queue)} run(s): under {min_left}s left")
            for line in self.queue:
                self.drop_line(line.name, "min-left")
            self.queue = []
            return
        pending, self.queue = self.queue, []
        for position, line in enumerate(pending):
            # A dropped line may be queued again under its name: its dependents wait for that one.
            alive = {run.name for run in self.runs} | {one.name for one in (*pending[position + 1 :], *self.queue)}
            if lost := sorted(set(line.names("FUSED_AFTER")) & set(self.dropped) - self.ended - alive):
                self.drop_line(line.name, "after-dropped", f"it waits for {','.join(lost)}, which never started")
                continue
            floor = line.exports.get("FUSED_LINE_MIN_LEFT", "")
            if floor:
                if not floor.isdecimal():
                    self.drop_line(line.name, "bad-line-min-left")
                    continue
                left = self.time_left()
                if left is None:
                    # Start nothing until squeue can tell the time again.
                    self.warn_time_left()
                    self.queue += pending[position:]
                    return
                if left < int(floor):
                    say(f"dropping {line.name}: {left}s left, under FUSED_LINE_MIN_LEFT={floor}")
                    self.drop_line(line.name, "line-min-left")
                    continue
            if set(line.names("FUSED_AFTER")) <= self.ended and self.need(line) <= len(self.free):
                pool = self.needs_server(line)
                if pool and not self.start_server(pool):
                    continue
                self.start(line)
            else:
                self.queue.append(line)

    def release_free(self) -> None:
        """Return the free nodes (except the batch host) after the grace idle, allowing inbox arrivals."""
        if not (self.auto_free and not self.hold_nodes and not self.queue and self.free):
            self.idle_since = 0.0
            return
        self.idle_since = self.idle_since or time.time()
        if int(time.time()) - int(self.idle_since) < self.config.release_grace_seconds:
            return
        self.idle_since = 0.0
        drop = [node for node in self.free if node != self.batch_host]
        if not drop:
            return
        try:
            held = slurm.run(["squeue", "-h", "-j", self.job, "-o", "%N"]).strip()
            current = slurm.hostnames(held)
        except slurm.SlurmError as exc:
            say(f"cannot list the job's nodes ({exc}); keeping every node until the next round")
            self.idle_since = time.time()
            return
        keep = ",".join(node for node in current if node not in drop)
        try:
            slurm.run(["scontrol", "update", f"JobId={self.job}", f"NodeList={keep}"])
        except slurm.SlurmError as exc:
            complain(f"could not release {' '.join(drop)}; keeping every node from here on: {exc}")
            self.auto_free = False
            return
        say(f"released {' '.join(drop)}")
        self.event("released", nodes=",".join(drop))
        self.total_nodes -= len(drop)
        self.free = [node for node in self.free if node == self.batch_host]

    def write_state(self) -> None:
        """The whole record in a temporary file, then a rename: a reader never sees a half-written state."""
        record = {
            "t": int(time.time()),
            "job": self.job,
            "hold": not self.auto_free,
            "free": ",".join(self.free),
            "queued": [line.name for line in self.queue],
            "running": [
                {
                    "name": run.name,
                    "run_id": run.run_id,
                    "nodes": ",".join(run.nodes),
                    "since": run.since,
                    "attempt": self.attempts[run.name],
                    "server": bool(run.server_pool),
                }
                for run in self.runs
            ],
        }
        tmp = self.state.with_name(f"{self.state.name}.tmp")
        try:
            tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
            tmp.replace(self.state)
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            complain(f"launch_fused: could not write {self.state}: {exc}")
            self.event_failed = True

    def reap(self) -> None:
        """Record every ended run and take its nodes back."""
        for run in list(self.runs):
            status = run.status()
            if status is None:
                continue
            nodes = ",".join(run.nodes)
            say(f"end {run.name} status={status} nodes={nodes}")
            note = read_note(self.logs / f"{run.run_id}-{run.name}.{self.config.note_file}")
            if not note and run.retired:
                note = "stopped"
            self.event("end", name=run.name, run_id=run.run_id, status=str(status), note=note, nodes=nodes)
            self.ended.add(run.name)
            # Remove a killed server's pool file so no setup stripes onto it.
            if run.server_pool:
                pathlib.Path(run.server_pool, "servers", f"{run.run_id}.json").unlink(missing_ok=True)
            self.free += run.nodes
            self.runs.remove(run)

    def step(self) -> None:
        self.fill()
        self.reassign()
        self.release_free()
        self.write_state()

    def run(self) -> int:
        """Launch and poll until no run is left and no free node waits out the grace; 1 when a line never ran. Queued
        lines that wait for squeue alone keep the allocation for :data:`ROUNDS_WITHOUT_TIME` rounds."""
        self.take_lines(self.instances)
        self.read_inbox()
        self.step()
        while self.runs or self.idle_since or (self.queue and 0 < self.rounds_without_time < ROUNDS_WITHOUT_TIME):
            time.sleep(self.config.poll_seconds)
            self.read_inbox()
            self.reap()
            self.step()
        for line in self.queue:
            self.drop_line(line.name, "launcher-ended")
        self.queue = []
        self.write_state()
        if self.dropped:
            complain(f"{len(self.dropped)} line(s) never started")
        if self.event_failed:
            complain("an event or state write failed")
        # The one rule of ``hpcagent-bench health``: a line's latest run counts, and a run that replaced it clears it.
        problems = fused_health.line_problems(self.recorded)
        for problem in problems:
            complain(problem.text)
        return int(bool(problems or self.event_failed))


def pool_demand(report: pathlib.Path) -> int:
    """The unstarted episodes a run last reported in ``report`` (0 before reporting)."""
    total = 0
    for path in report.glob("node-*"):
        try:
            words = path.read_text().split()
        except OSError:  # a run replaces its report while the launcher reads it
            continue
        total += int(words[0]) if words and words[0].isdecimal() else 0
    return total


def read_note(path: pathlib.Path) -> str:
    """The note a run left, lowercase words and dashes only."""
    try:
        head = path.read_bytes()[:NOTE_BYTES]
    except OSError:
        return ""
    return re.sub(rb"[^a-z-]", b"", head.split(b"\n", 1)[0]).decode()


def main(instances: pathlib.Path) -> int:
    try:
        return Launcher(instances.resolve()).run()
    except (slurm.SlurmError, OSError, ValueError) as exc:
        complain(f"launch_fused: {exc}")
        return 2
