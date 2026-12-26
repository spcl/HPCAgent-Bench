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
import signal
import socket
import subprocess
import sys
import time
import types

from hpcagent_bench.cluster import fused_health
from hpcagent_bench.launch import model, procs, slurm

__all__ = ["CONFIG_NAME", "Launcher", "QueuedLine", "main", "parse_line"]

#: The launcher settings file beside an instances file.
CONFIG_NAME = "fused.json"
#: Rounds in a row that could not read the job or the file system after which a launcher with nothing running gives up
#: on its queue (ten minutes at the default ``scheduler.fused_poll_seconds``).
BLIND_ROUNDS = 20
#: Servers of a pool that end in a row, none of them published, after which the pool is given up.
MAX_LOST_SERVERS = 3
#: The last ``<k>`` of a run id ``<job id><k>``: every reader takes the last two digits off to find the job.
LAST_INDEX = 99
#: What a dropped line should have looked like.
KIND_SHAPES = "KIND=setup takes an env file, KIND=command and KIND=server a command after --"
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
#: The suffix of the note file each run may write beside its logs.
NOTE_SUFFIX = "note"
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

    def fits_its_kind(self) -> bool:
        """Whether a setup names an env file, and a command or server a command."""
        return bool(self.env_file) if self.kind == "setup" else bool(self.argv)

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
        "allocation",
        "auto_free",
        "batch_host",
        "blind",
        "blind_rounds",
        "claims",
        "config",
        "dropped",
        "ended",
        "env",
        "experiments",
        "events",
        "recorded",
        "free",
        "hold_nodes",
        "idle_since",
        "index",
        "instances",
        "job",
        "logged",
        "logs",
        "lost_servers",
        "queue",
        "runs",
        "serve_count",
        "state",
        "state_failed",
        "stopping",
        "taken",
        "templates",
        "told_runs",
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
        #: Whether the last write of the state file failed.
        self.state_failed = False
        #: Every event of this launcher, and how many of them its log holds.
        self.recorded: list[dict[str, str]] = []
        self.logged = 0
        # A step launcher on FUSED_NODES does not own or release its nodes.
        self.auto_free = not env.get("FUSED_NODES")
        self.batch_host = env.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
        # Setup envs resolve PROBLEMS_FILE relative to the site directory, as submit does.
        self.experiments = env.get("HPCAGENT_BENCH_EXPERIMENTS_DIR", "")
        if not self.experiments:
            raise slurm.SlurmError("HPCAGENT_BENCH_EXPERIMENTS_DIR is unset: the submitter sets it")
        nodelist = env.get("SLURM_JOB_NODELIST", "")
        if not nodelist:
            raise slurm.SlurmError("SLURM_JOB_NODELIST is unset: not inside an allocation")
        try:
            #: The job's nodes in Slurm's order, which every slice keeps: srun ranks a step's nodes in that order, and
            #: a run takes rank 0 for the first node of its list.
            self.allocation = slurm.hostnames(nodelist)
            own = slurm.hostnames(env.get("FUSED_NODES") or nodelist)
        except slurm.SlurmError as exc:
            self.event("warn", source="scontrol", reason="unavailable")
            raise slurm.SlurmError(f"scontrol cannot list {nodelist}; refusing to start: {exc}") from exc
        self.free = [node for node in self.allocation if node in own]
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
        #: Servers of each pool that ended by themselves since one last published.
        self.lost_servers: dict[str, int] = {}
        self.queue: list[QueuedLine] = []
        #: Every line name taken so far, and those whose run ended: FUSED_AFTER's two sets.
        self.taken: set[str] = set()
        self.ended: set[str] = set()
        self.runs: list[Run] = []
        self.attempts: dict[str, int] = {}
        self.hold_nodes = False
        self.idle_since = 0.0
        self.warned_time_unknown = False
        #: Whether this round could not read the job or the file system, and how many in a row could not.
        self.blind = False
        self.blind_rounds = 0
        #: Set by SIGTERM: start nothing more, stop the runs and record their ends.
        self.stopping = False
        self.told_runs = False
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
        self.write_events()

    def write_events(self) -> None:
        """Append the events the log does not hold yet: one a failed write left out goes with the next."""
        if self.logged == len(self.recorded):
            return
        try:
            with self.events.open("a", encoding="utf-8") as handle:
                handle.write("".join(json.dumps(record) + "\n" for record in self.recorded[self.logged :]))
        except OSError as exc:
            complain(f"launch_fused: could not append to {self.events}, trying again: {exc}")
            return
        self.logged = len(self.recorded)

    def drop_line(self, name: str, reason: str, detail: str = "") -> None:
        """A line that will never start fails the job; the event carries the reason."""
        say(f"never started ({detail or reason}): {name}")
        self.event("dropped", name=name, reason=reason)
        self.dropped.append(name)

    def drop_wide(self, line: QueuedLine, need: int) -> None:
        self.drop_line(line.name, "too-wide", f"{need} nodes, the launcher has {self.total_nodes}")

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
            if line.nodes and line.kind not in ("setup", "command"):
                self.drop_line(line.name, "bad-kind")
            elif line.nodes and not line.fits_its_kind():
                self.drop_line(line.name, "bad-kind", KIND_SHAPES)
            elif not set(line.names("FUSED_AFTER")) <= self.taken:
                self.drop_line(line.name, "unknown-after", "FUSED_AFTER names a line no earlier line is")
            elif 1 <= (need := self.need(line)) <= self.total_nodes:
                self.queue.append(line)
                self.taken.add(line.name)
                self.event("queued", name=line.name, nodes=str(need), kind=line.kind)
            else:
                self.drop_wide(line, need)

    def take_server(self, text: str) -> None:
        words = text.split()
        if len(words) < 3 or not words[1].isdecimal():
            self.drop_line(words[0] if words else "unnamed", "bad-serve")
            return
        line = parse_line(text)
        pool = line.exports.get("SERVE_POOL", "")
        if line.exports.get("KIND") != "server":
            self.drop_line(words[0], "bad-kind")
        elif not line.fits_its_kind():
            self.drop_line(words[0], "bad-kind", KIND_SHAPES)
        elif not pool:
            self.drop_line(words[0], "no-pool")
        elif pool in self.templates:
            self.drop_line(words[0], "duplicate-pool")
        else:
            self.serve_count[pool] = 0
            self.lost_servers[pool] = 0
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
        """A run id no launcher of this job has used, "" once all of them are taken."""
        while self.index < LAST_INDEX:
            self.index += 1
            run_id = f"{self.job}{self.index:02d}"
            try:
                (self.claims / run_id).mkdir()
            except FileExistsError:
                continue
            return run_id
        return ""

    def start(self, line: QueuedLine, name: str = "") -> Run | None:
        """Launch ``line`` on the first free nodes it needs; None when it was dropped. An OSError leaves every node
        free: only what precedes the slice raises one."""
        name = name or line.name
        if line.kind not in ("setup", "command", "server"):
            self.drop_line(name, "bad-kind")
            return None
        user_pool = self.line_pool(line)
        run_id = self.claim_run_id()
        if not run_id:
            complain(f"all {LAST_INDEX} run ids of the job are taken under {self.claims}")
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
        run = Run(line, name, run_id, nodes, int(time.time()), None, user_pool=user_pool)
        self.spawn(run)
        self.runs.append(run)
        return run

    def note_path(self, run: Run) -> pathlib.Path:
        return self.logs / f"{run.run_id}-{run.name}.{NOTE_SUFFIX}"

    def spawn(self, run: Run) -> None:
        """The run's process, with the node slice as its whole allocation; srun still places steps inside this job."""
        line, count = run.line, str(run.line.nodes)
        argv, workdir = list(line.argv), line.checkout
        if line.env_file:
            script = f"{line.checkout}/hpcagent_bench/cluster/services.sbatch"
            argv = ["bash", script, str(pathlib.Path(line.env_file).resolve())]
            workdir = self.experiments
        env = self.env | {
            "FUSED_NOTE_FILE": str(self.note_path(run)),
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
            "SLURM_SUBMIT_DIR": self.experiments,
        }
        env |= line.exports
        base = self.logs / f"{run.run_id}-{run.name}"
        # The statuses a shell reports: 2 without the working directory, 127 without the program, 126 otherwise.
        try:
            with open(f"{base}.out", "wb") as out, open(f"{base}.err", "wb") as err:
                if not os.path.isdir(workdir):
                    err.write(f"launch_fused: no directory {workdir}\n".encode())
                    run.spawn_status = 2
                    return
                run.popen = subprocess.Popen(argv, env=env, cwd=workdir, stdout=out, stderr=err)
        except OSError as exc:
            complain(f"launch_fused: {run.name}: {exc}")
            run.spawn_status = 127 if isinstance(exc, FileNotFoundError) else 126

    def start_server(self, pool: str) -> bool:
        """One more server of the pool from its @serve line, named ``<name>-<count>``."""
        template = self.templates[pool]
        self.serve_count[pool] += 1
        run = self.start(template, f"{template.name}-{self.serve_count[pool]}")
        if run is None:
            # No run id is left, and none comes back.
            self.lost_servers[pool] = MAX_LOST_SERVERS
            return False
        run.server_pool = pool
        self.event("server", name=run.name, pool=pool)
        return True

    def time_left(self) -> int | None:
        """Seconds to the allocation's end, None when squeue cannot tell. No caller substitutes a floor. Every start
        asks first, so this is also where the free nodes Slurm took from the job (a node failure) are forgotten."""
        try:
            left = int(slurm.job_end_epoch(self.job) - time.time())
            held = slurm.job_nodes(self.job)
        except slurm.SlurmError:
            return None
        if lost := [node for node in self.free if node not in held]:
            say(f"lost {' '.join(lost)}: no longer in the job")
            self.event("warn", source="squeue", reason="node-lost", nodes=",".join(lost))
            self.total_nodes -= len(lost)
            self.free = [node for node in self.free if node in held]
        return left

    def warn_time_left(self) -> None:
        self.blind = True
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
            if any(pathlib.Path(pool, "servers", f"{run.run_id}.json").is_file() for run in self.servers(pool)):
                self.lost_servers[pool] = 0
            if not self.servers(pool):
                if self.lost_servers[pool] >= MAX_LOST_SERVERS:
                    continue
                left = self.time_left()
                if template.nodes <= len(self.free) and left is not None and left >= min_left:
                    say(f"replace the server of {pool}: it ended under {len(users)} running setup(s)")
                    self.start_server(pool)
                else:
                    if left is None:
                        self.warn_time_left()
                    self.hold_nodes = True
                continue
            if not self.config.reassign or self.queue or template.nodes > len(self.free):
                continue
            reports = [pathlib.Path(pool, "runs", run.run_id, "pool-demand") for run in users]
            demand = sum(pool_demand(report) for report in reports)
            if demand or not all(report.is_dir() for report in reports):
                self.hold_nodes = True
            available = len(list(pathlib.Path(pool, "servers").glob(f"{self.job}*.json")))
            if demand > best_demand and len(self.servers(pool)) <= available:
                best, best_demand = pool, demand
        if not best:
            return
        left = self.time_left()
        if left is None:
            self.warn_time_left()
        # A server replaced after `best` was picked, or a lost node, may have taken the nodes it fitted on.
        elif left >= min_left and self.templates[best].nodes <= len(self.free):
            say(f"reassign: {best_demand} unstarted episode(s) for {best}")
            self.start_server(best)
            self.hold_nodes = True

    def fill(self) -> None:
        """Start every fitting queued run in file order, starting a pool server first when needed."""
        left = self.time_left()
        if left is None:
            self.warn_time_left()
            return
        min_left = self.config.min_left_seconds
        if left < min_left:
            if self.queue:
                say(f"dropping {len(self.queue)} run(s): under {min_left}s left")
            for line in self.queue:
                self.drop_line(line.name, "min-left")
            self.queue = []
            return
        # A line leaves the queue only once it started or was dropped: a round that fails midway loses none.
        for line in tuple(self.queue):
            if self.dropped_unstartable(line, left):
                self.queue.remove(line)
            elif set(line.names("FUSED_AFTER")) <= self.ended and self.need(line) <= len(self.free):
                pool = self.needs_server(line)
                if pool and not self.start_server(pool):
                    self.drop_line(line.name, "claim-exhausted", f"no server for {pool}")
                else:
                    self.start(line)
                self.queue.remove(line)

    def dropped_unstartable(self, line: QueuedLine, left: int) -> bool:
        """Drop a queued line that can never start with ``left`` seconds to go; False when it still can."""
        floor = line.exports.get("FUSED_LINE_MIN_LEFT", "")
        # A dropped line may be queued again under its name: its dependents wait for that one.
        alive = {run.name for run in self.runs} | {other.name for other in self.queue if other is not line}
        if lost := sorted(set(line.names("FUSED_AFTER")) & set(self.dropped) - self.ended - alive):
            self.drop_line(line.name, "after-dropped", f"it waits for {','.join(lost)}, which never started")
        elif floor and not floor.isdecimal():
            self.drop_line(line.name, "bad-line-min-left")
        elif floor and left < int(floor):
            say(f"dropping {line.name}: {left}s left, under FUSED_LINE_MIN_LEFT={floor}")
            self.drop_line(line.name, "line-min-left")
        elif (pool := self.needs_server(line)) and self.lost_servers[pool] >= MAX_LOST_SERVERS:
            self.drop_line(line.name, "server-lost", f"no server of {pool} stays up")
        elif (need := self.need(line)) > self.total_nodes:
            self.drop_wide(line, need)
        else:
            return False
        return True

    def release_free(self) -> None:
        """Return the free nodes (except the batch host) while other lines run. An inbox may still bring lines, so with
        one the nodes first wait out the grace, and an idle launcher waits it out before the job ends."""
        if not (self.auto_free and not self.hold_nodes and not self.queue and self.free):
            self.idle_since = 0.0
            return
        if self.config.inbox is not None:
            self.idle_since = self.idle_since or time.time()
            if int(time.time()) - int(self.idle_since) < self.config.release_grace_seconds:
                return
            self.idle_since = 0.0
        drop = [node for node in self.free if node != self.batch_host]
        if not drop or not self.runs:
            return
        try:
            keep = ",".join(node for node in slurm.job_nodes(self.job) if node not in drop)
            slurm.run(["scontrol", "update", f"JobId={self.job}", f"NodeList={keep}"])
        except slurm.SlurmError as exc:
            complain(f"could not release {' '.join(drop)}, trying again: {exc}")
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
        self.state_failed = False
        try:
            tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
            tmp.replace(self.state)
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            complain(f"launch_fused: could not write {self.state}: {exc}")
            self.state_failed = True

    def reap(self) -> None:
        """Record every ended run and take its nodes back."""
        for run in list(self.runs):
            status = run.status()
            if status is None:
                continue
            # Remove a killed server's pool file so no setup stripes onto it.
            if run.server_pool:
                pathlib.Path(run.server_pool, "servers", f"{run.run_id}.json").unlink(missing_ok=True)
                if not run.retired:
                    self.lost_servers[run.server_pool] += 1
            nodes = ",".join(run.nodes)
            say(f"end {run.name} status={status} nodes={nodes}")
            note = read_note(self.note_path(run))
            if not note and run.retired:
                note = "stopped"
            self.event("end", name=run.name, run_id=run.run_id, status=str(status), note=note, nodes=nodes)
            self.ended.add(run.name)
            self.free = [node for node in self.allocation if node in self.free or node in run.nodes]
            self.runs.remove(run)

    def round(self) -> None:
        """One poll. A file system error ends the round and never the running lines: the next round tries again."""
        self.blind = False
        try:
            self.reap()
            if self.stopping:
                self.stop_runs()
            else:
                self.read_inbox()
                self.fill()
                self.reassign()
                self.release_free()
        except OSError as exc:
            complain(f"launch_fused: this round failed, trying again: {exc}")
            self.blind = True
        self.blind_rounds = self.blind_rounds + 1 if self.blind else 0
        self.write_events()
        self.write_state()

    def unfinished(self) -> bool:
        """Whether a run is left, a free node waits out the grace, or queued lines wait for a readable job."""
        if self.runs or self.stopping:
            return bool(self.runs)
        return bool(self.idle_since or (self.queue and 0 < self.blind_rounds < BLIND_ROUNDS))

    def request_stop(self, signum: int, frame: types.FrameType | None) -> None:
        self.stopping = True

    def pause(self) -> None:
        """Wait for the next poll, at most a second of it once stopping."""
        until = time.monotonic() + self.config.poll_seconds
        while (left := until - time.monotonic()) > 0:
            time.sleep(min(1.0, left))
            if self.stopping:
                return

    def stop_runs(self) -> None:
        """Pass SIGTERM on, once. Slurm kills the job KillWait (30 s) after its own, or the moment this process ends:
        the launcher stays until the runs have written their records."""
        if self.told_runs:
            return
        self.told_runs = True
        say(f"SIGTERM: stopping {len(self.runs)} run(s)")
        for run in self.runs:
            if run.popen is not None:
                run.popen.terminate()

    def run(self) -> int:
        """Launch and poll until nothing is :meth:`unfinished`; 1 when a line failed or never ran."""
        signal.signal(signal.SIGTERM, self.request_stop)
        self.take_lines(self.instances)
        self.round()
        while self.unfinished():
            self.pause()
            self.round()
        for line in self.queue:
            self.drop_line(line.name, "launcher-ended")
        self.queue = []
        self.write_state()
        if self.dropped:
            complain(f"{len(self.dropped)} line(s) never started")
        unrecorded = self.state_failed or self.logged < len(self.recorded)
        if unrecorded:
            complain("the last event or state write failed")
        # The one rule of ``hpcagent-bench health``: a line's latest run counts, and a run that replaced it clears it.
        problems = fused_health.line_problems(self.recorded)
        for problem in problems:
            complain(problem.text)
        return int(bool(problems or unrecorded))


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
