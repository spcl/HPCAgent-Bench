# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The key slots of a hosted service: which key serves an episode, how many episodes a key serves at once, and which
keys are out of use.

A claude setup on a service gets one loopback proxy per key on every agent node (node.py), listed in the order of
``INFERENCE_KEY_ENV`` in ``VLLM_REPLICA_URLS``. An episode leases a key for its whole run, the one with the fewest
running episodes of this process, and waits while every key is at a cap. Both caps count episodes, and an episode has one
request in flight (a packet's subagents add theirs):

* ``inference.service.key_parallel``: what the service admits per key, over every setup, node and job of the user.
* ``inference.service.key_agents``: what one key serves of this setup, over all its nodes.

A cap is that many lease files per key, held under ``flock``, so a crashed episode frees its lease with its process. The
shared ones lie under ``INFERENCE_SERVICE_LEASE_DIR`` in a directory named by a digest of the key, the setup's own
in the run directory.

A key the service throttled or refused rests (:meth:`KeySlots.rest`), and one that refused two episodes is out for the run
(:meth:`KeySlots.doubt`): every driver process of the run reads both from the run directory, and an episode moves to another
key (:meth:`Lease.move`). Records name a key by its variable, never by its value."""

import contextlib
import dataclasses
import fcntl
import hashlib
import os
import pathlib
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence

from hpcagent_agent import run_config

__all__ = ["DIGESTS_ENV", "FOLDER_NAME", "WAITING_NAME", "KeySlots", "Lease", "LeaseFiles", "digest", "from_environ"]

#: How often a waiting episode looks again, in seconds: another job may hold the shared leases, or this one stop.
LEASE_POLL_SECONDS = 15.0
#: How long after its rest a key's refusal of one episode still speaks against it, in seconds.
DOUBT_SECONDS = 1800.0
#: Per slot the :func:`digest` of its key, comma-separated: node.py hands the driver these and never a key.
DIGESTS_ENV = "INFERENCE_SERVICE_KEY_DIGESTS"
#: What the drivers of a run share about its keys, in the run directory.
FOLDER_NAME = "key-slots"
#: Touched there while an episode waits for a key: run_cluster.sh's stall_watch counts it as a sign of life.
WAITING_NAME = "waiting"


def digest(key: str) -> str:
    """The name of ``key``'s lease directory."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


@dataclasses.dataclass(frozen=True, slots=True)
class LeaseFiles:
    """``parallel`` lease files per key, one directory per key under ``root``, shared by every holder of the key."""

    root: pathlib.Path
    parallel: int
    #: Per slot, the directory of its key.
    folders: tuple[str, ...]

    def try_acquire(self, slot: int) -> int | None:
        """An open, locked lease file of ``slot``'s key, or None when all ``parallel`` are held. A file system that
        refuses (a full quota) counts as held, and says so."""
        directory = self.root / self.folders[slot]
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            for lease in range(self.parallel):
                fd = os.open(directory / f"lease-{lease}", os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    continue
                except OSError:
                    os.close(fd)
                    raise
                return fd
        except OSError as exc:
            print(f"key_slots: no lease under {directory}, trying again: {exc}", file=sys.stderr, flush=True)
        return None


class KeySlots:
    """Leases on the keys of one run; safe to share between the driver's worker threads."""

    __slots__ = ("changed", "first", "folder", "leased", "leases", "names")

    def __init__(
        self, names: Sequence[str], folder: pathlib.Path, leases: Sequence[LeaseFiles] = (), first: int = 0
    ) -> None:
        #: The key variables, slot k serving through the k-th proxy.
        self.names = tuple(names)
        #: Where the run's drivers share which keys rest or are refused.
        self.folder = folder
        #: The caps an episode holds a lease of each of.
        self.leases = tuple(leases)
        #: The slot tried first on a tie: a fused wave's process starts at its problem's index, so its episodes
        #: stripe over the keys as one process's threads do.
        self.first = first
        self.leased = [0] * len(self.names)
        self.changed = threading.Condition()
        folder.mkdir(parents=True, exist_ok=True)

    def refuse(self, slot: int) -> None:
        """Take ``slot``'s key out of use for the rest of the run."""
        (self.folder / f"{self.names[slot]}.refused").touch()

    def doubt(self, slot: int, episode: str, since: float, answered: bool, seconds: float) -> bool:
        """Whether ``slot``'s key is out of use, after it refused a request of ``episode``, whose leg began at ``since``
        (epoch seconds) and was ``answered`` before. One refusal may be an outage of the service's accounts, or its answer
        to what that request held, so the key rests ``seconds``. It is out once it refuses the first request that another
        episode sends after that rest."""
        path = self.folder / f"{self.names[slot]}.doubted"
        now = time.time()
        try:
            first, rested = path.read_text(encoding="utf-8"), path.stat().st_mtime
        except FileNotFoundError:
            first, rested = "", 0.0
        if first not in ("", episode) and not answered and rested <= since <= rested + DOUBT_SECONDS:
            self.refuse(slot)
            return True
        fresh = now > rested + DOUBT_SECONDS or (answered and since >= rested)
        if fresh:
            partial = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
            partial.write_text(episode, encoding="utf-8")
            os.utime(partial, (now + seconds, now + seconds))
            partial.replace(path)
        if fresh or first == episode:
            # The others whose requests were out just then ask again after this rest, and do not lengthen it.
            self.rest(slot, seconds)
        return False

    def refused(self, slot: int) -> bool:
        return (self.folder / f"{self.names[slot]}.refused").exists()

    def spent(self) -> bool:
        """Whether no key is left."""
        return all(self.refused(slot) for slot in range(len(self.names)))

    def rest(self, slot: int, seconds: float) -> None:
        """Give ``slot``'s key to no episode for ``seconds``: the time its file states as its own."""
        path = self.folder / f"{self.names[slot]}.resting"
        until = max(time.time() + seconds, time.time() + self.resting(slot))
        path.touch()
        os.utime(path, (until, until))

    def resting(self, slot: int) -> float:
        """The seconds ``slot``'s key still rests."""
        try:
            until = (self.folder / f"{self.names[slot]}.resting").stat().st_mtime
        except FileNotFoundError:
            return 0.0
        return max(0.0, until - time.time())

    def claim(self) -> tuple[int, tuple[int, ...]] | None:
        """The least-busy key in use that is under every cap (from :attr:`first` on a tie), counted as leased, with the
        lease files it holds; None when there is none."""
        count = len(self.names)
        with self.changed:
            for slot in sorted(range(count), key=lambda slot: (self.leased[slot], (slot - self.first) % count)):
                if self.refused(slot) or self.resting(slot) > 0:
                    continue
                held: list[int] = []
                for leases in self.leases:
                    fd = leases.try_acquire(slot)
                    if fd is None:
                        break
                    held.append(fd)
                else:
                    self.leased[slot] += 1
                    return slot, tuple(held)
                for fd in held:
                    os.close(fd)
        return None

    def release(self, slot: int, files: Sequence[int]) -> None:
        for fd in files:
            os.close(fd)  # closing the file drops its flock
        with self.changed:
            self.leased[slot] -= 1
            self.changed.notify_all()

    def pause(self) -> None:
        """Wait until a lease of this process frees, a key has rested or it is time to look again."""
        (self.folder / WAITING_NAME).touch()
        rests = [left for slot in range(len(self.names)) if not self.refused(slot) and (left := self.resting(slot)) > 0]
        with self.changed:
            self.changed.wait(min([LEASE_POLL_SECONDS, *rests]))

    @contextlib.contextmanager
    def lease(self, stop: threading.Event) -> "Iterator[Lease | None]":
        """Hold a key for one episode, waiting for one. None once ``stop`` is set or every key is refused."""
        while (claimed := self.claim()) is None:
            if stop.is_set() or self.spent():
                yield None
                return
            self.pause()
        held = Lease(self, *claimed)
        try:
            yield held
        finally:
            self.release(held.slot, held.files)


@dataclasses.dataclass(slots=True)
class Lease:
    """One episode's hold on a key, which :meth:`move` may exchange."""

    slots: KeySlots
    slot: int
    files: tuple[int, ...]
    #: The variables of the keys that served the episode, the current one last.
    used: list[str] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        self.used.append(self.slots.names[self.slot])

    def move(self, stop: threading.Event) -> bool:
        """Go on with another key once this one rests or is refused, or with this one when it has rested first. The hold
        on it is kept while no other is free, so a waiting episode never queues behind a new one. False once ``stop``
        is set or every key is refused."""
        while True:
            if stop.is_set() or self.slots.spent():
                return False
            if (claimed := self.slots.claim()) is not None:
                self.slots.release(self.slot, self.files)
                self.slot, self.files = claimed
                name = self.slots.names[self.slot]
                if name != self.used[-1]:
                    self.used.append(name)
                return True
            if not self.slots.refused(self.slot) and self.slots.resting(self.slot) == 0:
                return True
            self.slots.pause()


def from_environ(environ: Mapping[str, str], setup: str = "", first: int = 0) -> KeySlots | None:
    """The run's key slots when its agents reach their service through per-key proxies (``INFERENCE_SERVICE_PROXIES`` >
    0), else None (a served model or a runner). ``setup``: the setup of a fused wave this process runs an episode of;
    ``first``: the slot tried first on a tie."""
    proxies = int(environ.get("INFERENCE_SERVICE_PROXIES", "0").strip() or 0)
    if proxies <= 0:
        return None
    names = tuple(name.strip() for name in environ.get("INFERENCE_KEY_ENV", "").split(",") if name.strip())
    if len(names) != proxies:
        raise SystemExit(f"INFERENCE_KEY_ENV names {len(names)} keys for {proxies} proxies")
    folder = pathlib.Path(environ["RUN_DIR"]) / FOLDER_NAME
    leases: list[LeaseFiles] = []
    if (own := run_config.integer("inference.service.key_agents", 0, environ)) > 0:
        leases.append(LeaseFiles(folder / "setups" / (setup or "job"), own, names))
    if (shared := run_config.integer("inference.service.key_parallel", 0, environ)) > 0:
        # The launcher computes the directory when the setup names none (run_cluster.sh), so it arrives as env.
        root, digests = environ.get("INFERENCE_SERVICE_LEASE_DIR", "").strip(), environ.get(DIGESTS_ENV, "").split(",")
        if not root:
            raise SystemExit(
                "inference.service.key_parallel needs INFERENCE_SERVICE_LEASE_DIR, a directory every node sees"
            )
        if len(digests) != proxies or not all(digests):
            raise SystemExit(f"{DIGESTS_ENV} names {len(digests)} keys for {proxies} proxies")
        leases.append(LeaseFiles(pathlib.Path(root), shared, tuple(digests)))
    return KeySlots(names, folder, leases, first)
