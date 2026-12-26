# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The key slots of a proxied service on one agent node: which key serves an episode, and how many episodes a key
serves at once.

A service setup that names several keys (``INFERENCE_KEY_ENV=K0,K1``) gets one loopback proxy per key on every
agent node (node.py), listed in that order in ``VLLM_REPLICA_URLS``. An episode leases the key with the
fewest running episodes on this node. Two caps bound a key's load, and an episode waits for a free lease when every
key is at one of them:

* ``inference.service.key_agents``: the episodes one key serves at once over the whole setup, split exactly over
  its ``AGENT_NODES`` nodes (node r takes ``cap // nodes``, plus one when ``r < cap % nodes``). A fused wave runs each
  episode in a driver process of its own, so there the node's share is held as lease files in a node-local directory
  of the setup (``local_root``), which every process of the setup on the node sees.
* ``inference.service.key_parallel``: what the service admits per key, shared by every node, setup and job that
  uses the key. Each key has that many lease files under ``INFERENCE_SERVICE_LEASE_DIR`` (a directory named by a
  digest of the key, never by its value); an episode holds one under ``flock`` for its whole run, so a crashed
  episode frees its lease with its process.

The record names the key by its variable, never by its value."""

import contextlib
import dataclasses
import fcntl
import hashlib
import os
import pathlib
import threading
from collections.abc import Iterator, Mapping, Sequence

from hpcagent_agent import run_config

__all__ = ["GlobalLeases", "KeySlots", "from_environ", "node_share"]

#: How often a waiting episode looks again, in seconds: another job may hold the shared leases, or this one stop.
LEASE_POLL_SECONDS = 15.0

#: Where an upstream key reaches this node's proxies (node.py), slot k in ``<prefix><k>``.
PROXY_KEY_PREFIX = "LITELLM_UPSTREAM_KEY_"


@dataclasses.dataclass(frozen=True, slots=True)
class GlobalLeases:
    """``parallel`` lease files per key, one directory per key under ``root``, shared by every holder of the key."""

    root: pathlib.Path
    parallel: int
    #: Per slot, the directory name of its key: a digest of the key, or of its variable when the value is unseen.
    digests: tuple[str, ...]

    def try_acquire(self, slot: int) -> int | None:
        """An open, locked lease file of ``slot``'s key, or None when all ``parallel`` are held."""
        directory = self.root / self.digests[slot]
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        for lease in range(self.parallel):
            fd = os.open(directory / f"lease-{lease}", os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            return fd
        return None


def node_share(cap: int, nodes: int, rank: int) -> int:
    """Node ``rank``'s part of a setup-wide ``cap`` split over ``nodes`` nodes: the parts sum to ``cap``."""
    return cap // nodes + (1 if rank % nodes < cap % nodes else 0)


class KeySlots:
    """Per-node leases on the key slots of one setup; safe to share between the driver's worker threads."""

    __slots__ = ("cap", "changed", "first", "leased", "leases", "local", "names")

    def __init__(
        self,
        names: Sequence[str],
        cap: int,
        leases: GlobalLeases | None = None,
        local: GlobalLeases | None = None,
        first: int = 0,
    ) -> None:
        #: The key variables, slot k serving through the k-th proxy.
        self.names = tuple(names)
        #: The most episodes one key serves at once on this node; 0 = no cap.
        self.cap = cap
        #: The service's per-key cap, shared with every other holder of the keys; None = not declared.
        self.leases = leases
        #: This node's cap held as lease files every driver process of the setup on the node sees (a fused wave);
        #: None = the cap is counted in this process.
        self.local = local
        #: The slot tried first on a tie: a fused wave's process starts at its problem's index, so its episodes
        #: stripe over the keys as one process's threads do.
        self.first = first
        self.leased = [0] * len(self.names)
        self.changed = threading.Condition()

    def claim(self) -> tuple[int, tuple[int, ...]] | None:
        """The least-busy slot under this node's cap whose key has a free shared lease (from :attr:`first` on a
        tie), counted as leased, with the lease files it holds; None when there is none."""
        count = len(self.names)
        with self.changed:
            order = sorted(range(count), key=lambda slot: (self.leased[slot], (slot - self.first) % count))
            for slot in order:
                if self.local is None and self.cap and self.leased[slot] >= self.cap:
                    continue
                held: list[int] = []
                for leases in (self.local, self.leases):
                    if leases is None:
                        continue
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

    @contextlib.contextmanager
    def lease(self, stop: threading.Event) -> Iterator[int | None]:
        """Hold a key slot for one episode: waits while every key is at this node's cap or at the service's. None once
        ``stop`` is set before a slot was free."""
        while (claimed := self.claim()) is None:
            with self.changed:
                self.changed.wait(LEASE_POLL_SECONDS)
            if stop.is_set():
                yield None
                return
        slot, fds = claimed
        try:
            yield slot
        finally:
            for fd in fds:
                os.close(fd)  # closing the file drops its flock
            with self.changed:
                self.leased[slot] -= 1
                self.changed.notify_all()


def global_leases(names: Sequence[str], environ: Mapping[str, str]) -> GlobalLeases | None:
    """The shared per-key leases ``inference.service.key_parallel`` declares, None when it is 0."""
    parallel = run_config.integer("inference.service.key_parallel", 0, environ)
    if parallel <= 0:
        return None
    # The launcher computes the directory when the setup names none (run_cluster.sh), so it arrives as env.
    root = environ.get("INFERENCE_SERVICE_LEASE_DIR", "").strip()
    if not root:
        raise SystemExit(
            "inference.service.key_parallel needs INFERENCE_SERVICE_LEASE_DIR, a directory every node sees"
        )
    return GlobalLeases(pathlib.Path(root), parallel, key_digests(names, environ))


def key_digests(names: Sequence[str], environ: Mapping[str, str]) -> tuple[str, ...]:
    """Per slot, a digest of its key's value (of its variable when the value is unseen): a lease directory name."""
    return tuple(
        hashlib.sha256((environ.get(f"{PROXY_KEY_PREFIX}{slot}", "").strip() or name).encode()).hexdigest()[:16]
        for slot, name in enumerate(names)
    )


def from_environ(environ: Mapping[str, str], local_root: pathlib.Path | None = None, first: int = 0) -> KeySlots | None:
    """The node's key slots when the setup reaches its service through per-key proxies
    (``INFERENCE_SERVICE_PROXIES`` > 0), else None (a served model or a direct service). ``local_root``: a node-local
    directory of this setup where the node's cap is held as lease files (a fused wave's processes); ``first``: the
    slot tried first on a tie."""
    proxies = int(environ.get("INFERENCE_SERVICE_PROXIES", "0").strip() or 0)
    if proxies <= 0:
        return None
    names = [name.strip() for name in environ.get("INFERENCE_KEY_ENV", "").split(",") if name.strip()]
    if len(names) != proxies:
        raise SystemExit(f"INFERENCE_KEY_ENV names {len(names)} keys for {proxies} proxies")
    per_setup = run_config.integer("inference.service.key_agents", 0, environ)
    nodes = max(1, int(environ.get("AGENT_NODES", "1").strip() or 1))
    rank = int(environ.get("AGENT_NODE_RANK", environ.get("SLURM_PROCID", "0")).strip() or 0)
    cap = max(1, node_share(per_setup, nodes, rank)) if per_setup > 0 else 0
    local = None if local_root is None or cap == 0 else GlobalLeases(local_root, cap, key_digests(names, environ))
    return KeySlots(names, cap, global_leases(names, environ), local, first)
