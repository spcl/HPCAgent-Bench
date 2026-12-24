# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The GPU that generated device code is sized for: DaCe grids and per-block buffers hold as many blocks as it keeps
resident. The visible GPU is asked; a host without one (CI, a CPU node) takes ``build.gpu_multiprocessors``. One value
serves the generator (:func:`pinned`) and the key its output is cached under, so the two cannot name different GPUs."""

import contextlib
import functools
import os
import subprocess
import sys
from collections.abc import Iterator
from typing import NamedTuple

from hpcagent_bench import config

__all__ = ["GpuLimits", "pinned", "resolve", "visible"]

#: Prints the limits of the visible GPU as DaCe reads them, or nothing without one.
QUERY = """
from dace.transformation.passes.gpu_specialization.resident_blocks import query_device
limits = query_device()
if limits is not None:
    print(limits.multiprocessors, limits.threads_per_multiprocessor, limits.blocks_per_multiprocessor)
"""
#: Resident threads of one multiprocessor of either vendor, and its block limit (0: the threads alone bound it).
THREADS = 2048
BLOCKS = {"cuda": 32, "hip": 0}


class GpuLimits(NamedTuple):
    """The residency limits of one GPU: its SMs or CUs, and the threads and blocks each holds."""

    multiprocessors: int
    threads: int
    blocks: int


@functools.lru_cache(maxsize=2, typed=True)
def visible(backend: str) -> GpuLimits | None:
    """The limits of the visible GPU of ``backend`` (``cuda`` or ``hip``), None without one. A child process asks DaCe:
    callers that only look a key up never import it."""
    # DaCe's own spelling of its compiler.cuda.backend setting
    environment = {**os.environ, "DACE_compiler_cuda_backend": backend}
    done = subprocess.run([sys.executable, "-c", QUERY], env=environment, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"cannot ask DaCe for the visible {backend} GPU: {done.stderr.strip()[-400:]}")
    # DaCe may print notes of its own first
    lines = done.stdout.split("\n")
    found = [line.split() for line in lines if len(line.split()) == 3 and all(p.isdigit() for p in line.split())]
    return GpuLimits(*(int(part) for part in found[-1])) if found else None


def resolve(backend: str) -> GpuLimits:
    """The limits ``backend`` code is generated for: the visible GPU's, else ``build.gpu_multiprocessors``."""
    found = visible(backend)
    if found is not None:
        return found
    configured = config.current().build.gpu_multiprocessors
    return GpuLimits(configured.hip if backend == "hip" else configured.cuda, THREADS, BLOCKS[backend])


@contextlib.contextmanager
def pinned(backend: str) -> Iterator[None]:
    """DaCe generates for :func:`resolve`'s GPU inside."""
    from dace.config import set_temporary  # deferred: dace loads only where code is generated

    limits = resolve(backend)
    with (
        set_temporary("compiler", "cuda", "device_multiprocessors", value=limits.multiprocessors),
        set_temporary("compiler", "cuda", "device_threads_per_multiprocessor", value=limits.threads),
        set_temporary("compiler", "cuda", "device_blocks_per_multiprocessor", value=limits.blocks),
    ):
        yield
