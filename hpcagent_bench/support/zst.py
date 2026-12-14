# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""zstd without the ``zstd`` binary: the standard library's ``compression.zstd`` from Python 3.14, the
``backports.zstd`` package (the same API) before, and :func:`zst_tar`, the one tar stream over it."""

import contextlib
import os
import pathlib
import sys
import tarfile
from collections.abc import Iterator
from typing import Literal

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd  # pyright: ignore[reportMissingImports]  # installed only below 3.14

__all__ = ["TAR_LEVEL", "ZstdError", "compress", "decompress", "zst_tar"]

#: zstd's level for a tar stream (the former ``zstd -10``).
TAR_LEVEL = 10
#: What a corrupt or truncated zstd frame raises.
ZstdError: type[Exception] = zstd.ZstdError


def compress(data: bytes, level: int) -> bytes:
    """``data`` as one zstd frame at ``level``."""
    return zstd.compress(data, level=level)


def decompress(data: bytes) -> bytes:
    """The bytes of the zstd frames ``data``."""
    return zstd.decompress(data)


@contextlib.contextmanager
def zst_tar(path: pathlib.Path, mode: Literal["r", "w"], threads: int = 0) -> Iterator[tarfile.TarFile]:
    """A tar stream of the zstd file ``path``, read (``r``) or written (``w``, :data:`TAR_LEVEL` on ``threads`` worker
    threads, 0 = every core)."""
    if mode == "r":
        with zstd.open(path, "rb") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
            yield tar
        return
    options = {
        zstd.CompressionParameter.compression_level: TAR_LEVEL,
        zstd.CompressionParameter.nb_workers: threads or os.cpu_count() or 1,
    }
    with zstd.open(path, "wb", options=options) as raw, tarfile.open(fileobj=raw, mode="w|") as tar:
        yield tar
