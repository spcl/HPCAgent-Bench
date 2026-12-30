# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""zstd without the ``zstd`` binary (stdlib on 3.14+, ``backports.zstd`` before), a tar stream over it, and the print of
each file such a tar holds."""

import contextlib
import hashlib
import os
import pathlib
import sys
import tarfile
from collections.abc import Iterator
from typing import IO, Literal

from hpcagent_bench.cache_files import file_sha256

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd  # pyright: ignore[reportMissingImports]  # installed only below 3.14

__all__ = [
    "TAR_LEVEL",
    "Print",
    "ZstdError",
    "compress",
    "decompress",
    "file_print",
    "tar_print",
    "tar_prints",
    "zst_tar",
]

#: A regular file's size and sha256, or a link's target.
type Print = tuple[int, str]

#: zstd's level for a tar stream.
TAR_LEVEL = 10
#: What a corrupt or truncated zstd frame raises.
ZstdError: type[Exception] = zstd.ZstdError


def compress(data: bytes, level: int) -> bytes:
    return zstd.compress(data, level=level)


def decompress(data: bytes) -> bytes:
    return zstd.decompress(data)


@contextlib.contextmanager
def zst_tar(path: pathlib.Path, mode: Literal["r", "w"], threads: int = 0) -> Iterator[tarfile.TarFile]:
    """Read or write a tar stream over zstd at ``path`` (``threads=0`` uses every CPU this process may run on)."""
    if mode == "r":
        with zstd.open(path, "rb") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
            yield tar
        return
    options = {
        zstd.CompressionParameter.compression_level: TAR_LEVEL,
        zstd.CompressionParameter.nb_workers: threads or len(os.sched_getaffinity(0)),
    }
    with zstd.open(path, "wb", options=options) as raw, tarfile.open(fileobj=raw, mode="w|") as tar:
        yield tar


def file_print(path: pathlib.Path) -> Print:
    """The :data:`Print` of the file or link ``path``."""
    if path.is_symlink():
        return (0, f"->{path.readlink()}")
    return (path.stat().st_size, file_sha256(path))


def tar_print(info: tarfile.TarInfo, data: IO[bytes] | None) -> Print | None:
    """The :data:`Print` of one tar member (``data`` its reader, None for one that is no regular file); None for a
    folder and a hard link."""
    if info.issym():
        return (0, f"->{info.linkname}")
    if data is None or not info.isreg():
        return None
    digest = hashlib.sha256()
    while block := data.read(1 << 20):
        digest.update(block)
    return (info.size, digest.hexdigest())


def tar_prints(path: pathlib.Path) -> dict[str, Print]:
    """Every file and link of the zstd tar ``path`` with its :data:`Print`, read through to the end (a truncated
    stream raises). A hard link has the print of its target, or names the target the tar lacks."""
    found: dict[str, Print] = {}
    with zst_tar(path, "r") as tar:
        for member in tar:
            if member.islnk():
                found[member.name] = found.get(member.linkname, (0, f"=>{member.linkname}"))
            elif (fingerprint := tar_print(member, tar.extractfile(member) if member.isreg() else None)) is not None:
                found[member.name] = fingerprint
    return found
