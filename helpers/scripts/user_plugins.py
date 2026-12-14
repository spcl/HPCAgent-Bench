#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""User plugins at the versions a pins file names. The benchmark ships no pins file and names no plugin: the plugin's own
repository, or a study's folder, keeps one and passes it with ``--pins`` (or ``HPCAGENT_BENCH_USER_PLUGIN_PINS``).

A pins file is a YAML mapping of plugin name to its pin (:class:`Pin`): a released PyPI distribution (``package`` at
``version``) and the plugin folder inside its sdist (``folder``). A plugin with no PyPI release yet is pinned to a git
``commit`` of its ``repository`` instead of a ``version``; the first ``bump`` after its first release moves it to the
release.

``checkout DEST [NAME ...]``: unpack each (default: all) into ``DEST/<name>`` (the sdist, or a clone at the commit) and
print the plugin folders, ``:``-joined (``HPCAGENT_BENCH_USER_PLUGIN_DIRS``). ``bump [NAME ...]``: move each (default:
all) to its distribution's newest PyPI release; one without a release keeps its pin.
"""

import argparse
import hashlib
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request

import pydantic
from hpcagent_agent import yaml_file

#: The variable that names the pins file when ``--pins`` is not given.
PINS_ENV = "HPCAGENT_BENCH_USER_PLUGIN_PINS"

PYPI_JSON = "https://pypi.org/pypi/{package}/json"


class Pin(pydantic.BaseModel):
    """One plugin's pin: a release (``version``) or a commit of a repository, and the plugin folder inside it."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    #: The PyPI distribution (``bump`` asks PyPI for its newest release).
    package: str = pydantic.Field(min_length=1)
    version: str | None = pydantic.Field(default=None, min_length=1)
    repository: str | None = pydantic.Field(default=None, min_length=1)
    commit: str | None = pydantic.Field(default=None, min_length=1)
    #: The plugin folder inside the sdist or the clone.
    folder: str = pydantic.Field(min_length=1)

    @pydantic.model_validator(mode="after")
    def release_or_commit(self) -> "Pin":
        if self.version is None and (self.repository is None or self.commit is None):
            raise ValueError("a pin names a version, or the repository and the commit of a plugin without a release")
        if self.version is not None and (self.repository is not None or self.commit is not None):
            raise ValueError("a pin names a version or a repository and commit, not both")
        return self


#: The one model of a pins file.
PINS_FILE = pydantic.TypeAdapter(dict[str, Pin])


def git(*args: str, cwd: pathlib.Path | None = None) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed (exit {done.returncode}):\n{done.stderr.strip()}")
    return done.stdout.strip()


def all_pins(pins_file: pathlib.Path) -> dict[str, Pin]:
    return yaml_file.load(pins_file, PINS_FILE)


def pins(pins_file: pathlib.Path, names: list[str]) -> dict[str, Pin]:
    """The pins of ``names`` (none: all); a name ``pins_file`` does not hold stops the run."""
    known = all_pins(pins_file)
    if unknown := sorted(set(names) - set(known)):
        raise SystemExit(f"{pins_file}: no plugin {unknown}; known: {sorted(known)}")
    return {name: pin for name, pin in known.items() if not names or name in names}


def pypi(package: str) -> dict[str, object] | None:
    """PyPI's JSON page of ``package``, or None when PyPI has no such distribution."""
    try:
        with urllib.request.urlopen(PYPI_JSON.format(package=package), timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def sdist(package: str, version: str) -> tuple[str, str]:
    """The URL and sha256 of the sdist of ``package`` ``version`` on PyPI."""
    page = pypi(package)
    releases = page["releases"] if page else {}
    files = [f for f in releases.get(version, []) if f["packagetype"] == "sdist"]
    if not files:
        raise SystemExit(f"PyPI has no sdist of {package} {version}")
    return files[0]["url"], files[0]["digests"]["sha256"]


def unpack_release(repo: pathlib.Path, package: str, version: str) -> pathlib.Path:
    """``package`` ``version``'s sdist unpacked into ``repo`` (replacing what was there); returns its root."""
    url, sha256 = sdist(package, version)
    with urllib.request.urlopen(url, timeout=300) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url}: sha256 does not match PyPI's")
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir(parents=True)
    archive = repo.with_suffix(".tar.gz")
    archive.write_bytes(data)
    with tarfile.open(archive) as tar:
        tar.extractall(repo, filter="data")
    archive.unlink()
    (root,) = repo.iterdir()
    return root


def clone_commit(repo: pathlib.Path, repository: str, commit: str) -> pathlib.Path:
    if not (repo / ".git").is_dir():
        repo.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=repo)
        git("remote", "add", "origin", repository, cwd=repo)
    git("fetch", "-q", "--depth", "1", "origin", commit, cwd=repo)
    git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=repo)
    return repo


def checkout(pins_file: pathlib.Path, dest: pathlib.Path, names: list[str]) -> str:
    folders: list[str] = []
    for name, pin in pins(pins_file, names).items():
        repo = dest / name
        if pin.version is not None:
            root = unpack_release(repo, pin.package, pin.version)
        else:
            assert pin.repository is not None and pin.commit is not None  # the model refuses a pin with neither
            root = clone_commit(repo, pin.repository, pin.commit)
        folders.append(str((root / pin.folder).resolve()))
    return ":".join(folders)


def newest_version(package: str) -> str | None:
    """The newest release of ``package`` on PyPI, or None when it has none."""
    page = pypi(package)
    return str(page["info"]["version"]) if page else None


def write_pins(pins_file: pathlib.Path, plugins: dict[str, Pin]) -> None:
    """Rewrite ``pins_file``: its leading comment block unchanged, then one entry per plugin."""
    header = "".join(
        itertools.takewhile(lambda line: line.startswith("#") or not line.strip(), pins_file.open(encoding="utf-8"))
    )
    entries = [
        "\n".join(
            [f"{name}:", *(f"  {key}: {json.dumps(value)}" for key, value in pin.model_dump(exclude_none=True).items())]
        )
        + "\n"
        for name, pin in plugins.items()
    ]
    pins_file.write_text(header + "\n".join(entries), encoding="utf-8")


def bump(pins_file: pathlib.Path, names: list[str]) -> None:
    plugins = all_pins(pins_file)
    for name in pins(pins_file, names):
        pin = plugins[name]
        version = newest_version(pin.package)
        if version is None:
            print(f"{name}: PyPI has no {pin.package} release; keeps {pin.version or pin.commit}")
            continue
        plugins[name] = Pin(package=pin.package, version=version, folder=pin.folder)
        print(f"{name}: {pin.package} {version}")
    write_pins(pins_file, plugins)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pins", type=pathlib.Path, default=os.environ.get(PINS_ENV) or None, help=f"default: ${PINS_ENV}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    checking_out = commands.add_parser("checkout")
    checking_out.add_argument("dest", type=pathlib.Path)
    checking_out.add_argument("names", nargs="*")
    commands.add_parser("bump").add_argument("names", nargs="*")
    args = parser.parse_args(argv)
    if args.pins is None:
        parser.error(f"name the pins file: --pins FILE or ${PINS_ENV}")
    if args.command == "checkout":
        print(checkout(args.pins, args.dest, args.names))
    else:
        bump(args.pins, args.names)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
