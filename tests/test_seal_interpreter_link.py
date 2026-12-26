# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A sealed command starts the virtual environment's python although a cover hides the link it goes through."""

import pathlib
import subprocess
import sys

import pytest

from hpcagent_bench import seal
from tests.seal_capability import userns_refusal


@pytest.mark.parametrize("base_prefix", ["patch version", "link"])
@pytest.mark.parametrize("name", ["python", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}"])
def test_a_sealed_python_starts_through_a_minor_version_link_under_a_cover(
    name: str, base_prefix: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproducer (never remove): uv links cpython-3.12 to the patch version, the seal hid the link with the home
    # directory, and every /profile child died of "No such file or directory" (Tactics CI run 51334200090).
    assert userns_refusal() == ""
    covered, work = tmp_path / "home", tmp_path / "work"
    covered.mkdir()
    work.mkdir()
    minor = covered / "cpython-minor"
    minor.symlink_to(sys.base_prefix)
    python = f"python{sys.version_info.major}.{sys.version_info.minor}"
    subprocess.run([minor / "bin" / python, "-m", "venv", "--without-pip", tmp_path / "venv"], check=True)
    (packages,) = (tmp_path / "venv" / "lib").glob("python*/site-packages")
    (packages / "outer.pth").write_text("\n".join(path for path in sys.path if path))
    if base_prefix == "link":  # as the Python of the CI runners reports it: the link was made to point at itself
        (packages / "prefix.pth").write_text(f"import sys; sys.base_prefix = {str(minor)!r}\n")
    executable = str(tmp_path / "venv" / "bin" / name)
    monkeypatch.setattr(sys, "executable", executable)
    plan = seal.SealPlan(hide=(str(covered),), keep=(str(work),), readonly=(), workdir=str(work))

    refused = seal.probe(plan, (executable, "-c", "pass"))

    assert refused == ""
