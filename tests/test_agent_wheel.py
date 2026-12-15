# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The hpcagent-agent wheel carries the agent prompt: every built-in overlay's prompt resolves from the wheel's own
texts, with no checkout behind them. The release smoke (``helpers/scripts/release.sh``) renders them from an install.
The CI unit sweep runs this file, so it is also the guard that both built wheels resolve every built-in packet's agent
and task prompt from a temporary directory, with the checkout off the import path."""

import os
import pathlib
import shutil
import subprocess
import sys
import sysconfig
import zipfile

from hpcagent_agent import prompt_blocks

from hpcagent_bench import paths, prompt_build
from hpcagent_bench.precommit_support import git_tracked


def test_the_agent_wheel_ships_and_resolves_every_prompt_text(tmp_path: pathlib.Path) -> None:
    subprocess.run(
        [str(shutil.which("uv")), "build", "-q", "--wheel", "--out-dir", str(tmp_path), str(paths.ROOT / "agent")],
        check=True,
    )
    (wheel,) = tmp_path.glob("hpcagent_agent-*.whl")
    installed = tmp_path / "site"
    zipfile.ZipFile(wheel).extractall(installed)
    texts = [
        pathlib.Path(name).relative_to("agent")
        for name in git_tracked("agent", cwd=paths.ROOT)
        if pathlib.Path(name).is_relative_to(f"agent/{prompt_blocks.PROMPT_SUBDIR}")
    ]
    assert texts, "no prompt text is tracked"
    assert not [name for name in texts if not (installed / name).is_file()], "the wheel lacks prompt texts"
    shipped = installed / prompt_blocks.PROMPT_SUBDIR
    overlays = prompt_build.builtin_overlays(shipped)
    assert overlays.keys() == prompt_build.builtin_overlays().keys()
    for name in overlays:
        assert prompt_blocks.render(prompt_build.resolve_layers([name], agent=shipped)).strip(), name


#: Resolves the agent and the task prompt of every built-in packet from the installed wheels (``argv[1]`` is the venv
#: they sit in), which fails if a text, YAML or template the prompts read is not shipped.
RESOLVE_PACKETS = """
import sys

from hpcagent_agent import prompt_blocks

from hpcagent_bench import prompt_build, vocabulary
from hpcagent_bench.harness import prompt_config

for module in (prompt_blocks, prompt_build):
    assert module.__file__.startswith(sys.argv[1]), f"{module.__name__} imported from {module.__file__}, not the wheel"
prompt_build.resolve_layers([])  # registers the shipped packets
for packet in sorted(vocabulary.PACKETS.entries):
    assert prompt_blocks.render(prompt_build.resolve_layers([], packet)).strip(), packet
    blocks = prompt_config.task_blocks(packet, ())
    assert blocks.on("intro") and blocks.on("delivery"), packet
print(len(vocabulary.PACKETS.entries))
"""


def test_the_built_wheels_resolve_every_packets_prompts_without_the_checkout(tmp_path: pathlib.Path) -> None:
    """Both wheels, installed (not editable) into a fresh venv that borrows only this environment's dependencies
    through a ``.pth``, run from a temporary directory."""
    uv = str(shutil.which("uv"))
    dist, venv, cwd = tmp_path / "dist", tmp_path / "venv", tmp_path / "cwd"
    cwd.mkdir()
    for project in (paths.ROOT, paths.ROOT / "agent"):
        subprocess.run([uv, "build", "-q", "--wheel", "--out-dir", str(dist), str(project)], check=True)
    subprocess.run([uv, "venv", "-q", "--python", sys.executable, str(venv)], check=True)
    python = venv / "bin" / "python"
    subprocess.run([uv, "pip", "install", "-q", "--no-deps", "--python", str(python), *dist.glob("*.whl")], check=True)
    (venv_site,) = venv.glob("lib/python*/site-packages")
    (venv_site / "dependencies.pth").write_text(sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")
    # The packet vocabulary reads the site directory (models, studies), which no wheel carries: it is the checkout's.
    env = {**os.environ, paths.EXPERIMENTS_ENV: str(paths.EXPERIMENTS_DIR)}
    env.pop("PYTHONPATH", None)
    done = subprocess.run(
        [str(python), "-P", "-c", RESOLVE_PACKETS, str(venv)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert int(done.stdout.split()[-1]) > 1
