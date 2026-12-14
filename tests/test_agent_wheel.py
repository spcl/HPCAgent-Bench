# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The hpcagent-agent wheel carries the agent prompt: every built-in overlay's prompt resolves from the wheel's own
texts, with no checkout behind them. The release smoke (``helpers/scripts/release.sh``) renders them from an install."""

import pathlib
import shutil
import subprocess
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
