# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A plugin's ``install`` command installs its package into the interpreter the judge runs in: ``{python}`` and
``{root}`` are filled in, it runs in ``root``, a plugin without one is left alone, and a failure names the plugin."""

import functools
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
from types import ModuleType

import pytest
from hpcagent_agent import plugins as agent_plugins

from hpcagent_bench import paths, plugins

_WORKTREE_AGENT: ModuleType | None = None


def worktree_agent() -> ModuleType:
    """This checkout's agent-side plugins module: the shared venv's editable install can point at another tree."""
    global _WORKTREE_AGENT  # noqa: PLW0603 -- one module per process, like the installed one
    if _WORKTREE_AGENT is None:
        source = paths.ROOT / "agent" / "hpcagent_agent" / "plugins.py"
        spec = importlib.util.spec_from_file_location("hpcagent_agent.plugins_from_worktree", source)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _WORKTREE_AGENT = module
    return _WORKTREE_AGENT


def install_block(install: dict[str, object]) -> str:
    """The manifest text of an ``install`` block (JSON is YAML, so no command needs quoting by hand)."""
    return f"\ninstall: {json.dumps(install)}\n"


def plugin_folder(repo: pathlib.Path, name: str, install: str) -> pathlib.Path:
    """``repo/plugin/<name>``, a plugin whose manifest carries ``install`` (YAML, empty for none)."""
    folder = repo / "plugin" / name
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(f"name: {name}\n{install}", encoding="utf-8")
    return folder


def test_the_install_command_runs_in_its_root_with_the_interpreter_and_root_filled_in(tmp_path: pathlib.Path) -> None:
    folder = plugin_folder(tmp_path, "probe", "")

    record = "import os, sys, pathlib; pathlib.Path(sys.argv[2]).write_text(sys.executable + '|' + sys.argv[1] + '|' + os.getcwd())"
    out = tmp_path / "installed.txt"
    folder.joinpath("plugin.yaml").write_text(
        "name: probe\n" + install_block({"root": "../..", "command": ["{python}", "-c", record, "{root}", str(out)]})
    )
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'probe'\n")

    sut = agent_plugins.install(agent_plugins.find([folder]), sys.executable)

    assert sut == ["probe"]
    python, root, cwd = out.read_text().split("|")
    assert python == sys.executable and root == cwd, "the command runs in the root it is given"
    assert pathlib.Path(root).name == tmp_path.name and pathlib.Path(root) != tmp_path, "a writable copy of the root"


def test_the_plugin_digest_follows_the_sources_a_copy_takes(tmp_path: pathlib.Path) -> None:
    """The recorded ``name:sha256`` follows what an install copy takes, and nothing it leaves out: the launch venv's
    own key is derived by its hook from the same mounted sources."""
    folder = plugin_folder(tmp_path, "probe", install_block({"root": "../..", "command": ["{python}", "-V"]}))
    (folder / "module.py").write_text("changed = True\n")
    before = agent_plugins.digest.__wrapped__(folder)

    (folder / "module.py").write_text("changed = False\n")

    assert agent_plugins.digest.__wrapped__(folder) != before
    changed = agent_plugins.digest.__wrapped__(folder)
    (folder / ".venv").mkdir()
    (folder / ".venv" / "lib.py").write_text("ignored = True\n")
    assert agent_plugins.digest.__wrapped__(folder) == changed


def test_a_failing_install_command_names_its_plugin(tmp_path: pathlib.Path) -> None:
    folder = plugin_folder(tmp_path, "broken", install_block({"command": ["{python}", "-c", "raise SystemExit(3)"]}))

    with pytest.raises(RuntimeError, match="plugin 'broken'"):
        agent_plugins.install(agent_plugins.find([folder]))

    # an install block without a command is refused by its file
    empty = plugin_folder(tmp_path, "empty", install_block({"command": []}))
    with pytest.raises(ValueError, match="plugin.yaml"):
        agent_plugins.find([empty])


def test_a_subpackage_named_build_is_installed_but_a_top_level_build_folder_is_not(tmp_path: pathlib.Path) -> None:
    folder = plugin_folder(tmp_path, "probe", "")
    (tmp_path / "pkg" / "build").mkdir(parents=True)
    (tmp_path / "pkg" / "build" / "arena.py").write_text("")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "stale.o").write_text("")
    listing = tmp_path / "listing.txt"
    record = "import pathlib, sys; pathlib.Path(sys.argv[2]).write_text(' '.join(sorted(str(p.relative_to(sys.argv[1])) for p in pathlib.Path(sys.argv[1]).rglob('*'))))"
    folder.joinpath("plugin.yaml").write_text(
        "name: probe\n"
        + install_block({"root": "../..", "command": ["{python}", "-c", record, "{root}", str(listing)]})
    )

    agent_plugins.install(agent_plugins.find([folder]))

    copied = listing.read_text().split()
    assert "pkg/build/arena.py" in copied and "build/stale.o" not in copied


def visible_as(monkeypatch: pytest.MonkeyPatch, folder: pathlib.Path, installed: pathlib.Path) -> None:
    """``folder`` through the user plugin variable, and ``installed`` as an installed package's entry point."""
    monkeypatch.delenv(agent_plugins.PLUGIN_DIRS_ENV, raising=False)
    monkeypatch.setenv(agent_plugins.USER_PLUGIN_DIRS_ENV, str(folder))
    monkeypatch.setattr(agent_plugins, "entry_point_dirs", lambda: (installed,))
    # A fresh cache for this test only: the module's own stays as other tests left it.
    monkeypatch.setattr(agent_plugins, "roots_of", functools.lru_cache(maxsize=8)(agent_plugins.roots_of.__wrapped__))


def test_a_plugin_that_installs_itself_is_found_once(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = install_block({"root": "../..", "command": ["{python}", "-V"]})
    folder = plugin_folder(tmp_path / "checkout", "selfie", install)
    visible_as(monkeypatch, folder, plugin_folder(tmp_path / "site-packages", "selfie", install))

    sut = agent_plugins.find(plugins.roots())

    assert [(plugin.name, plugin.root) for plugin in sut if plugin.name == "selfie"] == [("selfie", folder)]


def test_an_installed_plugin_of_a_folders_name_is_refused_when_the_folder_installs_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = plugin_folder(tmp_path / "checkout", "twin", "")
    visible_as(monkeypatch, folder, plugin_folder(tmp_path / "site-packages", "twin", ""))

    with pytest.raises(ValueError, match="plugin 'twin' is both"):
        agent_plugins.find(plugins.roots())


def test_the_mount_resolver_finds_a_plugin_inside_an_install_root(tmp_path: pathlib.Path) -> None:
    """The launch venv sees a mount whose child is an install root, not a plugin folder: the resolver finds the
    manifest inside it and names the bind by the manifest, as the launcher did."""
    mounted = tmp_path / "mount"
    folder = plugin_folder(
        mounted / "checkout", "nested", install_block({"root": "../..", "command": ["{python}", "-V"]})
    )
    agent = worktree_agent()
    (line,) = agent.entries(mounted, [mounted], nested=True)
    assert line == (f"{folder.parents[1]}:{mounted / 'nested'}:{mounted / 'nested' / 'plugin' / 'nested'}")


def test_the_launchers_resolved_list_wins_over_every_other_source(tmp_path: pathlib.Path) -> None:
    """``HPCAGENT_BENCH_PLUGIN_DIRS`` is already resolved by the launcher: re-reading shipped, user or installed
    folders beside it would bind a different set of plugins in the same job."""
    exported = plugin_folder(tmp_path / "exported", "exported", "")
    plugin_folder(tmp_path / "user", "userone", "")
    agent = worktree_agent()
    roots = agent.roots_of(str(exported), str(tmp_path / "user"))
    assert [agent.read(root).name for root in roots] == ["exported"]


@pytest.mark.parametrize(
    ("folder_install", "installed_install", "winner"),
    [
        (True, False, "folder"),
        (False, True, "installed"),
        (False, False, "clash"),
    ],
)
def test_entry_point_dedupe_is_symmetric_in_install_presence(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, folder_install: bool, installed_install: bool, winner: str
) -> None:
    """The side that declares an install is the source of the package; neither declaring one is a real clash."""
    install = install_block({"root": ".", "command": ["{python}", "-V"]})
    folder = plugin_folder(tmp_path / "checkout", "twin", install if folder_install else "")
    installed = plugin_folder(tmp_path / "site-packages", "twin", install if installed_install else "")
    agent = worktree_agent()
    monkeypatch.setattr(agent, "entry_point_dirs", lambda: (installed,))
    monkeypatch.delenv(agent.PLUGIN_DIRS_ENV, raising=False)
    agent.roots_of.cache_clear()
    roots = agent.roots_of("", str(tmp_path / "checkout" / "plugin"))
    if winner == "clash":
        with pytest.raises(ValueError, match="plugin 'twin' is both"):
            agent.find(roots)
    else:
        twins = [root for root in agent.find(roots) if root.name == "twin"]
        assert [root.name for root in twins] == ["twin"]
        assert twins[0].root == (folder if winner == "folder" else installed).resolve()


@pytest.mark.parametrize(
    ("roles", "judge", "agent"),
    [({}, True, False), ({"roles": ["agent"]}, False, True), ({"roles": ["judge", "agent"]}, True, True)],
)
def test_a_plugin_installs_into_the_roles_it_names_the_judge_by_default(
    tmp_path: pathlib.Path, roles: dict[str, list[str]], judge: bool, agent: bool
) -> None:
    folder = plugin_folder(tmp_path, "probe", install_block({"root": ".", "command": ["{python}", "-V"], **roles}))
    found = agent_plugins.find([folder])

    sut = {role: agent_plugins.install(found, sys.executable, role) == ["probe"] for role in ("judge", "agent")}

    assert sut == {"judge": judge, "agent": agent}


@pytest.mark.skipif(shutil.which("uv") is None, reason="the wheel is built and installed with uv")
def test_the_wheel_ships_the_plugins_a_fresh_install_finds(tmp_path: pathlib.Path) -> None:
    """The image builds the wheel from hpcagent_bench/ and pyproject.toml alone: its plugin data must be in the
    wheel, or a fresh install finds none and ``plugins check`` says the empty list is fine."""
    source, out = tmp_path / "src", tmp_path / "out"
    shutil.copytree(paths.PACKAGE, source / "hpcagent_bench", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(paths.ROOT / "pyproject.toml", source / "pyproject.toml")
    built = subprocess.run(
        [
            "uv",
            "build",
            "--wheel",
            "--no-build-isolation",
            "--python",
            sys.executable,
            "--out-dir",
            str(out),
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    (wheel,) = out.glob("hpcagent_bench-*.whl")

    venv = tmp_path / "venv"
    created = subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert created.returncode == 0, created.stderr
    installed = subprocess.run(
        ["uv", "pip", "install", "--python", str(venv / "bin" / "python"), "--no-deps", str(wheel)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr
    # Only the wheel is installed here; its dependencies come from this checkout's environment (no network in a test).
    (site,) = (venv / "lib").glob("python*/site-packages")
    (site / "zz-dependencies.pth").write_text(
        str(next((pathlib.Path(sys.prefix) / "lib").glob("python*/site-packages")))
        + "\n"
        + str(paths.ROOT / "agent")
        + "\n"
    )

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", agent_plugins.PLUGIN_DIRS_ENV, agent_plugins.USER_PLUGIN_DIRS_ENV)
    }
    done = subprocess.run(
        [str(venv / "bin" / "python"), "-m", "hpcagent_bench.plugins", "roots"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    roots = [pathlib.Path(line) for line in done.stdout.splitlines()]
    assert [root.name for root in roots] == ["autokernel", "optimas"], done.stdout
