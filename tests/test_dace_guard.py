# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which DaCe the benchmark accepts (dace-extended, or a developer's checkout alone) and which commit it reports."""

import json
import pathlib
import re
import tomllib
from importlib import metadata

import pytest
from hpcagent_agent import judge_key

from hpcagent_bench import dace_guard
from hpcagent_bench.cpf import canonical
from hpcagent_bench.paths import ROOT

SHA = "0123456789abcdef0123456789abcdef01234567"
CHECKOUT = {"url": "file:///src/dace", "dir_info": {"editable": True}}
GIT = {"url": "https://github.com/spcl/dace.git", "vcs_info": {"vcs": "git", "commit_id": SHA}}


class FakeDist:
    """An installed distribution: its version, its ``direct_url.json`` (None: installed from an index), its files."""

    def __init__(self, version: str, origin: dict[str, object] | None, root: pathlib.Path | None = None) -> None:
        self.version = version
        self.origin = origin
        self.root = root

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return None if self.origin is None else json.dumps(self.origin)

    def locate_file(self, path: str) -> pathlib.Path:
        return (self.root or pathlib.Path("/nonexistent")) / path


def installs(monkeypatch: pytest.MonkeyPatch, dists: dict[str, FakeDist]) -> None:
    """Make ``metadata.distribution`` see exactly ``dists``, and ``import dace`` load the installed one (the runner's
    real dace is no tree of its own: :func:`canonical.dace_commit` would read its stamp, not the fake's)."""
    monkeypatch.setattr(canonical, "imported_dace_tree", lambda: None)

    def distribution(name: str) -> FakeDist:
        if name not in dists:
            raise metadata.PackageNotFoundError(name)
        return dists[name]

    monkeypatch.setattr(metadata, "distribution", distribution)


@pytest.mark.parametrize(
    ("dists", "verdict"),
    [
        ({"dace-extended": FakeDist("1.0.0", None)}, ""),
        ({"dace": FakeDist("2.0.0b2", CHECKOUT)}, ""),
        ({"dace": FakeDist("2.0.0b2", GIT)}, ""),
        ({}, "not installed"),
        ({"dace": FakeDist("1.0.2", None)}, "upstream DaCe 1.0.2"),
        ({"dace": FakeDist("1.0.2", None), "dace-extended": FakeDist("1.0.0", None)}, "upstream DaCe 1.0.2"),
        ({"dace": FakeDist("2.0.0b2", CHECKOUT), "dace-extended": FakeDist("1.0.0", None)}, "both installed"),
    ],
)
def test_the_guard_accepts_dace_extended_or_a_checkout_alone(
    monkeypatch: pytest.MonkeyPatch, dists: dict[str, FakeDist], verdict: str
) -> None:
    """Upstream PyPI dace shares the dace/ folder with dace-extended, so it is refused beside it or in its place."""
    installs(monkeypatch, dists)
    problem = dace_guard.dace_problem()
    assert (verdict in problem) if verdict else problem == ""


def test_the_console_script_refuses_every_verb_while_upstream_dace_is_installed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`hpcagent-bench <verb>` runs nothing and names the fix while upstream dace replaces DaCe extended."""
    installs(monkeypatch, {"dace": FakeDist("1.0.2", None)})
    monkeypatch.setattr("sys.argv", ["hpcagent-bench", "--version"])
    monkeypatch.delenv(judge_key.JUDGE_KEY_ENV)  # given one, the script would start this process again
    assert dace_guard.console_main() == 2
    assert "pip install 'hpcagent-bench[dace-extended]'" in capsys.readouterr().err


def test_python_m_hpcagent_bench_cannot_bypass_the_guard(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The cluster launcher spawns ``python -m hpcagent_bench``; it must refuse upstream DaCe just as the console
    script does."""
    installs(monkeypatch, {"dace": FakeDist("1.0.2", None)})
    called: list[object] = []
    import hpcagent_bench.cli as cli

    monkeypatch.setattr(cli, "main", lambda *_: called.append(True) or 0)
    assert dace_guard.module_main(["--version"]) == 2
    assert called == []
    assert "pip install 'hpcagent-bench[dace-extended]'" in capsys.readouterr().err
    installs(monkeypatch, {"dace-extended": FakeDist("1.0.0", None)})
    assert dace_guard.module_main(["--version"]) == 0
    assert called == [True]


def test_a_git_install_reports_its_commit_and_an_index_install_without_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Without a recorded commit the CPF cache has no key, so a DaCe naming none is refused, not keyed on ""."""
    installs(monkeypatch, {"dace": FakeDist("2.0.0b2", GIT)})
    assert canonical.dace_commit() == SHA
    installs(monkeypatch, {"dace-extended": FakeDist("1.0.0", None)})
    with pytest.raises(RuntimeError, match="no spcl/dace commit"):
        canonical.dace_commit()
    # A PyPI release has no direct_url.json: its commit is the one it writes as dace.__commit__.
    (tmp_path / "dace").mkdir()
    (tmp_path / "dace" / "version.py").write_text(f'__version__ = "1.0.0"\n__commit__ = "{SHA}"\n')
    installs(monkeypatch, {"dace-extended": FakeDist("1.0.0", None, tmp_path)})
    assert canonical.dace_commit() == SHA


def test_only_the_dace_extended_extra_brings_dace_and_it_comes_from_pypi() -> None:
    """A plain install leaves the choice of DaCe open. No git source for dace-extended, and upstream dace is overridden
    away. Every framework set installs the extra: the images sync one of them."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = project["project"]["optional-dependencies"]
    assert [dep for dep in project["project"]["dependencies"] if re.match(r"dace(-extended)?\b(?!-)", dep)] == []
    assert [re.sub(r"[\d.]+(post\d+)?$", "", dep) for dep in extras["dace-extended"]] == [
        "dace-extended>=",
        "dace-relayout[dace-extended]>=",
    ]
    assert all("hpcagent_bench[dace-extended,dev]" in extras[name] for name in ("cpu", "amdgpu", "nvgpu"))
    sources = project["tool"]["uv"]["sources"]
    assert "dace" not in sources and "dace-extended" not in sources and "dace-relayout" not in sources
    assert "dace ; sys_platform == 'never'" in project["tool"]["uv"]["override-dependencies"]
