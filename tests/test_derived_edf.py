# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The container-runtime seam's ``derived_edf`` rewrite of a registered EDF (``launch/container.py``)."""

import concurrent.futures
import pathlib
import subprocess
import sys
import tomllib

import pytest

from hpcagent_bench import paths
from hpcagent_bench.launch import container

REPO_ROOT = paths.ROOT
AGENT_MOUNT = f"{REPO_ROOT}/agent:/opt/hpcagent-bench-agent:ro"
# The judge does not get the agent tools and the agent does not get the generated cache: emit_reference_source lowers
# the reference into the target language.
GENERATED_MOUNT = "generated:/opt/generated"


def launch_env(tmp_path: pathlib.Path, edf_dir: pathlib.Path) -> dict[str, str]:
    """What run_cluster.sh exports before it wraps a step."""
    run_dir = tmp_path / "run"
    return {
        "PATH": "/usr/bin:/bin",
        "RUN_DIR": str(run_dir),
        "SHARED_HOST_DIR": str(run_dir / "shared"),
        "SHARED_MOUNT": "/shared",
        "EDF_PATH": str(edf_dir),
        "HPCAGENT_BENCH_REPO": str(REPO_ROOT),
        "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(paths.EXPERIMENTS_DIR),
        "SCRIPT_DIR": str(REPO_ROOT / "hpcagent_bench" / "cluster"),
        "RUN_ROOT": str(run_dir),
        # The engine's mounts name its weights and JIT roots.
        "SCRATCH": str(tmp_path),
        "FAST_SCRATCH": str(tmp_path / "fast"),
        "JIT_CACHE_ROOT": str(tmp_path / ".hpcagentbench-cache"),
        "AGENT_LAUNCH_DIR": str(run_dir / ".agent-launch"),
        "GENERATED_CACHE_HOST": str(run_dir / "generated"),
        "GENERATED_CACHE_MOUNT": "/opt/generated",
    }


def run_derived_edf(
    tmp_path: pathlib.Path, name: str, edf_dir: pathlib.Path, role: str = "judge"
) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
    """``container wrap`` under ce for ``role`` with EDF_PATH pointed at ``edf_dir``; return (proc, shared_dir), proc's
    stdout the derived EDF's path."""
    env = launch_env(tmp_path, edf_dir)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hpcagent_bench.launch",
            "container",
            "wrap",
            "--runtime=ce",
            f"--role={role}",
            f"--ce-env={name}",
            "--inference-nodes=1",
            "--mode=pp",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    proc.stdout = proc.stdout.rstrip("\0").removeprefix("--environment=")
    return proc, pathlib.Path(env["SHARED_HOST_DIR"])


def write_edf(edf_dir: pathlib.Path, name: str, body: str) -> None:
    edf_dir.mkdir(parents=True, exist_ok=True)
    (edf_dir / f"{name}.toml").write_text(body)


MULTILINE_EDF = """image = "docker://example/hpcagent-bench:latest"
workdir = "/workspace"
mounts = [
    "/scratch:/scratch",
]

[env]
FI_PROVIDER = "cxi"
"""


def test_two_roles_get_two_files(tmp_path: pathlib.Path) -> None:
    """The reason the role is in the path at all."""
    edf_dir = tmp_path / "edf"
    write_edf(edf_dir, "bench", MULTILINE_EDF)

    judge, _ = run_derived_edf(tmp_path, "bench", edf_dir, role="judge")
    agent, _ = run_derived_edf(tmp_path, "bench", edf_dir, role="agent")

    assert judge.returncode == 0, judge.stderr + agent.stderr
    assert agent.returncode == 0, judge.stderr + agent.stderr
    assert judge.stdout != agent.stdout
    assert pathlib.Path(judge.stdout).name == "bench.judge.toml"
    assert pathlib.Path(agent.stdout).name == "bench.agent.toml"


def test_a_missing_edf_exits_2(tmp_path: pathlib.Path) -> None:
    edf_dir = tmp_path / "edf"
    write_edf(edf_dir, "other", MULTILINE_EDF)

    proc, _ = run_derived_edf(tmp_path, "bench", edf_dir)

    assert proc.returncode == 2
    assert "bench.toml" in proc.stderr
    assert "not found" in proc.stderr

    # A single-line mounts block is refused too.
    write_edf(edf_dir, "bench", 'image = "docker://example/hpcagent-bench:latest"\nmounts = ["/scratch:/scratch"]\n')

    proc, _ = run_derived_edf(tmp_path, "bench", edf_dir)

    assert proc.returncode == 2
    assert "/shared" in proc.stderr
    assert "mounts = [" in proc.stderr


def test_the_mounts_already_in_the_edf_are_replaced_not_inherited(tmp_path: pathlib.Path) -> None:
    """The registered EDFs mount whole filesystems, and inheriting that is how the agent came to see the benchmarks
    it is graded against."""
    edf_dir = tmp_path / "edf"
    write_edf(edf_dir, "bench", 'mounts = [\n    "/scratch:/scratch",\n    "/scratchfs:/scratchfs",\n]\n')

    judge, shared_dir = run_derived_edf(tmp_path, "bench", edf_dir, role="judge")
    agent, _ = run_derived_edf(tmp_path, "bench", edf_dir, role="agent")

    assert judge.returncode == 0, judge.stderr + agent.stderr
    assert agent.returncode == 0, judge.stderr + agent.stderr
    for proc in (judge, agent):
        mounts = tomllib.loads(pathlib.Path(proc.stdout).read_text())["mounts"]
        assert f"{shared_dir}:/shared" == mounts[0], "the shared folder leads every role's block"
        assert "/scratch:/scratch" not in mounts
        assert "/scratchfs:/scratchfs" not in mounts

    judge_mounts = tomllib.loads(pathlib.Path(judge.stdout).read_text())["mounts"]
    agent_mounts = tomllib.loads(pathlib.Path(agent.stdout).read_text())["mounts"]
    assert f"{tmp_path}/run/{GENERATED_MOUNT}" in judge_mounts
    assert AGENT_MOUNT not in judge_mounts
    assert AGENT_MOUNT in agent_mounts
    assert not [m for m in agent_mounts if m.endswith(GENERATED_MOUNT)], "the cache is a judge mount"

    # The shared mount lands in a copy that is still valid TOML, and the registered EDF stays as it was.
    write_edf(edf_dir, "multi", MULTILINE_EDF)
    proc, shared_dir = run_derived_edf(tmp_path, "multi", edf_dir)
    assert proc.returncode == 0, proc.stderr
    derived = pathlib.Path(proc.stdout)
    assert derived == tmp_path / "run/edf/multi.judge.toml"
    parsed = tomllib.loads(derived.read_text())
    assert f"{shared_dir}:/shared" in parsed["mounts"]
    assert f"{tmp_path}/run/{GENERATED_MOUNT}" in parsed["mounts"]
    assert AGENT_MOUNT not in parsed["mounts"], "the judge is not an agent"
    assert parsed["image"] == "docker://example/hpcagent-bench:latest"
    assert parsed["env"] == {"FI_PROVIDER": "cxi"}
    assert (edf_dir / "multi.toml").read_text() == MULTILINE_EDF, "the registered EDF must not be rewritten"


@pytest.mark.parametrize(
    ("role", "gets_the_checkout"),
    [
        ("judge-node", True),
        ("extract-node", True),
        ("agent-node", False),
        ("vllm-node", False),
    ],
)
def test_every_role_that_runs_the_judge_image_mounts_the_checkout_where_its_install_looks(
    tmp_path: pathlib.Path, role: str, gets_the_checkout: bool
) -> None:
    """The judge image holds an editable install of hpcagent_bench at /opt/hpcagent-bench and none of its code: the
    judge and every helper step importing the package mount the checkout there."""
    edf_dir = tmp_path / "edf"
    write_edf(edf_dir, "bench", MULTILINE_EDF)
    proc, _ = run_derived_edf(tmp_path, "bench", edf_dir, role=role)
    assert proc.returncode == 0, proc.stderr
    mounts = tomllib.loads(pathlib.Path(proc.stdout).read_text())["mounts"]
    assert (f"{REPO_ROOT}:/opt/hpcagent-bench" in mounts) is gets_the_checkout, mounts
    if gets_the_checkout:
        assert f"{REPO_ROOT}:{REPO_ROOT}" in mounts, "the role's own mount of the repo stays"


def edf_checkout(
    tmp_path: pathlib.Path, edf: pathlib.Path, checkout: str, out: pathlib.Path, *flags: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            *(sys.executable, "-m", "hpcagent_bench.launch", "container", "edf-checkout"),
            *(str(edf), checkout, str(out), *flags),
        ],
        env={
            "PATH": "/usr/bin:/bin",
            "HPCAGENT_BENCH_REPO": str(tmp_path / "repo"),
            "HPCAGENT_BENCH_SECRETS_DIR": "/site/secrets",
            paths.EXPERIMENTS_ENV: "/site/catalog",
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_edf_with_checkout_points_the_package_mount_at_the_tree_under_test(tmp_path: pathlib.Path) -> None:
    registered = tmp_path / "judge.toml"
    registered.write_text(
        'image = "x"\nmounts = [\n    "/installed/checkout:/opt/hpcagent-bench",\n    "/data:/data",\n]\n'
    )
    out = tmp_path / "ci.toml"
    done = edf_checkout(tmp_path, registered, "/under/test", out)
    ranks = edf_checkout(tmp_path, registered, "/under/test", tmp_path / "rank.toml", "--rank")
    assert ranks.returncode == 0, ranks.stderr
    assert done.returncode == 0, done.stderr
    # The checkout also at its own path: a step runs its scripts there, and it may lie outside /data; the judge key's
    # file, which golden prep derives the seeds from; the launch hook over the image's, which installs the plugins.
    assert tomllib.loads(out.read_text())["mounts"] == [
        "/under/test:/opt/hpcagent-bench",
        "/under/test:/under/test",
        "/site/catalog:/site/catalog:ro",
        "/site/secrets:/run/secrets:ro",
        "/under/test/containers/images/lib/launch_venv.sh:/opt/launch/launch_venv.sh:ro",
        "/data:/data",
    ]
    # An MPI rank runs the submission unsealed: the judge's EDF, without the key.
    kept = [mount for mount in tomllib.loads(out.read_text())["mounts"] if "/run/secrets" not in mount]
    assert tomllib.loads((tmp_path / "rank.toml").read_text())["mounts"] == kept


def test_edf_with_checkout_refuses_an_edf_with_no_package_mount(tmp_path: pathlib.Path) -> None:
    registered = tmp_path / "old.toml"
    registered.write_text('mounts = [\n    "/data:/data",\n]\n')
    done = edf_checkout(tmp_path, registered, "/x", tmp_path / "out.toml")
    assert done.returncode == 2
    assert "mounts nothing at /opt/hpcagent-bench" in done.stderr
    assert not (tmp_path / "out.toml").exists()


def test_only_the_agent_container_is_read_only_and_it_gets_the_nodes_tmp(tmp_path: pathlib.Path) -> None:
    """A writable agent container is a fuse-overlayfs upper layer that one agent's copy-up freezes for every agent on
    the node (temperature3 671243, 675636), so the agent copy is read-only; the judge keeps its EDF's."""
    edf_dir = tmp_path / "edf"
    write_edf(
        edf_dir,
        "bench",
        MULTILINE_EDF.replace('workdir = "/workspace"\n', 'workdir = "/workspace"\nwritable = true\n'),
    )

    agent, _ = run_derived_edf(tmp_path, "bench", edf_dir, role="agent-node")
    judge, _ = run_derived_edf(tmp_path, "bench", edf_dir, role="judge")

    assert agent.returncode == 0, agent.stderr
    assert judge.returncode == 0, judge.stderr
    agent_edf = tomllib.loads(pathlib.Path(agent.stdout).read_text())
    judge_edf = tomllib.loads(pathlib.Path(judge.stdout).read_text())
    assert agent_edf["writable"] is False
    assert "/tmp:/tmp" in agent_edf["mounts"]
    assert judge_edf["writable"] is True
    assert "/tmp:/tmp" not in judge_edf["mounts"]
    assert "/dev/shm:/opt/node-shm" in agent_edf["mounts"] and "/dev/shm:/opt/node-shm" in judge_edf["mounts"]


def plugin_launch(tmp_path: pathlib.Path, dirs: str, **env: str) -> container.Launch:
    """A launch whose checkout ships no plugin and whose user plugins are ``dirs``."""
    base = {"HPCAGENT_BENCH_REPO": str(tmp_path / "bench"), "HPCAGENT_BENCH_USER_PLUGIN_DIRS": dirs}
    return container.Launch(runtime="ce", env=base | env)


def test_a_plugin_with_an_install_root_binds_that_root_and_names_itself_inside_it(tmp_path: pathlib.Path) -> None:
    """The judge's launch venv builds a plugin's package from its install root, so the root is what is bound; a
    plugin without one binds its own folder, as before."""
    repo, plain = tmp_path / "repo", tmp_path / "plain"
    (repo / "plugin" / "forge").mkdir(parents=True)
    (repo / "plugin" / "forge" / "plugin.yaml").write_text(
        'name: forge\ninstall: {root: "../..", command: ["{python}", "-V"]}\n'
    )
    plain.mkdir()
    (plain / "plugin.yaml").write_text("name: plain\n")
    tooled = tmp_path / "tooled" / "plugin" / "tooled"
    tooled.mkdir(parents=True)
    (tooled / "plugin.yaml").write_text(
        'name: tooled\ninstall: {root: "../..", command: ["{python}", "-V"], roles: [agent]}\n'
    )
    launch = plugin_launch(tmp_path, f"{repo / 'plugin' / 'forge'}:{plain}:{tooled}")

    assert container.plugin_binds(launch) == [
        f"{repo.resolve()}:/opt/hpcagent-bench-plugins/forge",
        f"{plain.resolve()}:/opt/hpcagent-bench-plugins/plain",
        f"{tooled.parents[1].resolve()}:/opt/hpcagent-bench-plugins/tooled",
    ]
    assert container.plugin_dirs(launch) == (
        "/opt/hpcagent-bench-plugins/forge/plugin/forge:/opt/hpcagent-bench-plugins/plain"
        ":/opt/hpcagent-bench-plugins/tooled/plugin/tooled"
    )
    # An agent gets of a judge-only plugin only what its side reads, at the path the plugin list names: never the
    # repository.
    assert container.agent_plugin_binds(launch) == [
        f"{(repo / 'plugin' / 'forge').resolve()}/plugin.yaml:/opt/hpcagent-bench-plugins/forge/plugin/forge/plugin.yaml",
        f"{plain.resolve()}/plugin.yaml:/opt/hpcagent-bench-plugins/plain/plugin.yaml",
        f"{tooled.parents[1].resolve()}:/opt/hpcagent-bench-plugins/tooled",
    ]


def test_an_agent_sees_a_judge_only_plugins_tools_pages_and_agent_paths_and_none_of_its_studies_or_routes(
    tmp_path: pathlib.Path,
) -> None:
    """Beverin smoke 807114: the agent container bound the whole tactics folder, and the model read its routes, its
    plugin.yaml and the other arms' studies/."""
    folder = tmp_path / "repo" / "plugin" / "forge"
    for sub in ("tools", "skills", "prompt", "routes", "studies/arm"):
        (folder / sub).mkdir(parents=True)
    (tmp_path / "repo" / "reference_solutions").mkdir()
    for name in ("__init__.py", "answers.py", "server.py", "tools/forge.py", "routes/forge.py", "studies/arm/a.toml"):
        (folder / name).write_text("")
    (folder / "plugin.yaml").write_text("name: forge\napi: 2\nagent_paths: [answers.py]\n")
    mount = "/opt/hpcagent-bench-plugins/forge"
    assert container.agent_plugin_binds(plugin_launch(tmp_path, str(folder))) == [
        f"{folder.resolve()}/{path}:{mount}/{path}"
        for path in ("plugin.yaml", "__init__.py", "tools", "skills", "prompt", "answers.py")
    ]


def test_an_agent_binds_each_plugins_view_once_from_the_launch_directory(tmp_path: pathlib.Path) -> None:
    """Beverin smoke 809783: a bind per agent-visible file took the agent EDF to 22 mounts and pyxis refused it. With
    AGENT_LAUNCH_DIR set, the view is copied there and bound once, holding the same paths and none of the judge's;
    a second launch of the same run reuses it."""
    folder = tmp_path / "repo" / "plugin" / "forge"
    for sub in ("tools", "routes"):
        (folder / sub).mkdir(parents=True)
    for name in ("answers.py", "tools/forge.py", "routes/forge.py"):
        (folder / name).write_text("x")
    (folder / "plugin.yaml").write_text("name: forge\napi: 2\nagent_paths: [answers.py]\n")
    launch = tmp_path / "launch"
    seam = plugin_launch(tmp_path, str(folder), AGENT_LAUNCH_DIR=str(launch))
    bound = container.agent_plugin_binds(seam) + container.agent_plugin_binds(seam)

    view = launch / "plugin-views" / "forge"
    assert bound == [f"{view}:/opt/hpcagent-bench-plugins/forge"] * 2
    assert sorted(str(p.relative_to(view)) for p in view.rglob("*")) == [
        "answers.py",
        "plugin.yaml",
        "tools",
        "tools/forge.py",
    ]
    assert [p.name for p in (launch / "plugin-views").iterdir()] == ["forge"]


def test_an_agent_paths_entry_the_plugin_folder_lacks_stops_the_agent_binds(tmp_path: pathlib.Path) -> None:
    """A misspelled agent_paths entry would leave the agent without a module its tools import: refused by name."""
    (tmp_path / "plugin.yaml").write_text("name: forge\nagent_paths: [answer.py]\n")
    with pytest.raises(container.ContainerError, match="answer.py"):
        container.agent_plugin_binds(plugin_launch(tmp_path, str(tmp_path)))


def test_parallel_callers_in_one_process_write_separate_temporaries(tmp_path: pathlib.Path) -> None:
    """Deferred grading wraps one judge-container step per node in parallel; callers sharing a temporary would cut
    each other's EDF."""
    edf_dir = tmp_path / "edf"
    write_edf(edf_dir, "bench", MULTILINE_EDF)
    launch = container.Launch(runtime="ce", env=launch_env(tmp_path, edf_dir))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        written = list(pool.map(lambda attempt: container.derived_edf(launch, "bench", "judge"), range(40)))
    parsed = tomllib.loads(written[0].read_text())
    assert f"{tmp_path / 'run' / 'shared'}:/shared" in parsed["mounts"]
    assert [path.name for path in written[0].parent.iterdir()] == ["bench.judge.toml"]
