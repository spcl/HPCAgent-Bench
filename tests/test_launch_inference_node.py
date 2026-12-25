# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch/inference_node.py: what one engine node does under an image interpreter that has no hpcagent_bench."""

import ast
import itertools
import json
import os
import pathlib
import subprocess
import sys
import types

import pytest

from hpcagent_bench import paths
from hpcagent_bench.launch import engine, inference_node, plan_schema, stage
from tests.test_launch_engine import settings

LAUNCH = paths.ROOT / "hpcagent_bench" / "launch"
STAGE_PREFIX = inference_node.STAGE_PREFIX


def write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def tree(root: pathlib.Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


# what the engine image can run


@pytest.mark.parametrize("name", [*stage.ENGINE_FILES, stage.MONITOR_FILE])
def test_an_engine_file_needs_the_image_for_nothing_but_pydantic_and_the_hub_client(name: str) -> None:
    """The images carry their own Python, older than ours, and no hpcagent_bench. The one bench import is for the type
    checker alone."""
    module = ast.parse((LAUNCH / name).read_text(), feature_version=(3, 10))
    typing_only = [
        node for block in module.body if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
        for node in ast.walk(block)
    ]  # fmt: skip
    roots = set()
    for node in ast.walk(module):
        if node in typing_only:
            continue
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots.add(str(node.module).split(".")[0])
    assert roots - set(sys.stdlib_module_names) <= {"pydantic", "huggingface_hub"}


# the model snapshot


def write_shard(path: pathlib.Path, tensor_bytes: int, written: int) -> None:
    """A safetensors file declaring one float32 tensor of ``tensor_bytes`` bytes, of which ``written`` are on disk."""
    header = json.dumps({"w": {"dtype": "F32", "shape": [tensor_bytes // 4], "data_offsets": [0, tensor_bytes]}})
    path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + bytes(written))


@pytest.mark.parametrize(
    ("written", "short"), [(64, []), (32, ["model-00002.safetensors"])], ids=["whole", "truncated"]
)
def test_a_shard_counts_as_whole_only_when_its_size_covers_the_last_tensor(
    tmp_path: pathlib.Path, written: int, short: list[str]
) -> None:
    """Job 807005: SGLang read shards snapshot_download had returned and stopped on "file not fully covered"."""
    write_shard(tmp_path / "model-00001.safetensors", 64, 64)
    write_shard(tmp_path / "model-00002.safetensors", 64, written)
    assert inference_node.short_shards(tmp_path) == short


def test_a_shard_whose_header_is_cut_off_is_short(tmp_path: pathlib.Path) -> None:
    (tmp_path / "model-00001.safetensors").write_bytes((400).to_bytes(8, "little") + b'{"w": {"dtype"')
    assert inference_node.short_shards(tmp_path) == ["model-00001.safetensors"]


NAMED, NEWEST = "a" * 40, "b" * 40


class FakeHub:
    """A hub whose newest commit is :data:`NEWEST`, over a cache that has one folder per commit in ``root``."""

    def __init__(self, root: pathlib.Path, online: bool, shard_bytes: int = 64) -> None:
        self.root = root
        self.online = online
        #: How much of its 64-byte shard a download leaves on disk.
        self.shard_bytes = shard_bytes

    def snapshot_download(
        self, repo_id: str, revision: str | None = None, max_workers: int = 1, local_files_only: bool = False
    ) -> str:
        folder = self.root / (revision or NEWEST)
        if not local_files_only:
            if not self.online:
                raise ConnectionError("no route to the hub")
            folder.mkdir(exist_ok=True)
            write_shard(folder / "model.safetensors", 64, self.shard_bytes)
        if not folder.is_dir():
            raise FileNotFoundError("not cached")
        return str(folder)

    def hf_hub_download(
        self, repo_id: str, filename: str, revision: str | None = None, force_download: bool = False
    ) -> None:
        folder = self.root / (revision or NEWEST)
        folder.mkdir(exist_ok=True)
        write_shard(folder / filename, 64, 64)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        module = types.ModuleType("huggingface_hub")
        monkeypatch.setattr(module, "snapshot_download", self.snapshot_download, raising=False)
        monkeypatch.setattr(module, "hf_hub_download", self.hf_hub_download, raising=False)
        monkeypatch.setitem(sys.modules, "huggingface_hub", module)


@pytest.mark.parametrize("online", [True, False], ids=["online", "offline"])
@pytest.mark.parametrize(("revision", "commit"), [(NAMED, NAMED), ("", NEWEST)], ids=["named", "current"])
def test_the_commit_the_setup_names_is_the_one_served(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, online: bool, revision: str, commit: str
) -> None:
    for cached in (NAMED, NEWEST):
        (tmp_path / cached).mkdir()
    FakeHub(tmp_path, online).install(monkeypatch)
    assert inference_node.fetch_snapshot("org/model", revision) == tmp_path / commit


def test_a_named_commit_missing_offline_ends_the_step_though_another_is_cached(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / NEWEST).mkdir()
    FakeHub(tmp_path, online=False).install(monkeypatch)
    with pytest.raises(SystemExit, match=f"org/model@{NAMED}: no download .*no route.* not in the cache"):
        inference_node.fetch_snapshot("org/model", NAMED)


def test_another_commits_snapshot_is_never_served(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(tmp_path, online=True)
    newest = hub.snapshot_download("org/model")
    monkeypatch.setattr(hub, "snapshot_download", lambda **options: newest)
    hub.install(monkeypatch)
    with pytest.raises(SystemExit, match=f"org/model@{NAMED}: .*another commit's snapshot, {newest}"):
        inference_node.fetch_snapshot("org/model", NAMED)


def test_a_short_shard_is_fetched_again_at_the_named_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the hub's current commit the forced download would leave the named one short."""
    monkeypatch.setattr(inference_node, "SHARD_WAIT_S", 0.0)
    FakeHub(tmp_path, online=True, shard_bytes=32).install(monkeypatch)
    assert inference_node.short_shards(inference_node.fetch_snapshot("org/model", NAMED)) == []


def test_the_temperature_view_changes_the_generation_config_alone(tmp_path: pathlib.Path) -> None:
    snapshot, overlay = tmp_path / "snapshot", tmp_path / "overlay"
    write(snapshot / "config.json", "{}")
    write(snapshot / "generation_config.json", '{"top_p": 0.9, "temperature": 1.0}')
    write(overlay / "stale.json", "another run's")
    assert inference_node.temperature_overlay(snapshot, 0.2, overlay) == overlay
    assert sorted(path.name for path in overlay.iterdir()) == ["config.json", "generation_config.json"]
    assert (overlay / "config.json").resolve() == snapshot / "config.json"
    assert json.loads((overlay / "generation_config.json").read_text()) == {"top_p": 0.9, "temperature": 0.2}
    assert json.loads((snapshot / "generation_config.json").read_text())["temperature"] == 1.0


# devices and the bind address


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"ROCR_VISIBLE_DEVICES": "0,1"}, {"HIP_VISIBLE_DEVICES": "0,1"}),
        ({"ROCR_VISIBLE_DEVICES": "0,1", "HIP_VISIBLE_DEVICES": "3"}, {"HIP_VISIBLE_DEVICES": "3"}),
        ({}, {}),
    ],
)
def test_the_engine_sees_one_device_filter(before: dict[str, str], after: dict[str, str]) -> None:
    inference_node.translate_devices(before)
    assert before == after


@pytest.mark.parametrize("address", ["127.0.1.1", "0.0.0.0"])  # noqa: S104  # the refused bind
def test_a_keyed_server_refuses_an_address_its_clients_cannot_dial(
    monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    monkeypatch.setattr(inference_node.socket, "gethostbyname", lambda name: address)
    with pytest.raises(SystemExit, match="refusing to bind"):
        inference_node.node_address()


# the aiter cache


@pytest.mark.parametrize(("built_for", "seeded"), [("gfx942", True), ("gfx90a", False)])
def test_only_a_prebuild_for_this_gpu_seeds_the_shared_aiter_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, built_for: str, seeded: bool
) -> None:
    write(tmp_path / "image" / "mod" / "k.so", "prebuilt")
    write(tmp_path / "arch", built_for + "\n")
    monkeypatch.setattr(inference_node, "IMAGE_AITER", tmp_path / "image")
    monkeypatch.setattr(inference_node, "IMAGE_AITER_ARCH", tmp_path / "arch")
    monkeypatch.setattr(inference_node.importlib.metadata, "version", lambda name: "1.2")
    env = inference_node.aiter_cache(tmp_path / "aiter", "sglang", "gfx942")
    cache = tmp_path / "aiter" / "aiter-1.2-gfx942"
    assert env == {"AITER_JIT_DIR": str(cache), "AITER_ROOT_DIR": f"{cache}/root", "GPU_ARCHS": "gfx942"}
    assert (cache / "mod" / "k.so").exists() is seeded
    assert [path.name for path in cache.parent.iterdir()] == [cache.name], "a staging directory was left behind"


def test_a_failed_seed_keeps_the_images_own_prebuild(tmp_path: pathlib.Path) -> None:
    """An empty cache would make aiter rebuild every kernel on the first request."""
    (tmp_path / "aiter").write_text("not a directory")
    assert inference_node.aiter_cache(tmp_path / "aiter", "sglang", "gfx942") == {}


def test_a_lock_of_a_killed_job_is_broken_after_an_hour(tmp_path: pathlib.Path) -> None:
    cache = tmp_path / "sglang"
    for name in (".seeded", "mod/lock", "mod/lock.new"):
        write(cache / name, "")
    os.utime(cache / "mod" / "lock", (0, 0))
    inference_node.aiter_cache(tmp_path, "sglang", "")
    assert sorted(path.name for path in (cache / "mod").iterdir()) == ["lock.new"]


# the node-local JIT layer


@pytest.mark.parametrize(
    ("local_files", "shared_files", "expected"),
    [
        pytest.param(
            {"abc123/kernel.so": "binary", "abc123/__grp__kernel.json": "group"},
            {},
            {"abc123/kernel.so": "binary", "abc123/__grp__kernel.json": "group"},
            id="new-directory-published-whole",
        ),
        # Entries are content-addressed: an existing one is another engine's valid result, and rewriting it under a
        # concurrent reader is exactly what produced ESTALE.
        pytest.param(
            {"abc123/kernel.so": "mine"},
            {"abc123/kernel.so": "theirs"},
            {"abc123/kernel.so": "theirs"},
            id="existing-entry-never-overwritten",
        ),
        pytest.param(
            {"fxgraph/ab/new-graph": "new"},
            {"fxgraph/ab/old-graph": "old"},
            {"fxgraph/ab/new-graph": "new", "fxgraph/ab/old-graph": "old"},
            id="missing-files-inside-a-shared-directory-are-added",
        ),
        pytest.param({f"{STAGE_PREFIX}.nid1.42.x/kernel.so": "half"}, {}, {}, id="staging-entry-never-published"),
    ],
)
def test_publishing_adds_what_the_shared_cache_lacks(
    tmp_path: pathlib.Path, local_files: dict[str, str], shared_files: dict[str, str], expected: dict[str, str]
) -> None:
    local, shared = tmp_path / "local", tmp_path / "shared"
    shared.mkdir()
    for root, files in ((local, local_files), (shared, shared_files)):
        for name, text in files.items():
            write(root / name, text)
    inference_node.jit_publish(local, shared)
    assert tree(shared) == expected
    assert [p for p in shared.rglob("*") if p.name.startswith(STAGE_PREFIX)] == []


@pytest.mark.parametrize(
    ("shared_files", "local_files", "expected"),
    [
        pytest.param(
            {"abc123/kernel.so": "binary", f"{STAGE_PREFIX}.nid1.42.def456/kernel.so": "half"},
            {},
            {"abc123/kernel.so": "binary"},
            id="staging-entry-not-copied",
        ),
        pytest.param(
            {"abc123/kernel.so": "shared"},
            {"abc123/kernel.so": "local"},
            {"abc123/kernel.so": "local"},
            id="local-entry-never-replaced",
        ),
        pytest.param(None, {}, {}, id="missing-shared-cache-creates-an-empty-layer"),
    ],
)
def test_seeding_copies_the_shared_cache_but_not_a_killed_publishers_staging_entry(
    tmp_path: pathlib.Path,
    shared_files: dict[str, str] | None,
    local_files: dict[str, str],
    expected: dict[str, str],
) -> None:
    shared, local = tmp_path / "shared", tmp_path / "local"
    for name, text in (shared_files or {}).items():
        write(shared / name, text)
    for name, text in local_files.items():
        write(local / name, text)
    inference_node.jit_seed(shared, local)
    assert local.is_dir()
    assert tree(local) == expected


def test_seeding_removes_a_day_old_staging_entry_from_the_shared_cache(tmp_path: pathlib.Path) -> None:
    shared = tmp_path / "shared"
    for name in ("old", "new"):
        write(shared / f"{STAGE_PREFIX}.nid1.{name}" / "kernel.so", "half")
    os.utime(shared / f"{STAGE_PREFIX}.nid1.old", (0, 0))
    inference_node.jit_seed(shared, tmp_path / "local")
    assert [path.name for path in shared.iterdir()] == [f"{STAGE_PREFIX}.nid1.new"]


@pytest.mark.parametrize("alive", [True, False])
def test_a_vllm_entry_naming_another_jobs_artifact_is_dropped(tmp_path: pathlib.Path, alive: bool) -> None:
    """vLLM's compile cache records artifacts by absolute path. A dead one ends the engine with FileNotFoundError."""
    artifact = tmp_path / "artifact"
    if alive:
        artifact.write_text("compiled")
    write(tmp_path / "shared" / "hash" / "vllm_compile_cache.py", f"{{(0, 0): ('g', '{artifact}')}}")
    inference_node.jit_seed(tmp_path / "shared", tmp_path / "local")
    assert (tmp_path / "local" / "hash").exists() is alive


def test_a_copied_entry_keeps_its_mode_and_time(tmp_path: pathlib.Path) -> None:
    write(tmp_path / "local" / "k" / "a.so", "x")
    source = tmp_path / "local" / "k" / "a.so"
    source.chmod(0o755)
    os.utime(source, (1000, 1000))
    inference_node.jit_publish(tmp_path / "local", tmp_path / "shared")
    status = (tmp_path / "shared" / "k" / "a.so").stat()
    assert (status.st_mode & 0o777, status.st_mtime) == (0o755, 1000)


def test_the_layer_is_published_only_once_the_engine_answers_and_again_each_interval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "local" / "k.so", "x")
    health = iter([False, False, True])
    monkeypatch.setattr(inference_node, "answers", lambda url: next(health))
    slept: list[tuple[float, bool]] = []

    class StepEnded(Exception):
        """Stands for the step's end."""

    def sleep(seconds: float) -> None:
        slept.append((seconds, (tmp_path / "shared" / "k.so").exists()))
        if len(slept) == 4:
            raise StepEnded

    monkeypatch.setattr(inference_node.time, "sleep", sleep)
    with pytest.raises(StepEnded):
        inference_node.publish_loop("http://x", [(tmp_path / "local", tmp_path / "shared")], 60.0)
    poll = inference_node.HEALTH_POLL_S
    assert slept == [(poll, False), (poll, False), (60.0, True), (60.0, True)]


# the whole entry, as the step runs it

HUB = """
import os, pathlib
from . import constants
def snapshot_download(repo_id, **options):
    path = pathlib.Path(constants.HF_HUB_CACHE) / (options["revision"] or "snapshot")
    path.mkdir(parents=True, exist_ok=True)
    return str(path)
def hf_hub_download(**options):
    raise AssertionError("no shard is short")
"""
ENGINE = """
import json, os, sys
with open(os.environ["ENGINE_SAW"], "w") as out:
    json.dump({"argv": sys.orig_argv[1:], "env": dict(os.environ)}, out)
"""


def run_node(tmp_path: pathlib.Path, plan: plan_schema.StepPlan, rank: int, **env: str) -> dict[str, object]:
    """The staged files run by path in a directory of their own, beside a stub hub client and engine, which a Python
    started there imports first. What the engine was started with."""
    folder = tmp_path / "plan"
    stage.stage_files(folder, *stage.ENGINE_FILES)
    write(folder / stage.MONITOR_FILE, "")  # the sampler would outlive the test
    (folder / "inference.json").write_text(plan.model_dump_json())
    write(folder / "huggingface_hub" / "__init__.py", HUB)
    write(folder / "huggingface_hub" / "constants.py", 'import os\nHF_HUB_CACHE = os.environ["HF_HOME"] + "/hub"\n')
    write(folder / "vllm" / "entrypoints" / "cli" / "main.py", ENGINE)
    (tmp_path / "tmp").mkdir()
    done = subprocess.run(
        [sys.executable, str(folder / "inference_node.py"), str(folder / "inference.json")],
        env={
            "PATH": "/usr/bin:/bin",
            "TMPDIR": str(tmp_path / "tmp"),
            "SLURM_PROCID": str(rank),
            "SLURM_JOB_ID": "77",
            "SLURM_STEP_ID": "1",
            "ENGINE_SAW": str(tmp_path / "saw.json"),
            **env,
        },
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    saw = json.loads((tmp_path / "saw.json").read_text())
    assert isinstance(saw, dict)
    return saw


def plan_in(tmp_path: pathlib.Path, nodes: tuple[str, ...], **inference: object) -> plan_schema.StepPlan:
    serving = engine.Serving(
        image="engine-mi300",
        nodes=nodes,
        gpus_per_node=4,
        run_dir=tmp_path / "run",
        run_id="run9",
        hf_home=tmp_path / "hf",
        jit_cache_root=tmp_path / "jit",
        repo=tmp_path / "no-checkout",
    )
    return engine.step_plan(settings(engine="vllm", **inference), serving)


def test_the_node_becomes_the_engine_with_its_resolved_model_and_private_env(tmp_path: pathlib.Path) -> None:
    plan = plan_in(tmp_path, ("n0",), jit_local=False, engine_env={"NCCL_NET_GDR_LEVEL": "LOC"})
    saw = run_node(tmp_path, plan, 0, VLLM_PORT="8000", VLLM_API_KEY="EMPTY", NCCL_NET_GDR_LEVEL="PHB")
    argv, env = saw["argv"], saw["env"]
    assert isinstance(argv, list)
    assert isinstance(env, dict)
    assert argv[:4] == ["-m", "vllm.entrypoints.cli.main", "serve", str(tmp_path / "hf" / "hub" / "snapshot")]
    assert env["NCCL_NET_GDR_LEVEL"] == "LOC", "the container's own value won over the setup's"
    # VLLM_PORT is the base of vLLM's internal ports, and EMPTY would be required as a literal key.
    assert not {"VLLM_PORT", "VLLM_API_KEY"} & set(env)
    assert env["TRITON_CACHE_DIR"] == str(tmp_path / "jit" / ".triton" / "engine-mi300")
    assert env["OMP_THREAD_LIMIT"] == str(len(os.sched_getaffinity(0)))
    assert pathlib.Path(env["HOME"]).is_dir()


def test_the_engine_is_started_on_the_named_commit(tmp_path: pathlib.Path) -> None:
    argv = run_node(tmp_path, plan_in(tmp_path, ("n0",), jit_local=False, model_revision=NAMED), 0)["argv"]
    assert isinstance(argv, list)
    assert argv[3] == str(tmp_path / "hf" / "hub" / NAMED)
    assert (tmp_path / "hf" / "hub" / f".hb-ready-org--model@{NAMED}-77.1").read_text() == argv[3]


def test_a_real_key_stays_with_the_engine(tmp_path: pathlib.Path) -> None:
    saw = run_node(tmp_path, plan_in(tmp_path, ("n0",), jit_local=False), 0, VLLM_API_KEY="k")
    env = saw["env"]
    assert isinstance(env, dict)
    assert env["VLLM_API_KEY"] == "k"


def test_a_later_rank_waits_for_rank_0s_snapshot(tmp_path: pathlib.Path) -> None:
    """Concurrent downloads into the shared cache let a node load a shard another was still writing."""
    plan = plan_in(tmp_path, ("n0", "n1"), jit_local=False)
    marked = tmp_path / "from-rank-0"
    marked.mkdir()
    write(tmp_path / "hf" / "hub" / ".hb-ready-org--model-77.1", str(marked))
    argv = run_node(tmp_path, plan, 1)["argv"]
    assert isinstance(argv, list)
    assert argv[3] == str(marked)


def test_every_run_and_rank_compiles_into_a_layer_of_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    plan = plan_in(tmp_path, ("n0", "n1"))
    other = plan.model_copy(update={"run_id": "run10"})
    layers = [inference_node.layer_dirs(*case) for case in itertools.product((plan, other), (0, 1))]
    for name in engine.JIT_NAMES:
        assert len({layer[name] for layer in layers}) == 4
        assert all(layer[name].is_relative_to(tmp_path) for layer in layers)
