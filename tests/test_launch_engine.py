# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""launch/engine.py: each rank's vLLM or SGLang command line and environment, planned on the host."""

import copy
import pathlib

import pydantic
import pytest

from hpcagent_bench import config
from hpcagent_bench.cluster import env_spec
from hpcagent_bench.config_schema import Settings, yaml_defaults
from hpcagent_bench.launch import engine, plan_schema

NODES = ("n0", "n1", "n2", "n3")


def settings(**inference: object) -> Settings:
    """config.yaml with ``inference.<key>`` set (``sglang__x`` for ``inference.sglang.x``)."""
    tree = copy.deepcopy(yaml_defaults())
    for key, value in {"model": "org/model", **inference}.items():
        config.nest(tree, f"inference.{key.replace('__', '.')}", value)
    return Settings.model_validate(tree)


def serving(nodes: int = 1, auth_config: pathlib.Path | None = None) -> engine.Serving:
    root = pathlib.Path("/scratch")
    return engine.Serving(
        nodes=NODES[:nodes],
        gpus_per_node=4,
        run_dir=root / "run",
        run_id="77",
        hf_home=root / "hf",
        jit_cache_root=root / "jit",
        repo=root / "repo",
        auth_config=auth_config,
    )


def options(argv: tuple[str, ...]) -> dict[str, str]:
    """``--flag value`` pairs of a command line, "" for a flag alone."""
    found = {}
    for word, after in zip(argv, (*argv[1:], "--"), strict=True):
        if word.startswith("--"):
            found[word] = "" if after.startswith("--") else after
    return found


def ranks(nodes: int, **inference: object) -> list[dict[str, str]]:
    plan = engine.step_plan(settings(**inference), serving(nodes))
    assert [command.rank for command in plan.ranks] == list(range(nodes))
    return [options(command.argv) for command in plan.ranks]


@pytest.mark.parametrize("revision", ["main", "0123abc", "A" * 40])
def test_a_model_revision_is_a_full_commit(revision: str) -> None:
    """A branch moves, so a study that names one names no weights."""
    with pytest.raises(pydantic.ValidationError, match="no full 40-digit lowercase commit hash"):
        settings(model_revision=revision)


@pytest.mark.parametrize("source", ["service", "endpoint", "pool", "none"])
def test_a_revision_is_refused_where_no_engine_of_ours_loads_it(source: str) -> None:
    with pytest.raises(pydantic.ValidationError, match=f"inference.source={source} loads none"):
        settings(model_revision="a" * 40, source=source)


@pytest.mark.parametrize("name", ["sglang", "vllm"])
@pytest.mark.parametrize(("nodes", "mode"), [(1, "pp"), (2, "replicas")])
def test_a_server_of_one_node_joins_no_group(name: str, nodes: int, mode: str) -> None:
    """Every node of a replicas setup, and a one-node pp setup, is a server of its own on the served port."""
    for got in ranks(nodes, engine=name, mode=mode):
        assert (got["--host"], got["--port"]) == ("0.0.0.0", "8000")  # noqa: S104  # the bind asserted
        assert got["--tp-size" if name == "sglang" else "--tensor-parallel-size"] == "4"
        grouped = {"--nnodes", "--node-rank", "--pp-size", "--dist-timeout", "--headless", "--no-async-scheduling"}
        assert not grouped & set(got)


@pytest.mark.parametrize(("stages", "tensor_parallel"), [(None, "4"), ("2", "8"), ("1", "16")])
def test_an_sglang_pipeline_fills_its_stages_with_the_gpus_of_its_nodes(
    stages: str | None, tensor_parallel: str
) -> None:
    engine_env = {} if stages is None else {"SGLANG_PP_SIZE": stages}
    for rank, got in enumerate(ranks(4, engine="sglang", engine_env=engine_env, dist_timeout_s=1200)):
        assert (got["--pp-size"], got["--tp-size"]) == (stages or "4", tensor_parallel)
        assert (got["--nnodes"], got["--node-rank"]) == ("4", str(rank))
        assert got["--dist-init-addr"] == "n0:29500"
        assert got["--dist-timeout"] == "1200"


def test_stages_that_do_not_divide_the_nodes_are_refused() -> None:
    with pytest.raises(engine.EngineError, match="SGLANG_PP_SIZE=3"):
        ranks(4, engine="sglang", engine_env={"SGLANG_PP_SIZE": "3"})
    with pytest.raises(engine.EngineError, match=r"inference\.replicas=3"):
        ranks(4, engine="vllm", replicas=3)


def test_a_vllm_pipeline_has_one_http_rank_and_no_async_scheduling() -> None:
    """Async scheduling is the only collective on the pp group and collides with the first decode's P2P bootstrap. The
    gloo metadata group has a timeout of its own."""
    first, *rest = ranks(2, engine="vllm", dist_timeout_s=900)
    assert (first["--host"], first["--port"]) == ("0.0.0.0", "8000")  # noqa: S104  # the bind asserted
    assert "--headless" not in first
    assert all("--headless" in got and "--port" not in got for got in rest)
    for got in (first, *rest):
        assert "--no-async-scheduling" in got
        assert (got["--distributed-timeout-seconds"], got["--cpu-distributed-timeout-seconds"]) == ("900", "900")
    assert "--no-async-scheduling" not in ranks(2, engine="vllm", engine_env={"VLLM_ASYNC_SCHEDULING": "1"})[0]


def test_side_by_side_pipelines_each_start_from_their_own_first_node() -> None:
    plan = engine.step_plan(settings(engine="vllm", replicas=2), serving(4))
    got = [options(command.argv) for command in plan.ranks]
    assert [(x["--master-addr"], x["--node-rank"]) for x in got] == [("n0", "0"), ("n0", "1"), ("n2", "0"), ("n2", "1")]
    # A headless rank serves no HTTP: its JIT layer is published once its pipeline's first rank answers.
    assert [command.health_url for command in plan.ranks] == [
        "http://127.0.0.1:8000/health",
        "http://n0:8000/health",
        "http://127.0.0.1:8000/health",
        "http://n2:8000/health",
    ]


def test_an_empty_attention_backend_omits_the_flag_and_extra_args_come_last() -> None:
    argv = engine.step_plan(settings(engine="sglang", extra_args="--mem-fraction-static 0.3"), serving()).ranks[0].argv
    assert options(argv)["--attention-backend"] == "aiter"
    assert argv[-2:] == ("--mem-fraction-static", "0.3")
    assert "--attention-backend" not in ranks(1, engine="sglang", sglang__attention_backend="")[0]


def test_a_keyed_server_names_its_config_and_binds_the_nodes_own_address() -> None:
    """The key goes in by --config, never argv, and the bind is never the wildcard."""
    auth = pathlib.Path("/scratch/run/sglang-auth.yaml")
    command = engine.step_plan(settings(engine="sglang"), serving(auth_config=auth)).ranks[0]
    got = options(command.argv)
    assert (got["--config"], got["--host"]) == (str(auth), plan_schema.NODE_ADDRESS)
    assert command.health_url == "http://n0:8000/health", "a keyed server does not listen on loopback"
    with pytest.raises(engine.EngineError, match="keyed endpoint"):
        engine.step_plan(settings(engine="vllm"), serving(auth_config=auth))


@pytest.mark.parametrize("name", ["sglang", "vllm"])
def test_the_engine_env_reaches_the_engine_command_of_every_rank(name: str) -> None:
    """The container's netstack hook overwrites NCCL_NET_GDR_LEVEL after the step environment, so the setup's value has
    to be on the engine's own exec."""
    engine_env = {"NCCL_NET_GDR_LEVEL": "LOC", "NCCL_DEBUG": "WARN"}
    plan = engine.step_plan(settings(engine=name, engine_env=engine_env, execute_model_timeout_s=60), serving(2))
    for command in plan.ranks:
        assert engine_env.items() <= command.env.items()
        assert command.env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == "60"
        assert command.env["NCCL_DEBUG_FILE"] == "/scratch/run/vllm/nccl.%h.%p.log"
        assert ("SGLANG_WARMUP_TIMEOUT" in command.env) is (name == "sglang")
        assert command.env.get("VLLM_ROCM_USE_AITER") == ("0" if name == "vllm" else None)


def test_the_allocator_setting_reaches_the_sglang_server_alone() -> None:
    """An allocator setting in the judge would move graded torch timings."""
    engine_env = {"SGLANG_PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}
    plan = engine.step_plan(settings(engine="sglang", engine_env=engine_env), serving())
    assert plan.ranks[0].env["PYTORCH_HIP_ALLOC_CONF"] == "expandable_segments:True"


def test_the_pipeline_layer_turns_gpu_direct_rdma_off_by_name() -> None:
    """RCCL reads a number as an old-style path level: ``0`` left GPU-direct RDMA on, ``LOC`` turns it off."""
    assert env_spec.LAYERS["pp"].config["inference.engine_env"]["NCCL_NET_GDR_LEVEL"] == "LOC"


def test_the_caches_are_keyed_by_the_serving_image() -> None:
    tree = settings().model_dump()
    config.nest(tree, "images.edf.inference", "sglang-v10")
    plan = engine.step_plan(Settings.model_validate(tree), serving())
    assert plan.cache_roots["TRITON_CACHE_DIR"] == pathlib.Path("/scratch/jit/.triton/sglang-v10")
    assert plan.cache_roots["HOME"] == pathlib.Path("/scratch/jit/.home/sglang-v10")
    assert engine.step_plan(settings(jit_local=False), serving()).jit_layer is None


def test_a_setup_without_a_checkpoint_plans_no_engine() -> None:
    with pytest.raises(engine.EngineError, match=r"inference\.model is empty"):
        engine.step_plan(settings(model=""), serving())
