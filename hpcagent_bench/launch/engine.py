# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The inference step planned on the host: each rank's vLLM or SGLang argv and environment, as a
:class:`~hpcagent_bench.launch.plan_schema.StepPlan`.

Every setting is an ``inference.*`` key of the run file. ``inference.engine_env`` reaches the engine process alone, set
at its exec: the CSCS netstack hook writes its own NCCL defaults into the container after the step environment, so a
value set any earlier is lost (docs/serving/known-issues.md #5). Three of its names steer the command line as well:
``SGLANG_PP_SIZE``, ``SGLANG_PYTORCH_HIP_ALLOC_CONF`` and ``VLLM_ASYNC_SCHEDULING``.
"""

import dataclasses
import pathlib
import re
from collections.abc import Mapping

from hpcagent_bench.config_schema import Inference, Settings
from hpcagent_bench.launch import plan_schema

__all__ = ["EngineError", "Placement", "Serving", "engine_env", "placement", "sglang_argv", "step_plan", "vllm_argv"]

#: The cache directories of one serving image: env name -> category below JIT_CACHE_ROOT. HOME is among them because
#: some libraries expand ``~`` despite their own knob (aiter template ops, Triton).
CACHE_CATEGORIES = {
    "HOME": ".home",
    "XDG_CACHE_HOME": ".xdg",
    "VLLM_CACHE_ROOT": ".vllm",
    "TRITON_CACHE_DIR": ".triton",
    "TORCHINDUCTOR_CACHE_DIR": ".inductor",
    "TORCH_EXTENSIONS_DIR": ".torch-ext",
}
#: The caches engines compile into while they serve.
JIT_NAMES = ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "VLLM_CACHE_ROOT")
WILDCARD = "0.0.0.0"  # noqa: S104  # the roles of one job reach an open server by its node's name


class EngineError(ValueError):
    """The serving settings describe no server."""


@dataclasses.dataclass(frozen=True, slots=True)
class Serving:
    """What the launcher computed for the step: where it runs and where its files go."""

    #: The engine's image (an EDF name, an image reference or a file): its compiled kernels are cached per image.
    image: str
    #: In rank order. The nodes of one pipeline are consecutive.
    nodes: tuple[str, ...]
    gpus_per_node: int
    run_dir: pathlib.Path
    run_id: str
    hf_home: pathlib.Path
    jit_cache_root: pathlib.Path
    repo: pathlib.Path
    #: SGLang's ``--config`` holding the key of a keyed endpoint, never the key in an argv. None serves without one.
    auth_config: pathlib.Path | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class Placement:
    """One rank's place in its server: ``node_rank`` of the ``size`` nodes whose first is ``master``."""

    node_rank: int
    size: int
    master: str


def text(value: float) -> str:
    """A number as an engine reads it: a whole one without its ``.0``."""
    return str(int(value)) if value == int(value) else str(value)


def placement(settings: Inference, nodes: tuple[str, ...], rank: int) -> Placement:
    """``replicas``: a server per node. ``pp``: ``inference.replicas`` pipelines over equal runs of nodes."""
    servers = len(nodes) if settings.mode == "replicas" else settings.replicas
    if len(nodes) % servers:
        raise EngineError(f"inference.replicas={settings.replicas} does not divide {len(nodes)} inference nodes")
    size = len(nodes) // servers
    first = rank - rank % size
    return Placement(rank - first, size, nodes[first])


def sglang_argv(settings: Inference, serving: Serving, place: Placement) -> list[str]:
    """``python -m sglang.launch_server ...``. A pipeline has ``SGLANG_PP_SIZE`` stages (default one per node), each
    tensor-parallel over the GPUs of its nodes. Every rank runs the server command, only rank 0 binds the port."""
    stages = int(settings.engine_env.get("SGLANG_PP_SIZE", place.size)) if place.size > 1 else 1
    if stages < 1 or place.size % stages:
        raise EngineError(f"SGLANG_PP_SIZE={stages} does not divide the {place.size} nodes of a pipeline")
    keyed = [] if serving.auth_config is None else ["--config", str(serving.auth_config)]
    argv = [
        "-m",
        "sglang.launch_server",
        *keyed,
        "--model-path",
        plan_schema.MODEL_PATH,
        "--served-model-name",
        settings.served_model,
        "--tp-size",
        str(serving.gpus_per_node * place.size // stages),
        "--host",
        plan_schema.NODE_ADDRESS if keyed else WILDCARD,
        "--port",
        str(settings.port),
    ]
    # Named: SGLang's ROCm default is triton, and SGLANG_USE_AITER switches aiter ops, not the attention backend.
    # Empty omits the flag, for a checkpoint whose architecture selects a backend of its own.
    if settings.sglang.attention_backend:
        argv += ["--attention-backend", settings.sglang.attention_backend]
    if place.size > 1:
        argv += [
            "--pp-size",
            str(stages),
            "--nnodes",
            str(place.size),
            "--node-rank",
            str(place.node_rank),
            "--dist-init-addr",
            f"{place.master}:{settings.master_port}",
            # Every model-parallel subgroup gets it. Unset it is torch's 600 s, which a pp SEND watchdog hits.
            "--dist-timeout",
            text(settings.dist_timeout_s),
        ]
    return [*argv, *settings.extra_args.split()]


def vllm_argv(settings: Inference, serving: Serving, place: Placement) -> list[str]:
    """``python -m vllm.entrypoints.cli.main serve ...``. Every rank of a pipeline but the first is headless."""
    argv = [
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        plan_schema.MODEL_PATH,
        "--served-model-name",
        settings.served_model,
        "--tensor-parallel-size",
        str(serving.gpus_per_node),
    ]
    if place.size > 1:
        timeout = text(settings.dist_timeout_s)
        argv += [
            "--pipeline-parallel-size",
            str(place.size),
            "--distributed-executor-backend",
            "mp",
            "--nnodes",
            str(place.size),
            "--node-rank",
            str(place.node_rank),
            "--master-addr",
            place.master,
            "--master-port",
            str(settings.master_port),
            "--distributed-timeout-seconds",
            timeout,
            # The gloo group of the tensor-dict metadata has its own timeout, 1800 s by default.
            "--cpu-distributed-timeout-seconds",
            timeout,
        ]
        # Async scheduling (vLLM's default) is the only collective on the pp device group. The first decode then
        # bootstraps a 4-rank and a 2-rank communicator at once and their exchanges collide in RCCL.
        if settings.engine_env.get("VLLM_ASYNC_SCHEDULING", "0") != "1":
            argv.append("--no-async-scheduling")
    argv += ["--headless"] if place.node_rank > 0 else ["--host", WILDCARD, "--port", str(settings.port)]
    return [*argv, *settings.extra_args.split()]


def engine_env(settings: Inference, serving: Serving) -> dict[str, str]:
    """The names set at the engine's exec: the launcher's defaults, ``inference.engine_env`` over them, then what a
    typed key owns."""
    env = {"TOKENIZERS_PARALLELISM": "false", "NCCL_DEBUG": "INFO"}
    if settings.engine == "vllm":
        # On vLLM aiter JIT-builds on the first request, outliving the engine's RPC deadline.
        env["VLLM_ROCM_USE_AITER"] = "0"
    env |= settings.engine_env
    # Finite, so a wedged collective surfaces as a dead engine. vLLM's own 300 s kills a slow first decode.
    env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = text(settings.execute_model_timeout_s)
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = text(settings.engine_ready_timeout_s)
    env["NCCL_DEBUG_FILE"] = f"{serving.run_dir}/vllm/nccl.%h.%p.log"
    if settings.engine == "sglang":
        # The warmup request's read timeout: a cold aiter cache JIT-builds on that request.
        env["SGLANG_WARMUP_TIMEOUT"] = text(settings.sglang.warmup_timeout_s)
        if allocator := settings.engine_env.get("SGLANG_PYTORCH_HIP_ALLOC_CONF"):
            env["PYTORCH_HIP_ALLOC_CONF"] = allocator
    return env


def health_url(settings: Inference, serving: Serving, place: Placement) -> str:
    """What answers once ``place``'s engine serves. A headless rank has no server, and a keyed one no loopback bind."""
    local = place.node_rank == 0 and serving.auth_config is None
    return f"http://{'127.0.0.1' if local else place.master}:{settings.port}/health"


def cache_roots(root: pathlib.Path, image: str) -> Mapping[str, pathlib.Path]:
    """One root per category and serving image: the artefacts belong to one ROCm and aiter build. Never the home
    directory (inode quota) or the checkout."""
    return {name: pathlib.Path(f"{root}/{category}/{image}") for name, category in CACHE_CATEGORIES.items()}


def step_plan(settings: Settings, serving: Serving) -> plan_schema.StepPlan:
    """The plan of the whole inference step."""
    inference = settings.inference
    if not inference.model:
        raise EngineError("inference.model is empty: a setup that serves its own model names the checkpoint")
    if serving.auth_config is not None and inference.engine != "sglang":
        raise EngineError(f"a keyed endpoint needs inference.engine=sglang, got {inference.engine}")
    argv_of = {"sglang": sglang_argv, "vllm": vllm_argv}[inference.engine]
    env = engine_env(inference, serving)
    ranks = []
    for rank in range(len(serving.nodes)):
        place = placement(inference, serving.nodes, rank)
        ranks.append(
            plan_schema.RankCommand(
                rank=rank,
                argv=tuple(argv_of(inference, serving, place)),
                env=env,
                health_url=health_url(inference, serving, place),
            )
        )
    image = re.sub(r"[^A-Za-z0-9._-]", "-", pathlib.PurePath(serving.image).name)
    return plan_schema.StepPlan(
        role="inference",
        run_id=serving.run_id,
        ranks=tuple(ranks),
        monitor_dir=serving.run_dir / "monitor",
        monitor_interval_s=settings.cluster.monitor_interval_s,
        smi_timeout_s=settings.cluster.smi_timeout_s,
        log_dir=serving.run_dir / "vllm",
        hf_home=serving.hf_home,
        cache_roots=dict(cache_roots(serving.jit_cache_root, image)),
        aiter_root=serving.jit_cache_root / ".aiter",
        aiter_fallback=image,
        moe_configs=serving.repo / "containers" / "inference" / "moe-configs",
        model_repo=inference.model,
        model_revision=inference.model_revision,
        temperature=inference.temperature,
        jit_layer=plan_schema.JitLayer(names=JIT_NAMES, publish_interval_s=inference.jit_publish_interval_s)
        if inference.jit_local
        else None,
    )
