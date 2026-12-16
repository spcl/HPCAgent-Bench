# syntax=docker/dockerfile:1
# vLLM inference on NVIDIA GH200 (aarch64 Grace+H100, CSCS Daint), serving all experiment models.
# Thin wrapper over digest-pinned official vLLM v0.28.0 CUDA 12.9; no AMD extras or tuned MoE configs.
# Build context is the repository root: containers/images/build.sh vllm-cuda. No fabric library ships.
ARG BASE_IMAGE=docker.io/vllm/vllm-openai:v0.28.0-aarch64-cu129@sha256:60fa2715937e604931086a790fff2978c09995eff93439261ba09a79f02e9e68
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
# The registry reference, not a base-image cache dir: path (build_common.sh ce_cache_base_image).
ARG BASE_IMAGE_REF="${BASE_IMAGE}"
ARG IMAGE_VERSION=dev
# The release and CUDA series the base digest is. Asserted below, so a BASE_IMAGE override to another
# release or CUDA major has to say so rather than silently serving on a different engine or runtime.
ARG VLLM_VERSION=0.28.0
ARG TORCH_CUDA=12.9
LABEL org.opencontainers.image.title="hpcagent-bench-vllm-cuda" \
      org.opencontainers.image.description="HPCAgent-Bench vLLM ${VLLM_VERSION} inference for GH200 (qwen38, kimi, oss120b)" \
      org.opencontainers.image.source="https://github.com/spcl/HPCAgent-Bench" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.version="${IMAGE_VERSION}" \
      org.opencontainers.image.base.name="${BASE_IMAGE_REF}"

# What can be checked WITHOUT a GPU. The device half (NCCL over CXI, a real serve) is the smoke in
# a two-node serving run; build_and_verify.sbatch runs verify_image.py --profile vllm-cuda inside the image.
RUN python3 - <<'PY'
import importlib
import importlib.metadata as md
import importlib.util
import os
import pathlib

import torch
import vllm

want = os.environ["VLLM_VERSION"]
assert vllm.__version__.split("+")[0] == want, f"vllm {vllm.__version__}, image declares {want}"
assert (torch.version.cuda or "").startswith(os.environ["TORCH_CUDA"]), f"torch CUDA {torch.version.cuda}"
# The arch list torch was compiled with, not the env var: get_arch_list() returns [] without a GPU, the raw flags do not.
archs = torch._C._cuda_getArchFlags().split()
assert any(a.startswith("sm_90") for a in archs), f"torch was not built for sm_90 (GH200): {archs}"
for mod in ("triton", "huggingface_hub", "vllm.entrypoints.anthropic.api_router"):
    importlib.import_module(mod)
# The compiled ops load libcuda.so.1, which only the CE hook provides at run time: located, not loaded.
for ext in ("vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch"):
    assert importlib.util.find_spec(ext) is not None, f"{ext} missing from the vllm build"

# Every parser a serving config in this repo names, resolved the way `vllm serve` resolves it.
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager

for name in ("qwen3_coder", "kimi_k2", "openai"):
    ToolParserManager.get_tool_parser(name)
for name in ("qwen3", "kimi_k2", "openai_gptoss"):
    ReasoningParserManager.get_reasoning_parser(name)

# The images ship no fabric library of their own (IMAGE_REQUIREMENTS.md): one in the image would
# shadow what the CE hooks inject.
shipped = [str(p) for root in ("/usr/lib", "/usr/local/lib", "/opt") for p in pathlib.Path(root).rglob("libnccl-net*.so*")]
assert not shipped, f"the image ships an NCCL net plugin: {shipped}"

pathlib.Path("/usr/local/share").mkdir(parents=True, exist_ok=True)
pathlib.Path("/usr/local/share/image-provenance").write_text(
    f"vllm {vllm.__version__}\ntorch {torch.__version__} cuda {torch.version.cuda}\n"
    f"nccl {'.'.join(map(str, torch.cuda.nccl.version()))}\ntriton {md.version('triton')}\n"
)
print(pathlib.Path("/usr/local/share/image-provenance").read_text())
PY

WORKDIR /workspace
