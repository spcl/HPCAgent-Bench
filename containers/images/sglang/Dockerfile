# syntax=docker/dockerfile:1
# SGLang inference on AMD (MI300A gfx942 / MI250X gfx90a), one portable image; serves qwen38 and kimi.
# Ubuntu 24.04 (glibc 2.39) is required for the host Slingshot stack (glibc 2.38); base pinned by digest.
# ROCm 7.2.4/torch 2.10 differs from judge images (7.2.0/2.9.1); inference is a separate container.
# Build context is repository root: containers/images/build.sh sglang.
ARG BASE_IMAGE=docker.io/lmsysorg/sglang-rocm:v0.5.20-rocm724-mi30x-20260926\
@sha256:a964345c1089a9bbabc0894e6c4ebfddb6c80a695b6bb4c904f4c680db953c80

# No fabric software is built or shipped: CE netstack hooks supply libfabric/libcxi/RCCL plugin; gates enforce it.
FROM ${BASE_IMAGE} AS final
USER root

ARG BASE_IMAGE
# The registry reference, not whatever FROM resolved to: a cache hit rewrites BASE_IMAGE to a
# local dir: path, and that must not become the published base.name.
ARG BASE_IMAGE_REF="${BASE_IMAGE}"
LABEL org.opencontainers.image.title="hpcagent-bench-sglang" \
      org.opencontainers.image.description="SGLang inference for MI300A: ROCm 7.2.4, host-supplied fabric, pinned flydsl" \
      org.opencontainers.image.version="0.5.20" \
      org.opencontainers.image.source="https://github.com/spcl/HPCAgent-Bench" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.base.name="${BASE_IMAGE_REF}"

# Every arch in gpu_arch.env (no default); /opt/gpu-arch is a file because CE may drop image ENV.
ARG ROCM_ARCH
ARG ROCM_ARCH_CSV
RUN set -eu; \
    test -n "${ROCM_ARCH:-}" || { echo "ROCM_ARCH is unset: build with build.sh, which reads gpu_arch.env" >&2; exit 2; }; \
    test "${ROCM_ARCH_CSV}" = "$(echo "${ROCM_ARCH}" | tr ";" ",")" \
      || { echo "ROCM_ARCH_CSV '${ROCM_ARCH_CSV}' is not ROCM_ARCH '${ROCM_ARCH}' comma-separated" >&2; exit 2; }; \
    printf '%s\n' "${ROCM_ARCH}" > /opt/gpu-arch
ENV HCC_AMDGPU_TARGET=${ROCM_ARCH_CSV} \
    PYTORCH_ROCM_ARCH=${ROCM_ARCH} \
    GPU_ARCHS=${ROCM_ARCH} \
    GPU_ARCH_LIST=${ROCM_ARCH}
COPY containers/images/lib/device_arch_gate.sh /usr/local/bin/device_arch_gate.sh

# Pinned flydsl (wheel) and cupy (source; no ROCm wheel) in a small uv project synced into vendor /opt/venv.
COPY agent/harness/pins.env agent/harness/install_tools.sh /tmp/uv-install/
COPY containers/images/sglang/pyproject.toml containers/images/sglang/uv.lock /opt/sglang-extras/
RUN set -eux; \
    sh /tmp/uv-install/install_tools.sh /usr/local uv; \
    rm -rf /tmp/uv-install; \
    cd /opt/sglang-extras; \
    HCC_AMDGPU_TARGET="${ROCM_ARCH_CSV}" CUPY_NUM_BUILD_JOBS="$(nproc)" UV_PROJECT_ENVIRONMENT=/opt/venv \
      uv sync --frozen --inexact --no-cache --python /opt/venv/bin/python3 --no-install-package numpy \
      --no-binary-package cupy; \
    /opt/venv/bin/python3 -c 'import flydsl; print("flydsl", flydsl.__version__)'; \
    /opt/venv/bin/python3 -c "import cupy; print('cupy', cupy.__version__)"

# Gate: cupy's device code targets ROCM_ARCH and nothing else (a build that autodetected another GPU).
RUN set -eux; \
    d="$(/opt/venv/bin/python3 -P -c 'import importlib.util as u; print(u.find_spec("cupy").submodule_search_locations[0])')"; \
    /usr/local/bin/device_arch_gate.sh --exact "${ROCM_ARCH}" "${d}"

# Gate: both must resolve INSIDE the image, so no host prefix can supply them.
RUN /opt/venv/bin/python3 -c "import cupy, flydsl; \
    assert cupy.__file__.startswith('/opt/'), cupy.__file__; \
    assert flydsl.__file__.startswith('/opt/'), flydsl.__file__; \
    print('self-contained: cupy', cupy.__version__, '| flydsl', flydsl.__version__)"

# Rebuild sgl_kernel common_ops for every ROCM_ARCH (base is gfx942-only; gfx90a faults otherwise);
# setup_rocm.py takes one arch, so five asserted edits below teach it the ;-list.
RUN /opt/venv/bin/python3 <<'PY'
import pathlib
import sys

SETUP = pathlib.Path("/sgl-workspace/sglang/python/sglang/kernels/aot/setup_rocm.py")
EDITS = (
    ("if torch.cuda.is_available():\n", 'if "AMDGPU_TARGET" not in os.environ and torch.cuda.is_available():\n'),
    ('if amdgpu_target not in ["gfx942", "gfx950", "gfx1250"]:\n',
     'if not set(amdgpu_target.split(";")) <= {"gfx90a", "gfx942", "gfx950", "gfx1250"}:\n'),
    ('    f"--amdgpu-target={amdgpu_target}",\n', '    *[f"--offload-arch={a}" for a in amdgpu_target.split(";")],\n'),
    ('if amdgpu_target == "gfx942" else "-DHIP_FP8_TYPE_E4M3"',
     'if "gfx942" in amdgpu_target.split(";") else "-DHIP_FP8_TYPE_E4M3"'),
    ('48 * 1024 if amdgpu_target == "gfx942" else', '48 * 1024 if "gfx942" in amdgpu_target.split(";") else'),
)
text = SETUP.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        sys.exit(f"{SETUP}: expected one {old!r}, found {text.count(old)}; upstream changed, re-derive the edit")
    text = text.replace(old, new)
SETUP.write_text(text)
PY
RUN set -eux; \
    cd /sgl-workspace/sglang/python/sglang/kernels/aot; \
    rm -rf build; \
    AMDGPU_TARGET="${ROCM_ARCH}" MAX_JOBS="$(nproc)" /opt/venv/bin/python3 setup_rocm.py build_ext; \
    built="$(find build -name 'common_ops.*.so')"; \
    test "$(printf '%s\n' "${built}" | wc -l)" -eq 1; \
    pkg="$(/opt/venv/bin/python3 -P -c 'import importlib.util as u; print(u.find_spec("sgl_kernel").submodule_search_locations[0])')"; \
    installed="${pkg}/$(basename "${built}")"; \
    test -f "${installed}"; \
    cp -f "${built}" "${installed}"; \
    cmp "${built}" "${installed}"; \
    /usr/local/bin/device_arch_gate.sh --exact "${ROCM_ARCH}" "${installed}"

# No fabric library in controlled prefixes (RPATH would shadow the CE hook); /usr/lib libfabric is the hook mount.
RUN set -eux; \
    rm -f /opt/ofi-sdk/lib/libfabric.so*; \
    found="$(find /opt/ofi-sdk /opt/ofi /opt/aws-ofi-nccl \
                  \( -name 'libfabric.so*' -o -name 'libcxi.so*' -o -name 'librccl-net.so*' \) \
                  2>/dev/null || true)"; \
    [ -z "${found}" ] \
      || { echo "this image ships a fabric library in a prefix it controls:" >&2; \
           echo "${found}" >&2; \
           echo "RPATH would bind to it and shadow the host fabric library (a CE hook or a bind)" >&2; exit 1; }; \
    echo "no fabric library in /opt/ofi-sdk, /opt/ofi or /opt/aws-ofi-nccl -- the artifact supplies them"

# Baked tuned MoE configs: canonical /opt/moe-configs plus SGLang's vendor triton_3_7_0 lookup path
# (SGLANG_MOE_CONFIG_DIR would replace the vendor search root).
COPY containers/inference/moe-configs/ /opt/moe-configs/
RUN set -eux; \
    d=/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs; \
    test -d "${d}"; \
    mkdir -p "${d}/triton_3_7_0"; \
    cp /opt/moe-configs/E=*.json "${d}/triton_3_7_0/"; \
    ls "${d}/triton_3_7_0/"

# aiter JIT prebuild: import needs a GPU (/dev/kfd) and AITER_JIT_DIR stays inside the image; only the build
# GPU's arch is prebuilt (gfx90a JITs its own modules into the host cache).
ENV AITER_JIT_DIR=/opt/aiter-jit \
    AITER_ROOT_DIR=/opt/aiter-root
RUN mkdir -p /opt/aiter-jit /opt/aiter-root /tmp/aiter-home
# Call ops to build their modules: @compile_ops is lazy and imports alone produce only module_aiter_core.
RUN HOME=/tmp/aiter-home /opt/venv/bin/python3 <<'PY'
import os

import torch

os.environ["GPU_ARCHS"] = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
open("/opt/aiter-jit-arch", "w").write(os.environ["GPU_ARCHS"] + "\n")
import aiter

print("aiter core built at", aiter.__file__, flush=True)
# Each import is guarded because coverage varies by aiter build and a family this release does not
# carry must not abort the image build.
for name in ("aiter.ops.rmsnorm", "aiter.ops.norm", "aiter.ops.gemm_op_a8w8", "aiter.ops.moe_op",
             "aiter.ops.mha", "aiter.ops.attention", "aiter.ops.rope", "aiter.ops.quant",
             "aiter.ops.shuffle", "aiter.fused_moe"):
    try:
        __import__(name)
        print("imported (a build still needs a call):", name, flush=True)
    except Exception as exc:
        print(f"skip {name}: {type(exc).__name__}: {exc}", flush=True)

import pathlib

_dev = torch.device("cuda")
_jit = pathlib.Path(os.environ["AITER_JIT_DIR"])


def _prebuild(label, fn):
    # Report the module each call produced rather than gate on a name: the three images here
    # carry different aiter builds and the module names do not match across them.
    before = {p.name for p in _jit.rglob("*.so")}
    try:
        fn()
    except Exception as exc:
        print(f"skip {label}: {type(exc).__name__}: {exc}", flush=True)
        return
    print("prebuilt:", label, "->", sorted({p.name for p in _jit.rglob("*.so")} - before), flush=True)


def _rms_norm():
    # 2-D, bf16, hidden <= 8192 is the case that dispatches to the hand-tuned HIP
    # module_rmsnorm_quant; anything else takes the generic opus path and builds nothing.
    x = torch.randn(4, 7168, dtype=torch.bfloat16, device=_dev)
    w = torch.ones(7168, dtype=torch.bfloat16, device=_dev)
    aiter.rms_norm(x, w, 1e-6)


def _probs():
    return torch.softmax(torch.randn(4, 1024, dtype=torch.float32, device=_dev), dim=-1).contiguous()


def _top_k_top_p():
    import aiter.ops.sampling  # noqa: F401
    k = torch.full((4,), 50, dtype=torch.int32, device=_dev)
    p = torch.full((4,), 0.9, dtype=torch.float32, device=_dev)
    torch.ops.aiter.top_k_top_p_sampling_from_probs(_probs(), None, k, 0, p, 0.0, deterministic=True)


def _top_p():
    p = torch.full((4,), 0.9, dtype=torch.float32, device=_dev)
    torch.ops.aiter.top_p_sampling_from_probs(_probs(), None, p, 0.0, deterministic=True)


def _top_k_renorm():
    k = torch.full((4,), 50, dtype=torch.int32, device=_dev)
    torch.ops.aiter.top_k_renorm_probs(_probs(), k, 0)


# Signatures and deterministic=True come from the engine call site, so what is prebuilt is what
# gets asked for. Each is guarded: an op a release does not carry must degrade to a runtime build.
_prebuild("rms_norm", _rms_norm)
_prebuild("top_k_top_p_sampling_from_probs", _top_k_top_p)
_prebuild("top_p_sampling_from_probs", _top_p)
_prebuild("top_k_renorm_probs", _top_k_renorm)
# Serving-path kernels kimi JIT-builds; ship them to avoid cold-cache build inside the RPC deadline.
_bf16, _fp8 = torch.bfloat16, torch.float8_e4m3fnuz


def _layernorm2d():
    n = 7168
    x = torch.randn(4, n, dtype=_bf16, device=_dev)
    aiter.layernorm2d_fwd_with_add(torch.empty_like(x), x, x.clone(), torch.empty_like(x),
                                   torch.ones(n, dtype=_bf16, device=_dev),
                                   torch.zeros(n, dtype=_bf16, device=_dev), 1e-6)


def _dynamic_quant():
    x = torch.randn(4, 7168, dtype=_bf16, device=_dev)
    aiter.dynamic_per_tensor_quant(torch.empty(x.shape, dtype=_fp8, device=_dev), x,
                                   torch.ones(1, dtype=torch.float32, device=_dev))


def _silu_and_mul():
    x = torch.randn(4, 2 * 7168, dtype=_bf16, device=_dev)
    aiter.silu_and_mul(torch.empty(4, 7168, dtype=_bf16, device=_dev), x)


def _reshape_and_cache():
    k = torch.randn(4, 8, 128, dtype=_bf16, device=_dev)
    kc = torch.zeros(64, 8, 128, 16, dtype=_bf16, device=_dev)
    aiter.reshape_and_cache(k, k.clone(), kc, kc.clone(),
                            torch.arange(4, dtype=torch.int64, device=_dev), "auto")


def _moe_sum():
    # topk MUST be one of 2/4/5. Any other value takes a python-side torch.sum branch that never
    # reaches the kernel: it would build nothing while _prebuild reported success.
    x = torch.randn(8, 4, 7168, dtype=_bf16, device=_dev)
    aiter.moe_sum(x, torch.empty(8, 7168, dtype=_bf16, device=_dev))


def _greedy_sample():
    logits = torch.randn(4, 1024, dtype=torch.float32, device=_dev)
    aiter.greedy_sample(torch.empty(4, dtype=torch.int64, device=_dev), logits)


_prebuild("layernorm2d_fwd_with_add", _layernorm2d)
_prebuild("dynamic_per_tensor_quant", _dynamic_quant)
_prebuild("silu_and_mul", _silu_and_mul)
_prebuild("reshape_and_cache", _reshape_and_cache)
_prebuild("moe_sum", _moe_sum)
_prebuild("greedy_sample", _greedy_sample)
_prebuild("get_padded_m", lambda: aiter.get_padded_m(128, 7168, 7168, 1))
_prebuild("moe_sorting_opus_get_workspace_size",
          lambda: aiter.moe_sorting_opus_get_workspace_size(128, 256, 8))

_ops = {p.name for p in _jit.rglob("*.so")} - {"module_aiter_core.so"}
if not _ops:
    raise SystemExit("aiter prebuild produced no op module beyond module_aiter_core")
print("aiter op modules prebuilt:", sorted(_ops), flush=True)

PY
RUN set -eux; \
    find /opt/aiter-jit -name '*.so' | wc -l | xargs printf 'aiter prebuilt modules: %s\n'; \
    find /opt/aiter-root -mindepth 1 -maxdepth 2 | head -20; \
    test ! -e /tmp/aiter-home/.aiter; \
    rm -rf /tmp/aiter-home; \
    /usr/local/bin/device_arch_gate.sh --exact "$(cat /opt/aiter-jit-arch)" /opt/aiter-jit

# aiter's fused_qk_norm_rope kernel casts __half while PyTorch sets -D__HIP_NO_HALF_*; hipcc appends -U to undo it.
ENV HIPCC_COMPILE_FLAGS_APPEND="-U__HIP_NO_HALF_CONVERSIONS__ -U__HIP_NO_HALF_OPERATORS__"

# Serving ENV restated under the digest; no transport vars (netstack hook supplies fabric; global FI_PROVIDER breaks MPI).
# Setups must pass both --reasoning-parser and --tool-call-parser; --mem-fraction-static is node-wide on APU.
ENV HSA_ENABLE_IPC_MODE_LEGACY=1 \
    SAFETENSORS_FAST_GPU=1 \
    HIP_FORCE_DEV_KERNARG=1 \
    TOKENIZERS_PARALLELISM=false \
    LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 \
    PATH=/opt/venv/bin:/usr/local/bin:/opt/rocm/bin:/usr/sbin:/usr/bin:/sbin:/bin


RUN /opt/venv/bin/python3 <<'PY'
import json
import pathlib
import subprocess
import sys

import flydsl
import huggingface_hub
import sglang
import torch
import triton

print("torch", torch.__version__, "triton", triton.__version__, file=sys.stderr)
print("flydsl", flydsl.__version__, "hf_hub", huggingface_hub.__version__, file=sys.stderr)
assert torch.version.hip is not None, "not a ROCm torch"
sglang_paths = [str(p) for p in sglang.__path__]
print("sglang", sglang_paths, file=sys.stderr)
SGLANG_TREE = "/sgl-workspace/sglang"
assert any(p == SGLANG_TREE or p.startswith(SGLANG_TREE + "/") for p in sglang_paths), sglang_paths
subprocess.run([sys.executable, "-m", "sglang.launch_server", "--help"], check=True,
               stdout=subprocess.DEVNULL)

# The baked-in inputs, asserted rather than assumed: a COPY that silently landed nothing is how a
# tuned-MoE folder goes missing.
configs = sorted(pathlib.Path("/opt/moe-configs").glob("E=*.json"))
assert len(configs) >= 2, f"tuned MoE configs missing: {configs}"
for c in configs:
    json.loads(c.read_text())
vendor = pathlib.Path("/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils"
                      "/configs")
assert sorted(p.name for p in (vendor / "triton_3_7_0").glob("E=*.json")) == \
    sorted(c.name for c in configs), "tuned configs did not reach SGLang's lookup path"
assert (vendor / "triton_3_2_0").is_dir(), "the vendor config set was displaced"

# No fabric libraries here on purpose: the netstack artifact supplies libfabric, libcxi and the
# RCCL plugin at run time, matched to the kernel driver.
for stray in ("libfabric.so.1", "libcxi.so.1", "librccl-net.so"):
    assert not list(pathlib.Path("/opt").rglob(stray)), f"{stray} ships and would shadow the artifact"
PY

WORKDIR /workspace
