# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The GPU that device code is sized for: the visible one, else the configured one, and the same number in the key a
form is cached under."""

import pathlib
from collections.abc import Iterator

import pytest

from hpcagent_bench import config, gpu_limits
from hpcagent_bench.cpf import cache as cpf_cache
from hpcagent_bench.cpf import canonical
from hpcagent_bench.cpf.cache import Target
from hpcagent_bench.frameworks import dace_emit


@pytest.fixture(name="no_gpu")
def no_gpu_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A host on which no GPU of either vendor is visible."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    gpu_limits.visible.cache_clear()
    yield
    gpu_limits.visible.cache_clear()


# Reproducer: on a host without a GPU (CI) DaCe refused this kernel, "No GPU is visible to size grids ... by"
@pytest.mark.usefixtures("no_gpu")
@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_kernel_that_dace_sizes_by_the_gpu_is_generated_without_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    # The build command names the GPU's architecture, too.
    monkeypatch.setenv("HPCAGENT_BENCH_GFX", "gfx942")
    monkeypatch.setenv("HPCAGENT_BENCH_SM", "sm_90")
    written = dace_emit.emit_kernel_sources("cond_reduce_sum", tmp_path, target=target, pipeline="canon_gpu")
    assert written and all(path.stat().st_size for path in written)


@pytest.mark.usefixtures("no_gpu")
def test_the_configured_gpu_stands_in_for_a_missing_one_per_vendor() -> None:
    with config.overridden("build.gpu_multiprocessors.cuda", 82):
        assert gpu_limits.resolve("cuda") == (82, 2048, 32)
    # HIP derives its block limit from the widest block: the threads alone bound narrower ones
    assert gpu_limits.resolve("hip") == (228, 2048, 0)


def test_a_visible_gpu_wins_over_the_configured_one_and_dace_is_given_its_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dace.config import Config

    keys = ("device_multiprocessors", "device_threads_per_multiprocessor", "device_blocks_per_multiprocessor")
    before = [Config.get("compiler", "cuda", key) for key in keys]
    monkeypatch.setattr(gpu_limits, "visible", lambda backend: gpu_limits.GpuLimits(108, 2048, 32))
    with gpu_limits.pinned("cuda"):
        assert [Config.get("compiler", "cuda", key) for key in keys] == [108, 2048, 32]
    assert [Config.get("compiler", "cuda", key) for key in keys] == before


def test_a_form_made_for_one_gpu_is_not_found_for_another(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpf_cache, "device_dialect", lambda: "cuda")

    def key_on(multiprocessors: int, target: Target) -> str:
        monkeypatch.setattr(gpu_limits, "visible", lambda backend: gpu_limits.GpuLimits(multiprocessors, 2048, 32))
        return canonical.canonical_key("program", "commit", "fp64", target)

    assert key_on(108, Target.GPU) != key_on(132, Target.GPU)
    assert key_on(108, Target.CPU) == key_on(132, Target.CPU)
