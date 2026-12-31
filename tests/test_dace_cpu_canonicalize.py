# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dace_cpu ``canon`` flavor runs spcl/dace@extended's canonicalize pipeline, seen by a spy on ``canonicalize``
(dace-extended 1.2.0 leaves no SDFG property that only canonicalize sets)."""

import pathlib
import types
from typing import cast

import dace
import pytest

from hpcagent_bench import config
from hpcagent_bench.cpf import canonical as cpf_canonical
from hpcagent_bench.frameworks import Benchmark
from hpcagent_bench.frameworks.dace_framework import DaceFramework, pipeline_canonicalize, pipeline_normalize_auto_opt
from hpcagent_bench.spec import BenchSpec


@dace.program
def _scaled_sum(a: dace.float64[64], b: dace.float64[64], out: dace.float64[64]) -> None:
    out[:] = a * 2.0 + b


@pytest.fixture(name="base_sdfg")
def make_base_sdfg() -> dace.SDFG:
    """The unoptimized parse, the same shape ``build_sdfgs`` deepcopies each pipeline from."""
    return _scaled_sum.to_sdfg(simplify=False)


def canonicalize_spy(monkeypatch: pytest.MonkeyPatch) -> list[dace.SDFG]:
    """Record each SDFG the fork's ``canonicalize`` receives, then run it."""
    from dace.transformation.passes.canonicalize import pipeline as canon_pipeline

    calls: list[dace.SDFG] = []
    run = canon_pipeline.canonicalize

    def spy(sdfg: dace.SDFG, *args: object, **kwargs: object) -> dace.SDFG:
        calls.append(sdfg)
        return run(sdfg, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(canon_pipeline, "canonicalize", spy)
    return calls


def test_cpu_canonicalize_runs_the_fork_canonicalize_pipeline(
    base_sdfg: dace.SDFG, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = canonicalize_spy(monkeypatch)
    ctx = DaceFramework("dace_cpu_canon").build_context()
    assert ctx.device is dace.dtypes.DeviceType.CPU, "dace_cpu_canon did not resolve to the CPU device"

    pipeline_canonicalize(base_sdfg, ctx)

    assert calls == [base_sdfg], (
        "the CPU canon flavor did not go through canonicalize; it is being scored on auto_optimize under the same name"
    )


def test_the_normopt_column_normalizes_then_auto_optimizes_into_a_valid_sdfg(base_sdfg: dace.SDFG) -> None:
    ctx = DaceFramework("dace_cpu_normopt").build_context()
    pipeline_normalize_auto_opt(base_sdfg, ctx)
    base_sdfg.validate()


def test_the_canon_column_reads_the_canonical_sdfg_the_cpf_prerender_caches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``cpf.cache`` set, canon starts from the CPF cache's canonical SDFG: the first
    build publishes it, the second loads the same graph instead of canonicalizing again."""
    framework = DaceFramework("dace_cpu_canon")
    framework.set_datatype("float64")
    bench = cast("Benchmark", types.SimpleNamespace(spec=BenchSpec.load("jacobi_1d")))
    calls = canonicalize_spy(monkeypatch)
    produced = framework.cached_canonical(bench, tmp_path)
    assert len(calls) == 1, "the first build did not canonicalize"
    monkeypatch.setattr(cpf_canonical, "produce", lambda *args: pytest.fail("a cached entry was produced again"))
    loaded = framework.cached_canonical(bench, tmp_path)
    assert loaded.to_json() == produced.to_json()
    assert len(calls) == 1, "the second build canonicalized again"


def test_a_pinned_canon_column_reads_the_canonical_sdfg_rendered_at_the_pin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``cpf.dace_commit`` naming the dace a canonical SDFG was rendered at, an image with another
    dace times that SDFG; without the pin the lookup misses and canonicalizes again under the installed dace's key."""
    framework = DaceFramework("dace_cpu_canon")
    framework.set_datatype("float64")
    bench = cast("Benchmark", types.SimpleNamespace(spec=BenchSpec.load("jacobi_1d")))
    candidate = cpf_canonical.dace_commit()
    rendered = framework.cached_canonical(bench, tmp_path)
    monkeypatch.setattr(cpf_canonical, "dace_commit", lambda: "0" * 40)
    config.set_override("cpf.dace_commit", candidate)
    monkeypatch.setattr(cpf_canonical, "produce", lambda *args: pytest.fail("the pinned entry was not found"))
    assert framework.cached_canonical(bench, tmp_path).to_json() == rendered.to_json()

    produced: list[str] = []
    monkeypatch.setattr(cpf_canonical, "produce", lambda spec, impl, key, *rest: produced.append(key))
    config.set_override("cpf.dace_commit", "1" * 40)
    with pytest.raises(RuntimeError, match="never be served"):
        framework.cached_canonical(bench, tmp_path)
    assert not produced, "a pin with no entry was rendered under the imported dace"
    config.clear_override("cpf.dace_commit")
    with pytest.raises(RuntimeError, match="was not published"):
        framework.cached_canonical(bench, tmp_path)
    assert len(produced) == 1, "an unpinned lookup on another dace found the candidate's entry"


def test_the_canon_column_drops_a_returned_copy_of_an_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    """vector_stencil_4d_vc returns its ``out_grid`` argument: as in the native bridge, the timed canon column must
    not pay for copying it into ``__return``."""
    config.clear_override("cpf.cache")
    framework = DaceFramework("dace_cpu_canon")
    framework.set_datatype("float64")
    bench = Benchmark("vector_stencil_4d_vc")
    program = framework.import_kernel(bench)
    parsed = program.to_sdfg(simplify=True).arrays
    assert any(name.startswith("__return") for name in parsed), "the parse returns no copy; the test is vacuous"

    sdfgs = framework.build_sdfgs(program, framework.build_context(), bench)

    assert len(sdfgs) == 1, "the canon pipeline failed"
    assert not [name for sdfg in sdfgs.values() for name in sdfg.arrays if name.startswith("__return")]


def test_the_canon_column_parses_its_kernel_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A base SDFG was parsed first and never read: warpx_field_gather paid about 300 s of its 1200 s limit for it."""
    config.clear_override("cpf.cache")
    framework = DaceFramework("dace_cpu_canon")
    framework.set_datatype("float64")
    bench = Benchmark("gemm")
    program = framework.import_kernel(bench)
    parses: list[bool] = []

    def parse(self: object, *, simplify: bool) -> dace.SDFG:
        parses.append(simplify)
        return dace.SDFG("parsed")

    def cached_base(*args: object) -> dace.SDFG:
        parses.append(False)
        return dace.SDFG("base")

    monkeypatch.setattr(type(program), "to_sdfg", parse)
    monkeypatch.setattr(DaceFramework, "build_with_cache", cached_base)
    framework.build_sdfgs(program, framework.build_context(), bench)
    assert parses == [True]


@dace.program
def scaled_grid(a: dace.float64[64, 64], out: dace.float64[64, 64]) -> None:
    out[:] = a * 2.0


def test_a_block_set_on_the_offloaded_program_is_the_block_its_kernel_launches_with() -> None:
    sdfg = scaled_grid.to_sdfg(simplify=False)
    offloaded: list[list[int] | None] = []

    def set_block(program: dace.SDFG) -> None:
        for node, state in program.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device:
                offloaded.append(node.map.gpu_block_size)
                node.map.gpu_block_size = [8, 8, 1]

    ctx = DaceFramework("dace_gpu_canon").build_context(offloaded=set_block)

    pipeline_canonicalize(sdfg, ctx)

    assert offloaded and all(block is not None for block in offloaded), "the hook ran before the block was chosen"
    kernels = [
        node.map
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    # The pipeline's own pick is [64, 1, 1]. dace-extended 1.2.0 tiles the kernel per thread (BlockTileKernels), a
    # step the block does not set.
    assert kernels and all(tuple(kernel.gpu_block_size) == (8, 8, 1) for kernel in kernels)
