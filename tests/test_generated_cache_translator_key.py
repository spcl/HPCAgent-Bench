# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The generated-reference cache is keyed on the translator too: a translator edit misses, an unchanged one hits."""

import pathlib
from collections.abc import Iterator

import pytest

from hpcagent_bench import emit_bridge
from hpcagent_bench import framework_cache as fc
from hpcagent_bench.categories import Language
from hpcagent_bench.harness import agent
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.translators.numpyto_common import emit_io

KERNEL = "loop_level_reasoning/tsvc_2_s235/tsvc_2_s235"


@pytest.fixture
def translator_tree(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """A stand-in ``translators/`` tree that ``bench_tree_fingerprint`` hashes (no git checkout there) instead of the
    real one."""
    src = tmp_path / "pkg" / "translators" / "numpyto_c"
    src.mkdir(parents=True)
    (src / "emit.py").write_text("NAIVE_DFT = True\n")
    monkeypatch.setattr(fc, "__file__", str(tmp_path / "pkg" / "framework_cache.py"))
    fc.bench_tree_fingerprint.cache_clear()
    yield src / "emit.py"
    fc.bench_tree_fingerprint.cache_clear()


@pytest.fixture
def emits(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Count emits: each one writes a C reference stamped with the emit number."""
    calls: list[str] = []

    def fake_emit(
        spec: object, kernel_py: pathlib.Path, out_dir: pathlib.Path, *, target: str, abi: bool, scop: bool
    ) -> int:
        del spec, kernel_py, abi, scop  # the emit's inputs are the cache key's business, not this stand-in's
        calls.append(target)
        (pathlib.Path(out_dir) / "s235_fp64.c").write_text(f"/* emit {len(calls)} */\n")
        return 0

    cache = tmp_path / "generated"
    cache.mkdir()
    monkeypatch.setenv("HPCAGENT_BENCH_REFERENCES_GENERATED_CACHE_DIR", str(cache))
    monkeypatch.setattr(emit_bridge, "emit_kernel", fake_emit)
    agent.clear_reference_cache()
    yield calls
    agent.clear_reference_cache()


def _fresh_source() -> str:
    """The reference as a NEW process sees it: the per-process memo dropped, only the disk cache left."""
    agent.clear_reference_cache()
    return agent.emit_reference_source(KERNEL, Language.C)


@pytest.mark.usefixtures("translator_tree")
def test_an_unchanged_translator_hits_the_generated_cache(emits: list[str]) -> None:
    first = _fresh_source()
    assert _fresh_source() == first
    assert emits == ["c"], "an unchanged kernel under an unchanged translator re-emitted instead of hitting"


def test_a_translator_source_change_forces_a_reemit(translator_tree: pathlib.Path, emits: list[str]) -> None:
    stale = _fresh_source()
    translator_tree.write_text("NAIVE_DFT = False  # fftw_plan_many_dft\n")
    fc.bench_tree_fingerprint.cache_clear()  # a new process after the translator commit
    fresh = _fresh_source()
    assert len(emits) == 2, "a translator edit was served the previous translator's cached lowering"
    assert fresh != stale


def test_a_sibling_generated_during_a_job_keeps_the_tree_fingerprint(translator_tree: pathlib.Path) -> None:
    """Outside a git checkout the fingerprint reads the package's files; a job writes generated siblings between two
    readers of one key (render, then verify), and git ignores them in a checkout."""
    before = fc.bench_tree_fingerprint()
    emit_io.write_generated(translator_tree.with_name("gemm_dace.py"), "x = 1\n", source="gemm_numpy.py")
    fc.bench_tree_fingerprint.cache_clear()  # the next step of the job is a new process
    assert fc.bench_tree_fingerprint() == before
    translator_tree.with_name("hand_written.py").write_text("x = 1\n")
    fc.bench_tree_fingerprint.cache_clear()
    assert fc.bench_tree_fingerprint() != before, "a new source file must still move the fingerprint"


def test_a_triton_sibling_generated_during_a_job_keeps_the_tree_fingerprint(translator_tree: pathlib.Path) -> None:
    """Parallel Triton renders write untracked siblings that do not change the NumPy-to-SDFG lowering inputs."""
    before = fc.bench_tree_fingerprint()
    translator_tree.with_name("gemm_triton.py").write_text("def kernel():\n    pass\n")
    fc.bench_tree_fingerprint.cache_clear()
    assert fc.bench_tree_fingerprint() == before


@pytest.mark.parametrize(
    "variants",
    [
        pytest.param([(Language.C, b""), (Language.CPP, b""), (Language.FORTRAN, b"")], id="target-backend"),
        pytest.param([(Language.C, b'{"dtype": "float64"}'), (Language.C, b'{"dtype": "bf16"}')], id="abi"),
    ],
)
def test_the_key_names_the_abi_the_emitter_is_fed(
    tmp_path: pathlib.Path, variants: list[tuple[Language, bytes]]
) -> None:
    """The key names the target backend, and the bench_info is part of it: an ML kernel whose arrays moved to bf16
    (``ml.datatype``) is not served the fp64 lowering cached before the move."""
    kernel_py = tmp_path / "k_numpy.py"
    kernel_py.write_text("def kernel(A):\n    return A\n")
    keys = {agent.generated_cache_key("k", language, kernel_py, info) for language, info in variants}
    assert len(keys) == len(variants)
    if variants[0][1]:
        relu = BenchSpec.load("machine_learning/relu")
        assert b'"bfloat16"' in agent.emitted_bench_info(relu)
