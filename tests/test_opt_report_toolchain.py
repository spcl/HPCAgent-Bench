# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Sandbox.build`` and the ``opt-report`` profile tool resolve the same toolchain
(:func:`languages_build.submission_toolchain`), and the report flags follow it."""

import os
import pathlib

import pytest

from hpcagent_bench import flags, languages, languages_build, languages_libraries, languages_offload
from hpcagent_bench.categories import Language
from hpcagent_bench.harness.envelope import Submission
from hpcagent_bench.harness.sandbox import Sandbox
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.support.bindings.contract import binding_from_spec


@pytest.mark.parametrize(
    ("language", "requested", "compiler", "family", "report"),
    [
        ("c", None, "gcc", "gcc", flags.GCC_OPT_REPORT),
        ("cpp", None, "gpp", "gcc", flags.GCC_OPT_REPORT),
        ("fortran", None, "gfortran", "gcc", flags.GCC_OPT_REPORT),
        ("c", "llvm", "clang", "llvm", flags.CLANG_OPT_REPORT),
        ("cpp", "llvm", "clangpp", "llvm", flags.CLANG_OPT_REPORT),
        ("fortran", "llvm", "flang", "llvm", flags.CLANG_OPT_REPORT),
        ("hip", None, "hipcc", "llvm", flags.CLANG_OPT_REPORT),
        ("cuda", None, "nvcc", "", ""),
    ],
)
def test_the_report_flags_follow_the_family_that_builds_the_submission(
    monkeypatch: pytest.MonkeyPatch, language: str, requested: str | None, compiler: str, family: str, report: str
) -> None:
    monkeypatch.delenv(languages_offload.OFFLOAD_MODEL_ENV, raising=False)
    got = languages_build.submission_toolchain(Language.parse(language), requested)
    assert (got.compiler, got.family, got.report_flags) == (compiler, family, report), got


def test_an_offload_setup_reports_with_its_legs_driver_not_the_blocks_family(monkeypatch: pytest.MonkeyPatch) -> None:
    """An OpenMP-offload C setup keeps the gcc block's line but runs amdclang, which rejects -fopt-info."""
    monkeypatch.setenv(languages_offload.OFFLOAD_MODEL_ENV, "openmp")
    stub_offload_build_driver = lambda model, vendor, lang: f"/rocm/bin/amd-{lang.text}"
    for module in (languages_offload, languages_build):
        monkeypatch.setattr(module, "offload_build_driver", stub_offload_build_driver)
    got = languages_build.submission_toolchain(Language.C, None, vendor="amd")
    assert got == languages_build.Toolchain(
        language=Language.C,
        compiler="gcc",
        driver="/rocm/bin/amd-c",
        family="llvm",
        report_flags=flags.CLANG_OPT_REPORT,
    )


@pytest.mark.parametrize("family", sorted(languages.COMPILER_FAMILIES))
def test_every_requestable_family_has_report_flags(family: str) -> None:
    """A family a submission may name with no table entry would answer 503 where it can report."""
    assert languages_libraries.family_report_flags(family), family


def captured_build(monkeypatch: pytest.MonkeyPatch, *, report: bool) -> list[list[str]]:
    """The argvs one C build would run, captured instead of run."""
    monkeypatch.delenv(languages_offload.OFFLOAD_MODEL_ENV, raising=False)
    seen: list[list[str]] = []

    def record(cmds: list[list[str]], cwd: pathlib.Path, seal_plan: object = None) -> tuple[bool, str]:
        seen.extend(cmds)
        return True, "captured"

    monkeypatch.setattr(languages_build, "run_build_commands", record)
    with Sandbox(binding_from_spec(BenchSpec.load("gemm"))) as box:
        box.build(Submission(language=Language.C, source="void k(void) {}"), report=report)
    return seen


def holds_contiguous(argv: list[str], tokens: list[str]) -> bool:
    """Whether ``tokens`` occur, in order and unbroken, somewhere in ``argv``."""
    return any(argv[i : i + len(tokens)] == tokens for i in range(len(argv) - len(tokens) + 1))


@pytest.mark.parametrize("report", [True, False], ids=["report", "graded"])
def test_a_report_build_appends_the_report_flags_to_every_compile_and_no_link(
    monkeypatch: pytest.MonkeyPatch, report: bool
) -> None:
    """A graded build never carries the report flags: they only narrate, but the graded argv is a contract, the
    matrix line exactly."""
    tokens = flags.GCC_OPT_REPORT.split()
    cmds = captured_build(monkeypatch, report=report)
    assert cmds, cmds
    if not report:
        assert not any(set(tokens) & set(argv) for argv in cmds), cmds
        return
    compiles = [argv for argv in cmds if "-c" in argv]
    links = [argv for argv in cmds if "-c" not in argv]
    assert compiles, cmds
    assert links, cmds
    # Not necessarily the LAST tokens: gemm always links BLAS, and build_shared_lib_commands puts
    # its -I after whatever extra_compile (here, the report flags) the caller already asked for.
    assert all(holds_contiguous(argv, tokens) for argv in compiles), compiles
    assert not any(set(tokens) & set(argv) for argv in links), links


def test_a_failed_version_probe_is_retried_rather_than_cached(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver that printed nothing once must still be asked again: only a real answer is cached."""
    languages_build.executable_version.cache_clear()
    driver = tmp_path / "fakecc"
    driver.write_text("#!/bin/sh\n")
    driver.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    try:
        assert languages_build.compiler_version("fakecc") == ""
        driver.write_text("#!/bin/sh\necho 'fakecc version 9.9'\n")
        assert languages_build.compiler_version("fakecc") == "fakecc version 9.9"
    finally:
        languages_build.executable_version.cache_clear()
