# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A required parameter no argument fills is refused naming it, and a tuner that found nothing is refused: neither
falls back to the older path."""

import pathlib
import types
from typing import Any

import pytest

from hpcagent_bench.frameworks.framework import Framework
from hpcagent_bench.frameworks.numba_framework import NumbaFramework

BENCH: Any = types.SimpleNamespace(bname="k", spec=types.SimpleNamespace(input_args=("a", "b")))


def kernel(a: float, b: float, c: float) -> None:
    """A kernel with a required ``c`` the manifest does not name."""


def test_the_base_binder_refuses_a_required_parameter_no_argument_fills() -> None:
    framework: Any = Framework.__new__(Framework)
    with pytest.raises(KeyError, match=r"k: required parameter\(s\) \['c'\]"):
        Framework.call_args(framework, BENCH, kernel, {"a": 1.0, "b": 2.0}, {})


def test_the_numba_binder_refuses_a_required_parameter_neither_source_holds() -> None:
    framework: Any = NumbaFramework.__new__(NumbaFramework)
    with pytest.raises(KeyError, match="required parameter 'c'"):
        NumbaFramework.call_args(framework, BENCH, kernel, {"a": 1.0, "b": 2.0}, {})
    assert NumbaFramework.call_args(framework, BENCH, kernel, {"a": 1.0, "b": 2.0}, {"c": 3.0}) == (
        [],
        {"a": 1.0, "b": 2.0, "c": 3.0},
    )


def test_meta_schedule_finding_no_schedule_is_refused_not_replaced_by_the_default_compile(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tvm_build = pytest.importorskip("hpcagent_bench.frameworks.tvm_build")
    monkeypatch.delenv("HPCAGENT_BENCH_TVM_NOTUNE", raising=False)
    monkeypatch.setenv("HPCAGENT_BENCH_TVM_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(tvm_build, "tune_tir", lambda *args, **kwargs: None)
    monkeypatch.setattr(tvm_build, "compile_tir", lambda *args: None)
    monkeypatch.setattr(tvm_build, "metaschedule_trials", lambda: 1)
    monkeypatch.setattr(tvm_build, "default_compile", lambda *args: pytest.fail("the default schedule was compiled"))
    with pytest.raises(RuntimeError, match="gemm_p: meta_schedule found no schedule"):
        tvm_build.tune_compile(None, None, "gemm", "p")  # type: ignore[arg-type]
