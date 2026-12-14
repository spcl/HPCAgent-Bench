# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Numba framework: a kernel's Numba implementation, compiled for the call's types before it is timed."""

import ast
import inspect
import sys
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

from hpcagent_bench import autogen
from hpcagent_bench.frameworks import Benchmark, Framework
from hpcagent_bench.frameworks.framework import (
    BenchData,
    CallPlan,
    KernelImpl,
    KernelResult,
    load_rewritten_impl,
)
from hpcagent_bench.harness import nested_blas

__all__ = [
    "FASTMATH_FLAVOR",
    "FP_SEMANTICS_FASTMATH",
    "FP_SEMANTICS_FLAVOR",
    "IMPL_NAME",
    "NJIT_MODULES",
    "NumbaDispatcher",
    "NumbaFramework",
    "fastmath_source",
    "fp_semantics_source",
    "is_njit",
]

#: The numba column's flavor that compiles every ``njit`` function with ``fastmath=True``.
FASTMATH_FLAVOR = "fastmath"
#: The fast-math flags of the plain numba column: the baselines' floating-point semantics (docs/fp_semantics.md),
#: LLVM's `nnan` and `nsz` and no `ninf`. No `reassoc`, whatever ``flags.fp_associative`` says: with it, numba's
#: cloudsc missed the oracle (5 of 1416112 elements of pfhpsl, test ratio 502 against 30). A decorator that names its
#: own ``fastmath`` keeps it.
FP_SEMANTICS_FASTMATH = "{'nnan', 'nsz'}"
#: The module suffix the plain column's rewritten copy imports under.
FP_SEMANTICS_FLAVOR = "fp"

#: The modules an ``njit`` decorator is spelled through (``@njit``, ``@nb.njit``, ``@numba.njit``).
NJIT_MODULES = frozenset({"nb", "numba"})


#: The implementation name of the parallel (``np``) ``@nb.njit`` build in ``<module>_numba.py`` (a
#: hand-written file at that name overrides the generated one). It is one reference of the configured
#: speedup denominator (``measurement.denominator``, best-of(numba,c) by default).
IMPL_NAME = "nopython-mode-parallel"


def is_njit(node: ast.expr) -> bool:
    """``njit``, ``nb.njit`` or ``numba.njit``."""
    if isinstance(node, ast.Name):
        return node.id == "njit"
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "njit"
        and isinstance(node.value, ast.Name)
        and node.value.id in NJIT_MODULES
    )


def fastmath_source(source: str, value: str = "True") -> str:
    """``source`` with ``fastmath=<value>`` added to every ``njit`` decorator that does not set it: a bare one becomes
    ``njit(fastmath=<value>)``, a called one gains the keyword last (a signature argument stays intact)."""
    lines = source.splitlines(keepends=True)
    edits: list[tuple[int, int, str]] = []  # (line index, byte column, text inserted there)
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for decorator in node.decorator_list:
            end_line, end_col = decorator.end_lineno, decorator.end_col_offset
            if end_line is None or end_col is None:
                continue
            if isinstance(decorator, ast.Call) and is_njit(decorator.func):
                if any(keyword.arg == "fastmath" for keyword in decorator.keywords):
                    continue
                given: list[ast.expr | ast.keyword] = [*decorator.args, *decorator.keywords]
                if given:  # right after the last argument, so a trailing comma stays valid
                    last = max(given, key=lambda arg: (arg.end_lineno or 0, arg.end_col_offset or 0))
                    if last.end_lineno is not None and last.end_col_offset is not None:
                        edits.append((last.end_lineno - 1, last.end_col_offset, f", fastmath={value}"))
                else:
                    edits.append((end_line - 1, end_col - 1, f"fastmath={value}"))
            elif is_njit(decorator):
                edits.append((end_line - 1, end_col, f"(fastmath={value})"))
    for line, col, text in sorted(edits, reverse=True):
        raw = lines[line].encode()
        lines[line] = (raw[:col] + text.encode() + raw[col:]).decode()
    return "".join(lines)


def fp_semantics_source(source: str) -> str:
    """``source`` with :data:`FP_SEMANTICS_FASTMATH` on every ``njit`` decorator that names no ``fastmath``."""
    return fastmath_source(source, FP_SEMANTICS_FASTMATH)


class NumbaDispatcher(Protocol):
    """The parts of an ``@njit`` dispatcher (numba ships no type stubs) :meth:`NumbaFramework.build_call` uses."""

    py_func: Callable[..., object]

    def compile(self, sig: tuple[object, ...]) -> object:
        """Compile the function for signature ``sig``."""
        ...


class NumbaFramework(Framework):
    """Numba backend adapter: loads the parallel njit build."""

    __slots__ = ()

    def autogen_targets(self) -> tuple[str, ...]:
        """The auto-generated sibling targets this framework needs."""
        return ("numba",)

    def call_args(
        self, bench: Benchmark, impl: Callable, resolved: dict[str, Any], bdata: dict[str, Any]
    ) -> tuple[Sequence[Any], dict[str, Any]]:
        """Bind by PARAMETER NAME, reading ``bdata`` for what ``resolved`` does not carry.

        A sparse kernel's emitted signature takes the UNPACKED buffers (``A_indptr`` / ``A_indices``
        / ``A_data``), which live in ``bdata`` alone -- ``resolved`` is keyed by the manifest's
        logical ``input_args``, so the base name-matcher hands the kernel the live
        ``scipy.sparse`` object numba cannot type. Same rule the native and dace adapters already
        apply to the same ABI. ``resolved`` still wins where it has a name: it holds the per-run
        mutable output copy.

        Only a REQUIRED parameter is filled from ``bdata``. A defaulted one the manifest happens to
        also name would otherwise start arriving where the base silently kept the Python default,
        which is a live behaviour change for every dense kernel that has one. Everything the base
        could already bind is bound identically here; a required parameter neither holds raises.
        """
        try:
            params = inspect.signature(impl).parameters
        except (TypeError, ValueError):
            return super().call_args(bench, impl, resolved, bdata)
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params.values()):
            return super().call_args(bench, impl, resolved, bdata)
        bound: dict[str, Any] = {}
        for name, param in params.items():
            if name in resolved:
                bound[name] = resolved[name]
            elif param.default is not inspect.Parameter.empty:
                continue
            elif name in bdata:
                bound[name] = bdata[name]
            else:
                raise KeyError(
                    f"{bench.bname}: required parameter {name!r} of the numba kernel is in neither resolved nor bdata"
                )
        return [], bound

    def build_call(self, bench: Benchmark, impl: KernelImpl, bdata: BenchData) -> CallPlan:
        """The call plan, with the njit dispatcher compiled for its argument types: numba builds on the first call,
        which would leave its build outside the measured span. numba reports no optimize/codegen split, so the whole
        build is :attr:`~hpcagent_bench.phase_clock.Phase.TRANSFORM` (a cache hit is its load)."""
        # The numba column is the only importer of the optional numba stack.
        from numba import typeof  # noqa: PLC0415
        from numba.core.dispatcher import Dispatcher  # noqa: PLC0415

        plan = super().build_call(bench, impl, bdata)
        if isinstance(impl, Dispatcher):
            dispatcher = cast("NumbaDispatcher", impl)
            plan.before_each()
            args, kwargs = plan.bound()
            call = inspect.signature(dispatcher.py_func).bind(*args, **kwargs)
            call.apply_defaults()
            try:
                types = tuple(typeof(value) for value in call.arguments.values())
            except ValueError:  # an argument numba types only at the call (it compiles there instead)
                return plan
            dispatcher.compile(types)
        return plan

    def measure(
        self,
        impl: KernelImpl,
        runner: Callable[[], KernelResult],
        repeat: int,
        before_each: Callable[[], None] | None = None,
        warmup: int | None = None,
    ) -> dict[str, list[float] | None]:
        """:meth:`Framework.measure`, with BLAS at one thread when the kernel calls it inside a ``prange``."""
        from numba.core.dispatcher import Dispatcher  # noqa: PLC0415

        func = cast("NumbaDispatcher", impl).py_func if isinstance(impl, Dispatcher) else impl
        with nested_blas.single_threaded_blas(inspect.getsource(sys.modules[func.__module__])):
            return super().measure(impl, runner, repeat, before_each, warmup)

    def implementations(self, bench: Benchmark) -> Sequence[tuple[Callable, str]]:
        """The ``<module>_numba.py`` kernel (generated when missing); none when it cannot be generated, and
        none on a track with no numba reference (:func:`autogen.has_numba`), whatever file a tree holds."""
        if not autogen.has_numba(bench.spec):
            return []
        self.ensure_impls(bench)
        try:
            if self.column.flavor == FASTMATH_FLAVOR:
                return [(load_rewritten_impl(bench, self.column.postfix, FASTMATH_FLAVOR, fastmath_source), IMPL_NAME)]
            return [
                (load_rewritten_impl(bench, self.column.postfix, FP_SEMANTICS_FLAVOR, fp_semantics_source), IMPL_NAME)
            ]
        except ModuleNotFoundError as exc:
            if exc.name != bench.impl_module(self.column.postfix):
                raise
            return []
