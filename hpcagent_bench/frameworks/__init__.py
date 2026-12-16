# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Framework registry: core types eagerly, backend modules lazily on first attribute access (PEP 562).

Backend imports (dace, tvm) are slow and rarely needed. Adapter classes resolve through the columns
registry; :data:`_LAZY_EXPORTS` lists other public names.
"""

import importlib
from typing import Any

# The package re-exports each module's __all__.
from hpcagent_bench import modules
from hpcagent_bench.frameworks.benchmark import *  # noqa: F403
from hpcagent_bench.frameworks.errors import NotSupportedByFramework as NotSupportedByFramework
from hpcagent_bench.frameworks.framework import *  # noqa: F403
from hpcagent_bench.frameworks.framework import base_framework_class, framework_bases
from hpcagent_bench.frameworks.utilities import *  # noqa: F403

#: Public name -> defining submodule, imported on first access (heavy optional dependencies).
#: Deliberately absent: rebound dtype globals (``dc_float``, ``tl_float``, ...), which caching in
#: ``globals()`` would pin to their pre-configuration value.
_LAZY_EXPORTS: dict[str, str] = {
    "Test": "test",
    "TOLERANCES": "test",
    "TOLERANCE_MATRIX": "test",
    "tolerance_band": "test",
    "tolerance_datatype": "test",
    "tolerances_for": "test",
    "kernel_tolerances": "test",
    "DACE_PIPELINES": "dace_framework",
    "PIPELINES_BY_NAME": "dace_framework",
    "SdfgPipeline": "dace_framework",
    "TimedCompiledSDFG": "dace_framework",
    "TorchCudaEventTiming": "triton_framework",
    "metaschedule_trials": "tvm_framework",
    "tvm_dtype_str": "tvm_framework",
}


#: The namespace before any backend loaded: what ``__all__`` lists beside the lazy names.
_EAGER_NAMES: frozenset[str] = frozenset(name for name in globals() if not name.startswith("_"))


def __getattr__(name: str, eager_names: frozenset[str] = _EAGER_NAMES) -> Any:  # noqa: ANN401 -- PEP 562: a lazily exported class, or __all__
    """Resolve and cache a lazily-exported backend name; ``eager_names`` is the pre-import namespace."""
    if name == "__all__":
        classes = {base_framework_class(base).__name__ for base in framework_bases()}
        value: Any = sorted(eager_names | set(_LAZY_EXPORTS) | classes)
    elif name in _LAZY_EXPORTS:
        module = _LAZY_EXPORTS[name]
        backend = importlib.import_module(f"{__name__}.{module}")
        if not modules.defines(
            backend, name
        ):  # never a KeyError: a module attribute lookup absorbs only AttributeError
            raise AttributeError(f"module {__name__!r} maps {name!r} to {module!r}, which does not define it")
        value = modules.member(backend, name)
    else:
        base = name.removesuffix("Framework").lower()
        if base == name.lower() or base not in framework_bases() or base_framework_class(base).__name__ != name:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = base_framework_class(base)
    globals()[name] = value  # resolved once; later lookups never reach __getattr__
    return value


def __dir__() -> list[str]:
    """The module's own names plus the lazily exported names."""
    return sorted(set(globals()) | set(__getattr__("__all__")))
