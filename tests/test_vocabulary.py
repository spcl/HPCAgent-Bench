# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The registered vocabulary: every kind's slot order is pinned (a reorder repaints every figure), new entities are
appended, and each entry holds what it must."""

import dataclasses
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import pytest

from hpcagent_bench import vocabulary
from hpcagent_bench.precision import Precision
from hpcagent_bench.registry import Kind, RegistryError
from hpcagent_bench.study_tags import registry
from tests.env_render import SITE_FIXTURE

#: The fixture site's models (tests/data/experiments/experiments.yaml).
PINNED_MODELS = (
    "qwen38",
    "oss120b",
    "qwen38pp",
)

PINNED_OPTIMIZERS = (
    "dace",
    "cpf",
    "pluto",
    "ppcg_hip",
)

PINNED_HARNESSES = (
    "claude",
    "miniswe",
    "openhands",
    "anthropic",
    "openai",
    "tuner",
    # optimas is declared by plugins/optimas and joins after every core slot; models.py no longer owns it.
    "optimas",
)

PINNED_LANGUAGES = (
    "c",
    "cpp",
    "fortran",
    "python",
    "cuda",
    "hip",
    "triton",
    "omp",
)

PINNED_DEVICES = (
    "cpu",
    "gpu",
    "cpu-multinode",
    "gpu-multinode",
)

PINNED_PACKETS = (
    "caveman",
    "cpf-cpu",
    "cpf-gpu",
    "cpf-tool-cpu",
    "cpf-tool-gpu",
    "divide-and-conquer",
    "nsys",
    "opt-reports",
    "profiling",
    "rocprof",
    "lang-skills",
    "repo",
    "no-score-tool",
    "lang",
    "all-in",
    "perf-playbook-cpu",
    "perf-playbook-amd",
    "perf-playbook-nvidia",
    "all-in-cpu",
    "all-in-amd",
    "all-in-nvidia",
    "kernel",
    "distributed-amd",
    "dist-rccl-amd",
    "web-search",
    "knowledge",
    "requests-check",
    "cpf-gpu-bare",
    "llm-friendly",
    "cpf-cpu-lean",
    "cpf-gpu-lean",
    "cpf-gpu-standard",
    "build-check",
    "icml-preview-on",
    "icml-preview-off",
    "icml-preview-profile",
)

#: A plugin's packet registers after every shipped one: the core test above cannot see a workspace plugin, so its
#: slots are pinned here instead. The CPF paper's ablation arms live in the cpf-workspace plugin.
PINNED_PLUGIN_PACKETS = ("autokernel",)

PINNED_FRAMEWORKS = (
    "numpy",
    "numba",
    "cc",
    "dace_cpu",
    "fortran",
    "cpp",
    "cc_autopar",
    "dace_cpu_canon",
    "dace_cpu_autoopt",
    "llvm",
    "pluto",
    "polly",
    "jax",
    "tvm_gpu",
    "cc_llvm",
    "cc_llvm_autopar",
    "cc_nvhpc",
    "cc_nvhpc_autopar",
    "flang",
    "fortran_autopar",
    "dace_gpu",
    "dace_gpu_autoopt",
    "dace_gpu_canon",
    "cupy",
    "triton",
    "ppcg",
    "ppcg_cuda",
    "ppcg_hip",
    "tvm_cpu",
    "dace_cpu_parallel",
    "dace_gpu_parallel",
    "polygeist_gpu",
    "numba_fastmath",
    "cc_icx",
    "cc_aocc",
    "cc_fastmath",
    "cc_autopar_fastmath",
    "cc_llvm_fastmath",
    "cc_llvm_autopar_fastmath",
    "cc_nvhpc_fastmath",
    "cc_nvhpc_autopar_fastmath",
    "cc_icx_fastmath",
    "cc_aocc_fastmath",
    "dace_cpu_normopt",
    "dace_gpu_normopt",
)

PINNED = {
    "models": PINNED_MODELS,
    "optimizers": PINNED_OPTIMIZERS,
    "harnesses": PINNED_HARNESSES,
    "languages": PINNED_LANGUAGES,
    "devices": PINNED_DEVICES,
    "packets": PINNED_PACKETS,
    "frameworks": PINNED_FRAMEWORKS,
}


@pytest.mark.parametrize("kind", sorted(PINNED))
def test_every_slot_of_a_kind_is_the_one_a_published_figure_drew(kind: str) -> None:
    """A reorder repaints every figure already drawn with the moved entities."""
    registry()  # the site's models and the plugins' packets register on first use, not on import
    registered = vocabulary.KINDS[kind]
    keys = tuple(key for key in registered if registered.slot(key) is not None)
    # A user plugin's packets register after the core ones and are pinned separately below.
    if kind == "packets":
        keys = tuple(key for key in keys if key in PINNED_PACKETS)
    assert keys == PINNED[kind]


def test_a_plugin_packet_takes_a_slot_after_every_core_one() -> None:
    """Core slots stay put whatever a user plugin declares; the plugin's own slots are stable in their turn."""
    from hpcagent_bench import skill_packets

    registry()
    packets = vocabulary.PACKETS
    core = tuple(key for key in PINNED_PACKETS if key in packets)
    assert core == PINNED_PACKETS
    retired = skill_packets.MOVED_PACKET_SLOTS
    expected = [slot for slot in range(len(core) + len(retired)) if slot not in retired]
    assert [packets.slot(key) for key in core] == expected
    plugins = tuple(key for key in packets if packets.slot(key) is not None and key not in PINNED_PACKETS)
    assert plugins[: len(PINNED_PLUGIN_PACKETS)] == PINNED_PLUGIN_PACKETS


def test_a_site_retires_a_slot_and_the_models_after_it_keep_theirs(tmp_path: pathlib.Path) -> None:
    """``retired_slots`` of ``experiments.yaml`` leaves a slot empty: a removed model's colour and marker stay
    unused, and every model registered after it draws as it did before the removal."""
    shutil.copytree(SITE_FIXTURE, tmp_path, dirs_exist_ok=True)
    with (tmp_path / "experiments.yaml").open("a", encoding="utf-8") as spec:
        spec.write("\nretired_slots: [1]\n")
    code = "from hpcagent_bench import study_tags\nstudy_tags.registry()\nfrom hpcagent_bench.vocabulary import MODELS\nprint(MODELS.slot('qwen38'), MODELS.slot('oss120b'))"
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "HPCAGENT_BENCH_EXPERIMENTS_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["0", "2"]


def test_a_framework_column_refuses_an_invalid_descriptor() -> None:
    """A :class:`~hpcagent_bench.vocabulary.Column` validates itself when it is built."""
    good = {
        "display": "Probe",
        "adapter": "hpcagent_bench.frameworks.framework:Framework",
        "base": "numpy",
        "full_name": "Probe",
        "postfix": "numpy",
        "arch": vocabulary.Arch.CPU,
        "sweep_deterministic": False,
        "precisions": frozenset({Precision.FP64}),
    }
    column = vocabulary.Column(**good)
    assert column.postfix == "numpy"
    assert column.column is None
    assert not column.optimizer
    for changes, message in (
        ({"adapter": "framework.Framework"}, "package.module:Class"),
        ({"precisions": frozenset()}, "precisions is empty"),
        ({"flavor": "x"}, "both column and flavor"),
    ):
        with pytest.raises(RegistryError, match=message):
            vocabulary.Column(**{**good, **changes})


def test_the_registered_vocabulary_passes_its_own_cross_checks() -> None:
    vocabulary.check_vocabulary()
    assert set(registry().packet_defs) == set(vocabulary.PACKETS.entries)


def test_an_alias_resolves_to_the_entity_it_names_and_takes_no_slot() -> None:
    assert vocabulary.FRAMEWORKS.canonical("jax_cpu") == "jax"
    assert vocabulary.OPTIMIZERS.canonical("dace_cpu") == "dace"
    for kind in vocabulary.KINDS.values():
        assert not set(kind.aliases) & set(kind.orders)


@pytest.mark.parametrize(
    ("kind", "key", "entry", "order", "match"),
    [
        pytest.param(
            vocabulary.FRAMEWORKS,
            "probe_split",
            dataclasses.replace(
                vocabulary.FRAMEWORKS.entries["numba"], adapter="hpcagent_bench.frameworks.cupy_framework:CupyFramework"
            ),
            99,
            "needs exactly one",
            id="a-base-with-two-adapters",
        ),
        pytest.param(
            vocabulary.PACKETS,
            "broken",
            vocabulary.PacketDef(name="Broken", packets=("nobody",)),
            99,
            "composes 'nobody'",
            id="a-composed-packet-that-is-not-registered",
        ),
        pytest.param(
            vocabulary.MODELS,
            "slotless",
            vocabulary.ModelEntry("Slotless", "x/y"),
            None,
            "no slot",
            id="an-entity-without-a-slot",
        ),
    ],
)
def test_an_entity_registered_without_a_slot_is_refused(
    monkeypatch: pytest.MonkeyPatch, kind: Kind[Any], key: str, entry: object, order: int | None, match: str
) -> None:
    """A synthetic registry entry the vocabulary cross-checks refuse: a base with two adapters, a composed packet
    nobody registered, an entity with no slot."""
    monkeypatch.setitem(kind.entries, key, entry)
    monkeypatch.setitem(kind.orders, key, order)
    with pytest.raises(RegistryError, match=match):
        vocabulary.check_vocabulary()
