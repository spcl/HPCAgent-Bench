# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""How a recorded entity is SPELLED in a figure: display names from the registered vocabulary
(:mod:`hpcagent_bench.vocabulary`), whose ``order`` also fixes colours. Every lookup FALLS BACK to the tag unchanged
rather than raising (``tests/test_display_names.py`` guards that)."""

import dataclasses
import functools
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated

import pydantic
import yaml

from hpcagent_bench import columns, models, paths, plugins, skill_packets, spec, spec_parse
from hpcagent_bench.kernel_key import kernel_stem
from hpcagent_bench.vocabulary import (
    KINDS,
    MODELS,
    PACKETS,
    Column,
    ModelEntry,
    PacketDef,
    check_vocabulary,
)

__all__ = [
    "COMPACT_NAMES",
    "COMPACT_NAME_MAX",
    "KEYED_FIELDS",
    "OFFLOAD_DELIVERY_NAME",
    "OFFLOAD_SETUP_TOKEN",
    "OLD_GPU_LANGUAGES",
    "OLD_GPU_SPELLINGS",
    "OLD_PACKET_KEYS",
    "REGISTRY",
    "SHORT_NAME_MAX",
    "STUDIES",
    "SUITE_PREFIXES",
    "VOCABULARY_MODULES",
    "BaselineSpec",
    "ExperimentEntry",
    "Marker",
    "Names",
    "Registry",
    "RegistryFile",
    "StudiesFile",
    "Text",
    "canonical",
    "dash_spellings",
    "display_name",
    "entry_name",
    "framework_name",
    "harness_name",
    "kernel_compact_display_name",
    "kernel_display_name",
    "kernel_names",
    "kernel_short_display_name",
    "language_name",
    "language_of",
    "manifest_names",
    "model_checkpoint",
    "model_name",
    "model_of",
    "names",
    "order",
    "packet_name",
    "packet_of",
    "packet_parts",
    "packet_short_name",
    "packet_spellings",
    "registered",
    "registry",
    "setup_delivery_name",
    "setup_suffix",
    "slot",
    "token_of",
]

#: The pools (neutral colour, marker shapes, lightness step) every figure draws from.
REGISTRY = paths.ENVS_DIR / "registry.yaml"
#: Run-level data: studies, experiments, baselines and the spellings older setups recorded under.
STUDIES = paths.EXPERIMENTS_DIR / "studies.yaml"
#: The modules whose import registers the vocabulary; importing this module is what loads them.
VOCABULARY_MODULES = (models, skill_packets, columns)

#: One entity kind's tag -> display name. Key ORDER is the colour and marker order.
Names = dict[str, str]


#: A YAML key or value forced to text (YAML reads ``on`` as True and a bare version as a float).
Text = Annotated[str, pydantic.BeforeValidator(str)]


class BaselineSpec(pydantic.BaseModel):
    """The canon-sweep columns a study is drawn against: one ``denominator`` per study, and ``comparators`` drawn as
    their own series (never the denominator)."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    denominator: Text
    comparators: tuple[Text, ...] = ()


class ExperimentEntry(pydantic.BaseModel):
    """One launcher's job-name prefix: its study, device and served tag (empty = none); ``name`` is finer than the
    study. ``study``, ``name`` and ``prefix`` fall back to the entry's key."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    study: Text = ""
    name: Text = ""
    device: Text = ""
    tag: Text = ""
    #: The setup-name prefix it owns (the key, unless set) and, when set, the one name token its setups
    #: carry (``llr40-<model>-<lang>-blind``): such an experiment takes those setups from its prefix's.
    prefix: Text = ""
    suffix: Text = ""
    #: The ``experiments/experiments.yaml`` experiment its setups were staged from (``submit.sh`` ``BASE``).
    base: Text = ""


#: The :class:`ExperimentEntry` fields an experiment that leaves them out takes from its key.
KEYED_FIELDS = ("study", "name", "prefix")

#: A matplotlib marker: a code such as ``"s"``, or ``(sides, style, angle)``.
Marker = str | tuple[int, int, float]


class RegistryFile(pydantic.BaseModel):
    """:data:`REGISTRY`: the pools every figure draws from."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    control_color: str = "#4d4d4d"
    markers: tuple[str, ...] = ()
    #: The treatments' shape pool: a marker code or a ``[sides, style, angle]`` list.
    shapes: tuple[Marker, ...] = ()
    #: How many of the pool's free shapes, from the front, are the harnesses'; packets take the rest.
    harness_shapes: int = pydantic.Field(default=8, ge=0)
    lightness_step: float = 0.13


class StudiesFile(pydantic.BaseModel):
    """:data:`STUDIES`: the studies, the experiments that run them, their baselines and owed run roots."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    studies: dict[Text, Text] = pydantic.Field(default_factory=dict[str, str])
    experiments: dict[Text, ExperimentEntry] = pydantic.Field(default_factory=dict[str, ExperimentEntry])
    owed_run_roots: dict[Text, tuple[Text, ...]] = pydantic.Field(default_factory=dict[str, tuple[str, ...]])
    dropped_setups: str = ""
    study_baselines: dict[Text, BaselineSpec] = pydantic.Field(default_factory=dict[str, BaselineSpec])

    @pydantic.field_validator("experiments")
    @classmethod
    def keyed_defaults(cls, experiments: dict[str, ExperimentEntry]) -> dict[str, ExperimentEntry]:
        """Each entry's :data:`KEYED_FIELDS` that the file leaves out, from its key."""
        return {
            key: entry.model_copy(update={field: key for field in KEYED_FIELDS if field not in entry.model_fields_set})
            for key, entry in experiments.items()
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Registry:
    """The parsed registry: the YAML validated ONCE into the typed fields consumers read."""

    control_color: str
    markers: tuple[str, ...]
    #: The treatments' shape pool (harnesses take its front, packets the rest): a marker code or a
    #: (sides, style, angle) tuple, see :mod:`hpcagent_bench.stats.palette`.
    shapes: tuple["Marker", ...]
    #: The front of the pool's free shapes reserved for harnesses (:func:`hpcagent_bench.stats.palette.shape_table`).
    harness_shapes: int
    lightness_step: float
    studies: Names
    models: dict[str, ModelEntry]
    #: Standalone optimizers (DaCe, CPF): shapes after the models, see :func:`optimizer_name`.
    optimizers: Names
    packets: Names
    packet_defs: dict[str, PacketDef]
    devices: Names
    languages: Names
    frameworks: Names
    harnesses: Names
    #: job-name prefix -> the experiment it names. Longest prefix wins; see :mod:`hpcagent_bench.experiments`.
    experiments: dict[str, ExperimentEntry]
    #: One regex matching every setup the user retired from the studies.
    dropped_setups: str
    #: study -> the canon columns it is scored against and drawn beside.
    study_baselines: dict[str, "BaselineSpec"]
    #: kind -> {spelling: the tag it names}, so an alias never takes its own colour slot.
    aliases: dict[str, Names]
    #: study -> the run-root prefixes its fused owed waves write (:func:`owed_run_roots_of`).
    owed_run_roots: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict[str, tuple[str, ...]])


def entry_name(entry: ModelEntry | PacketDef | Column | str) -> str:
    """The name a figure prints for a vocabulary entry."""
    match entry:
        case str():
            return entry
        case Column():
            return entry.display
        case ModelEntry() | PacketDef():
            return entry.name


def registered(kind: str) -> Names:
    """``{key: display name}`` of a vocabulary kind, in slot order (the no-packet control first)."""
    plugins.register()
    models.register_site_models()
    block = KINDS[kind]
    return {key: entry_name(block.entries[key]) for key in block}


#: The packet keys (and setup-name spellings) of rows recorded before the CPF packets were renamed, to the key each
#: reads as now, so a report groups old and new rows of one treatment. Not a registered alias: a new launch names the
#: current key, and the device-neutral spellings (``cpf-src``) were read as the CPU packet.
OLD_PACKET_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "cpf-cpu-src": "cpf-cpu",
        "cpf-gpu-src": "cpf-gpu",
        "cpf-cpu-src-bare": "cpf-cpu-bare",
        "cpf-gpu-src-bare": "cpf-gpu-bare",
        "cpf-src": "cpf-cpu",
        "cpf-src-bare": "cpf-cpu-bare",
        "cpf-tool": "cpf-tool-cpu",
    }
)
#: The device-neutral spellings above, which a setup name of a device language spelled for the GPU packet
#: (``...-hip-cpf-src`` ran ``cpf-gpu-src``): :func:`packet_of` reads them as this key there.
OLD_GPU_SPELLINGS: Mapping[str, str] = MappingProxyType(
    {"cpf-src": "cpf-gpu", "cpf-src-bare": "cpf-gpu-bare", "cpf-tool": "cpf-tool-gpu"}
)
#: The languages whose setups took the GPU packet of a device-neutral spelling (``packets.DEVICE_LANGUAGES``).
OLD_GPU_LANGUAGES: frozenset[str] = frozenset({"hip", "cuda"})


@functools.lru_cache(maxsize=1, typed=True)
def registry() -> Registry:
    """The code-registered vocabulary plus the two yaml files' pools and run-level data (cached); the plugins' packets
    join the packet vocabulary."""
    plugins.register()
    models.register_site_models()
    check_vocabulary()
    pools = RegistryFile.model_validate(yaml.safe_load(REGISTRY.read_text(encoding="utf-8")) or {})
    doc = StudiesFile.model_validate(yaml.safe_load(paths.site_file(STUDIES.name).read_text(encoding="utf-8")) or {})
    return Registry(
        control_color=pools.control_color,
        markers=pools.markers,
        shapes=pools.shapes,
        harness_shapes=pools.harness_shapes,
        lightness_step=pools.lightness_step,
        studies=dict(doc.studies),
        models={key: MODELS.entries[key] for key in MODELS},
        optimizers=registered("optimizers"),
        packets=registered("packets"),
        packet_defs={key: PACKETS.entries[key] for key in PACKETS},
        devices=registered("devices"),
        languages=registered("languages"),
        frameworks=registered("frameworks"),
        harnesses=registered("harnesses"),
        experiments=dict(doc.experiments),
        dropped_setups=doc.dropped_setups,
        study_baselines=dict(doc.study_baselines),
        aliases={kind: dict(block.aliases) for kind, block in KINDS.items()},
        owed_run_roots=dict(doc.owed_run_roots),
    )


def slot(kind: str, tag: str) -> int | None:
    """The slot ``tag`` takes within ``kind``: :meth:`~hpcagent_bench.registry.Kind.slot` of a vocabulary kind,
    else (the yaml kinds) its position; ``None`` for an unregistered tag and for the no-packet control."""
    resolved = canonical(kind, tag)
    block = KINDS.get(kind)
    if block is not None:
        return block.slot(resolved) if resolved in block.keys() else None  # noqa: SIM118 -- Kind.keys() is exact; `in` also resolves aliases
    known = tuple(names(kind))
    return known.index(resolved) if resolved in known else None


def aliases_of(kind: str, historical: bool = True) -> Mapping[str, str]:
    """``{spelling: tag}`` of a kind's aliases; ``historical`` adds the packet keys retired by a rename
    (:data:`OLD_PACKET_KEYS`), which only a report of past rows reads."""
    found = registry().aliases.get(kind, {})
    return {**OLD_PACKET_KEYS, **found} if historical and kind == "packets" else found


def canonical(kind: str, tag: str, historical: bool = True) -> str:
    """``tag`` with an alias resolved (so a spelling never gets its own colour or legend entry); unregistered passes.
    A retired packet key reads as its current one unless ``historical`` is False; a launch refuses it
    (:func:`hpcagent_bench.packets.resolve`)."""
    return aliases_of(kind, historical).get(str(tag), str(tag))


#: Entity kind -> the registry field holding its names; an unknown kind gets an empty block (figures keep drawing).
def names(kind: str) -> Names:
    """The ordered ``{tag: name}`` block for one entity kind. Key order IS channel order."""
    reg = registry()
    blocks: dict[str, Names] = {
        "studies": reg.studies,
        "models": {tag: entry.name for tag, entry in reg.models.items()},
        "optimizers": reg.optimizers,
        "packets": reg.packets,
        "devices": reg.devices,
        "languages": reg.languages,
        "frameworks": reg.frameworks,
        "harnesses": reg.harnesses,
    }
    return blocks.get(kind, {})


def order(kind: str) -> tuple[str, ...]:
    """The tags of ``kind`` in registry order -- the order that assigns colours and markers."""
    return tuple(names(kind))


def display_name(tag: str) -> str:
    """The name to put on a figure for a study tag. Falls back to the tag itself."""
    if not tag:
        return ""
    known = names("studies")
    if tag in known:
        return known[tag]
    # A setup rather than a study ("llr40-qwen38-c-skills"): title it by its study.
    return known.get(tag.split("-", 1)[0], tag)


def model_name(model: str) -> str:
    """The display spelling of a model. Unknown ones pass through unchanged."""
    entry = registry().models.get(canonical("models", str(model).lower()))
    return entry.name if entry is not None else str(model)


def model_checkpoint(model: str) -> str:
    """The checkpoint a model tag is expected to serve, or "" (checked by ``tests/test_display_names.py``)."""
    entry = registry().models.get(canonical("models", str(model).lower()))
    return entry.serves if entry is not None else ""


def packet_short_name(packet: str) -> str:
    """A packet's short figure spelling (its registry ``short:``), else its display name."""
    definition = registry().packet_defs.get(canonical("packets", str(packet)))
    return definition.short if definition is not None and definition.short else packet_name(packet)


def packet_name(packet: str) -> str:
    """The display spelling of a skill packet: "" is the control; a combination joins its parts with " + "."""
    known = names("packets")
    key = canonical("packets", str(packet))
    if key in known:
        return known[key]
    found = [p for p in packet_parts(key) if p]
    return " + ".join(known.get(p, p) for p in found) if found else known.get("", "No Skill Packet")


def packet_parts(packet: str) -> tuple[str, ...]:
    """The packets in a ``packet`` value, aliases resolved, empties dropped (``()`` for the control); splits on ``+``
    and ``;``, strips. Shared by the palette, the labels and the packet resolver."""
    found = [canonical("packets", p.strip()) for p in re.split(r"[+;]+", str(packet))]
    return tuple(dict.fromkeys(p for p in found if p))


@functools.lru_cache(maxsize=None, typed=True)
def dash_spellings(kind: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``(tag, its dash-bounded spellings)`` of every ``kind`` entry in registry order, aliases included."""
    aliases = aliases_of(kind)
    return tuple(
        (tag, tuple(f"-{name}-" for name in (tag, *(a for a, target in aliases.items() if target == tag))))
        for tag in order(kind)
    )


def token_of(setup: str, kind: str, unknown: str) -> str:
    """The first ``kind`` tag (registry order) whose spelling is a whole dash-delimited token of ``setup``."""
    padded = f"-{setup}-"
    for tag, spellings in dash_spellings(kind):
        if any(spelling in padded for spelling in spellings):
            return tag
    return unknown


def model_of(setup: str, unknown: str = "other") -> str:
    """The model tag a setup name carries as a whole dash-delimited token (registry order, aliases resolved);
    ``unknown`` when none. A last resort: prefer the recorded identity columns."""
    return token_of(setup, "models", unknown)


def language_of(setup: str, unknown: str = "") -> str:
    """The language tag a setup name carries as a whole dash-delimited token; ``unknown`` when none. A last resort,
    like :func:`model_of`."""
    return token_of(setup, "languages", unknown)


def setup_suffix(setup: str) -> str:
    """The dash-padded part of a setup name after its model token (``-c-cpf-``); "" without a registered model. A
    packet is read only from here (a study prefix can spell one)."""
    padded = f"-{setup}-"
    ends = [padded.find(s) + len(s) - 1 for _, spellings in dash_spellings("models") for s in spellings if s in padded]
    return padded[min(ends) :] if ends else ""


@functools.lru_cache(maxsize=1, typed=True)
def packet_spellings() -> tuple[tuple[str, str], ...]:
    """``(packet, dash-bounded spelling)`` for every packet and packet alias, longest spelling first."""
    aliases = aliases_of("packets")
    rows = [(alias, target) for alias, target in aliases.items() if target]
    rows += [(packet, packet) for packet in order("packets") if packet]
    return tuple((target, f"-{spelling}-") for spelling, target in sorted(rows, key=lambda row: -len(row[0])))


def packet_of(setup: str, unknown: str = "") -> str:
    """The packet a setup name carries after its model token; ``unknown`` when none (the caller decides whether that
    is the control). A last resort, like :func:`model_of`."""
    suffix = setup_suffix(setup)
    for packet, spelling in packet_spellings():
        if spelling in suffix:
            neutral = spelling.strip("-")
            if neutral in OLD_GPU_SPELLINGS and language_of(setup) in OLD_GPU_LANGUAGES:
                return OLD_GPU_SPELLINGS[neutral]
            return packet
    return unknown


#: The most characters a manifest's ``short-name`` may hold (a rotated tick on a 40-kernel axis).
SHORT_NAME_MAX: int = 14


@functools.lru_cache(maxsize=1, typed=True)
def manifest_names() -> tuple[Names, Names]:
    """``(names, short_names)`` keyed by kernel name, from ONE light YAML pass; an unparseable manifest is left out
    (its axis label is its stem)."""
    found: Names = {}
    short: Names = {}
    for key in spec.KERNELS:
        path = spec.KERNELS[key]
        kernel = kernel_stem(key)
        try:
            raw = spec_parse.load_yaml(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 -- a broken manifest just keeps its stem on the axis
            continue
        title = raw.get("name")
        if isinstance(title, str) and title:
            found[kernel] = title
        abbreviated = raw.get("short-name")
        if isinstance(abbreviated, str) and abbreviated:
            short[kernel] = abbreviated
    return found, short


def kernel_names() -> Names:
    """``short_name -> the manifest's own ``name``, for every benchmark in the corpus (the kernel-axis labels)."""
    return manifest_names()[0]


def kernel_display_name(kernel: str) -> str:
    """The kernel-axis name for ``kernel`` (a manifest short_name); falls back to the identifier unchanged."""
    return kernel_names().get(str(kernel), str(kernel))


def kernel_short_display_name(kernel: str) -> str:
    """The manifest's ``short-name`` for a compact axis, else its ``name``."""
    return manifest_names()[1].get(str(kernel), kernel_display_name(kernel))


#: Longest compact name (:func:`kernel_compact_display_name`) on a paper-width per-kernel axis.
COMPACT_NAME_MAX: int = 10

#: A suite prefix a compact name drops.
SUITE_PREFIXES: tuple[str, ...] = ("TSVC ",)

#: Compact names for kernels whose short name exceeds :data:`COMPACT_NAME_MAX`. DISPLAY ONLY.
COMPACT_NAMES: dict[str, str] = {
    "argmax_with_index": "Argmax",
    "ext_break_capture": "Early Brk",
    "ext_war_unit": "WAR Unit",
    "fuse_diamond": "Diamond",
    "fuse_move_ifs": "Hoist Ifs",
    "fuse_stencil_through_transient": "Stencil",
    "quasi_affine_reduce_odd": "Quasi-Aff",
    "scan_affine_decay": "Aff. Scan",
    "scatter_accum_dup": "Scatter",
    "segment_reduce_ragged": "Ragged",
    "versioned_distance_update": "Dist Upd",
    "wf_diff_skew": "Wave Skew",
    "wf_triangular": "Tri Wave",
    # LLR kernels on the LLR-wide CPF vs source figure (CPF paper, 11-24).
    "argmax_value": "Argmax Val",
    "argmin_value": "Argmin Val",
    "column_scan_nlev_nproma": "ColScan LN",
    "column_scan_nproma_nlev": "ColScan NL",
    "cond_reduce_guarded_quotient": "Guard Quot",
    "cond_reduce_guarded_window": "Guard Win",
    "cond_reduce_sym": "Cond Red.",
    "config_select_branch": "Cfg Branch",
    "disjoint_halves_gather": "Halves Gth",
    "ecrad_clamped_reduction": "Clamp Red.",
    "ext_break_post_body": "Brk Post",
    "ext_floordiv_offset": "FloorDiv",
    "ext_floordiv_offset_m": "FloorDiv M",
    "ext_gather_load": "Gath. Load",
    "ext_modular_wrap": "Mod Wrap",
    "ext_scatter_store": "Scat Store",
    "ext_strided_load_2": "Ld Str 2",
    "ext_strided_load_ssym": "Ld Str K",
    "ext_strided_store_2": "St Str 2",
    "ext_strided_store_ssym": "St Str K",
    "ext_tile_2d_sym": "Tile2D K",
    "ext_unrolled_counter_sum": "Unr. Count",
    "fission_dep_const_offset": "Fis Dep C",
    "fission_dep_sym_offset": "Fis Dep K",
    "fission_dep_then_indep": "Fis Dep+In",
    "fission_gather_2body": "Fis Gath.",
    "fission_indep_2body": "Fis Indep",
    "fission_scatter_2body": "Fis Scat.",
    "fuse_physics_into_scan": "Phys Scan",
    "guarded_dep_affine_split": "Guard Aff.",
    "halo_broadcast": "Halo Bcast",
    "heat3d_tiled_const": "Heat3D C",
    "heat3d_tiled_sym": "Heat3D K",
    "indirect_gather_3nbr": "Gath. 3Nbr",
    "jacobi2d_double_tiled_const": "J2D 2Til C",
    "jacobi2d_double_tiled_sym": "J2D 2Til K",
    "jacobi2d_tiled_const": "J2D Til C",
    "jacobi2d_tiled_sym": "J2D Til K",
    "jacobi_2d_tile_2lvl_too_big": "J2D Big2L",
    "jacobi_2d_tile_4lvl_silly": "J2D 4Lvl",
    "jacobi_2d_tile_swapped_dims": "J2D Swap",
    "jacobi_2d_tile_w7": "J2D W7",
    "loop_to_map_disjoint_strided": "L2M Disj.",
    "loop_to_map_overlap_seq": "L2M Ovlp",
    "loop_to_map_threshold_gather": "L2M Thresh",
    "masked_store_const": "Mask St C",
    "masked_store_sym": "Mask St K",
    "mat_scaled_add": "Mat Sc Add",
    "move_if_data_dep_nest": "Move If",
    "quasi_affine_floor_div_scatter": "QA FDiv Sc",
    "quasi_affine_mod_k_stripe": "QA Mod K",
    "quasi_affine_pairwise_sum": "QA Pair",
    "quasi_affine_reduce_even": "QA Even",
    "reduce_inner_carry": "Inr Carry",
    "reroll_gather": "Reroll Gth",
    "reroll_saxpy7": "Reroll AX7",
    "safety_column_stencil": "Col Stncl",
    "safety_map_of_scans": "Map Scans",
    "scan_levels_k1": "Lvl Scan 1",
    "scan_levels_k32": "Lvl Scan32",
    "scan_levels_k4": "Lvl Scan 4",
    "scan_multi_5carry": "Scan 5Car",
    "scan_multi_carry": "Scan MCar",
    "scan_strided_2": "Scan Str 2",
    "scan_strided_sym": "Scan Str K",
    "thomas_solve": "Thomas",
    "transc_log_sincos_sum": "Log SinCos",
    "twin_reduction_shared_stencil": "Twin Red.",
    "unroll_body_plus_remainder": "Unr. Rem.",
    "unroll_partial_5_then_12": "Unr. 5+12",
    "unroll_reduction_11_accs": "Unr. 11Acc",
    "unrolled_dense": "Unr. Dense",
    "unrolled_indirect": "Unr. Indir",
    "unrolled_unit_step2": "Unr. Step2",
    "vertical_flux_prefix_scan": "Flux Scan",
    "wavefront_2d": "Wave 2D",
    "wf_north_west": "Wave NW",
    # CPF spelling families (cpf-workspace experiments/E5-spellings), not bench kernels.
    "add_one": "Add One",
    "gather_saxpy": "Gath. AXPY",
    "half_shift_add": "Half Shift",
    "heat3d_tiled_sweep": "Heat3D",
    "indirect_add": "Indir. Add",
    "jacobi2d_sweep_copy": "J2D Copy",
    "jacobi2d_tiled_sweep": "J2D Tiled",
    "jacobi2d_two_sweeps": "J2D Two",
    "masked_copy": "Mask Copy",
    "saxpy": "SAXPY",
    "scale_by_two": "Scale x2",
    "scatter": "Scatter",
    "shift_add": "Shift Add",
    "stride2_recurrence": "Str2 Rec.",
    "strided_load": "Str. Load",
    "strided_store": "Str. Store",
    "sum": "Sum",
}


def kernel_compact_display_name(kernel: str) -> str:
    """The kernel's name for a paper-width axis: :data:`COMPACT_NAMES` where one is set, else its
    short name without a :data:`SUITE_PREFIXES` prefix (``TSVC s2710`` -> ``s2710``)."""
    if str(kernel) in COMPACT_NAMES:
        return COMPACT_NAMES[str(kernel)]
    name = kernel_short_display_name(kernel)
    return next((name.removeprefix(prefix) for prefix in SUITE_PREFIXES if name.startswith(prefix)), name)


def language_name(language: str) -> str:
    """The display spelling of a language. Unknown ones pass through unchanged."""
    key = canonical("languages", str(language).lower())
    return names("languages").get(key, str(language))


#: What a GPU C setup delivered (recorded language ``c``, written as ``#pragma omp target``). DISPLAY ONLY.
OFFLOAD_DELIVERY_NAME: str = "OpenMP Offload"

#: The setup-name token those setups carry, for a caller holding a name and no device column.
OFFLOAD_SETUP_TOKEN: str = "-c-openmp-"


def setup_delivery_name(setup: str) -> str:
    """The display spelling of what a setup DELIVERED, from its NAME: its language, except a GPU C setup
    (:data:`OFFLOAD_SETUP_TOKEN`), which is :data:`OFFLOAD_DELIVERY_NAME`."""
    name = str(setup)
    if OFFLOAD_SETUP_TOKEN in f"-{name}-":
        return OFFLOAD_DELIVERY_NAME
    return language_name(language_of(name))


def framework_name(framework: str) -> str:
    """The display spelling of a compiler or framework through its alias (``c-autopar`` and ``cc_autopar`` agree)."""
    key = canonical("frameworks", str(framework).lower())
    return names("frameworks").get(key, str(framework))


def harness_name(harness: str) -> str:
    """The display spelling of an agent harness. Unknown ones pass through unchanged."""
    return names("harnesses").get(str(harness).lower(), str(harness))
