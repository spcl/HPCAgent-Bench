# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parsing the parts of a kernel manifest: presets, layouts, array initializers, config knobs and their constraints."""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast

import yaml
from pydantic import BaseModel, ConfigDict, TypeAdapter

#: The loader :func:`load_yaml` parses manifests with: libyaml's ``CSafeLoader`` (the YAML 1.1 safe subset, ~8x
#: faster than ``SafeLoader``), which every PyYAML wheel ships.
from yaml import CSafeLoader as MANIFEST_LOADER  # noqa: N814 -- the module's loader constant

from hpcagent_bench import config, fuzz, manifest_schema
from hpcagent_bench import dtypes as dtype_registry
from hpcagent_bench.categories import Preset, Track
from hpcagent_bench.fuzz import FuzzValue, safe_eval
from hpcagent_bench.manifest_schema import Value
from hpcagent_bench.support.distributions import domain as domain_mod
from hpcagent_bench.support.helpers.sparse.abi import (
    BLOCK_FORMAT,
    DEFAULT_FORMAT,
    FORMATS,
    INDEX_DTYPE,
    MASK_DTYPE,
    PADDED_FORMATS,
    LayoutBuffer,
    layout_buffers,
)

__all__ = [
    "ARRAY_ENTRY_KEYS",
    "CONFIG_SELECTS",
    "DEFAULT_FAN_AXES",
    "DEFAULT_FUZZ_ANCHOR",
    "FUZZ_SUFFIX",
    "RUNGS",
    "SPARSE_RANK",
    "SUPPORTED_DWARFS",
    "TRACK_DATATYPE_TRACK",
    "ArrayEntry",
    "ConfigKnob",
    "ConfigRow",
    "InitSpec",
    "LayoutChoice",
    "PresetTable",
    "PresetToken",
    "SparseBuffer",
    "SparseConfiguration",
    "SparseLayout",
    "SparseLayoutVariant",
    "as_block",
    "as_list",
    "as_tuple",
    "as_value",
    "bsr_block_sizes",
    "buffer_dtype",
    "config_product",
    "constraint_holds",
    "declares_storage_precision",
    "init_arrays_raw",
    "layout_configurations",
    "load_yaml",
    "parse_config_knob",
    "parse_config_list",
    "parse_layouts",
    "parse_one_layout",
    "parse_preset",
    "preset_arg",
    "resolve_preset",
    "rounding_scale_of",
    "scale_axes_of",
    "sparse_alignment_constraints",
    "track_datatype",
    "validate_constraints",
    "value_of",
]

#: One complete config: every ``config:`` symbol bound to one value (what ``constraints:`` are evaluated over).
ConfigRow = dict[str, FuzzValue]

#: ``{preset: {symbol: value}}``, the ``parameters:`` size table; ``fuzzed`` holds fuzz specs, hence ``FuzzValue``.
PresetTable = dict[str, dict[str, FuzzValue]]

#: One array declaration as a manifest's ``args`` spells it: a bare shape string, or a mapping.
ArrayEntry = str | dict[str, str | bool | domain_mod.RawDomain]

#: The sparse FORMAT one configuration emits an array in.
LayoutChoice = str


def as_block(raw: object) -> dict[str, object]:
    """One YAML mapping keyed by text, its values still ``object`` (YAML 1.1 reads ``on`` as a bool, so keys are
    forced to text); a non-mapping reads as empty (the manifest schema rejects one)."""
    return {str(k): v for k, v in cast("dict[object, object]", raw).items()} if isinstance(raw, dict) else {}


def as_list(raw: object) -> list[object]:
    """One YAML sequence, with the weakest TRUE statement about its members (see :func:`as_block`)."""
    return cast("list[object]", raw) if isinstance(raw, list) else []


def as_tuple(result: object) -> tuple[Any, ...]:
    """A reference or ``make_inputs`` return value as a tuple of outputs (a single tensor is one output)."""
    return tuple(cast("list[Any]", result)) if isinstance(result, (tuple, list)) else (result,)


def as_value(raw: object) -> "FuzzValue | None":
    """One parsed node as a declared value, or ``None`` (a YAML null, a timestamp); mappings and sequences pass
    whole and are narrowed where read."""
    if isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, (dict, list, tuple)):
        return cast("FuzzValue", raw)
    return None


def value_of(raw: object, field_name: str, source: str) -> FuzzValue:
    """One declared value; a node outside the vocabulary is a load error naming the field."""
    value = as_value(raw)
    if value is None:
        raise ValueError(f"{source}: {field_name}: expected a scalar, a list, or a mapping (got {type(raw).__name__})")
    return value


#: A manifest document before validation: a mapping of text keys to the YAML nodes as parsed.
RAW_MANIFEST: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])


def load_yaml(text: str) -> dict[str, object]:
    """The manifest in ``text`` as ``{field: unconverted value}`` (libyaml where available); a document that is not
    a mapping of text keys raises a ValidationError."""
    return RAW_MANIFEST.validate_python(yaml.load(text, Loader=MANIFEST_LOADER))


#: The SIZE RUNGS: the presets that name a fixed size (what ``+fuzz`` can attach to).
RUNGS: tuple[Preset, ...] = tuple(p for p in Preset if p.is_rung)

#: The track whose kernels take a configured datatype (``ml.datatype``).
TRACK_DATATYPE_TRACK = Track.MACHINE_LEARNING


def declares_storage_precision(allowed_precisions: tuple[str, ...]) -> bool:
    """Whether a kernel allows exactly one precision and it is storage-only (``bf16``): it crosses the ABI in it."""
    return len(allowed_precisions) == 1 and dtype_registry.is_storage_only(allowed_precisions[0])


def track_datatype(track: Track, allowed_precisions: tuple[str, ...]) -> str:
    """The datatype a ``track`` kernel is graded in by its track: ``ml.datatype`` for an ML kernel without a storage
    precision of its own, else ``""``."""
    if track is not TRACK_DATATYPE_TRACK or declares_storage_precision(allowed_precisions):
        return ""
    return config.current().ml.datatype


#: The one preset MODIFIER: ``<rung>+fuzz`` samples sizes around ``<rung>``.
FUZZ_SUFFIX = "fuzz"

#: What a bare ``fuzzed`` token anchors on: XL, the production shape.
DEFAULT_FUZZ_ANCHOR = Preset.XL


class PresetToken(NamedTuple):
    """A parsed preset token: the base preset, the pinned fuzz seed, and the rung fuzzing draws around."""

    base: Preset
    seed: int | None
    anchor: Preset


def parse_preset(preset: str) -> PresetToken:
    """Split a preset token: ``M`` -> ``("M", None, "M")``, ``M+fuzz:42`` -> ``("fuzzed", 42, "M")``; bare ``fuzzed``
    means ``XL+fuzz``.

    :param preset: the preset token.
    :return: ``(base, seed, anchor)``.
    :raises ValueError: on an unknown rung or a bad seed."""
    head, sep, rest = preset.partition(":")
    rung, plus, suffix = head.partition("+")
    if plus:
        if suffix != FUZZ_SUFFIX:
            raise ValueError(f"unknown preset modifier {suffix!r} in {preset!r}; only '+{FUZZ_SUFFIX}' exists")
        anchor = next((p for p in RUNGS if p.text == rung), None)
        if anchor is None:
            rungs = ", ".join(p.text for p in RUNGS)
            raise ValueError(f"'+{FUZZ_SUFFIX}' attaches to a size rung; got {rung!r}, choose from {rungs}")
        base = Preset.FUZZED
    else:
        base = Preset.parse(head)
        anchor = DEFAULT_FUZZ_ANCHOR if base is Preset.FUZZED else base
    if not sep:
        return PresetToken(base, None, anchor)
    if base is not Preset.FUZZED:
        raise ValueError(f"only a fuzzed preset takes a ':seed' suffix (got {preset!r})")
    try:
        seed = int(rest)
    except ValueError:
        raise ValueError(f"fuzzed seed must be an integer (got {rest!r})") from None
    if seed < 0:
        # The seed is the base of every draw (fuzz.base_seed); numpy's Generator refuses a negative one,
        # so a bad seed must fail at the token, not at the first draw.
        raise ValueError(f"fuzzed seed must be a non-negative integer (got {rest!r})")
    return PresetToken(base, seed, anchor)


def preset_arg(preset: str) -> str:
    """argparse ``type`` that validates a preset token (``fuzzed:42`` included) and returns it unchanged."""
    parse_preset(preset)
    return preset


def resolve_preset(preset: str) -> Preset:
    """Parse a preset token, set (or clear) its seed and anchor overrides on every call, and return the base preset."""
    base, seed, anchor = parse_preset(preset)
    if seed is None:
        config.clear_override(fuzz.PRESET_SEED_KEY)
    else:
        config.set_override(fuzz.PRESET_SEED_KEY, seed)
    config.set_override("fuzz.anchor", anchor)
    return base


def parse_one_layout(arr_name: str, entry: manifest_schema.LayoutEntry, source: str) -> "SparseLayout":
    """One ``layouts.<A>`` entry: the logical extents, the count symbol, the offered formats."""
    base = f"layouts.{arr_name}"
    logical_shape = tuple(entry.logical_shape)
    if len(logical_shape) != SPARSE_RANK:
        raise ValueError(f"{source}: {base}.logical_shape must name {SPARSE_RANK} extents (rows, cols)")
    nnz = entry.nnz
    if not nnz:
        raise ValueError(
            f"{source}: {base}.nnz must name the size symbol counting {arr_name}'s stored entries "
            f"(or spell that count as an expression of the sizes)"
        )
    offered = tuple(entry.offered or ()) or FORMATS
    bad = sorted(set(offered) - set(FORMATS))
    if bad or len(set(offered)) != len(offered):
        raise ValueError(f"{source}: {base}.offered must list distinct formats from {list(FORMATS)}; got {offered}")
    default = entry.default or DEFAULT_FORMAT
    if default not in offered or default == BLOCK_FORMAT or default in PADDED_FORMATS:
        raise ValueError(
            f"{source}: {base}.default {default!r} must be an offered format that needs no block size "
            f"and stores no padding (csr, csc or coo); offered: {list(offered)}"
        )
    dtype = entry.dtype or "float64"
    pattern = bool(entry.pattern)
    rows, cols = logical_shape
    variants = {
        fmt: SparseLayoutVariant(
            format=fmt,
            buffers=tuple(
                SparseBuffer(role=buf.role, name=buf.name, shape=buf.shape, dtype=buffer_dtype(buf, dtype))
                for buf in layout_buffers(fmt, arr_name, rows, cols, nnz, pattern)
            ),
        )
        # The default first: the binding, the emitter and every baseline read the first variant.
        for fmt in (default, *(f for f in offered if f != default))
    }
    return SparseLayout(
        logical_shape=logical_shape,
        default_dtype=dtype,
        variants=variants,
        nnz=nnz,
        offered=offered,
        default=default,
        pattern=pattern,
    )


def buffer_dtype(buf: LayoutBuffer, dtype: str) -> str:
    """An index buffer is int64, a pattern mask uint8, a value buffer the array's dtype."""
    if buf.index:
        return INDEX_DTYPE
    return MASK_DTYPE if buf.mask else dtype


def parse_layouts(entries: Mapping[str, manifest_schema.LayoutEntry], source: str) -> dict[str, "SparseLayout"]:
    """Parse the ``layouts`` block: every logical sparse array (``logical_shape``, ``nnz``, ``offered``,
    ``default``); buffers derive from ``FORMAT_SPECS``, and all arrays must agree on the default."""
    layouts = {name: parse_one_layout(name, entry, source) for name, entry in entries.items()}
    defaults = sorted({lay.default for lay in layouts.values()})
    if len(defaults) > 1:
        raise ValueError(f"{source}: the sparse arrays of one kernel share one default format; got {defaults}")
    return layouts


def layout_configurations(layouts: dict[str, "SparseLayout"]) -> dict[str, "SparseConfiguration"]:
    """``{format: {array: format}}`` for every format all sparse arrays offer, the default first (one per format)."""
    first = next(iter(layouts.values()))
    common = [fmt for fmt in first.variants if all(fmt in lay.variants for lay in layouts.values())]
    return {fmt: SparseConfiguration(arrays=dict.fromkeys(layouts, fmt)) for fmt in common}


def sparse_alignment_constraints(layouts: dict[str, "SparseLayout"]) -> tuple[str, ...]:
    """``N % q == 0`` for every logical extent of a bsr-offering array (``q`` the lcm of the block sizes)."""
    quantum = math.lcm(*bsr_block_sizes())
    symbols = {
        token
        for lay in layouts.values()
        if BLOCK_FORMAT in lay.variants
        for token in lay.logical_shape
        if token.isidentifier()
    }
    return tuple(f"{sym} % {quantum} == 0" for sym in sorted(symbols)) if quantum > 1 else ()


def bsr_block_sizes() -> tuple[int, ...]:
    """The block edges a bsr request may name (``sparse.bsr_block_sizes``)."""
    return config.current().sparse.bsr_block_sizes


@dataclass(frozen=True, slots=True)
class InitSpec:
    """The ``init`` block of a manifest: how a kernel's inputs are generated (rules: ``docs/extending/benchmark.md``,
    "Input data"). Inputs and reference outputs must be finite and bounded for every draw, and the 6 timed draws must
    differ; a fallback ``initialize`` must accept ``perturbation`` (or an ``rng``).

    :ivar func_name: :data:`INITIALIZER` when ``<module>.py`` defines it, else empty (derived, never declared).
    :ivar input_args: Names passed into ``initialize``.
    :ivar output_args: Names returned from ``initialize``, in unpack order.
    :ivar shapes: ``{name: shape expression}`` over the kernel's parameters.
    :ivar scalars: ``{name: value}`` defaults at the run dtype.
    """

    func_name: str
    input_args: tuple[str, ...]
    output_args: tuple[str, ...]
    shapes: dict[str, str] = field(default_factory=dict[str, str])
    scalars: dict[str, float] = field(default_factory=dict[str, float])
    #: Compile-time sizes ``shapes`` reference that the ABI never passes (emitted as constants).
    constants: dict[str, int] = field(default_factory=dict[str, int])
    #: Per-array FIXED dtypes (integer index arrays), overriding the precision sweep.
    dtypes: dict[str, str] = field(default_factory=dict[str, str])
    #: Per-array distribution overrides from each ``args`` entry's ``dist``.
    dists: dict[str, str] = field(default_factory=dict[str, str])
    #: ``{array -> value domain}`` the kernel is DEFINED on; every distribution is folded onto it.
    domains: dict[str, domain_mod.RawDomain] = field(default_factory=dict[str, domain_mod.RawDomain])
    #: Arrays whose ELEMENTS are subscripts (``index_array: true``), rebased at the ABI per consuming language.
    #: Declared, never inferred: a wrong guess shifts every gathered element by one.
    index_arrays: frozenset[str] = frozenset()
    #: ``{array -> (gain, (out axis, in axis))}`` of layer weights drawn at a fan bound (``weight_init``).
    weight_inits: dict[str, tuple[str, tuple[int, int]]] = field(default_factory=dict[str, tuple[str, tuple[int, int]]])
    #: Arrays the held-out away-from-zero draw keeps as their initializer drew them (``keep_draw: true``).
    keep_draw: frozenset[str] = frozenset()
    #: Declared floor, in bytes, for scratch this kernel's ``init`` needs (``init.workspace.bytes``); None if omitted.
    workspace_bytes: int | None = None
    #: ``{scenario name -> description}``: named physical input conditions; seed ``s`` uses scenario
    #: ``s % len(scenarios)``.
    scenarios: dict[str, str] = field(default_factory=dict[str, str])
    #: ``{scenario name -> layout labels}`` it is offered in; an input whose scenario lacks the requested layout
    #: fails the kernel. Empty: every scenario serves every layout.
    scenario_layouts: dict[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    #: ``init.revalue``: the function redrawing a sparse matrix's values on its pattern, ``revalue(A, rng) -> A'``.
    revalue: str = ""


#: A logical sparse array is a matrix: rows and columns.
SPARSE_RANK = 2

#: Closed set of HPC dwarf tags (Berkeley "13 dwarfs"); a kernel carries exactly one.
SUPPORTED_DWARFS = frozenset(
    {
        "dense_linear_algebra",
        "sparse_linear_algebra",
        "spectral_methods",
        "n_body_methods",
        "structured_grids",
        "unstructured_grids",
        "map_reduce",
        "combinational_logic",
        "graph_traversal",
        "dynamic_programming",
        "backtrack_branch_bound",
        "graphical_models",
        "finite_state_machine",
    }
)

#: Everything one array declaration may carry; a key outside this set is a load error.
ARRAY_ENTRY_KEYS = frozenset(
    {"shape", "dtype", "dist", "domain", "index_array", "weight_init", "fan_axes", "keep_draw"}
)

#: A layer weight's ``(out, in)`` axes when it declares none: ``torch.nn.init``'s ``(out, in, *receptive field)``.
DEFAULT_FAN_AXES = (0, 1)


def init_arrays_raw(init: "InitSpec") -> dict[str, ArrayEntry]:
    """``init.arrays`` as a manifest spells it, rebuilt from the per-property maps: the exact inverse of the parse
    loop in :meth:`BenchSpec.from_dict` (bench_info must emit the declaration surface)."""
    out: dict[str, ArrayEntry] = {}
    for name, shape in init.shapes.items():
        entry: dict[str, str | bool | domain_mod.RawDomain] = {"shape": shape}
        if name in init.dtypes:
            entry["dtype"] = init.dtypes[name]
        if name in init.dists:
            entry["dist"] = init.dists[name]
        if name in init.domains:
            entry["domain"] = init.domains[name]
        if name in init.index_arrays:
            entry["index_array"] = True
        if name in init.weight_inits:
            gain, axes = init.weight_inits[name]
            entry["weight_init"] = gain
            if axes != DEFAULT_FAN_AXES:
                entry["fan_axes"] = list(axes)
        if name in init.keep_draw:
            entry["keep_draw"] = True
        out[name] = shape if len(entry) == 1 else entry
    return out


#: What kind of execution-path decision a ``config:`` knob makes (descriptive; a closed set catches typos).
CONFIG_SELECTS = frozenset({"branch", "tile", "iteration", "tolerance", "seed", "physical"})


class ConfigKnob(BaseModel):
    """One execution-path selector under ``config:`` (branch flag, tile size, iteration cap); NEVER scaled by a size
    preset. Exactly one of ``domain`` (fuzzable) and ``value`` (pinned) is set; ``selects`` is optional."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    domain: tuple[Value, ...] | None = None
    value: Value | None = None
    selects: str | None = None

    @property
    def representative(self) -> FuzzValue:
        """The value standing in for this knob in ``parameters`` and constraints: ``value``, else the first entry."""
        if self.domain is not None:
            return self.domain[0]
        if self.value is None:
            raise ValueError("a config knob declares a 'domain' or a 'value'; this one declares neither")
        return self.value


def parse_config_knob(entry: manifest_schema.ConfigKnobEntry, kernel: str, sym: str, source: str) -> ConfigKnob:
    """Validate one ``config:`` entry: exactly one of ``domain:`` and ``value:``, a known ``selects:``."""
    has_domain = bool(entry.domain)
    has_value = entry.value is not None
    if has_domain and has_value:
        raise ValueError(
            f"{source}: {kernel}: config.{sym} declares both 'domain' and 'value' -- exactly "
            f"one is required ('domain' makes it a fuzzable axis, 'value' pins it)"
        )
    if not has_domain and not has_value:
        raise ValueError(
            f"{source}: {kernel}: config.{sym} declares neither 'domain' (non-empty list) nor "
            f"'value' (scalar) -- exactly one is required"
        )
    if entry.selects is not None and entry.selects not in CONFIG_SELECTS:
        raise ValueError(
            f"{source}: {kernel}: config.{sym}.selects {entry.selects!r} is not one of {sorted(CONFIG_SELECTS)}"
        )
    return ConfigKnob(domain=tuple(entry.domain) if entry.domain else None, value=entry.value, selects=entry.selects)


def parse_config_list(rows: list[dict[str, manifest_schema.Scalar]], kernel: str, source: str) -> tuple[ConfigRow, ...]:
    """Validate the CURATED ``config:`` list of complete configs; every row declares the SAME key set."""
    if not rows:
        raise ValueError(
            f"{source}: {kernel}: 'config' is an empty list; declare at least one config, or drop the block"
        )
    for i, row in enumerate(rows):
        if not row:
            raise ValueError(f"{source}: {kernel}: config[{i}] must be a non-empty mapping of symbol -> scalar")
    keys = frozenset(rows[0])
    diverged = [i for i, row in enumerate(rows) if frozenset(row) != keys]
    if diverged:
        raise ValueError(
            f"{source}: {kernel}: every curated config must declare the same symbols; "
            f"config[0] declares {sorted(keys)} but config[{diverged[0]}] declares "
            f"{sorted(rows[diverged[0]])}"
        )
    return tuple(dict[str, FuzzValue](row) for row in rows)


def config_product(knobs: dict[str, ConfigKnob], constraints: tuple[str, ...]) -> tuple[ConfigRow, ...]:
    """Enumerate the mapping composition: ``domain:`` axes crossed, ``value:`` knobs pinned, ``constraints:``
    filtering rows."""
    axes = [(sym, knob.domain) for sym, knob in knobs.items() if knob.domain is not None]
    pinned: ConfigRow = {sym: knob.representative for sym, knob in knobs.items() if knob.domain is None}
    if not axes:
        return (dict(pinned),) if pinned else ()
    names = [axis[0] for axis in axes]
    rows: list[ConfigRow] = [
        {**pinned, **dict(zip(names, combo, strict=False))} for combo in itertools.product(*(axis[1] for axis in axes))
    ]
    # A constraint naming an unbound symbol (a size) is a cross-preset invariant, checked by validate_constraints.
    return tuple(row for row in rows if all(constraint_holds(expr, row) for expr in constraints))


def constraint_holds(expr: str, row: ConfigRow) -> bool:
    """``expr`` evaluated over one config row; True when the row does not bind every name it uses."""
    try:
        return bool(safe_eval(expr, row))
    except NameError:
        return True


def scale_axes_of(
    axes: tuple[str, ...], parameters: PresetTable, config_syms: set[str], source: str
) -> tuple[str, ...]:
    """The manifest's ``scale_axes``: size symbols the XL rung declares, never ``config:`` knobs."""
    xl = parameters.get(Preset.XL.text, {})
    bad = [
        name
        for name in axes
        if name in config_syms or not isinstance(xl.get(name), int) or isinstance(xl.get(name), bool) or xl[name] <= 0  # type: ignore[operator]
    ]
    if bad:
        raise ValueError(f"{source}: scale_axes {bad} are not positive integer size symbols of the XL rung")
    return axes


def rounding_scale_of(
    entries: list[manifest_schema.RoundingScale], output_args: tuple[str, ...], source: str
) -> tuple[manifest_schema.RoundingScale, ...]:
    """The manifest's ``rounding_scale``: each output in at most one entry, every name an output (sources may name
    only outputs for now)."""
    scaled = [name for entry in entries for name in entry.outputs]
    if bad := sorted((set(scaled) | {name for entry in entries for name in entry.sources}) - set(output_args)):
        raise ValueError(f"{source}: rounding_scale names {bad}, which are not outputs")
    if len(scaled) != len(set(scaled)):
        raise ValueError(f"{source}: rounding_scale lists an output in more than one entry")
    return tuple(entries)


def validate_constraints(constraints: tuple[str, ...], parameters_view: PresetTable, kernel: str, source: str) -> None:
    """Reject at LOAD any ``constraints:`` expression false at, or naming a symbol undeclared in, a CONCRETE preset
    (``fuzz.safe_eval``); ``fuzzed`` is checked per draw by the fuzzer instead."""
    for preset, names in parameters_view.items():
        if preset == Preset.FUZZED.text:
            continue
        for expr in constraints:
            try:
                ok = safe_eval(expr, names)
            except NameError as exc:
                raise ValueError(
                    f"{source}: {kernel}: constraint {expr!r} references undeclared name "
                    f"{exc} (preset {preset!r}); every name must be a 'parameters' "
                    f"or 'config' symbol"
                ) from exc
            if not ok:
                raise ValueError(
                    f"{source}: {kernel}: constraint {expr!r} is violated at preset {preset!r} (values: {names})"
                )


@dataclass(frozen=True, slots=True)
class SparseBuffer:
    """One physical buffer of a sparse-layout variant: its ``role``, emitted ``name``, symbolic ``shape`` and
    numpy ``dtype``."""

    role: str
    name: str
    shape: tuple[str, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class SparseLayoutVariant:
    """One sparse-format variant of a logical array: the physical buffers the format expands it into."""

    format: str
    buffers: tuple[SparseBuffer, ...]


@dataclass(frozen=True, slots=True)
class SparseLayout:
    """One logical sparse array (a ``layouts.<A>`` entry) and the formats it is offered in.

    ``variants`` derive from ``FORMAT_SPECS`` (default first); ``nnz`` is bound to the generated matrix's count;
    ``pattern`` marks a boolean matrix (no value buffer)."""

    logical_shape: tuple[str, ...]
    default_dtype: str
    variants: dict[str, SparseLayoutVariant] = field(default_factory=dict[str, SparseLayoutVariant])
    nnz: str = "nnz"
    offered: tuple[str, ...] = FORMATS
    default: str = DEFAULT_FORMAT
    pattern: bool = False


@dataclass(frozen=True, slots=True)
class SparseConfiguration:
    """One {logical-array -> format} mapping that yields one emit file (one per offered format)."""

    arrays: dict[str, LayoutChoice]
