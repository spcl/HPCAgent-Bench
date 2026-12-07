# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kernel's canonical SDFG, produced once per (generated program, dace commit, precision, target, ``DACE_*`` env,
this module's bytes) and cached; a hit and a fresh entry are both loaded from the stored ``canonical.sdfgz``."""

import importlib
import importlib.util
import os
import pathlib
import re
import tempfile
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from importlib import metadata
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple

import pydantic

from hpcagent_bench import array_facts, config, framework_cache, modules, paths, phase_clock
from hpcagent_bench.cache_files import file_sha256, sha256_hex
from hpcagent_bench.cpf import cache as cpf_cache
from hpcagent_bench.cpf.cache import RenderVerdict, Role, Target
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.support.bindings.contract import binding_from_spec
from hpcagent_bench.translators.numpyto_common.emit_io import generated_text, is_override
from hpcagent_bench.translators.numpyto_common.naming import fptype_tag

__all__ = [
    "DACE_PATH_VARIABLES",
    "IMPL_POSTFIXES",
    "PARSE_SIMPLIFY",
    "DirInfo",
    "DirectUrl",
    "RenderFailure",
    "VcsInfo",
    "bind_precision",
    "canonical_key",
    "canonical_sdfg",
    "canonicalize_for",
    "column_key",
    "commit_of",
    "dace_commit",
    "dace_environment",
    "emit_program",
    "entry_program_name",
    "failure",
    "fold_closure_arrays",
    "parse_kernel",
    "parse_program",
    "produce",
    "program_name",
    "program_sha256",
    "resolve_program",
]

if TYPE_CHECKING:
    from dace import SDFG
    from dace.frontend.python.parser import DaceProgram

#: Postfixes a generated impl's stem carries over its ``@dace.program`` name, LONGEST first.
IMPL_POSTFIXES = ("_dace_gpu", "_dace_cpu", "_dace")

#: ``DACE_*`` variables that name locations rather than behaviour, left out of every key.
DACE_PATH_VARIABLES = frozenset({"DACE_default_build_folder", "DACE_BUILD_CACHE_DIR"})


def program_name(path: pathlib.Path) -> str:
    """The ``@dace.program`` name a generated impl file is expected to define."""
    for postfix in IMPL_POSTFIXES:
        if path.stem.endswith(postfix):
            return path.stem[: -len(postfix)]
    return path.stem


def resolve_program(module: ModuleType, path: pathlib.Path, entry: str = "") -> "DaceProgram | None":
    """The ``DaceProgram`` in ``module`` that is the kernel's ENTRY POINT, or ``None``.

    Tried in order: ``entry`` (the spec's ``func_name``), the file stem, the one public (non-``_``) program, the sole
    program."""
    from dace.frontend.python.parser import DaceProgram  # deferred: dace loads only when a kernel is canonicalized

    programs = {name: value for name, value in modules.members(module).items() if isinstance(value, DaceProgram)}
    chosen = entry_program_name(list(programs), path, entry)
    return None if chosen is None else programs[chosen]


def entry_program_name(names: Sequence[str], path: pathlib.Path, entry: str = "") -> str | None:
    """Which of a generated impl's program ``names`` is the entry, by :func:`resolve_program`'s rule."""
    for name in (entry, program_name(path)):
        if name in names:
            return name
    public = [name for name in names if not name.startswith("_")]
    if len(public) == 1:
        return public[0]
    return names[0] if len(names) == 1 else None


class RenderFailure(NamedTuple):
    """A step that produced nothing: its verdict and why."""

    verdict: RenderVerdict
    error: str = ""


def failure(exc: BaseException) -> RenderFailure:
    """A step that produced nothing, as a verdict: CPF refuses by NotImplementedError and names the construct."""
    if isinstance(exc, NotImplementedError):
        return RenderFailure(RenderVerdict.REFUSED, str(exc)[:400])
    return RenderFailure(RenderVerdict.FAIL, f"{type(exc).__name__}: {exc}"[:400])


class VcsInfo(pydantic.BaseModel):
    """``vcs_info`` of a PEP 610 record: a VCS install's system and the commit it installed."""

    #: A standard's record, written by the installer: the fields this reader does not use are ignored.
    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    vcs: str
    commit_id: str


class DirInfo(pydantic.BaseModel):
    """``dir_info`` of a PEP 610 record: a local directory install, ``editable`` or not."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    editable: bool = False


class DirectUrl(pydantic.BaseModel):
    """A PEP 610 ``direct_url.json`` record: the ``url`` dace was installed from and how (other fields ignored)."""

    model_config = pydantic.ConfigDict(extra="ignore", frozen=True)

    url: str
    vcs_info: VcsInfo | None = None
    dir_info: DirInfo | None = None


def commit_of(record: DirectUrl | Mapping[str, Any]) -> str:
    """The commit a ``direct_url.json`` names: a VCS install's revision, else an editable checkout's HEAD, else ""."""
    direct = DirectUrl.model_validate(record)
    if direct.vcs_info is not None and direct.vcs_info.vcs == "git" and direct.vcs_info.commit_id:
        return direct.vcs_info.commit_id
    if direct.dir_info is not None and direct.dir_info.editable:
        return paths.git_head(pathlib.Path(urllib.parse.urlparse(direct.url).path))
    return ""


#: DaCe extended's distribution, then a developer's DaCe checkout (spcl/dace installs as ``dace``).
DACE_DISTRIBUTIONS = ("dace-extended", "dace")
RELEASED_COMMIT = re.compile(r'^__commit__ = "([0-9a-f]{40})"$', re.MULTILINE)


def installed_dace() -> metadata.Distribution:
    """The installed DaCe: the dace-extended release, else a ``dace`` checkout; PackageNotFoundError when neither."""
    for name in DACE_DISTRIBUTIONS:
        try:
            return metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
    raise metadata.PackageNotFoundError(DACE_DISTRIBUTIONS[0])


def stamped_commit(version_file: pathlib.Path) -> str:
    """The spcl/dace commit a ``dace/version.py`` records as ``__commit__``, or "" when it records none."""
    if not version_file.is_file():
        return ""
    match = RELEASED_COMMIT.search(version_file.read_text())
    return "" if match is None else match.group(1)


def released_commit(dist: metadata.Distribution) -> str:
    """The spcl/dace commit a dace-extended release records as ``dace.__commit__``, or "" (a checkout records none)."""
    return stamped_commit(pathlib.Path(str(dist.locate_file("dace/version.py"))))


def served_dace_commit() -> str:
    """The dace commit a lookup keys on: ``cpf.dace_commit`` when set, else :func:`dace_commit`. A run whose judge
    image holds one dace thus serves the forms rendered and verified at another (a release candidate not yet on
    PyPI); renders still key on the installed dace."""
    return config.current().cpf.dace_commit.strip() or dace_commit()


def pinned_render_refusal() -> str:
    """Why this process must not render: ``cpf.dace_commit`` pins another dace than the one it imports, so a form
    rendered here would key on the imported commit and no lookup (keyed on the pin) would serve it; "" when it may."""
    pin = config.current().cpf.dace_commit
    if not pin:
        return ""
    try:
        imported = dace_commit()
    except RuntimeError as error:
        return f"cpf.dace_commit pins dace {pin[:12]}, and the imported dace names no commit ({error})"
    if pin == imported:
        return ""
    return (
        f"cpf.dace_commit pins dace {pin[:12]}, but this process imports dace {imported[:12]}: a form rendered here "
        f"would never be served; render with dace {pin[:12]} first"
    )


def imported_dace_tree() -> pathlib.Path | None:
    """The folder holding the ``dace`` package ``import dace`` loads when that is not the installed distribution (a
    tree first on ``PYTHONPATH``), else None. Found without importing dace."""
    spec = importlib.util.find_spec("dace")
    if spec is None or spec.origin is None:
        return None
    package = pathlib.Path(spec.origin).resolve().parent
    try:
        installed = pathlib.Path(str(installed_dace().locate_file("dace"))).resolve()
    except metadata.PackageNotFoundError:
        installed = None
    return package.parent if package != installed else None


def imported_dace_checkout() -> pathlib.Path | None:
    """The git checkout ``import dace`` loads from when that is not the installed distribution, else None."""
    root = imported_dace_tree()
    # Only a git checkout whose top is the package's parent: a dace installed into a virtualenv that lies inside some
    # other repository (CI's .venv in this one) is no checkout of dace.
    return root if root is not None and (root / ".git").exists() else None


def dace_commit() -> str:
    """The spcl/dace commit of the DaCe that renders (keys every cache entry and is recorded in each form's
    manifest): a checkout ``import dace`` loads ahead of the installed one names its HEAD, and must be clean; a staged
    tree without ``.git`` names the ``__commit__`` its ``dace/version.py`` records; else the
    installed DaCe's, what a release records or the commit its ``direct_url.json`` names (a git install, or an
    editable checkout's HEAD). Refused when none names one: keyed on the installed release, a render by another tree
    would record a commit that did not produce it."""
    tree = imported_dace_tree()
    if tree is not None and not (tree / ".git").exists():
        # A staged tree (``git archive``) names its commit by the stamp a release writes, never the installed one's
        commit = stamped_commit(tree / "dace" / "version.py")
        if not commit:
            raise RuntimeError(
                f"dace is imported from {tree}, which is no git checkout and records no __commit__ in dace/version.py: "
                "the CPF cache cannot name the commit that renders"
            )
        return commit
    checkout = imported_dace_checkout()
    if checkout is not None:
        head = paths.git_head(checkout)
        if not head or paths.git_dirty(checkout) is not False:
            raise RuntimeError(
                f"dace is imported from {checkout}, which is no clean git checkout: the CPF cache cannot name the "
                "commit that renders"
            )
        return head
    dist = installed_dace()
    record = dist.read_text("direct_url.json")
    commit = released_commit(dist) or (commit_of(DirectUrl.model_validate_json(record)) if record else "")
    if not commit:
        raise RuntimeError("the installed DaCe names no spcl/dace commit; the CPF cache keys on it")
    return commit


def dace_environment() -> dict[str, str]:
    """The ``DACE_*`` settings that change what dace produces."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("DACE_") and k not in DACE_PATH_VARIABLES}


def small_symbols(spec: BenchSpec) -> frozenset[str]:
    """The size symbols the manifest declares small for every configuration (``public.scales``)."""
    return spec.public.small_symbols() if spec.public is not None else frozenset()


def nonnegative_symbols(spec: BenchSpec) -> frozenset[str]:
    """The symbols canonicalize may treat as non-negative: sizes, config knobs and integer scalar arguments, minus
    ``public.negative`` (what the prompt tells the agent)."""
    sizes = {name for preset in spec.parameters.values() for name in preset}
    integer_scalars = {
        arg.name
        for arg in binding_from_spec(spec).args
        if arg.kind == "scalar" and arg.dtype.startswith(("int", "uint"))
    }
    negative = set(spec.public.negative) if spec.public is not None else set()
    return frozenset((sizes | set(spec.config_names) | integer_scalars) - negative)


def positive_symbols(spec: BenchSpec) -> frozenset[str]:
    """The size symbols canonicalize may treat as positive: at least 1 in every preset and over the whole fuzz range,
    minus ``public.negative``."""
    from hpcagent_bench import fuzz
    from hpcagent_bench.spec import fuzz_bounds

    sizes = {name for preset in spec.parameters.values() for name in preset} - spec.config_names
    fuzzed = fuzz.resolve_ranges(spec.parameters, config_names=frozenset(spec.config))
    negative = set(spec.public.negative) if spec.public is not None else set()
    positive = set()
    for name in sizes - negative:
        bounds = [fuzz_bounds(preset[name]) for preset in spec.parameters.values() if name in preset]
        if name in fuzzed:
            bounds.append(fuzz_bounds(fuzzed[name]))
        if all(bound is not None and bound[0] >= 1 for bound in bounds):
            positive.add(name)
    return frozenset(positive)


def canonical_key(
    program_digest: str,
    commit: str,
    precision: str,
    target: Target,
    small: frozenset[str] = frozenset(),
    nonnegative: frozenset[str] = frozenset(),
    positive: frozenset[str] = frozenset(),
    array_facts: list[object] | None = None,
) -> str:
    """The canonical entry of the program whose bytes hash to ``program_digest`` (:func:`program_sha256`) at dace
    ``commit`` for ``target``, keyed on ``small``, ``nonnegative``, ``positive`` and ``array_facts``
    (:func:`hpcagent_bench.array_facts.key`) only when set (so other entries keep their key)."""
    options: dict[str, object] = {
        "precision": fptype_tag(precision),
        "target": target.text,
        "dace_env": dace_environment(),
        "producer": framework_cache.bench_tree_fingerprint(),
    }
    if small:
        options["small"] = sorted(small)
    if nonnegative:
        options["nonnegative"] = sorted(nonnegative)
    if positive:
        options["positive"] = sorted(positive)
    if array_facts is not None:
        options["array_facts"] = array_facts
    return cpf_cache.cache_key("canonical", program_digest, commit, options)


def emit_program(spec: BenchSpec) -> pathlib.Path | RenderFailure:
    """Step 1: the generated ``<module>_dace.py``, or the ``noemit`` verdict that stopped it."""
    from hpcagent_bench import autogen

    status = autogen.emit_targets(spec, ["dace"]).get("dace", "")
    if status.startswith("fail"):
        return RenderFailure(RenderVerdict.NOEMIT, status)
    return spec.sibling("_dace.py")


def program_sha256(spec: BenchSpec) -> str | RenderFailure:
    """The sha256 of the program :func:`emit_program` writes (a hand-written sibling's own bytes), rendered in
    memory, or the ``noemit`` verdict. A cache lookup keys on it, so it neither writes the checkout nor reads a file
    every other process of the checkout rewrites: keyed on the written file, ``stage`` missed when that file was
    rewritten or could not be written between ``check`` and it (#263)."""
    from hpcagent_bench import autogen
    from hpcagent_bench.emit_bridge import bench_info_tempfile

    sibling = spec.sibling("_dace.py")
    if is_override(sibling):
        return file_sha256(sibling)
    numpy_py = spec.sibling("_numpy.py")
    try:
        with bench_info_tempfile(spec) as bench_info:
            text = generated_text(autogen.dace_program_text(numpy_py, bench_info), source=numpy_py.name)
    except Exception as exc:  # noqa: BLE001 -- the refusal is the verdict, as autogen.emit_targets reports it
        return RenderFailure(RenderVerdict.NOEMIT, f"fail: {type(exc).__name__}: {exc}")
    return sha256_hex(text.encode())


def bind_precision(precision: str | None) -> None:
    """Bind the precision globals every generated impl annotates; unbound, the import fails on ``None[...]``."""
    import dace

    from hpcagent_bench.frameworks import dace_framework
    from hpcagent_bench.precision import Precision, precision_from_datatype

    prec = precision_from_datatype(precision or None)
    dace_framework.dc_float = {
        Precision.FP64: dace.float64,
        Precision.FP32: dace.float32,
        Precision.FP16: dace.float16,
        # Native: CPF renders it as the toolkit's / compiler's own bfloat16 (cpf_bridge.NATIVE_STORAGE_TYPES).
        Precision.BF16: dace.bfloat16,
    }.get(prec, dace.float32)
    dace_framework.dc_complex_float = dace.complex128 if prec is Precision.FP64 else dace.complex64


#: Whether a kernel is simplified at parse, for the CPF cache and the dace canon column alike: the form agents are
#: shown is the one the canon column measures.
PARSE_SIMPLIFY = True


def parse_program(spec: BenchSpec, impl: pathlib.Path, precision: str) -> "SDFG | RenderFailure":
    """Step 2: the entry program's parsed SDFG, or the ``noprogram`` verdict."""
    bind_precision(precision)
    module = importlib.import_module(".".join(impl.relative_to(paths.ROOT).with_suffix("").parts))
    prog = resolve_program(module, impl, spec.func_name)
    if prog is None:
        return RenderFailure(RenderVerdict.NOPROGRAM)
    array_facts.apply_to_program(spec, prog)
    sdfg = prog.to_sdfg(simplify=PARSE_SIMPLIFY)
    fold_closure_arrays(prog, sdfg)
    return sdfg


def fold_closure_arrays(prog: "DaceProgram", sdfg: "SDFG") -> tuple[str, ...]:
    """Fold each array the parse lifted out of a constant numpy expression into a ``constants_prop`` transient (a
    ``constexpr`` array), so the entry takes no parameter the C ABI lacks; written ones stay arguments. Returns the
    names folded."""
    resolver = prog.resolver
    if resolver is None:
        return ()
    # The arguments are the top-level SDFG's; a nested SDFG writes one through an access node of its parent state.
    written = {node.data for state in sdfg.states() for node in state.data_nodes() if state.in_degree(node) > 0}
    folded = []
    for name, (_, _, evaluate, _) in resolver.closure_arrays.items():
        desc = sdfg.arrays.get(name)
        # A closure array the program writes is state, not a constant.
        if desc is None or desc.transient or name in written:
            continue
        desc.transient = True
        sdfg.add_constant(name, evaluate(), desc)
        folded.append(name)
    return tuple(folded)


def parse_kernel(spec: BenchSpec, numpy_py: pathlib.Path, precision: str) -> "SDFG | RenderFailure":
    """Steps 1-2 for an uncached caller: the parsed SDFG, or the verdict (``noemit`` / ``noprogram``)."""
    del numpy_py  # the program is generated from the spec's own reference
    impl = emit_program(spec)
    return impl if isinstance(impl, RenderFailure) else parse_program(spec, impl, precision)


def declare_small(sdfg: "SDFG", small: frozenset[str]) -> None:
    """Declare each of the ``small`` symbols the SDFG has small (nested SDFGs inherit it)."""
    from dace import symbolic

    for name in sorted(small):
        if name in sdfg.symbols:
            sdfg.set_symbol_scale(name, symbolic.Scale.SMALL)


def declare_positive(sdfg: "SDFG", positive: frozenset[str]) -> None:
    """Declare each of the ``positive`` symbols the SDFG has positive (nested SDFGs inherit it)."""
    from dace import symbolic

    for name in sorted(positive):
        if name in sdfg.symbols:
            sdfg.set_symbol_assumptions(name, frozenset({symbolic.Predicate.POSITIVE}))


def canonicalize_for(
    sdfg: "SDFG",
    target: Target,
    small: frozenset[str] = frozenset(),
    nonnegative: frozenset[str] = frozenset(),
    positive: frozenset[str] = frozenset(),
    stats: dict[str, object] | None = None,
    lift: bool = True,
) -> None:
    """Step 3, in place: declare ``small``, ``positive`` and ``nonnegative`` symbols (others have unknown sign), canonicalize,
    offload on GPU, then finalize. Without the finalize tail the unit renders SEQUENTIAL; finalize rejects a GPU
    graph never offloaded. A ``stats`` dict is filled with canonicalize's record: the stage that settled each loop
    and the seconds spent, in total and inside Z3 and isl. ``lift`` off skips Stage 2 operator lifting (the E4
    ablation's no-lift setting)."""
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    declare_small(sdfg, small)
    declare_positive(sdfg, positive)
    canonicalize(
        sdfg,
        validate=True,
        validate_all=False,
        target=target.text,
        nonnegative_symbols=sorted(nonnegative),
        stats=stats,
        lift=lift,
        semantic_lifting=lift,
    )
    if target is Target.GPU:
        offload_to_gpu(sdfg)
    finalize_for_target(sdfg, target.text, validate=True)


def produce(
    spec: BenchSpec, impl: pathlib.Path, key: str, cache_root: pathlib.Path, precision: str, target: Target
) -> None:
    """Parse and canonicalize ``impl`` and publish the SDFG, or the ``Exception`` it raised, under ``key`` (a
    timeout or kill is not published, so it is retried)."""
    fields: dict[str, object] = {
        "kernel": spec.short_name,
        "program": impl.name,
        "target": target,
        "precision": fptype_tag(precision),
    }
    started = time.perf_counter()
    try:
        parsed = parse_program(spec, impl, precision)
        if isinstance(parsed, RenderFailure):
            cpf_cache.publish(cache_root, key, {**fields, **parsed._asdict()})
            return
        canonicalize_for(parsed, target, small_symbols(spec), nonnegative_symbols(spec), positive_symbols(spec))
    except Exception as exc:  # noqa: BLE001 -- a raised error is a verdict worth remembering
        cpf_cache.publish(cache_root, key, {**fields, **failure(exc)._asdict()})
        return
    fields["seconds"] = time.perf_counter() - started
    with tempfile.TemporaryDirectory(prefix=f".{key}.") as staging:
        stored = pathlib.Path(staging) / cpf_cache.CANONICAL_SDFG_NAME
        parsed.save(str(stored), compress=True)
        files = [(Role.SDFG, cpf_cache.CANONICAL_SDFG_NAME, stored.read_bytes())]
        cpf_cache.publish(cache_root, key, {**fields, "verdict": RenderVerdict.OK}, files)


def canonical_sdfg(
    spec: BenchSpec, impl: pathlib.Path, key: str, cache_root: pathlib.Path, precision: str, target: Target
) -> "tuple[SDFG | RenderFailure, bool]":
    """The canonical SDFG under ``key``, always loaded from the cache (produced first on a miss), and whether it was
    already there; a cached failure comes back as its verdict."""
    from dace import SDFG

    entry = cpf_cache.read_entry(cache_root, key)
    cached = entry is not None
    if entry is None:
        produce(spec, impl, key, cache_root, precision, target)
        entry = cpf_cache.read_entry(cache_root, key)
    if entry is None:
        raise RuntimeError(f"canonical entry {key} was not published")
    if entry.verdict is not RenderVerdict.OK:
        return RenderFailure(entry.verdict, entry.error), cached
    # A prerendered canonicalize still counts as this run's work.
    if cached:
        phase_clock.credit(entry.seconds, phase_clock.Phase.TRANSFORM)
    return SDFG.from_file(str(cpf_cache.entry_path(cache_root, key) / entry.artefacts[Role.SDFG].name)), cached


def column_key(spec: BenchSpec, impl: pathlib.Path, precision: str, target: Target, cache_root: pathlib.Path) -> str:
    """The canonical entry a dace canon column of ``target`` times ``spec`` from (``DaceFramework.cached_canonical``)
    and the baseline render phase fills ahead of it (:mod:`hpcagent_bench.cluster.render_pool`): the served dace
    commit's entry when ``cache_root`` holds it, else the installed dace's, the only one a render may publish under."""
    program = file_sha256(impl)
    keys = [
        canonical_key(
            program,
            commit,
            precision,
            target,
            small_symbols(spec),
            nonnegative_symbols(spec),
            positive_symbols(spec),
            array_facts.key(spec),
        )
        for commit in dict.fromkeys((served_dace_commit(), dace_commit()))
    ]
    return next((found for found in keys if cpf_cache.read_entry(cache_root, found) is not None), keys[-1])
