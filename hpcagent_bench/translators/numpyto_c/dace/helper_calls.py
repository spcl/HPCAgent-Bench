# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind kept helper programs to their call sites: symbol vocabulary, solvable extents, soundness checks and the helper closure."""

import ast
import copy
import dataclasses
import re
from collections.abc import Sequence

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_c.dace.extents import shape_argument
from hpcagent_bench.translators.numpyto_c.dace.render import (
    RenderedProgram,
    caller_side_recipe,
    folded_with_constants,
    render_program,
)
from hpcagent_bench.translators.numpyto_c.dace.rewrites import FLOAT_LITERAL_RE
from hpcagent_bench.translators.numpyto_c.dace.symbols import called_helpers
from hpcagent_bench.translators.numpyto_common import frontend as common_frontend
from hpcagent_bench.translators.numpyto_common.ast_build import (
    RenameNames,
    SubstituteLoads,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE, split_top_level
from hpcagent_bench.translators.numpyto_common.frontend import PinnedValue, fold_shape_expr
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR
from hpcagent_bench.translators.numpyto_common.lib_nodes import iter_extent_of
from hpcagent_bench.translators.numpyto_common.numpy_desugar import shape_table

__all__ = [
    "HelperBinding",
    "allocation_shapes",
    "bind_caller_expressions",
    "bind_helper_call",
    "bind_helper_calls",
    "bind_symbol_arguments",
    "caller_vocabulary",
    "captured_parameter_names",
    "compound_extent_calling_helper",
    "declared_extents",
    "extent_pins",
    "full_slice_target",
    "helper_call_bindings",
    "inferred_symbols",
    "output_write_extents",
    "rebuilt_if",
    "refuse_captured_parameters",
    "refuse_parameter_named_like_symbol",
    "refuse_unsound_callee",
    "render_helper_closure",
    "returns_removed",
    "scalar_result_extents",
    "sliced_scalar_parameters",
    "substituted_extent",
    "symbolic_float_arguments",
    "symbolic_step_slices",
    "transitive_rename",
    "unrelated_operand_extents",
    "unsolvable_signature_symbols",
    "with_helper_vocabulary",
    "with_solvable_extents",
    "without_returns",
]


@dataclasses.dataclass(slots=True)
class HelperBinding:
    """What one call site says about a kept helper's symbols. See :func:`helper_call_bindings`."""

    aliases: dict[str, str] = dataclasses.field(default_factory=dict)
    constants: dict[str, PinnedValue] = dataclasses.field(default_factory=dict)
    collapse: dict[str, str] = dataclasses.field(default_factory=dict)
    expressions: dict[str, str] = dataclasses.field(default_factory=dict)
    pinned: dict[str, PinnedValue] = dataclasses.field(default_factory=dict)


def caller_vocabulary(owner: KernelIR) -> set[str]:
    """Every identifier the caller spells a quantity with: its names, its descriptors' and their extents'."""
    vocabulary = {n.id for n in walk_nodes(owner.tree) if isinstance(n, ast.Name)}
    vocabulary.update(a.arg for a in owner.tree.args.args)
    vocabulary.update(a.name for a in owner.arrays)
    vocabulary.update(d.name for d in owner.scalars)
    vocabulary.update(s.name for s in owner.symbols)
    vocabulary.update(ident for arr in owner.arrays for dim in arr.shape for ident in IDENT_RE.findall(str(dim)))
    return vocabulary


def captured_parameter_names(
    hkir: KernelIR, abi: list[str], args: Sequence[ast.expr], vocabulary: set[str]
) -> list[str]:
    """The helper parameters whose NAME the descriptors already spell for a DIFFERENT quantity.

    A helper's descriptors are written in the CALLER's vocabulary while its body speaks its own
    parameter names, and the two vocabularies can use one word twice. ``_maxpool3d(x, kernel_size,
    stride, ...)`` is called with the POOL window for ``kernel_size`` and receives an input
    declared ``(D - 1) * stride + 1 * (kernel_size - 1) + 1`` -- the CONV kernel and the CONV
    stride. C and Fortran evaluate that extent at the call site, where the caller's meaning is the
    only one in scope; a dace program turns it into a module-level ``dc.symbol`` the callee's
    parameter of the same name then shadows, so one symbol stands for two extents.

    Only a name bound to something other than the caller's own name for it qualifies -- a
    parameter handed the caller's identically-named symbol is the same quantity twice -- and only
    one the CALLER itself spells: ``vocabulary`` (:func:`caller_vocabulary`). A name the caller never
    uses cannot mean a second quantity there, and the descriptors speak the helper's own parameter
    names wherever the call binds a parameter to a bare caller name (``in_channels`` -> ``c_in``).
    """
    extents = {s.name for s in hkir.symbols} | {d.name for d in hkir.scalars}
    spelled = {ident for arr in hkir.arrays for dim in arr.shape for ident in IDENT_RE.findall(str(dim))}
    return sorted(
        pname
        for pname, arg in zip(abi, args, strict=False)
        if pname in extents
        and pname in spelled
        and pname in vocabulary
        and not (isinstance(arg, ast.Name) and arg.id == pname)
    )


def helper_call_bindings(owner: KernelIR, hkir: KernelIR, pinned: dict[str, PinnedValue]) -> HelperBinding:
    """What the helper's call site says about its symbols.

    * ALIASES ``{caller's name for an extent: the helper's own name for it}``. A helper's
      descriptors spell its extents in the CALLER's vocabulary, because the C and Fortran legs emit
      those extents as constants and the caller is where the constant is known. A dace program is
      shape-generic instead: ``_conv2d``'s body names ``n``, ``h``, ``w``, and a signature naming
      ``batch_size``, ``height``, ``width`` for the same dimensions hands the frontend two symbol
      sets it cannot prove equal -- "could not broadcast [batch_size, 3, height, width] into
      [n, 3, h, w]". Adopting the helper's own name makes each extent inferable from its argument,
      unless that name is one :func:`captured_parameter_names` reports, in which case the caller's
      spelling is kept and a helper left with no un-captured spelling is refused outright.
    * CONSTANTS ``{the helper's name: the pinned value}``, for a symbol the call binds to one of
      the kernel's pinned config knobs. Passed as a symbol it stays free while the callee is
      parsed, so ``(length + 2 * padding - kernel_size) // stride + 1`` never folds to ``length``
      and the write into a ``[n, c, length]`` out-param is refused. A pinned knob is a
      compile-time constant in the helper for the same reason it is one in the kernel.
    * EXPRESSIONS ``{the caller's expression for an extent: the helper's own name for it}``. A
      helper's descriptors spell an extent the way the CALLER computes it, and the helper has a
      parameter standing for that same quantity -- ``weight``'s ``out_channels //
      conv_transpose_groups`` against the ``c_out_per_group`` the call passes for it. dace cannot
      prove one equals the other, so a write into ``out[:, g * c_out_per_group : ...]`` is refused
      for a contribution the weight sized. Respelling the shape with the parameter makes dace
      SOLVE it from the argument instead.
    * COLLAPSE ``{a later helper name for an extent: the first}``, for the parameters a call site
      binds to ONE caller symbol. ``_conv2d(..., kh, kw)`` called with ``kernel_size`` twice has a
      square kernel at THIS call site; leaving the second name standing declares the return shape
      in terms of ``kh`` while the body still computes in ``kw``, which the frontend reads as two
      unequal extents -- "could not broadcast [.., -kw + w + 1] into [.., -kh + w + 1]". A SCALAR
      parameter collapses the same way, onto the symbol its argument already names.
    """
    calls = [
        node
        for node in walk_nodes(owner.tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == hkir.kernel_name
    ]
    if not calls:
        return HelperBinding()
    node = calls[0]
    abi = hkir.abi_param_order()
    if node.keywords or len(node.args) != len(abi):
        return HelperBinding()
    own = {s.name for s in hkir.symbols}
    scalar_names = {d.name for d in hkir.scalars}
    captured = captured_parameter_names(hkir, abi, node.args, caller_vocabulary(owner))
    binding = HelperBinding(pinned=dict(pinned))
    arguments = list(zip(abi, node.args, strict=False))
    bind_symbol_arguments(binding, arguments, own, pinned, captured)
    # A SCALAR parameter handed the very caller symbol one of the helper's own symbols already
    # stands for is that symbol under a second name. ``_conv_transpose2d`` takes ``stride`` by
    # value while its return descriptor spells the same quantity ``conv_transpose_stride``, so
    # the body mints ``oh`` from a runtime scalar while the out-param is declared from a
    # symbol, and dace refuses the write between two extents it cannot relate. The symbol is
    # the canonical one -- a runtime scalar cannot size a dace descriptor at all.
    #
    # ONE call site, because respelling a SHAPE costs nothing at a second site (dace re-solves a
    # declared extent per call) while retiring a runtime scalar spends the value that site would
    # have passed. A symbol the descriptors state OUTRIGHT is no exception: dace solves such a
    # symbol from the argument while the body's own name rides along as a keyword, so both are
    # bound -- but BOUND IS NOT EQUAL, and a ``[N]`` declaration over a body allocating
    # ``np.empty(n)`` has its closing write refused.
    for pname, arg in arguments if len(calls) == 1 else []:
        if pname not in scalar_names or not isinstance(arg, ast.Name):
            continue
        canonical = binding.aliases.get(arg.id, arg.id if arg.id in own else None)
        if canonical is not None and canonical != pname:
            binding.collapse[pname] = canonical
    refuse_captured_parameters(binding, captured, pinned, hkir.kernel_name)
    # Scalars too, not only symbols: an extent the CALL SITE computes arrives as an integer
    # scalar parameter (``c_out_per_group``) and only becomes a dc.symbol later, when
    # render_program sees it size an array.
    bind_caller_expressions(binding, owner.tree, arguments, own, own | scalar_names, pinned)
    # An alias of a name to ITSELF retires the parameter it names; it is only here so a second
    # parameter bound to the same argument collapses onto it.
    binding.aliases = {caller: own_name for caller, own_name in binding.aliases.items() if caller != own_name}
    return binding


def bind_symbol_arguments(
    binding: HelperBinding,
    arguments: list[tuple[str, ast.expr]],
    own: set[str],
    pinned: dict[str, PinnedValue],
    captured: list[str],
) -> None:
    """Record the CONSTANTS, ALIASES and COLLAPSE of a call's bare-Name symbol arguments."""
    bound_to: dict[str, list[str]] = {}
    for pname, arg in arguments:
        # A bare Name only: the helper's name stands for THIS extent, and an expression is not
        # one the helper has a name for.
        if pname not in own or not isinstance(arg, ast.Name):
            continue
        if arg.id in pinned:
            binding.constants[pname] = pinned[arg.id]
        elif arg.id in own:
            bound_to.setdefault(arg.id, []).append(pname)
    for caller_name, names in bound_to.items():
        # A CAPTURED name cannot be the one kept: the descriptors already spell the caller's
        # quantity with it, so keeping it would leave one symbol standing for two extents.
        usable = [pname for pname in names if pname not in captured] or names
        binding.aliases[caller_name] = usable[0]
        for pname in names:
            if pname != usable[0]:
                binding.collapse[pname] = usable[0]


def refuse_captured_parameters(
    binding: HelperBinding, captured: list[str], pinned: dict[str, PinnedValue], helper_name: str
) -> None:
    """Refuse a captured parameter the binding neither respells nor pins to the same knob."""
    for pname in captured:
        if pname in binding.collapse:
            continue  # respelled onto a name the descriptors do not already spell
        if pname in binding.constants and pinned.get(pname) == binding.constants[pname]:
            continue  # both spellings are the same pinned knob, so one value serves both
        if common_frontend.HELPERS_KEPT_DISABLED.get():
            # The inlined form is where a refusal would land, and this helper is still here: it
            # resisted inlining, so refusing again only loses the kernel. It is emitted unrespelled.
            continue
        raise NotImplementedError(
            f"helper {helper_name!r} takes {pname!r}, which its own descriptors already "
            f"spell for the caller's {pname!r}; one dc.symbol cannot carry both extents, so "
            f"the helper must be inlined into its caller"
        )


def bind_caller_expressions(
    binding: HelperBinding,
    owner: ast.FunctionDef,
    arguments: list[tuple[str, ast.expr]],
    own: set[str],
    extents: set[str],
    pinned: dict[str, PinnedValue],
) -> None:
    """Record the EXPRESSIONS (and recipe COLLAPSE) of a call's extent arguments."""
    ambiguous: set[str] = set()
    for pname, arg in arguments:
        if pname not in extents or pname in binding.constants or pname in binding.collapse:
            continue
        # A bare Name is the caller's own local for the quantity, so its DEFINITION is the
        # expression a descriptor would have been written with.
        recipe = caller_side_recipe(owner, arg, pinned)
        if not recipe:
            continue
        # A recipe that folds to ONE name the helper already holds is that name: with
        # ``groups`` pinned to 1, ``c_out_per_group = out_channels // groups`` IS
        # ``out_channels``, and keeping both leaves the body writing ``c_out_per_group``
        # columns into a ``bias`` declared ``out_channels`` long.
        if IDENT_RE.fullmatch(recipe) and recipe in own and recipe != pname:
            binding.collapse[pname] = recipe
        elif recipe in binding.expressions:
            # TWO parameters computed the same way. Picking either respells an extent with a
            # name the body may not use for it (a pooled width for the input width, when a
            # pinned kernel size makes the two recipes fold alike). An ambiguous key answers
            # for neither.
            ambiguous.add(recipe)
        else:
            binding.expressions[recipe] = pname
    for recipe in ambiguous:
        binding.expressions.pop(recipe, None)
    if ambiguous and not common_frontend.HELPERS_KEPT_DISABLED.get():
        # The descriptors keep the caller's spelling, which no helper name stands for: the extents dace solves from
        # the arguments and the symbols the call passes by keyword are then unrelated (swin_mlp's ``_conv2d`` called
        # with ``h=32 * window_size, w=32 * window_size``).
        raise NotImplementedError(
            f"helper call binds two parameters to the same expression {sorted(ambiguous)}; no helper name stands "
            f"for the caller's extent, so the helper must be inlined into its caller"
        )


def transitive_rename(mapping: dict[str, str]) -> dict[str, str]:
    """``mapping`` with every value chased through the map to its FINAL name.

    Two independent facts about the same call site can each rename the same extent, one onto
    the other's result: resnet101's third ``_conv2d`` bottleneck conv has its scalar ``h``
    collapse onto the caller's own ``__inl3_oh2`` (a scalar bound to another symbol), while
    ``__inl3_oh2`` itself collapses onto ``sh1`` (its own recipe folding to a single name). A
    one-hop rename then leaves ``__inl3_oh2`` stranded in the body -- the very name the second
    fact just retired -- as a free variable no ``dc.symbol`` declares.
    """
    resolved: dict[str, str] = {}
    for name, first in mapping.items():
        target = first
        seen = {name}
        while target in mapping and target not in seen:
            seen.add(target)
            target = mapping[target]
        resolved[name] = target
    return resolved


def with_helper_vocabulary(hkir: KernelIR, binding: HelperBinding) -> KernelIR:
    """``hkir`` with every aliased caller symbol respelled as the helper's own and then retired, and
    every call-pinned symbol recorded as one of the helper's own constants.

    A copy: the same KernelIR feeds the C and Fortran legs, where the caller's vocabulary is the
    correct one. Only the shapes move -- the body already speaks the helper's names, which is what
    made the two sets disagree in the first place. A COLLAPSED name is the exception: the body is
    the only place it stands, so the rename lands there.
    """
    if not (binding.aliases or binding.constants or binding.collapse or binding.expressions):
        return hkir
    respelling = transitive_rename({**binding.aliases, **binding.collapse})
    collapse = {name: respelling[name] for name in binding.collapse}

    def respell(token: str) -> str:
        # Whole-dimension first: a match on the caller's recipe replaces the extent outright, and
        # respelling its identifiers one at a time would leave a different expression behind. Only
        # a COMPOUND extent: a bare symbol is a name the helper already has, and rewriting it to a
        # parameter that happens to equal it at this call site renames the wrong axis --
        # ``x``'s own ``c_in`` became the group width ``c_in // groups`` reaches when groups is 1.
        if len(IDENT_RE.findall(str(token))) > 1 or not IDENT_RE.fullmatch(str(token).strip()):
            named = binding.expressions.get(folded_with_constants(str(token), binding.pinned))
            if named is not None:
                return named
        return IDENT_RE.sub(lambda m: respelling.get(m.group(), m.group()), str(token))

    tree = hkir.tree
    if binding.collapse:
        tree = copy.deepcopy(hkir.tree)
        tree.body = [RenameNames(collapse).visit(stmt) for stmt in tree.body]
    retired = {*binding.aliases, *binding.collapse}
    arrays = [dataclasses.replace(a, shape=tuple(respell(dim) for dim in a.shape)) for a in hkir.arrays]
    return dataclasses.replace(
        hkir,
        tree=tree,
        arrays=arrays,
        symbols=[s for s in hkir.symbols if s.name not in retired],
        scalars=[s for s in hkir.scalars if s.name not in retired],
        input_args=[n for n in hkir.input_args if n not in retired],
        pinned_consts={**hkir.pinned_consts, **binding.constants},
    )


def with_solvable_extents(hkir: KernelIR) -> KernelIR:
    """``hkir`` with every parameter extent dace cannot SOLVE replaced by one symbol of its own.

    dace binds a nested ``@dc.program`` by solving the callee's symbols from the shapes its call
    site passes, and a compound extent contributes ONE equation however many symbols it spells.
    ``sgs_apply``'s three CSR parameters are declared ``(3 * NX - 2) * (3 * NY - 2) * (3 * NZ - 2)``
    and ``NX * NY * NZ + 1`` over a body that names only ``N``: three equations for four unknowns,
    and sympy answered with a one-parameter family of quadratics -- "Ambiguous values for symbols
    in inference". A name the callee's body never reads decides nothing the callee computes, so the
    whole extent becomes one symbol and the system is square again.

    Only an extent naming something nothing else SUPPLIES is rewritten. An identifier the body
    reads, a pinned config knob, and an identifier some other parameter declares on its own (a
    bare ``H`` beside an ``H - 2``) are all determined already, and respelling those would retire a
    name the body or a sibling extent still needs.
    """
    body_names = {n.id for n in walk_nodes(hkir.tree) if isinstance(n, ast.Name)}
    bare = {str(d).strip() for a in hkir.arrays for d in a.shape if IDENT_RE.fullmatch(str(d).strip())}
    supplied = body_names | bare | set(hkir.pinned_consts) | set(hkir.inlined_consts)
    taken = {a.name for a in hkir.arrays} | {s.name for s in hkir.scalars} | {s.name for s in hkir.symbols}
    taken |= body_names | supplied
    minted: dict[str, str] = {}
    arrays: list[ArrayDesc] = []
    for arr in hkir.arrays:
        dims: list[str] = []
        for dim in arr.shape:
            idents = IDENT_RE.findall(str(dim))
            if not idents or all(i in supplied for i in idents):
                dims.append(str(dim))
                continue
            key = fold_shape_expr(str(dim))
            name = minted.get(key)
            if name is None:
                name = f"{hkir.kernel_name}_extent{len(minted)}"
                while name in taken:
                    name = f"{name}_"
                minted[key] = name
                taken.add(name)
            dims.append(name)
        arrays.append(dataclasses.replace(arr, shape=tuple(dims)))
    if not minted:
        return hkir
    # A symbol the rewrite left in no shape is one dace can neither solve nor accept: passing a
    # keyword the callee does not take is a DaceSyntaxError, so retire it here.
    standing = {i for a in arrays for d in a.shape for i in IDENT_RE.findall(str(d))} | body_names
    return dataclasses.replace(hkir, arrays=arrays, symbols=[s for s in hkir.symbols if s.name in standing])


def inferred_symbols(rendered: RenderedProgram) -> set[str]:
    """The rendered program's symbols dace reads off an ARGUMENT's shape rather than being passed.

    Every identifier in a parameter annotation qualifies: the annotation is the callee's declared
    shape, and dace solves it against the shape the call site actually passes. Passing one of these
    explicitly is refused ("Invalid keyword argument"), so the two sets have to be exact.
    """
    named: set[str] = set()
    for param in rendered.params:
        annotation = param.partition(":")[2]
        named.update(IDENT_RE.findall(annotation))
    return {s for s in rendered.symbol_names if s in named}


def declared_extents(rendered: RenderedProgram) -> list[str]:
    """Every per-dimension extent expression in the program's parameter annotations."""
    out: list[str] = []
    for param in rendered.params:
        annotation = param.partition(":")[2]
        opened = annotation.find("[")
        if opened < 0 or not annotation.rstrip().endswith("]"):
            continue  # a scalar parameter declares no extent
        out.extend(split_top_level(annotation[opened + 1 : annotation.rstrip().rfind("]")]))
    return out


def extent_pins(extent: str, symbol: str) -> bool:
    """Whether ``extent`` determines ``symbol`` -- two values for it give two different extents.

    A symbol that cancels out (``(ci + 1) * 4 - ci * 4``, ``__sym_span - k + k``) appears in the
    annotation and constrains nothing, so dace has no equation to solve and reports the argument as
    missing. Folded rather than compared verbatim, because the cancellation is what has to be seen.
    """

    def substitute(value: str) -> str:
        return IDENT_RE.sub(lambda m: value if m.group() == symbol else m.group(), extent)

    substituted = [substitute(value) for value in ("1", "2")]
    return fold_shape_expr(substituted[0]) != fold_shape_expr(substituted[1])


def unsolvable_signature_symbols(rendered: RenderedProgram) -> list[str]:
    """The symbols in ``rendered``'s signature that dace cannot recover from the arguments.

    dace binds a nested program's shape symbols by matching each argument's real shape against the
    declared annotation, so a symbol reaches the callee only if some extent SOLVES for it. Solving
    is modelled the way substitution works: an extent pins a symbol once every other symbol in it
    is already pinned, iterated to a fixed point, so a helper whose extents form a solvable system
    is accepted and only a genuinely free or cancelling symbol is named here.
    """
    inferred = inferred_symbols(rendered)
    extents = declared_extents(rendered)
    idents = [(extent, {s for s in inferred if s in set(IDENT_RE.findall(extent))}) for extent in extents]
    pinned: set[str] = set()
    while True:
        found = {
            next(iter(unpinned))
            for extent, symbols in idents
            if len(unpinned := symbols - pinned) == 1 and extent_pins(extent, next(iter(unpinned)))
        }
        if not found - pinned:
            return sorted(inferred - pinned)
        pinned |= found


def symbolic_float_arguments(owner: ast.FunctionDef, hkir: KernelIR, symbols: set[str]) -> list[str]:
    """The call site's scalar arguments whose value is a float built from a shape symbol.

    dace types a nested call's scalar argument through its symbolic layer, and a float over a symbol
    (``1.0 / (0.016 / N / ...)``) arrives as a ``sympy.Float`` its dtype table has no entry for.
    """
    bound = {
        target.id: node.value
        for node in walk_nodes(owner)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    passed = {
        arg.id
        for node in walk_nodes(owner)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == hkir.kernel_name
        for arg in node.args
        if isinstance(arg, ast.Name)
    }
    named: list[str] = []
    for arg in sorted(passed):
        value = bound.get(arg)
        if value is None:
            continue
        nodes = list(walk_nodes(value))
        floats = any(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in nodes)
        symbolic = any(isinstance(n, ast.Name) and n.id in symbols for n in nodes)
        if floats and symbolic:
            named.append(arg)
    return named


def scalar_result_extents(owner: ast.FunctionDef, name: str) -> list[str]:
    """The names ``owner`` binds to a call of ``name`` and then reads as an extent: a slice bound or an allocation or
    reshape shape.

    A nested ``@dc.program`` hands its scalar result back as a data container, and dace takes an extent from a symbol
    only (``unsupported operand type(s) for -: 'str' and 'int'`` on a slice bound, an unsolvable system on a shape)."""
    results = {
        target.id
        for node in walk_nodes(owner)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        if isinstance(node.value.func, ast.Name) and node.value.func.id == name
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    extents: set[str] = set()
    for node in walk_nodes(owner):
        bounds: list[ast.AST] = [node] if isinstance(node, ast.Slice) else []
        shape = shape_argument(node)
        if shape is not None:
            bounds.append(shape)
        extents.update(n.id for bound in bounds for n in walk_nodes(bound) if isinstance(n, ast.Name))
    return sorted(results & extents)


def sliced_scalar_parameters(rendered: RenderedProgram) -> list[str]:
    """The scalar parameters of ``rendered`` that its body reads in a slice bound.

    A scalar parameter is a data container, and dace hoists a slice bound read from one into a symbol of its own per
    NAME, so two slices cut with ``g * (c_in // groups)`` and the arrays they are contracted with share no extent it
    can relate (``The input tensors' contracting modes must have the same length``, conv2d_gn_scale_maxpool_clamp's
    ``_conv2d``)."""
    scalars = {p.split(":", 1)[0].strip() for p in rendered.params if "[" not in p}
    bounds = {
        n.id
        for stmt in rendered.body
        for node in walk_nodes(stmt)
        if isinstance(node, ast.Slice)
        for n in walk_nodes(node)
        if isinstance(n, ast.Name)
    }
    return sorted(scalars & bounds)


MINTED_EXTENT_RE = re.compile(r"_extent\d+\b|__hpcagent_bench_ternary\d+_iter")


def unrelated_operand_extents(rendered: RenderedProgram) -> list[str]:
    """The operations of ``rendered`` whose operands' extents on one axis are not provably equal or 1, one of them a
    symbol the emitter minted for a compound extent (``<helper>_extentN``) or for a ternary's iterator.

    dace solves a minted symbol from the argument it was declared on and relates it to nothing else, so combining
    that operand elementwise, by broadcast or by a store with one spelled another way (``al[...] = q[...] * c`` over
    ``(nx, ..)`` against ``(yppm_flux_extent0, ..)``) fails dace's own broadcast check (fv3_dycore, examinimd). The
    check sits at the operation: a helper whose axes never meet a differently spelled one (a convolution reading
    ``x`` and writing ``out``, both over their own extents) is unaffected."""
    seed: dict[str, tuple[str, ...]] = {}
    for param in rendered.params:
        pname, unused, annotation = param.partition(":")
        if "[" in annotation:
            seed[pname.strip()] = tuple(split_top_level(annotation[annotation.index("[") + 1 : annotation.rindex("]")]))
    # Symbols some parameter's annotation declares: dace solves those from the arguments, each from its own array. A
    # body-only symbol (``h`` passed by keyword) is bound to the one quantity at the call, and is no evidence of two.
    declared = {
        ident
        for param in rendered.params
        for ident in IDENT_RE.findall(param.partition(":")[2])
        if ident not in ("dc", "dc_float", "dc_complex_float", "int32", "int64", "bool", "float32", "float64")
    }
    module = ast.Module(body=rendered.body, type_ignores=[])
    table = shape_table(module, seed)
    found: list[str] = []
    for node in walk_nodes(module):
        pairs: list[tuple[ast.expr, ast.expr]] = []
        if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
            pairs.append((node.left, node.right))
        elif isinstance(node, ast.Compare):
            pairs.append((node.left, node.comparators[0]))
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            pairs.append((node.targets[0], node.value))
        for left, right in pairs:
            left_extent, right_extent = iter_extent_of(left, table), iter_extent_of(right, table)
            if left_extent is None or right_extent is None:
                continue
            for one, other in zip(reversed(left_extent), reversed(right_extent), strict=False):
                spelled = (ast.unparse(one), ast.unparse(other))
                idents = set(IDENT_RE.findall(" ".join(spelled)))
                if (
                    spelled[0] != spelled[1]
                    and "1" not in spelled
                    and MINTED_EXTENT_RE.search(" ".join(spelled))
                    and {i for i in idents if not MINTED_EXTENT_RE.search(i)} <= declared
                ):
                    found.append(f"{ast.unparse(node)[:60]} ({spelled[0]} against {spelled[1]})")
                    break
    return found


#: Names a rendered body calls that are no kept helper.
NON_HELPER_CALLS = frozenset(
    {"range", "int", "float", "bool", "min", "max", "abs", "len", "round", "sqrt", "exp", "log", "sin", "cos", "pow"}
)


def compound_extent_calling_helper(rendered: RenderedProgram) -> list[str]:
    """The sibling helpers a program calls while one of its own array parameters is declared over a floor-divided extent.

    dace solves a callee's symbols from the shapes the call passes. A floor-divided extent
    (``py_floor(height + 2 - 3, 2) + 1``) is no solvable equation for the symbol under it, so a callee fed an array of
    that shape cannot bind its own extent symbols: ``Cannot infer values for symbols in inference`` (efficientnet's
    ``batch_norm`` over ``bn_core``, densenet121's dense block)."""
    compound = any("py_floor(" in p.partition(":")[2] for p in rendered.params)
    if not compound:
        return []
    called = {
        n.func.id
        for stmt in rendered.body
        for n in walk_nodes(stmt)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id not in NON_HELPER_CALLS
    }
    return sorted(called)


def symbolic_step_slices(rendered: RenderedProgram) -> list[str]:
    """The slices of ``rendered``'s body whose step names a symbol or a scalar parameter of the program.

    A window ``x[a:b:stride]`` or a scatter ``out[lo:hi:stride] = ...`` over a runtime stride has the extent
    ``ceiling((b - a) / stride)``, which dace compares with the extent of the value it meets by symbols it hoisted
    per slice bound and cannot relate (``could not broadcast ... ceiling((-__sym_oy0_0 + __sym_oy1_0)/stride)``,
    ``Dimension mismatch in einsum``): the conv-transpose scatters and the strided and dilated convolution taps whose
    stride the manifest leaves free. A PINNED knob is a compile-time constant of the module (``stride = 1``), which
    dace folds, so a step that names only pinned knobs and literals is no such window."""
    runtime = set(rendered.symbol_names) | {p.partition(":")[0].strip() for p in rendered.params if "[" not in p}
    found: list[str] = []
    for stmt in rendered.body:
        for node in walk_nodes(stmt):
            if not (isinstance(node, ast.Slice) and node.step is not None):
                continue
            names = {n.id for n in walk_nodes(node.step) if isinstance(n, ast.Name)}
            if names & runtime - set(rendered.pinned):
                found.append(ast.unparse(node))
    return found


def refuse_parameter_named_like_symbol(programs: Sequence[RenderedProgram]) -> None:
    """Raise when one program's scalar parameter is spelled like a ``dc.symbol`` the module declares for another.

    The module declares each symbol once, as a global every program reads, so a parameter of the same name is a
    second quantity under it: dace binds the call's argument to the symbol, and the arrays it sizes disagree
    (``could not broadcast input array from extents [2*features] into extents [c_in]``, unet_softmax's
    ``_double_conv`` taking ``c_in = 2 * features`` beside a sibling that sizes with ``c_in``). Only the kept form is
    refused, as in :func:`refuse_unsound_callee`."""
    if common_frontend.HELPERS_KEPT_DISABLED.get():
        return
    symbols = {symbol for program in programs for symbol in program.symbol_names}
    for program in programs:
        for param in program.params:
            pname = param.split(":", 1)[0].strip()
            if pname in symbols and "[" not in param:
                raise NotImplementedError(
                    f"program {program.name!r} takes the scalar {pname!r}, which the module also declares as a "
                    f"symbol; one name cannot carry both, so the helper must be inlined into its caller"
                )


def refuse_unsound_callee(
    rendered: RenderedProgram, name: str, owner: ast.FunctionDef, hkir: KernelIR, symbols: set[str]
) -> None:
    """Raise unless ``rendered`` is a form dace can be shown to call correctly.

    THE GATE on the kept-helper form. A helper emitted as its own ``@dc.program`` is only sound
    when dace can bind its signature from the call site, and the emitter answers that POSITIVELY:
    what it cannot prove solvable is refused here, ``emit_with_inline_fallback`` re-renders the
    kernel with the helper inlined, and the frontend sees a form that has always worked. A blocklist
    of kernel names would go stale on the next kernel; this degrades for kernels nobody has seen.

    Six conditions, each read off the signature and the call site alone:

    * every symbol dace must solve from an argument shape is solvable -- see
      :func:`unsolvable_signature_symbols`;
    * every extent is integral, since an extent carrying a float literal reaches dace's symbolic
      layer as a ``sympy.Float`` and dies in a ``KeyError`` on its dtype table;
    * no scalar argument is a float built from a shape symbol, for the same dtype table -- see
      :func:`symbolic_float_arguments`;
    * no scalar result is read as an extent -- see :func:`scalar_result_extents`;
    * no scalar parameter is read in a slice bound -- see :func:`sliced_scalar_parameters`;
    * no operation combines operands whose extents are not provably equal, one of them minted -- see
      :func:`unrelated_operand_extents`.

    Over-refusing is SAFE here and under-refusing is not: a refusal costs the kept-helper form for
    one kernel and the inlined form is emitted instead, while a miss is a program the frontend
    rejects at parse time or, worse, one it accepts and computes wrongly.

    Only while a fallback REMAINS. Inlining does not dissolve every helper -- one whose form has no
    inlinable shape stays a program of its own under ``without_kept_helpers`` -- so refusing on the
    retry too would answer with no program at all, which costs the kernel its DaCe column entirely
    rather than degrading it. On the retry the best-effort form is emitted and the frontend gives
    the verdict.

    What the gate does NOT prove, and what a repair of this path has to fix, measured per kernel
    against the corpus:

    * the OUT-PARAM extent can disagree with what the body stores into it, because the return
      classification reads a shape that the specialised body then contradicts
      (``cp2k_density_matrix_trs4``: declared ``[n_block_rows + 1]``, body writes ``[n_block_rows]``;
      ``lenet``'s ``maxpool2d`` declares ``int_floor(H - 4, 2)`` and the body writes ``H_out``).
      Catching it needs shape inference over the body, which the emitter does not have;
    * a helper's extents can be spelled in the CALLER's vocabulary where no single call-site name
      recovers the helper's own (``mamba2_return_y``: ``(batch_size, n_heads, n_chunks + 1,
      n_chunks + 1)`` against a body naming ``span``);
    * ``gromacs/nbnxm``'s ``_inner_4x4`` loses ``ci`` -- it appears only as ``(ci + 1) * 4 -
      ci * 4``, which this gate catches, but the argument it should have been is a real omission;
    * ``conv_standard_1d_dilated_strided`` reaches the frontend with a two-argument ``np.equal``
      that has no dace replacement, which is a lowering gap and not a signature one;
    * ``matmul_avg_pool_gelu_scale_max``'s ``_avgpool1d_taps`` takes its ``kernel_size`` and
      ``stride`` as runtime ``dc.int64`` scalars and then SIZES a tap span with them, so the extent
      is data-dependent inside the body while the signature itself is solvable.
    """
    if common_frontend.HELPERS_KEPT_DISABLED.get():
        return
    unsolvable = unsolvable_signature_symbols(rendered)
    if unsolvable:
        raise NotImplementedError(
            f"program {name!r} declares {unsolvable}, which no argument's shape solves for; dace "
            f"cannot bind them at the call site"
        )
    for extent in declared_extents(rendered):
        if FLOAT_LITERAL_RE.search(extent):
            raise NotImplementedError(
                f"program {name!r} declares the extent {extent!r}, which is not integral; a float "
                f"extent reaches dace's symbolic layer as a sympy.Float"
            )
    symbolic_floats = symbolic_float_arguments(owner, hkir, symbols)
    if symbolic_floats:
        raise NotImplementedError(
            f"program {name!r} is called with {symbolic_floats}, each a float built from a shape "
            f"symbol; dace has no dtype for the sympy.Float that reaches it"
        )
    sized = scalar_result_extents(owner, name)
    if sized:
        raise NotImplementedError(
            f"program {name!r} returns a scalar that its caller reads as an extent ({sized}); dace takes an extent "
            f"from a symbol, so the helper must be inlined into its caller"
        )
    unrelated = unrelated_operand_extents(rendered)
    if unrelated:
        raise NotImplementedError(
            f"program {name!r} combines operands whose extents dace cannot relate, {unrelated[0]}; the helper must "
            f"be inlined into its caller"
        )
    forwarded = compound_extent_calling_helper(rendered)
    if forwarded:
        raise NotImplementedError(
            f"program {name!r} is declared over a floor-divided extent and calls {forwarded}; dace cannot solve the "
            f"callee's extent symbols from such a shape, so the helper must be inlined into its caller"
        )
    stepped = symbolic_step_slices(rendered)
    if stepped:
        raise NotImplementedError(
            f"program {name!r} slices with the runtime step {stepped[0]}; dace cannot relate the extent "
            f"ceiling((stop - start) / step) of such a window to the one it meets, so the helper must be inlined into "
            f"its caller"
        )
    sliced = sliced_scalar_parameters(rendered)
    if sliced:
        raise NotImplementedError(
            f"program {name!r} slices with the scalar parameter {sliced}; dace cannot relate the extents of slices "
            f"cut with a data container, so the helper must be inlined into its caller"
        )


def bind_helper_call(node: ast.Call, hkir: KernelIR, rendered: RenderedProgram) -> None:
    """Rewrite one call to a kept helper onto the signature :func:`render_program` gave it.

    The call arrives in ABI order -- references then scalars, each sorted by name -- which is the
    order the C and Fortran legs emit and has nothing to do with the dace program's parameter
    order. Rebuild it by NAME: the rendered parameters positionally in their own order, the
    body-only symbols as keywords, and the shape-inferred symbols dropped.
    """
    abi = hkir.abi_param_order()
    if node.keywords or len(node.args) != len(abi):
        raise ValueError(f"call to {hkir.kernel_name!r} passes {len(node.args)} arguments for the ABI order {abi}")
    arg_of = dict(zip(abi, node.args, strict=False))
    emitted_from = {emitted: original for original, emitted in rendered.renames.items()}
    inferred = inferred_symbols(rendered)
    args: list[ast.expr] = []
    for param in rendered.params:
        pname = param.split(":", 1)[0].strip()
        original = emitted_from.get(pname, pname)
        if original not in arg_of:
            raise ValueError(f"{hkir.kernel_name!r} takes {pname!r}, which its call site does not pass")
        args.append(arg_of[original])
    # A symbol the emitter MINTED (a hoisted compound extent) has no argument slot; its recipe
    # names the helper's own parameters, so the call site's arguments spell it. Recipes are in
    # dependency order, so each is resolved against the ones already bound.
    bound: dict[str, ast.expr] = dict(arg_of)
    for sym, recipe in rendered.symbol_defs:
        bound.setdefault(sym, SubstituteLoads(bound).visit(ast.parse(recipe, mode="eval")).body)
    keywords: list[ast.keyword] = []
    for sym in rendered.symbol_names:
        if sym in inferred:
            continue  # dace solves it from the argument shape; passing it too is an error there
        original = emitted_from.get(sym, sym)
        if original not in bound:
            raise ValueError(
                f"{hkir.kernel_name!r} needs {sym!r}, which appears in no parameter shape and which "
                f"its call site does not pass; dace cannot bind it"
            )
        keywords.append(ast.keyword(arg=sym, value=bound[original]))
    node.args = args
    node.keywords = keywords


def bind_helper_calls(
    body: Sequence[ast.stmt], rendered_by_name: dict[str, RenderedProgram], kir_by_name: dict[str, KernelIR]
) -> None:
    """Rewrite every call in ``body`` that names one of the rendered helpers."""
    for stmt in body:
        for node in walk_nodes(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in rendered_by_name:
                bind_helper_call(node, kir_by_name[node.func.id], rendered_by_name[node.func.id])


def returns_removed(stmts: Sequence[ast.stmt], tail: Sequence[ast.stmt], name: str) -> list[ast.stmt]:
    """``stmts`` followed by ``tail``, with every VALUELESS ``return`` gone.

    A branch that returns drops ``tail``, which is exactly what the return said; a branch that
    falls through carries it, so the statements after an escaping ``if`` move into both of its arms
    rather than staying where the return would have skipped them. See :func:`body_without_returns`.

    A return that carries a VALUE stays: a rank-0 helper is emitted as a by-value ``@dc.program``
    and dace binds its result at the call site, so the return is the helper's answer rather than
    the out-param form's terminator. The statements after it are dead in python too, and go.
    """
    out: list[ast.stmt] = []
    for index, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                out.append(stmt)
            return out
        if not any(isinstance(node, ast.Return) for node in walk_nodes(stmt)):
            out.append(stmt)
            continue
        if not isinstance(stmt, ast.If):
            raise NotImplementedError(
                f"program {name!r} returns from inside a {type(stmt).__name__.lower()}, which has no "
                f"fall-through arm to carry the statements after it"
            )
        rest = returns_removed(stmts[index + 1 :], tail, name)
        body = returns_removed(stmt.body, rest, name)
        orelse = returns_removed(stmt.orelse, copy.deepcopy(rest), name)
        out.append(rebuilt_if(stmt, body, orelse))
        return out
    return [*out, *tail]


def rebuilt_if(stmt: ast.If, body: list[ast.stmt], orelse: list[ast.stmt]) -> ast.If:
    """``stmt`` with new branches, located where the original was."""
    node = ast.If(test=stmt.test, body=body or [ast.Pass()], orelse=orelse)
    ast.copy_location(node, stmt)
    return ast.fix_missing_locations(node)


def without_returns(hkir: KernelIR, name: str) -> KernelIR:
    """``hkir`` with no VALUELESS ``return`` left in its body, for a program dace calls as a callee.

    A ``return`` inside a nested ``@dc.program`` returns from the CALLER: dace splices the callee's
    ``ReturnBlock`` into the caller's own control flow, so every statement after the CALL is
    unreachable and its outputs keep whatever the driver allocated, with nothing raised. A return
    in tail position of the whole body is dead and goes; an earlier one becomes the branch it
    already was, with the statements it skipped moved under the arm that reaches them. A by-value
    return is the helper's ANSWER and stays -- see :func:`returns_removed`.

    A copy: the same KernelIR feeds the C and Fortran legs, where a return is a return.
    """
    tree = copy.deepcopy(hkir.tree)
    tree.body = returns_removed(tree.body, [], name)
    return dataclasses.replace(hkir, tree=tree)


def render_helper_closure(kir: KernelIR, main: RenderedProgram) -> list[tuple[KernelIR, RenderedProgram]]:
    """Render every kept helper the kernel reaches, callees included, in definition-before-use order.

    A helper is free to call a SIBLING, so the set is closed by walking what each rendered body
    still calls. Python binds the name at call time, but emitting a callee first keeps the module
    readable and matches what the C leg's prototypes buy there.
    """
    by_name = {h.kernel_name: h for h in kir.helpers}
    ordered: list[tuple[KernelIR, RenderedProgram]] = []
    done: OrderedSet[str] = OrderedSet()

    def visit(owner: KernelIR, name: str) -> None:
        if name in done:
            return
        done.add(name)
        hkir = by_name[name]
        binding = helper_call_bindings(owner, hkir, kir.pinned_consts or {})
        # Vocabulary first: a caller recipe that names one of the helper's own parameters is a
        # better spelling for an extent than a symbol minted for it.
        settled = with_solvable_extents(with_helper_vocabulary(hkir, binding))
        # Returns go before render_program, not after: the duplication this can make of the
        # statements past a branch rebinds a view, and the passes that version such a rebinding run
        # in there.
        rendered = render_program(without_returns(settled, name), name, kir.helpers, nested=True)
        refuse_unsound_callee(rendered, name, owner.tree, hkir, {sy.name for sy in kir.symbols})
        for callee in called_helpers(rendered.body, kir.helpers):
            visit(hkir, callee)
        ordered.append((hkir, rendered))

    for name in called_helpers(main.body, kir.helpers):
        visit(kir, name)
    return ordered


def substituted_extent(token: object, substitutions: dict[str, str]) -> str:
    """``token`` with every substituted symbol spelled as the expression its call site binds it to."""
    if not substitutions:
        return str(token)
    return IDENT_RE.sub(
        lambda m: f"({substitutions[m.group()]})" if m.group() in substitutions else m.group(), str(token)
    )


def allocation_shapes(body: Sequence[ast.stmt]) -> dict[str, list[str]]:
    """``{local: its allocation's per-axis extents}`` for every ``<local> = np.empty(...)`` in ``body``."""
    found: dict[str, list[str]] = {}
    for stmt in body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            continue
        shape = shape_argument(stmt.value)
        if shape is None:
            continue
        elements = shape.elts if isinstance(shape, (ast.Tuple, ast.List)) else [shape]
        found[stmt.targets[0].id] = [ast.unparse(element) for element in elements]
    return found


def full_slice_target(target: ast.expr) -> str | None:
    """The array name a ``<name>[:] = ...`` statement writes WHOLE, or ``None`` for anything else."""
    if isinstance(target, ast.Name):
        return target.id
    if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)):
        return None
    element = target.slice
    if isinstance(element, ast.Slice) and element.lower is None and element.upper is None and element.step is None:
        return target.value.id
    return None


def output_write_extents(
    main: RenderedProgram, declared: dict[str, tuple[str, ...]], pinned: dict[str, PinnedValue] | None = None
) -> list[tuple[str, str, list[str], list[str]]]:
    """``(array, workspace, declared extents, workspace extents)`` per whole-array copy in ``main``.

    One entry per ``<declared array>[:] = <workspace>`` the kernel performs, with the pinned knobs
    already substituted into both sides. The two extent lists are the same quantity spelled by the
    MANIFEST and by the reference's own body, which is what makes them comparable at all.
    """
    literals = {name: str(value) for name, value in (pinned or {}).items()}
    allocated = allocation_shapes(main.body)
    pairs: list[tuple[str, str, list[str], list[str]]] = []
    for stmt in main.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.value, ast.Name)):
            continue
        name = full_slice_target(stmt.targets[0])
        source = allocated.get(stmt.value.id)
        if name is None or source is None or name not in declared:
            continue
        target = [substituted_extent(token, literals) for token in declared[name]]
        source = [substituted_extent(token, literals) for token in source]
        if len(target) != len(source):
            continue  # a rank difference is a broadcast the frontend decides, not a spelling
        pairs.append((name, stmt.value.id, target, source))
    return pairs
