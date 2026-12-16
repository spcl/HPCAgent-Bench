# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind the helper programs the inlined form keeps to their call sites: symbol vocabulary, solvable extents and the
helper closure."""

import ast
import copy
import dataclasses
from collections.abc import Sequence

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_c.dace.extents import shape_argument
from hpcagent_bench.translators.numpyto_c.dace.render import (
    RenderedProgram,
    caller_side_recipe,
    folded_with_constants,
    render_program,
)
from hpcagent_bench.translators.numpyto_c.dace.symbols import called_helpers
from hpcagent_bench.translators.numpyto_common.ast_build import (
    RenameNames,
    SubstituteLoads,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.frontend import PinnedValue, fold_shape_expr
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR

__all__ = [
    "HelperBinding",
    "allocation_shapes",
    "bind_caller_expressions",
    "bind_helper_call",
    "bind_helper_calls",
    "bind_symbol_arguments",
    "captured_parameter_names",
    "full_slice_target",
    "helper_call_bindings",
    "inferred_symbols",
    "output_write_extents",
    "rebuilt_if",
    "render_helper_closure",
    "returns_removed",
    "substituted_extent",
    "transitive_rename",
    "with_helper_vocabulary",
    "with_solvable_extents",
    "without_returns",
]


@dataclasses.dataclass(slots=True)
class HelperBinding:
    """What one call site says about a kept helper's symbols."""

    aliases: dict[str, str] = dataclasses.field(default_factory=dict)
    constants: dict[str, PinnedValue] = dataclasses.field(default_factory=dict)
    collapse: dict[str, str] = dataclasses.field(default_factory=dict)
    expressions: dict[str, str] = dataclasses.field(default_factory=dict)
    pinned: dict[str, PinnedValue] = dataclasses.field(default_factory=dict)


def captured_parameter_names(hkir: KernelIR, abi: list[str], args: Sequence[ast.expr]) -> list[str]:
    """The helper parameters whose NAME the descriptors already spell for a DIFFERENT quantity."""
    extents = {s.name for s in hkir.symbols} | {d.name for d in hkir.scalars}
    spelled = {ident for arr in hkir.arrays for dim in arr.shape for ident in IDENT_RE.findall(str(dim))}
    return sorted(
        pname
        for pname, arg in zip(abi, args, strict=False)
        if pname in extents and pname in spelled and not (isinstance(arg, ast.Name) and arg.id == pname)
    )


def helper_call_bindings(owner: KernelIR, hkir: KernelIR, pinned: dict[str, PinnedValue]) -> HelperBinding:
    """What the helper's call site says about its symbols."""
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
    captured = captured_parameter_names(hkir, abi, node.args)
    binding = HelperBinding(pinned=dict(pinned))
    arguments = list(zip(abi, node.args, strict=False))
    bind_symbol_arguments(binding, arguments, own, pinned, captured)
    # A SCALAR parameter handed the very caller symbol one of the helper's own symbols already stands for is that symbol
    # under a second name.
    for pname, arg in arguments if len(calls) == 1 else []:
        if pname not in scalar_names or not isinstance(arg, ast.Name):
            continue
        canonical = binding.aliases.get(arg.id, arg.id if arg.id in own else None)
        if canonical is not None and canonical != pname:
            binding.collapse[pname] = canonical
    # Scalars too, not only symbols: an extent the CALL SITE computes arrives as an integer scalar parameter
    # (``c_out_per_group``) and only becomes a dc.symbol later, when render_program sees it size an array.
    bind_caller_expressions(binding, owner.tree, arguments, own, own | scalar_names, pinned)
    # An alias of a name to ITSELF retires the parameter it names; it is only here so a second parameter bound to the
    # same argument collapses onto it.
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
        # A bare Name only: the helper's name stands for THIS extent, and an expression is not one the helper has a name
        # for.
        if pname not in own or not isinstance(arg, ast.Name):
            continue
        if arg.id in pinned:
            binding.constants[pname] = pinned[arg.id]
        elif arg.id in own:
            bound_to.setdefault(arg.id, []).append(pname)
    for caller_name, names in bound_to.items():
        # A CAPTURED name cannot be the one kept: the descriptors already spell the caller's quantity with it, so
        # keeping it would leave one symbol standing for two extents.
        usable = [pname for pname in names if pname not in captured] or names
        binding.aliases[caller_name] = usable[0]
        for pname in names:
            if pname != usable[0]:
                binding.collapse[pname] = usable[0]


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
        # A bare Name is the caller's own local for the quantity, so its DEFINITION is the expression a descriptor would
        # have been written with.
        recipe = caller_side_recipe(owner, arg, pinned)
        if not recipe:
            continue
        # A recipe that folds to ONE name the helper already holds is that name: with ``groups`` pinned to 1,
        # ``c_out_per_group = out_channels // groups`` IS ``out_channels``, and keeping both leaves the body writing
        # ``c_out_per_group`` columns into a ``bias`` declared ``out_channels`` long.
        if IDENT_RE.fullmatch(recipe) and recipe in own and recipe != pname:
            binding.collapse[pname] = recipe
        elif recipe in binding.expressions:
            # TWO parameters computed the same way.
            ambiguous.add(recipe)
        else:
            binding.expressions[recipe] = pname
    for recipe in ambiguous:
        binding.expressions.pop(recipe, None)


def transitive_rename(mapping: dict[str, str]) -> dict[str, str]:
    """``mapping`` with every value chased through the map to its FINAL name."""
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
    """``hkir`` with aliased caller symbols respelled to the helper's own and call-pinned symbols recorded as constants."""
    if not (binding.aliases or binding.constants or binding.collapse or binding.expressions):
        return hkir
    respelling = transitive_rename({**binding.aliases, **binding.collapse})
    collapse = {name: respelling[name] for name in binding.collapse}

    def respell(token: str) -> str:
        # Whole-dimension first: a match on the caller's recipe replaces the extent outright, and respelling its
        # identifiers one at a time would leave a different expression behind.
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
    """``hkir`` with every parameter extent dace cannot SOLVE replaced by one symbol of its own."""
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
    # A symbol the rewrite left in no shape is one dace can neither solve nor accept: passing a keyword the callee does
    # not take is a DaceSyntaxError, so retire it here.
    standing = {i for a in arrays for d in a.shape for i in IDENT_RE.findall(str(d))} | body_names
    return dataclasses.replace(hkir, arrays=arrays, symbols=[s for s in hkir.symbols if s.name in standing])


def inferred_symbols(rendered: RenderedProgram) -> set[str]:
    """The rendered program's symbols dace reads off an ARGUMENT's shape rather than being passed."""
    named: set[str] = set()
    for param in rendered.params:
        annotation = param.partition(":")[2]
        named.update(IDENT_RE.findall(annotation))
    return {s for s in rendered.symbol_names if s in named}


def bind_helper_call(node: ast.Call, hkir: KernelIR, rendered: RenderedProgram) -> None:
    """Rewrite one call to a kept helper onto the signature :func:`render_program` gave it."""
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
    # A symbol the emitter MINTED (a hoisted compound extent) has no argument slot; its recipe names the helper's own
    # parameters, so the call site's arguments spell it.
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
    """``stmts`` followed by ``tail``, with every VALUELESS ``return`` gone."""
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
    """``hkir`` with no VALUELESS ``return`` left in its body, for a program dace calls as a callee."""
    tree = copy.deepcopy(hkir.tree)
    tree.body = returns_removed(tree.body, [], name)
    return dataclasses.replace(hkir, tree=tree)


def render_helper_closure(kir: KernelIR, main: RenderedProgram) -> list[tuple[KernelIR, RenderedProgram]]:
    """Render every kept helper the kernel reaches, callees included, in definition-before-use order."""
    by_name = {h.kernel_name: h for h in kir.helpers}
    ordered: list[tuple[KernelIR, RenderedProgram]] = []
    done: OrderedSet[str] = OrderedSet()

    def visit(owner: KernelIR, name: str) -> None:
        if name in done:
            return
        done.add(name)
        hkir = by_name[name]
        binding = helper_call_bindings(owner, hkir, kir.pinned_consts or {})
        # Vocabulary first: a caller recipe that names one of the helper's own parameters is a better spelling for an
        # extent than a symbol minted for it.
        settled = with_solvable_extents(with_helper_vocabulary(hkir, binding))
        # Returns go before render_program, not after: the duplication this can make of the statements past a branch
        # rebinds a view, and the passes that version such a rebinding run in there.
        rendered = render_program(without_returns(settled, name), name, kir.helpers, nested=True)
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
    """``(array, workspace, declared extents, workspace extents)`` per whole-array copy in ``main``."""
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
