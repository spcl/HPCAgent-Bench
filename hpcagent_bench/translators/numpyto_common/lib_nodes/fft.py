"""``np.fft.*`` lowering: naive DFT loops, or FFTW-backed markers when the target asks for ``library``."""

import ast
import copy
import math
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import const_int, name_
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import kwarg_or_pos
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import const_, const_or_name, wrap_for_loops

__all__ = [
    "FFTN_LIBRARY_MARKER",
    "FFT_LIBRARY_MARKER",
    "NORM_KIND",
    "expand_dft_1d_library",
    "expand_dftn",
    "expand_dftn_library",
    "expand_fft",
    "expand_fftfreq",
    "expand_fftn",
    "expand_ifft",
    "expand_ifftn",
    "read_fft_axes",
    "read_fft_norm",
    "supplied",
]

#: Pseudo-call a library-capable target renders as a whole-array 1-D DFT (FFTW3 for
#: C/C++/Fortran, numba ``objmode`` into ``numpy.fft``). Emitted only under ``library``
#: (DaCe never asks). Args: ``(out, src, n, inverse_flag, norm_kind)`` where
#: ``norm_kind`` is 0/1/2 for backward/forward/ortho (used by numba; native emitters apply
#: the norm themselves).
FFT_LIBRARY_MARKER = "__fft_1d_library"

#: Pseudo-call C/C++ renders as one FFTW3 ``fftw_plan_many_dft`` over a contiguous block
#: of axes (leading or trailing, rest batched). Emitted only under ``library_nd``. Args:
#: ``(out, src, inverse_flag, norm_kind, n_transform_axes, leading_flag, *extents)``.
FFTN_LIBRARY_MARKER = "__fftn_library"


def supplied(node: ast.expr | None) -> ast.expr | None:
    """``node``, or ``None`` for an argument left out or passed as a literal ``None``."""
    return None if isinstance(node, ast.Constant) and node.value is None else node


def read_fft_norm(args: Sequence[ast.expr], kwargs: list[ast.keyword] | None) -> str:
    """``norm`` of an ``np.fft.*`` call from keyword or positional slot 3: backward (default)/forward/ortho; anything else refused."""
    node = supplied(kwarg_or_pos(args, kwargs, 3, "norm"))
    if node is None:
        return "backward"
    if isinstance(node, ast.Constant) and node.value in ("backward", "forward", "ortho"):
        return node.value
    raise NotImplementedError(f"np.fft.*: norm must be a literal, got {ast.unparse(node)}")


def read_fft_axes(args: Sequence[ast.expr], kwargs: list[ast.keyword] | None, rank: int, is_n: bool) -> list[int]:
    """Transform axes for an ``np.fft.*`` call: fft/ifft single axis (default last), fftn/ifftn axes (default all), fft2/ifft2 last two; negatives wrap modulo rank."""

    def norm_(a: int) -> int:
        # An axis past the rank means the recorded rank is wrong; declining is the sizer's contract.
        pos = a + rank if a < 0 else a
        if not 0 <= pos < rank:
            raise NotImplementedError(f"np.fft.*: axis {a} is outside the operand rank {rank}")
        return pos

    def literal(node: ast.expr) -> int:
        axis = const_int(node)
        if axis is None:
            raise NotImplementedError(f"np.fft.*: axis must be an integer literal, got {ast.unparse(node)}")
        return norm_(axis)

    spec = supplied(kwarg_or_pos(args, kwargs, 2, "axes" if is_n else "axis"))
    if spec is None:
        return list(range(rank)) if is_n else [rank - 1]  # default: every axis / the last one
    if not is_n:
        return [literal(spec)]
    if not isinstance(spec, (ast.Tuple, ast.List)):
        raise NotImplementedError(f"np.fft.*: axes must be a literal sequence, got {ast.unparse(spec)}")
    return [literal(e) for e in spec.elts]


#: ``norm=`` encoded as a small int for :data:`FFT_LIBRARY_MARKER` (emitters render C from
#: an AST, so the string never crosses the boundary).
NORM_KIND = {"backward": 0, "forward": 1, "ortho": 2}


def expand_dft_1d_library(target: ast.Name, src: ast.Name, n: str, inverse: bool, norm: str) -> list[ast.stmt]:
    """Whole-array 1-D DFT via :data:`FFT_LIBRARY_MARKER` (one statement, no loop; backend renderer applies norm)."""
    call = ast.Call(
        func=name_(FFT_LIBRARY_MARKER),
        args=[
            name_(target.id),
            name_(src.id),
            const_or_name(n),
            const_(1 if inverse else 0),
            const_(NORM_KIND[norm]),
        ],
        keywords=[],
    )
    return [ast.Expr(value=call)]


def expand_dftn_library(
    target: ast.Name, src: ast.Name, shape: tuple[str, ...], taxes: list[int], inverse: bool, norm: str
) -> list[ast.stmt]:
    """N-D (or batched 1-D) DFT via :data:`FFTN_LIBRARY_MARKER` -- O(P log P) per transform. The
    transform axes must be one contiguous run touching either end of the shape; the caller checks."""
    leading = taxes[0] == 0
    call = ast.Call(
        func=name_(FFTN_LIBRARY_MARKER),
        args=[
            name_(target.id),
            name_(src.id),
            const_(1 if inverse else 0),
            const_(NORM_KIND[norm]),
            const_(len(taxes)),
            const_(1 if leading else 0),
            *[const_or_name(e) for e in shape],
        ],
        keywords=[],
    )
    return [ast.Expr(value=call)]


def expand_dftn(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    inverse: bool,
    is_n: bool = True,
    kwargs: list[ast.keyword] | None = None,
    library: bool = False,
    library_nd: bool = False,
) -> list[ast.stmt]:
    """``out = np.fft.fft/ifft/fft2/ifft2/fftn/ifftn(x)`` -> a DFT.

    ``library`` (rank 1 only) emits :data:`FFT_LIBRARY_MARKER`; ``library_nd`` (C/C++ only) also
    renders a transform over a contiguous end-touching run of axes as
    :data:`FFTN_LIBRARY_MARKER` (one ``fftw_plan_many_dft``). Batched/N-D transforms otherwise
    keep the naive loop, which is O(prod(N_t)^2) over transform axes ``T``:
    ``out[o] = sum_{n_t, t in T} x[src] * exp(-2j*pi * sum_t o_t n_t / N_t)``. The inverse uses
    ``+2j*pi`` and divides by ``prod(N_t)``; the phase numerator is float so ``/ N_t`` is real
    division.
    """
    src = args[0] if args else None
    if not isinstance(src, ast.Name):
        raise NotImplementedError("np.fft.* needs a bare Name operand")
    shape = shape_table.get(src.id)
    if not shape:
        raise NotImplementedError("np.fft.*: source shape unknown")
    rank = len(shape)
    length = supplied(kwarg_or_pos(args, kwargs, 1, "s" if is_n else "n"))
    if length is not None:
        raise NotImplementedError(f"np.fft.*: a transform length crops or pads, got {ast.unparse(length)}")
    taxes = read_fft_axes(args, kwargs, rank, is_n)
    if library and rank == 1:
        return expand_dft_1d_library(target, src, shape[0], inverse, read_fft_norm(args, kwargs))
    contiguous = taxes == list(range(taxes[0], taxes[0] + len(taxes))) if taxes else False
    if library_nd and contiguous and (taxes[0] == 0 or taxes[-1] == rank - 1):
        return expand_dftn_library(target, src, tuple(shape), taxes, inverse, read_fft_norm(args, kwargs))
    # Output index iterators (one per axis); summation iterators only for the
    # transform axes. The source index uses the summation iterator on transform
    # axes and the (fixed) output iterator on batch axes.
    o_iters = [f"__fk{i}" for i in range(rank)]
    n_iters = {t: f"__fn{t}" for t in taxes}
    o_slot = name_(o_iters[0]) if rank == 1 else ast.Tuple(elts=[name_(o) for o in o_iters], ctx=ast.Load())
    src_idx: list[ast.expr] = [(name_(n_iters[d]) if d in taxes else name_(o_iters[d])) for d in range(rank)]
    src_slot = src_idx[0] if rank == 1 else ast.Tuple(elts=src_idx, ctx=ast.Load())
    out_k = ast.Subscript(value=name_(target.id), slice=o_slot, ctx=ast.Store())
    out_k_load = ast.Subscript(value=name_(target.id), slice=o_slot, ctx=ast.Load())
    # Emit pi as a numeric literal (backend-agnostic): this expander runs after
    # MathRewriter, so an ``np.pi`` Attribute would reach the emitter unlowered.
    pi = const_(math.pi)
    # total phase = sum_{t in T} (2.0 * pi * o_t * n_t) / N_t
    phase: ast.expr | None = None
    for t in taxes:
        num = ast.BinOp(
            left=ast.BinOp(
                left=ast.BinOp(left=const_(2.0), op=ast.Mult(), right=pi), op=ast.Mult(), right=name_(o_iters[t])
            ),
            op=ast.Mult(),
            right=name_(n_iters[t]),
        )
        term = ast.BinOp(left=num, op=ast.Div(), right=const_or_name(shape[t]))
        phase = term if phase is None else ast.BinOp(left=phase, op=ast.Add(), right=term)
    if phase is None:
        raise NotImplementedError("np.fft.*: no transform axes")
    sign = const_(1j) if inverse else const_(-1j)
    # Emit the already-lowered bare ``exp`` (not ``np.exp``): this expander runs
    # after ``MathRewriter`` (np.exp -> exp), so ``np.exp`` here would reach the
    # emitter unlowered. The emitter routes ``exp`` of a complex operand to ``cexp``.
    twiddle = ast.Call(func=name_("exp"), args=[ast.BinOp(left=sign, op=ast.Mult(), right=phase)], keywords=[])
    src_n = ast.Subscript(value=name_(src.id), slice=src_slot, ctx=ast.Load())
    acc = ast.AugAssign(target=out_k, op=ast.Add(), value=ast.BinOp(left=src_n, op=ast.Mult(), right=twiddle))
    inner = wrap_for_loops([n_iters[t] for t in taxes], [shape[t] for t in taxes], [acc])
    body: list[ast.stmt] = [ast.Assign(targets=[out_k], value=const_(0j)), *inner]
    # numpy ``norm``: 'backward' (default) puts ``1/prod(N)`` on the INVERSE; 'forward' puts it on
    # the FORWARD; 'ortho' puts ``1/sqrt(prod(N))`` on BOTH. Divide when this direction carries it.
    norm = read_fft_norm(args, kwargs)
    if norm == "ortho" or ((norm == "forward") != inverse):
        denom = const_or_name(shape[taxes[0]])
        for t in taxes[1:]:
            denom = ast.BinOp(left=denom, op=ast.Mult(), right=const_or_name(shape[t]))
        if norm == "ortho":
            # ``prod(N_t)`` is integer; gfortran rejects ``sqrt`` of an integer, so coerce via ``* 1.0``.
            denom = ast.BinOp(left=denom, op=ast.Mult(), right=const_(1.0))
            denom = ast.Call(func=name_("sqrt"), args=[denom], keywords=[])
        body.append(ast.Assign(targets=[out_k], value=ast.BinOp(left=out_k_load, op=ast.Div(), right=denom)))
    return wrap_for_loops(o_iters, list(shape), body)


def expand_fftn(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
    library: bool = False,
    library_nd: bool = False,
) -> list[ast.stmt]:
    """Expand ``np.fft.fftn``."""
    return expand_dftn(
        target, args, shape_table, inverse=False, is_n=True, kwargs=kwargs, library=library, library_nd=library_nd
    )


def expand_ifftn(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
    library: bool = False,
    library_nd: bool = False,
) -> list[ast.stmt]:
    """Expand ``np.fft.ifftn``."""
    return expand_dftn(
        target, args, shape_table, inverse=True, is_n=True, kwargs=kwargs, library=library, library_nd=library_nd
    )


def expand_fft(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
    library: bool = False,
    library_nd: bool = False,
) -> list[ast.stmt]:
    """Expand ``np.fft.fft``."""
    # 1-D DFT along a single ``axis`` (default last); for a 1-D input == fftn.
    return expand_dftn(
        target, args, shape_table, inverse=False, is_n=False, kwargs=kwargs, library=library, library_nd=library_nd
    )


def expand_ifft(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
    library: bool = False,
    library_nd: bool = False,
) -> list[ast.stmt]:
    """Expand ``np.fft.ifft``."""
    return expand_dftn(
        target, args, shape_table, inverse=True, is_n=False, kwargs=kwargs, library=library, library_nd=library_nd
    )


def expand_fftfreq(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``np.fft.fftfreq(n, d=1.0)`` -> ``out[i] = (i if i <= (n-1)//2 else i-n) / (n * d)``
    (real division; matches numpy for even and odd n).
    """
    if not args:
        raise NotImplementedError("np.fft.fftfreq needs the sample count n")
    n = args[0]
    d_node = kwarg_or_pos(args, kwargs, 1, "d")
    if d_node is None:
        d_node = const_(1.0)
    it = "__ff"
    half = ast.BinOp(
        left=ast.BinOp(left=copy.deepcopy(n), op=ast.Sub(), right=const_(1)), op=ast.FloorDiv(), right=const_(2)
    )
    numer = ast.IfExp(
        test=ast.Compare(left=name_(it), ops=[ast.LtE()], comparators=[half]),
        body=name_(it),
        orelse=ast.BinOp(left=name_(it), op=ast.Sub(), right=copy.deepcopy(n)),
    )
    denom = ast.BinOp(left=copy.deepcopy(n), op=ast.Mult(), right=copy.deepcopy(d_node))
    body: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Subscript(value=name_(target.id), slice=name_(it), ctx=ast.Store())],
            value=ast.BinOp(left=numer, op=ast.Div(), right=denom),
        )
    ]
    return wrap_for_loops([it], [copy.deepcopy(n)], body)
