"""Fortran 2008 emitter walking the same KernelIR that NumpyToC produces, exported with bind(C, name=...)."""

import ast
import copy
import dataclasses
import functools
import math
import re
from collections.abc import Callable, Collection, Sequence
from typing import ClassVar, Optional

from hpcagent_bench.translators.numpyto_common import dtypes, operators, parallelism
from hpcagent_bench.translators.numpyto_common.ast_build import (
    ALL_BLOCK_FIELDS,
    const_int,
    line_of,
    map_blocks,
    name_,
    refuse_negative_int_power,
    set_field,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers import fftw
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import (
    CONJ_ATTRS,
    REAL_IMAG_ATTRS,
    is_numpy_module,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.pinned import pinned_knobs
from hpcagent_bench.translators.numpyto_common.emit_helpers.sort import sort_call
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import (
    IDENT_RE,
    loop_target_names,
    mentions_ident,
    mentions_word,
)
from hpcagent_bench.translators.numpyto_common.emitter import (
    BaseEmitter,
    TupleTargetSplitter,
    fp8_dtypes_used,
    fp8_function_names,
    index_rank_error,
)
from hpcagent_bench.translators.numpyto_common.frontend import names_used_as_int
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR, descs, is_alloc_marker
from hpcagent_bench.translators.numpyto_common.lib_nodes import (
    BLAS_GEMM_MARKER,
    BLAS_GEMM_STRIDED_MARKER,
    FFT_LIBRARY_MARKER,
    SORT_LIBRARY_MARKER,
)
from hpcagent_bench.translators.numpyto_common.lowering import (
    MATH_INTRINSIC_NAMES,
    helper_returns_int,
    integer_valued_locals,
    kernel_float_dtype,
    walk_complex,
)
from hpcagent_bench.translators.numpyto_fortran.intrinsics import literal_axis, reshape_dims

__all__ = [
    "ABS_ATTRS",
    "BINOP_",
    "BITWISE_BINOPS",
    "BITWISE_INT_CALL_NAMES",
    "BOOLOP_",
    "CMPOP_",
    "DIM_REDUCTION_INTRINSICS",
    "FFT_MARKER_NAMES",
    "FORTRAN_FN_EXPR_",
    "FORTRAN_FP8_NAMES",
    "FORTRAN_INTRINSICS",
    "FORTRAN_NAME_LIMIT",
    "FP8_HELPER_SRC",
    "HELPER_RET",
    "INT_CALLS_ARGDEP",
    "INT_CONV_INTRINSIC",
    "INT_EXTRACTING_CALLS",
    "INT_RETURNING_CALLS",
    "MAX_CALL_NAMES",
    "MAX_LINE_COLS",
    "MINMAX_CALL_NAMES",
    "NUMPY_INT_CASTS",
    "ONE_OPERAND_CALLS",
    "PURE_INT_CASTS",
    "PURE_VIEW_FNS",
    "QSORT_INTERFACE",
    "REAL_ARG_INTRINSICS",
    "SHAPE_TOKEN_INTRINSICS",
    "SORT_MARKER_NAMES",
    "SYMBOL_INT_TAG",
    "TWO_OPERAND_CALLS",
    "UNARY_MATH_ATTRS",
    "WHOLE_ARRAY_REDUCTIONS",
    "WRAP_COL",
    "ZEROS_MARKER_NAMES",
    "FortranBodyEmitter",
    "FortranRenameTemps",
    "HoistHelperCallVisitor",
    "HoistIfExpVisitor",
    "LocalArrayDecls",
    "LocalTyping",
    "add_bitwise_operands",
    "array_decl",
    "assigned_bool_literal",
    "case_safe_name",
    "coerce_to_fortran_type",
    "collect_implicit_locals",
    "complex_tag_for",
    "constant_tuple_element",
    "contained_procedures",
    "copied_element_dtypes",
    "double_kind",
    "emit_fortran",
    "emit_fortran_helper",
    "emit_fortran_omp",
    "fftw_interface",
    "floordiv_int_helper",
    "floordiv_real_helper",
    "format_subroutine",
    "fortran_case_map",
    "fortran_literal",
    "fortran_safe",
    "fortran_safe_token",
    "fortran_shape_binop",
    "fortran_shape_expr",
    "fortran_type",
    "fp8_contained",
    "helper_abi_order",
    "helper_dummy_decls",
    "helper_local_array_decls",
    "hoist_ifexp",
    "hoist_ifexp_stmts",
    "hoist_nested_helper_calls",
    "implicit_int_kinds",
    "index_aliases",
    "int_cast_operand",
    "is_scalar_access",
    "kinded_shape_operand",
    "libm_interface",
    "logical_locals_",
    "merge_used_procedures",
    "nan_minmax_helper",
    "peel_int_casts",
    "pinned_const_decls",
    "prepared_body_emitter",
    "produces_logical",
    "pure_index_root",
    "rebind_loop_tokens",
    "record_helper_call_shapes",
    "record_ifexp_temp_dtypes",
    "rename_helper_to_fortran_safe",
    "renamed_descriptors",
    "renamed_side_tables",
    "reprime_before_continue",
    "round_even_helper",
    "scalar_decl",
    "shape_token_uses_unknown",
    "sign_helper",
    "signature_decls",
    "sort_helper_name",
    "sort_helpers",
    "supplies_no_values",
    "symbol_decl",
    "to_fortran_shape_token",
    "type_suffix",
    "unprotected",
    "value_assignments",
    "wrap_fortran_line",
    "wrap_fortran_text",
]

# Fortran intrinsic / fn-expr tables live in numpyto_common.operators, aliased here
# so existing call sites (and the public FORTRAN_INTRINSICS name) are unchanged.
FORTRAN_INTRINSICS = operators.FORTRAN_INTRINSICS
FORTRAN_FN_EXPR_ = operators.FORTRAN_FN_EXPR

#: Integer-returning conversion intrinsics (numpy name -> Fortran name), emitted with
#: an explicit int64 ABI kind. floor/ceil are excluded: numpy floor/ceil return a
#: float and must not overflow, so they lower to an AINT-based float form instead.
INT_CONV_INTRINSIC: dict[str, str] = {"int": "INT"}


def fortran_type(dtype: str) -> str:
    """The Fortran type of NumPy ``dtype``; a dtype with no Fortran kind (float16/128, complex256) raises."""
    # Single dtype registry (numpyto_common.dtypes); int is int64 (canonical).
    return dtypes.fortran_kind(dtype)


#: Contained-procedure names per fp8 format, keyed by the canonical registry dtype.
#: No leading underscores (unlike C's __npb_*): a Fortran identifier may not start with one.
FORTRAN_FP8_NAMES = fp8_function_names("npb_")

#: Contained procedures implementing one fp8 format, keyed by canonical dtype (a value is
#: 1-byte storage, promoted to real(c_float) to compute); verified bit-exact against ml_dtypes.
FP8_HELPER_SRC = {
    "float8_e4m3": """
    pure function npb_e4m3_to_f32(b) result(r)
        use, intrinsic :: iso_c_binding
        integer(c_int8_t), intent(in) :: b
        real(c_float) :: r
        integer(c_int32_t) :: bb, s, e, m, u, ex, mm
        bb = iand(int(b, c_int32_t), 255)
        s = ishft(bb, -7)
        e = iand(ishft(bb, -3), 15)
        m = iand(bb, 7)
        if (e == 15 .and. m == 7) then
            u = ior(ishft(s, 31), int(z'7fc00000', c_int32_t))
        else if (e == 0) then
            if (m == 0) then
                u = ishft(s, 31)
            else
                ex = -6
                mm = m
                do while (iand(mm, 8) == 0)
                    mm = ishft(mm, 1)
                    ex = ex - 1
                end do
                u = ior(ior(ishft(s, 31), ishft(ex + 127, 23)), ishft(iand(mm, 7), 20))
            end if
        else
            u = ior(ior(ishft(s, 31), ishft(e + 120, 23)), ishft(m, 20))
        end if
        r = transfer(u, 0.0_c_float)
    end function npb_e4m3_to_f32

    pure function npb_f32_to_e4m3(f) result(b)
        use, intrinsic :: iso_c_binding
        real(c_float), intent(in) :: f
        integer(c_int8_t) :: b
        integer(c_int32_t) :: u, s, rest, e, m, m3, sticky, half, lsb, drop, out
        u = transfer(f, 0_c_int32_t)
        s = iand(ishft(u, -31), 1)
        rest = iand(u, int(z'7fffffff', c_int32_t))
        if (rest >= int(z'7f800000', c_int32_t)) then
            out = ior(ishft(s, 7), 127)
        else
            e = ishft(rest, -23) - 127
            m = iand(rest, int(z'7fffff', c_int32_t))
            if (e >= -6) then
                drop = 20
                m3 = ishft(m, -drop)
                lsb = iand(m3, 1)
                half = ishft(1, drop - 1)
                sticky = iand(m, ishft(1, drop) - 1)
                if (sticky > half .or. (sticky == half .and. lsb == 1)) then
                    m3 = m3 + 1
                    if (m3 == 8) then
                        m3 = 0
                        e = e + 1
                    end if
                end if
                if (e > 8 .or. (e == 8 .and. m3 == 7)) then
                    out = ior(ishft(s, 7), 127)
                else
                    out = ior(ior(ishft(s, 7), ishft(e + 7, 3)), iand(m3, 7))
                end if
            else if (e < -10) then
                out = ishft(s, 7)
            else
                m = ior(m, int(z'800000', c_int32_t))
                drop = 20 + (-6 - e)
                m3 = ishft(m, -drop)
                lsb = iand(m3, 1)
                half = ishft(1, drop - 1)
                sticky = iand(m, ishft(1, drop) - 1)
                if (sticky > half .or. (sticky == half .and. lsb == 1)) m3 = m3 + 1
                out = ior(ishft(s, 7), iand(m3, 15))
            end if
        end if
        if (out > 127) out = out - 256
        b = int(out, c_int8_t)
    end function npb_f32_to_e4m3

    pure function npb_rn_e4m3(x) result(r)
        use, intrinsic :: iso_c_binding
        real(c_float), intent(in) :: x
        real(c_float) :: r
        r = npb_e4m3_to_f32(npb_f32_to_e4m3(x))
    end function npb_rn_e4m3
""",
    "float8_e5m2": """
    pure function npb_e5m2_to_f32(b) result(r)
        use, intrinsic :: iso_c_binding
        integer(c_int8_t), intent(in) :: b
        real(c_float) :: r
        integer(c_int32_t) :: bb, s, e, m, u, ex, mm
        bb = iand(int(b, c_int32_t), 255)
        s = ishft(bb, -7)
        e = iand(ishft(bb, -2), 31)
        m = iand(bb, 3)
        if (e == 31) then
            u = ior(ishft(s, 31), int(z'7f800000', c_int32_t))
            if (m /= 0) u = ior(u, int(z'400000', c_int32_t))
        else if (e == 0) then
            if (m == 0) then
                u = ishft(s, 31)
            else
                ex = -14
                mm = m
                do while (iand(mm, 4) == 0)
                    mm = ishft(mm, 1)
                    ex = ex - 1
                end do
                u = ior(ior(ishft(s, 31), ishft(ex + 127, 23)), ishft(iand(mm, 3), 21))
            end if
        else
            u = ior(ior(ishft(s, 31), ishft(e + 112, 23)), ishft(m, 21))
        end if
        r = transfer(u, 0.0_c_float)
    end function npb_e5m2_to_f32

    pure function npb_f32_to_e5m2(f) result(b)
        use, intrinsic :: iso_c_binding
        real(c_float), intent(in) :: f
        integer(c_int8_t) :: b
        integer(c_int32_t) :: u, s, rest, e, m, m2, sticky, half, lsb, drop, out
        u = transfer(f, 0_c_int32_t)
        s = iand(ishft(u, -31), 1)
        rest = iand(u, int(z'7fffffff', c_int32_t))
        if (rest > int(z'7f800000', c_int32_t)) then
            out = ior(ishft(s, 7), 126)
        else if (rest == int(z'7f800000', c_int32_t)) then
            out = ior(ishft(s, 7), 124)
        else
            e = ishft(rest, -23) - 127
            m = iand(rest, int(z'7fffff', c_int32_t))
            if (e >= -14) then
                drop = 21
                m2 = ishft(m, -drop)
                lsb = iand(m2, 1)
                half = ishft(1, drop - 1)
                sticky = iand(m, ishft(1, drop) - 1)
                if (sticky > half .or. (sticky == half .and. lsb == 1)) then
                    m2 = m2 + 1
                    if (m2 == 4) then
                        m2 = 0
                        e = e + 1
                    end if
                end if
                if (e > 15) then
                    out = ior(ishft(s, 7), 124)
                else
                    out = ior(ior(ishft(s, 7), ishft(e + 15, 2)), iand(m2, 3))
                end if
            else if (e < -18) then
                out = ishft(s, 7)
            else
                m = ior(m, int(z'800000', c_int32_t))
                drop = 21 + (-14 - e)
                m2 = ishft(m, -drop)
                lsb = iand(m2, 1)
                half = ishft(1, drop - 1)
                sticky = iand(m, ishft(1, drop) - 1)
                if (sticky > half .or. (sticky == half .and. lsb == 1)) m2 = m2 + 1
                out = ior(ishft(s, 7), iand(m2, 7))
            end if
        end if
        if (out > 127) out = out - 256
        b = int(out, c_int8_t)
    end function npb_f32_to_e5m2

    pure function npb_rn_e5m2(x) result(r)
        use, intrinsic :: iso_c_binding
        real(c_float), intent(in) :: x
        real(c_float) :: r
        r = npb_e5m2_to_f32(npb_f32_to_e5m2(x))
    end function npb_rn_e5m2
""",
    # bfloat16 is the top half of a real(c_float): promotion appends 16 zero bits, demotion
    # rounds to nearest, ties to even (ml_dtypes' rule). ishft is a LOGICAL shift, so a negative
    # float's bit pattern shifts in zeros as the C version's uint32_t does. The 16-bit result is
    # folded into c_int16_t's signed range explicitly: int() of a value above 32767 is
    # processor-dependent, and a bf16 with its sign bit set is exactly such a value.
    "bfloat16": """
    pure function npb_bf16_to_f32(b) result(r)
        use, intrinsic :: iso_c_binding
        integer(c_int16_t), intent(in) :: b
        real(c_float) :: r
        integer(c_int32_t) :: u
        u = ishft(iand(int(b, c_int32_t), 65535), 16)
        r = transfer(u, 0.0_c_float)
    end function npb_bf16_to_f32

    pure function npb_f32_to_bf16(f) result(b)
        use, intrinsic :: iso_c_binding
        real(c_float), intent(in) :: f
        integer(c_int16_t) :: b
        integer(c_int32_t) :: u, out
        u = transfer(f, 0_c_int32_t)
        if (iand(u, int(z'7fffffff', c_int32_t)) > int(z'7f800000', c_int32_t)) then
            out = ior(iand(ishft(u, -16), 65535), 64)
        else
            u = u + 32767 + iand(ishft(u, -16), 1)
            out = iand(ishft(u, -16), 65535)
        end if
        if (out > 32767) out = out - 65536
        b = int(out, c_int16_t)
    end function npb_f32_to_bf16

    pure function npb_rn_bf16(x) result(r)
        use, intrinsic :: iso_c_binding
        real(c_float), intent(in) :: x
        real(c_float) :: r
        r = npb_bf16_to_f32(npb_f32_to_bf16(x))
    end function npb_rn_bf16
""",
}


def fp8_contained(kir: KernelIR) -> str:
    """The fp8 conversion procedures this kernel needs, as contained procedures; empty for a non-fp8 kernel."""
    return "".join(FP8_HELPER_SRC[dt] for dt in fp8_dtypes_used(kir))


def round_even_helper(rk: str) -> str:
    """A contained pure half-to-even round for one real kind rk (numpy rounds half-to-even; Fortran ANINT half-away)."""
    return f"""\

    elemental function npb_round_even(x) result(r)
        real({rk}), intent(in) :: x
        real({rk}) :: r
        r = anint(x) - merge(sign(1.0_{rk}, x), 0.0_{rk}, &
            (abs(x - aint(x)) == 0.5_{rk}) .and. (mod(anint(x), 2.0_{rk}) /= 0.0_{rk}))
    end function npb_round_even
"""


def nan_minmax_helper(rk: str, is_max: bool) -> str:
    """A contained NaN-propagating two-argument max/min (numpy propagates; Fortran MAX/MIN is processor-dependent).

    ELEMENTAL, not PURE: the inline MERGE form these helpers replace was elementwise, so it accepted
    a whole-array operand (``np.maximum(x[i, :], lo)`` in a helper body). Scalar dummies would reject
    that actual argument; ELEMENTAL keeps both the scalar and the conformable-array call legal.
    """
    name = "npb_max2" if is_max else "npb_min2"
    cmp = ">" if is_max else "<"
    return f"""\

    elemental function {name}(a, b) result(r)
        real({rk}), intent(in) :: a, b
        real({rk}) :: r
        r = merge(a + b, merge(a, b, a {cmp} b), (a /= a) .or. (b /= b))
    end function {name}
"""


def sign_helper(rk: str) -> str:
    """A contained numpy sign: -1/0/+1, and sign(NaN) == NaN (a plain MERGE would give 0 at NaN)."""
    return f"""\

    elemental function npb_sign(x) result(r)
        real({rk}), intent(in) :: x
        real({rk}) :: r
        r = merge(x, merge(1.0_{rk}, 0.0_{rk}, x > 0) - merge(1.0_{rk}, 0.0_{rk}, x < 0), x /= x)
    end function npb_sign
"""


def floordiv_int_helper(ik: str) -> str:
    """Contained integer ``//``: Fortran / truncates toward zero, numpy floors toward -inf.

    The correction is ``-1`` when the remainder is nonzero AND the signs differ. The parentheses
    around the ``.neqv.`` are load-bearing: Fortran binds ``.and.`` tighter, so the unparenthesised
    form reads ``(mod /= 0 .and. a < 0) .neqv. (b < 0)`` and corrects an EXACT division of unlike
    signs -- ``4 // -2`` came out -3 where numpy gives -2.
    """
    return f"""\

    elemental function npb_floordiv_i(a, b) result(r)
        integer({ik}), intent(in) :: a, b
        integer({ik}) :: r
        r = a / b - merge(1_{ik}, 0_{ik}, (mod(a, b) /= 0_{ik}) .and. ((a < 0_{ik}) .neqv. (b < 0_{ik})))
    end function npb_floordiv_i
"""


def floordiv_real_helper(dk: str) -> str:
    """Contained float ``//``: numpy floor_divide returns a real floor, and real MODULO is
    divisor-signed like numpy's mod, so this matches on sign and propagates NaN/Inf."""
    return f"""\

    elemental function npb_floordiv_r(a, b) result(r)
        real({dk}), intent(in) :: a, b
        real({dk}) :: r
        r = (a - modulo(a, b)) / b
    end function npb_floordiv_r
"""


def type_suffix(ftype: str) -> str:
    """A Fortran type spec as an identifier suffix (``real(c_double)`` -> ``real_c_double``)."""
    return "_".join(re.findall(r"[a-z0-9]+", ftype.lower()))


def gemm_helper_name(ftype: str) -> str:
    """``npb_gemm_<type>`` for a Fortran type spec (``real(c_double)`` -> ``npb_gemm_real_c_double``)."""
    return "npb_gemm_" + type_suffix(ftype)


def sort_helper_name(argsort: bool, ftype: str) -> str:
    """``npb_sort_<type>`` / ``npb_argsort_<type>`` for the element type spec of the sorted keys."""
    return ("npb_argsort_" if argsort else "npb_sort_") + type_suffix(ftype)


QSORT_INTERFACE = """
        interface
            subroutine qsort(base, nmemb, size, compar) bind(C, name="qsort")
                import :: c_ptr, c_size_t, c_funptr
                type(c_ptr), value :: base
                integer(c_size_t), value :: nmemb, size
                type(c_funptr), value :: compar
            end subroutine qsort
        end interface"""


def sort_helpers(used: set[tuple[bool, str]]) -> str:
    """Contained ``npb_[arg]sort_<type>(out, src, rows, n)`` for each ``(argsort, key type)`` the body sorts: every
    ``n``-long row of ``src`` (rows are contiguous, arrays being declared with reversed dims) sorted ascending, NaN last
    as numpy, by C ``qsort`` through ``iso_c_binding``. An argsort sorts (value, 0-based index) pairs whose ties fall
    in index order, so its int64 indices are a stable argsort."""
    ik = fortran_type("int64")
    out = []
    for ftype in sorted({ftype for unused, ftype in used}):
        less, cmp = (f"npb_sort_{role}_{type_suffix(ftype)}" for role in ("less", "cmp"))
        # NaN last for real keys; an integer key has no NaN, and ieee_is_nan takes reals only.
        real = not ftype.startswith("integer")
        nan_use = "\n        use, intrinsic :: ieee_arithmetic, only: ieee_is_nan" if real else ""
        order = ".not. ieee_is_nan(a) .and. (ieee_is_nan(b) .or. a < b)" if real else "a < b"
        out.append(f"""
    pure integer(c_int) function {less}(a, b){nan_use}
        {ftype}, intent(in) :: a, b
        {less} = merge(1_c_int, 0_c_int, {order})
    end function {less}

    integer(c_int) function {cmp}(a, b) bind(C)
        {ftype}, intent(in) :: a, b
        {cmp} = {less}(b, a) - {less}(a, b)
    end function {cmp}
""")
        if (False, ftype) in used:
            name = sort_helper_name(False, ftype)
            out.append(f"""
    subroutine {name}(out, src, rows, n)
        {ik}, intent(in) :: rows, n
        {ftype}, intent(in) :: src(*)
        {ftype}, intent(inout), target :: out(*)
        {ik} :: r{QSORT_INTERFACE}
        out(1:rows * n) = src(1:rows * n)
        if (n == 0) return
        do r = 0, rows - 1
            call qsort(c_loc(out(r * n + 1)), int(n, c_size_t), c_sizeof(out(1)), c_funloc({cmp}))
        end do
    end subroutine {name}
""")
        if (True, ftype) in used:
            name = sort_helper_name(True, ftype)
            pair_cmp = f"npb_argsort_cmp_{type_suffix(ftype)}"
            pair = f"""
        type, bind(C) :: npb_sort_pair
            {ftype} :: v
            {ik} :: i
        end type npb_sort_pair"""
            out.append(f"""
    subroutine {name}(out, src, rows, n)
        {ik}, intent(in) :: rows, n
        {ftype}, intent(in) :: src(*)
        {ik}, intent(inout) :: out(*){pair}
        type(npb_sort_pair), allocatable, target :: pairs(:)
        {ik} :: r, j{QSORT_INTERFACE}
        if (n == 0) return
        allocate(pairs(n))
        do r = 0, rows - 1
            do j = 1, n
                pairs(j) = npb_sort_pair(src(r * n + j), j - 1)
            end do
            call qsort(c_loc(pairs), int(n, c_size_t), c_sizeof(pairs(1)), c_funloc({pair_cmp}))
            out(r * n + 1:r * n + n) = pairs(:)%i
        end do
    end subroutine {name}

    integer(c_int) function {pair_cmp}(a, b) bind(C){pair}
        type(npb_sort_pair), intent(in) :: a, b
        {pair_cmp} = {cmp}(a%v, b%v)
        if ({pair_cmp} == 0) then
            {pair_cmp} = merge(1_c_int, 0_c_int, a%i > b%i) - merge(1_c_int, 0_c_int, a%i < b%i)
        end if
    end function {pair_cmp}
""")
    return "".join(out)


def gemm_helper(ftype: str) -> str:
    """Contained strided gemm over ``ftype`` buffers: row-major ``C (m x n) = op(A) op(B)`` with ``op`` a transpose
    where ``ta`` / ``tb`` is 1, each operand ``lda`` / ``ldb`` / ``ldc`` wide from its 0-based element offset. The
    outer routine takes each buffer whole (assumed size) and hands the element at its offset to the inner one,
    whose explicit leading dimension views it as a column-major matrix, the transpose of the row-major one:
    ``C^T = op(B)^T op(A)^T`` is one MATMUL."""
    name = gemm_helper_name(ftype)
    ik = fortran_type("int64")
    return f"""
    subroutine {name}(ta, tb, m, n, k, a, lda, oa, b, ldb, ob, c, ldc, oc)
        {ik}, intent(in) :: ta, tb, m, n, k, lda, oa, ldb, ob, ldc, oc
        {ftype}, intent(in) :: a(*), b(*)
        {ftype}, intent(inout) :: c(*)
        call {name}_view(ta, tb, m, n, k, a(oa + 1), lda, b(ob + 1), ldb, c(oc + 1), ldc)
    end subroutine {name}

    subroutine {name}_view(ta, tb, m, n, k, a, lda, b, ldb, c, ldc)
        {ik}, intent(in) :: ta, tb, m, n, k, lda, ldb, ldc
        {ftype}, intent(in) :: a(lda, *), b(ldb, *)
        {ftype}, intent(inout) :: c(ldc, *)
        if (ta == 0 .and. tb == 0) then
            c(1:n, 1:m) = matmul(b(1:n, 1:k), a(1:k, 1:m))
        else if (ta == 0) then
            c(1:n, 1:m) = matmul(transpose(b(1:k, 1:n)), a(1:k, 1:m))
        else if (tb == 0) then
            c(1:n, 1:m) = matmul(b(1:n, 1:k), transpose(a(1:m, 1:k)))
        else
            c(1:n, 1:m) = matmul(transpose(b(1:k, 1:n)), transpose(a(1:m, 1:k)))
        end if
    end subroutine {name}_view
"""


def double_kind() -> str:
    """The ISO_C_BINDING kind of a 64-bit real."""
    # ISO_C_BINDING kind token for a 64-bit real, pulled from the registry (never
    # hardcoded); forces the FloorDiv divide into double regardless of kernel kind.
    rest = fortran_type("float64").partition("(")[2]
    return rest.rstrip(")")


#: Calls whose Fortran result is INTEGER unconditionally (int/len/floor/ceil/round/...);
#: the INT_CALLS_ARGDEP subset (max/min/int helpers) is integer only when every arg is.
#: Shared by the min/max operand typing and expr_is_integer so the two never drift.
#: numpy's integer dtype CONSTRUCTORS, which ``x.astype(np.int64)`` lowers to (``np.int64(x)``);
#: ``min``/``max`` of such a cast is INTEGER.
NUMPY_INT_CASTS = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "intp", "uintp", "intc", "longlong"}
)
#: ``fmax``/``fmin`` are the POST-RENAME spelling of np.maximum/np.minimum: MathRewriter renames
#: them before this check runs, so a nested min(max(...)) saw an unknown callee and read as real.
INT_RETURNING_CALLS = {
    "int",
    "len",
    "max",
    "min",
    "fmax",
    "fmin",
    "floor",
    "ceil",
    "round",
    "ceiling",
    "nint",
    "int_floor",
    "python_mod",
} | set(NUMPY_INT_CASTS)
INT_CALLS_ARGDEP = {"max", "min", "fmax", "fmin", "int_floor", "python_mod"}

#: Fortran intrinsics whose argument the standard requires to be REAL/COMPLEX (an INTEGER
#: is rejected outright); numpy promotes an integer operand to float for these, so mirror
#: that with an explicit REAL(). Follows the math-intrinsic name set (every transcendental takes a
#: real argument); ABS/MOD/MAX/MIN/SIGN are excluded -- they keep their integer result.
REAL_ARG_INTRINSICS = frozenset(MATH_INTRINSIC_NAMES) - frozenset({"abs", "fabs", "mod", "fmod", "max", "min", "sign"})

SYMBOL_INT_TAG = next(
    (t for t in ("int64", "int32", "int16", "int8") if fortran_type(t) == fortran_type("int")), "int64"
)

#: Bare calls that extract an INTEGER regardless of their argument's dtype (is_int_expr's Call check).
INT_EXTRACTING_CALLS = frozenset({"len", "int", "range"})

#: The __hpcagent_bench_zeros__ marker, plus its leading-underscore-stripped alias.
ZEROS_MARKER_NAMES = frozenset({"__hpcagent_bench_zeros__", "x_hpcagent_bench_zeros__"})

#: FFT_LIBRARY_MARKER, plus its leading-underscore-stripped alias: FortranRenameTemps
#: (visit_Name) strips a marker call's OWN func name like any other identifier before
#: emit_stmt's marker check runs, so the raw spelling never survives to be matched.
FFT_MARKER_NAMES = frozenset({FFT_LIBRARY_MARKER, "x_" + FFT_LIBRARY_MARKER.lstrip("_")})

#: BLAS_GEMM_MARKER / BLAS_GEMM_STRIDED_MARKER, each with its renamed alias (as FFT_MARKER_NAMES).
GEMM_MARKER_NAMES = frozenset({BLAS_GEMM_MARKER, "x_" + BLAS_GEMM_MARKER.lstrip("_")})
GEMM_STRIDED_MARKER_NAMES = frozenset({BLAS_GEMM_STRIDED_MARKER, "x_" + BLAS_GEMM_STRIDED_MARKER.lstrip("_")})
#: SORT_LIBRARY_MARKER with its renamed alias (as FFT_MARKER_NAMES).
SORT_MARKER_NAMES = frozenset({SORT_LIBRARY_MARKER, "x_" + SORT_LIBRARY_MARKER.lstrip("_")})

#: numpy min/max family that needs int-literal-vs-real promotion before renaming to MAX/MIN.
#: Fortran caps an identifier at 63 characters (F2003 onward, and what -std=f2018 enforces).
FORTRAN_NAME_LIMIT = 63

MINMAX_CALL_NAMES = frozenset({"max", "min", "fmax", "fmin"})
MAX_CALL_NAMES = frozenset({"max", "fmax"})

#: Elementwise math intrinsics/aliases handled verbatim in the np.<attr>(x) call path.
UNARY_MATH_ATTRS = frozenset({"sqrt", "exp", "log", "sin", "cos", "tanh"})

#: Emitted as a Fortran intrinsic that reduces the WHOLE array, so none of them can honour an axis.
WHOLE_ARRAY_REDUCTIONS = frozenset(
    {"mean", "sum", "prod", "max", "min", "argmax", "argmin", "any", "all", "count_nonzero", "median"}
)
#: numpy reduction -> the Fortran intrinsic that takes a ``dim=`` and reduces exactly one axis.
#: ``mean`` and ``count_nonzero`` are composites built from these in ``dim_reduction``.
DIM_REDUCTION_INTRINSICS = {
    "sum": "SUM",
    "prod": "PRODUCT",
    "max": "MAXVAL",
    "min": "MINVAL",
    "any": "ANY",
    "all": "ALL",
}

ABS_ATTRS = frozenset({"absolute", "fabs"})

#: Fortran intrinsics allowed to appear (unresolved) inside a shape-token expression.
SHAPE_TOKEN_INTRINSICS = frozenset({"min", "max", "abs"})

#: Bitwise-integer intrinsics that propagate the int64 tag through the fixed-point ast.walk below.
BITWISE_INT_CALL_NAMES = frozenset({"IAND", "IOR", "IEOR", "ISHFT", "NOT"})


def array_decl(arr: ArrayDesc) -> str:
    """The Fortran declaration of an array dummy, its shape reversed."""
    intent = "intent(inout)" if arr.is_output else "intent(in)"
    base = fortran_type(arr.dtype)
    # Fortran rank-N array declaration a(N), aa(N, M), with REVERSED shape so
    # column-major matches the row-major memory layout of the C-allocated data
    # (subscripts are reversed too -- see emit_subscript). Also // -> / (string concat).
    if arr.shape:
        dims = ", ".join(to_fortran_shape_token(s) for s in reversed(arr.shape))
        return f"{base}, {intent} :: {arr.name}({dims})"
    return f"{base}, {intent} :: {arr.name}"


def scalar_decl(name: str, dtype: str, is_output: bool, assigned: bool = False) -> str:
    """The Fortran declaration of a scalar dummy, by value unless it is an output."""
    base = fortran_type(dtype)
    # Input scalars are passed BY VALUE so the C-ABI matches C/C++ (a bind(C)
    # scalar without value would be a C pointer). An output scalar stays by reference.
    if is_output:
        return f"{base}, intent(inout) :: {name}"
    # A value scalar the body REASSIGNS (reused as a loop local) must drop
    # intent(in): Fortran forbids an intent(in) dummy on the LHS. Mirrors symbol_decl.
    if assigned:
        return f"{base}, value :: {name}"
    return f"{base}, value, intent(in) :: {name}"


def pinned_const_decls(kir: KernelIR, safe: Callable[[str], str]) -> list[str]:
    """``parameter`` declarations for the config knobs the manifest pinned to one value.

    A pinned knob has one value for every preset and every fuzz draw, so it is a compile-time
    constant, not a dummy argument: :meth:`KernelIR.param_order` leaves it out of the ABI and it
    is declared here instead. They come FIRST in the declaration block, ahead of the arrays --
    a ``parameter`` may size an array bound, and Fortran requires it to be declared before the
    declaration that uses it.
    """
    return [
        f"{ftype}, parameter :: {safe(name)} = {fortran_literal(value)}"
        for name, ftype, value in pinned_knobs(kir, fortran_type)
    ]


def unprotected(expr: str) -> str:
    """``expr`` without one pair of parentheses enclosing all of it (a complex literal ``(re, im)`` keeps its pair).

    gfortran must honour every parenthesis, so ``s = (s + a(i))`` can neither vectorize the sum nor contract an FMA,
    while ``s = s + a(i)`` can. Only the outermost pair goes: the groupings inside it stay protected."""
    if not (expr.startswith("(") and expr.endswith(")")):
        return expr
    depth = 0
    for position, char in enumerate(expr):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and position != len(expr) - 1:
                return expr
        elif char == "," and depth == 1:
            return expr
    return expr[1:-1]


def fortran_literal(value: float) -> str:
    """A pinned knob's value as a Fortran literal of its own kind."""
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, int):
        return f"{value}_8"
    return f"{float(value)!r}_8"


def symbol_decl(name: str, assigned: bool = False) -> str:
    """The Fortran declaration of a size symbol dummy."""
    # Shape symbols are int64 passed by value, normally intent(in); but a kernel
    # may recompute a size symbol it also receives, and Fortran forbids intent(in)
    # on the LHS, so drop it -- the value attribute keeps the ABI unchanged.
    if assigned:
        return f"{fortran_type('int')}, value :: {name}"
    return f"{fortran_type('int')}, value, intent(in) :: {name}"


def assigned_bool_literal(tree: ast.AST) -> set[str]:
    """Array names assigned a bare True/False (whole-array or element) -- Fortran needs these declared logical."""
    out: set[str] = set()
    for node in walk_nodes(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        tgt = node.targets[0]
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            name = tgt.value.id
        elif isinstance(tgt, ast.Name):
            name = tgt.id
        else:
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
            out.add(name)
    return out


def produces_logical(rhs: ast.expr, logical_names: Collection[str] = frozenset()) -> bool:
    """True when an RHS expression evaluates to a boolean (LOGICAL) array: comparisons, and/or/not, & | ^ / ~mask on logicals.

    ``logical_names`` are the names already known logical (bare or subscripted), so a combine of two
    mask locals (``both = c1 & c2``) is logical too. numpy semantics: ``&`` is boolean only when BOTH
    operands are, ``(a < b) & k`` with an integer ``k`` is an integer.
    """
    if isinstance(rhs, ast.Name):
        return rhs.id in logical_names
    if isinstance(rhs, ast.Subscript) and isinstance(rhs.value, ast.Name):
        return rhs.value.id in logical_names
    if isinstance(rhs, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id in TRUTH_NAMES:
        return True
    # A folded bool literal (`(a >= b) | (nssopt == 0)` reaches here as `Compare | False`) is
    # logical. bool before int: bool is a subclass of int, and a plain integer literal is NOT logical.
    if isinstance(rhs, ast.Constant) and isinstance(rhs.value, bool):
        return True
    if isinstance(rhs, ast.UnaryOp):
        if isinstance(rhs.op, ast.Not):
            return True
        if isinstance(rhs.op, ast.Invert):
            return produces_logical(rhs.operand, logical_names)
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return produces_logical(rhs.left, logical_names) and produces_logical(rhs.right, logical_names)
    return False


def logical_locals_(kir: KernelIR) -> set[str]:
    """Every local the backend must emit as Fortran LOGICAL.

    ONE definition, read by both the body emitter (operand routing: a bare use is the logical,
    not an integer flag to wrap ``/= 0``) and the declaration pass (``logical(c_bool) :: x``), so
    a mask is never *used* as a logical while *declared* real.

    Sources: a bare ``True``/``False`` assign, a ``bool`` entry in ``local_dtypes``, a
    boolean-valued RHS, and -- transitively -- a plain copy or a & | ^ combine of any of those.
    """
    names: set[str] = set(assigned_bool_literal(kir.tree))
    names |= {nm for nm, dt in kir.local_dtypes.items() if dt in ("bool", "bool_")}
    # (target, RHS) of the assigns whose RHS is logical only through a name it reads: a copy
    # ``X[..] = Y[..]`` / ``X = Y`` or a combine ``X = Y & Z``.
    pending: list[tuple[str, ast.expr]] = []
    for node in walk_nodes(kir.tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        tgt = node.targets[0]
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            tgt_name = tgt.value.id
        elif isinstance(tgt, ast.Name):
            tgt_name = tgt.id
        else:
            continue
        if produces_logical(node.value):
            names.add(tgt_name)
        else:
            pending.append((tgt_name, node.value))
    # ``mask[i] = cmp_tmp[i]`` -- the elementwise lowering of ``mask = a < b`` splits the compare
    # into a bool temp and a copy, so the boolean only reaches ``mask`` through the copy. Fixpoint:
    # ast.walk order is not dataflow order, so one pass can miss a chain.
    bool_sources = {a.name for a in kir.arrays if a.dtype in ("bool", "bool_")}
    # A DECLARED array carries the dtype of its own descriptor; a copy must never retype it.
    declared = {a.name for a in kir.arrays if a.dtype not in ("bool", "bool_")}
    # Nor a local the lowering typed: ``np.cumsum(mask)`` counts in int64, and its first element is a
    # plain copy of the mask, which made the running count LOGICAL and saturate at 1.
    declared |= {nm for nm, dt in kir.local_dtypes.items() if dt not in ("bool", "bool_")}
    changed = True
    while changed:
        changed = False
        for tgt_name, rhs in pending:
            if tgt_name in names or tgt_name in declared:
                continue
            if produces_logical(rhs, names | bool_sources):
                names.add(tgt_name)
                changed = True
    return names


# Body walker

# Operator tables live in numpyto_common.operators, keyed by target; the
# Fortran backend reads its column. Local aliases keep the existing call sites.
BINOP_ = operators.BINOP["fortran"]
CMPOP_ = operators.CMPOP["fortran"]
BOOLOP_ = operators.BOOLOP["fortran"]

#: numpy calls that RE-VIEW an array without changing what its elements mean. A local bound to one
#: of these over an index array is still an index array, so the ``+ 1`` suppression has to follow
#: it (cegterg spells its FFT-grid map ``gmap = np.asarray(nlk)[:npw_k, ck0].astype(np.intp)``).
PURE_VIEW_FNS = frozenset({"asarray", "array", "ascontiguousarray", "astype", "ravel", "flatten", "copy"})

#: Value-preserving INTEGER casts. A cast re-TYPES an index, it does not renumber it, so the
#: result is still in the base the seam delivered -- ``J[i, int(jW[j])]`` is as much a bare
#: gather as ``J[i, jW[j]]`` is. Covers the builtin (``int(x)``), the numpy constructors
#: (``np.intp(x)``) and the scalar read-out (``x.item()``), which is every spelling the corpus uses.
PURE_INT_CASTS = frozenset(
    {"int", "intp", "item", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
)


def pure_index_root(node: ast.AST, tainted: set[str]) -> str | None:
    """The index-array ``node`` is a value-preserving read of, or ``None``.

    Value-PRESERVING is the whole point: slicing, reshaping and re-typing carry an index through
    unchanged, so the result is still in the delivered base -- but arithmetic does not, and
    ``idx[i] - 1`` must fall through to the ordinary 0-based path. Only the forms below propagate.
    """
    while True:
        if isinstance(node, ast.Name):
            return node.id if node.id in tainted else None
        if isinstance(node, ast.Subscript):
            node = node.value
            continue
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in PURE_INT_CASTS and node.args:
                # Builtin form -- ``int(idx[j])``.
                node = node.args[0]
                continue
            if isinstance(fn, ast.Attribute) and fn.attr in (PURE_VIEW_FNS | PURE_INT_CASTS):
                # Method form -- ``x.astype(...)`` / ``x.item()`` -- or the numpy function form,
                # ``np.asarray(x)`` / ``np.intp(x)``, where the value is the ARGUMENT not the receiver.
                node = node.args[0] if (is_numpy_module(fn.value) and node.args) else fn.value
                continue
        return None


def peel_int_casts(node: ast.expr) -> ast.expr:
    """``node`` with value-preserving integer casts stripped from the outside.

    ``int(ip[j])`` subscripts with exactly the value ``ip[j]`` holds -- the cast is spelling, not
    arithmetic -- so the "is this axis ONE index read" test has to see through it or it refuses a
    bare gather as though it were ``ip[j] + k``.
    """
    while isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in PURE_INT_CASTS and node.args:
            node = node.args[0]
            continue
        if isinstance(fn, ast.Attribute) and fn.attr in PURE_INT_CASTS:
            node = node.args[0] if (is_numpy_module(fn.value) and node.args) else fn.value
            continue
        return node
    return node


def supplies_no_values(node: ast.AST | None) -> bool:
    """``node`` allocates a buffer without putting anything in it.

    Two spellings reach here, and only these two: ``np.empty(...)``, and the lowering's
    ``__hpcagent_bench_zeros__("__reassign__")`` marker, which is a no-op immediately followed by
    a loop that FULLY overwrites the buffer. A genuine ``np.zeros`` / ``np.ones`` is NOT one of
    them -- a zero that survives into a subscript is a real 0-based value, and suppressing the
    ``+ 1`` on it would subscript element 0 of a 1-based array.
    """
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Attribute) and is_numpy_module(fn.value) and fn.attr == "empty":
        return True
    return (
        isinstance(fn, ast.Name)
        and fn.id in ZEROS_MARKER_NAMES
        and any(isinstance(a, ast.Constant) and a.value == "__reassign__" for a in node.args)
    )


def value_assignments(tree: ast.AST) -> dict[str, list[ast.AST]]:
    """Every value each local receives: whole-name and element-wise (``__ix2[w] = ...``, a spilled
    temp's fill) assignments, an annotation's value, and an AugAssign as the node itself (which
    ``pure_index_root`` rejects -- an arithmetic update is never value-preserving). An allocation
    that supplies no values is skipped."""
    assigns: dict[str, list[ast.AST]] = {}

    def record(name: str, value: ast.AST) -> None:
        if not supplies_no_values(value):
            assigns.setdefault(name, []).append(value)

    for node in walk_nodes(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                record(target.id, node.value)
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                record(target.value.id, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            record(node.target.id, node.value if node.value is not None else node)
        elif isinstance(node, ast.AugAssign):
            base = node.target.value if isinstance(node.target, ast.Subscript) else node.target
            if isinstance(base, ast.Name):
                record(base.id, node)
    return assigns


def index_aliases(kir: KernelIR, seeds: set[str]) -> set[str]:
    """Local names that carry an index-array value, to a fixed point over ``seeds``.

    A name qualifies only when EVERY assignment to it is a value-preserving read of something
    already known to be an index (:func:`pure_index_root`). One impure assignment disqualifies
    the name outright rather than tainting it conditionally: a name that is an index on some
    paths and a count on others has no single base, and guessing would shift a gather silently.

    Both ways a local receives values count. Lowering SPILLS any call in an index position to a
    temp (``lowering.hoisting.hoist_index``) and then fills it ELEMENT-WISE, so the only assignment to
    ``__ix2`` is ``__ix2[w] = np.int64(targets[w])`` -- a Subscript target. Reading whole-name
    assignments alone left that temp untainted, and ``log_probs[arange(n), targets]`` re-added the
    ``+ 1`` the seam had already applied. The ``np.empty`` that precedes such a fill is skipped
    because it supplies no values; ``np.zeros`` is NOT skipped, since a zero that survives the
    fill is a real 0-based value the suppression would turn into an out-of-bounds subscript.

    A kernel array never qualifies: the seam hands it over and takes it back in the base its
    manifest declares, so an output filled only from index reads (streamcluster's ``assign_out``)
    and not declared ``index_array`` leaves 0-based.
    """
    if not seeds:
        return set()  # nothing declared -- do not walk the tree at all
    assigns = value_assignments(kir.tree)
    params = {a.name for a in kir.arrays}
    tainted = set(seeds)
    changed = True
    while changed:
        changed = False
        for name, values in assigns.items():
            if name in tainted or name in params:
                continue
            if all(pure_index_root(v, tainted) is not None for v in values):
                tainted.add(name)
                changed = True
    return tainted - seeds


#: ``np.<attr>(a)`` with one operand -> its Fortran spelling. MAXLOC / MINLOC index from 1, numpy
#: from 0, so the arg-reductions shift by one (the result is an INDEX: unshifted, the caller reads
#: the neighbouring element). count_nonzero / any / all are the whole-array boolean reductions.
ONE_OPERAND_CALLS: dict[str, str] = {
    "mean": "(SUM({0}) / SIZE({0}))",
    "sum": "SUM({0})",
    "prod": "PRODUCT({0})",
    "argmax": "(MAXLOC({0}, 1) - 1)",
    "argmin": "(MINLOC({0}, 1) - 1)",
    "abs": "ABS({0})",
    "copy": "{0}",
    "count_nonzero": "COUNT({0} /= 0)",
    "any": "ANY({0})",
    "all": "ALL({0})",
    "fabs": "ABS({0})",
    "logical_not": "(.NOT. {0})",
}

#: ``np.<attr>(a, b, ...)`` -> its Fortran spelling over the first two operands (an ``out=`` is not
#: a store here: Fortran has no in-place form).
TWO_OPERAND_CALLS: dict[str, str] = {
    "logical_and": "({0} .AND. {1})",
    "logical_or": "({0} .OR. {1})",
    "power": "({0} ** {1})",
    "true_divide": "({0} / {1})",
    "multiply": "({0}) * ({1})",
    "add": "({0}) + ({1})",
    "subtract": "({0}) - ({1})",
    "divide": "({0}) / ({1})",
}


def int_cast_operand(a: ast.expr) -> ast.expr | None:
    """The operand of an explicit ``np.int<N>(x)`` cast, else None."""
    if (
        isinstance(a, ast.Call)
        and isinstance(a.func, ast.Attribute)
        and is_numpy_module(a.func.value)
        and a.func.attr.rstrip("_").startswith("int")
    ):
        return a.args[0] if a.args else None
    return None


def constant_tuple_element(elts: Sequence[ast.expr], idx_node: ast.expr) -> ast.expr | None:
    """``elts[idx]`` for a constant (possibly negative) in-range integer index, else None."""
    idx = const_int(idx_node)
    return elts[idx] if idx is not None and -len(elts) <= idx < len(elts) else None


def is_scalar_access(n: ast.expr) -> bool:
    """A Subscript with no Slice entry (a scalar element read)."""
    if not isinstance(n, ast.Subscript):
        return False
    sl = n.slice
    elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
    return all(not isinstance(e, ast.Slice) for e in elts)


class FortranBodyEmitter(BaseEmitter):
    """Walk the Python AST and emit Fortran statements, adjusting subscripts from 0-based to 1-based indexing."""

    __slots__ = (
        "_bool_scalar_names_cache",
        "_helper_out",
        "_helper_param_types",
        "_helper_ret_slot",
        "_int_array_names",
        "_int_kinds",
        "_int_scalar_names",
        "_int_uses_cache",
        "_local_elem_dtypes",
        "_logical_array_locals",
        "_loop_iter_names",
        "_own_scalar_types",
        "_rk",
        "_size1_arrays",
        "_used_fftw",
        "_used_floordiv_int",
        "_used_floordiv_real",
        "_used_gemm",
        "_used_ieee",
        "_used_libm",
        "_used_nan_minmax",
        "_used_round_even",
        "_used_sign",
        "_used_sort",
        "array_shapes",
        "index_arrays",
        "inline_alloc_locals",
        "kir",
        "local_arrays",
        "parallel",
        "parallel_active",
        "return_mode",
    )

    STMT_TERM = ""
    KW_BREAK = "exit"
    COMMENT = ("!", "")
    KW_CONTINUE = "cycle"
    fp8_names = FORTRAN_FP8_NAMES

    def emit_stmt(self, node: ast.stmt, indent: str) -> str:
        """Emit one statement; a helper subroutine call statement becomes ``call``."""
        # A bare helper-subroutine call statement (an out-param call, or a VOID helper that writes
        # only through its array dummies) emits as call h(args); a scalar helper's X = h(...) still
        # routes through emit_assign.
        #
        # fortran_safe on the LOOKUP, not just the emitted name: _helper_out is keyed by the
        # gfortran-accepted spelling (``x_inner_4x4`` for the tree's ``_inner_4x4``).
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in FFT_MARKER_NAMES
        ):
            return self.emit_fftw(node.value, indent)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id in SORT_MARKER_NAMES:
                return self.emit_sort(node.value, indent)
            if node.value.func.id in GEMM_MARKER_NAMES:
                return self.emit_gemm(node.value, indent)
            if node.value.func.id in GEMM_STRIDED_MARKER_NAMES:
                return self.emit_gemm_strided(node.value, indent)
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and fortran_safe(node.value.func.id) in self._helper_out
        ):
            name = fortran_safe(node.value.func.id)
            call_args = [self.emit_helper_arg(a) for a in node.value.args]
            # Coerced for the same reason the X = h(...) path coerces: the dummy's declared KIND is
            # the authority, and a predicate actual is LOGICAL(4) against a logical(c_bool) dummy.
            types = self._helper_param_types.get(name)
            if types is not None:
                call_args = [
                    coerce_to_fortran_type(a, t, self._own_scalar_types) for a, t in zip(call_args, types, strict=False)
                ]
            return f"{indent}call {name}({', '.join(call_args)})"
        return super().emit_stmt(node, indent)

    def emit_gemm(self, node: ast.Call, indent: str) -> str:
        """The dense 2-D gemm marker ``(a, b, out, m, n, k)`` as one MATMUL. Arrays are declared with reversed
        dims, so each stored array is the transpose of its numpy view: ``out = a @ b`` is stored
        ``out^T = MATMUL(b^T, a^T)``. MATMUL takes real and complex operands alike."""
        names = [fortran_safe(arg.id) for arg in node.args[:3] if isinstance(arg, ast.Name)]
        if len(names) != 3:
            raise NotImplementedError("the gemm marker takes three array names")
        a, b, out = names
        return f"{indent}{out} = MATMUL({b}, {a})"

    def emit_gemm_strided(self, node: ast.Call, indent: str) -> str:
        """The strided gemm marker (see BLAS_GEMM_STRIDED_MARKER) as a call to the contained ``npb_gemm_<type>``
        (:func:`gemm_helper`), which views each buffer from its offset and computes the product with one
        MATMUL. Every operand is of the output's element type (the lowering gemms only uniform operands)."""
        names = [fortran_safe(arg.id) for arg in node.args[:3] if isinstance(arg, ast.Name)]
        if len(names) != 3 or len(node.args) != 14:
            raise NotImplementedError("the strided gemm marker takes three array names")
        a, b, out = names
        dtype = self._local_elem_dtypes.get(out) or self.name_dtype(out)
        if dtype is None:
            raise NotImplementedError(f"the strided gemm output {out} has no known element type")
        ftype = fortran_type(dtype)
        self._used_gemm.add(ftype)
        ik = fortran_type("int64").partition("(")[2].rstrip(")")
        m, n, k, ta, tb, lda, ldb, ldc, oa, ob, oc = (f"int({self.emit_expr(e)}, {ik})" for e in node.args[3:])
        args = [ta, tb, m, n, k, a, lda, oa, b, ldb, ob, out, ldc, oc]
        return f"{indent}call {gemm_helper_name(ftype)}({', '.join(args)})"

    def emit_sort(self, node: ast.Call, indent: str) -> str:
        """The sort marker (see SORT_LIBRARY_MARKER) as a call to the contained ``npb_[arg]sort_<type>``
        (:func:`sort_helpers`), which sorts each row with C ``qsort``."""
        sort = sort_call(node)
        out, src = fortran_safe(sort.out), fortran_safe(sort.src)
        ftype, out_ftype = (
            fortran_type(dt)
            if (dt := self._local_elem_dtypes.get(name) or self.name_dtype(name))
            else f"real({self._rk})"
            for name in (src, out)
        )
        if out_ftype != (fortran_type("int64") if sort.argsort else ftype):
            raise NotImplementedError(f"np.sort: {out} ({out_ftype}) cannot hold {src} ({ftype}) sorted")
        self._used_sort.add((sort.argsort, ftype))
        ik = fortran_type("int64").partition("(")[2].rstrip(")")
        rows = " * ".join(f"int({self.emit_expr(e)}, {ik})" for e in sort.rows) or f"1_{ik}"
        n = f"int({self.emit_expr(sort.n)}, {ik})"
        return f"{indent}call {sort_helper_name(sort.argsort, ftype)}({out}, {src}, {rows}, {n})"

    def emit_return(self, node: ast.Return, indent: str) -> str:
        """Emit a return: in a helper, the value goes to the out-parameter first."""
        # In a HELPER subroutine the returned value is written to the out-param
        # return_mode (Fortran has no by-value return in this scheme), then a bare return.
        mode = self.return_mode
        if mode is not None and node.value is not None:
            return f"{indent}{mode} = {self.emit_expr(node.value)}\n{indent}return"
        return f"{indent}return"

    def emit_fftw(self, node: ast.Call, indent: str) -> str:
        """Render the 1-D FFT marker as an FFTW3 plan/execute/destroy sequence, in a self-contained
        ``block`` (F2008): O(N log N), replacing the naive O(N^2) loop -- see numpyto_c/emit.py's
        ``emit_fft_library`` (mirrors it exactly; same marker, same FFTW3 C API, called here via
        an explicit bind(C) interface -- see the caller that collects ``self._used_fftw`` into an
        ``interface`` block, since Fortran has no ``#include`` for fftw3.h).

        Args (see FFT_LIBRARY_MARKER): ``(out, src, n, inverse_flag, norm_kind)``.
        """
        fft, n_node = fftw.fft_1d(node)
        out, src = fft.out, fft.src
        n = self.emit_expr(n_node)
        rk = self._rk  # "c_double" or "c_float", already resolved for this kernel's precision
        self._used_fftw.add(rk)
        prefix = fftw.fftw_prefix(rk != "c_double")
        lines = [
            f"{indent}block",
            f"{indent}    integer(c_int), parameter :: FFTW_FORWARD = -1, FFTW_BACKWARD = 1, FFTW_ESTIMATE = 64",
            f"{indent}    integer(c_int) :: fft_n",
            f"{indent}    type(c_ptr) :: fft_plan",
            f"{indent}    fft_n = int({n}, c_int)",
            f"{indent}    fft_plan = {prefix}_plan_dft_1d(fft_n, {src}, {out}, {fft.sign}, FFTW_ESTIMATE)",
            f"{indent}    call {prefix}_execute(fft_plan)",
            f"{indent}    call {prefix}_destroy_plan(fft_plan)",
        ]
        if fft.divides:
            divisor = f"sqrt(real(fft_n, {rk}))" if fft.ortho else f"real(fft_n, {rk})"
            lines += [
                f"{indent}    block",
                f"{indent}        integer(c_int64_t) :: fft_i",
                f"{indent}        do fft_i = 1, int(fft_n, c_int64_t)",
                f"{indent}            {out}(fft_i) = {out}(fft_i) / {divisor}",
                f"{indent}        end do",
                f"{indent}    end block",
            ]
        lines.append(f"{indent}end block")
        return "\n".join(lines)

    def __init__(self, kir: KernelIR) -> None:
        self.kir = kir
        #: Lazy cache of the names used in an integer context (see int_uses_).
        self._int_uses_cache: set[str] | None = None
        #: When this body IS a helper subroutine: the out-param name its return
        #: writes into (None for the kernel).
        self.return_mode: str | None = None
        #: Parallel emit variant: annotate each outermost independent/reduction loop
        #: with !$omp parallel do. Off for the plain sequential emitter.
        self.parallel: bool = False
        #: Set while emitting a loop already marked parallel, so nested loops aren't also tagged.
        self.parallel_active: bool = False
        #: name -> out-param name for each non-inlinable helper called here, so
        #: X = helper(args) lowers to a call that passes X through that dummy.
        self._helper_out: dict[str, str | None] = {}
        #: name -> ABI position of that out-param dummy (see :func:`helper_abi_order`).
        self._helper_ret_slot: dict[str, int] = {}
        #: name -> per-ABI-slot Fortran type each scalar dummy is DECLARED with, so every call site
        #: coerces its argument to the dummy's own kind (see :func:`coerce_to_fortran_type`).
        self._helper_param_types: dict[str, list[str | None]] = {}
        #: What THIS body declares each scalar name as, so a call argument that already carries the
        #: dummy's kind is passed bare instead of wrapped in an identity conversion.
        self._own_scalar_types: dict[str, str] = {sc.name: fortran_type(sc.dtype) for sc in kir.scalars}
        self._own_scalar_types.update({sy.name: fortran_type(sy.dtype) for sy in kir.symbols})
        #: Arrays whose ELEMENTS are subscripts (``init.arrays[name].index_array``). The harness
        #: hands Fortran these buffers already rebased to 1 (see
        #: ``support.bindings.contract.index_base``), so a value read out of one is ALREADY a
        #: Fortran subscript: emitting the usual ``+ 1`` on top of it would shift every gathered
        #: element by one. Locals that alias one inherit the property -- see :meth:`_index_alias`.
        self.index_arrays: set[str] = {a.name for a in kir.arrays if a.is_index}
        self.index_arrays.update(index_aliases(kir, self.index_arrays))
        zeros = kir.zeros_locals
        self.local_arrays: dict[str, list[str]] = {
            name: list(shape) if shape else ["1"] for name, shape in zeros.items()
        }
        #: name -> declared shape, for the index-rank guard in :meth:`emit_subscript`. Same
        #: source the C emitter builds its own map from, so the two agree on what a rank is.
        self.array_shapes: dict[str, list[str]] = {a.name: list(a.shape) for a in kir.arrays}
        self.array_shapes.update(self.local_arrays)
        #: Arrays whose shape is entirely size-1, scalarised to x(1) when read bare
        #: (mirrors the C emitter's x[0] scalarisation).
        self._size1_arrays: set[str] = {a.name for a in kir.arrays if a.shape and all(str(s) == "1" for s in a.shape)}
        self._size1_arrays.update(
            name for name, shape in self.local_arrays.items() if all(str(s) == "1" for s in shape)
        )
        self._loop_iter_names: set[str] = set()
        # ISO_C_BINDING real kind for float literals. Fortran is strict about kind
        # mixing, so literals must match the kernel's float precision; resolved through
        # compute_dtype so an fp8 kernel (held in real(c_float)) suffixes _c_float.
        self._rk = {"float32": "c_float", "float16": "c_float"}.get(
            dtypes.compute_dtype(kernel_float_dtype(kir)), "c_double"
        )
        # libm functions Fortran lacks an intrinsic for, called through a bind(C)
        # interface so the result is bit-identical to the C backend/numpy.
        self._used_libm: set[tuple[str, str]] = set()
        # FFTW C-interop kind(s) FFT_LIBRARY_MARKER used ("c_double"/"c_float"; see
        # :meth:`emit_fftw`), so the caller emits ONLY the bind(C) interfaces this body needs.
        self._used_fftw: set[str] = set()
        # Element types (Fortran type specs) of the strided gemms the body calls (see :meth:`emit_gemm_strided`).
        self._used_gemm: set[str] = set()
        # (argsort, key type spec) of the sorts the body calls (see :meth:`emit_sort`).
        self._used_sort: set[tuple[bool, str]] = set()
        # Whether the body calls np.round/np.rint -- lowered to a contained npb_round_even helper
        # (not inline, which repeats the argument six times).
        self._used_round_even = False
        # Same reason, and the dominant one: the NaN-propagating min/max and np.sign forms name
        # each operand four and five times, so an inline fold grows the emitted string by 4**depth.
        self._used_nan_minmax: set[bool] = set()
        self._used_sign = False
        # Same again for ``//``: the integer form names each operand three times and the float form
        # twice, so a chain (conv index decomposition is ``i // (H*W) // C``) grows as 3**depth.
        self._used_floordiv_int: set[str] = set()
        self._used_floordiv_real = False
        # Whether the body references IEEE infinity/NaN, which Fortran expresses via
        # ieee_value -- gates a `use, intrinsic :: ieee_arithmetic` in the preamble.
        self._used_ieee = False
        #: Int-typed PARAMETER array names (0/1-flag use wraps with /= 0); populated by the caller.
        self._int_array_names: set[str] = set()
        #: Lazy cache of names typed integer (symbols + int-dtype scalars); see is_int_flag_scalar.
        self._int_scalar_names: set[str] | None = None
        #: Lazy cache of bool-typed scalar params; see bool_scalar_names.
        self._bool_scalar_names_cache: set[str] | None = None
        #: Local array names declared logical(c_bool); populated by the caller (see logical_locals_).
        self._logical_array_locals: set[str] = set()
        #: name -> resolved element dtype of a fresh local array; populated by the caller.
        self._local_elem_dtypes: dict[str, str] = {}
        #: name -> (reversed shape, Fortran type) for a local whose allocate must land at its
        #: np.zeros marker site (in loop scope); populated by the caller.
        self.inline_alloc_locals: dict[str, tuple[list[str], str]] = {}
        #: name -> int-kind tag ("int32"/"int64") for implicit-local bitwise propagation;
        #: populated by the caller.
        self._int_kinds: dict[str, str] = {}

    def emit_for(self, node: ast.For, indent: str) -> str:
        """Emit a range loop as a Fortran ``do`` loop."""
        target = node.target
        if not isinstance(target, ast.Name):
            raise NotImplementedError("only single-name for-target supported")
        var = target.id
        if not (
            isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range"
        ):
            raise NotImplementedError("only ``for x in range(...)`` supported")
        args = node.iter.args
        if len(args) == 1:
            lo, hi, step = "0", self.emit_expr(args[0]), "1"
        elif len(args) == 2:
            lo, hi, step = self.emit_expr(args[0]), self.emit_expr(args[1]), "1"
        elif len(args) == 3:
            lo = self.emit_expr(args[0])
            hi = self.emit_expr(args[1])
            step = self.emit_expr(args[2])
        else:
            raise NotImplementedError("range() needs 1-3 args")
        # OpenMP: tag the outermost eligible loop -- independent map -> !$omp parallel do;
        # reduction -> add reduction(op:acc). A not-parallel-safe loop stays serial.
        omp_prefix = ""
        if self.parallel and not self.parallel_active and not parallelism.is_timestep_loop(node):
            arrays = set(self.kir.zeros_locals) | {a.name for a in self.kir.arrays}
            red = parallelism.loop_reduction(node)
            if red is not None:
                op, acc = red
                private = self.omp_private_clause(node, arrays, acc)
                omp_prefix = f"{indent}!$omp parallel do reduction({op}:{acc}){private}\n"
            elif parallelism.loop_is_parallel_safe(node, self.kir.tree):
                omp_prefix = f"{indent}!$omp parallel do{self.omp_private_clause(node, arrays)}\n"
        entered_parallel = bool(omp_prefix)
        if entered_parallel:
            self.parallel_active = True
        self._loop_iter_names.add(var)
        body = self.emit_block(node.body, indent + "    ")
        self._loop_iter_names.discard(var)
        if entered_parallel:
            self.parallel_active = False
        # Fortran do is inclusive on both ends: for a positive step the Python
        # range(lo, hi) last value is hi - 1; for a negative step it is hi + 1.
        # Fortran's DO already honours a runtime step sign, so only the bound
        # adjustment has to be chosen at runtime when the sign is not decidable.
        step_node = args[2] if len(args) == 3 else None
        sign = parallelism.range_step_sign(step_node)
        upper = f"({hi}) + merge(1, -1, ({step}) < 0)" if sign is None else f"({hi}) {'+ 1' if sign < 0 else '- 1'}"
        if step == "1":
            return f"{omp_prefix}{indent}do {var} = {lo}, {upper}\n{body}\n{indent}end do"
        return f"{omp_prefix}{indent}do {var} = {lo}, {upper}, {step}\n{body}\n{indent}end do"

    def emit_while(self, node: ast.While, indent: str) -> str:
        """Emit a Fortran ``do while`` loop."""
        body = self.emit_block(node.body, indent + "    ")
        return f"{indent}do while ({self.emit_expr(node.test)})\n{body}\n{indent}end do"

    def emit_if(self, node: ast.If, indent: str) -> str:
        """Emit a Fortran ``if`` with its ``else if`` chain."""
        cond = self.emit_logical_test(node.test)
        then = self.emit_block(node.body, indent + "    ")
        out = [f"{indent}if ({cond}) then", then]
        # ``elif`` flattens.
        cur = node.orelse
        while cur and len(cur) == 1 and isinstance(cur[0], ast.If):
            sub = cur[0]
            cond = self.emit_logical_test(sub.test)
            sub_body = self.emit_block(sub.body, indent + "    ")
            out.append(f"{indent}else if ({cond}) then")
            out.append(sub_body)
            cur = sub.orelse
        if cur:
            else_body = self.emit_block(cur, indent + "    ")
            out.append(f"{indent}else")
            out.append(else_body)
        out.append(f"{indent}end if")
        return "\n".join(out)

    def is_int_flag_scalar(self, node: ast.expr) -> bool:
        """arr[i] (int param array) or a bare int scalar (param or local) used as a 0/1 flag; a param cannot be retyped
        to logical (C ABI)."""
        ints = self._int_array_names
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ints:
            return True
        int_scalars = self._int_scalar_names
        if int_scalars is None:
            # Symbols too, not just scalars: a ``parameters:`` preset entry becomes a SymbolDesc
            # (frontend/kernel_ir.py), so a 0/1 config toggle declared there (crc16's ``reflect_out``) is an
            # integer param that never appears in ``kir.scalars``.
            int_scalars = {s.name for s in self.kir.symbols}
            int_scalars |= {s.name for s in self.kir.scalars if dtypes.is_integer(s.dtype)}
            self._int_scalar_names = int_scalars
        # An integer implicit local too: the hoisted result of ``np.all`` / ``np.any`` is declared integer.
        return isinstance(node, ast.Name) and (node.id in int_scalars or node.id in self._int_kinds)

    def is_logical_node(self, node: ast.expr) -> bool:
        """True when node emits a Fortran LOGICAL.

        THE logical-ness oracle for this backend: operand routing (& | ^ -> .AND./.OR./.NEQV.),
        ``.not.`` of a mask, the ``<logical> /= 0`` truthiness fold, and the ``if`` condition
        emitters all ask this one question. Splitting it into per-site copies is what let an
        ``if (~mask(i))`` condition get wrapped ``/= 0`` while the sibling ``.and.`` operand path
        got it right, so keep every caller on this single predicate.
        """
        # Compare / BoolOp / not / ~logical / a & | ^ combine of logicals.
        if produces_logical(node):
            return True
        # ~x and a & | ^ combine are logical iff their operands are, INCLUDING when the operand is
        # only known logical from the side tables below (produces_logical is module-level and
        # cannot see them), so recurse through this method rather than through produces_logical.
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return self.is_logical_node(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            return self.is_logical_node(node.left) and self.is_logical_node(node.right)
        # A folded ``.true.`` / ``.false.`` literal.
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return True
        # A bool-typed scalar parameter (vexx_k config flag) declares logical(c_bool).
        if isinstance(node, ast.Name) and node.id in self.bool_scalar_names():
            return True
        # A boolean-array/scalar local, bare or subscripted. Two sources, because the DECLARATION
        # has two: a name this pass named logical, and a name whose recorded element dtype is bool
        # (``nz = qq > 1e-08``).
        logicals = self._logical_array_locals
        elem = self._local_elem_dtypes
        base = (
            node.value.id
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            else node.id
            if isinstance(node, ast.Name)
            else None
        )
        return base is not None and (base in logicals or elem.get(base) in ("bool", "bool_"))

    def bool_scalar_names(self) -> set[str]:
        """Scalar params the frontend typed bool; they declare logical(c_bool) already, so must NOT be wrapped /= 0."""
        names = self._bool_scalar_names_cache
        if names is None:
            names = {s.name for s in self.kir.scalars if s.dtype in ("bool", "bool_")}
            self._bool_scalar_names_cache = names
        return names

    def as_logical_operand(self, node: ast.expr) -> str:
        """Emit node as a Fortran LOGICAL operand for .and./.or.; a non-logical value becomes (expr) /= 0."""
        e = self.emit_expr(node)
        if self.is_logical_node(node):
            return e
        return f"({e}) /= 0"

    def as_numeric_operand(self, node: ast.expr) -> str:
        """Emit node as a Fortran NUMERIC operand; a LOGICAL value becomes numpy's 0/1 promotion.

        numpy adds a boolean mask straight into an integer array (``bin_id + (edges <= radius)``);
        Fortran has no implicit LOGICAL-to-number conversion and gfortran rejects the arithmetic
        outright. MERGE over the int64 ABI kind is that promotion, and a real-typed sibling promotes
        the integer as usual.
        """
        e = self.emit_expr(node)
        if not self.is_logical_node(node):
            return e
        ik = self.int_kind_selector()
        return f"merge(1_{ik}, 0_{ik}, {e})"

    def emit_logical_test(self, node: ast.expr) -> str:
        """Emit a condition expression as a Fortran scalar LOGICAL, wrapping an integer-ish expression with /= 0."""
        cond = self.emit_expr(node)
        # Already logical (& | ^ / ~ over LOGICAL operands yields LOGICAL too) -- no wrap
        # needed; wrapping it in /= 0 would be a LOGICAL-vs-INTEGER type error.
        if self.is_logical_node(node):
            return cond
        # Heuristic: a bitwise BinOp, an int-intrinsic Call, or a Name in int_uses -- wrap with /= 0.
        int_uses = self.int_uses_()

        def is_int_expr(n: ast.expr) -> bool:
            # A LOGICAL subexpression is never integer, whatever its operator says: ``~m`` and
            # ``m1 ^ m2`` are .not./.neqv. on masks, not NOT/IEOR on bits.
            if self.is_logical_node(n):
                return False
            if isinstance(n, ast.Constant):
                return isinstance(n.value, int) and not isinstance(n.value, bool)
            if isinstance(n, ast.BinOp):
                BITWISE = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)
                if isinstance(n.op, BITWISE):
                    return True
                return is_int_expr(n.left) and is_int_expr(n.right)
            if isinstance(n, ast.UnaryOp):
                if isinstance(n.op, ast.Invert):
                    return True
                return is_int_expr(n.operand)
            # IAND/IOR etc. are emitted from bitwise BinOps; bare int/len calls also return int.
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in INT_EXTRACTING_CALLS:
                return True
            if isinstance(n, ast.Name):
                # A declared integer local (an ``np.all``/``np.any`` 0/1 accumulator) is a flag too.
                return n.id in int_uses or n.id in self._int_kinds
            return False

        # if arr[i]: where arr is an int parameter flag.
        if is_int_expr(node) or self.is_int_flag_scalar(node):
            return f"({cond}) /= 0"
        return cond

    def emit_assign(self, node: ast.Assign, indent: str) -> str:
        """Emit one assignment as Fortran statements."""
        if len(node.targets) != 1:
            raise NotImplementedError("chained assignment not supported")
        target = node.targets[0]
        # ``X = helper(args)`` where helper is emitted as a subroutine taking its result through
        # an out-param -> ``call helper(...)`` with X spliced into the result dummy's ABI slot
        # (it sorts among the pointer params, it is not pinned last).
        # fortran_safe on the lookup for the same reason emit_stmt does it: _helper_out is keyed by
        # the gfortran-accepted spelling, which differs from the tree's for an underscore-led helper.
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and fortran_safe(node.value.func.id) in self._helper_out
        ):
            return self.emit_helper_call_assign(node, target, indent)
        # The __hpcagent_bench_zeros__ marker may have been renamed by the
        # leading-underscore-strip pass to ``x_hpcagent_bench_zeros__``.
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in ZEROS_MARKER_NAMES
        ):
            return self.emit_zeros_marker(node, target, indent) if isinstance(target, ast.Name) else ""
        # Storing a numeric 0/1 into a LOGICAL array element must be a logical literal.
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id in self._logical_array_locals
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (int, bool))
        ):
            return f"{indent}{self.emit_expr(target)} = {'.true.' if node.value.value else '.false.'}"
        # Fortran has no implicit LOGICAL/number conversion in either direction, and numpy has both:
        # ``uspp = 1 if uspp else 0`` stores an int into a bool, a mask sum reads a bool as 0/1.
        # Convert on the TARGET's kind so neither store is a type error.
        rhs = (
            self.as_logical_operand(node.value) if self.is_logical_node(target) else self.as_numeric_operand(node.value)
        )
        lhs = self.emit_expr(target)
        fns = self.store_fns(target)
        if fns is not None:  # fp8 target: demote the real(c_float) RHS to the byte
            rhs = f"{fns.demote}({rhs})"
        # Rebase a value entering an index array. Skipped when the RHS is an index read plus integers
        # (``path[t] = perm[k] + 1`` is already one-based); that shape would double. The mirror: an
        # index read leaving for a location that is NOT an index goes back to numpy's 0-based value.
        if self.writes_index_array(target):
            if not self.reads_index_array(node.value):
                rhs = f"({rhs}) + 1"
        elif self.carries_index_value(node.value):
            rhs = f"({rhs}) - 1"
        return f"{indent}{lhs} = {unprotected(rhs)}"

    def emit_helper_arg(self, node: ast.expr) -> str:
        """One actual argument of a helper call. A whole array is passed as it is stored: the dummy
        is declared in the array's own dtype, so an fp8 / bf16 array is never wrapped in the
        promote a value READ takes (a scalar conversion applied to an array is a rank mismatch)."""
        if isinstance(node, ast.Name) and node.id in self.array_shapes and node.id not in self._size1_arrays:
            return node.id
        return self.emit_expr(node)

    def emit_helper_call_assign(self, node: ast.Assign, target: ast.expr, indent: str) -> str:
        """``X = helper(args)`` with helper emitted as a subroutine taking its result through an
        out-param -> ``call helper(...)`` with X spliced into the result dummy's ABI slot (it sorts
        among the pointer params, it is not pinned last). The lookup goes through fortran_safe:
        _helper_out is keyed by the gfortran-accepted spelling."""
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
            raise NotImplementedError("a helper call assignment calls a named helper")
        name = fortran_safe(call.func.id)
        slot = self._helper_ret_slot[name]
        call_args = [self.emit_helper_arg(a) for a in call.args]
        call_args.insert(slot, self.emit_expr(target))
        # ABI-aligned with call_args now that the result sits in its slot; the result dummy is
        # intent(inout) and must stay a bare name, so it is never wrapped.
        types = self._helper_param_types.get(name)
        if types is not None:
            call_args = [
                a if i == slot else coerce_to_fortran_type(a, t, self._own_scalar_types)
                for i, (a, t) in enumerate(zip(call_args, types, strict=False))
            ]
        return f"{indent}call {name}({', '.join(call_args)})"

    def emit_zeros_marker(self, node: ast.Assign, target: ast.Name, indent: str) -> str:
        """A ``__hpcagent_bench_zeros__`` marker: the ALLOCATE of a local whose shape uses a loop iter
        (now in scope), or the re-fill of a fixed-bound zeros / ones local (Fortran zeroes nothing at
        declaration); nothing for an empty / scratch local declared in the prelude."""
        inline = self.inline_alloc_locals
        marker_args = node.value.args if isinstance(node.value, ast.Call) else []
        if target.id in inline:
            rev_shape, ftype_ = inline[target.id]
            dims = ", ".join(rev_shape)
            t = target.id
            # Allocate only once, reusing the buffer when the shape is unchanged (a
            # same-shape __reassign__ self-assign reads OLD values); guard PER DIMENSION:
            # a reshape/transpose transient can keep its product while extents shift.
            realloc = (
                " .or. ".join(f"size({t}, {i + 1}) /= ({d})" for i, d in enumerate(rev_shape))
                if rev_shape
                else f"size({t}) /= 1"
            )
            alloc = (
                f"{indent}if (.not. allocated({t})) then\n"
                f"{indent}    allocate({t}({dims}))\n"
                f"{indent}else if ({realloc}) then\n"
                f"{indent}    deallocate({t})\n"
                f"{indent}    allocate({t}({dims}))\n"
                f"{indent}end if"
            )
            # An ALLOCATABLE np.zeros/np.ones must ALSO be filled after
            # allocation -- Fortran allocate does NOT initialise the memory
            # (unlike the C path's memset). The __reassign__ sentinel (a
            # self-referential reset the following loop reads) is skipped.
            is_reassign = any(isinstance(a, ast.Constant) and a.value == "__reassign__" for a in marker_args)
            if not is_reassign:
                kind = self.kir.zeros_fills.get(target.id)
                is_logical = target.id in self._logical_array_locals
                if kind in ("zeros", "zeros_like"):
                    alloc += f"\n{indent}{t} = {'.false.' if is_logical else '0'}"
                elif kind in ("ones", "ones_like"):
                    alloc += f"\n{indent}{t} = {'.true.' if is_logical else '1'}"
            return alloc
        # A __reassign__ marker (a whole-array reassignment immediately
        # followed by a loop that fully overwrites X) must NOT be re-zeroed:
        # the loop may read the old X, and re-zeroing here corrupts it.
        if any(isinstance(a, ast.Constant) and a.value == "__reassign__" for a in marker_args):
            return ""
        # A fixed-bound zeros/ones local re-constructed here must be
        # re-filled: Fortran does NOT zero arrays at declaration.
        kind = self.kir.zeros_fills.get(target.id)
        # A LOGICAL array fills with .false./.true. -- Fortran rejects int 0/1 there.
        is_logical = target.id in self._logical_array_locals
        if kind in ("zeros", "zeros_like"):
            return f"{indent}{target.id} = {'.false.' if is_logical else '0'}"
        if kind in ("ones", "ones_like"):
            return f"{indent}{target.id} = {'.true.' if is_logical else '1'}"
        return ""  # local declared in prelude (empty / scratch)

    def emit_augassign(self, node: ast.AugAssign, indent: str) -> str:
        """Emit an augmented assignment as ``x = x op v``."""
        lhs = self.emit_expr(node.target)
        rhs = self.emit_expr(node.value)
        fp8 = self.store_fns(node.target)
        if fp8 is not None:
            # y(i) += e on fp8 storage: the target is a 1-byte code, so the READ
            # must promote and the result demote -- the two lhs below are NOT interchangeable.
            op = BINOP_.get(type(node.op))
            if op is None:
                raise NotImplementedError(f"augmented op {type(node.op).__name__} on fp8")
            return f"{indent}{lhs} = {fp8.demote}({fp8.promote}({lhs}) {op} ({rhs}))"
        # Bitwise / shift augmented ops -- map to the integer
        # intrinsic forms used in the BinOp emit.
        if isinstance(node.op, ast.BitAnd):
            return f"{indent}{lhs} = IAND({lhs}, {rhs})"
        if isinstance(node.op, ast.BitOr):
            return f"{indent}{lhs} = IOR({lhs}, {rhs})"
        if isinstance(node.op, ast.BitXor):
            return f"{indent}{lhs} = IEOR({lhs}, {rhs})"
        if isinstance(node.op, ast.LShift):
            return f"{indent}{lhs} = ISHFT({lhs}, {rhs})"
        if isinstance(node.op, ast.RShift):
            # numpy >> on a signed integer is arithmetic (sign-preserving); ISHFT is
            # logical (zero-fill). SHIFTA replicates the sign bit.
            return f"{indent}{lhs} = SHIFTA({lhs}, {rhs})"
        # // and % have no Fortran compound form with numpy semantics: BINOP maps FloorDiv->'/'
        # (integer truncation / real division, not floor) and Mod->'MOD' (a function, so ``x MOD y``
        # is invalid infix). Expand ``t //= v`` / ``t %= v`` to ``t = t <op> v`` through the BinOp
        # emitter, which applies the floor formula / python_mod.
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            return f"{indent}{lhs} = {self.emit_expr(ast.BinOp(left=node.target, op=node.op, right=node.value))}"
        op = BINOP_.get(type(node.op))
        if op is None:
            raise NotImplementedError(f"augmented op {type(node.op).__name__}")
        return f"{indent}{lhs} = {lhs} {op} ({rhs})"

    def wrap_narrow(self, text: str, wrap: str) -> str:
        """Re-wrap a wide int64 expression back to its narrow element width, matching numpy's dtype wraparound.

        A SIGNED width (int8/16/32): ``INT(x, narrow_kind)`` two's-complement wraps (verified: INT(200,
        c_int8_t) == -56), matching numpy's signed wrap; the outer INT re-widens to the int64 ABI kind so
        the wrapped value still composes with its int64 siblings (nussinov's ``max(table, a + b)`` mixes
        the two, and gfortran rejects mixed kinds).

        An UNSIGNED width (uint8/16/32) is NOT the same value: numpy wraps modulo 2**N, keeping a
        NONNEGATIVE result (255 stays 255), while the signed form above reinterprets the same bit pattern
        as negative (255 -> -1) -- invisible through a ring op (+/-/* compose the same either way) but
        wrong the moment the wrapped value feeds a non-ring consumer like ``//`` (255 // 2 == 127 wide,
        vs -1 // 2 == -1 floored). So an unsigned width instead masks the low N bits with IAND, kept
        nonnegative in int64 -- exactly the promotion an unsigned array element already gets on READ
        (see the ``iand`` in :meth:`emit_subscript`'s narrow-read seam)."""
        sel = self.int_kind_selector()
        if wrap.startswith("uint"):
            mask = (1 << (dtypes.itemsize(wrap) * dtypes.BITS_PER_BYTE)) - 1
            return f"IAND(INT(({text}), {sel}), {mask}_{sel})"
        tag = self.int_tag(wrap)
        if tag is None:
            raise NotImplementedError(f"cannot wrap to the non-integer dtype {wrap}")
        return f"INT(INT(({text}), {self.int_kind_selector(tag)}), {sel})"

    def index_reads(self, node: ast.expr) -> list[ast.expr]:
        """Every read of an index array inside ``node``, outermost-first.

        A read's own axes are NOT searched: ``nbr_idx[i, j, n]`` gathers with ``i``/``j``/``n``,
        which are ordinary 0-based expressions and get the ordinary ``+ 1``. Nor are the axes of a read
        of any other array: ``char_class[text[i]]`` is an element of ``char_class``, a 0-based value, and
        the ``text[i]`` that gathers it is checked when that subscript is emitted (csv_tokenize's
        ``trans[state, char_class[text[i]]]``).
        """
        hits: list[ast.expr] = []
        stack: list[ast.AST] = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.Subscript) and isinstance(cur.value, ast.Name) and cur.value.id in self.index_arrays:
                hits.append(cur)
                continue
            if isinstance(cur, ast.Name) and cur.id in self.index_arrays:
                hits.append(cur)
                continue
            if isinstance(cur, ast.Subscript):
                stack.append(cur.value)
                continue
            stack.extend(ast.iter_child_nodes(cur))
        return hits

    def additive_index_chain(self, node: ast.expr, hit: ast.expr) -> bool:
        """``node`` is ``hit`` with integer terms ADDED to or SUBTRACTED from it.

        Addition commutes with the base shift, which is what makes this safe: the delivered value
        is ``r + base``, so ``perm[i] + 1`` is ``(r + 1) + base`` -- the element numpy's
        ``perm[i] + 1`` names, spelled identically. A CSR row bound is exactly this shape
        (``L_indptr[row + 1]``, sptrsv_level), so refusing it refused the access the tag exists
        for. Multiplication does not commute, and neither does the read sitting on the right of a
        subtraction (``k - perm[i]`` negates the base), so both stay refused.
        """
        node = peel_int_casts(node)
        if node is hit:
            return True
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub)):
            return False
        if self.index_reads(node.left):
            return self.additive_index_chain(node.left, hit)
        if isinstance(node.op, ast.Sub):
            return False
        return self.additive_index_chain(node.right, hit)

    def reads_index_array(self, node: ast.expr) -> bool:
        """``node`` delivers one index-array value, so it is already the subscript.

        Integer terms may travel with it -- :meth:`additive_index_chain` has why the shift
        survives that. Anything else is REFUSED, not guessed: the buffer carries exactly one base
        shift, and ``idx[i] * k`` would silently consume it as though it were part of ``k``.
        """
        if not self.index_arrays:
            return False  # the common case: no declared index arrays, no walk
        node = peel_int_casts(node)
        hits = self.index_reads(node)
        if not hits:
            return False
        if len(hits) == 1 and self.additive_index_chain(node, hits[0]):
            return True
        raise NotImplementedError(
            f"{self.kir.short_name or self.kir.kernel_name}: subscript {ast.unparse(node)!r} combines an "
            f"index_array read with terms the base shift does not survive. Such a buffer arrives in "
            f"the target language's own base, so a value may be the subscript itself (``a[ip[j]]``) "
            f"or that plus/minus integers (``a[ip[j] + 1]``), but not scaled or mixed with a second "
            f"read. A buffer whose values are also COMPARED against 0-based quantities has no "
            f"single base and must not carry index_array in its manifest at all."
        )

    def carries_index_value(self, node: ast.expr) -> bool:
        """``node`` is one index-array value, plus or minus integers, so it holds the delivered base.

        Stored into a buffer or local that is not an index (``assign_out[i] = feasible[c]``, a token
        id written to an output, a local that also takes 0-based values), the value must leave that
        base, or it lands one high and the seam, which rebases only index buffers, returns it one
        high. Unlike :meth:`reads_index_array` this never refuses: any other mix is emitted as written.
        """
        if not self.index_arrays:
            return False  # the common case: no declared index arrays, no walk
        node = peel_int_casts(node)
        hits = self.index_reads(node)
        return len(hits) == 1 and self.additive_index_chain(node, hits[0])

    def writes_index_array(self, target: ast.expr) -> bool:
        """``target`` STORES into a buffer whose elements are subscripts (Sec. 7 ``index_array``).

        The seam hands such a buffer to Fortran one-based and takes it back zero-based, so a value
        the emitter computed in its own zero-based convention -- an argmax result, a loop variable,
        a literal -- has to be shifted on the way in or it lands a base low AND leaves a base low.
        Suppressing the ``+ 1`` on reads without doing this is worse than not tagging at all:
        ``viterbi``'s backtrace then gathers one short and reports one short, silently.
        """
        if not self.index_arrays:
            return False  # the common case: no declared index arrays, no walk
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            return target.value.id in self.index_arrays
        return isinstance(target, ast.Name) and target.id in self.index_arrays

    def name_dtype(self, name: str) -> str | None:
        """dtype of a Name -- an array, a local, or a by-value scalar param (so an fp8 alpha is promoted on read)."""
        for a in self.kir.arrays:
            if a.name == name:
                return a.dtype
        dt = self.kir.local_dtypes.get(name)
        if dt is not None:
            return dt
        for sca in self.kir.scalars:
            if sca.name == name:
                return sca.dtype
        return None

    def emit_expr_inner(self, node: ast.expr) -> str:
        """Emit one expression as Fortran."""
        if isinstance(node, ast.Constant):
            return self.emit_constant(node.value)
        if isinstance(node, ast.Name):
            return self.emit_name_read(node)
        if isinstance(node, ast.Tuple):
            # (a, b, c) as an axis tuple / array constructor -- emit the Fortran
            # array constructor syntax. Bare elements only.
            elts = ", ".join(self.emit_expr(e) for e in node.elts)
            return f"[{elts}]"
        if isinstance(node, ast.UnaryOp):
            return self.emit_unaryop(node)
        if isinstance(node, ast.BinOp):
            return self.emit_binop(node)
        if isinstance(node, ast.BoolOp):
            op = BOOLOP_[type(node.op)]
            # and/or are LOGICAL operators in Fortran: an int-flag operand must be
            # compared to zero so it's logical, not bare integer C truthiness.
            parts = [self.as_logical_operand(v) for v in node.values]
            return "(" + f" {op} ".join(parts) + ")"
        if isinstance(node, ast.Compare):
            return self.emit_compare(node)
        if isinstance(node, ast.Subscript):
            return self.emit_subscript(node)
        if isinstance(node, ast.Call):
            return self.emit_call(node)
        if isinstance(node, ast.IfExp):
            # Never reached: hoist_ifexp_stmts lowers every IfExp to an if/else-over-a-temp first.
            # merge(a, b, mask) evaluates BOTH branches, so it cannot stand in for a guard that
            # skips a division-by-zero / out-of-bounds branch.
            raise NotImplementedError(f"unhoisted IfExp reached emit (line {line_of(node)}): {ast.unparse(node)[:120]}")
        # A bare z.real/z.imag never reaches emit: native_desugar rewrites it to
        # np.real(z)/np.imag(z) at parse time, handled by that canonical call form.
        raise NotImplementedError(f"expression {type(node).__name__} (line {line_of(node)})")

    def emit_constant(self, v: object) -> str:
        """Emit a literal with the kernel's real kind."""
        if isinstance(v, bool):
            return ".true." if v else ".false."
        # Parenthesise NEGATIVE literals: gfortran rejects a unary minus immediately following a
        # binary operator (a - -0.7).
        if isinstance(v, int):
            return f"({v})" if v < 0 else str(v)
        if isinstance(v, float):
            if not math.isfinite(v):
                # inf/nan have no Fortran literal form -- express via ieee_value
                # and flag the intrinsic use.
                self._used_ieee = True
                if math.isnan(v):
                    return f"ieee_value(0.0_{self._rk}, ieee_quiet_nan)"
                sign = "ieee_positive_inf" if v > 0 else "ieee_negative_inf"
                return f"ieee_value(0.0_{self._rk}, {sign})"
            lit = f"{v}_{self._rk}"
            return f"({lit})" if v < 0 else lit
        if isinstance(v, complex):
            # Fortran complex literal: (real, imag)
            return f"({v.real}_{self._rk}, {v.imag}_{self._rk})"
        if v is None:
            # None only appears in a dropped kwarg (e.g. rcond=None); emit
            # Fortran's null marker so a leaked use fails clearly at runtime.
            return "0"
        raise NotImplementedError(f"literal {v!r}")

    def emit_name_read(self, node: ast.Name) -> str:
        """Emit a name read; ``INFINITY`` and ``NAN`` become ``ieee_value``."""
        # np.inf/np.nan were lowered to the C99 INFINITY/NAN names; Fortran has
        # no such macro, so express them as the kind-matched ieee_value.
        if node.id == "INFINITY":
            self._used_ieee = True
            return f"ieee_value(0.0_{self._rk}, ieee_positive_inf)"
        if node.id == "NAN":
            self._used_ieee = True
            return f"ieee_value(0.0_{self._rk}, ieee_quiet_nan)"
        # A size-1 array read bare in a value expression is its sole element
        # x(1), not the whole rank-1 array -- so a(i+1) > x is a scalar comparison.
        access = node.id
        if node.id in self._size1_arrays:
            # Every dim is 1, and Fortran takes one subscript per dim: ``lj1(1, 1)`` for a (1, 1) array.
            access = f"{node.id}({', '.join(['1'] * len(self.array_shapes.get(node.id, (1,))))})"
        return self.promote_name_read(node, access)

    def emit_unaryop(self, node: ast.UnaryOp) -> str:
        """Emit a unary operation; ``~`` on a logical is ``.not.``."""
        if isinstance(node.op, ast.Invert):
            # ~x on a boolean operand is numpy logical negation, not bitwise NOT
            # -- emit .not.; on an integer operand it stays Fortran NOT(x).
            if self.is_logical_node(node.operand):
                return f".not. ({self.emit_expr(node.operand)})"
            return f"NOT({self.emit_expr(node.operand)})"
        if isinstance(node.op, ast.USub):
            return f"(-({self.emit_expr(node.operand)}))"
        if isinstance(node.op, ast.UAdd):
            return f"(+({self.emit_expr(node.operand)}))"
        if isinstance(node.op, ast.Not):
            # .not. needs a LOGICAL operand: an int flag (not lvn_only) must
            # become .not. ((lvn_only) /= 0), not .not. <int>.
            return f"(.not. {self.as_logical_operand(node.operand)})"
        raise NotImplementedError(f"unary {type(node.op).__name__}")

    def emit_binop(self, node: ast.BinOp) -> str:
        """Emit a binary operation with NumPy semantics for power, floor division and modulo."""
        # Pow: Fortran has ** for both integer and real exponents.
        if isinstance(node.op, ast.Pow):
            if self.expr_is_integer(node.left) and self.expr_is_integer(node.right):
                refuse_negative_int_power(node.left, node.right)
            return f"({self.emit_expr(node.left)} ** {self.emit_expr(node.right)})"
        # FloorDiv: Fortran's FLOOR(a/b) gives numpy // semantics; FLOOR defaults
        # to int32, so pin it to the int64 ABI kind to avoid clashing with int64 operands.
        if isinstance(node.op, ast.FloorDiv):
            return self.emit_floordiv(node)
        # Bitwise ops: Fortran uses IAND/IOR/IEOR/NOT for integer bit ops (both
        # args must share a kind, so a bare literal takes the other side's suffix).
        # & / | on LOGICAL operands (numpy's elementwise boolean AND/OR) must be
        # .AND./.OR. instead -- IAND/IOR reject a logical operand.
        if isinstance(node.op, ast.BitAnd):
            if self.is_logical_node(node.left) and self.is_logical_node(node.right):
                return f"({self.emit_expr(node.left)} .AND. {self.emit_expr(node.right)})"
            left, right = self.emit_bitwise_pair(node.left, node.right)
            return f"IAND({left}, {right})"
        if isinstance(node.op, ast.BitOr):
            if self.is_logical_node(node.left) and self.is_logical_node(node.right):
                return f"({self.emit_expr(node.left)} .OR. {self.emit_expr(node.right)})"
            left, right = self.emit_bitwise_pair(node.left, node.right)
            return f"IOR({left}, {right})"
        if isinstance(node.op, ast.BitXor):
            # ^ on LOGICAL masks is elementwise XOR -> .neqv. (IEOR rejects a
            # logical operand), mirroring the & / | handling above.
            if self.is_logical_node(node.left) and self.is_logical_node(node.right):
                return f"({self.emit_expr(node.left)} .neqv. {self.emit_expr(node.right)})"
            left, right = self.emit_bitwise_pair(node.left, node.right)
            return f"IEOR({left}, {right})"
        if isinstance(node.op, ast.LShift):
            left, right = self.emit_bitwise_pair(node.left, node.right)
            return f"ISHFT({left}, {right})"
        if isinstance(node.op, ast.RShift):
            # numpy >> on a signed integer is arithmetic (sign-preserving);
            # ISHFT is logical (zero-fill); SHIFTA replicates the sign bit.
            left, right = self.emit_bitwise_pair(node.left, node.right)
            return f"SHIFTA({left}, {right})"
        # MatMult: A @ B is hoisted upstream (a gemm marker or a loop nest); one that survives is a MATMUL.
        if isinstance(node.op, ast.MatMult):
            return self.emit_matmult(node)
        op = BINOP_.get(type(node.op))
        if op is None:
            raise NotImplementedError(f"binop {type(node.op).__name__}")
        if op == "MOD":
            # Python/numpy % takes the sign of the divisor; Fortran MOD takes
            # the dividend's, MODULO the divisor's -- use MODULO, kind-matched
            # like the bitwise pairs since it requires same-kind args.
            left, right = self.emit_bitwise_pair(node.left, node.right)
            return f"MODULO({left}, {right})"
        return f"({self.as_numeric_operand(node.left)} {op} {self.as_numeric_operand(node.right)})"

    def emit_floordiv(self, node: ast.BinOp) -> str:
        """Emit ``a // b`` with NumPy's flooring semantics."""
        if self.expr_is_integer(node.left) and self.expr_is_integer(node.right):
            # Integer //: Fortran / truncates toward zero but numpy // floors
            # toward -inf. Cast both operands to one kind, then correct the
            # truncated quotient by -1 when the remainder is nonzero and signs differ.
            ik = self.int_kind_selector()
            self._used_floordiv_int.add(ik)
            a = f"INT({self.emit_expr(node.left)}, {ik})"
            b = f"INT({self.emit_expr(node.right)}, {ik})"
            return f"npb_floordiv_i({a}, {b})"
        # Float //: numpy floor_divide returns a FLOAT floor (FLOOR() would truncate to
        # int64). ``(a - MODULO(a, b)) / b`` is the real-valued floor; Fortran real MODULO is
        # divisor-signed like numpy's mod, so sign and NaN/Inf match. REAL(.., dk) forces
        # double first so a bare single REAL does not drop mantissa bits.
        dk = double_kind()
        self._used_floordiv_real = True
        a = f"REAL({self.emit_expr(node.left)}, {dk})"
        b = f"REAL({self.emit_expr(node.right)}, {dk})"
        return f"npb_floordiv_r({a}, {b})"

    def emit_matmult(self, node: ast.BinOp) -> str:
        """A surviving ``A @ B`` (the lowering normally hoists it into a loop): scalar * scalar for two
        fully-indexed Subscripts or two scalar Names (MATMUL rejects rank-0), DOT_PRODUCT for two
        rank-1 operands (SUM(a*b) when one is complex: DOT_PRODUCT conjugates its first argument,
        numpy does not), else MATMUL with the operands SWAPPED -- arrays are declared with reversed
        dims, so each stored array is the transpose of its numpy view and C = A @ B is stored C^T =
        MATMUL(B_stored, A_stored)."""
        if is_scalar_access(node.left) and is_scalar_access(node.right):
            return f"({self.emit_expr(node.left)} * {self.emit_expr(node.right)})"
        if self.is_1d_operand(node.left) and self.is_1d_operand(node.right):
            le, re = self.emit_expr(node.left), self.emit_expr(node.right)
            if self.operand_is_complex(node.left) or self.operand_is_complex(node.right):
                return f"SUM(({le}) * ({re}))"
            return f"DOT_PRODUCT({le}, {re})"
        if self.is_scalar_name(node.left) and self.is_scalar_name(node.right):
            return f"({self.emit_expr(node.left)} * {self.emit_expr(node.right)})"
        return f"MATMUL({self.emit_expr(node.right)}, {self.emit_expr(node.left)})"

    def declared_shape(self, name: str) -> tuple[str, ...] | None:
        """The shape of a kernel array, else of a zeros local (None for an empty or unknown one)."""
        shape = next((a.shape for a in self.kir.arrays if a.name == name), None)
        return shape or self.kir.zeros_locals.get(name) or None

    def is_1d_operand(self, n: ast.expr) -> bool:
        """A rank-1 matmul operand: a 1-D array Name, a slice of a 1-D array, or a rank-1 fancy gather
        of a 1-D array through a 1-D index array."""
        if isinstance(n, ast.Name):
            s = self.declared_shape(n.id)
            return s is not None and len(s) == 1
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            s = self.declared_shape(n.value.id)
            if s is None or len(s) != 1:
                return False
            if isinstance(n.slice, ast.Slice):
                return True
            for sub in walk_nodes(n.slice):
                if isinstance(sub, ast.Name):
                    slot_shape = self.declared_shape(sub.id)
                    if slot_shape is not None and len(slot_shape) == 1:
                        return True
        return False

    def is_scalar_name(self, n: ast.expr) -> bool:
        """A bare Name that is neither a kernel array nor a zeros local."""
        if not isinstance(n, ast.Name):
            return False
        if any(a.name == n.id for a in self.kir.arrays):
            return False
        return n.id not in self.kir.zeros_locals

    def emit_compare(self, node: ast.Compare) -> str:
        """Emit a comparison; a logical compared with 0 becomes the logical itself."""
        # <LOGICAL> != 0 / == 0 is a truthiness test on a boolean operand.
        # Fortran has no LOGICAL-vs-0 comparison, so emit the logical directly/negated.
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            for a, b in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
                if (
                    self.is_logical_node(a)
                    and isinstance(b, ast.Constant)
                    and b.value == 0
                    and not isinstance(b.value, bool)
                ):
                    le = self.emit_expr(a)
                    return le if isinstance(node.ops[0], ast.NotEq) else f".not. ({le})"
        # LOGICAL vs LOGICAL uses .eqv. / .neqv.; gfortran rejects == between two of them
        # (bitonic_sort's ``ascending == (idx < partner)``).
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            left, right = node.left, node.comparators[0]
            if self.is_logical_node(left) and self.is_logical_node(right):
                op = ".eqv." if isinstance(node.ops[0], ast.Eq) else ".neqv."
                return f"({self.emit_expr(left)} {op} {self.emit_expr(right)})"
        # Python chained comparison a < b < c == (a<b) and (b<c); Fortran has
        # no chaining, so emit an explicit .and. join.
        operands = [self.emit_compare_operand(node.left)] + [self.emit_compare_operand(c) for c in node.comparators]
        terms = [f"({operands[i]} {CMPOP_[type(op)]} {operands[i + 1]})" for i, op in enumerate(node.ops)]
        return terms[0] if len(terms) == 1 else "(" + " .and. ".join(terms) + ")"

    def emit_compare_operand(self, node: ast.expr) -> str:
        """A comparison operand; in a single-precision kernel a float constant expression is folded and compared in
        double, as the references compare it (:func:`operators.folded_float_constant`)."""
        value = operators.folded_float_constant(node)
        if value is not None and self._rk != "c_double":
            return f"({value!r}_c_double)" if value < 0 else f"{value!r}_c_double"
        return self.emit_expr(node)

    def expr_is_real(self, e: ast.expr) -> bool:
        """True only when e is PROVABLY real-typed; deliberately not the complement of expr_is_integer."""
        if isinstance(e, ast.Constant):
            return isinstance(e.value, float)
        if isinstance(e, (ast.Name, ast.Subscript)):
            base: ast.expr = e
            while isinstance(base, ast.Subscript):
                base = base.value
            if not isinstance(base, ast.Name) or self.name_int_kind(base.id) is not None:
                return False
            for decl in descs(self.kir.arrays, self.kir.scalars):
                if decl.name == base.id:
                    # Real iff the registry says the dtype is neither integer nor logical.
                    return self.int_tag(decl.dtype) is None and decl.dtype != "bool"
            # Fresh local arrays carry their resolved element dtype in the emit-time
            # local-dtype map, not in kir.arrays.
            dt = self._local_elem_dtypes.get(base.id)
            if dt is not None:
                return self.int_tag(dt) is None and dt not in ("bool", "bool_")
            return False
        if isinstance(e, ast.UnaryOp):
            return self.expr_is_real(e.operand)
        if isinstance(e, ast.BinOp):
            return self.expr_is_real(e.left) or self.expr_is_real(e.right)
        return False

    def as_real_arg(self, node: ast.expr) -> str:
        """Emit node as an argument to a REAL-only intrinsic, wrapping a provably-integer expression in real(.., kind)."""
        text = self.emit_expr(node)
        return f"real({text}, {self._rk})" if self.expr_is_integer(node) else text

    def as_true_div_arg(self, node: ast.expr) -> str:
        """``as_real_arg`` for floor/ceil: a top-level int/int ``/`` must promote BOTH
        operands before dividing, not just cast the (already-truncated) result."""
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and self.expr_is_integer(node.left)
            and self.expr_is_integer(node.right)
        ):
            dk = double_kind()
            return f"(REAL({self.emit_expr(node.left)}, {dk}) / REAL({self.emit_expr(node.right)}, {dk}))"
        return self.as_real_arg(node)

    def expr_is_integer(self, e: ast.expr) -> bool:
        """True if e is an integer-typed Fortran expression (so a paired literal should be int-kinded)."""
        if isinstance(e, ast.Constant):
            return isinstance(e.value, int) and not isinstance(e.value, bool)
        if isinstance(e, ast.Name):
            return self.name_int_kind(e.id) is not None
        if isinstance(e, ast.Subscript):
            base = e.value
            return isinstance(base, ast.Name) and self.name_int_kind(base.id) is not None
        if isinstance(e, ast.UnaryOp):
            return self.expr_is_integer(e.operand)
        if isinstance(e, ast.BinOp) and not isinstance(e.op, ast.Div):
            return self.expr_is_integer(e.left) and self.expr_is_integer(e.right)
        if isinstance(e, ast.Call):
            # An int-returning call is INTEGER -- the same rule the min/max operand typing uses.
            fn = (
                e.func.id
                if isinstance(e.func, ast.Name)
                else (e.func.attr if isinstance(e.func, ast.Attribute) else "")
            )
            if fn in INT_RETURNING_CALLS:
                if fn in INT_CALLS_ARGDEP:
                    return all(self.expr_is_integer(a) for a in e.args)
                return True
        return False

    def emit_subscript(self, node: ast.Subscript) -> str:
        """Emit a subscript with 1-based, reversed indices; a boolean mask becomes ``PACK``."""
        # Boolean-mask indexing arr[mask] -> Fortran PACK(arr, mask). Detect by
        # looking at the slice slot for a Name resolving to a known-logical local.
        if (
            isinstance(node.value, ast.Name)
            and isinstance(node.slice, ast.Name)
            and node.slice.id in self._logical_array_locals
        ):
            return f"PACK({node.value.id}, {node.slice.id})"
        # Tuple subscripted by a constant integer: resolve at emit time (a
        # constant-folded shape indexed by D.shape[-2]).
        if isinstance(node.value, ast.Tuple):
            element = constant_tuple_element(node.value.elts, node.slice)
            if element is not None:
                return self.emit_expr(element)
        base, base_name, raw_elts = self.subscript_base_and_axes(node)
        rank = len(raw_elts)
        # More axes than the array HAS (the chained walk merges arr[i, j, k][mask]) is refused;
        # fewer axes is a legitimate section.
        declared = self.array_shapes.get(base_name)
        if declared is not None and rank > len(declared):
            raise NotImplementedError(index_rank_error(base_name, declared, rank))
        # After dim reversal, Python axis k maps to Fortran dim (rank - axis).
        adjusted = [self.fortran_axis_index(e, base_name, rank - axis) for axis, e in enumerate(raw_elts)]
        # Reverse the index order so Python row-major arr[i, j, k] accesses the same
        # memory as Fortran col-major arr(k+1, j+1, i+1) against a reversed-shape decl.
        adjusted.reverse()
        access = base + "(" + ", ".join(adjusted) + ")"
        # A Store (LHS) or an array-section read is left untouched; a scalar READ is promoted.
        is_section = any(":" in a for a in adjusted)
        if is_section or not isinstance(node.ctx, ast.Load):
            return access
        return self.promoted_element_read(access, base_name)

    def subscript_base_and_axes(self, node: ast.Subscript) -> tuple[str, str, list[ast.expr]]:
        """``(emitted base, base array name, index entries)``. Chained Subscripts ``arr[a][b, c]`` are
        numpy slice-then-index, i.e. ``arr[a, b, c]``: all axes are gathered onto the innermost Name.
        Otherwise the RAW Name is the base -- emit_expr would scalarise a size-1 array Name to x(1)
        and double-index it to x(1)(i)."""
        inner = node.value
        prefix_axes: list[ast.expr] = []
        while isinstance(inner, ast.Subscript) and isinstance(inner.value, ast.Name):
            inner_sl = inner.slice
            inner_elts = list(inner_sl.elts) if isinstance(inner_sl, ast.Tuple) else [inner_sl]
            prefix_axes = inner_elts + prefix_axes
            inner = inner.value
        sl = node.slice
        if prefix_axes and isinstance(inner, ast.Name):
            outer_elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            return inner.id, inner.id, prefix_axes + list(outer_elts)
        base = node.value.id if isinstance(node.value, ast.Name) else self.emit_expr(node.value)
        raw_elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
        return base, node.value.id if isinstance(node.value, ast.Name) else base, raw_elts

    def fortran_axis_index(self, e: ast.expr, base_name: str, f_dim: int) -> str:
        """One 0-based numpy index entry as a 1-based Fortran one: a negative constant ``arr[-K]`` ->
        ``SIZE - K + 1``; a slice (:meth:`fortran_section`); a value read out of an index array is
        already 1-based; anything else ``+ 1``."""
        if isinstance(e, ast.Constant) and isinstance(e.value, int) and e.value < 0:
            return f"SIZE({base_name}, {f_dim}) + ({e.value}) + 1"
        if (
            isinstance(e, ast.UnaryOp)
            and isinstance(e.op, ast.USub)
            and isinstance(e.operand, ast.Constant)
            and isinstance(e.operand.value, int)
        ):
            return f"SIZE({base_name}, {f_dim}) - {e.operand.value} + 1"
        if isinstance(e, ast.Slice):
            return self.fortran_section(e, f"SIZE({base_name}, {f_dim})")
        if self.reads_index_array(e):
            return self.emit_expr(e)
        return f"({self.emit_expr(e)}) + 1"

    def fortran_section(self, e: ast.Slice, dim: str) -> str:
        """``arr[lo:hi:step]`` as a 1-based inclusive Fortran section. Forward: a negative constant
        LOWER wraps (dim + K + 1); a positive constant UPPER is CLAMPED to the extent (numpy clamps
        ``a[:100]`` on a length-10 axis to 10); a negative UPPER wraps (dim + K). A negative-step
        ``a[hi:lo:-1]`` / ``a[::-1]`` walks HIGH -> LOW as a genuinely reversed section: the start
        defaults to the LAST element, the end to the FIRST (the half-open upper excludes its index
        going down: upper + 2, 1-based)."""
        step = e.step
        step_val = const_int(step)
        if step is not None and step_val is not None and step_val < 0:
            lo = self.section_start(e.lower, dim, default=dim)
            if e.upper is None:
                hi = "1"
            else:
                uv = const_int(e.upper)
                hi = (
                    f"({self.emit_expr(e.upper)}) + 2"
                    if uv is None
                    else (str(uv + 2) if uv >= 0 else f"{dim} + ({uv}) + 2")
                )
            return f"{lo}:{hi}:{self.emit_expr(step)}"
        lo = self.section_start(e.lower, dim, default="1")
        if e.upper is None:
            hi = dim
        else:
            uv = const_int(e.upper)
            if uv is None:
                hi = self.emit_expr(e.upper)
            elif uv < 0:
                hi = f"{dim} + ({uv})"
            else:
                hi = f"min({uv}, {dim})"
        if e.step is None:
            return f"{lo}:{hi}"
        return f"{lo}:{hi}:{self.emit_expr(e.step)}"

    def section_start(self, lower: ast.expr | None, dim: str, default: str) -> str:
        """A slice's 1-based start: ``default`` when omitted, else lower + 1 (a negative constant
        wraps: dim + K + 1)."""
        if lower is None:
            return default
        lv = const_int(lower)
        if lv is None:
            return f"({self.emit_expr(lower)}) + 1"
        return str(lv + 1) if lv >= 0 else f"{dim} + ({lv}) + 1"

    def promoted_element_read(self, access: str, base_name: str) -> str:
        """A scalar element READ at the width arithmetic uses: an fp8 code promoted to real(c_float)
        (the store seam demotes back); an UNSIGNED narrow int masked to [0, 2**N) after promotion
        (Fortran's signed storage reads a high value back negative); a narrow integer promoted to the
        int64 ABI integer so it never forms a mixed-kind op. Storage keeps its width."""
        fns = self.fp8_fns(self.name_dtype(base_name) or "")
        if fns is not None:
            return f"{fns.promote}({access})"
        umask = self.unsigned_read_mask(base_name)
        sel = self.int_kind_selector()
        if umask is not None:
            return f"iand(INT({access}, {sel}), {umask}_{sel})"
        if self.is_narrow_int_array(base_name):
            return f"INT({access}, {sel})"
        return access

    def operand_is_complex(self, node: ast.expr) -> bool:
        """True when node produces a COMPLEX value (so a rank-1 @ must avoid DOT_PRODUCT's implicit conjugation)."""
        arr_dt = {a.name: a.dtype for a in self.kir.arrays}
        arr_dt.update(self.kir.local_dtypes)
        return walk_complex(node, arr_dt.get) is not None

    def is_narrow_int_array(self, name: str) -> bool:
        """True when name is an integer array narrower than the int64 ABI integer -- elements promote to int64 on read."""
        for a in self.kir.arrays:
            if a.name == name:
                return self.int_tag(a.dtype) is not None and fortran_type(a.dtype) != fortran_type("int64")
        # A local slice of an UNSIGNED narrow parameter (``excl_masks = cj_excl[a:b]`` on uint16)
        # promotes on read exactly like the parameter. Unsigned only: a SIGNED narrow local is
        # cloudsc's int-as-bool spelling, and promoting it wraps a logical read in ``INT()``.
        dtype = str(self.kir.local_dtypes.get(name) or "")
        return dtype.startswith("uint") and fortran_type(dtype) != fortran_type("int64")

    def unsigned_read_mask(self, name: str) -> str | None:
        """The 2**N - 1 mask that recovers a uintN element's unsigned value from Fortran's signed-integer storage."""
        dt = self.name_dtype(name)
        bits = {"uint8": 8, "uint16": 16, "uint32": 32}.get(dt or "")
        return None if bits is None else str((1 << bits) - 1)

    def emit_sign(self, x: str) -> str:
        """numpy sign, through the contained helper -- the inline form names x five times."""
        self._used_sign = True
        return f"npb_sign({x})"

    def operand_shape(self, node: ast.expr) -> tuple[str, ...] | None:
        """Declared shape of a bare array operand -- a signature array or an allocatable local."""
        if not isinstance(node, ast.Name):
            return None
        for arr in self.kir.arrays:
            if arr.name == node.id:
                return arr.shape
        return self.kir.zeros_locals.get(node.id)

    def reduction_dim(self, node: ast.Call) -> int | None:
        """numpy ``axis`` -> Fortran ``dim`` for ``node``'s operand, or ``None`` when unmappable.

        The two count opposite ways. An array whose numpy shape is ``(d0, d1, d2)`` is DECLARED
        ``(d2, d1, d0)`` here (the declaration emitter reverses it, because Fortran is
        column-major), so numpy axis ``k`` of a rank-``n`` array is Fortran ``dim = n - k``.
        Passing numpy's number straight through reduces a different axis, which compiles and
        returns a wrong array of the right shape.
        """
        axis = literal_axis(node)
        if axis is None or not node.args:
            return None
        shape = self.operand_shape(node.args[0])
        if not shape:
            return None
        rank = len(shape)
        if axis < 0:
            axis += rank
        if not 0 <= axis < rank:
            return None
        return rank - axis

    def dim_reduction(self, attr: str, operand: str, dim: int) -> str | None:
        """The per-axis intrinsic for ``attr``, or ``None`` when Fortran has none."""
        intrinsic = DIM_REDUCTION_INTRINSICS.get(attr)
        if intrinsic is not None:
            return f"{intrinsic}({operand}, dim={dim})"
        if attr == "mean":
            return f"(SUM({operand}, dim={dim}) / SIZE({operand}, {dim}))"
        if attr == "count_nonzero":
            return f"COUNT({operand} /= 0, dim={dim})"
        return None

    def emit_call(self, node: ast.Call) -> str:
        """Emit a call as its Fortran intrinsic or helper call."""
        if isinstance(node.func, ast.Name):
            return self.emit_name_call(node)
        # np.X(args) / arr.X(args): map common numpy calls to Fortran intrinsics so
        # kernels whose lowering didn't expand the call still produce valid code.
        if isinstance(node.func, ast.Attribute):
            emitted = self.emit_attribute_call(node)
            if emitted is not None:
                return emitted
        raise NotImplementedError(f"call to {ast.unparse(node.func)} not supported")

    def emit_name_call(self, node: ast.Call) -> str:
        """A call of a bare name: an intrinsic spelled the Fortran way, a libm function through its
        bind(C) interface, or a helper / intrinsic called as-is."""
        if not isinstance(node.func, ast.Name):
            raise NotImplementedError("a name call has a bare name as its callee")
        fn = node.func.id
        if fn in TRUTH_NAMES:
            return self.as_logical_operand(node.args[0])
        if fn == "__hpcagent_bench_zeros__":
            return ""
        # min/max require Fortran-typed-uniform args: when one operand is an
        # integer literal and another is real-typed, promote the literal to
        # real. fmax/fmin (relu's np.maximum(x, 0)) must go through the same
        # promotion before renaming to MAX/MIN, else the int literal clashes.
        if fn in MINMAX_CALL_NAMES:
            return self.emit_minmax(node.args, fn in MAX_CALL_NAMES)
        # pow(a, b) -> infix (a ** b); Fortran's ** is an operator, not a function.
        if fn == "pow" and len(node.args) == 2:
            return f"({self.emit_expr(node.args[0])} ** {self.emit_expr(node.args[1])})"
        # np.sign marker -> -1/0/+1, built from MERGE (SIGN(1,x) would give +1
        # at x==0, not numpy's 0). Leading-underscore sanitiser renames the marker.
        if fn in ("__npb_sign", "x_npb_sign") and len(node.args) == 1:
            return self.emit_sign(self.emit_expr(node.args[0]))
        # round/rint: ANINT is half-away; numpy round/rint are half-to-even.
        if fn in ("round", "rint") and len(node.args) == 1:
            # Call the CONTAINED half-even helper so the argument is rendered once.
            self._used_round_even = True
            return f"npb_round_even({self.emit_expr(node.args[0])})"
        # numpy floor/ceil return a FLOAT and never overflow, unlike the integer
        # FLOOR/CEILING intrinsics; AINT truncates toward zero then adjusts by one.
        if fn in ("floor", "ceil") and len(node.args) == 1:
            x = self.as_true_div_arg(node.args[0])
            rk = self._rk
            t = f"aint({x})"
            if fn == "floor":
                return f"({t} - merge(1.0_{rk}, 0.0_{rk}, ({x}) < {t}))"
            return f"({t} + merge(1.0_{rk}, 0.0_{rk}, ({x}) > {t}))"
        # libm unary funcs Fortran lacks an intrinsic for (cbrt/exp2/log2/expm1/
        # log1p): emit a bind(C) call to the SAME libm the C backend/numpy use
        # so the result is bit-identical, not an expression approximation.
        if fn in FORTRAN_FN_EXPR_ and len(node.args) == 1:
            libm = fn if self._rk == "c_double" else fn + "f"
            self._used_libm.add((libm, self._rk))
            return f"{libm}({self.as_real_arg(node.args[0])})"
        # Integer-returning conversions (int/floor/ceil -> INT/FLOOR/CEILING)
        # default to int32 in Fortran; pin them to the int64 ABI kind.
        if fn in INT_CONV_INTRINSIC and len(node.args) == 1:
            a = self.emit_expr(node.args[0])
            return f"{INT_CONV_INTRINSIC[fn]}({a}, {self.int_kind_selector()})"
        up = FORTRAN_INTRINSICS.get(fn)
        if up is not None:
            if fn in REAL_ARG_INTRINSICS:
                args = ", ".join(self.as_real_arg(a) for a in node.args)
            else:
                args = ", ".join(self.emit_expr(a) for a in node.args)
            return f"{up}({args})"
        args = ", ".join((self.as_real_arg(a) if fn in REAL_ARG_INTRINSICS else self.emit_expr(a)) for a in node.args)
        return f"{fn}({args})"

    def emit_attribute_call(self, node: ast.Call) -> str | None:
        """``np.X(args)`` / ``arr.X(args)`` as a Fortran intrinsic or expression; None when there is
        none."""
        func = node.func
        if not isinstance(func, ast.Attribute):
            return None
        attr = func.attr
        # np.maximum/np.minimum go through the SAME lowering as the bare-name fmax/fmin form, so
        # both get the real-promotion (max(x, 0) must not mix a real and an integer).
        if attr in ("maximum", "minimum") and len(node.args) >= 2:
            return self.emit_minmax(node.args, attr == "maximum")
        args_e = [self.emit_expr(a) for a in node.args]
        if is_numpy_module(func.value) and len(node.args) == 1:
            cast = self.emit_dtype_cast(node, attr, args_e[0])
            if cast is not None:
                return cast
        if attr in WHOLE_ARRAY_REDUCTIONS:
            per_axis = self.emit_axis_reduction(node, attr, args_e)
            if per_axis is not None:
                return per_axis
        if args_e and attr in ONE_OPERAND_CALLS:
            if attr in WHOLE_ARRAY_REDUCTIONS and (len(node.args) > 1 or node.keywords):
                # The whole-array form reads the operand alone; dropping axis/where/dtype/out changes the result.
                raise NotImplementedError(f"np.{attr} with an axis or keyword the per-axis lowering did not take")
            return ONE_OPERAND_CALLS[attr].format(args_e[0])
        if len(args_e) >= 2 and attr in TWO_OPERAND_CALLS:
            return TWO_OPERAND_CALLS[attr].format(args_e[0], args_e[1])
        shaped = self.emit_shaped_call(node, attr, args_e)
        if shaped is not None:
            return shaped
        return self.emit_elementwise_call(node, attr, args_e)

    def emit_dtype_cast(self, node: ast.Call, attr: str, arg: str) -> str | None:
        """``np.<dtype>(x)``, a scalar TYPECAST: the matching Fortran conversion intrinsic with the
        dtype's KIND token, both from the registry (np.bool_ loses its trailing underscore). A numeric
        cast of a LOGICAL operand is invalid Fortran, and numpy maps True/False to 1/0, so that is a
        MERGE in the target kind -- the operand judged logical through the backend's own oracle."""
        key = attr.removesuffix("_")
        if key not in dtypes.REGISTRY and key not in dtypes.SCALAR_KINDS:
            return None
        base, unused, rest = fortran_type(key).partition("(")
        kind = rest.rstrip(")")
        intrinsic = {"integer": "INT", "real": "REAL", "complex": "CMPLX", "logical": "LOGICAL"}[base]
        if intrinsic in ("INT", "REAL") and self.is_logical_node(node.args[0]):
            one = f"1_{kind}" if intrinsic == "INT" else f"1.0_{kind}"
            zero = f"0_{kind}" if intrinsic == "INT" else f"0.0_{kind}"
            return f"merge({one}, {zero}, {arg})"
        if intrinsic == "CMPLX":
            return f"CMPLX({arg}, kind={kind})"
        return f"{intrinsic}({arg}, {kind})"

    def emit_axis_reduction(self, node: ast.Call, attr: str, args_e: list[str]) -> str | None:
        """A whole-array reduction that still carries an axis (keyword or positional, ``np.sum(A, 0)``):
        the per-axis intrinsic form, else refused -- the plain intrinsic reduces ALL of it. None when
        there is no axis."""
        axis_arg = next((k.value for k in node.keywords if k.arg == "axis"), None)
        if axis_arg is None and len(node.args) > 1:
            axis_arg = node.args[1]
        if axis_arg is None or (isinstance(axis_arg, ast.Constant) and axis_arg.value is None):
            return None
        dim = self.reduction_dim(node)
        per_axis = None if dim is None else self.dim_reduction(attr, args_e[0], dim)
        if per_axis is not None:
            return per_axis
        raise NotImplementedError(
            f"np.{attr} carries axis={ast.unparse(axis_arg)!r} but reached emit "
            f"unlowered; the Fortran intrinsic reduces the WHOLE array"
        )

    def emit_shaped_call(self, node: ast.Call, attr: str, args_e: list[str]) -> str | None:
        """The calls whose Fortran form depends on the operand's shape or spelling: transpose, flip,
        hstack, norm, reshape, and the three-operand where."""
        if attr == "transpose" and args_e:
            # ``TRANSPOSE`` is the rank-2 swap and nothing else: a call with explicit ``axes`` is
            # declined here and lowers to loops. Only a bare Name operand: a subscripted one would
            # produce nonsense.
            if len(node.args) > 1 or any(k.arg == "axes" for k in node.keywords):
                raise NotImplementedError(
                    f"np.transpose carries an explicit axes= ({ast.unparse(node)}); TRANSPOSE is the rank-2 swap only"
                )
            return f"TRANSPOSE({args_e[0]})" if isinstance(node.args[0], ast.Name) else None
        if attr == "flip" and args_e:
            # A bare Name reverses via a strided slice; on a Subscript (a per-element-lifted scalar)
            # flip is a no-op.
            a = args_e[0]
            return f"{a}(SIZE({a}):1:-1)" if isinstance(node.args[0], ast.Name) else a
        if attr == "hstack" and node.args:
            # [a, b] array constructor; operands must be conformable rank-1.
            if len(node.args) == 1 and isinstance(node.args[0], (ast.Tuple, ast.List)):
                return f"[{', '.join(self.emit_expr(e) for e in node.args[0].elts)}]"
            return f"[{', '.join(args_e)}]"
        if attr == "norm" and args_e:
            return self.emit_norm(node, args_e[0])
        if attr == "reshape" and len(node.args) == 2:
            # RESHAPE with the dims REVERSED: every array here is declared with reversed extents.
            # Reached only for the cases intrinsics.renders_natively admits (C order, explicit
            # extents, counts agree); int64 throughout, since gfortran rejects a mixed-kind array
            # constructor under -std=f2018.
            dims = reshape_dims(node)
            if dims is not None:
                rev = ", ".join(f"int({self.emit_expr(d)}, c_int64_t)" for d in reversed(dims))
                return f"RESHAPE({args_e[0]}, [{rev}])"
        if attr == "where" and len(args_e) == 3:
            return self.emit_where(node, args_e)
        return None

    def emit_norm(self, node: ast.Call, arg: str) -> str:
        """The 2-norm as ``NORM2``, which scales its operand internally (a vector whose squares overflow
        still gets an answer); an explicit ``ord`` other than 2 is declined."""
        ord_arg = next((k.value for k in node.keywords if k.arg == "ord"), None)
        if ord_arg is None and len(node.args) > 1:
            ord_arg = node.args[1]
        if ord_arg is not None and not (isinstance(ord_arg, ast.Constant) and ord_arg.value in (None, 2)):
            raise NotImplementedError(
                f"np.linalg.norm(ord={ast.unparse(ord_arg)!r}) reached emit; only the 2-norm is emitted here"
            )
        return f"NORM2({arg})"

    def emit_where(self, node: ast.Call, args_e: list[str]) -> str:
        """``np.where(cond, a, b)`` -> ``MERGE(a, b, cond)``. MERGE needs both sources to share type and
        kind, and numpy promotes a mixed int / real where to the real type, so an integer branch (an
        int literal or an explicit ``np.int<N>(...)`` cast) is real-promoted when the OTHER branch is
        not integer."""
        lit1, lit2 = const_int(node.args[1]), const_int(node.args[2])
        cast1, cast2 = int_cast_operand(node.args[1]), int_cast_operand(node.args[2])
        if (lit1 is not None or cast1 is not None) and (lit2 is not None or cast2 is not None):
            return f"MERGE({args_e[1]}, {args_e[2]}, {args_e[0]})"
        return f"MERGE({self.real_promoted(args_e[1], lit1, cast1)}, {self.real_promoted(args_e[2], lit2, cast2)}, {args_e[0]})"

    def real_promoted(self, arg_emit: str, lit: int | None, cast: ast.expr | None) -> str:
        """An intrinsic argument promoted to the real kind."""
        if lit is not None:
            return f"{lit}.0_{self._rk}"
        if cast is not None:
            return f"real({self.emit_expr(cast)}, {self._rk})"
        return arg_emit

    def emit_elementwise_call(self, node: ast.Call, attr: str, args_e: list[str]) -> str | None:
        """Unary math, abs, conj, real / imag and sign. ``aimag`` REQUIRES a complex operand, so a real
        operand's imaginary part is 0 (numpy's np.imag of a real); sign is -1/0/+1 from MERGE (Fortran
        SIGN gives +1 at 0)."""
        if attr in UNARY_MATH_ATTRS and args_e:
            return f"{attr.upper()}({args_e[0]})"
        if attr in ABS_ATTRS and args_e:
            return f"ABS({args_e[0]})"
        if attr in CONJ_ATTRS and len(args_e) == 1:
            return f"CONJG({args_e[0]})"
        if attr in REAL_IMAG_ATTRS and len(args_e) == 1:
            if attr == "real":
                return f"real({args_e[0]}, {self._rk})"
            arr_dt = {a.name: a.dtype for a in self.kir.arrays}
            arr_dt.update(self.kir.local_dtypes)
            if walk_complex(node.args[0], arr_dt.get) is not None:
                return f"aimag({args_e[0]})"
            return f"0.0_{self._rk}"
        if attr == "sign" and len(args_e) == 1:
            return self.emit_sign(args_e[0])
        return None

    INT_KIND_SUFFIX: ClassVar[dict[str, str]] = {
        "int64": "_c_int64_t",
        "int32": "_c_int32_t",
        "int16": "_c_int16_t",
        "int8": "_c_int8_t",
    }

    def int_kind_selector(self, tag: str = "int64") -> str:
        """The Fortran KIND token for INT/FLOOR/CEILING(x, KIND) and literal suffixes, derived from the suffix registry."""
        return self.INT_KIND_SUFFIX[tag].lstrip("_")

    def int_tag(self, dtype: str) -> str | None:
        """Canonical int-suffix tag for dtype, or None when dtype is not an integer."""
        # An fp8 dtype is STORED as integer(c_int8_t) but is a float format: never an int tag, so
        # arithmetic routes through the fp8 promote/demote seam.
        if dtypes.is_storage_only(dtype):
            return None
        if dtype in self.INT_KIND_SUFFIX:
            return dtype
        ft = fortran_type(dtype)
        for tag in self.INT_KIND_SUFFIX:
            if fortran_type(tag) == ft:
                return tag
        return None

    def name_int_kind(self, name: str) -> str | None:
        """The int dtype tag for a Name when it's a typed kernel array/scalar/symbol/known int local, else None."""
        # Size symbols are always the int64 ABI integer; the inference must see
        # that so a literal/cast paired with one resolves to int64, not int32.
        for s in self.kir.symbols:
            if s.name == name:
                return SYMBOL_INT_TAG
        # A range() loop induction variable is always an integer (the int64 ABI kind, like the
        # size symbols its bound is built from), so ``b[i // 2]`` takes the integer FloorDiv path.
        if name in self._loop_iter_names:
            return SYMBOL_INT_TAG
        for a in self.kir.arrays:
            if a.name == name and self.int_tag(a.dtype):
                return self.int_tag(a.dtype)
        for scalar in self.kir.scalars:
            if scalar.name == name and self.int_tag(scalar.dtype):
                return self.int_tag(scalar.dtype)
        # Implicit-local types set via the emit-time int_kinds map (bitwise-int64 propagation).
        int_kinds = self._int_kinds
        dt = int_kinds.get(name)
        if dt in self.INT_KIND_SUFFIX:
            return dt
        # Subscript(Name).dtype hints carried by the lowering pipeline.
        local_dtypes = self.kir.local_dtypes
        dt = local_dtypes.get(name)
        if dt in self.INT_KIND_SUFFIX:
            return dt
        # Fresh local arrays carry their resolved element dtype in the emit-time
        # local-dtype map -- return its int tag so it's kinded like a declared one.
        dt = self._local_elem_dtypes.get(name)
        if dt is not None:
            return self.int_tag(dt)
        return None

    def infer_int_kind(self, expr: ast.expr) -> str | None:
        """Recursively find the first typed integer Name reachable through Subscript/BinOp/UnaryOp/Call args."""
        # An explicit int(x) is a TYPECAST that RESETS the kind to the canonical ABI integer, so
        # the operand's own kind is not reported.
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "int":
            return SYMBOL_INT_TAG
        # An outer numpy integer cast (``x.astype(np.int32)`` lowers to ``np.int32(x)``) fixes the kind the same way,
        # whatever the operand reads: nest fusion substitutes such a cast for the int32 temp it used to be read from.
        if isinstance(expr, ast.Call):
            func = expr.func
            callee = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if callee in NUMPY_INT_CASTS:
                return self.int_tag(callee)
        for sub in walk_nodes(expr):
            # A NESTED int(..) cast (max(0, int(..))) resets the same way.
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "int":
                return SYMBOL_INT_TAG
            # A SCALAR element read of a narrow int array is emitted as INT(a(i), c_int64_t) by
            # emit_subscript, so its kind is the ABI integer -- NOT the array's declared width. A
            # SECTION read is not promoted, so it keeps the declared tag.
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                scalar_read = isinstance(sub.ctx, ast.Load) and not any(
                    isinstance(n, ast.Slice) for n in walk_nodes(sub.slice)
                )
                if scalar_read and self.is_narrow_int_array(sub.value.id):
                    return SYMBOL_INT_TAG
            if isinstance(sub, ast.Name):
                k = self.name_int_kind(sub.id)
                if k is not None:
                    return k
        return None

    def int_uses_(self) -> set[str]:
        """Names used in an integer context anywhere in the kernel, computed once and cached."""
        if self._int_uses_cache is None:
            self._int_uses_cache = names_used_as_int(self.kir.tree)
        return self._int_uses_cache

    def emit_bitwise_pair(self, left: ast.expr, right: ast.expr) -> tuple[str, str]:
        """Emit the two operands of a bitwise op with matched int kinds, suffixing a bare literal to match the typed side."""
        l_kind = self.infer_int_kind(left)
        r_kind = self.infer_int_kind(right)

        def emit_one(e: ast.expr, other_typed: str | None) -> str:
            base = self.emit_expr(e)
            # Add kind suffix to bare integer Constants when the OTHER side resolves to a typed kind.
            if (
                isinstance(e, ast.Constant)
                and isinstance(e.value, int)
                and not isinstance(e.value, bool)
                and other_typed
            ):
                suf = self.INT_KIND_SUFFIX.get(other_typed)
                if suf and not base.endswith(suf):
                    return f"{e.value}{suf}"
            return base

        return emit_one(left, r_kind), emit_one(right, l_kind)

    def nan_minmax(self, is_max: bool, arg_strs: list[str]) -> str:
        """Fold arg_strs into a NaN-PROPAGATING min/max (Fortran MAX/MIN NaN behaviour is processor-dependent).

        Folds through the CONTAINED helper, never inline: the inline merge form names each operand
        four times, so nesting it (relu6, hardswish) multiplies the emitted string by four per level.

        The helper is ELEMENTAL with the kernel's computation kind (``self._rk``), but an operand can
        come from a narrower array (e.g. a float32 input used in an fp64 kernel). Fortran does not
        promote actual arguments by kind the way C does, so every argument is coerced to the dummy's
        kind before the call.
        """
        self._used_nan_minmax.add(is_max)
        fn = "npb_max2" if is_max else "npb_min2"
        rk = self._rk
        args = [f"real({a}, {rk})" for a in arg_strs]
        acc = args[0]
        for nxt in args[1:]:
            acc = f"{fn}({acc}, {nxt})"
        return acc

    def emit_minmax(self, args: list[ast.expr], is_max: bool) -> str:
        """THE min/max lowering. Operands are made Fortran-type-uniform, then float operands take the
        NaN-propagating form numpy has and integer operands the plain kind-matched intrinsic."""
        all_int, arg_strs = self.minmax_arg_list(args)
        if not all_int and len(arg_strs) >= 2:
            return self.nan_minmax(is_max, arg_strs)
        return f"{'max' if is_max else 'min'}({', '.join(arg_strs)})"

    def minmax_arg_list(self, args: Sequence[ast.expr]) -> tuple[bool, list[str]]:
        """Emit args to min/max with uniform operand types, promoting integer literals to real when any operand is real."""
        int_uses = self.int_uses_()
        is_int = functools.partial(self.minmax_operand_is_int, int_uses=int_uses)
        all_int = all(is_int(a) for a in args)
        # Fortran MIN/MAX requires a uniform KIND under -std=f2018: suffix bare literals with the
        # int kind of any typed operand (mirrors emit_bitwise_pair). Operands carrying DIFFERENT
        # integer kinds are all widened to int64 instead.
        int_kind = None
        mixed_int = False
        if all_int:
            concrete = {k for k in (self.infer_int_kind(a) for a in args) if k is not None}
            if len(concrete) > 1:
                int_kind = "int64"
                mixed_int = True
            else:
                int_kind = next(iter(concrete), None)
        out = []
        for a in args:
            s = self.emit_expr(a)
            literal = (
                a.value
                if isinstance(a, ast.Constant) and isinstance(a.value, int) and not isinstance(a.value, bool)
                else None
            )
            is_int_const = literal is not None
            if not all_int and is_int_const:
                out.append(f"{literal}.0_{self._rk}")
            elif not all_int and is_int(a):
                # A mixed call is REAL-typed: wrap an integer-valued expression in REAL() to share
                # the real kind (-std=f2018).
                out.append(f"real({s}, {self._rk})")
            elif all_int and mixed_int:
                out.append(self.widened_to_int64(a, s, is_int_const))
            elif all_int and int_kind and is_int_const:
                suf = self.INT_KIND_SUFFIX.get(int_kind, "")
                out.append(f"{literal}{suf}" if suf else s)
            else:
                out.append(s)
        return all_int, out

    def widened_to_int64(self, a: ast.expr, s: str, is_int_const: bool) -> str:
        """Operand ``a`` (emitted as ``s``) at the int64 ABI kind (value-preserving; unchanged when it
        already is int64)."""
        if is_int_const and isinstance(a, ast.Constant) and isinstance(a.value, int):
            return f"{a.value}{self.INT_KIND_SUFFIX['int64']}"
        if self.infer_int_kind(a) == "int64":
            return s
        return f"INT({s}, {self.int_kind_selector('int64')})"

    def minmax_operand_is_int(self, e: ast.expr, int_uses: set[str]) -> bool:
        """Whether a min/max operand is integer-typed: an int literal, an integer name, arithmetic and
        conditionals over integers, an int-returning call, or an element of an integer array."""
        if isinstance(e, ast.Constant):
            return isinstance(e.value, int) and not isinstance(e.value, bool)
        if isinstance(e, ast.Name):
            return self.name_is_int(e.id, int_uses)
        if isinstance(e, ast.BinOp):
            # a % b / a // b are int-returning when operands are; a / b in Fortran follows the
            # operand type (int/int=int).
            return self.minmax_operand_is_int(e.left, int_uses) and self.minmax_operand_is_int(e.right, int_uses)
        if isinstance(e, ast.UnaryOp):
            return self.minmax_operand_is_int(e.operand, int_uses)
        if isinstance(e, ast.Call):
            return self.call_is_int(e, int_uses)
        if isinstance(e, ast.IfExp):
            return self.minmax_operand_is_int(e.body, int_uses) and self.minmax_operand_is_int(e.orelse, int_uses)
        if isinstance(e, ast.Subscript):
            # A[i] is integer iff the base array/var is integer-typed.
            base = e.value
            while isinstance(base, ast.Subscript):
                base = base.value
            if isinstance(base, ast.Name):
                return self.minmax_operand_is_int(base, int_uses) or self.name_int_kind(base.id) is not None
            return False
        return False

    def name_is_int(self, name: str, int_uses: set[str]) -> bool:
        """Symbols, int kernel scalars, int locals, loop iterators, integer uses, and locals typed only
        through local_dtypes / the emit-time kind maps (a hoisted IfExp temp lands there and nowhere
        else)."""
        if any(s.name == name for s in self.kir.symbols):
            return True
        scalar = next((s for s in self.kir.scalars if s.name == name), None)
        if scalar is not None:
            return scalar.dtype in ("int", "int32", "int64")
        if name in self.kir.int_locals or name in self._loop_iter_names or name in int_uses:
            return True
        return self.name_int_kind(name) is not None

    def call_is_int(self, e: ast.Call, int_uses: set[str]) -> bool:
        """int(x) / len(x) / floor / ceil / round (FLOOR / CEILING / NINT return integer in Fortran),
        and max / min / floor / ceil iff their args are; ``x.astype(np.int64)`` is integer too."""
        fn = e.func.id if isinstance(e.func, ast.Name) else (e.func.attr if isinstance(e.func, ast.Attribute) else "")
        if fn in INT_RETURNING_CALLS:
            if fn in INT_CALLS_ARGDEP:
                return all(self.minmax_operand_is_int(a, int_uses) for a in e.args)
            return True
        if fn == "astype" and e.args:
            dtype_arg = e.args[0]
            dtype_name = (
                dtype_arg.attr
                if isinstance(dtype_arg, ast.Attribute)
                else dtype_arg.id
                if isinstance(dtype_arg, ast.Name)
                else ""
            )
            return dtype_name.startswith(("int", "uint"))
        return False


def record_helper_call_shapes(emitter: "FortranBodyEmitter", helpers: list[KernelIR]) -> None:
    """Teach ``emitter`` how to CALL each helper: return kind, result slot, and dummy types.

    Non-inlinable helpers -> a subroutine call at each ``X = helper(args)`` site, X going into the
    result dummy's ABI slot. Same ``helper_abi_order`` the subroutine itself is emitted from.

    Every body that can reach a helper needs this, the HELPER bodies included: gromacs_nbnxm's
    ``_nbnxm_4x4_qstab_lj_force_arrays`` calls ``_inner_4x4``, and with these maps empty that call
    emitted as a bare name with no ``call`` -- "Unclassifiable statement".
    """
    emitter._helper_out = {fortran_safe(h.kernel_name): h.return_kind for h in helpers}
    for h in helpers:
        h_order, h_ret = helper_abi_order(h)
        # A VOID helper (writes through its array params) has no result dummy, so there is no slot
        # to record; it is called as a bare statement, never as ``X = h(...)``.
        if h_ret is not None:
            emitter._helper_ret_slot[fortran_safe(h.kernel_name)] = h_order.index(h_ret)
        # Only SCALAR dummies are coerced: an array actual must stay the bare array (a wrapped one
        # would be a temporary, so a helper writing through it would write into the temporary).
        h_sca = {sc.name: fortran_type(sc.dtype) for sc in h.scalars}
        h_sym = {sy.name for sy in h.symbols}
        emitter._helper_param_types[fortran_safe(h.kernel_name)] = [
            h_sca.get(pn, fortran_type("int64") if pn in h_sym else None) for pn in h_order
        ]


def fortran_safe(name: str) -> str:
    """Map a Python identifier to a gfortran-accepted name: strip leading underscores and prepend x_."""
    if not name:
        return name
    stripped = name.lstrip("_")
    if stripped == name:
        return name
    return "x_" + stripped


def to_fortran_shape_token(tok: str) -> str:
    """Translate a shape token from Python idioms to Fortran syntax (``arr[i]`` -> ``arr(i + 1)``).

    Every token is reparsed, not just the ones carrying a subscript or a MIN/MAX. Two reasons, both
    of them wrong answers rather than cosmetics:

    * ``//`` is FLOOR division and Fortran's ``/`` truncates toward zero. They agree only for
      operands of the same sign, and the ceiling idiom every padded extent is built from,
      ``-(-length // w)``, is exactly where they do not -- it sized max_filter's halo buffer one
      block short.
    * the textual form leaves Python's unary minus sitting straight after an operator
      (``... + -(...)``), which gfortran rejects under ``-std=f2018``.

    A token that is not a parseable Python expression raises.
    """
    if not isinstance(tok, str):
        return tok
    # A bare integer literal inside MIN/MAX is DEFAULT kind, and gfortran rejects a mixed-kind
    # MIN/MAX under -std=f2018 ("Different type kinds"). Extents reach the ABI as c_int64_t, so a
    # shape token spelling ``max(nflatlev_jg - 1, 0)`` needs its literal suffixed to match.
    try:
        tree = ast.parse(tok, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"shape token {tok!r} is not a Python expression: {error.msg}") from error
    return fortran_shape_expr(tree)


def fortran_shape_expr(n: ast.expr) -> str:
    """A parsed shape-token expression in Fortran syntax: subscripts 1-based and reversed for
    column-major, ``//`` and ``%`` as exact MODULO forms, kind-explicit MIN / MAX / int operands;
    anything else unparsed verbatim (it may leak Python syntax but keeps the user-visible form)."""
    if isinstance(n, ast.Subscript):
        base = fortran_shape_expr(n.value)
        sl = n.slice
        if isinstance(sl, ast.Tuple):
            idxs = [f"({fortran_shape_expr(e)}) + 1" for e in sl.elts]
            idxs.reverse()
            return f"{base}({', '.join(idxs)})"
        return f"{base}({fortran_shape_expr(sl)} + 1)"
    if isinstance(n, ast.BinOp):
        return fortran_shape_binop(n)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return f"(-({fortran_shape_expr(n.operand)}))"
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Constant):
        return str(n.value)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        if n.func.id in ("max", "min"):
            return f"{n.func.id}({', '.join(kinded_shape_operand(a) for a in n.args)})"
        if n.func.id == "int" and len(n.args) == 1:
            # Python's ``int(x)`` unparsed verbatim is a DEFAULT-kind Fortran ``int(x)``, mismatched
            # against the c_int64_t extents it sits beside -- kind it explicitly.
            return f"INT(({fortran_shape_expr(n.args[0])}), c_int64_t)"
    return ast.unparse(n)


def fortran_shape_binop(n: ast.BinOp) -> str:
    """``//`` as ``(a - MODULO(a, b)) / b`` -- an exact integer floor with no helper to depend on:
    the numerator is divisible by ``b``, so which way Fortran's ``/`` truncates stops mattering, and
    MODULO (not MOD) takes the sign of the divisor, as Python does. ``%`` as MODULO; + - * / as
    themselves."""
    if isinstance(n.op, ast.FloorDiv):
        a, b = kinded_shape_operand(n.left), kinded_shape_operand(n.right)
        return f"(({a}) - MODULO({a}, {b})) / ({b})"
    if isinstance(n.op, ast.Mod):
        return f"MODULO({kinded_shape_operand(n.left)}, {kinded_shape_operand(n.right)})"
    op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(n.op))
    if op is None:
        return ast.unparse(n)
    return f"({fortran_shape_expr(n.left)} {op} {fortran_shape_expr(n.right)})"


def kinded_shape_operand(node: ast.expr) -> str:
    """An operand for a kind-strict intrinsic (MIN/MAX/MODULO). A bare integer literal is DEFAULT
    kind and gfortran rejects mixing it with the c_int64_t extents under ``-std=f2018``, so literals
    carry the kind explicitly. Arithmetic over literals alone is default kind too (a helper extent
    spelled from call-site literals), so it is cast."""
    value = node
    sign = ""
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
        value, sign = value.operand, "-"
    if isinstance(value, ast.Constant) and isinstance(value.value, int) and not isinstance(value.value, bool):
        return f"({sign}{value.value}_c_int64_t)"
    if not any(isinstance(sub, ast.Name) for sub in walk_nodes(node)):
        return f"INT({fortran_shape_expr(node)}, c_int64_t)"
    return fortran_shape_expr(node)


def shape_token_uses_unknown(tok: str, allowed: set[str]) -> bool:
    """True if tok references any identifier not in allowed -- forces the array to allocatable."""
    if not isinstance(tok, str):
        return False
    for m in IDENT_RE.finditer(tok):
        ident = m.group(0)
        # Skip Fortran intrinsics that may appear in shape expressions.
        if ident in SHAPE_TOKEN_INTRINSICS:
            continue
        if ident in allowed:
            continue
        # ``ident`` is some other Name -- a local integer.
        return True
    return False


def fortran_safe_token(tok: str, case_map: dict[str, str] | None = None) -> str:
    """Rewrite embedded identifiers in a shape/expression token string so __name maps to x_name.

    ``case_map``, when given, also folds a case-insensitive collision the way :func:`case_safe_name`
    does -- a shape token can name a scalar that a helper's own case-collision rewrite retargeted.
    """
    if not isinstance(tok, str):
        return tok
    if case_map is None:
        return IDENT_RE.sub(lambda m: fortran_safe(m.group(0)), tok)
    return IDENT_RE.sub(lambda m: case_safe_name(m.group(0), case_map), tok)


def rebind_loop_tokens(tok: str, scope: list[tuple[str, str]] | None) -> str:
    """Rebind loop-iterator names in a shape token to the unique DO variable the rename pass gave
    the enclosing loop.

    Every For target is uniquified (``k`` -> ``k_l0``) so nested loops cannot share a DO variable,
    but a temp SIZED by that iterator carries the iterator in its shape TOKENS, and those live in a
    side-table no tree rewrite reaches. Left alone the token names a variable that no longer exists;
    with no ``implicit none`` gfortran types it as an undefined integer and the ALLOCATE takes a
    garbage extent. Innermost binding wins, exactly as :meth:`FortranRenameTemps.visit_Name`.
    """
    if not isinstance(tok, str) or not scope:
        return tok
    binding = dict(scope)
    return IDENT_RE.sub(lambda m: binding.get(m.group(0), m.group(0)), tok)


class HoistIfExpVisitor(ast.NodeTransformer):
    """Expression-level: replace an ``IfExp`` with a fresh temp Name, appending an ``if/else``
    that assigns it to :attr:`pre` (drained per-statement by :func:`hoist_ifexp_stmts`)."""

    __slots__ = ("counter", "pre", "temps")

    def __init__(self) -> None:
        self.pre: list[ast.stmt] = []
        self.counter = 0
        #: temp name -> its (body, orelse) branch expressions, in creation order (a NESTED temp
        #: lands before the temp that consumes it). :func:`record_ifexp_temp_dtypes` types the
        #: temps from these, so the declaration carries the join ``merge()`` needs.
        self.temps: dict[str, tuple[ast.expr, ast.expr]] = {}

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        """Lower ``a and b`` / ``a or b`` to ``b if a else False`` / ``True if a else b`` when a later operand can fail
        or has an effect (:func:`needs_short_circuit`).

        Fortran's ``.and.`` / ``.or.`` may evaluate both operands, so ``i > 0 and x(i - 1) > 1`` reads
        ``x(0)`` and a guarded helper call runs when its guard excludes it. numpy stops at the operand that
        decides the result, and the conditional expression it becomes does the same. An operand that is not
        syntactically a predicate is read for its truth (``__truth``), as the ``.and.`` emission reads it."""
        if not needs_short_circuit(node.values[1:]):
            return self.generic_visit(node)
        folded = node.values[0]
        for operand in node.values[1:]:
            truth = operand if produces_logical(operand) else ast.Call(func=name_(TRUTH), args=[operand], keywords=[])
            if isinstance(node.op, ast.And):
                folded = ast.IfExp(test=folded, body=truth, orelse=ast.Constant(value=False))
            else:
                folded = ast.IfExp(test=folded, body=ast.Constant(value=True), orelse=truth)
        return self.visit(ast.copy_location(folded, node))

    def visit_IfExp(self, node: ast.IfExp) -> ast.Name:
        """Hoist a conditional expression into a temporary assigned by an ``if``.

        Only the test is hoisted ahead of the ``if``. What a branch hoists (a nested conditional, a lowered
        ``and``) goes INSIDE that branch, so it runs only when the branch is taken."""
        node.test = self.visit(node.test)
        branches: list[tuple[list[ast.stmt], ast.expr]] = []
        for branch in (node.body, node.orelse):
            outer, self.pre = self.pre, []
            value = self.visit(branch)
            branches.append((self.pre, value))
            self.pre = outer
        (body_pre, body), (else_pre, orelse) = branches
        node.body, node.orelse = body, orelse
        name = f"__ifexp{self.counter}"
        self.counter += 1
        store, load = store_(name), name_(name)
        choose = ast.If(
            test=node.test,
            body=[*body_pre, ast.copy_location(ast.Assign(targets=[store], value=node.body), node)],
            orelse=[*else_pre, ast.copy_location(ast.Assign(targets=[copy.deepcopy(store)], value=node.orelse), node)],
        )
        self.pre.append(ast.copy_location(choose, node))
        self.temps[name] = (node.body, node.orelse)
        return ast.copy_location(load, node)


#: Pure scalar functions a later ``and`` / ``or`` operand may call without needing the guard in front of it.
PURE_SCALAR_CALLS = frozenset(
    {"abs", "fabs", "isnan", "isinf", "isfinite", "min", "max", "len", "int", "float", "bool"}
)
#: Marks an operand whose truth is read where a predicate is needed.
TRUTH = "__truth"
#: The marker as the rename pass leaves it (a leading ``__`` is not a Fortran identifier).
TRUTH_NAMES = (TRUTH, fortran_safe(TRUTH))


def needs_short_circuit(operands: Sequence[ast.expr]) -> bool:
    """Whether evaluating ``operands`` unguarded could fail or have an effect: they call anything but a pure scalar
    function, or read an array element (a shape read ``x.shape[0]`` cannot fail)."""
    for operand in operands:
        for n in ast.walk(operand):
            if isinstance(n, ast.Call) and call_base_name(n) not in PURE_SCALAR_CALLS:
                return True
            if isinstance(n, ast.Subscript) and not (isinstance(n.value, ast.Attribute) and n.value.attr == "shape"):
                return True
    return False


def call_base_name(call: ast.Call) -> str | None:
    """The bare name of the function ``call`` calls (``abs`` for ``np.abs``)."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def hoist_ifexp_stmts(stmts: Sequence[ast.stmt], hoister: HoistIfExpVisitor) -> list[ast.stmt]:
    """Lower every ``IfExp`` in ``stmts`` to an explicit ``if/else`` over a fresh temp, so only the
    TAKEN branch ever executes.

    Fortran has no ternary expression; ``merge(a, b, mask)`` is an ordinary function call, so a
    Fortran-emitted ``IfExp`` evaluated BOTH ``a`` and ``b`` before selecting one -- exactly
    backwards for the guard an IfExp is usually written for (``y = a / x if x != 0 else 0.0``
    divides by zero on the excluded branch; a guarded out-of-bounds subscript reads garbage the
    same way). C's ``?:`` already short-circuits correctly, so this runs on the FORTRAN-only tree
    copy only (see its two call sites in this module), never on the shared ``KernelIR.tree``.

    Recurses into nested blocks FIRST: an ``IfExp`` inside a loop body must be re-hoisted INSIDE
    that body (re-evaluated every iteration), not lifted out of the loop.

    A ``while``'s own TEST is a special case: it re-runs every iteration, but hoisting only PRIMES
    it once before the loop leaves every later check reading a stale temp. The primer block is
    therefore also appended (a fresh copy) to the end of the loop body, so it is recomputed just
    before the next test -- the standard "prime, then re-prime at the tail" while-condition shape,
    plus a copy before every ``continue`` that would jump PAST the tail (see
    :func:`reprime_before_continue`).
    """
    out: list[ast.stmt] = []
    for stmt in stmts:
        map_blocks(stmt, lambda block: hoist_ifexp_stmts(block, hoister))
        if isinstance(stmt, ast.While):
            stmt.test = hoister.visit(stmt.test)
            primer, hoister.pre = hoister.pre, []
            if primer:
                out.extend(primer)
                stmt.body = reprime_before_continue(stmt.body, primer) + [copy.deepcopy(s) for s in primer]
            out.append(stmt)
            continue
        for field, value in ast.iter_fields(stmt):
            if isinstance(value, ast.expr):
                set_field(stmt, field, hoister.visit(value))
            elif isinstance(value, list) and value and isinstance(value[0], ast.expr):
                set_field(stmt, field, [hoister.visit(v) for v in value])
        out.extend(hoister.pre)
        hoister.pre = []
        out.append(stmt)
    return out


def reprime_before_continue(stmts: Sequence[ast.stmt], primer: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Insert a fresh copy of a while-test primer before every ``continue`` belonging to THIS loop.

    ``continue`` emits as Fortran ``cycle``, which jumps straight back to the loop test -- past the
    re-prime :func:`hoist_ifexp_stmts` appends at the body tail. Without a copy here the next test
    reads the temp the PREVIOUS iteration left behind. A nested loop's ``continue`` belongs to that
    loop, so nested loops are not descended into.
    """
    out: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.For, ast.While)):
            out.append(stmt)
            continue
        map_blocks(stmt, lambda block: reprime_before_continue(block, primer))
        if isinstance(stmt, ast.Continue):
            out.extend(copy.deepcopy(s) for s in primer)
        out.append(stmt)
    return out


def hoist_ifexp(body: Sequence[ast.stmt]) -> tuple[list[ast.stmt], dict[str, tuple[ast.expr, ast.expr]]]:
    """Hoisted statements, plus each fresh temp's two branch expressions for :func:`record_ifexp_temp_dtypes`."""
    hoister = HoistIfExpVisitor()
    return hoist_ifexp_stmts(body, hoister), hoister.temps


def complex_tag_for(real_tag: str) -> str:
    """The registry's complex dtype whose components are ``real_tag`` -- its itemsize is exactly twice."""
    want = dtypes.itemsize(real_tag) * 2
    return next(t for t in dtypes.REGISTRY if t.startswith("complex") and dtypes.itemsize(t) == want)


def record_ifexp_temp_dtypes(
    emitter: "FortranBodyEmitter", temps: dict[str, tuple[ast.expr, ast.expr]], rename: Callable[[str], str]
) -> None:
    """Record each hoisted ``IfExp`` temp's dtype in ``emitter.kir.local_dtypes``, in place.

    ``merge(a, b, mask)`` forced both branches onto ONE Fortran type at the call site, and the
    deleted ``_emit_merge_branch`` spelled that join out per branch. An ``if/else`` over a temp
    moves the join onto the temp's DECLARATION instead -- and a Fortran assignment converts
    silently, so a wrong declaration is a silent miscompile, not a compile error: a complex branch
    assigned to a real temp drops the imaginary part, a real one assigned to an integer temp
    truncates. Same join, new home:

    * either branch COMPLEX -> complex (a real temp would truncate the imaginary part);
    * both branches INTEGER -> the numpy integer promotion of the two kinds, so an ``int32``
      literal beside an ``int64`` partner is declared ``int64`` rather than wrapping;
    * one integer beside a PROVABLY real partner -> real of the kernel float kind.

    Anything else records nothing, leaving :func:`collect_implicit_locals`' own inference (a
    logical-valued RHS, a read of a real array element, an integer subscript use) to type the temp
    -- that is what types every other implicit local. MUST run before the
    :func:`collect_implicit_locals` call whose result emits the declarations; its recorded-dtype
    lookup is the consumer. Temps are typed in creation order, so a nested temp's recorded dtype is
    already visible when the temp consuming it is typed.
    """
    real_tag = dtypes.compute_dtype(kernel_float_dtype(emitter.kir))
    local_dtypes = emitter.kir.local_dtypes
    for name, (body, orelse) in temps.items():
        if emitter.operand_is_complex(body) or emitter.operand_is_complex(orelse):
            dtype = complex_tag_for(real_tag)
        elif emitter.expr_is_integer(body) and emitter.expr_is_integer(orelse):
            typed = [k for k in (emitter.infer_int_kind(body), emitter.infer_int_kind(orelse)) if k is not None]
            # Neither side names a typed integer (literal beside literal): the ABI integer, which
            # is what a bare integer literal is everywhere else in the emitted Fortran.
            if not typed:
                dtype = SYMBOL_INT_TAG
            else:
                dtype = typed[0] if len(typed) == 1 else dtypes.promote_integers(typed[0], typed[1])
        elif (emitter.expr_is_integer(body) and emitter.expr_is_real(orelse)) or (
            emitter.expr_is_integer(orelse) and emitter.expr_is_real(body)
        ):
            dtype = real_tag
        else:
            continue
        local_dtypes[rename(name)] = dtype


def fortran_case_map(kir: KernelIR) -> dict[str, str]:
    """Case-insensitive collision map for one KernelIR (top-level kernel or a single helper).

    Fortran folds identifiers by case; Python does not, so a caller-facing ``N`` and an internal
    ``n`` -- both legitimate, distinct Python names -- land on the same dummy and gfortran rejects
    the duplicate. Descriptor names (symbols/arrays/scalars) are reserved first and keep their
    spelling: a shape token references them verbatim, and renaming one would leave the token
    naming an undeclared identifier. Any other name folding to an already-reserved (or
    already-seen local) spelling is routed to ``f_<lower>`` instead.
    """
    reserved: set[str] = set()
    reserved_ordered: list[str] = []
    for group in (kir.symbols, kir.arrays, kir.scalars):
        for d in group:
            if d.name not in reserved:
                reserved.add(d.name)
                reserved_ordered.append(d.name)
    case_map: dict[str, str] = {}
    for r in reserved_ordered:
        case_map.setdefault(r.lower(), "f_" + r.lower())
        case_map.setdefault(r.lower() + "_reserved", r)
    # ALSO scan the AST body for local-vs-local case clashes (a loop iterator i and a boolean
    # local I collapse to the same identifier). Keep the first occurrence reserved, route the rest.
    locals_by_lc: dict[str, list[str]] = {}
    for node in walk_nodes(kir.tree):
        n = None
        if isinstance(node, ast.Name):
            n = node.id
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            n = node.target.id
        if n is None or n in reserved or n.startswith("_"):
            continue
        lc = n.lower()
        if lc in case_map:
            continue
        bucket = locals_by_lc.setdefault(lc, [])
        if n not in bucket:
            bucket.append(n)
    for lc, members in locals_by_lc.items():
        if len(members) < 2:
            continue
        case_map[lc] = "f_" + lc
        case_map[lc + "_reserved"] = members[0]
    return case_map


def case_safe_name(name: str, case_map: dict[str, str]) -> str:
    """``fortran_safe`` plus the case-collision rewrite from :func:`fortran_case_map`."""
    s = fortran_safe(name)
    if s.lower() in case_map and case_map.get(s.lower() + "_reserved") != s:
        return case_map[s.lower()]
    return s


class FortranRenameTemps(ast.NodeTransformer):
    """Rewrite every leading-underscore Name/For-target to a Fortran-safe form, case-insensitive collisions to f_<name>,
    and give each For-loop iterator a unique Fortran name so nested loops do not reuse the same DO variable."""

    __slots__ = ("_loop_counter", "_loop_stack", "case_map", "marker_loop_scopes")

    def __init__(self, case_map: dict[str, str] | None = None) -> None:
        # case_map maps a lower-cased reserved name to its colliding f_-prefixed rewrite.
        self.case_map: dict[str, str] = case_map or {}
        # Stack of (original_id, unique_fortran_id) for currently active For-loop targets.
        self._loop_stack: list[tuple[str, str]] = []
        self._loop_counter = 0
        #: renamed alloc-marker target -> the loop bindings in scope AT the marker. A temp sized by
        #: an enclosing loop iterator carries that iterator in its SHAPE TOKENS, and those live in a
        #: side-table the tree rewrite never reaches, so the token has to be rebound to the same
        #: unique DO variable this pass gave the loop -- see :func:`rebind_loop_tokens`.
        self.marker_loop_scopes: dict[str, list[tuple[str, str]]] = {}

    def safe_(self, name: str) -> str:
        """The Fortran-safe spelling of ``name``, case-insensitive collisions resolved."""
        renamed = fortran_safe(name)
        # Apply case-insensitive collision rewrite AFTER the leading-underscore strip.
        renamed_ci = renamed.lower()
        if renamed_ci in self.case_map:
            mapped = self.case_map[renamed_ci]
            # Only rewrite if THIS occurrence isn't the reserved one itself.
            if renamed != self.case_map.get(renamed_ci + "_reserved", renamed):
                return mapped
        return renamed

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Respell a name, resolving a loop target to its innermost unique loop variable."""
        # Inside an active loop body, references to the loop target name resolve to the
        # innermost binding (Fortran does not allow the same DO variable in nested loops).
        #
        # A FRESH node, never an in-place rewrite: the lowering hands out ALIASED Name objects (the
        # np.linalg.solve expansion reuses one ``__sol_c`` node across all six of its loops).
        for orig, uniq in reversed(self._loop_stack):
            if node.id == orig:
                return ast.copy_location(ast.Name(id=uniq, ctx=node.ctx), node)
        return ast.copy_location(ast.Name(id=self.safe_(node.id), ctx=node.ctx), node)

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        """Respell an assignment, recording the loop scopes of an allocation marker."""
        marker = is_alloc_marker(node)
        self.generic_visit(node)
        if marker and isinstance(node.targets[0], ast.Name):
            self.marker_loop_scopes[node.targets[0].id] = [(self.safe_(o), u) for o, u in self._loop_stack]
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        """Give a for loop's variable a unique name for its body."""
        # Visit the iterable before the loop variable is in scope.
        self.visit(node.iter)
        if isinstance(node.target, ast.Name):
            base = self.safe_(node.target.id)
            # Uniqueify even simple names like 'i' because Fortran rejects nested DO
            # variables with the same identifier in the same subroutine scope.
            uniq = f"{base}_{self._loop_counter}" if base.startswith("x_") else f"{base}_l{self._loop_counter}"
            self._loop_counter += 1
            self._loop_stack.append((node.target.id, uniq))
            node.target = ast.copy_location(ast.Name(id=uniq, ctx=node.target.ctx), node.target)
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)
            self._loop_stack.pop()
        else:
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)
        return node


def emit_fortran_omp(kir: KernelIR, fn_name: str | None = None) -> str:
    """Fortran with OpenMP !$omp parallel do on each outermost independent/reduction loop; same symbol as emit_fortran."""
    parallelism.require_parallelizable(kir)
    return emit_fortran(kir, fn_name, parallel=True)


def is_uint64(dtype: str) -> bool:
    """Whether ``dtype`` is uint64."""
    try:
        return dtypes.canonical(dtype.removesuffix("_")) == "uint64"
    except KeyError:
        return False


def refuse_uint64(kir: KernelIR) -> None:
    """Fortran has no unsigned integer. A uint8/16/32 value fits a nonnegative int64 (masked on read,
    wrapped on store), but a uint64 above 2**63 - 1 fits no signed kind: integer(c_int64_t) keeps its
    bits and compares, divides and converts it as a negative number. Refuse it instead."""
    named = [*(a.dtype for a in kir.arrays), *(s.dtype for s in kir.scalars), *kir.local_dtypes.values()]
    for node in walk_nodes(kir.tree):
        if isinstance(node, ast.Attribute) and is_numpy_module(node.value):
            named.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.append(node.value)
    if any(is_uint64(dt) for dt in named if dt):
        raise NotImplementedError(f"Fortran has no unsigned integer type for uint64 in {kir.kernel_name}")
    for helper in kir.helpers:
        refuse_uint64(helper)


def refuse_unmapped_dtypes(kir: KernelIR) -> None:
    """Refuse an array or scalar whose dtype has no Fortran kind (float16, float128, complex256): there is
    no kind to declare it with, and substituting ``real(c_double)`` would change its width."""
    for desc in descs(kir.arrays, kir.scalars):
        try:
            dtypes.fortran_kind(desc.dtype)
        except KeyError:
            raise NotImplementedError(
                f"Fortran has no kind for dtype {desc.dtype!r} of {desc.name!r} in {kir.kernel_name}"
            ) from None
    for helper in kir.helpers:
        refuse_unmapped_dtypes(helper)


def propagate_index_parameters(kir: KernelIR) -> None:
    """Mark a kept helper's array parameter as an index array when a call hands it one.

    The harness gives Fortran the declared index arrays already rebased to 1, so a value read out of one is a Fortran
    subscript and takes no ``+ 1``. A helper called on such an array, or on a local that carries its values
    (qe_vloc_psi_k_acc's ``nl = nl[:ngm]`` and ``igk = igk_k[k, :]``), read its parameter as 0-based and indexed one past the
    grid. Followed through the helpers that call helpers, to a fixed point."""
    helpers = {h.kernel_name: h for h in kir.helpers}
    changed = True
    while changed:
        changed = False
        for owner in (kir, *kir.helpers):
            seeds = {a.name for a in owner.arrays if a.is_index}
            if not seeds:
                continue
            indexed = seeds | index_aliases(owner, seeds)
            for call in walk_nodes(owner.tree):
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in helpers):
                    continue
                callee = helpers[call.func.id]
                by_name = {a.name: a for a in callee.arrays}
                for pname, arg in zip(callee.abi_param_order(), call.args, strict=False):
                    param = by_name.get(pname)
                    if param is not None and not param.is_index and isinstance(arg, ast.Name) and arg.id in indexed:
                        param.is_index = True
                        changed = True


def emit_fortran(kir: KernelIR, fn_name: str | None = None, parallel: bool = False) -> str:
    """Emit a self-contained Fortran subroutine with timing wrapper."""
    refuse_uint64(kir)
    refuse_unmapped_dtypes(kir)
    propagate_index_parameters(kir)
    name = fn_name or f"{kir.kernel_name}_d_auto"
    TupleTargetSplitter().visit(kir.tree)
    # ABI parameter order (what the binding JSON, and every caller, uses). param_order() sorts
    # alphabetically, so it must be captured on the ORIGINAL names, before the Fortran identifier
    # rename below can shift a renamed param to a different sort slot and desync the positional ABI.
    abi_param_order = kir.param_order()
    # Strip leading underscores from every Name (Fortran forbids them). Also handle
    # case-insensitive collisions: Fortran folds K and k to one identifier, so a symbol K and a
    # loop iter k would clash; case_map (see fortran_case_map) routes the offender to an
    # f_-prefixed rewrite instead of dropping either name.
    case_map = fortran_case_map(kir)
    safe_with_case = functools.partial(case_safe_name, case_map=case_map)
    kir = renamed_descriptors(kir, safe_with_case)
    kir_tree = copy.deepcopy(kir.tree)
    # Fortran-only: lower every IfExp to an if/else-over-a-temp BEFORE the rename pass, so a fresh
    # ``__ifexp<N>`` temp gets the SAME leading-underscore-strip every other compiler temp gets.
    kir_tree.body, ifexp_temps = hoist_ifexp(kir_tree.body)
    # Fortran-only, and BEFORE the rename pass for the same reason: a kept helper is a contained
    # SUBROUTINE, so every call to it has to stand as its own statement (see the function's docstring).
    hcall_temps: dict[str, str] = {}
    kir_tree.body = hoist_nested_helper_calls(kir_tree.body, {h.kernel_name for h in kir.helpers}, [0], hcall_temps)
    renamer = FortranRenameTemps(case_map=case_map)
    renamer.visit(kir_tree)
    ast.fix_missing_locations(kir_tree)
    kir = renamed_side_tables(kir, kir_tree, renamer, safe_with_case)

    # Signature order = the ABI order captured on the original names, mapped through the Fortran
    # rename (positions preserved to match the binding).
    param_names: list[str] = [safe_with_case(n) for n in abi_param_order]
    decls = signature_decls(kir, param_names, safe_with_case)
    body_emitter = prepared_body_emitter(kir, parallel, ifexp_temps, hcall_temps, safe_with_case)

    # Local arrays produced by np.zeros -- declare in the prelude.
    locals_block = []
    # Fortran is case-insensitive; a tuple-unpack n = N refers to the same
    # identifier as parameter N, so skip its lowercase declaration entirely.
    param_names_ci = {p.lower() for p in param_names}
    seen_ci: set[str] = set(param_names_ci)
    for local in kir.int_locals:
        if local.lower() in seen_ci:
            continue
        seen_ci.add(local.lower())
        locals_block.append(f"    {fortran_type('int')} :: {local}")
    implicit = collect_implicit_locals(kir)
    # A name -> int-dtype-tag map for the body emitter's bitwise pair-kind matching.
    body_emitter._int_kinds = implicit_int_kinds(implicit)
    for local, ftype in implicit:
        if local.lower() in seen_ci:
            continue
        seen_ci.add(local.lower())
        locals_block.append(f"    {ftype} :: {local}")
    allocatable_locals = LocalArrayDecls(kir, body_emitter, seen_ci, param_names_ci).declare(locals_block)

    # Now that every side-table is set, emit the body: the np.zeros/slice-copy
    # markers can emit allocate(<local>(...)) for loop-iter-sized locals in scope.
    body: str = body_emitter.emit_block(kir.tree.body, indent="    ")

    # Loop iter var declarations (Fortran needs explicit declaration), at the
    # int64 ABI width (same as the size symbols) so they don't clash under -std=f2018.
    iter_vars = loop_target_names(kir.tree)
    iter_decls = [f"    {fortran_type('int')} :: " + ", ".join(sorted(iter_vars))] if iter_vars else []

    # ALLOCATE / DEALLOCATE around the body for any allocatable locals.
    if allocatable_locals:
        alloc_lines = [f"    allocate({n}({', '.join(s)}))" for n, s, unused_type in allocatable_locals]
        dealloc_lines = [f"    deallocate({n})" for n, unused_shape, unused_type in allocatable_locals]
        body = "\n".join(alloc_lines) + "\n" + body + "\n" + "\n".join(dealloc_lines)

    # Helpers are emitted BEFORE the interface block and the contained-helper gates below, because
    # each one runs its own emitter and records what IT used into this one (clamp_row's helper is
    # the only user of npb_max2).
    helpers_src = "".join(emit_fortran_helper(h, parent=body_emitter, siblings=kir.helpers) for h in kir.helpers)
    iface = "\n".join(
        t for t in (libm_interface(body_emitter._used_libm), fftw_interface(body_emitter._used_fftw)) if t
    )
    return format_subroutine(
        name=name,
        params=param_names,
        decls=decls,
        iter_decls=iter_decls,
        locals_block=locals_block,
        body=body,
        interface_block=iface,
        use_ieee=body_emitter._used_ieee,
        contained=contained_procedures(kir, body_emitter, helpers_src),
    )


def renamed_descriptors(kir: KernelIR, safe_with_case: Callable[[str], str]) -> KernelIR:
    """``kir`` with every parameter / symbol / array / scalar descriptor, and the shape tokens of
    arrays and zeros / reassigned locals, put through the same underscore-strip + case-collision
    rewrite the AST-Name rename applies to the body (a symbol NP and a scratch scalar np must not
    both appear in the signature).

    Identifiers INSIDE a shape token get the rewrite too: a token is emitted verbatim, so a name
    the case map moved would otherwise keep naming whatever won the fold (a window ``w`` that lost
    to the width symbol ``W`` would size every extent built from it by the image width)."""

    def rename_shapes(shape: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            IDENT_RE.sub(lambda m: safe_with_case(m.group(0)), tok) if isinstance(tok, str) else tok for tok in shape
        )

    return dataclasses.replace(
        kir,
        symbols=[dataclasses.replace(s, name=safe_with_case(s.name)) for s in kir.symbols],
        arrays=[dataclasses.replace(a, name=safe_with_case(a.name), shape=rename_shapes(a.shape)) for a in kir.arrays],
        scalars=[dataclasses.replace(s, name=safe_with_case(s.name)) for s in kir.scalars],
        input_args=[safe_with_case(n) for n in kir.input_args],
        zeros_locals={safe_with_case(n): rename_shapes(sh) for n, sh in kir.zeros_locals.items()},
        reassign_shapes={
            safe_with_case(n): [rename_shapes(sh) for sh in shapes] for n, shapes in kir.reassign_shapes.items()
        },
    )


def renamed_side_tables(
    kir: KernelIR, kir_tree: ast.FunctionDef, renamer: "FortranRenameTemps", safe: Callable[[str], str]
) -> KernelIR:
    """``kir`` with the renamed tree and Fortran-safe copies of its typed side-tables. Harvested
    zeros / shape locals hold token strings, so embedded ``__name`` references are renamed through
    fortran_safe_token (and rebound to the marker's loop scope); ``int_locals`` holds NAMES, which
    feed both the integer declaration block and the body emitter's int-ness lookup."""
    return dataclasses.replace(
        kir,
        tree=kir_tree,
        zeros_locals={
            safe(k): tuple(
                fortran_safe_token(rebind_loop_tokens(tok, renamer.marker_loop_scopes.get(safe(k)))) for tok in v
            )
            if v
            else v
            for k, v in kir.zeros_locals.items()
        },
        zeros_fills={safe(k): v for k, v in kir.zeros_fills.items()},
        reassign_shapes={
            safe(k): [tuple(fortran_safe_token(t) for t in shape) for shape in v]
            for k, v in kir.reassign_shapes.items()
        },
        local_dtypes={safe(k): v for k, v in kir.local_dtypes.items()},
        int_locals=[safe(n) for n in kir.int_locals],
    )


def signature_decls(kir: KernelIR, param_names: list[str], safe_with_case: Callable[[str], str]) -> list[str]:
    """The dummy-argument declarations. Integer parameters used in array bounds must be declared BEFORE
    the arrays, so the block is reordered (not the param list): pinned constants, symbols, integer
    scalars, arrays, real scalars. A symbol the body writes has its intent(in) relaxed (see
    symbol_decl)."""
    sym_by_name = {s.name: s for s in kir.symbols}
    arr_by_name = {a.name: a for a in kir.arrays}
    sca_by_name = {s.name: s for s in kir.scalars}
    assigned_names: set = set()
    for n in walk_nodes(kir.tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigned_names.add(t.id)
        elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            assigned_names.add(n.target.id)
    sym_decls: list[str] = []
    sca_int_decls: list[str] = []
    arr_decls: list[str] = []
    sca_real_decls: list[str] = []
    for arg in param_names:
        if arg in sym_by_name:
            sym_decls.append(symbol_decl(arg, assigned=arg in assigned_names))
        elif arg in sca_by_name:
            sca = sca_by_name[arg]
            d = scalar_decl(arg, sca.dtype, sca.is_output, assigned=arg in assigned_names)
            (sca_int_decls if dtypes.is_integer(sca.dtype) else sca_real_decls).append(d)
        elif arg in arr_by_name:
            arr_decls.append(array_decl(arr_by_name[arg]))
    return pinned_const_decls(kir, safe_with_case) + sym_decls + sca_int_decls + arr_decls + sca_real_decls


def implicit_int_kinds(implicit: list[tuple[str, str]]) -> dict[str, str]:
    """``{name: "int64" | "int32"}`` of the integer implicit locals, for the body emitter's bitwise
    pair-kind matching."""
    kinds: dict[str, str] = {}
    for nm, ft in implicit:
        if ft == "integer(c_int64_t)":
            kinds[nm] = "int64"
        elif ft.startswith("integer(c_int32"):
            kinds[nm] = "int32"
    return kinds


def prepared_body_emitter(
    kir: KernelIR,
    parallel: bool,
    ifexp_temps: dict[str, tuple[ast.expr, ast.expr]],
    hcall_temps: dict[str, str],
    safe: Callable[[str], str],
) -> "FortranBodyEmitter":
    """The body emitter with the side-tables emission reads: the implicit-local int kinds (for
    kind-matched bitwise literal suffixes), the hoisted IfExp temps' dtypes (typed AFTER those kinds,
    so a branch naming an implicit integer local reads as integer), each hoisted helper-call temp
    typed from the HELPER's own return kind, the logical locals (so ``arr[mask]`` becomes ``PACK``),
    and the integer parameter arrays whose 0/1-flag use is wrapped with ``/= 0`` (by what Fortran
    EMITS: fp8 is stored as integer(c_int8_t) though its dtype is a float)."""
    body_emitter = FortranBodyEmitter(kir)
    body_emitter.parallel = parallel
    record_helper_call_shapes(body_emitter, kir.helpers)
    body_emitter._int_kinds = implicit_int_kinds(collect_implicit_locals(kir))
    record_ifexp_temp_dtypes(body_emitter, ifexp_temps, safe)
    helper_by_name = {h.kernel_name: h for h in kir.helpers}
    for temp, helper in hcall_temps.items():
        body_emitter.kir.local_dtypes[safe(temp)] = "int64" if helper_returns_int(helper_by_name[helper]) else "float64"
    body_emitter._logical_array_locals = logical_locals_(kir)
    body_emitter._int_array_names = {a.name for a in kir.arrays if fortran_type(a.dtype).startswith("integer")}
    return body_emitter


class LocalArrayDecls:
    """The declarations of the body emitter's local arrays: a fixed-bound declaration where every
    bound is a symbol or an integer dummy argument, else an allocatable -- allocated at the function
    top, or at its ``__hpcagent_bench_zeros__`` marker when a bound names a loop iterator or a scalar
    the body computes (undefined at the function top)."""

    __slots__ = (
        "allowed_bound_names",
        "body_emitter",
        "computed_scalars",
        "inferred_local_dtypes",
        "kir",
        "loop_iter_names",
        "param_names_ci",
        "seen_ci",
    )

    def __init__(
        self, kir: KernelIR, body_emitter: "FortranBodyEmitter", seen_ci: set[str], param_names_ci: set[str]
    ) -> None:
        self.kir = kir
        self.body_emitter = body_emitter
        self.seen_ci = seen_ci
        self.param_names_ci = param_names_ci
        self.allowed_bound_names = {s.name for s in kir.symbols} | {
            s.name for s in kir.scalars if s.dtype in ("int", "int32", "int64")
        }
        self.inferred_local_dtypes = copied_element_dtypes(kir)
        self.loop_iter_names = loop_target_names(kir.tree)
        array_local_names = set(body_emitter.local_arrays.keys())
        self.computed_scalars = {
            node.targets[0].id
            for node in walk_nodes(kir.tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id not in array_local_names
            and node.targets[0].id not in self.loop_iter_names
        }

    def declare(self, locals_block: list[str]) -> list[tuple[str, list[str], str]]:
        """Append each local array's declaration to ``locals_block``, hand the body emitter its
        marker-site allocations and resolved element dtypes, and return the function-top
        allocatables."""
        kir, body_emitter = self.kir, self.body_emitter
        logical_array_locals = body_emitter._logical_array_locals
        seen_ci, param_names_ci = self.seen_ci, self.param_names_ci
        allocatable_locals: list[tuple[str, list[str], str]] = []
        inline_alloc_locals: dict[str, tuple[list[str], str]] = {}
        # RESOLVED element dtype of each local array, for expr_is_real / name_int_kind.
        local_elem_dtypes: dict[str, str] = {}
        for local, shape in body_emitter.local_arrays.items():
            if local.lower() in seen_ci:
                # A param-array re-harvested into local_arrays is the same entity, so
                # skipping its declaration is correct. But a lowercase clash with an
                # already-declared SCALAR/other-case array is a genuine conflict
                # (Fortran is case-insensitive) -- fail loudly rather than miscompile.
                if local.lower() not in param_names_ci:
                    raise NotImplementedError(
                        f"local array {local!r} clashes case-insensitively with an "
                        "already-declared name; rename it (Fortran is case-insensitive)"
                    )
                continue
            seen_ci.add(local.lower())
            # REVERSED shape for col-major/row-major interop -- see array_decl.
            rev_shape = [to_fortran_shape_token(s) for s in reversed(shape)] if shape else ["1"]
            local_dtypes = kir.local_dtypes
            # A float temp with no recorded dtype defaults to the KERNEL's float
            # precision, not a hard-coded float64, so fp32-mode locals don't mix kinds.
            default_float = kernel_float_dtype(kir)
            dt = local_dtypes.get(local, self.inferred_local_dtypes.get(local, default_float))
            # Bool-typed locals declare as logical(c_bool) -- the 1-byte C-ABI logical,
            # matching C's 1-byte _Bool (a bare logical is the 4-byte default kind).
            if dt in ("bool", "bool_") or local in logical_array_locals:
                ftype = fortran_type("bool")
                local_elem_dtypes[local] = local_elem_dtypes[fortran_safe(local)] = "bool"
            else:
                ftype = fortran_type(dt)
                local_elem_dtypes[local] = local_elem_dtypes[fortran_safe(local)] = dt
            # If any shape token references a Name that is not a symbol or dummy int
            # arg, the declaration-time bound is illegal -- fall back to allocatable.
            needs_alloc = any(shape_token_uses_unknown(tok, self.allowed_bound_names) for tok in rev_shape)
            if needs_alloc:
                colons = ", ".join(":" for unused in rev_shape)
                locals_block.append(f"    {ftype}, allocatable :: {local}({colons})")
                if mentions_word(rev_shape, self.loop_iter_names) or mentions_ident(rev_shape, self.computed_scalars):
                    inline_alloc_locals[local] = (rev_shape, ftype)
                else:
                    allocatable_locals.append((local, rev_shape, ftype))
            else:
                dims = ", ".join(rev_shape)
                locals_block.append(f"    {ftype} :: {local}({dims})")
        body_emitter.inline_alloc_locals = inline_alloc_locals
        body_emitter._local_elem_dtypes = local_elem_dtypes
        return allocatable_locals


def copied_element_dtypes(kir: KernelIR) -> dict[str, str]:
    """``X[i] = Y[j]`` with ``Y`` a typed parameter array: ``X`` inherits ``Y``'s element dtype."""
    array_dtype_map = {a.name: a.dtype for a in kir.arrays}
    inferred: dict[str, str] = {}
    for node in walk_nodes(kir.tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
        ):
            src = node.value.value.id
            tgt = node.targets[0].value.id
            if src in array_dtype_map and tgt not in inferred:
                inferred[tgt] = array_dtype_map[src]
    return inferred


def libm_interface(used_libm: set[tuple[str, str]]) -> str:
    """bind(C) interfaces for the libm functions Fortran lacks, so ``cbrt(x)`` etc. resolve to the C
    library, bit-identical to numpy."""
    if not used_libm:
        return ""
    lines = ["    interface"]
    for libm, rk in sorted(used_libm):
        lines.append(f'        pure real({rk}) function {libm}(x) bind(C, name="{libm}")')
        lines.append(f"            import :: {rk}")
        lines.append(f"            real({rk}), value :: x")
        lines.append(f"        end function {libm}")
    lines.append("    end interface")
    return "\n".join(lines)


def fftw_interface(used_fftw: set[str]) -> str:
    """bind(C) interfaces for FFTW3's plan / execute / destroy, one trio per precision the body used
    (Fortran has no ``#include``)."""
    if not used_fftw:
        return ""
    ck = {"c_double": "c_double_complex", "c_float": "c_float_complex"}
    lines = ["    interface"]
    for rk in sorted(used_fftw):
        prefix = "fftw" if rk == "c_double" else "fftwf"
        cplx = ck[rk]
        lines += [
            (
                f"        function {prefix}_plan_dft_1d(n, in, out, sign, flags) "
                f'bind(C, name="{prefix}_plan_dft_1d") result(plan)'
            ),
            f"            import :: c_int, c_ptr, {cplx}",
            "            integer(c_int), value :: n",
            f"            complex({cplx}), dimension(*) :: in",
            f"            complex({cplx}), dimension(*) :: out",
            "            integer(c_int), value :: sign",
            "            integer(c_int), value :: flags",
            "            type(c_ptr) :: plan",
            f"        end function {prefix}_plan_dft_1d",
            f'        subroutine {prefix}_execute(plan) bind(C, name="{prefix}_execute")',
            "            import :: c_ptr",
            "            type(c_ptr), value :: plan",
            f"        end subroutine {prefix}_execute",
            f'        subroutine {prefix}_destroy_plan(plan) bind(C, name="{prefix}_destroy_plan")',
            "            import :: c_ptr",
            "            type(c_ptr), value :: plan",
            f"        end subroutine {prefix}_destroy_plan",
        ]
    lines.append("    end interface")
    return "\n".join(lines)


def contained_procedures(kir: KernelIR, body_emitter: "FortranBodyEmitter", helpers_src: str) -> str:
    """The CONTAINS section: fp8 helpers, the kept kernel helpers, each numpy-semantics helper the
    body used (round half-to-even, NaN-propagating min / max, sign, floor division), its strided gemms and sorts."""
    contained = fp8_contained(kir) + helpers_src
    if body_emitter._used_round_even:
        contained += round_even_helper(body_emitter._rk)
    for is_max in sorted(body_emitter._used_nan_minmax):
        contained += nan_minmax_helper(body_emitter._rk, is_max)
    if body_emitter._used_sign:
        contained += sign_helper(body_emitter._rk)
    for ik in sorted(body_emitter._used_floordiv_int):
        contained += floordiv_int_helper(ik)
    if body_emitter._used_floordiv_real:
        contained += floordiv_real_helper(double_kind())
    for ftype in sorted(body_emitter._used_gemm):
        contained += gemm_helper(ftype)
    return contained + sort_helpers(body_emitter._used_sort)


def collect_implicit_locals(kir: KernelIR) -> list[tuple[str, str]]:
    """Return (name, fortran_type) for scalar locals needing a decl; subscript/range uses promote to integer."""
    typing_ = LocalTyping(kir)
    declared: set[str] = set()
    declared.update(kir.input_args)
    declared.update(kir.int_locals)
    declared.update(kir.zeros_locals.keys())
    # Loop iter vars are declared separately (see emit_fortran).
    declared.update(loop_target_names(kir.tree))
    seen: set[str] = set(declared)
    out: list[tuple[str, str]] = []
    for node in walk_nodes(kir.tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id not in seen:
                    out.append((tgt.id, typing_.classify(tgt.id)))
                    seen.add(tgt.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id not in seen:
            out.append((node.target.id, typing_.classify(node.target.id)))
            seen.add(node.target.id)
    return out


#: Python operators Fortran spells as integer intrinsics (IAND / IOR / IEOR / ISHFT).
BITWISE_BINOPS = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)


def add_bitwise_operands(rhs: ast.expr, int_uses: set[str], logical_names: Collection[str]) -> None:
    """Add every Name reachable through bitwise BinOps / Invert in ``rhs`` to ``int_uses`` (IAND /
    IOR / IEOR / ISHFT / NOT take INTEGER), descending through arithmetic, comparisons (``(flags &
    X) != 0``) and and/or; a logical operand (:func:`produces_logical` over ``logical_names``) is a
    numpy mask combine and is skipped."""
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, BITWISE_BINOPS):
        for sub in (rhs.left, rhs.right):
            if produces_logical(sub, logical_names):
                continue
            int_uses.update(n.id for n in walk_nodes(sub) if isinstance(n, ast.Name))
            add_bitwise_operands(sub, int_uses, logical_names)
    elif isinstance(rhs, ast.UnaryOp) and isinstance(rhs.op, ast.Invert):
        if not produces_logical(rhs.operand, logical_names):  # ``~mask`` stays logical
            int_uses.update(n.id for n in walk_nodes(rhs.operand) if isinstance(n, ast.Name))
            add_bitwise_operands(rhs.operand, int_uses, logical_names)
    elif isinstance(rhs, ast.BinOp):
        add_bitwise_operands(rhs.left, int_uses, logical_names)
        add_bitwise_operands(rhs.right, int_uses, logical_names)
    elif isinstance(rhs, ast.UnaryOp):
        add_bitwise_operands(rhs.operand, int_uses, logical_names)
    elif isinstance(rhs, ast.Compare):
        add_bitwise_operands(rhs.left, int_uses, logical_names)
        for c in rhs.comparators:
            add_bitwise_operands(c, int_uses, logical_names)
    elif isinstance(rhs, ast.BoolOp):
        for v in rhs.values:
            add_bitwise_operands(v, int_uses, logical_names)


class LocalTyping:
    """The facts :func:`collect_implicit_locals` types an undeclared scalar local from: the dtypes the
    lowering recorded, the logical / integer / int64 / real-assigned roles its uses imply, and
    whether every assignment to it is integer-valued."""

    __slots__ = (
        "complex_names",
        "complex_t",
        "float_assigned",
        "int64_kind",
        "int64_uses",
        "int_uses",
        "int_valued",
        "logical_uses",
        "real_t",
        "recorded_ftype",
        "recorded_int64_local",
        "recorded_real_local",
    )

    def __init__(self, kir: KernelIR) -> None:
        # Float locals follow the kernel's precision (real(c_float) at fp32), as the C emitter's do.
        self.real_t = fortran_type(dtypes.accumulator_dtype(kernel_float_dtype(kir)))
        ck = {"float32": "c_float_complex", "float16": "c_float_complex"}.get(
            kernel_float_dtype(kir), "c_double_complex"
        )
        self.complex_t = f"complex({ck})"
        self.int64_kind = fortran_type("int64")
        self.complex_names: set[str] = set()
        self.recorded_ftype: dict[str, str] = {}
        self.recorded_int64_local: set[str] = set()
        self.recorded_real_local: set[str] = set()
        self.record_local_dtypes(kir.local_dtypes)
        self.int_uses = names_used_as_int(kir.tree)
        self.int_valued = integer_valued_locals(kir)
        # The body emitter's own logical set (is_logical_node), so a local is never declared
        # integer while its uses emit it as a LOGICAL.
        self.logical_uses = logical_locals_(kir)
        self.collect_bitwise_int_uses(kir.tree)
        self.int64_uses = self.propagate_int64(kir, self.int64_sources(kir), self.logical_uses)
        self.float_assigned = self.real_element_assigned(kir)

    def record_local_dtypes(self, local_dtypes: dict[str, str]) -> None:
        """The lowering-recorded dtypes: the authoritative name -> Fortran-type map (integer / logical
        keep their exact registry kind for -std=f2018 kind matching), the complex locals, and the
        int64 / real locals that seed the propagations below -- each under both the raw and the
        fortran-safe name."""
        for k_, v_ in local_dtypes.items():
            if not isinstance(v_, str):
                continue
            safe_ = fortran_safe(k_)
            if v_.startswith("complex"):
                self.complex_names.add(k_)
                self.complex_names.add(safe_)
            if v_ not in dtypes.REGISTRY:
                continue
            ft_ = fortran_type(v_)
            if ft_.startswith("complex"):
                rt = self.complex_t
            elif ft_.startswith("real"):
                rt = self.real_t
                self.recorded_real_local.add(k_)
            else:
                rt = ft_
                if ft_ == self.int64_kind:
                    self.recorded_int64_local.add(k_)
            self.recorded_ftype[k_] = rt
            self.recorded_ftype[safe_] = rt

    def collect_bitwise_int_uses(self, tree: ast.AST) -> None:
        """A top-level bitwise RHS makes its target integer (unless it is a logical mask combine), and
        every bitwise operand is integer."""
        for node in walk_nodes(tree):
            if not isinstance(node, (ast.Assign, ast.AugAssign)):
                continue
            rhs = node.value
            tgt = (
                node.targets[0]
                if isinstance(node, ast.Assign) and len(node.targets) == 1
                else node.target
                if isinstance(node, ast.AugAssign)
                else None
            )
            top_bitwise = (isinstance(rhs, ast.BinOp) and isinstance(rhs.op, BITWISE_BINOPS)) or (
                isinstance(rhs, ast.UnaryOp) and isinstance(rhs.op, ast.Invert)
            )
            if top_bitwise and not produces_logical(rhs, self.logical_uses) and isinstance(tgt, ast.Name):
                self.int_uses.add(tgt.id)
            add_bitwise_operands(rhs, self.int_uses, self.logical_uses)

    def int64_sources(self, kir: KernelIR) -> set[str]:
        """Every name whose Fortran kind IS int64: size symbols, int64 arrays / scalars / locals, an
        integer ``x = np.<dtype>(...)`` cast (also an int use), and the for-loop iterators (the int64
        ABI integer)."""
        names: set[str] = {s.name for s in kir.symbols}
        names |= {a.name for a in kir.arrays if fortran_type(a.dtype) == self.int64_kind}
        names |= {s.name for s in kir.scalars if fortran_type(s.dtype) == self.int64_kind}
        names |= self.recorded_int64_local
        for node in walk_nodes(kir.tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and is_numpy_module(node.value.func.value)
            ):
                key = node.value.func.attr
                key = key.removesuffix("_")
                if (key in dtypes.REGISTRY or key in dtypes.SCALAR_KINDS) and fortran_type(key).startswith("integer"):
                    self.int_uses.add(node.targets[0].id)
                    if fortran_type(key) == self.int64_kind:
                        names.add(node.targets[0].id)
        for node in walk_nodes(kir.tree):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        return names

    @staticmethod
    def propagate_int64(kir: KernelIR, sources: set[str], logical_names: Collection[str]) -> set[str]:
        """Fixed point: a Name sharing a bitwise BinOp (not a mask combine) or a bitwise intrinsic call
        with an int64 Name, or assigned from an expression reading one, is int64 too."""
        int64_uses = set(sources)
        changed = True
        while changed:
            changed = False
            for node in walk_nodes(kir.tree):
                names: list[str] = []
                if (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, BITWISE_BINOPS)
                    and not produces_logical(node, logical_names)
                ) or (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in BITWISE_INT_CALL_NAMES
                ):
                    names = [n.id for n in walk_nodes(node) if isinstance(n, ast.Name)]
                if any(n in int64_uses for n in names):
                    for n in names:
                        if n not in int64_uses:
                            int64_uses.add(n)
                            changed = True
                if isinstance(node, (ast.Assign, ast.AugAssign)):
                    rhs_names = [n.id for n in walk_nodes(node.value) if isinstance(n, ast.Name)]
                    if any(n in int64_uses for n in rhs_names):
                        tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
                        for tgt in tgts:
                            if isinstance(tgt, ast.Name) and tgt.id not in int64_uses:
                                int64_uses.add(tgt.id)
                                changed = True
        return int64_uses

    def real_element_assigned(self, kir: KernelIR) -> set[str]:
        """Scalars assigned from a REAL array element: REAL even when they also flow into an
        integer-truncating expression (assignment-from-real wins, as in the C backend)."""
        real_array_names = {a.name for a in kir.arrays if fortran_type(a.dtype).startswith("real")}
        real_array_names |= self.recorded_real_local
        return {
            node.targets[0].id
            for node in walk_nodes(kir.tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in real_array_names
        }

    def classify(self, name: str) -> str:
        """A local's Fortran type, strongest evidence first: the recorded dtype (still widened to int64
        by a bitwise / kind source); a boolean RHS -> logical; a real-element read -> real; a
        subscript / range / bitwise use -> int64 (abi_contract.md's default); provably integer-VALUED
        (the rule the C backend types untagged locals with, so a padded allocation extent is never a
        REAL bound gfortran rejects) -> int64; complex; else real."""
        rec = self.recorded_ftype.get(name)
        if rec is not None:
            if rec.startswith("integer") and name in self.int64_uses:
                return self.int64_kind
            return rec
        if name in self.logical_uses:
            return fortran_type("bool")  # logical(c_bool): 1-byte, matches C _Bool
        if name in self.float_assigned and name not in self.complex_names:
            return self.real_t
        if name in self.int_uses or name in self.int_valued:
            return self.int64_kind
        if name in self.complex_names:
            return self.complex_t
        return self.real_t


#: Dummy that carries a scalar-returning helper's result back (Fortran has no by-value return here).
HELPER_RET = "hret_"


def helper_abi_order(hkir: KernelIR) -> tuple[list[str], str | None]:
    """A helper's ABI parameter order plus its result dummy, on the ORIGINAL (pre-rename) names.

    Both the emitted subroutine and every call site to it read this, so the two cannot drift.
    Sorting must happen before :func:`rename_helper_to_fortran_safe`: ``__hret_0`` and its
    renamed ``x_hret_0`` land in different sort slots, and the call site was ordered by the
    frontend on the original names.
    """
    if hkir.return_kind == "scalar":
        return hkir.param_order(extra_ref=HELPER_RET), HELPER_RET
    # abi_param_order: a helper carrying a parameter the descriptor lists do not cover keeps
    # declaration order rather than losing it -- same rule the C emitter and the call site apply.
    return hkir.abi_param_order(), hkir.return_kind


def coerce_to_fortran_type(expr: str, ftype: str | None, actual_types: dict[str, str] | None = None) -> str:
    """Wrap a call argument in the KIND its helper dummy is declared with.

    Fortran matches dummy and actual by kind, not just by class, and the body emitter promotes
    integer reads to ``c_int64_t`` on its own -- so an ``integer(c_int32_t)`` dummy fed a promoted
    subscript is rejected outright (``Type mismatch in argument 'b1'``). The helper's declaration
    is the authority, so the argument is converted to it here rather than the dummy widened.

    An actual already DECLARED with the dummy's own kind is passed bare. The conversion is for a
    MISMATCH -- a LOGICAL(4) comparison into a ``logical(c_bool)`` dummy, a promoted subscript into
    an ``integer(c_int32_t)`` one -- and wrapping a matching argument only buries the call under
    ``REAL(thr, c_double)``. ``actual_types`` is what the CALLER declares, so the identity case is
    recognised rather than guessed at.
    """
    if ftype is None:
        return expr
    if actual_types is not None and actual_types.get(expr) == ftype:
        return expr
    if ftype.startswith("integer(") and ftype.endswith(")"):
        return f"INT({expr}, {ftype[len('integer(') : -1]})"
    if ftype.startswith("real(") and ftype.endswith(")"):
        return f"REAL({expr}, {ftype[len('real(') : -1]})"
    if ftype.startswith("logical(") and ftype.endswith(")"):
        # A comparison yields default LOGICAL(4); an interoperable dummy is logical(c_bool),
        # LOGICAL(1). Fortran matches kinds here too -- "passed LOGICAL(4) to LOGICAL(1)".
        return f"LOGICAL({expr}, {ftype[len('logical(') : -1]})"
    return expr


class HoistHelperCallVisitor(ast.NodeTransformer):
    """Replace a kept-helper call with a fresh temp, recording the call as a preceding statement."""

    __slots__ = ("counter", "helper_names", "pre_stmts", "temps")

    def __init__(self, helper_names: set[str], counter: list[int]) -> None:
        self.helper_names = helper_names
        self.counter = counter
        self.pre_stmts: list[ast.stmt] = []
        #: fresh temp name -> the helper whose result it holds.
        self.temps: dict[str, str] = {}

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Hoist a kept-helper call into a temporary."""
        # Children first, so a helper call nested in another helper's arguments is hoisted ahead
        # of the outer one and the two temps are assigned in evaluation order.
        self.generic_visit(node)
        if not (isinstance(node.func, ast.Name) and node.func.id in self.helper_names):
            return node
        self.counter[0] += 1
        temp = f"__fhoist{self.counter[0]}"
        self.temps[temp] = node.func.id
        self.pre_stmts.append(ast.Assign(targets=[store_(temp)], value=node))
        return name_(temp)


def hoist_nested_helper_calls(
    stmts: Sequence[ast.stmt], helper_names: set[str], counter: list[int], temps: dict[str, str]
) -> list[ast.stmt]:
    """Lift every kept-helper call out of the expression it sits in, into its own assignment.

    A kept helper is emitted as a CONTAINED SUBROUTINE returning through an out-param, because an
    array-returning helper has no by-value form. Fortran only calls that as a STATEMENT, so a call
    left nested inside a larger expression would have to be a function reference and gfortran
    rejects the pair with ``FUNCTION attribute conflicts with SUBROUTINE attribute``. Hoisting it
    to ``__fhoist<N> = h(...)`` puts it back on the one shape ``emit_assign`` rewrites to
    ``call h(__fhoist<N>, ...)``. C is unaffected -- it emits helpers as ordinary functions that
    return by value -- so this runs on the FORTRAN-only tree copy, like :func:`hoist_ifexp`.

    Recurses into nested blocks FIRST: a call inside a loop body must be re-evaluated every
    iteration, so its assignment belongs INSIDE that body, not lifted out of the loop.
    """
    out: list[ast.stmt] = []
    for stmt in stmts:
        map_blocks(stmt, lambda block: hoist_nested_helper_calls(block, helper_names, counter, temps), ALL_BLOCK_FIELDS)
        # A while TEST re-runs every iteration; priming a temp once before the loop would leave
        # every later check reading a stale value, so refuse rather than silently loop forever.
        if isinstance(stmt, ast.While):
            for node in walk_nodes(stmt.test):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in helper_names:
                    raise NotImplementedError(f"helper {node.func.id!r} is called in a while condition")
        # These two shapes are already the statement call emit_assign/_emit_expr_stmt rewrite;
        # only their ARGUMENTS may still hold a nested call.
        whole_stmt_call = None
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.value, ast.Call)) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
        ):
            whole_stmt_call = stmt.value
        hoister = HoistHelperCallVisitor(helper_names, counter)
        if (
            whole_stmt_call is not None
            and isinstance(whole_stmt_call.func, ast.Name)
            and whole_stmt_call.func.id in helper_names
        ):
            whole_stmt_call.args = [hoister.visit(a) for a in whole_stmt_call.args]
        else:
            # Only this statement's OWN expressions: a generic_visit would lift calls out of the
            # nested blocks handled above, out of their loop variable's scope.
            for field, value in ast.iter_fields(stmt):
                if isinstance(value, ast.expr):
                    set_field(stmt, field, hoister.visit(value))
                elif isinstance(value, list) and value and all(isinstance(v, ast.expr) for v in value):
                    set_field(stmt, field, [hoister.visit(v) for v in value])
        out.extend(hoister.pre_stmts)
        temps.update(hoister.temps)
        out.append(stmt)
    return out


def rename_helper_to_fortran_safe(hkir: KernelIR, siblings: list[KernelIR]) -> tuple[KernelIR, dict[str, str]]:
    """Fortran-safe rename of a captured helper KIR, mirroring the kernel-level rename so body and decl names match.
    A call to a sibling helper nested in an expression is lifted into its own statement first, as in the kernel.

    Returns the renamed KIR alongside its case_map: a helper's ABI order and result name are read
    from the ORIGINAL (pre-rename) KIR by :func:`helper_abi_order`, so :func:`emit_fortran_helper`
    needs the same map to fold them the identical way the body and decls below were folded.
    """
    case_map = fortran_case_map(hkir)
    htree = copy.deepcopy(hkir.tree)
    # The kernel tree's steps, in its order: tuple targets split, IfExp->if/else hoist (see
    # hoist_ifexp_stmts), nested helper calls lifted, then the rename.
    TupleTargetSplitter().visit(htree)
    htree.body, ifexp_temps = hoist_ifexp(htree.body)
    hcall_temps: dict[str, str] = {}
    htree.body = hoist_nested_helper_calls(htree.body, {h.kernel_name for h in siblings}, [0], hcall_temps)
    renamer = FortranRenameTemps(case_map=case_map)
    renamer.visit(htree)
    ast.fix_missing_locations(htree)

    def safe(n: str) -> str:
        return case_safe_name(n, case_map)

    r_arrays = [
        dataclasses.replace(a, name=safe(a.name), shape=tuple(fortran_safe_token(t, case_map) for t in a.shape))
        for a in hkir.arrays
    ]
    r_scalars = [dataclasses.replace(s, name=safe(s.name)) for s in hkir.scalars]
    r_symbols = [dataclasses.replace(s, name=safe(s.name)) for s in hkir.symbols]
    r_return = safe(hkir.return_kind) if hkir.return_kind not in (None, "scalar") else hkir.return_kind
    # The harvested side-tables are typed KernelIR fields; rename their keys and
    # embedded __name shape tokens the same way and carry them on the replace.
    renamed = dataclasses.replace(
        hkir,
        tree=htree,
        arrays=r_arrays,
        scalars=r_scalars,
        symbols=r_symbols,
        input_args=[safe(p) for p in hkir.input_args],
        return_kind=r_return,
        # A temp sized by an enclosing loop's iterator names the renamed DO variable (rebind_loop_tokens).
        zeros_locals={
            safe(k): tuple(
                rebind_loop_tokens(fortran_safe_token(t, case_map), renamer.marker_loop_scopes.get(safe(k))) for t in v
            )
            if v
            else v
            for k, v in hkir.zeros_locals.items()
        },
        zeros_fills={safe(k): v for k, v in hkir.zeros_fills.items()},
        reassign_shapes={
            safe(k): [tuple(fortran_safe_token(t, case_map) for t in sh) for sh in v]
            for k, v in hkir.reassign_shapes.items()
        },
        local_dtypes={safe(k): v for k, v in hkir.local_dtypes.items()},
    )
    # Same branch-type join as the kernel tree, on the helper's own (fresh) local_dtypes dict --
    # emit_fortran_helper calls collect_implicit_locals on this KernelIR to declare its locals.
    record_ifexp_temp_dtypes(FortranBodyEmitter(renamed), ifexp_temps, safe)
    helper_by_name = {h.kernel_name: h for h in siblings}
    for temp, callee in hcall_temps.items():
        renamed.local_dtypes[safe(temp)] = "int64" if helper_returns_int(helper_by_name[callee]) else "float64"
    return renamed, case_map


def emit_fortran_helper(
    hkir: KernelIR, parent: Optional["FortranBodyEmitter"] = None, siblings: list[KernelIR] | None = None
) -> str:
    """Emit a non-inlinable helper as a CONTAINED subroutine whose return value comes back through an out-param.

    ``parent`` is the host's body emitter; the helper's own emitter merges what it used into it so the
    host emits the shared contained procedures and libm interface the helper body calls.

    ``siblings`` is every helper contained in the same host, this one included -- a helper is free to
    call another, and its body emitter needs their call shapes to spell that as a ``call``.
    """
    abi_order, ret_orig = helper_abi_order(hkir)
    hkir, case_map = rename_helper_to_fortran_safe(hkir, siblings or [])
    name = fortran_safe(hkir.kernel_name)
    # One order for definition and call; only the SPELLING is Fortran-specific. abi_order/ret_orig
    # are read on the PRE-rename KIR (see helper_abi_order's docstring), so they fold through the
    # same case_map the body and decls above were folded with -- a caller symbol N and a
    # helper-local n differ only by case, and Fortran folds the two dummies to one identifier.
    ret_name = case_safe_name(ret_orig, case_map) if ret_orig is not None else None
    param_names = [case_safe_name(p, case_map) for p in abi_order]
    ret_decl = None
    if hkir.return_kind == "scalar":
        # A real result follows the KERNEL's float precision, exactly as collect_implicit_locals
        # types the caller's hoisted temp.
        ret_dtype = "int64" if helper_returns_int(hkir) else dtypes.accumulator_dtype(kernel_float_dtype(hkir))
        # inout, not out: ``acc = log_plus(acc, x)`` passes ``acc`` as the result AND as a value
        # argument, and gfortran clobbers an intent(out) actual before it evaluates the value copy
        # (ctc_loss read garbage at -O1/-O2, right at -O0).
        ret_decl = f"{fortran_type(ret_dtype)}, intent(inout) :: {ret_name}"
    decls = helper_dummy_decls(hkir)
    if ret_decl:
        decls.append(ret_decl)
    # Same oracle the body emitter routes operands with: a mask built through an if-expression
    # temp is logical only through a copy ``local_dtypes`` does not record.
    helper_logicals = logical_locals_(hkir)
    local_arr_decls, helper_inline_alloc, helper_elem_dtypes = helper_local_array_decls(hkir, helper_logicals)
    implicit = collect_implicit_locals(hkir)
    local_decls = local_arr_decls + [f"{ft} :: {nm}" for nm, ft in implicit]
    iter_vars = loop_target_names(hkir.tree)
    iter_decls = [f"{fortran_type('int')} :: " + ", ".join(sorted(iter_vars))] if iter_vars else []
    be = FortranBodyEmitter(hkir)
    # A helper may call its SIBLINGS (they are all contained in the same host), so its body needs the
    # same call shapes the kernel body has.
    record_helper_call_shapes(be, siblings or [])
    be.return_mode = ret_name
    be.inline_alloc_locals = helper_inline_alloc
    be._logical_array_locals = helper_logicals
    be._local_elem_dtypes = helper_elem_dtypes
    # The same name -> int-kind map the top-level kernel builds. Without it a helper's implicit
    # integer local is untyped here, so ``(h + 2 * padding - 1) // stride`` took the REAL floor-div
    # path: a real-valued bound assigned to an integer, which is a deleted feature as a DO end
    # expression and a silent truncation everywhere else.
    be._int_kinds = implicit_int_kinds(implicit)
    body = be.emit_block(hkir.tree.body, indent="            ")
    if parent is not None:
        merge_used_procedures(parent, be)
    decl_lines = "\n".join(f"        {d}" for d in decls + iter_decls + local_decls)
    # A contained helper has its own specification part: a body that emits a non-finite
    # constant imports ieee_arithmetic itself.
    ieee_use = "        use, intrinsic :: ieee_arithmetic\n" if be._used_ieee else ""
    return (
        f"    subroutine {name}({', '.join(param_names)})\n"
        f"        use, intrinsic :: iso_c_binding\n"
        f"{ieee_use}"
        f"{decl_lines}\n{body}\n"
        f"    end subroutine {name}\n"
    )


def helper_dummy_decls(hkir: KernelIR) -> list[str]:
    """A contained helper's dummy-argument declarations: symbols and int scalars before the arrays
    that use them as bounds, then real scalars. A name the helper body reassigns has its intent(in)
    relaxed (the top-level kernel's rule), read off the already-safe-renamed helper tree."""
    sym_by = {s.name: s for s in hkir.symbols}
    arr_by = {a.name: a for a in hkir.arrays}
    sca_by = {s.name: s for s in hkir.scalars}
    hassigned: set = set()
    for n in walk_nodes(hkir.tree):
        if isinstance(n, ast.Assign):
            hassigned.update(t.id for t in n.targets if isinstance(t, ast.Name))
        elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            hassigned.add(n.target.id)
    sym_decls: list[str] = []
    sca_int_decls: list[str] = []
    arr_decls: list[str] = []
    sca_real_decls: list[str] = []
    for orig in hkir.input_args:
        safe = fortran_safe(orig)
        if orig in sym_by:
            sym_decls.append(symbol_decl(safe, assigned=safe in hassigned))
        elif orig in sca_by:
            sca = sca_by[orig]
            d = scalar_decl(safe, sca.dtype, sca.is_output, assigned=safe in hassigned)
            (sca_int_decls if dtypes.is_integer(sca.dtype) else sca_real_decls).append(d)
        elif orig in arr_by:
            a = arr_by[orig]
            arr_decls.append(
                array_decl(ArrayDesc(name=fortran_safe(orig), dtype=a.dtype, shape=a.shape, is_output=a.is_output))
            )
    return sym_decls + sca_int_decls + arr_decls + sca_real_decls


def helper_local_array_decls(
    hkir: KernelIR, helper_logicals: set[str]
) -> tuple[list[str], dict[str, tuple[list[str], str]], dict[str, str]]:
    """``(declarations, marker-site allocatables, element dtypes)`` of the local arrays harvested inside
    a contained helper, which has no enclosing scope to inherit them from (reversed shapes, as in
    array_decl). A bound naming a scalar the helper COMPUTES (Fortran evaluates an automatic array's
    bounds on entry, before the body runs) makes the array allocatable at its marker site. The element
    dtypes are what the body emitter's logical-ness oracle reads, so a comparison stored into a
    ``logical(c_bool)`` mask is known to be one."""
    rk = {"float32": "c_float", "float16": "c_float"}.get(dtypes.compute_dtype(kernel_float_dtype(hkir)), "c_double")
    default_real = f"real({rk})"
    param_set = set(hkir.input_args)
    allowed_bound_names = {sym.name for sym in hkir.symbols} | {
        sca.name for sca in hkir.scalars if sca.dtype in ("int", "int32", "int64")
    }
    local_arr_decls: list[str] = []
    inline_alloc: dict[str, tuple[list[str], str]] = {}
    elem_dtypes: dict[str, str] = {}
    for lname, lshape in hkir.zeros_locals.items():
        if lname in param_set:
            continue
        rev = [to_fortran_shape_token(s) for s in reversed(lshape)] if lshape else ["1"]
        dt = "bool" if lname in helper_logicals else hkir.local_dtypes.get(lname)
        if dt:
            elem_dtypes[lname] = dt
        ftype = fortran_type(dt) if dt else default_real
        if any(shape_token_uses_unknown(tok, allowed_bound_names) for tok in rev):
            colons = ", ".join(":" for unused in rev)
            local_arr_decls.append(f"{ftype}, allocatable :: {lname}({colons})")
            inline_alloc[lname] = (rev, ftype)
        else:
            local_arr_decls.append(f"{ftype} :: {lname}({', '.join(rev)})")
    return local_arr_decls, inline_alloc, elem_dtypes


def merge_used_procedures(parent: "FortranBodyEmitter", be: "FortranBodyEmitter") -> None:
    """The shared procedures a helper body needs are emitted ONCE, by the host, and reached by host
    association -- so what the helper's emitter recorded reaches the host's gates. ``_used_ieee`` is
    deliberately absent: a helper imports ieee_arithmetic into its own specification part."""
    parent._used_libm |= be._used_libm
    parent._used_fftw |= be._used_fftw
    parent._used_nan_minmax |= be._used_nan_minmax
    parent._used_floordiv_int |= be._used_floordiv_int
    parent._used_round_even |= be._used_round_even
    parent._used_sign |= be._used_sign
    parent._used_floordiv_real |= be._used_floordiv_real
    parent._used_gemm |= be._used_gemm
    parent._used_sort |= be._used_sort


#: Physical-line budget for emitted Fortran. gfortran free-form rejects any
#: CODE line past column 132 under ``-Werror=line-truncation``; we wrap well
#: before that so the trailing `` &`` continuation marker also fits.
MAX_LINE_COLS = 120
#: Highest column at which a break (the space before `` &``) may land, leaving
#: room for the appended `` &`` within :data:`MAX_LINE_COLS`.
WRAP_COL = 118


def wrap_fortran_line(line: str) -> str:
    """Continue one physical Fortran free-form CODE line so no piece exceeds MAX_LINE_COLS columns."""
    if len(line) <= MAX_LINE_COLS:
        return line
    stripped = line.lstrip()
    if not stripped or stripped.startswith("!"):
        return line
    indent = line[: len(line) - len(stripped)]
    cont_indent = indent + "&"
    out: list[str] = []
    rest = line
    while len(rest) > MAX_LINE_COLS:
        # Last space at/before the wrap column, past the indent so a break never
        # lands inside the leading whitespace.
        hi = min(WRAP_COL, len(rest) - 1)
        brk = rest.rfind(" ", len(indent) + 1, hi + 1)
        if brk <= len(indent):
            # No breakable space within budget -- emit the over-long token whole.
            break
        out.append(rest[:brk] + " &")
        rest = cont_indent + rest[brk + 1 :]
    out.append(rest)
    return "\n".join(out)


def wrap_fortran_text(text: str) -> str:
    """Apply wrap_fortran_line to every physical line of text so no emitted CODE line exceeds the column budget."""
    return "\n".join(wrap_fortran_line(ln) for ln in text.split("\n"))


def format_subroutine(
    name: str,
    params: list[str],
    decls: list[str],
    iter_decls: list[str],
    locals_block: list[str],
    body: str,
    interface_block: str = "",
    use_ieee: bool = False,
    contained: str = "",
) -> str:
    """The text of the Fortran subroutine with its declarations, body and contained helpers."""
    param_list = ", ".join(params)
    decl_block = "\n".join(f"    {d}" for d in decls)
    iter_block = "\n".join(iter_decls)
    locals_block_text = "\n".join(locals_block)
    iface = (interface_block + "\n") if interface_block else ""
    ieee_use = "    use, intrinsic :: ieee_arithmetic\n" if use_ieee else ""
    # Non-inlinable helpers are CONTAINED procedures (no bind(C) needed -- called only from Fortran).
    contains_block = f"contains\n{contained}" if contained else ""
    # The bind(C) label is a character constant, not an identifier, so it is NOT subject to
    # Fortran's 63-character name cap -- the exported symbol keeps the full canonical name (which
    # the binding JSON and every caller resolve by) while the internal name is shortened to fit.
    # Kernel names run past 63 on their own: conv_transposed_2d_asymmetric_..._padded_fp64 is 65.
    fort_name = name if len(name) <= FORTRAN_NAME_LIMIT else f"{name[:54]}_{name[-8:]}"
    text = f"""\
subroutine {fort_name}({param_list}) bind(C, name="{name}")
    use, intrinsic :: iso_c_binding
{ieee_use}{iface}{decl_block}
{iter_block}
{locals_block_text}
{body}
{contains_block}
end subroutine {fort_name}
"""
    # Wrap any over-long physical line so gfortran's 132-column limit is never
    # hit -- purely physical formatting, no semantic change.
    return wrap_fortran_text(text)
