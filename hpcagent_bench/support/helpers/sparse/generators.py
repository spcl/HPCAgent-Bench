# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sparse-matrix generators for sparse-kernel initializers.

Scenarios: ``uniform``, ``banded`` and ``diagonal``, drawn from the draw's counter ``rng`` as canonical scipy CSR.
Patterns are drawn directly in row-major order in O(nnz) with no sort/dedup (approximate requested count);
the harness binds the count symbol to stored entries and converts layouts on demand."""

import math
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from hpcagent_bench.paths import repo_root
from hpcagent_bench.support.counter_generator import CounterGenerator

__all__ = [
    "DEFAULT_SCENARIO",
    "DEFAULT_SEED",
    "DENSE_FRACTION",
    "DOMINANCE_FACTOR",
    "OFF_DIAGONAL_FRACTION",
    "RESCALE_SPREAD",
    "ROW_MARGIN_MIN",
    "ROW_MARGIN_SIGMAS",
    "SCENARIOS",
    "SEED_BOUND",
    "SUITESPARSE_MIRRORS",
    "SUITESPARSE_TIMEOUT_S",
    "VALUE_SPAN",
    "SuiteSparseUnavailable",
    "band_capacity",
    "banded_pattern",
    "cache_dir",
    "canonical",
    "default_bandwidth",
    "fetch_suitesparse",
    "make_banded",
    "make_diag_dominant",
    "make_diagonal",
    "make_stencil_3d",
    "make_suitesparse",
    "make_suitesparse_csr",
    "make_uniform",
    "max_nnz_per_row",
    "mirror_positions",
    "mirrored",
    "random_values",
    "rect_matrix",
    "rescale_diagonally",
    "revalue_rect",
    "revalue_system",
    "reweight_edges",
    "row_of_entry",
    "shape_of",
    "square_system",
    "uniform_pattern",
    "with_values",
]

#: The physical scenarios a sparse matrix is drawn from (``init.scenarios`` of every sparse kernel).
SCENARIOS: tuple[str, ...] = ("uniform", "banded", "diagonal")

#: The scenario of the canonical draw (a direct call without a perturbation).
DEFAULT_SCENARIO = SCENARIOS[0]

#: Fraction of the requested nonzeros the ``diagonal`` scenario scatters off the diagonal.
OFF_DIAGONAL_FRACTION = 0.1

#: Range of the random values ``uniform`` / ``banded`` entries take: ``[-VALUE_SPAN/2, VALUE_SPAN/2)``.
VALUE_SPAN = 10.0

#: Upper bound of the int seed a scenario generator derives from the draw's ``rng``.
SEED_BOUND = 2**31 - 1

#: Seed of a generator when the caller gives none.
DEFAULT_SEED: int = 42

#: Fill fraction above which :func:`uniform_pattern` tests every grid position (memory ``target / fraction``); below
#: it, each row's columns are geometric gaps.
DENSE_FRACTION: float = 0.05
#: Standard deviations of a row's entry count drawn beyond its mean, so a row's gaps reach its end.
ROW_MARGIN_SIGMAS: float = 6.0
#: Extra gaps every row draws, for rows expecting very few entries.
ROW_MARGIN_MIN: int = 6

#: How far a system's diagonal is shifted past its largest absolute row sum (strict dominance).
DOMINANCE_FACTOR = 1.01

#: Mirror roots tried in order; TAMU answers 403 since 2026-10-14, UF serves identical archives.
SUITESPARSE_MIRRORS = (
    "https://suitesparse-collection-website.herokuapp.com/MM",
    "https://www.cise.ufl.edu/research/sparse/MM",
)

#: Client name sent to the mirrors: the first one answers 403 to Python's default name.
SUITESPARSE_HEADERS = {"User-Agent": "hpcagent-bench"}

#: Socket timeout (s) on SuiteSparse fetch so a no-egress runner fails instead of hanging the sweep.
SUITESPARSE_TIMEOUT_S = int(os.environ.get("HPCAGENT_BENCH_SUITESPARSE_TIMEOUT_SECONDS", "120"))


class SuiteSparseUnavailable(RuntimeError):
    """The matrix is not cached and could not be downloaded (distinguishes no-network skips from corrupt archives)."""


def cache_dir() -> Path:
    """Cache directory for downloaded matrices."""
    override = os.environ.get("HPCAGENT_BENCH_CACHE_DIR")
    d = Path(override) if override else repo_root() / ".hpcagent_bench_cache"
    (d / "suitesparse").mkdir(parents=True, exist_ok=True)
    return d


def random_values(rng: CounterGenerator, count: int, dtype: npt.DTypeLike = np.float64) -> np.ndarray:
    """``count`` entry values, uniform in ``[-VALUE_SPAN/2, VALUE_SPAN/2)``."""
    return (rng.random(count, dtype=dtype) * VALUE_SPAN - VALUE_SPAN / 2).astype(dtype)


def mirrored(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, shape: tuple[int, int]) -> sp.coo_matrix:
    """``(rows, cols, vals)`` plus its transpose: a symmetric pattern with symmetric values."""
    return sp.coo_matrix(
        (np.concatenate([vals, vals]), (np.concatenate([rows, cols]), np.concatenate([cols, rows]))), shape=shape
    )


def make_uniform(
    n: int, nnz: int, dtype: npt.DTypeLike = np.float64, symmetric: bool = False, seed: int = DEFAULT_SEED
) -> sp.coo_matrix:
    """About nnz uniformly random entries on an n x n grid (a symmetric one mirrors its strictly lower half)."""
    rng = CounterGenerator(seed)
    rows, cols = uniform_pattern(rng, n, n, nnz)
    vals = random_values(rng, rows.size, dtype)
    if symmetric:
        return lower_mirrored(rows, cols, vals, (n, n))
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n))


def band_capacity(rows: int, cols: int, bandwidth: int) -> int:
    """How many positions of a ``rows x cols`` grid satisfy ``|i - j| <= bandwidth``."""
    r = np.arange(rows, dtype=np.int64)
    return int(np.maximum(0, np.minimum(cols, r + bandwidth + 1) - np.maximum(0, r - bandwidth)).sum())


def uniform_pattern(rng: CounterGenerator, rows: int, cols: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    """About ``target`` distinct row-major positions of a ``rows x cols`` grid, each kept with probability
    ``target / (rows * cols)``; dense fill tests all positions, sparse draws geometric column gaps in O(nnz)."""
    grid = rows * cols
    fraction = min(1.0, target / max(grid, 1))
    if fraction <= 0.0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if fraction >= DENSE_FRACTION:
        flat = np.flatnonzero(rng.random(grid) < fraction)
        return flat // cols, flat % cols
    expected = fraction * cols
    per_row = math.ceil(expected + ROW_MARGIN_SIGMAS * math.sqrt(expected) + ROW_MARGIN_MIN)
    gaps = 1 + np.floor(np.log1p(-rng.random((rows, per_row))) / math.log1p(-fraction)).astype(np.int64)
    position = np.cumsum(gaps, axis=1) - 1
    row, slot = np.nonzero(position < cols)
    return row.astype(np.int64), position[row, slot]


def banded_pattern(
    rng: CounterGenerator, rows: int, cols: int, target: int, bandwidth: int
) -> tuple[np.ndarray, np.ndarray]:
    """About ``target`` distinct row-major positions with ``|i - j| <= bandwidth``; refuses an overfull target."""
    capacity = band_capacity(rows, cols, bandwidth)
    if target > capacity:
        raise ValueError(f"a band of half-width {bandwidth} on {rows} x {cols} cannot hold {target} entries")
    width = 2 * bandwidth + 1
    row, offset = np.nonzero(rng.random((rows, width)) < target / max(capacity, 1))
    col = row + offset - bandwidth
    on_grid = (col >= 0) & (col < cols)
    return row[on_grid].astype(np.int64), col[on_grid].astype(np.int64)


def lower_mirrored(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, shape: tuple[int, int]) -> sp.coo_matrix:
    """Strictly lower entries plus transposes: symmetric without duplicates or diagonal."""
    lower = rows > cols
    return mirrored(rows[lower], cols[lower], vals[lower], shape)


def default_bandwidth(rows: int, nnz: int) -> int:
    """Band half-width holding about ``nnz`` entries at half fill: ``ceil(nnz / rows)``."""
    return max(1, -(-int(nnz) // max(1, int(rows))))


def make_banded(
    n: int,
    nnz: int,
    dtype: npt.DTypeLike = np.float64,
    bandwidth: int | None = None,
    symmetric: bool = False,
    seed: int = DEFAULT_SEED,
) -> sp.coo_matrix:
    """Uniform entries restricted to |i - j| <= bandwidth (default: :func:`default_bandwidth`)."""
    rng = CounterGenerator(seed)
    if bandwidth is None:
        bandwidth = default_bandwidth(n, nnz)
    rows, cols = banded_pattern(rng, n, n, nnz, bandwidth)
    vals = random_values(rng, rows.size, dtype)
    if symmetric:
        return lower_mirrored(rows, cols, vals, (n, n))
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n))


def make_diagonal(
    n: int,
    nnz: int,
    dtype: npt.DTypeLike = np.float64,
    off_diagonal_fraction: float = OFF_DIAGONAL_FRACTION,
    symmetric: bool = False,
    seed: int = DEFAULT_SEED,
) -> sp.coo_matrix:
    """Diagonally-dominant matrix: full diagonal plus a few off-diagonal entries
    (``off_diagonal_fraction * nnz`` of them) scattered uniformly."""
    rng = CounterGenerator(seed)
    diag_vals = (rng.random(n, dtype=dtype) * VALUE_SPAN + n).astype(dtype)
    diag_rows = np.arange(n)
    off_n = max(0, int(off_diagonal_fraction * nnz))
    off = make_uniform(n, off_n, dtype=dtype, symmetric=symmetric, seed=seed + 1)
    rows = np.concatenate([diag_rows, off.row])
    cols = np.concatenate([diag_rows, off.col])
    vals = np.concatenate([diag_vals, off.data])
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n))


def square_system(
    scenario: str, n: int, nnz: int, dtype: npt.DTypeLike, rng: CounterGenerator, symmetric: bool = False
) -> sp.csr_matrix:
    """Diagonally dominant ``n x n`` system of about ``nnz`` entries in ``scenario``: canonical CSR."""
    seed = int(rng.integers(SEED_BOUND))
    builders = {
        "uniform": lambda: make_uniform(n, nnz, dtype=dtype, symmetric=symmetric, seed=seed),
        "banded": lambda: make_banded(n, nnz, dtype=dtype, symmetric=symmetric, seed=seed),
        "diagonal": lambda: make_diagonal(n, nnz, dtype=dtype, symmetric=symmetric, seed=seed),
    }
    if scenario not in builders:
        raise ValueError(f"unknown sparse scenario {scenario!r}; expected one of {list(SCENARIOS)}")
    return make_diag_dominant(builders[scenario](), dtype=dtype)


def rect_matrix(
    scenario: str, rows: int, cols: int, nnz: int, dtype: npt.DTypeLike, rng: CounterGenerator
) -> sp.csr_matrix:
    """A ``rows x cols`` operand of about ``nnz`` entries in ``scenario``: canonical CSR."""
    if scenario == "uniform":
        r, c = uniform_pattern(rng, rows, cols, nnz)
        m = sp.coo_matrix((random_values(rng, r.size, dtype), (r, c)), shape=(rows, cols))
    elif scenario == "banded":
        r, c = banded_pattern(rng, rows, cols, nnz, default_bandwidth(min(rows, cols), nnz))
        m = sp.coo_matrix((random_values(rng, r.size, dtype), (r, c)), shape=(rows, cols))
    elif scenario == "diagonal":
        diag_len = min(rows, cols)
        diag_vals = (rng.random(diag_len, dtype=dtype) * VALUE_SPAN + 1).astype(dtype)
        off_n = max(0, int(OFF_DIAGONAL_FRACTION * nnz))
        off_rows, off_cols = uniform_pattern(rng, rows, cols, off_n)
        off_vals = random_values(rng, off_rows.size, dtype)
        diag = np.arange(diag_len)
        m = sp.coo_matrix(
            (
                np.concatenate([diag_vals, off_vals]),
                (np.concatenate([diag, off_rows]), np.concatenate([diag, off_cols])),
            ),
            shape=(rows, cols),
        )
    else:
        raise ValueError(f"unknown sparse scenario {scenario!r}; expected one of {list(SCENARIOS)}")
    return canonical(m)


def with_values(m: sp.csr_matrix, values: np.ndarray) -> sp.csr_matrix:
    """``m``'s ``indptr``/``indices`` pattern holding ``values``."""
    out = sp.csr_matrix(m.shape, dtype=values.dtype)
    out.indptr, out.indices, out.data = m.indptr, m.indices, values
    return out


def shape_of(m: sp.csr_matrix) -> tuple[int, int]:
    """``m``'s ``(rows, cols)`` (scipy types ``shape`` as optional)."""
    shape = m.shape
    if shape is None:
        raise ValueError("sparse matrix has no shape")
    return shape


def max_nnz_per_row(indptr: npt.ArrayLike) -> int:
    """Longest CSR row from ``indptr`` (1 when empty): compiled per-row SpMV reduction width."""
    row_len = np.diff(indptr)
    return max(int(row_len.max()) if row_len.size else 1, 1)


def row_of_entry(m: sp.csr_matrix) -> np.ndarray:
    """The row of every stored entry of ``m``, in storage order."""
    return np.repeat(np.arange(shape_of(m)[0], dtype=np.int64), np.diff(m.indptr))


def mirror_positions(m: sp.csr_matrix) -> np.ndarray:
    """Position of ``(j, i)`` for each entry of canonical symmetric ``m``."""
    numbered = with_values(m, np.arange(m.nnz, dtype=np.float64))
    mirrored = sp.csr_matrix(numbered.T)
    mirrored.sort_indices()
    if mirrored.nnz != m.nnz or not np.array_equal(mirrored.indices, m.indices):
        raise ValueError("a symmetric redraw needs a symmetric pattern")
    return np.rint(mirrored.data).astype(np.int64)


def revalue_rect(m: sp.csr_matrix, rng: CounterGenerator) -> sp.csr_matrix:
    """``m``'s pattern with fresh values from ``rng``."""
    return with_values(m, random_values(rng, m.nnz, m.dtype))


def revalue_system(m: sp.csr_matrix, rng: CounterGenerator, symmetric: bool = False) -> sp.csr_matrix:
    """``m``'s pattern with fresh values (symmetric when asked), shifted strictly diagonally dominant."""
    values = random_values(rng, m.nnz, m.dtype)
    if symmetric:
        values = (values + values[mirror_positions(m)]) / 2
    rows = row_of_entry(m)
    row_sums = np.bincount(rows, weights=np.abs(values), minlength=shape_of(m)[0])
    values[rows == m.indices] += DOMINANCE_FACTOR * row_sums.max()
    return with_values(m, values.astype(m.dtype, copy=False))


#: Range of diagonal scale factors around 1.
RESCALE_SPREAD = 0.1


def rescale_diagonally(m: sp.csr_matrix, rng: CounterGenerator, symmetric: bool = False) -> sp.csr_matrix:
    """``D1 m D2`` with diagonal scales in ``1 +- RESCALE_SPREAD`` (``D2 = D1`` if symmetric): keeps pattern,
    signs, triangularity, definiteness and symmetric-strength ratios; condition moves at most ``((1+s)/(1-s))^2``."""
    rows, cols = shape_of(m)
    left = 1.0 + RESCALE_SPREAD * (2.0 * rng.random(rows) - 1.0)
    right = left if symmetric else 1.0 + RESCALE_SPREAD * (2.0 * rng.random(cols) - 1.0)
    values = m.data * left[row_of_entry(m)] * right[m.indices]
    return with_values(m, values.astype(m.dtype, copy=False))


def reweight_edges(m: sp.csr_matrix, rng: CounterGenerator) -> sp.csr_matrix:
    """Scale symmetric off-diagonal pairs by ``1 +- RESCALE_SPREAD`` and adjust the diagonal to keep row
    sums (``m @ 1``), preserving a singular operator's null space."""
    rows = row_of_entry(m)
    off = rows != m.indices
    factor = 1.0 + RESCALE_SPREAD * (2.0 * rng.random(m.nnz) - 1.0)
    factor = (factor + factor[mirror_positions(m)]) / 2
    values = np.where(off, m.data * factor, m.data)
    shift = np.bincount(rows, weights=np.where(off, values - m.data, 0.0), minlength=shape_of(m)[0])
    values[~off] -= shift[rows[~off]]
    return with_values(m, values.astype(m.dtype, copy=False))


def canonical(m: sp.spmatrix | sp.sparray | np.ndarray) -> sp.csr_matrix:
    """``m`` as canonical CSR: duplicates summed, column indices ascending within each row."""
    out = sp.csr_matrix(m)
    out.sum_duplicates()
    out.sort_indices()
    return out


def fetch_suitesparse(matrix_name: str) -> Path:
    """Download a SuiteSparse Matrix Market tarball into the cache (staged privately, renamed atomically), returning the ``.mtx`` path."""
    import http.client
    import shutil
    import tarfile
    import tempfile

    group, name = matrix_name.split("/", 1)
    cache = cache_dir() / "suitesparse"
    extracted = cache / name
    mtx_path = extracted / f"{name}.mtx"
    if mtx_path.exists():
        return mtx_path
    cache.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=cache))
    try:
        tarball = staging / f"{name}.tar.gz"
        print(f"[hpcagent_bench] downloading SuiteSparse matrix {matrix_name} -> {mtx_path}")
        failures: list[str] = []
        for root in SUITESPARSE_MIRRORS:
            url = f"{root}/{group}/{name}.tar.gz"
            try:
                request = urllib.request.Request(url, headers=SUITESPARSE_HEADERS)
                with urllib.request.urlopen(request, timeout=SUITESPARSE_TIMEOUT_S) as r, tarball.open("wb") as fp:
                    fp.write(r.read())
                break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead) as exc:
                failures.append(f"{url}: {exc}")
        else:
            raise SuiteSparseUnavailable(
                f"{matrix_name} is not cached under {cache} and could not be fetched from any mirror "
                f"({'; '.join(failures)}). Pre-seed the cache (or set HPCAGENT_BENCH_CACHE_DIR) to run offline."
            )
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(staging, filter="data")
        if not (staging / name / f"{name}.mtx").exists():
            raise RuntimeError(f"SuiteSparse archive for {matrix_name} did not contain {name}.mtx")
        try:
            (staging / name).replace(extracted)
        except OSError:
            if not mtx_path.exists():  # not a lost race: the rename itself failed
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return mtx_path


def make_suitesparse(matrix_name: str, dtype: npt.DTypeLike = np.float64) -> sp.coo_matrix:
    """Load cached SuiteSparse matrix ``Group/Name`` as COO."""
    import scipy.io as sio

    mtx = fetch_suitesparse(matrix_name)
    m = sio.mmread(mtx, spmatrix=False)
    return sp.coo_matrix(m).astype(dtype)  # pyright: ignore[reportReturnType]  # astype returns Self, which pyright cannot bind through scipy's _data_matrix


def make_diag_dominant(
    A: sp.coo_matrix | sp.csr_matrix, factor: float = DOMINANCE_FACTOR, dtype: npt.DTypeLike | None = None
) -> sp.csr_matrix:
    """``A + factor*max_row_sum(|A|)*I``: strictly diagonally dominant, keeping the sparsity pattern."""
    if dtype is None:
        dtype = A.dtype
    A_csr = sp.csr_matrix(A)
    n = shape_of(A_csr)[0]
    abs_A = A_csr.copy()
    abs_A.data = np.abs(abs_A.data)
    max_row_sum = float(np.asarray(abs_A.sum(axis=1)).max())
    shift = np.asarray(max_row_sum * factor, dtype=dtype).item()
    eye = sp.eye(n, dtype=dtype, format="csr") * shift  # pyright: ignore[reportArgumentType]  # scipy types eye's dtype as a Python scalar type
    return canonical((A_csr + eye).astype(dtype))


def make_stencil_3d(
    nx: int, ny: int, nz: int, dtype: npt.DTypeLike = np.float64, seed: int = DEFAULT_SEED
) -> sp.csr_matrix:
    """27-point variable-coefficient finite-difference operator on an ``nx x ny x nz`` grid, in CSR.

    Log-uniform symmetric weights on [1, 100], Dirichlet clipping, SPD M-matrix. Do not layer
    :func:`make_diag_dominant` on top: that pins the condition number near 11, stalls CG at every
    size and collapses the preconditioner ratios these kernels measure.
    """
    rng = CounterGenerator(seed)
    n = nx * ny * nz
    # One weight field per positive offset; the mirrored offset reuses the neighbor's field for symmetry.
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    canonical = [o for o in offsets if o > (0, 0, 0)]
    weights = {o: 10.0 ** (2.0 * rng.random((nx, ny, nz))) for o in canonical}

    idx = np.arange(n, dtype=np.int64).reshape(nx, ny, nz)
    rows = [idx.reshape(-1)]
    cols = [idx.reshape(-1)]
    diag = np.zeros((nx, ny, nz), dtype=np.float64)
    vals: list[np.ndarray] = []

    def span(d: int, extent: int) -> tuple[slice, slice]:
        """Source and destination slices along one axis for a shift of ``d``."""
        if d == 0:
            return slice(0, extent), slice(0, extent)
        if d > 0:
            return slice(0, extent - 1), slice(1, extent)
        return slice(1, extent), slice(0, extent - 1)

    for o in canonical:
        dx, dy, dz = o
        sx, tx = span(dx, nx)
        sy, ty = span(dy, ny)
        sz, tz = span(dz, nz)
        w = weights[o][sx, sy, sz]
        src = idx[sx, sy, sz].reshape(-1)
        dst = idx[tx, ty, tz].reshape(-1)
        flat = w.reshape(-1)
        # Both orientations of the undirected edge share one weight.
        rows.append(src)
        cols.append(dst)
        vals.append(-flat)
        rows.append(dst)
        cols.append(src)
        vals.append(-flat)
        diag[sx, sy, sz] += w
        diag[tx, ty, tz] += w

    # Diagonal first, after all off-diagonal contributions.
    A = sp.csr_matrix(
        sp.coo_matrix(
            (np.concatenate([diag.reshape(-1), *vals]), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
        )
    )
    A.sum_duplicates()
    A.sort_indices()
    return A.astype(dtype)  # pyright: ignore[reportReturnType]  # astype returns Self, which pyright cannot bind through scipy's _data_matrix


def make_suitesparse_csr(
    matrix_name: str, dtype: npt.DTypeLike = np.float64, lower: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached SuiteSparse matrix as plain numpy CSR ``(indptr, indices, data)``.

    ``lower=True`` returns the lower triangle with diagonal (for SpTRSV/Cholesky). Kept here so
    benchmark directories stay numpy-only and lowerable. Indices are int64, sorted per row.
    """
    m = sp.csr_matrix(make_suitesparse(matrix_name, dtype=dtype))
    if lower:
        m = sp.csr_matrix(sp.tril(m, format="csr"))
    m.sum_duplicates()
    m.sort_indices()
    return m.indptr.astype(np.int64), m.indices.astype(np.int64), m.data.astype(dtype)
