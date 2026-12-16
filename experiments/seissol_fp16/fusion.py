# Staged after fp16.py to reuse its sparse metadata, fallback, and two-stage control.
_two_stage_fp16 = kernel
FUSION_VARIANT = "stiff7"


@triton.jit
def _compensated_dot(a, x, acc):
    ah = a.to(tl.float16)
    xh = x.to(tl.float16)
    al = (a - ah.to(tl.float32)).to(tl.float16)
    xl = (x - xh.to(tl.float32)).to(tl.float16)
    acc = tl.dot(al, xh, acc)
    acc = tl.dot(ah, xl, acc)
    return tl.dot(ah, xh, acc)


@triton.jit
def _flux_first_tile(I, Col, Weight, Length, Max, direction, cell, quantity,
                     basis, valid, NB: tl.constexpr, NQ: tl.constexpr,
                     I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr, BN: tl.constexpr):
    count = tl.load(Length + direction * NQ + quantity, valid, other=0)
    base = I + cell[None, :] * I0 + basis[:, None] * I1
    value = tl.full((16, BN), 0, tl.float32)
    for slot in range(tl.load(Max + direction)):
        live = valid & (slot < count)
        meta = (direction * NQ + slot) * NQ + quantity
        q = tl.load(Col + meta, live, other=0)
        w = tl.load(Weight + meta, live, other=0)
        x = tl.load(base + q[None, :] * I2, (basis[:, None] < NB) & live[None, :], other=0)
        value += x * w[None, :]
    return value


@triton.jit
def _flux_epilogue(acc, total, Col, Weight, Length, Max, direction, cell_in_tile,
                   quantity, valid, BM: tl.constexpr, BN: tl.constexpr, WIDTH: tl.constexpr,
                   NQ: tl.constexpr):
    count = tl.load(Length + direction * NQ + quantity, valid, other=0)
    for slot in range(tl.load(Max + direction)):
        live = valid & (slot < count)
        meta = (direction * NQ + slot) * NQ + quantity
        q = tl.load(Col + meta, live, other=0)
        source = tl.where(live, cell_in_tile * WIDTH + q, 0)
        indices = tl.broadcast_to(source[None, :], (BM, BN))
        # The compiler can stage the accumulated tile for cross-warp exchange.
        x = tl.gather(acc, indices, axis=1)
        w = tl.load(Weight + meta, live, other=0)
        total += x * w[None, :]
    return total


@triton.jit
def _tensor_flux(acc, total, Star, direction, cell_in_tile, quantity,
                 NQ: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    q, p = quantity[:, None], quantity[None, :]
    same_cell = cell_in_tile[:, None] == cell_in_tile[None, :]
    matrix = tl.load(Star + direction * S0 + q * S1 + p * S2,
                     same_cell & (q < NQ) & (p < NQ), other=0)
    return _compensated_dot(acc, matrix, total)


@triton.jit
def _fused_volume(Q, I, A, Star, Tiles, Col, Weight, Length, Max, BATCH: tl.constexpr,
                  NB: tl.constexpr, NQ: tl.constexpr, Q0: tl.constexpr, Q1: tl.constexpr,
                  Q2: tl.constexpr, I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr,
                  A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr, BM: tl.constexpr,
                  BN: tl.constexpr, WIDTH: tl.constexpr, CELLS: tl.constexpr,
                  FLUX_FIRST: tl.constexpr, TENSOR_FLUX: tl.constexpr,
                  S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    row_tile = tl.program_id(1)
    rows = row_tile * BM + tl.arange(0, BM)
    fields = tl.arange(0, BN)
    if CELLS:
        cell_in_tile, quantity = fields // WIDTH, fields % WIDTH
        cell = tl.program_id(0) * CELLS + cell_in_tile
        valid = (cell_in_tile < CELLS) & (cell < BATCH) & (quantity < NQ)
    else:
        linear = tl.program_id(0) * BN + fields
        cell, quantity = linear // NQ, linear % NQ
        valid = cell < BATCH
        cell_in_tile = fields // NQ
    blocks: tl.constexpr = triton.cdiv(NB, 16)
    total = tl.full((BM, BN), 0, tl.float32)
    for direction in range(3):
        tile_offset = (direction * triton.cdiv(NB, BM) + row_tile) * blocks
        if FLUX_FIRST:
            acc = total
        else:
            acc = tl.full((BM, BN), 0, tl.float32)
        for block in range(blocks):
            if tl.load(Tiles + tile_offset + block) > 0:
                basis = block * 16 + tl.arange(0, 16)
                a = tl.load(A + direction * A0 + rows[:, None] * A1 + basis[None, :] * A2,
                            (rows[:, None] < NB) & (basis[None, :] < NB), other=0)
                if FLUX_FIRST:
                    x = _flux_first_tile(I, Col, Weight, Length, Max, direction, cell,
                                         quantity, basis, valid, NB, NQ, I0, I1, I2, BN)
                else:
                    x = tl.load(I + cell[None, :] * I0 + basis[:, None] * I1 + quantity[None, :] * I2,
                                (basis[:, None] < NB) & valid[None, :], other=0)
                acc = _compensated_dot(a, x, acc)
        if FLUX_FIRST:
            total = acc
        elif TENSOR_FLUX:
            total = _tensor_flux(acc, total, Star, direction, cell_in_tile, quantity, NQ, S0, S1, S2)
        else:
            total = _flux_epilogue(acc, total, Col, Weight, Length, Max, direction,
                                   cell_in_tile, quantity, valid, BM, BN, WIDTH, NQ)
    dest = Q + cell[None, :] * Q0 + rows[:, None] * Q1 + quantity[None, :] * Q2
    mask = (rows[:, None] < NB) & valid[None, :]
    tl.store(dest, tl.load(dest, mask, other=0) + total, mask)


# (field tile width, slots per cell, complete cells, warps, flux first, tensor flux)
FUSION_VARIANTS = {
    "stiff3": (32, 9, 3, 2, False, False),
    "stiff2pad": (32, 16, 2, 2, False, False),
    "stiff7": (64, 9, 7, 2, False, False),
    "flux3": (32, 9, 3, 2, True, False),
    "fluxcompact": (32, 9, 0, 2, True, False),
    "tensorflux3": (32, 9, 3, 2, False, True),
    "tensorflux2": (32, 16, 2, 2, False, True),
}


def kernel(Q, I, kDivM, star):
    batch, nb, nq = Q.shape
    if I.dtype != torch.float32 or nq != 9:
        return _two_stage_fp16(Q, I, kDivM, star)
    if batch == 0:
        return
    bn, width, cells, warps, flux_first, tensor_flux = FUSION_VARIANTS[FUSION_VARIANT]
    bm = 16
    rows, cols = triton.cdiv(nb, bm), triton.cdiv(nb, 16)
    tiles = torch.empty((3, rows, cols), dtype=torch.int32, device=Q.device)
    _classify[(3, rows, cols)](kDivM, tiles, nb, *kDivM.stride(), bm)
    if tensor_flux:
        columns = weights = lengths = max_counts = None
    else:
        columns = torch.empty((3, nq, nq), dtype=torch.int32, device=Q.device)
        weights = torch.empty((3, nq, nq), dtype=star.dtype, device=Q.device)
        lengths = torch.empty((3, nq), dtype=torch.int32, device=Q.device)
        max_counts = torch.empty(3, dtype=torch.int32, device=Q.device)
        _pack_flux[(3,)](star, columns, weights, lengths, max_counts, nq, 16, *star.stride())
    grid = (triton.cdiv(batch, cells) if cells else triton.cdiv(batch * nq, bn), rows)
    _fused_volume[grid](Q, I, kDivM, star, tiles, columns, weights, lengths, max_counts,
                        batch, nb, nq, *Q.stride(), *I.stride(), *kDivM.stride(),
                        bm, bn, width, cells, flux_first, tensor_flux, *star.stride(), num_warps=warps,
                        enable_fp_fusion=False)
