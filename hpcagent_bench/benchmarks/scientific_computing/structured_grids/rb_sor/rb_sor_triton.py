import itertools
import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": b}, num_warps=w)
        for b, w in itertools.product([128, 64, 32, 16, 8], [1, 2, 4, 8])
    ],
    key=["NSLOT"],
    restore_value=["u_ptr"],
    cache_results=True,
)
@triton.jit
def _rb_half_sweep(u_ptr, f_ptr, p_ptr, parity, NSLOT, H, W, HW2, BLOCK_SIZE: tl.constexpr):
    h2 = tl.load(p_ptr + 0)
    omega = tl.load(p_ptr + 1)

    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = idx // HW2
    k = idx % HW2
    col = 2 * k + (row + parity) % 2
    offs = row * W + col

    mask = (idx < NSLOT) & (row >= 1) & (row <= H - 2) & (col >= 1) & (col <= W - 2)

    u = tl.load(u_ptr + offs, mask=mask, other=0.0)
    f = tl.load(f_ptr + offs, mask=mask, other=0.0)
    u_up = tl.load(u_ptr + offs - W, mask=mask, other=0.0)
    u_down = tl.load(u_ptr + offs + W, mask=mask, other=0.0)
    u_left = tl.load(u_ptr + offs - 1, mask=mask, other=0.0)
    u_right = tl.load(u_ptr + offs + 1, mask=mask, other=0.0)

    new = (1.0 - omega) * u + omega * ((u_up + u_down + u_left + u_right + h2 * f) / 4.0)
    tl.store(u_ptr + offs, new, mask=mask)

def rb_sor(f: torch.Tensor, u: torch.Tensor, N, TSTEPS, omega):
    h = 1.0 / (N - 1)
    h2 = h * h
    H, W = u.shape
    params = torch.tensor([h2, omega], dtype=torch.float32, device=u.device)
    HW2 = (W + 1) // 2
    NSLOT = H * HW2
    grid = lambda meta: (triton.cdiv(NSLOT, meta["BLOCK_SIZE"]),)

    for _ in range(TSTEPS):
        _rb_half_sweep[grid](u, f, params, 0, NSLOT, H, W, HW2)
        _rb_half_sweep[grid](u, f, params, 1, NSLOT, H, W, HW2)

# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK_SIZE": b}, num_warps=w)
#         for b, w in itertools.product([128, 64, 32, 16, 8], [1, 2, 4, 8])
#     ],
#     key=["H", "W"],
#     restore_value=["u_ptr"],
#     cache_results=True,
# )
# @triton.jit
# def _rb_half_sweep_v2(
#     u_ptr, f_ptr, p_ptr,
#     parity: tl.constexpr,
#     H, W, K,
#     BLOCK_SIZE: tl.constexpr,
# ):
#     h2 = tl.load(p_ptr + 0)
#     omega = tl.load(p_ptr + 1)

#     # One program handles BLOCK_SIZE slots in one interior row.
#     k = (
#         tl.program_id(0) * BLOCK_SIZE
#         + tl.arange(0, BLOCK_SIZE)
#     )
#     row = tl.program_id(1) + 1

#     col = 2 * k + (row + parity) % 2
#     offs = row * W + col

#     # This also handles padding in the final k-block.
#     mask = (col >= 1) & (col < W - 1)

#     u = tl.load(u_ptr + offs, mask=mask, other=0.0)
#     f = tl.load(f_ptr + offs, mask=mask, other=0.0)

#     u_up = tl.load(u_ptr + offs - W, mask=mask, other=0.0)
#     u_down = tl.load(u_ptr + offs + W, mask=mask, other=0.0)
#     u_left = tl.load(u_ptr + offs - 1, mask=mask, other=0.0)
#     u_right = tl.load(u_ptr + offs + 1, mask=mask, other=0.0)

#     neighbors = (u_up + u_down) + (u_left + u_right)

#     # Algebraically equal to the original expression, generally with
#     # fewer multiplications. Keep the original expression if bitwise
#     # reproducibility is important.
#     new = u + omega * (0.25 * (neighbors + h2 * f) - u)

#     tl.store(u_ptr + offs, new, mask=mask)

# def rb_sor(f, u, N, TSTEPS, omega):
#     h = 1.0 / (N - 1)
#     h2 = h * h
#     H, W = u.shape
#     K = (W + 1) // 2

#     # Appropriate when u and f are either both FP32 or both FP64.
#     params = torch.tensor(
#         [h2, omega], dtype=u.dtype, device=u.device
#     )

#     grid = lambda meta: (
#         triton.cdiv(K, meta["BLOCK_SIZE"]),
#         H - 2,
#     )

#     for _ in range(TSTEPS):
#         _rb_half_sweep_v2[grid](
#             u, f, params, 0, H, W, K
#         )
#         _rb_half_sweep_v2[grid](
#             u, f, params, 1, H, W, K
#         )