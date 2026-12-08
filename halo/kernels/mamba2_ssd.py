"""Fused Triton Mamba-2 structured state space duality (SSD) chunk scan for CUDA.

Implements the exact fp32 grouped chunk scan of ``halo.models.families.nemotron_h._grouped_chunk_scan``
without materializing the ``[B, C, Q, Q, H]`` causal mask/decay matrices, ``segment_sum`` tensors,
or ``O(C^2)`` inter-chunk state contractions. Uses ``input_precision="tf32x3"`` for strict fp32
accumulation so forward outputs and all backward gradients match the reference to ``~1e-6``.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    L,
    H,
    C,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_out_b,
    stride_out_h,
    stride_out_c,
    stride_out_q,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    DT_IS_BF16: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    q_offs = tl.arange(0, BLOCK_Q)
    t_offs = pid_c * Q + q_offs
    mask = (q_offs < Q) & (t_offs < L)

    dt_bias_raw = tl.load(dt_bias_ptr + h)
    A_val = tl.load(A_ptr + h).to(tl.float32)

    dt_raw = tl.load(
        dt_ptr + b * stride_dt_b + t_offs * stride_dt_l + h * stride_dt_h,
        mask=mask,
        other=0.0,
    )
    if DT_IS_BF16:
        dt_val = (dt_raw.to(tl.bfloat16) + dt_bias_raw.to(tl.bfloat16)).to(tl.float32)
    else:
        dt_val = dt_raw.to(tl.float32) + dt_bias_raw.to(tl.float32)
    if DT_SOFTPLUS:
        dt_val = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
        if DT_IS_BF16:
            dt_val = dt_val.to(tl.bfloat16).to(tl.float32)
    dt_val = tl.minimum(tl.maximum(dt_val, dt_min), dt_max)
    dt_val = tl.where(mask, dt_val, 0.0)

    dA_val = dt_val * A_val
    dA_cs = tl.cumsum(dA_val, axis=0)

    out_mask = q_offs < Q
    out_off = b * stride_out_b + h * stride_out_h + pid_c * stride_out_c + q_offs * stride_out_q
    tl.store(dt_out_ptr + out_off, dt_val, mask=out_mask)
    tl.store(dA_cs_ptr + out_off, dA_cs, mask=out_mask)


@triton.jit
def _chunk_state_fwd_kernel(
    u_ptr,
    B_ptr,
    dt_ptr,
    dA_cs_ptr,
    states_ptr,
    L,
    H,
    C,
    P,
    N,
    HPG,
    stride_u_b,
    stride_u_l,
    stride_u_h,
    stride_u_p,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_s_b,
    stride_s_c,
    stride_s_h,
    stride_s_p,
    stride_s_n,
    USE_DT_AND_DECAY_TO_END: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """Computes ``states[b, c, h, p, n] = sum_q (u[q, p] * scale[q]) * B[q, n]``.

    When ``USE_DT_AND_DECAY_TO_END=True`` (forward chunk_state):
        ``scale[q] = dt[q] * exp(dA_cs[Q-1] - dA_cs[q])``.
    When ``USE_DT_AND_DECAY_TO_END=False`` (backward dstates from y_off):
        ``scale[q] = exp(dA_cs[q])``.
    """
    pid_bch = tl.program_id(0)
    pid_p = tl.program_id(1)
    pid_n = tl.program_id(2)

    h = pid_bch % H
    bc = pid_bch // H
    c = bc % C
    b = bc // C
    g = h // HPG

    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N

    dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
    if USE_DT_AND_DECAY_TO_END:  # noqa: SIM108
        dA_last = tl.load(dA_cs_ptr + dA_base + (Q - 1) * stride_dt_q)
    else:
        dA_last = 0.0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for q_start in range(0, Q, BLOCK_Q):
        q_offs = q_start + tl.arange(0, BLOCK_Q)
        t_offs = c * Q + q_offs
        q_mask = (q_offs < Q) & (t_offs < L)

        dA_q = tl.load(dA_cs_ptr + dA_base + q_offs * stride_dt_q, mask=q_mask, other=0.0)
        if USE_DT_AND_DECAY_TO_END:
            dt_q = tl.load(dt_ptr + dA_base + q_offs * stride_dt_q, mask=q_mask, other=0.0)
            scale_q = tl.where(q_mask, dt_q * tl.exp(tl.minimum(dA_last - dA_q, 0.0)), 0.0)
        else:
            scale_q = tl.where(q_mask, tl.exp(tl.minimum(dA_q, 0.0)), 0.0)

        u_ptrs = (
            u_ptr
            + b * stride_u_b
            + t_offs[:, None] * stride_u_l
            + h * stride_u_h
            + p_offs[None, :] * stride_u_p
        )
        u_tile = tl.load(u_ptrs, mask=q_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
        u_scaled = u_tile * scale_q[:, None]

        B_ptrs = (
            B_ptr
            + b * stride_B_b
            + t_offs[:, None] * stride_B_l
            + g * stride_B_g
            + n_offs[None, :] * stride_B_n
        )
        B_tile = tl.load(B_ptrs, mask=q_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(tl.trans(u_scaled), B_tile, input_precision="tf32x3")

    s_ptrs = (
        states_ptr
        + b * stride_s_b
        + c * stride_s_c
        + h * stride_s_h
        + p_offs[:, None] * stride_s_p
        + n_offs[None, :] * stride_s_n
    )
    tl.store(s_ptrs, acc, mask=p_mask[:, None] & n_mask[None, :])


@triton.jit
def _state_passing_fwd_kernel(
    states_in_ptr,
    dA_cs_ptr,
    init_states_ptr,
    states_out_ptr,
    final_states_ptr,
    H,
    C,
    D_PN,
    stride_si_b,
    stride_si_c,
    stride_si_h,
    stride_so_b,
    stride_so_c,
    stride_so_h,
    stride_fs_b,
    stride_fs_h,
    stride_init_b,
    stride_init_h,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    Q: tl.constexpr,
    HAS_INIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_PN

    if HAS_INIT:
        s = tl.load(init_states_ptr + b * stride_init_b + h * stride_init_h + d_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )
    else:
        s = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dA_base = b * stride_dA_b + h * stride_dA_h + (Q - 1) * stride_dA_q
    for c in range(C):
        tl.store(states_out_ptr + b * stride_so_b + c * stride_so_c + h * stride_so_h + d_offs, s, mask=d_mask)
        dA_last = tl.load(dA_cs_ptr + dA_base + c * stride_dA_c)
        decay = tl.exp(tl.minimum(dA_last, 0.0))
        cur = tl.load(states_in_ptr + b * stride_si_b + c * stride_si_c + h * stride_si_h + d_offs, mask=d_mask, other=0.0)
        s = decay * s + cur

    tl.store(final_states_ptr + b * stride_fs_b + h * stride_fs_h + d_offs, s, mask=d_mask)


@triton.jit
def _bmm_cb_fwd_kernel(
    C_ptr,
    B_ptr,
    CB_ptr,
    L,
    G,
    C_chunks,
    N,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_l,
    stride_cb_s,
    Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Lower-triangular ``CB[b, c, g, l, s] = sum_n C[cQ+l, g, n] * B[cQ+s, g, n]``."""
    pid_bcg = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    if pid_n * BLOCK_N > (pid_m + 1) * BLOCK_M - 1:
        return

    g = pid_bcg % G
    bc = pid_bcg // G
    c = bc % C_chunks
    b = bc // C_chunks

    l_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    s_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl_offs = c * Q + l_offs
    ts_offs = c * Q + s_offs
    l_mask = (l_offs < Q) & (tl_offs < L)
    s_mask = (s_offs < Q) & (ts_offs < L)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, N, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < N
        c_tile = tl.load(
            C_ptr + b * stride_C_b + tl_offs[:, None] * stride_C_l + g * stride_C_g + k_offs[None, :] * stride_C_n,
            mask=l_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        b_tile = tl.load(
            B_ptr + b * stride_B_b + ts_offs[:, None] * stride_B_l + g * stride_B_g + k_offs[None, :] * stride_B_n,
            mask=s_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(c_tile, tl.trans(b_tile), input_precision="tf32x3")

    cb_ptrs = (
        CB_ptr
        + b * stride_cb_b
        + c * stride_cb_c
        + g * stride_cb_g
        + l_offs[:, None] * stride_cb_l
        + s_offs[None, :] * stride_cb_s
    )
    tl.store(cb_ptrs, acc, mask=(l_offs[:, None] < Q) & (s_offs[None, :] < Q))


@triton.jit
def _chunk_scan_fwd_kernel(
    CB_ptr,
    u_ptr,
    dt_ptr,
    dA_cs_ptr,
    C_ptr,
    states_ptr,
    D_ptr,
    out_ptr,
    L,
    H,
    C_chunks,
    P,
    N,
    HPG,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_l,
    stride_cb_s,
    stride_u_b,
    stride_u_l,
    stride_u_h,
    stride_u_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_s_b,
    stride_s_c,
    stride_s_h,
    stride_s_p,
    stride_s_n,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_p = tl.program_id(2)

    h = pid_bch % H
    bc = pid_bch // H
    c = bc % C_chunks
    b = bc // C_chunks
    g = h // HPG

    l_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    tl_offs = c * Q + l_offs
    l_mask = (l_offs < Q) & (tl_offs < L)
    p_mask = p_offs < P

    dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
    dA_l = tl.load(dA_cs_ptr + dA_base + l_offs * stride_dt_q, mask=l_mask, other=0.0)
    exp_dA_l = tl.exp(tl.minimum(dA_l, 0.0))

    # 1. Off-diagonal: exp(dA_l) * (C[l, :] @ states[p, :]^T)
    acc = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        c_tile = tl.load(
            C_ptr + b * stride_C_b + tl_offs[:, None] * stride_C_l + g * stride_C_g + n_offs[None, :] * stride_C_n,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        s_tile = tl.load(
            states_ptr + b * stride_s_b + c * stride_s_c + h * stride_s_h + p_offs[:, None] * stride_s_p + n_offs[None, :] * stride_s_n,
            mask=p_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(c_tile, tl.trans(s_tile), input_precision="tf32x3")
    acc = acc * exp_dA_l[:, None]

    # 2. Diagonal (causal s <= l): sum_s CB[l, s] * exp(dA_l - dA_s) * dt_s * u[s, p]
    max_s = tl.minimum((pid_m + 1) * BLOCK_M, Q)
    for s_start in range(0, max_s, BLOCK_K):
        s_offs = s_start + tl.arange(0, BLOCK_K)
        ts_offs = c * Q + s_offs
        s_mask = (s_offs < Q) & (ts_offs < L)

        cb_tile = tl.load(
            CB_ptr + b * stride_cb_b + c * stride_cb_c + g * stride_cb_g + l_offs[:, None] * stride_cb_l + s_offs[None, :] * stride_cb_s,
            mask=l_mask[:, None] & s_mask[None, :],
            other=0.0,
        )
        dA_s = tl.load(dA_cs_ptr + dA_base + s_offs * stride_dt_q, mask=s_mask, other=0.0)
        dt_s = tl.load(dt_ptr + dA_base + s_offs * stride_dt_q, mask=s_mask, other=0.0)
        causal = l_offs[:, None] >= s_offs[None, :]
        decay = tl.where(causal & l_mask[:, None] & s_mask[None, :], tl.exp(tl.minimum(dA_l[:, None] - dA_s[None, :], 0.0)), 0.0)
        m_tile = cb_tile * decay * dt_s[None, :]

        u_tile = tl.load(
            u_ptr + b * stride_u_b + ts_offs[:, None] * stride_u_l + h * stride_u_h + p_offs[None, :] * stride_u_p,
            mask=s_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(m_tile, u_tile, input_precision="tf32x3")

    # 3. Residual D * u
    D_val = tl.load(D_ptr + h).to(tl.float32)
    u_res = tl.load(
        u_ptr + b * stride_u_b + tl_offs[:, None] * stride_u_l + h * stride_u_h + p_offs[None, :] * stride_u_p,
        mask=l_mask[:, None] & p_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = acc + D_val * u_res

    out_ptrs = (
        out_ptr
        + b * stride_o_b
        + tl_offs[:, None] * stride_o_l
        + h * stride_o_h
        + p_offs[None, :] * stride_o_p
    )
    tl.store(out_ptrs, acc, mask=l_mask[:, None] & p_mask[None, :])


# ---------------------------------------------------------------------------
# Backward kernels
# ---------------------------------------------------------------------------


@triton.jit
def _state_passing_bwd_kernel(
    states_ptr,
    dstates_yoff_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    dstates_raw_ptr,
    dinit_ptr,
    ddA_chunk_ptr,
    H,
    C,
    D_PN,
    stride_s_b,
    stride_s_c,
    stride_s_h,
    stride_dy_b,
    stride_dy_c,
    stride_dy_h,
    stride_dr_b,
    stride_dr_c,
    stride_dr_h,
    stride_df_b,
    stride_df_h,
    stride_di_b,
    stride_di_h,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_ddA_b,
    stride_ddA_h,
    stride_ddA_c,
    Q: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_INIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_PN

    if HAS_DFINAL:
        ds = tl.load(dfinal_ptr + b * stride_df_b + h * stride_df_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    else:
        ds = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dA_base = b * stride_dA_b + h * stride_dA_h + (Q - 1) * stride_dA_q
    for c_rev in range(C):
        c = C - 1 - c_rev
        tl.store(dstates_raw_ptr + b * stride_dr_b + c * stride_dr_c + h * stride_dr_h + d_offs, ds, mask=d_mask)

        dA_last = tl.load(dA_cs_ptr + dA_base + c * stride_dA_c)
        decay = tl.exp(tl.minimum(dA_last, 0.0))
        s_c = tl.load(states_ptr + b * stride_s_b + c * stride_s_c + h * stride_s_h + d_offs, mask=d_mask, other=0.0)
        ddA_part = tl.sum(ds * decay * s_c, axis=0)
        tl.atomic_add(ddA_chunk_ptr + b * stride_ddA_b + h * stride_ddA_h + c * stride_ddA_c, ddA_part)

        dy = tl.load(
            dstates_yoff_ptr + b * stride_dy_b + c * stride_dy_c + h * stride_dy_h + d_offs, mask=d_mask, other=0.0
        )
        ds = decay * ds + dy

    if HAS_INIT:
        tl.store(dinit_ptr + b * stride_di_b + h * stride_di_h + d_offs, ds, mask=d_mask)


@triton.jit
def _dC_yoff_ddA_kernel(
    dout_ptr,
    states_ptr,
    C_ptr,
    dA_cs_ptr,
    dC_ptr,
    ddA_cs_ptr,
    L,
    G,
    C_chunks,
    P,
    N,
    HPG,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_s_b,
    stride_s_c,
    stride_s_h,
    stride_s_p,
    stride_s_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_dC_b,
    stride_dC_l,
    stride_dC_g,
    stride_dC_n,
    Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Computes ``dC_yoff`` (zero atomics: loops over HPG heads in registers) and ``ddA_cs_yoff``."""
    pid_bcg = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    g = pid_bcg % G
    bc = pid_bcg // G
    c = bc % C_chunks
    b = bc // C_chunks

    l_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl_offs = c * Q + l_offs
    l_mask = (l_offs < Q) & (tl_offs < L)
    n_mask = n_offs < N

    c_tile = tl.load(
        C_ptr + b * stride_C_b + tl_offs[:, None] * stride_C_l + g * stride_C_g + n_offs[None, :] * stride_C_n,
        mask=l_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    dC_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    h_base = g * HPG
    for q_idx in range(HPG):
        h = h_base + q_idx
        dA_base = b * stride_dA_b + h * stride_dA_h + c * stride_dA_c
        dA_l = tl.load(dA_cs_ptr + dA_base + l_offs * stride_dA_q, mask=l_mask, other=0.0)
        exp_dA_l = tl.exp(tl.minimum(dA_l, 0.0))

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for p_start in range(0, P, BLOCK_P):
            p_offs = p_start + tl.arange(0, BLOCK_P)
            p_mask = p_offs < P
            do_tile = tl.load(
                dout_ptr + b * stride_do_b + tl_offs[:, None] * stride_do_l + h * stride_do_h + p_offs[None, :] * stride_do_p,
                mask=l_mask[:, None] & p_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            s_tile = tl.load(
                states_ptr + b * stride_s_b + c * stride_s_c + h * stride_s_h + p_offs[:, None] * stride_s_p + n_offs[None, :] * stride_s_n,
                mask=p_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(do_tile, s_tile, input_precision="tf32x3")

        dC_tile = acc * exp_dA_l[:, None]
        dC_acc += dC_tile
        ddA_vec = tl.sum(dC_tile * c_tile, axis=1)
        tl.atomic_add(ddA_cs_ptr + dA_base + l_offs * stride_dA_q, ddA_vec, mask=l_mask)

    tl.store(
        dC_ptr + b * stride_dC_b + tl_offs[:, None] * stride_dC_l + g * stride_dC_g + n_offs[None, :] * stride_dC_n,
        dC_acc,
        mask=l_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _dB_state_kernel(
    u_ptr,
    dstates_raw_ptr,
    dt_ptr,
    dA_cs_ptr,
    dB_ptr,
    L,
    G,
    C_chunks,
    P,
    N,
    HPG,
    stride_u_b,
    stride_u_l,
    stride_u_h,
    stride_u_p,
    stride_dr_b,
    stride_dr_c,
    stride_dr_h,
    stride_dr_p,
    stride_dr_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_dB_b,
    stride_dB_l,
    stride_dB_g,
    stride_dB_n,
    Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Computes ``dB_state[q, g, n]`` with zero atomics by looping over HPG heads in registers."""
    pid_bcg = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    g = pid_bcg % G
    bc = pid_bcg // G
    c = bc % C_chunks
    b = bc // C_chunks

    q_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tq_offs = c * Q + q_offs
    q_mask = (q_offs < Q) & (tq_offs < L)
    n_mask = n_offs < N

    dB_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    h_base = g * HPG
    for q_idx in range(HPG):
        h = h_base + q_idx
        dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
        dA_last = tl.load(dA_cs_ptr + dA_base + (Q - 1) * stride_dt_q)
        dA_q = tl.load(dA_cs_ptr + dA_base + q_offs * stride_dt_q, mask=q_mask, other=0.0)
        dt_q = tl.load(dt_ptr + dA_base + q_offs * stride_dt_q, mask=q_mask, other=0.0)
        scale_q = tl.where(q_mask, dt_q * tl.exp(tl.minimum(dA_last - dA_q, 0.0)), 0.0)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for p_start in range(0, P, BLOCK_P):
            p_offs = p_start + tl.arange(0, BLOCK_P)
            p_mask = p_offs < P
            u_tile = tl.load(
                u_ptr + b * stride_u_b + tq_offs[:, None] * stride_u_l + h * stride_u_h + p_offs[None, :] * stride_u_p,
                mask=q_mask[:, None] & p_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dr_tile = tl.load(
                dstates_raw_ptr + b * stride_dr_b + c * stride_dr_c + h * stride_dr_h + p_offs[:, None] * stride_dr_p + n_offs[None, :] * stride_dr_n,
                mask=p_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(u_tile, dr_tile, input_precision="tf32x3")

        dB_acc += acc * scale_q[:, None]

    tl.store(
        dB_ptr + b * stride_dB_b + tq_offs[:, None] * stride_dB_l + g * stride_dB_g + n_offs[None, :] * stride_dB_n,
        dB_acc,
        mask=q_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _dCB_ddA_ddt_diag_kernel(
    dout_ptr,
    u_ptr,
    CB_ptr,
    dt_ptr,
    dA_cs_ptr,
    dCB_ptr,
    ddA_cs_ptr,
    ddt_ptr,
    L,
    G,
    C_chunks,
    P,
    HPG,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_u_b,
    stride_u_l,
    stride_u_h,
    stride_u_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_l,
    stride_cb_s,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Lower-triangular diagonal backward with zero ``dCB`` atomics (loops over HPG heads in registers)."""
    pid_bcg = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    if pid_n * BLOCK_N > (pid_m + 1) * BLOCK_M - 1:
        return

    g = pid_bcg % G
    bc = pid_bcg // G
    c = bc % C_chunks
    b = bc // C_chunks

    l_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    s_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl_offs = c * Q + l_offs
    ts_offs = c * Q + s_offs
    l_mask = (l_offs < Q) & (tl_offs < L)
    s_mask = (s_offs < Q) & (ts_offs < L)
    causal = (l_offs[:, None] >= s_offs[None, :]) & l_mask[:, None] & s_mask[None, :]

    cb_tile = tl.load(
        CB_ptr + b * stride_cb_b + c * stride_cb_c + g * stride_cb_g + l_offs[:, None] * stride_cb_l + s_offs[None, :] * stride_cb_s,
        mask=causal,
        other=0.0,
    )

    dCB_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    h_base = g * HPG
    for q_idx in range(HPG):
        h = h_base + q_idx
        dot_du = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for p_start in range(0, P, BLOCK_P):
            p_offs = p_start + tl.arange(0, BLOCK_P)
            p_mask = p_offs < P
            do_tile = tl.load(
                dout_ptr + b * stride_do_b + tl_offs[:, None] * stride_do_l + h * stride_do_h + p_offs[None, :] * stride_do_p,
                mask=l_mask[:, None] & p_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            u_tile = tl.load(
                u_ptr + b * stride_u_b + ts_offs[:, None] * stride_u_l + h * stride_u_h + p_offs[None, :] * stride_u_p,
                mask=s_mask[:, None] & p_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dot_du += tl.dot(do_tile, tl.trans(u_tile), input_precision="tf32x3")

        dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
        dA_l = tl.load(dA_cs_ptr + dA_base + l_offs * stride_dt_q, mask=l_mask, other=0.0)
        dA_s = tl.load(dA_cs_ptr + dA_base + s_offs * stride_dt_q, mask=s_mask, other=0.0)
        dt_s = tl.load(dt_ptr + dA_base + s_offs * stride_dt_q, mask=s_mask, other=0.0)
        decay = tl.where(causal, tl.exp(tl.minimum(dA_l[:, None] - dA_s[None, :], 0.0)), 0.0)

        dCB_acc += dot_du * decay * dt_s[None, :]

        dM_nodt = dot_du * cb_tile * decay
        ddt_s_vec = tl.sum(dM_nodt, axis=0)
        dM_full = dM_nodt * dt_s[None, :]
        ddA_l_vec = tl.sum(dM_full, axis=1)
        ddA_s_vec = -tl.sum(dM_full, axis=0)

        tl.atomic_add(ddt_ptr + dA_base + s_offs * stride_dt_q, ddt_s_vec, mask=s_mask)
        tl.atomic_add(ddA_cs_ptr + dA_base + l_offs * stride_dt_q, ddA_l_vec, mask=l_mask)
        tl.atomic_add(ddA_cs_ptr + dA_base + s_offs * stride_dt_q, ddA_s_vec, mask=s_mask)

    tl.store(
        dCB_ptr + b * stride_cb_b + c * stride_cb_c + g * stride_cb_g + l_offs[:, None] * stride_cb_l + s_offs[None, :] * stride_cb_s,
        tl.where(causal, dCB_acc, 0.0),
        mask=(l_offs[:, None] < Q) & (s_offs[None, :] < Q),
    )


@triton.jit
def _du_dD_state_bwd_kernel(
    CB_ptr,
    dout_ptr,
    u_ptr,
    B_ptr,
    dstates_raw_ptr,
    dt_ptr,
    dA_cs_ptr,
    D_ptr,
    du_ptr,
    dD_ptr,
    ddt_ptr,
    ddA_cs_ptr,
    L,
    H,
    C_chunks,
    P,
    N,
    HPG,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_l,
    stride_cb_s,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_u_b,
    stride_u_l,
    stride_u_h,
    stride_u_p,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_dr_b,
    stride_dr_c,
    stride_dr_h,
    stride_dr_p,
    stride_dr_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_du_b,
    stride_du_l,
    stride_du_h,
    stride_du_p,
    Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused ``du`` (diagonal + state + residual), ``dD``, and ``states_raw`` terms of ``ddt`` and ``ddA_cs``."""
    pid_bch = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_p = tl.program_id(2)

    h = pid_bch % H
    bc = pid_bch // H
    c = bc % C_chunks
    b = bc // C_chunks
    g = h // HPG

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    ts_offs = c * Q + s_offs
    s_mask = (s_offs < Q) & (ts_offs < L)
    p_mask = p_offs < P

    dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
    dA_last = tl.load(dA_cs_ptr + dA_base + (Q - 1) * stride_dt_q)
    dA_s = tl.load(dA_cs_ptr + dA_base + s_offs * stride_dt_q, mask=s_mask, other=0.0)
    dt_s = tl.load(dt_ptr + dA_base + s_offs * stride_dt_q, mask=s_mask, other=0.0)

    # 1. State contribution: v[s, p] = sum_n B[s, n] * dstates_raw[p, n]
    v_tile = tl.zeros((BLOCK_S, BLOCK_P), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        b_tile = tl.load(
            B_ptr + b * stride_B_b + ts_offs[:, None] * stride_B_l + g * stride_B_g + n_offs[None, :] * stride_B_n,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dr_tile = tl.load(
            dstates_raw_ptr + b * stride_dr_b + c * stride_dr_c + h * stride_dr_h + p_offs[:, None] * stride_dr_p + n_offs[None, :] * stride_dr_n,
            mask=p_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        v_tile += tl.dot(b_tile, tl.trans(dr_tile), input_precision="tf32x3")

    exp_to_end = tl.where(s_mask, tl.exp(tl.minimum(dA_last - dA_s, 0.0)), 0.0)
    scale_state = dt_s * exp_to_end
    acc_du = v_tile * scale_state[:, None]

    # Accumulate state contributions to ddt_s, ddA_cs[s], and ddA_cs[Q-1]
    u_s = tl.load(
        u_ptr + b * stride_u_b + ts_offs[:, None] * stride_u_l + h * stride_u_h + p_offs[None, :] * stride_u_p,
        mask=s_mask[:, None] & p_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    dot_uv = tl.sum(u_s * v_tile, axis=1)
    ddt_st = dot_uv * exp_to_end
    ddA_st = dot_uv * scale_state
    tl.atomic_add(ddt_ptr + dA_base + s_offs * stride_dt_q, ddt_st, mask=s_mask)
    tl.atomic_add(ddA_cs_ptr + dA_base + s_offs * stride_dt_q, -ddA_st, mask=s_mask)
    tl.atomic_add(ddA_cs_ptr + dA_base + (Q - 1) * stride_dt_q, tl.sum(ddA_st, axis=0))

    # 2. Diagonal contribution (l >= s): sum_l (CB[l, s] * exp(dA_l - dA_s) * dt_s) * dout[l, p]
    l_start_min = (pid_s * BLOCK_S // BLOCK_L) * BLOCK_L
    for l_start in range(l_start_min, Q, BLOCK_L):
        l_offs = l_start + tl.arange(0, BLOCK_L)
        tl_offs = c * Q + l_offs
        l_mask = (l_offs < Q) & (tl_offs < L)

        # Load CB[l, s] transposed -> [BLOCK_S, BLOCK_L]
        cb_T = tl.load(
            CB_ptr + b * stride_cb_b + c * stride_cb_c + g * stride_cb_g + l_offs[None, :] * stride_cb_l + s_offs[:, None] * stride_cb_s,
            mask=s_mask[:, None] & l_mask[None, :],
            other=0.0,
        )
        dA_l = tl.load(dA_cs_ptr + dA_base + l_offs * stride_dt_q, mask=l_mask, other=0.0)
        causal_T = (l_offs[None, :] >= s_offs[:, None]) & s_mask[:, None] & l_mask[None, :]
        decay_T = tl.where(causal_T, tl.exp(tl.minimum(dA_l[None, :] - dA_s[:, None], 0.0)), 0.0)
        m_T = cb_T * decay_T * dt_s[:, None]

        do_l = tl.load(
            dout_ptr + b * stride_do_b + tl_offs[:, None] * stride_do_l + h * stride_do_h + p_offs[None, :] * stride_do_p,
            mask=l_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_du += tl.dot(m_T, do_l, input_precision="tf32x3")

    # 3. Residual contribution + dD
    D_val = tl.load(D_ptr + h).to(tl.float32)
    do_s = tl.load(
        dout_ptr + b * stride_do_b + ts_offs[:, None] * stride_do_l + h * stride_do_h + p_offs[None, :] * stride_do_p,
        mask=s_mask[:, None] & p_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc_du = acc_du + D_val * do_s
    dD_part = tl.sum(do_s * u_s)
    tl.atomic_add(dD_ptr + h, dD_part)

    tl.store(
        du_ptr + b * stride_du_b + ts_offs[:, None] * stride_du_l + h * stride_du_h + p_offs[None, :] * stride_du_p,
        acc_du,
        mask=s_mask[:, None] & p_mask[None, :],
    )


@triton.jit
def _chunk_cumsum_bwd_kernel(
    dt_raw_ptr,
    dt_out_ptr,
    A_ptr,
    dt_bias_ptr,
    ddt_out_ptr,
    ddA_cs_ptr,
    ddt_raw_ptr,
    dA_ptr,
    ddt_bias_ptr,
    L,
    H,
    C,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_out_b,
    stride_out_h,
    stride_out_c,
    stride_out_q,
    stride_ddr_b,
    stride_ddr_l,
    stride_ddr_h,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    q_offs = tl.arange(0, BLOCK_Q)
    t_offs = pid_c * Q + q_offs
    out_mask = q_offs < Q
    valid_mask = out_mask & (t_offs < L)

    base_off = b * stride_out_b + h * stride_out_h + pid_c * stride_out_c + q_offs * stride_out_q
    ddA_cs = tl.load(ddA_cs_ptr + base_off, mask=out_mask, other=0.0)
    ddt_out = tl.load(ddt_out_ptr + base_off, mask=out_mask, other=0.0)
    dt_out = tl.load(dt_out_ptr + base_off, mask=out_mask, other=0.0)

    # Reverse cumsum: ddA[q] = sum_{j=q}^{Q-1} ddA_cs[j]
    total_ddA = tl.sum(ddA_cs, axis=0)
    prefix_ddA = tl.cumsum(ddA_cs, axis=0)
    ddA_rev = total_ddA - prefix_ddA + ddA_cs

    A_val = tl.load(A_ptr + h).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)

    dA_part = tl.sum(tl.where(valid_mask, ddA_rev * dt_out, 0.0), axis=0)
    tl.atomic_add(dA_ptr + h, dA_part)

    ddt_clamped = ddt_out + ddA_rev * A_val

    dt_raw = tl.load(
        dt_raw_ptr + b * stride_dt_b + t_offs * stride_dt_l + h * stride_dt_h,
        mask=valid_mask,
        other=0.0,
    ).to(tl.float32)
    dt_pre = dt_raw + dt_bias
    if DT_SOFTPLUS:  # noqa: SIM108
        dt_sp = tl.where(dt_pre > 20.0, dt_pre, tl.log(1.0 + tl.exp(dt_pre)))
    else:
        dt_sp = dt_pre

    # Match torch.clamp backward (gradient passes when dt_min <= dt_sp <= dt_max)
    in_bounds = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_sp = tl.where(valid_mask & in_bounds, ddt_clamped, 0.0)
    if DT_SOFTPLUS:  # noqa: SIM108
        ddt_pre = ddt_sp * tl.sigmoid(dt_pre)
    else:
        ddt_pre = ddt_sp

    tl.store(
        ddt_raw_ptr + b * stride_ddr_b + t_offs * stride_ddr_l + h * stride_ddr_h,
        ddt_pre,
        mask=valid_mask,
    )
    tl.atomic_add(ddt_bias_ptr + h, tl.sum(ddt_pre, axis=0))


def _bmm_cb_fwd(C_in: torch.Tensor, B_in: torch.Tensor, Q: int) -> torch.Tensor:
    B_sz, L, G, N = B_in.shape
    C_chunks = math.ceil(L / Q)
    CB = torch.empty((B_sz, C_chunks, G, Q, Q), device=B_in.device, dtype=torch.float32)
    BLOCK_M = min(64, triton.next_power_of_2(Q))
    BLOCK_N = min(64, triton.next_power_of_2(Q))
    BLOCK_K = min(64, triton.next_power_of_2(N))
    grid = (B_sz * C_chunks * G, triton.cdiv(Q, BLOCK_M), triton.cdiv(Q, BLOCK_N))
    _bmm_cb_fwd_kernel[grid](
        C_in,
        B_in,
        CB,
        L,
        G,
        C_chunks,
        N,
        C_in.stride(0),
        C_in.stride(1),
        C_in.stride(2),
        C_in.stride(3),
        B_in.stride(0),
        B_in.stride(1),
        B_in.stride(2),
        B_in.stride(3),
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        Q=Q,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    return CB


class _Mamba2ChunkScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_states: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B_sz, L, H, P = u.shape
        G, N = B_in.shape[2], B_in.shape[3]
        HPG = H // G
        Q = chunk_size
        C_chunks = math.ceil(L / Q)
        dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])

        # 1. Fused dt + dt_bias + softplus + clamp + cumsum(A * dt)
        dt_out = torch.empty((B_sz, H, C_chunks, Q), device=u.device, dtype=torch.float32)
        dA_cs = torch.empty((B_sz, H, C_chunks, Q), device=u.device, dtype=torch.float32)
        BLOCK_Q_CS = triton.next_power_of_2(Q)
        _chunk_cumsum_fwd_kernel[(B_sz * H, C_chunks)](
            dt,
            A,
            dt_bias,
            dt_out,
            dA_cs,
            L,
            H,
            C_chunks,
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            dt_min,
            dt_max,
            DT_SOFTPLUS=dt_softplus,
            DT_IS_BF16=(dt.dtype == torch.bfloat16),
            Q=Q,
            BLOCK_Q=BLOCK_Q_CS,
        )

        # 2. Fused chunk_state (no x_decay materialization)
        states_raw = torch.empty((B_sz, C_chunks, H, P, N), device=u.device, dtype=torch.float32)
        BP_S = min(64, triton.next_power_of_2(P))
        BN_S = min(64, triton.next_power_of_2(N))
        BQ_S = min(64, triton.next_power_of_2(Q))
        _chunk_state_fwd_kernel[(B_sz * C_chunks * H, triton.cdiv(P, BP_S), triton.cdiv(N, BN_S))](
            u,
            B_in,
            dt_out,
            dA_cs,
            states_raw,
            L,
            H,
            C_chunks,
            P,
            N,
            HPG,
            u.stride(0),
            u.stride(1),
            u.stride(2),
            u.stride(3),
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            states_raw.stride(0),
            states_raw.stride(1),
            states_raw.stride(2),
            states_raw.stride(3),
            states_raw.stride(4),
            USE_DT_AND_DECAY_TO_END=True,
            Q=Q,
            BLOCK_P=BP_S,
            BLOCK_N=BN_S,
            BLOCK_Q=BQ_S,
        )

        # 3. O(C) sequential state passing
        states = torch.empty((B_sz, C_chunks, H, P, N), device=u.device, dtype=torch.float32)
        final_state = torch.empty((B_sz, H, P, N), device=u.device, dtype=torch.float32)
        has_init = initial_states is not None
        init_contig = initial_states.contiguous() if has_init else states
        D_PN = P * N
        BLOCK_D = min(1024, triton.next_power_of_2(D_PN))
        _state_passing_fwd_kernel[(B_sz * H, triton.cdiv(D_PN, BLOCK_D))](
            states_raw,
            dA_cs,
            init_contig,
            states,
            final_state,
            H,
            C_chunks,
            D_PN,
            states_raw.stride(0),
            states_raw.stride(1),
            states_raw.stride(2),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            final_state.stride(0),
            final_state.stride(1),
            init_contig.stride(0) if has_init else 0,
            init_contig.stride(1) if has_init else 0,
            dA_cs.stride(0),
            dA_cs.stride(1),
            dA_cs.stride(2),
            dA_cs.stride(3),
            Q=Q,
            HAS_INIT=has_init,
            BLOCK_D=BLOCK_D,
        )
        del states_raw

        # 4. Group-shared lower-triangular CB = C @ B^T
        CB = _bmm_cb_fwd(C_in, B_in, Q)

        # 5. Fused chunk_scan (off-diag + diag + D*u)
        out = torch.empty((B_sz, L, H, P), device=u.device, dtype=torch.float32)
        BM_O = min(64, triton.next_power_of_2(Q))
        BP_O = min(64, triton.next_power_of_2(P))
        BK_O = min(32, triton.next_power_of_2(Q))
        BN_O = min(64, triton.next_power_of_2(N))
        _chunk_scan_fwd_kernel[(B_sz * C_chunks * H, triton.cdiv(Q, BM_O), triton.cdiv(P, BP_O))](
            CB,
            u,
            dt_out,
            dA_cs,
            C_in,
            states,
            D,
            out,
            L,
            H,
            C_chunks,
            P,
            N,
            HPG,
            CB.stride(0),
            CB.stride(1),
            CB.stride(2),
            CB.stride(3),
            CB.stride(4),
            u.stride(0),
            u.stride(1),
            u.stride(2),
            u.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            Q=Q,
            BLOCK_M=BM_O,
            BLOCK_P=BP_O,
            BLOCK_K=BK_O,
            BLOCK_N=BN_O,
        )

        ctx.save_for_backward(u, dt, A, B_in, C_in, D, dt_bias, dt_out, dA_cs, states, CB)
        ctx.has_init = has_init
        ctx.init_dtype = initial_states.dtype if has_init else None
        ctx.chunk_size = Q
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = (dt_min, dt_max)
        return out, final_state

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dfinal_state: torch.Tensor | None):
        u, dt, A, B_in, C_in, D, dt_bias, dt_out, dA_cs, states, CB = ctx.saved_tensors
        B_sz, L, H, P = u.shape
        G, N = B_in.shape[2], B_in.shape[3]
        HPG = H // G
        Q = ctx.chunk_size
        C_chunks = math.ceil(L / Q)
        dt_min, dt_max = ctx.dt_limit

        # 1. dstates_yoff[b, c, h, p, n] = sum_l (dout[l, p] * exp(dA_cs[l])) * C[l, n]
        dstates_yoff = torch.empty((B_sz, C_chunks, H, P, N), device=u.device, dtype=torch.float32)
        BP_S = min(64, triton.next_power_of_2(P))
        BN_S = min(64, triton.next_power_of_2(N))
        BQ_S = min(64, triton.next_power_of_2(Q))
        _chunk_state_fwd_kernel[(B_sz * C_chunks * H, triton.cdiv(P, BP_S), triton.cdiv(N, BN_S))](
            dout,
            C_in,
            dt_out,
            dA_cs,
            dstates_yoff,
            L,
            H,
            C_chunks,
            P,
            N,
            HPG,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            dstates_yoff.stride(0),
            dstates_yoff.stride(1),
            dstates_yoff.stride(2),
            dstates_yoff.stride(3),
            dstates_yoff.stride(4),
            USE_DT_AND_DECAY_TO_END=False,
            Q=Q,
            BLOCK_P=BP_S,
            BLOCK_N=BN_S,
            BLOCK_Q=BQ_S,
        )

        # 2. Reverse O(C) state passing
        dstates_raw = torch.empty_like(dstates_yoff)
        ddA_cs = torch.zeros_like(dA_cs)
        ddt_out = torch.zeros_like(dt_out)
        has_dfinal = dfinal_state is not None
        dfinal_contig = dfinal_state.contiguous() if has_dfinal else states
        dinit = torch.empty((B_sz, H, P, N), device=u.device, dtype=torch.float32) if ctx.has_init else states
        D_PN = P * N
        BLOCK_D = min(1024, triton.next_power_of_2(D_PN))
        ddA_chunk = torch.zeros((B_sz, H, C_chunks), device=u.device, dtype=torch.float32)
        _state_passing_bwd_kernel[(B_sz * H, triton.cdiv(D_PN, BLOCK_D))](
            states,
            dstates_yoff,
            dA_cs,
            dfinal_contig,
            dstates_raw,
            dinit,
            ddA_chunk,
            H,
            C_chunks,
            D_PN,
            states.stride(0),
            states.stride(1),
            states.stride(2),
            dstates_yoff.stride(0),
            dstates_yoff.stride(1),
            dstates_yoff.stride(2),
            dstates_raw.stride(0),
            dstates_raw.stride(1),
            dstates_raw.stride(2),
            dfinal_contig.stride(0) if has_dfinal else 0,
            dfinal_contig.stride(1) if has_dfinal else 0,
            dinit.stride(0) if ctx.has_init else 0,
            dinit.stride(1) if ctx.has_init else 0,
            dA_cs.stride(0),
            dA_cs.stride(1),
            dA_cs.stride(2),
            dA_cs.stride(3),
            ddA_chunk.stride(0),
            ddA_chunk.stride(1),
            ddA_chunk.stride(2),
            Q=Q,
            HAS_DFINAL=has_dfinal,
            HAS_INIT=ctx.has_init,
            BLOCK_D=BLOCK_D,
        )
        del dstates_yoff
        ddA_cs[:, :, :, Q - 1] += ddA_chunk
        del ddA_chunk

        # 3. dC_yoff + ddA_cs_yoff (group-level grid: zero dC atomics)
        dC = torch.empty((B_sz, L, G, N), device=u.device, dtype=torch.float32)
        BM_C = min(64, triton.next_power_of_2(Q))
        BN_C = min(64, triton.next_power_of_2(N))
        BP_C = min(64, triton.next_power_of_2(P))
        _dC_yoff_ddA_kernel[(B_sz * C_chunks * G, triton.cdiv(Q, BM_C), triton.cdiv(N, BN_C))](
            dout,
            states,
            C_in,
            dA_cs,
            dC,
            ddA_cs,
            L,
            G,
            C_chunks,
            P,
            N,
            HPG,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            dA_cs.stride(0),
            dA_cs.stride(1),
            dA_cs.stride(2),
            dA_cs.stride(3),
            dC.stride(0),
            dC.stride(1),
            dC.stride(2),
            dC.stride(3),
            Q=Q,
            BLOCK_M=BM_C,
            BLOCK_N=BN_C,
            BLOCK_P=BP_C,
        )

        # 4. dB_state (group-level grid: zero dB atomics)
        dB = torch.empty((B_sz, L, G, N), device=u.device, dtype=torch.float32)
        _dB_state_kernel[(B_sz * C_chunks * G, triton.cdiv(Q, BM_C), triton.cdiv(N, BN_C))](
            u,
            dstates_raw,
            dt_out,
            dA_cs,
            dB,
            L,
            G,
            C_chunks,
            P,
            N,
            HPG,
            u.stride(0),
            u.stride(1),
            u.stride(2),
            u.stride(3),
            dstates_raw.stride(0),
            dstates_raw.stride(1),
            dstates_raw.stride(2),
            dstates_raw.stride(3),
            dstates_raw.stride(4),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            dB.stride(0),
            dB.stride(1),
            dB.stride(2),
            dB.stride(3),
            Q=Q,
            BLOCK_M=BM_C,
            BLOCK_N=BN_C,
            BLOCK_P=BP_C,
        )

        # 5. Diagonal dCB, ddA_cs_diag, ddt_diag (group-level grid: zero dCB atomics)
        dCB = torch.zeros_like(CB)
        BM_D = min(64, triton.next_power_of_2(Q))
        BN_D = min(64, triton.next_power_of_2(Q))
        BP_D = min(64, triton.next_power_of_2(P))
        _dCB_ddA_ddt_diag_kernel[(B_sz * C_chunks * G, triton.cdiv(Q, BM_D), triton.cdiv(Q, BN_D))](
            dout,
            u,
            CB,
            dt_out,
            dA_cs,
            dCB,
            ddA_cs,
            ddt_out,
            L,
            G,
            C_chunks,
            P,
            HPG,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            u.stride(0),
            u.stride(1),
            u.stride(2),
            u.stride(3),
            CB.stride(0),
            CB.stride(1),
            CB.stride(2),
            CB.stride(3),
            CB.stride(4),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            Q=Q,
            BLOCK_M=BM_D,
            BLOCK_N=BN_D,
            BLOCK_P=BP_D,
        )

        # 6. dC_diag = dCB @ B and dB_diag = dCB^T @ C (group-level tiny bmm)
        pad = C_chunks * Q - L
        B_f = B_in.float()
        C_f = C_in.float()
        if pad > 0:
            B_f = torch.nn.functional.pad(B_f, (0, 0, 0, 0, 0, pad))
            C_f = torch.nn.functional.pad(C_f, (0, 0, 0, 0, 0, pad))
        # [B, C, G, Q, N] -> [B*C*G, Q, N]
        B_grp = B_f.view(B_sz, C_chunks, Q, G, N).transpose(2, 3).reshape(B_sz * C_chunks * G, Q, N)
        C_grp = C_f.view(B_sz, C_chunks, Q, G, N).transpose(2, 3).reshape(B_sz * C_chunks * G, Q, N)
        dCB_flat = dCB.view(B_sz * C_chunks * G, Q, Q)
        dC_diag = torch.bmm(dCB_flat, B_grp).view(B_sz, C_chunks, G, Q, N).transpose(2, 3).reshape(B_sz, C_chunks * Q, G, N)
        dB_diag = torch.bmm(dCB_flat.transpose(1, 2), C_grp).view(B_sz, C_chunks, G, Q, N).transpose(2, 3).reshape(B_sz, C_chunks * Q, G, N)
        if pad > 0:
            dC_diag = dC_diag[:, :L]
            dB_diag = dB_diag[:, :L]
        dC.add_(dC_diag)
        dB.add_(dB_diag)
        del dCB, dCB_flat, B_grp, C_grp, dC_diag, dB_diag

        # 7. Fused du (diag + state + residual), dD, and state contributions to ddt_out / ddA_cs
        du = torch.empty((B_sz, L, H, P), device=u.device, dtype=torch.float32)
        dD = torch.zeros((H,), device=u.device, dtype=torch.float32)
        BS_U = min(64, triton.next_power_of_2(Q))
        BP_U = min(64, triton.next_power_of_2(P))
        BL_U = min(32, triton.next_power_of_2(Q))
        BN_U = min(64, triton.next_power_of_2(N))
        _du_dD_state_bwd_kernel[(B_sz * C_chunks * H, triton.cdiv(Q, BS_U), triton.cdiv(P, BP_U))](
            CB,
            dout,
            u,
            B_in,
            dstates_raw,
            dt_out,
            dA_cs,
            D,
            du,
            dD,
            ddt_out,
            ddA_cs,
            L,
            H,
            C_chunks,
            P,
            N,
            HPG,
            CB.stride(0),
            CB.stride(1),
            CB.stride(2),
            CB.stride(3),
            CB.stride(4),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            u.stride(0),
            u.stride(1),
            u.stride(2),
            u.stride(3),
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            dstates_raw.stride(0),
            dstates_raw.stride(1),
            dstates_raw.stride(2),
            dstates_raw.stride(3),
            dstates_raw.stride(4),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            du.stride(0),
            du.stride(1),
            du.stride(2),
            du.stride(3),
            Q=Q,
            BLOCK_S=BS_U,
            BLOCK_P=BP_U,
            BLOCK_L=BL_U,
            BLOCK_N=BN_U,
        )
        del dstates_raw

        # 8. Reverse cumsum -> dA, ddt_raw, ddt_bias
        ddt_raw = torch.empty((B_sz, L, H), device=u.device, dtype=torch.float32)
        dA = torch.zeros((H,), device=u.device, dtype=torch.float32)
        ddt_bias = torch.zeros((H,), device=u.device, dtype=torch.float32)
        BLOCK_Q_CS = triton.next_power_of_2(Q)
        _chunk_cumsum_bwd_kernel[(B_sz * H, C_chunks)](
            dt,
            dt_out,
            A,
            dt_bias,
            ddt_out,
            ddA_cs,
            ddt_raw,
            dA,
            ddt_bias,
            L,
            H,
            C_chunks,
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            ddt_raw.stride(0),
            ddt_raw.stride(1),
            ddt_raw.stride(2),
            dt_min,
            dt_max,
            DT_SOFTPLUS=ctx.dt_softplus,
            Q=Q,
            BLOCK_Q=BLOCK_Q_CS,
        )

        return (
            du.to(u.dtype),
            ddt_raw.to(dt.dtype),
            dA.to(A.dtype),
            dB.to(B_in.dtype),
            dC.to(C_in.dtype),
            dD.to(D.dtype),
            ddt_bias.to(dt_bias.dtype),
            dinit.to(ctx.init_dtype) if ctx.has_init else None,
            None,
            None,
            None,
        )


def triton_grouped_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA Triton implementation of ``_grouped_chunk_scan``."""
    return _Mamba2ChunkScanFunction.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        chunk_size,
        dt_softplus,
        dt_limit,
    )
