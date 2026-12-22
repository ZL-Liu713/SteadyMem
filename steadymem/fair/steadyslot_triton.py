"""Fused Triton single-token decode kernel for SteadySlot (bf16 / fp32).

Computes exact unified softmax readout for T=1 streaming decode over:
    [ M timeless persistent slots | L_prev previous chunk | L_cur current chunk ]
in ONE single CUDA kernel launch per SteadySlot layer, with:
  - Zero torch.cat allocations
  - Zero intermediate [B, H, 1, M + 2C] score tensors in HBM
  - Exact fp32 online FlashDecoding softmax accumulation (matching eager reference <= 1e-5 fp32, <= 3e-3 bf16)
  - Fused unoccupied-slot bias (1 - slot_p) * empty_bias (+ optional v4 bounded log-age B_ver)
  - Fused per-head local log-distance bias -slope * log1p(dist) on [prev | cur]
"""
from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _steadyslot_decode_kernel(
        Q_ptr,          # [B, H, D]
        SK_ptr,         # [B, H, M, D] (raw fp32 slot keys; unit-RMS normalized in registers)
        SV_ptr,         # [B, H, M, D] (fp32 slot values)
        SP_ptr,         # [B, H, M] (fp32)
        ST_ptr,         # [B, H, M] (fp32, unused if not HAS_VER)
        PK_ptr,         # [B, H, C, D]
        PV_ptr,         # [B, H, C, D]
        CK_ptr,         # [B, H, C, D]
        CV_ptr,         # [B, H, C, D]
        OUT_ptr,        # [B, H, D]
        RSCALE_ptr,     # [H] (fp32)
        EB_ptr,         # [H] (fp32)
        SLOPE_ptr,      # [H] (fp32)
        LAM_ptr,        # [H] (fp32, unused if not HAS_VER)
        RPOS_ptr,       # [1] (fp32, scalar read_chunk_pos, unused if not HAS_VER)
        L_prev,         # int32 runtime (0 or C)
        L_cur,          # int32 runtime (1 .. C)
        stride_q_bh,
        stride_sk_bh, stride_sk_m,
        stride_sv_bh, stride_sv_m,
        stride_sp_bh, stride_sp_m,
        stride_st_bh, stride_st_m,
        stride_pk_bh, stride_pk_c,
        stride_pv_bh, stride_pv_c,
        stride_ck_bh, stride_ck_c,
        stride_cv_bh, stride_cv_c,
        stride_o_bh,
        H: tl.constexpr,
        M: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_LOCAL_BIAS: tl.constexpr,
        HAS_VER: tl.constexpr,
    ):
        bh = tl.program_id(0)
        h = bh % H

        offs_d = tl.arange(0, D)
        offs_n = tl.arange(0, BLOCK_N)

        r_scale = tl.load(RSCALE_ptr + h)
        q_vec = tl.load(Q_ptr + bh * stride_q_bh + offs_d).to(tl.float32) * r_scale

        m_i = -float('inf')
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)

        # ---- 1. Persistent Timeless Slots [0 .. M-1] ----
        if M > 0:
            eb = tl.load(EB_ptr + h)
            if HAS_VER:
                lam = tl.load(LAM_ptr + h)
                rpos = tl.load(RPOS_ptr)
            for start in range(0, M, BLOCK_N):
                n_idx = start + offs_n
                n_mask = n_idx < M
                sk_ptrs = SK_ptr + bh * stride_sk_bh + n_idx[:, None] * stride_sk_m + offs_d[None, :]
                sv_ptrs = SV_ptr + bh * stride_sv_bh + n_idx[:, None] * stride_sv_m + offs_d[None, :]
                k_tile = tl.load(sk_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                k_rms = tl.rsqrt(tl.sum(k_tile * k_tile, axis=1) * (1.0 / D) + 1e-6)
                k_tile = k_tile * k_rms[:, None]
                v_tile = tl.load(sv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                p_tile = tl.load(SP_ptr + bh * stride_sp_bh + n_idx * stride_sp_m, mask=n_mask, other=0.0).to(tl.float32)

                scores = tl.sum(k_tile * q_vec[None, :], axis=1) + (1.0 - p_tile) * eb
                if HAS_VER:
                    t_tile = tl.load(ST_ptr + bh * stride_st_bh + n_idx * stride_st_m, mask=n_mask, other=0.0).to(tl.float32)
                    p_safe = tl.maximum(p_tile, 1e-4)
                    age = tl.maximum(rpos - t_tile / p_safe, 0.0)
                    scores = scores + lam * p_tile / (1.0 + tl.log(1.0 + age))
                scores = tl.where(n_mask, scores, -float('inf'))

                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p_exp = tl.exp(scores - m_new)
                l_i = l_i * alpha + tl.sum(p_exp, axis=0)
                acc = acc * alpha + tl.sum(p_exp[:, None] * v_tile, axis=0)
                m_i = m_new

        slope = tl.load(SLOPE_ptr + h) if USE_LOCAL_BIAS else 0.0

        # ---- 2. Previous Chunk [0 .. L_prev-1] ----
        if L_prev > 0:
            total_pos = L_prev + L_cur - 1
            for start in range(0, C, BLOCK_N):
                n_idx = start + offs_n
                n_mask = n_idx < L_prev
                pk_ptrs = PK_ptr + bh * stride_pk_bh + n_idx[:, None] * stride_pk_c + offs_d[None, :]
                pv_ptrs = PV_ptr + bh * stride_pv_bh + n_idx[:, None] * stride_pv_c + offs_d[None, :]
                k_tile = tl.load(pk_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                v_tile = tl.load(pv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                scores = tl.sum(k_tile * q_vec[None, :], axis=1)
                if USE_LOCAL_BIAS:
                    dist = (total_pos - n_idx).to(tl.float32)
                    dist = tl.maximum(dist, 0.0)
                    scores = scores - slope * tl.log(1.0 + dist)
                scores = tl.where(n_mask, scores, -float('inf'))

                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p_exp = tl.exp(scores - m_new)
                l_i = l_i * alpha + tl.sum(p_exp, axis=0)
                acc = acc * alpha + tl.sum(p_exp[:, None] * v_tile, axis=0)
                m_i = m_new

        # ---- 3. Current Chunk [0 .. L_cur-1] ----
        cur_pos = L_cur - 1
        for start in range(0, C, BLOCK_N):
            if start < L_cur:
                n_idx = start + offs_n
                n_mask = n_idx < L_cur
                ck_ptrs = CK_ptr + bh * stride_ck_bh + n_idx[:, None] * stride_ck_c + offs_d[None, :]
                cv_ptrs = CV_ptr + bh * stride_cv_bh + n_idx[:, None] * stride_cv_c + offs_d[None, :]
                k_tile = tl.load(ck_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                v_tile = tl.load(cv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                scores = tl.sum(k_tile * q_vec[None, :], axis=1)
                if USE_LOCAL_BIAS:
                    dist = (cur_pos - n_idx).to(tl.float32)
                    dist = tl.maximum(dist, 0.0)
                    scores = scores - slope * tl.log(1.0 + dist)
                scores = tl.where(n_mask, scores, -float('inf'))

                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p_exp = tl.exp(scores - m_new)
                l_i = l_i * alpha + tl.sum(p_exp, axis=0)
                acc = acc * alpha + tl.sum(p_exp[:, None] * v_tile, axis=0)
                m_i = m_new

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(OUT_ptr + bh * stride_o_bh + offs_d, out.to(OUT_ptr.dtype.element_ty))


def steadyslot_decode_triton(
    q: torch.Tensor,            # [B, H, D]
    slot_k: torch.Tensor,       # [B, H, M, D] (fp32; unit-RMS normalized in registers)
    slot_v: torch.Tensor,       # [B, H, M, D] (fp32)
    sp: torch.Tensor,           # [B, H, M] (fp32)
    prev_k: torch.Tensor,       # [B, H, C, D]
    prev_v: torch.Tensor,       # [B, H, C, D]
    l_prev: int,
    cur_k: torch.Tensor,        # [B, H, C, D]
    cur_v: torch.Tensor,        # [B, H, C, D]
    l_cur: int,
    r_scale: torch.Tensor,      # [H] (fp32)
    eb: torch.Tensor,           # [H] (fp32)
    slope: Optional[torch.Tensor],  # [H] (fp32) or None
    slot_t: Optional[torch.Tensor] = None,          # [B, H, M] (fp32)
    lam: Optional[torch.Tensor] = None,             # [H] (fp32)
    read_chunk_pos: Optional[torch.Tensor] = None,  # [1] (fp32)
) -> torch.Tensor:
    """Launch fused Triton single-token decode kernel; returns [B, H, D] in q.dtype."""
    assert HAS_TRITON and q.is_cuda
    B, H, D = q.shape
    M = slot_k.shape[2]
    C = cur_k.shape[2]
    assert (D & (D - 1)) == 0 and D <= 256, f'head_dim must be power of 2 <= 256, got {D}'

    q_c = q if q.is_contiguous() else q.contiguous()
    sk_c = slot_k if slot_k.is_contiguous() else slot_k.contiguous()
    sv_c = slot_v if slot_v.is_contiguous() else slot_v.contiguous()
    sp_c = sp if sp.is_contiguous() else sp.contiguous()
    pk_c = prev_k if prev_k.is_contiguous() else prev_k.contiguous()
    pv_c = prev_v if prev_v.is_contiguous() else prev_v.contiguous()
    ck_c = cur_k if cur_k.is_contiguous() else cur_k.contiguous()
    cv_c = cur_v if cur_v.is_contiguous() else cur_v.contiguous()
    out = torch.empty_like(q_c)
    has_ver = (slot_t is not None and lam is not None and read_chunk_pos is not None)
    use_local = (slope is not None)

    dummy = r_scale
    st_t = (slot_t if slot_t.is_contiguous() else slot_t.contiguous()) if has_ver else dummy
    lam_t = lam if has_ver else dummy
    rpos_t = read_chunk_pos.reshape(1) if has_ver else dummy
    slope_t = slope if use_local else dummy

    sk_bh = sk_c.stride(1) if M > 0 else 0
    sk_m = sk_c.stride(2) if M > 0 else 0
    sv_bh = sv_c.stride(1) if M > 0 else 0
    sv_m = sv_c.stride(2) if M > 0 else 0
    sp_bh = sp_c.stride(1) if M > 0 else 0
    sp_m = sp_c.stride(2) if M > 0 else 0
    st_bh = st_t.stride(1) if has_ver else 0
    st_m = st_t.stride(2) if has_ver else 0

    grid = (B * H,)
    _steadyslot_decode_kernel[grid](
        q_c, sk_c, sv_c, sp_c, st_t,
        pk_c, pv_c, ck_c, cv_c, out,
        r_scale, eb, slope_t, lam_t, rpos_t,
        int(l_prev), int(l_cur),
        q_c.stride(1),
        sk_bh, sk_m,
        sv_bh, sv_m,
        sp_bh, sp_m,
        st_bh, st_m,
        pk_c.stride(1), pk_c.stride(2),
        pv_c.stride(1), pv_c.stride(2),
        ck_c.stride(1), ck_c.stride(2),
        cv_c.stride(1), cv_c.stride(2),
        out.stride(1),
        H=H, M=M, C=C, D=D,
        BLOCK_N=64,
        USE_LOCAL_BIAS=use_local,
        HAS_VER=has_ver,
        num_warps=4,
    )
    return out
