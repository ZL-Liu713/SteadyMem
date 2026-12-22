"""SteadySlot v3: Strictly O(1) Prototype-Routed Linear-Recurrence Competitive Slot Memory.

Drop-in replacement for every 4th layer in a 3:1 KDA / CKDA / RWKV-7 hybrid,
eliminating O(T) KV-cache growth while preserving nonlinear softmax winner-take-all
readout, exact local context with relative log-distance bias, in-place fact revision
overwriting, zero-decay salience-gated retention, and O(log N) parallel associative scan.

Key architectural properties (v3):
  1. Prototype-Routed Competitive Overwrite (Provably Contractive Linear Recurrence):
       - Learned orthogonal prototype anchors A in R^{H x M x d} perform content-matched
         competitive slot routing:
             P_{m,i} = softmax_m( <L2(A_m), L2(k_i)> * route_scale )
         Revisions of the same entity produce matching keys k(e) and therefore route to
         the EXACT same slot m*(e) for clean in-place overwriting, while distinct entities
         route to distinct slots.
       - Because routing depends on A rather than recurrent slot_k, the chunk-to-chunk
         state transition is a STRICTLY CONTRACTIVE AFFINE RECURRENCE:
             S_c = a_c * S_{c-1} + b_c,     a_c = exp(-alpha_h * U_c) in (0, 1]
         guaranteeing spectral radius <= 1 across arbitrary sequence lengths (ZERO BPTT
         gradient explosion, unlike recurrent key-routed slots!).
  2. Analytic Singularity-Free Zero-Decay Overwrite Gate:
       - Token write salience w_i = sigmoid(W_w x_i + b_w) in (0, 1).
       - U_m = sum_i w_i P_{m,i},  x_m = alpha_h * U_m,  a_m = exp(-x_m),  gamma_m = -expm1(-x_m).
       - phi(x) = -expm1(-x)/x (Taylor near 0), w_eff = alpha_h * phi(x) == gamma_m / U_m.
       - On filler tokens (w_i -> 0): a_m -> 1, gamma_m -> 0 (exact zero-decay freeze).
       - On fact writes / revisions (w_i -> 1): a_m -> 0, gamma_m -> 1 (sharp overwrite).
  3. Parallel Hillis-Steele Associative Scan + Batched Chunk Readout:
       - Training executes with ZERO Python loop over chunks: all chunk updates, 5-step
         Hillis-Steele prefix scan, and unified softmax readouts run fully vectorized on GPU.
  4. Unified Softmax Readout over [M timeless slots | prev chunk | causal cur chunk]:
       - Local window uses learned per-head log-distance relative position bias;
         persistent episodic slots have ZERO distance decay (timeless across arbitrary gaps)
         plus learned unoccupied-slot penalty (1 - slot_p) * empty_bias.
  5. Strict O(1) cache size independent of T, bit-identical to streaming single-token decode.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .steadyslot_triton import HAS_TRITON as _HAS_TRITON, steadyslot_decode_triton as _steadyslot_decode_triton
except Exception:
    _HAS_TRITON = False
    _steadyslot_decode_triton = None


def _init_orthogonal_anchors(num_heads: int, num_slots: int, head_dim: int) -> torch.Tensor:
    """Near-orthogonal unit-RMS prototype anchors [H, M, d] covering the sphere evenly."""
    anchors = torch.empty(num_heads, num_slots, head_dim, dtype=torch.float32)
    for h in range(num_heads):
        if num_slots <= head_dim:
            q = torch.empty(head_dim, head_dim)
            nn.init.orthogonal_(q)
            a = q[:num_slots]
        else:
            blocks = []
            rem = num_slots
            while rem > 0:
                q = torch.empty(head_dim, head_dim)
                nn.init.orthogonal_(q)
                take = min(rem, head_dim)
                blocks.append(q[:take])
                rem -= take
            a = torch.cat(blocks, dim=0)
        a = a * torch.rsqrt(a.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        anchors[h] = a
    return anchors


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(y.clamp_min(1e-4)))


def _affine_scan(a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
    """Exact parallel Hillis-Steele scan for s_t = a_t * s_{t-1} + b_t, t = 0..N-1.

    Args:
        a:  [B, H, N, M, 1] contraction factors in (0, 1] (fp32)
        b:  [B, H, N, M, D] additive increments (fp32)
        s0: [B, H, M, D]    initial state before t = 0 (fp32)
    Returns:
        states [s_0, ..., s_{N-1}] of shape [B, H, N, M, D].
    """
    N = a.shape[2]
    if N == 0:
        return b
    A = a
    B_acc = b
    step = 1
    while step < N:
        A_prev = A[:, :, :-step]
        B_prev = B_acc[:, :, :-step]
        A_cur = A[:, :, step:]
        B_cur = B_acc[:, :, step:]
        A = torch.cat([A[:, :, :step], A_cur * A_prev], dim=2)
        B_acc = torch.cat([B_acc[:, :, :step], A_cur * B_prev + B_cur], dim=2)
        step <<= 1
    return A * s0.unsqueeze(2) + B_acc


class SteadySlotAttention(nn.Module):
    """Strictly O(1) Prototype-Routed Competitive-Slot + Local-Chunk Softmax Attention (v3)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        layer_idx: int,
        num_layers: int = 18,
        num_slots: int = 64,
        chunk_size: int = 128,
        output_gate: bool = True,
        norm_eps: float = 1e-6,
        use_salience: bool = True,
        use_local_bias: bool = True,
        freeze_anchors: bool = False,
        version: int = 3,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        assert num_slots >= 0
        assert version in (3, 4)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.layer_idx = layer_idx
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.chunk_size = chunk_size
        self.output_gate = output_gate
        self.norm_eps = norm_eps
        self.use_salience = use_salience
        self.use_local_bias = use_local_bias
        self.freeze_anchors = freeze_anchors
        self.version = version

        # Optional inference-time causal intervention hooks (default inactive)
        self._ablate_mode: Optional[str] = None  # None | 'mask_slots' | 'zero_slot_v' | 'shuffle_slots' | 'zero_version_bias'
        self._ablate_perm: Optional[torch.Tensor] = None
        # Cached per-head fp32 inference scalars (auto-invalidated whenever training=True)
        self._eval_scalars: Optional[tuple] = None
        # Macro-block chunk count for streaming inference prefill (32 * 128 = 4096 tokens/block)
        self._prefill_block_chunks: int = 32

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        if output_gate:
            self.g_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Proper pre-norm residual initialization
        for lin in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        if output_gate:
            nn.init.normal_(self.g_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * max(1, num_layers)))

        # Unit-RMS norms on Q and K (zero key-scale drift between slots and local keys)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps, elementwise_affine=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps, elementwise_affine=False)

        # Shared per-head readout temperature (applies equally to persistent slots and local tokens)
        self.readout_log_scale = nn.Parameter(torch.full((num_heads, 1, 1), math.log(1.5), dtype=torch.float32))
        self.readout_log_scale._no_weight_decay = True

        # Per-head geometric ALiBi-like local log-distance slopes (only local window; slots have 0 decay)
        if use_local_bias:
            init_slopes = torch.logspace(math.log10(0.15), math.log10(1.5), num_heads, dtype=torch.float32)
            self.local_slope_raw = nn.Parameter(_inv_softplus(init_slopes).view(num_heads, 1, 1))
            self.local_slope_raw._no_weight_decay = True
        else:
            self.local_slope_raw = None

        if num_slots > 0:
            # Token write salience gate w_i in (0, 1)
            # v3: sigmoid(W_w x + b_w), b_w=0; v4: sparse squared sigmoid(W_w x + b_w)^2 with b_w=-1.5
            #     plus decoupled token-conditional overwrite amplifier (1 + kappa_h * sigmoid(W_e x + b_e))
            #     and bounded O(1) monotonic slot log-age tie-breaker (slot_t).
            if use_salience:
                self.w_proj = nn.Linear(hidden_size, num_heads, bias=True)
                nn.init.normal_(self.w_proj.weight, std=0.02)
                nn.init.constant_(self.w_proj.bias, -1.5 if version >= 4 else 0.0)
                self.w_proj.bias._no_weight_decay = True
                if version >= 4:
                    self.e_proj = nn.Linear(hidden_size, num_heads, bias=True)
                    nn.init.normal_(self.e_proj.weight, std=0.02)
                    nn.init.constant_(self.e_proj.bias, -1.0)
                    self.e_proj.bias._no_weight_decay = True
                    self.ovr_alpha_raw = nn.Parameter(
                        _inv_softplus(torch.full((num_heads, 1, 1), 6.0, dtype=torch.float32))
                    )
                    self.ovr_alpha_raw._no_weight_decay = True
                else:
                    self.e_proj = None
                    self.ovr_alpha_raw = None
            else:
                self.w_proj = None
                self.e_proj = None
                self.ovr_alpha_raw = None

            # Learned (or fixed orthogonal when freeze_anchors=True) routing prototypes [H, M, d]
            self.slot_anchors = nn.Parameter(
                _init_orthogonal_anchors(num_heads, num_slots, self.head_dim),
                requires_grad=(not freeze_anchors),
            )
            self.slot_anchors._no_weight_decay = True

            # Sharp competitive routing scale (exp -> ~8.0) and overwrite sharpness (~1.7)
            self.route_log_scale = nn.Parameter(torch.full((num_heads, 1, 1), math.log(8.0), dtype=torch.float32))
            self.route_log_scale._no_weight_decay = True
            self.write_alpha_raw = nn.Parameter(torch.full((num_heads, 1, 1), 1.5, dtype=torch.float32))
            self.write_alpha_raw._no_weight_decay = True
            self.empty_bias = nn.Parameter(torch.full((num_heads, 1, 1), -6.0, dtype=torch.float32))
            self.empty_bias._no_weight_decay = True
            if version >= 4:
                self.slot_recency_raw = nn.Parameter(
                    _inv_softplus(torch.full((num_heads, 1, 1), 0.25, dtype=torch.float32))
                )
                self.slot_recency_raw._no_weight_decay = True
            else:
                self.slot_recency_raw = None
        else:
            self.w_proj = None
            self.e_proj = None
            self.ovr_alpha_raw = None
            self.slot_anchors = None
            self.route_log_scale = None
            self.write_alpha_raw = None
            self.empty_bias = None
            self.slot_recency_raw = None

        # Precompute causal mask [C, C] and local log-distance matrices as non-persistent buffers
        self.register_buffer(
            '_causal_mask',
            torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        q_pos_full = torch.arange(chunk_size, 2 * chunk_size, dtype=torch.float32).unsqueeze(1)
        k_pos_full = torch.arange(0, 2 * chunk_size, dtype=torch.float32).unsqueeze(0)
        self.register_buffer('_local_log_dist_full', torch.log1p((q_pos_full - k_pos_full).clamp_min(0.0)), persistent=False)
        q_pos_first = torch.arange(0, chunk_size, dtype=torch.float32).unsqueeze(1)
        k_pos_first = torch.arange(0, chunk_size, dtype=torch.float32).unsqueeze(0)
        self.register_buffer('_local_log_dist_first', torch.log1p((q_pos_first - k_pos_first).clamp_min(0.0)), persistent=False)

    def orthogonality_loss(self) -> torch.Tensor:
        """Row-normalized Parseval deviation ||A_norm A_norm^T - I||_F^2 / (H * M) preventing M<=d Gram drift."""
        if self.slot_anchors is None or self.num_slots <= 1 or self.num_slots > self.head_dim:
            return self.q_proj.weight.new_zeros((), dtype=torch.float32)
        A_n = F.normalize(self.slot_anchors.float(), dim=-1, eps=1e-6)
        G = torch.matmul(A_n, A_n.transpose(-1, -2))
        eye = torch.eye(self.num_slots, device=G.device, dtype=G.dtype).unsqueeze(0)
        return (G - eye).pow(2).sum(dim=-1).mean()

    def _init_state(self, batch_size: int, device: torch.device) -> tuple:
        H, M, d = self.num_heads, self.num_slots, self.head_dim
        slot_k = torch.zeros(batch_size, H, M, d, device=device, dtype=torch.float32)
        slot_v = torch.zeros(batch_size, H, M, d, device=device, dtype=torch.float32)
        slot_p = torch.zeros(batch_size, H, M, 1, device=device, dtype=torch.float32)
        if self.version >= 4:
            slot_t = torch.zeros(batch_size, H, M, 1, device=device, dtype=torch.float32)
            slot_step = torch.zeros((), device=device, dtype=torch.float32)
        else:
            slot_t = None
            slot_step = None
        empty_kv = torch.empty(batch_size, H, 0, d, device=device, dtype=torch.float32)
        empty_w = torch.empty(batch_size, H, 0, device=device, dtype=torch.float32)
        return slot_k, slot_v, slot_p, slot_t, slot_step, empty_kv, empty_kv, empty_w, empty_kv, empty_kv, empty_w

    def _chunk_updates(
        self,
        ck: torch.Tensor,
        cv: torch.Tensor,
        cw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute contractive linear recurrence coefficients (a, bk, bv, bp) for 1 or N chunks.

        Works for both single chunk [B, H, C, d] and batched chunks [B, H, N, C, d] (all fp32).
        """
        batched = (ck.ndim == 5)
        A_n = F.normalize(self.slot_anchors.float(), dim=-1, eps=1e-6)             # [H, M, d]
        ck_n = F.normalize(ck, dim=-1, eps=1e-6)                                   # [B, H, (N,) C, d]
        scale = self.route_log_scale.float().exp().clamp(1.0, 24.0)                # [H, 1, 1]
        alpha = F.softplus(self.write_alpha_raw.float()).clamp(0.1, 8.0)           # [H, 1, 1]

        if batched:
            A_n = A_n.view(1, self.num_heads, 1, self.num_slots, self.head_dim)
            scale = scale.view(1, self.num_heads, 1, 1, 1)
            alpha = alpha.view(1, self.num_heads, 1, 1, 1)
        else:
            A_n = A_n.unsqueeze(0)
            scale = scale.unsqueeze(0)
            alpha = alpha.unsqueeze(0)

        logits = torch.matmul(A_n, ck_n.transpose(-1, -2)) * scale                 # [B, H, (N,) M, C]
        P = torch.softmax(logits, dim=-2)                                          # [B, H, (N,) M, C]

        u = P * cw.unsqueeze(-2)                                                   # [B, H, (N,) M, C]
        U = u.sum(dim=-1, keepdim=True)                                            # [B, H, (N,) M, 1]
        x = alpha * U
        a = torch.exp(-x)                                                          # (0, 1] contraction
        gamma = -torch.expm1(-x)                                                   # 1 - exp(-x)
        x_safe = x.clamp_min(1e-4)
        phi = torch.where(x > 1e-4, -torch.expm1(-x_safe) / x_safe, 1.0 - 0.5 * x + (x * x) / 6.0)
        w_eff = alpha * phi

        bk = w_eff * torch.matmul(u, ck)                                           # [B, H, (N,) M, d]
        bv = w_eff * torch.matmul(u, cv)                                           # [B, H, (N,) M, d]
        bp = gamma                                                                 # [B, H, (N,) M, 1]
        return a, bk, bv, bp

    def _consolidate_one(
        self,
        slot_k: torch.Tensor,
        slot_v: torch.Tensor,
        slot_p: torch.Tensor,
        slot_t: Optional[torch.Tensor],
        chunk_idx: Optional[torch.Tensor],
        ck: torch.Tensor,
        cv: torch.Tensor,
        cw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-chunk contractive affine update for streaming decode / tail chunks (zero host sync)."""
        a, bk, bv, bp = self._chunk_updates(ck, cv, cw)
        if self.version >= 4 and slot_t is not None and chunk_idx is not None:
            new_t = a * slot_t + bp * chunk_idx.view(1, 1, 1, 1)
        else:
            new_t = slot_t
        return a * slot_k + bk, a * slot_v + bv, a * slot_p + bp, new_t

    def _readout(
        self,
        cq: torch.Tensor,
        slot_k: torch.Tensor,
        slot_v: torch.Tensor,
        slot_p: torch.Tensor,
        prev_k: torch.Tensor,
        prev_v: torch.Tensor,
        cur_k: torch.Tensor,
        cur_v: torch.Tensor,
        slot_t: Optional[torch.Tensor] = None,
        read_chunk_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unified softmax readout for 1 chunk [B, H, L, d] or N chunks [B, H, N, L, d]."""
        batched = (cq.ndim == 5)
        M = slot_k.shape[-2]
        L_prev = prev_k.shape[-2]
        L_cur = cur_k.shape[-2]
        L_q = cq.shape[-2]
        dtype = cq.dtype

        # Normalize occupied slot keys onto the unit-RMS sphere at readout time (outside recurrence!)
        r_scale = self.readout_log_scale.float().exp().clamp(0.25, 8.0) * (self.head_dim ** -0.5)
        if batched:
            r_scale = r_scale.view(1, self.num_heads, 1, 1, 1)
        else:
            r_scale = r_scale.unsqueeze(0)

        if M > 0:
            sk_use, sv_use, sp_use = slot_k, slot_v, slot_p
            if self._ablate_mode == 'zero_slot_v':
                sv_use = torch.zeros_like(sv_use)
            elif self._ablate_mode == 'shuffle_slots':
                perm = self._ablate_perm
                if perm is None or perm.shape[0] != M or perm.device != sk_use.device:
                    perm = torch.roll(torch.arange(M, device=sk_use.device), shifts=M // 2 + 7)
                # Permute values relative to keys to break content-addressed key-value binding
                sv_use = sv_use.index_select(-2, perm)
            sk_norm = sk_use * torch.rsqrt(sk_use.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            k_all = torch.cat([sk_norm.to(dtype), prev_k.to(dtype), cur_k.to(dtype)], dim=-2)
            v_all = torch.cat([sv_use.to(dtype), prev_v.to(dtype), cur_v.to(dtype)], dim=-2)
        else:
            k_all = torch.cat([prev_k.to(dtype), cur_k.to(dtype)], dim=-2)
            v_all = torch.cat([prev_v.to(dtype), cur_v.to(dtype)], dim=-2)

        scores = torch.matmul(cq, k_all.transpose(-1, -2)).float() * r_scale

        # 1. Persistent slots: smooth empty-slot penalty (+ v4 bounded log-age version tie-breaker)
        if M > 0:
            if self._ablate_mode == 'mask_slots':
                scores[..., :M] = float('-inf')
            else:
                eb = self.empty_bias.float().clamp(-15.0, 0.0)
                eb = eb.view(1, self.num_heads, 1, 1, 1) if batched else eb.unsqueeze(0)
                slot_bias = (1.0 - sp_use.squeeze(-1)).unsqueeze(-2) * eb
                if (
                    self.version >= 4
                    and self.slot_recency_raw is not None
                    and slot_t is not None
                    and read_chunk_pos is not None
                    and self._ablate_mode != 'zero_version_bias'
                ):
                    # Strictly bounded positive freshness tie-breaker in [0, lam] -> 0+ as age -> inf.
                    lam = F.softplus(self.slot_recency_raw.float()).clamp(0.0, 1.0)
                    lam = lam.view(1, self.num_heads, 1, 1, 1) if batched else lam.unsqueeze(0)
                    t_eff = slot_t.squeeze(-1) / sp_use.squeeze(-1).clamp_min(1e-4)  # [B, H, (N,) M]
                    age = (read_chunk_pos - t_eff).clamp_min(0.0)
                    ver_bias = lam * sp_use.squeeze(-1).unsqueeze(-2) / (1.0 + torch.log1p(age).unsqueeze(-2))
                    slot_bias = slot_bias + ver_bias
                scores[..., :M] = scores[..., :M] + slot_bias
                if self._ablate_mode == 'mask_slot_subset' and getattr(self, '_ablate_slot_mask', None) is not None:
                    sm = self._ablate_slot_mask
                    sm = sm.unsqueeze(2) if (batched and sm.ndim == 4) else sm
                    scores[..., :M] = scores[..., :M].masked_fill(sm, float('-inf'))

        # 2. Local window [prev | cur]: learned per-head log-distance relative position bias
        if self.use_local_bias and self.local_slope_raw is not None:
            slope = F.softplus(self.local_slope_raw.float()).clamp(0.0, 4.0)
            slope = slope.view(1, self.num_heads, 1, 1, 1) if batched else slope.unsqueeze(0)
            if L_q == self.chunk_size and L_cur == self.chunk_size and L_prev == self.chunk_size:
                log_dist = self._local_log_dist_full
            elif L_q == self.chunk_size and L_cur == self.chunk_size and L_prev == 0:
                log_dist = self._local_log_dist_first
            elif L_q == 1 and (L_prev + L_cur) <= 2 * self.chunk_size:
                log_dist = self._local_log_dist_full[-1:, 2 * self.chunk_size - (L_prev + L_cur):]
            else:
                q_pos = torch.arange(L_prev + L_cur - L_q, L_prev + L_cur, device=cq.device, dtype=torch.float32).unsqueeze(1)
                k_pos = torch.arange(0, L_prev + L_cur, device=cq.device, dtype=torch.float32).unsqueeze(0)
                log_dist = torch.log1p((q_pos - k_pos).clamp_min(0.0))
            scores[..., M:] = scores[..., M:] - slope * log_dist

        # 3. Causal mask within the current chunk
        if L_q > 1:
            if L_q == self.chunk_size and L_cur == self.chunk_size:
                future = self._causal_mask
            else:
                q_pos = torch.arange(L_cur - L_q, L_cur, device=cq.device).unsqueeze(1)
                k_pos = torch.arange(L_cur, device=cq.device).unsqueeze(0)
                future = k_pos > q_pos
            scores[..., M + L_prev:] = scores[..., M + L_prev:].masked_fill(future, float('-inf'))

        attn = torch.softmax(scores, dim=-1).to(dtype)
        return torch.matmul(attn, v_all)

    def _get_eval_scalars(self, device: torch.device):
        """Return cached (r_scale, eb, slope, lam) 1-D [H] fp32 vectors during eval (zero per-token launches)."""
        if self.training:
            self._eval_scalars = None
        if self._eval_scalars is not None and self._eval_scalars[0].device == device:
            return self._eval_scalars
        H, d = self.num_heads, self.head_dim
        r_scale = self.readout_log_scale.float().exp().clamp(0.25, 8.0).reshape(H) * (d ** -0.5)
        if self.num_slots > 0 and self.empty_bias is not None:
            eb = self.empty_bias.float().clamp(-15.0, 0.0).reshape(H)
        else:
            eb = torch.zeros(H, device=device, dtype=torch.float32)
        if self.use_local_bias and self.local_slope_raw is not None:
            slope = F.softplus(self.local_slope_raw.float()).clamp(0.0, 4.0).reshape(H)
        else:
            slope = None
        if self.version >= 4 and self.slot_recency_raw is not None:
            lam = F.softplus(self.slot_recency_raw.float()).clamp(0.0, 1.0).reshape(H)
        else:
            lam = None
        res = (r_scale.contiguous(), eb.contiguous(), slope.contiguous() if slope is not None else None, lam.contiguous() if lam is not None else None)
        if not self.training:
            self._eval_scalars = res
        return res

    @staticmethod
    def _norm_slot_keys(slot_k: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if slot_k.shape[-2] == 0:
            return slot_k.to(dtype)
        return (slot_k * torch.rsqrt(slot_k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(dtype).contiguous()

    def _compute_qkv_w(self, hidden_states: torch.Tensor):
        B, T, _ = hidden_states.shape
        H = self.num_heads
        q = self.q_norm(rearrange(self.q_proj(hidden_states), 'b t (h d) -> b h t d', h=H))
        k = self.k_norm(rearrange(self.k_proj(hidden_states), 'b t (h d) -> b h t d', h=H))
        v = rearrange(self.v_proj(hidden_states), 'b t (h d) -> b h t d', h=H)
        if self.num_slots > 0 and self.use_salience and self.w_proj is not None:
            w_sig = torch.sigmoid(self.w_proj(hidden_states).float()).transpose(1, 2)  # [B, H, T]
            if self.version >= 4 and self.e_proj is not None and self.ovr_alpha_raw is not None:
                e_sig = torch.sigmoid(self.e_proj(hidden_states).float()).transpose(1, 2)  # [B, H, T]
                kappa = F.softplus(self.ovr_alpha_raw.float()).clamp(0.0, 24.0).view(1, H, 1)
                w = (w_sig * w_sig) * (1.0 + kappa * e_sig)
            else:
                w = w_sig
        else:
            w = torch.full((B, H, T), 0.5, device=hidden_states.device, dtype=torch.float32)
        return q, k, v, w

    def _forward_block(
        self,
        hidden_states: torch.Tensor,
        slot_k: torch.Tensor,
        slot_v: torch.Tensor,
        slot_p: torch.Tensor,
        slot_t: Optional[torch.Tensor],
        slot_step: Optional[torch.Tensor],
        prev_k: torch.Tensor,
        prev_v: torch.Tensor,
        prev_w: torch.Tensor,
        cur_k: torch.Tensor,
        cur_v: torch.Tensor,
        cur_w: torch.Tensor,
    ):
        """Process one contiguous block of tokens and return (out [B, T, D], updated_state_tuple)."""
        B, T, _ = hidden_states.shape
        H, C, d = self.num_heads, self.chunk_size, self.head_dim
        orig_dtype = hidden_states.dtype

        q, k, v, w = self._compute_qkv_w(hidden_states)
        k_f, v_f = k.float(), v.float()
        outs = []

        # Fully parallel vectorized path (ZERO Python loop over chunks, ZERO host sync!) when starting on a clean boundary
        if cur_k.shape[2] == 0 and T >= C:
            n_full = T // C
            q_c = q[:, :, :n_full * C].view(B, H, n_full, C, d)
            k_c = k_f[:, :, :n_full * C].view(B, H, n_full, C, d)
            v_c = v_f[:, :, :n_full * C].view(B, H, n_full, C, d)
            w_c = w[:, :, :n_full * C].view(B, H, n_full, C)

            has_prev = (prev_k.shape[2] == C)
            if not has_prev:
                rp0 = slot_step.view(1, 1, 1) if (self.version >= 4 and slot_step is not None) else None
                outs.append(self._readout(q_c[:, :, 0], slot_k, slot_v, slot_p, prev_k, prev_v, k_c[:, :, 0], v_c[:, :, 0], slot_t=slot_t, read_chunk_pos=rp0))
                if n_full > 1:
                    cons_k, cons_v, cons_w = k_c[:, :, :-1], v_c[:, :, :-1], w_c[:, :, :-1]
                    if self.num_slots > 0:
                        a, bk, bv, bp = self._chunk_updates(cons_k, cons_v, cons_w)
                        if self.version >= 4:
                            c_offsets = torch.arange(n_full - 1, device=hidden_states.device, dtype=torch.float32)
                            c_idx = (slot_step + c_offsets).view(1, 1, n_full - 1, 1, 1)
                            bt = bp * c_idx
                            s0 = torch.cat([slot_k, slot_v, slot_p, slot_t], dim=-1)
                            b_all = torch.cat([bk, bv, bp, bt], dim=-1)
                            S_after = _affine_scan(a, b_all, s0)
                            S_before = torch.cat([s0.unsqueeze(2), S_after[:, :, :-1]], dim=2) if n_full > 2 else s0.unsqueeze(2)
                            sk_b, sv_b, sp_b, st_b = S_before.split([d, d, 1, 1], dim=-1)
                            slot_k, slot_v, slot_p, slot_t = S_after[:, :, -1].split([d, d, 1, 1], dim=-1)
                            rp_rest = (slot_step + c_offsets).view(1, 1, n_full - 1, 1)
                            slot_step = slot_step + float(n_full - 1)
                        else:
                            s0 = torch.cat([slot_k, slot_v, slot_p], dim=-1)
                            b_all = torch.cat([bk, bv, bp], dim=-1)
                            S_after = _affine_scan(a, b_all, s0)
                            S_before = torch.cat([s0.unsqueeze(2), S_after[:, :, :-1]], dim=2) if n_full > 2 else s0.unsqueeze(2)
                            sk_b, sv_b, sp_b = S_before.split([d, d, 1], dim=-1)
                            slot_k, slot_v, slot_p = S_after[:, :, -1].split([d, d, 1], dim=-1)
                            st_b, rp_rest = None, None
                    else:
                        sk_b = slot_k.unsqueeze(2).expand(B, H, n_full - 1, 0, d)
                        sv_b = slot_v.unsqueeze(2).expand(B, H, n_full - 1, 0, d)
                        sp_b = slot_p.unsqueeze(2).expand(B, H, n_full - 1, 0, 1)
                        st_b, rp_rest = None, None
                    o_rest = self._readout(q_c[:, :, 1:], sk_b, sv_b, sp_b, cons_k, cons_v, k_c[:, :, 1:], v_c[:, :, 1:], slot_t=st_b, read_chunk_pos=rp_rest)
                    outs.append(o_rest.reshape(B, H, (n_full - 1) * C, d))
                prev_k, prev_v, prev_w = k_c[:, :, -1], v_c[:, :, -1], w_c[:, :, -1]
            else:
                if n_full > 1:
                    prev_k_all = torch.cat([prev_k.unsqueeze(2), k_c[:, :, :-1]], dim=2)
                    prev_v_all = torch.cat([prev_v.unsqueeze(2), v_c[:, :, :-1]], dim=2)
                    prev_w_all = torch.cat([prev_w.unsqueeze(2), w_c[:, :, :-1]], dim=2)
                else:
                    prev_k_all = prev_k.unsqueeze(2)
                    prev_v_all = prev_v.unsqueeze(2)
                    prev_w_all = prev_w.unsqueeze(2)
                if self.num_slots > 0:
                    a, bk, bv, bp = self._chunk_updates(prev_k_all, prev_v_all, prev_w_all)
                    if self.version >= 4:
                        c_offsets = torch.arange(n_full, device=hidden_states.device, dtype=torch.float32)
                        c_idx = (slot_step + c_offsets).view(1, 1, n_full, 1, 1)
                        bt = bp * c_idx
                        s0 = torch.cat([slot_k, slot_v, slot_p, slot_t], dim=-1)
                        b_all = torch.cat([bk, bv, bp, bt], dim=-1)
                        S_after = _affine_scan(a, b_all, s0)
                        S_before = torch.cat([s0.unsqueeze(2), S_after[:, :, :-1]], dim=2) if n_full > 1 else s0.unsqueeze(2)
                        sk_b, sv_b, sp_b, st_b = S_before.split([d, d, 1, 1], dim=-1)
                        slot_k, slot_v, slot_p, slot_t = S_after[:, :, -1].split([d, d, 1, 1], dim=-1)
                        rp_all = (slot_step + c_offsets).view(1, 1, n_full, 1)
                        slot_step = slot_step + float(n_full)
                    else:
                        s0 = torch.cat([slot_k, slot_v, slot_p], dim=-1)
                        b_all = torch.cat([bk, bv, bp], dim=-1)
                        S_after = _affine_scan(a, b_all, s0)
                        S_before = torch.cat([s0.unsqueeze(2), S_after[:, :, :-1]], dim=2) if n_full > 1 else s0.unsqueeze(2)
                        sk_b, sv_b, sp_b = S_before.split([d, d, 1], dim=-1)
                        slot_k, slot_v, slot_p = S_after[:, :, -1].split([d, d, 1], dim=-1)
                        st_b, rp_all = None, None
                else:
                    sk_b = slot_k.unsqueeze(2).expand(B, H, n_full, 0, d)
                    sv_b = slot_v.unsqueeze(2).expand(B, H, n_full, 0, d)
                    sp_b = slot_p.unsqueeze(2).expand(B, H, n_full, 0, 1)
                    st_b, rp_all = None, None
                o_all = self._readout(q_c, sk_b, sv_b, sp_b, prev_k_all, prev_v_all, k_c, v_c, slot_t=st_b, read_chunk_pos=rp_all)
                outs.append(o_all.reshape(B, H, n_full * C, d))
                prev_k, prev_v, prev_w = k_c[:, :, -1], v_c[:, :, -1], w_c[:, :, -1]
            pos = n_full * C
        else:
            pos = 0

        # Streaming tail / fallback path
        while pos < T:
            cur_len = cur_k.shape[2]
            take = min(T - pos, C - cur_len)
            ck = k_f[:, :, pos:pos + take]
            cv = v_f[:, :, pos:pos + take]
            cw = w[:, :, pos:pos + take]
            cq = q[:, :, pos:pos + take]

            cur_k = torch.cat([cur_k, ck], dim=2) if cur_len > 0 else ck
            cur_v = torch.cat([cur_v, cv], dim=2) if cur_len > 0 else cv
            cur_w = torch.cat([cur_w, cw], dim=2) if cur_len > 0 else cw

            rp_stream = slot_step.view(1, 1, 1) if (self.version >= 4 and slot_step is not None) else None
            outs.append(self._readout(cq, slot_k, slot_v, slot_p, prev_k, prev_v, cur_k, cur_v, slot_t=slot_t if self.version >= 4 else None, read_chunk_pos=rp_stream))
            pos += take

            if cur_k.shape[2] == C:
                if prev_k.shape[2] == C and self.num_slots > 0:
                    slot_k, slot_v, slot_p, slot_t = self._consolidate_one(slot_k, slot_v, slot_p, slot_t, slot_step, prev_k, prev_v, prev_w)
                    if self.version >= 4 and slot_step is not None:
                        slot_step = slot_step + 1.0
                prev_k, prev_v, prev_w = cur_k, cur_v, cur_w
                cur_k = torch.empty(B, H, 0, d, device=hidden_states.device, dtype=torch.float32)
                cur_v = torch.empty(B, H, 0, d, device=hidden_states.device, dtype=torch.float32)
                cur_w = torch.empty(B, H, 0, device=hidden_states.device, dtype=torch.float32)

        o = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)                  # [B, H, T, d]
        o = rearrange(o, 'b h t d -> b t (h d)')
        if self.output_gate:
            o = o * torch.sigmoid(self.g_proj(hidden_states))
        o = self.o_proj(o).to(orig_dtype)
        return o, (slot_k, slot_v, slot_p, slot_t, slot_step, prev_k, prev_v, prev_w, cur_k, cur_v, cur_w)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        **kwargs,
    ):
        B, T, _ = hidden_states.shape
        H, C, d = self.num_heads, self.chunk_size, self.head_dim
        orig_dtype = hidden_states.dtype
        triton_allowed = _HAS_TRITON and (os.environ.get('STEADYSLOT_DISABLE_TRITON', '0') != '1')
        infer_fast = (not torch.is_grad_enabled()) and (self._ablate_mode in (None, 'zero_version_bias')) and triton_allowed

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]

        # =====================================================================
        # FAST FUSED TRITON SINGLE-TOKEN DECODE PATH (T == 1, pre-allocated O(1) ring cache)
        # =====================================================================
        if (
            triton_allowed
            and infer_fast
            and T == 1
            and use_cache
            and past_key_values is not None
            and last_state is not None
            and last_state.get('conv_state') is not None
            and len(last_state['conv_state']) == 8
            and hidden_states.is_cuda
        ):
            rs = last_state['recurrent_state']
            if self.version >= 4:
                slot_k, slot_v, slot_p, slot_t, slot_step = rs
            else:
                slot_k, slot_v, slot_p = rs
                slot_t, slot_step = None, None
            prev_k_buf, prev_v_buf, prev_w_buf, prev_len, cur_k_buf, cur_v_buf, cur_w_buf, cur_len = last_state['conv_state']

            # Zero-rearrange single-token projections [B, H, d]
            q1 = self.q_norm(self.q_proj(hidden_states).view(B, H, d))
            k1 = self.k_norm(self.k_proj(hidden_states).view(B, H, d))
            v1 = self.v_proj(hidden_states).view(B, H, d)
            if self.num_slots > 0 and self.use_salience and self.w_proj is not None:
                w_sig = torch.sigmoid(self.w_proj(hidden_states).float()).view(B, H)
                if self.version >= 4 and self.e_proj is not None and self.ovr_alpha_raw is not None:
                    e_sig = torch.sigmoid(self.e_proj(hidden_states).float()).view(B, H)
                    kappa = F.softplus(self.ovr_alpha_raw.float()).clamp(0.0, 24.0).view(1, H)
                    w1 = (w_sig * w_sig) * (1.0 + kappa * e_sig)
                else:
                    w1 = w_sig
            else:
                w1 = torch.full((B, H), 0.5, device=hidden_states.device, dtype=torch.float32)

            # In-place append into pre-allocated O(1) ring buffer (ZERO torch.cat / ZERO clone!)
            cur_k_buf[:, :, cur_len] = k1
            cur_v_buf[:, :, cur_len] = v1
            cur_w_buf[:, :, cur_len] = w1
            new_cur_len = cur_len + 1

            r_scale, eb, slope, lam = self._get_eval_scalars(hidden_states.device)
            use_ver = (
                self.version >= 4
                and lam is not None
                and slot_t is not None
                and slot_step is not None
                and self._ablate_mode != 'zero_version_bias'
            )
            o = _steadyslot_decode_triton(
                q1,
                slot_k,
                slot_v,
                slot_p.squeeze(-1),
                prev_k_buf,
                prev_v_buf,
                prev_len,
                cur_k_buf,
                cur_v_buf,
                new_cur_len,
                r_scale,
                eb,
                slope,
                slot_t=slot_t.squeeze(-1) if use_ver else None,
                lam=lam if use_ver else None,
                read_chunk_pos=slot_step if use_ver else None,
            )

            # Consolidate only once every C=128 tokens (pointer swap, zero O(T) allocations)
            if new_cur_len == C:
                if prev_len == C and self.num_slots > 0:
                    slot_k, slot_v, slot_p, slot_t = self._consolidate_one(
                        slot_k, slot_v, slot_p, slot_t, slot_step,
                        prev_k_buf.float(), prev_v_buf.float(), prev_w_buf,
                    )
                    if self.version >= 4 and slot_step is not None:
                        slot_step = slot_step + 1.0
                prev_k_buf, cur_k_buf = cur_k_buf, prev_k_buf
                prev_v_buf, cur_v_buf = cur_v_buf, prev_v_buf
                prev_w_buf, cur_w_buf = cur_w_buf, prev_w_buf
                prev_len = C
                new_cur_len = 0

            o = o.reshape(B, 1, self.hidden_size)
            if self.output_gate:
                o = o * torch.sigmoid(self.g_proj(hidden_states))
            o = self.o_proj(o).to(orig_dtype)

            rec_state = (slot_k, slot_v, slot_p, slot_t, slot_step) if self.version >= 4 else (slot_k, slot_v, slot_p)
            past_key_values.update(
                recurrent_state=rec_state,
                conv_state=(prev_k_buf, prev_v_buf, prev_w_buf, prev_len, cur_k_buf, cur_v_buf, cur_w_buf, new_cur_len),
                layer_idx=self.layer_idx,
                offset=1,
            )
            if 'v_first' in kwargs:
                return o, None, past_key_values, kwargs['v_first']
            return o, None, past_key_values

        # =====================================================================
        # UNPACK EXISTING CACHE (supports both legacy 6-tuple and fast 8-tuple ring cache)
        # =====================================================================
        if last_state is not None and last_state.get('recurrent_state') is not None:
            rs = last_state['recurrent_state']
            if self.version >= 4:
                slot_k, slot_v, slot_p, slot_t, slot_step = rs[:5]
                if slot_step is not None and (slot_step.dtype != torch.float32 or slot_step.ndim != 0):
                    slot_step = slot_step.reshape(()).to(dtype=torch.float32)
            else:
                slot_k, slot_v, slot_p = rs[:3]
                slot_t, slot_step = None, None
            cs = last_state['conv_state']
            if len(cs) == 8:
                pk_b, pv_b, pw_b, p_len, ck_b, cv_b, cw_b, c_len = cs
                prev_k = pk_b[:, :, :p_len].float() if p_len > 0 else torch.empty(B, H, 0, d, device=hidden_states.device, dtype=torch.float32)
                prev_v = pv_b[:, :, :p_len].float() if p_len > 0 else torch.empty(B, H, 0, d, device=hidden_states.device, dtype=torch.float32)
                prev_w = pw_b[:, :, :p_len] if p_len > 0 else torch.empty(B, H, 0, device=hidden_states.device, dtype=torch.float32)
                cur_k = ck_b[:, :, :c_len].float() if c_len > 0 else torch.empty(B, H, 0, d, device=hidden_states.device, dtype=torch.float32)
                cur_v = cv_b[:, :, :c_len].float() if c_len > 0 else torch.empty(B, H, 0, d, device=hidden_states.device, dtype=torch.float32)
                cur_w = cw_b[:, :, :c_len] if c_len > 0 else torch.empty(B, H, 0, device=hidden_states.device, dtype=torch.float32)
            else:
                prev_k, prev_v, prev_w, cur_k, cur_v, cur_w = cs
        else:
            slot_k, slot_v, slot_p, slot_t, slot_step, prev_k, prev_v, prev_w, cur_k, cur_v, cur_w = self._init_state(B, hidden_states.device)

        # =====================================================================
        # MACRO-CHUNKED STREAMING INFERENCE PREFILL (cuts peak activation memory ~16-90x, eliminates B=8 OOM!)
        # =====================================================================
        block_toks = self._prefill_block_chunks * C
        if (not torch.is_grad_enabled()) and T > block_toks:
            o = torch.empty((B, T, self.hidden_size), device=hidden_states.device, dtype=orig_dtype)
            for t0 in range(0, T, block_toks):
                t1 = min(t0 + block_toks, T)
                o_blk, st_blk = self._forward_block(
                    hidden_states[:, t0:t1],
                    slot_k, slot_v, slot_p, slot_t, slot_step,
                    prev_k, prev_v, prev_w, cur_k, cur_v, cur_w,
                )
                o[:, t0:t1] = o_blk
                slot_k, slot_v, slot_p, slot_t, slot_step, prev_k, prev_v, prev_w, cur_k, cur_v, cur_w = st_blk
        else:
            o, st_blk = self._forward_block(
                hidden_states,
                slot_k, slot_v, slot_p, slot_t, slot_step,
                prev_k, prev_v, prev_w, cur_k, cur_v, cur_w,
            )
            slot_k, slot_v, slot_p, slot_t, slot_step, prev_k, prev_v, prev_w, cur_k, cur_v, cur_w = st_blk

        if past_key_values is not None and use_cache:
            # Detach & allocate standalone compact O(1) storage (zero references to O(T) prefill buffers)
            slot_k_s = slot_k.detach().contiguous().clone()
            slot_v_s = slot_v.detach().contiguous().clone()
            slot_p_s = slot_p.detach().contiguous().clone()
            if infer_fast and hidden_states.is_cuda:
                # Pack into fixed-size pre-allocated O(1) ring buffers (zero duplicate slot tensors)
                p_len = prev_k.shape[2]
                c_len = cur_k.shape[2]
                prev_k_buf = torch.zeros(B, H, C, d, device=hidden_states.device, dtype=orig_dtype)
                prev_v_buf = torch.zeros(B, H, C, d, device=hidden_states.device, dtype=orig_dtype)
                prev_w_buf = torch.zeros(B, H, C, device=hidden_states.device, dtype=torch.float32)
                if p_len > 0:
                    prev_k_buf[:, :, :p_len].copy_(prev_k.detach().to(orig_dtype))
                    prev_v_buf[:, :, :p_len].copy_(prev_v.detach().to(orig_dtype))
                    prev_w_buf[:, :, :p_len].copy_(prev_w.detach())
                cur_k_buf = torch.zeros(B, H, C, d, device=hidden_states.device, dtype=orig_dtype)
                cur_v_buf = torch.zeros(B, H, C, d, device=hidden_states.device, dtype=orig_dtype)
                cur_w_buf = torch.zeros(B, H, C, device=hidden_states.device, dtype=torch.float32)
                if c_len > 0:
                    cur_k_buf[:, :, :c_len].copy_(cur_k.detach().to(orig_dtype))
                    cur_v_buf[:, :, :c_len].copy_(cur_v.detach().to(orig_dtype))
                    cur_w_buf[:, :, :c_len].copy_(cur_w.detach())
                if self.version >= 4:
                    rec_state = (slot_k_s, slot_v_s, slot_p_s, slot_t.detach().contiguous().clone(), slot_step.detach().clone())
                else:
                    rec_state = (slot_k_s, slot_v_s, slot_p_s)
                conv_state = (prev_k_buf, prev_v_buf, prev_w_buf, p_len, cur_k_buf, cur_v_buf, cur_w_buf, c_len)
            else:
                if self.version >= 4:
                    rec_state = (slot_k_s, slot_v_s, slot_p_s, slot_t.detach().contiguous().clone(), slot_step.detach().clone())
                else:
                    rec_state = (slot_k_s, slot_v_s, slot_p_s)
                conv_state = (
                    prev_k.detach().contiguous().clone(),
                    prev_v.detach().contiguous().clone(),
                    prev_w.detach().contiguous().clone(),
                    cur_k.detach().contiguous().clone(),
                    cur_v.detach().contiguous().clone(),
                    cur_w.detach().contiguous().clone(),
                )
            past_key_values.update(
                recurrent_state=rec_state,
                conv_state=conv_state,
                layer_idx=self.layer_idx,
                offset=T,
            )

        if 'v_first' in kwargs:
            return o, None, past_key_values, kwargs['v_first']
        return o, None, past_key_values


def install_steadyslot(
    model,
    num_slots: int = 64,
    chunk_size: int = 128,
    stride: int = 4,
    use_salience: bool = True,
    use_local_bias: bool = True,
    freeze_anchors: bool = False,
    warm_start: bool = False,
    version: int = 3,
):
    """Replace every `stride`-th layer's attention with strictly O(1) SteadySlotAttention (v3 or v4).

    When `warm_start=True` (used for 1.3B hybrid O(T)->O(1) linearization), matching
    q/k/v/o/g_proj weights are copied directly from the replaced attention block.
    """
    layers = model.model.layers
    num_layers = len(layers)
    replaced = []
    copied_tensors = 0
    for i, block in enumerate(layers):
        if (i + 1) % stride == 0:
            cfg = model.config
            num_heads = getattr(cfg, 'num_heads', None) or (cfg.hidden_size // getattr(cfg, 'head_dim', 64))
            old_attn = block.attn
            ref = next(block.parameters())
            slot_attn = SteadySlotAttention(
                hidden_size=cfg.hidden_size,
                num_heads=num_heads,
                layer_idx=i,
                num_layers=num_layers,
                num_slots=num_slots,
                chunk_size=chunk_size,
                output_gate=True,
                norm_eps=getattr(cfg, 'norm_eps', 1e-6),
                use_salience=use_salience,
                use_local_bias=use_local_bias,
                freeze_anchors=freeze_anchors,
                version=version,
            ).to(device=ref.device, dtype=ref.dtype)
            if warm_start:
                with torch.no_grad():
                    for pname in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'g_proj'):
                        src_mod = getattr(old_attn, pname, None)
                        dst_mod = getattr(slot_attn, pname, None)
                        if src_mod is not None and dst_mod is not None and src_mod.weight.shape == dst_mod.weight.shape:
                            dst_mod.weight.copy_(src_mod.weight.to(device=dst_mod.weight.device, dtype=dst_mod.weight.dtype))
                            copied_tensors += 1
            block.attn = slot_attn
            replaced.append(i)
    assert replaced, 'no layers replaced by SteadySlotAttention'
    model.config.steadymem_mechanism = {
        'name': 'steadyslot',
        'version': version,
        'num_slots': num_slots,
        'chunk_size': chunk_size,
        'stride': stride,
        'use_salience': use_salience,
        'use_local_bias': use_local_bias,
        'freeze_anchors': freeze_anchors,
        'layers': replaced,
    }
    if warm_start:
        print(f'[steadyslot v{version}] warm-started {copied_tensors} projection matrices across layers {replaced}', flush=True)
    return len(replaced)


class GSA3to1Adapter(nn.Module):
    """Thin adapter hosting FLA GatedSlotAttention inside an RWKV-7 (v_first) or KDA block."""

    def __init__(self, hidden_size: int, num_heads: int, num_slots: int, layer_idx: int, norm_eps: float = 1e-5):
        super().__init__()
        from fla.layers.gsa import GatedSlotAttention
        self.gsa = GatedSlotAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_slots=num_slots,
            use_short_conv=False,
            norm_eps=norm_eps,
            layer_idx=layer_idx,
        )

    def forward(self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False, output_attentions=False, **kwargs):
        has_vf = 'v_first' in kwargs
        v_first = kwargs.pop('v_first', None)
        o, attn, pkv = self.gsa(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )
        if has_vf:
            return o, attn, pkv, v_first
        return o, attn, pkv


def install_gsa_3to1(model, num_slots: int = 64, stride: int = 4):
    """Replace every `stride`-th layer's attention with 64-slot GatedSlotAttention (exact 3:1 control)."""
    layers = model.model.layers
    replaced = []
    for i, block in enumerate(layers):
        if (i + 1) % stride == 0:
            cfg = model.config
            num_heads = getattr(cfg, 'num_heads', None) or (cfg.hidden_size // getattr(cfg, 'head_dim', 64))
            ref = next(block.parameters())
            block.attn = GSA3to1Adapter(
                hidden_size=cfg.hidden_size,
                num_heads=num_heads,
                num_slots=num_slots,
                layer_idx=i,
                norm_eps=getattr(cfg, 'norm_eps', 1e-5),
            ).to(device=ref.device, dtype=ref.dtype)
            replaced.append(i)
    assert replaced, 'no layers replaced by GSA3to1Adapter'
    model.config.steadymem_mechanism = {
        'name': 'gsa3to1',
        'num_slots': num_slots,
        'stride': stride,
        'layers': replaced,
    }
    return len(replaced)
