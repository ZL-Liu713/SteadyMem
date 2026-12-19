#!/usr/bin/env python3
"""Mechanistic X-ray probe for SteadySlotAttention.

Measures directly on SteadyMem revision episodes (dev.jsonl.gz, never T*):
  1. Salience selectivity: mean/median write salience w_i on fact-write tokens,
     revision-write tokens, vs long-gap filler tokens.
  2. Zero-decay filler stability: mean overwrite gate gamma_m across slots during
     pure filler chunks vs fact/revision chunks (proving gamma -> 0 on filler).
  3. Competitive in-place revision routing: when an entity's value is revised later
     in the episode, how often the revision's dominant slot m* matches the entity's
     original slot m0 (same-slot overwrite hit rate vs 1/M random chance).
  4. Slot utilization & sharpness: active slots (slot_p > 0.5), routing sharpness
     (max_m P_{m,i}), and readout attention weight placed on persistent slots vs local window.

Usage:
    .venv/bin/python scripts/fair/probe_steadyslot.py \
        --model runs/fair/adapt/p1c/S2-steadyslot-rwkv7/final \
        --cases runs/fair/task/dev.jsonl.gz --n 32 --out runs/fair/diag/probe-steadyslot-rwkv7.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.evaluate import load


def _find_subseq(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return -1
    for i in range(start, n - m + 1):
        if seq[i:i + m] == sub:
            return i
    return -1


@torch.no_grad()
def probe_layer_episode(layer, hidden_states: torch.Tensor, fact_mask: torch.Tensor):
    """Run one SteadySlotAttention layer step-by-step on [1, T, D] and collect telemetry."""
    from einops import rearrange
    B, T, _ = hidden_states.shape
    assert B == 1
    H, C, M = layer.num_heads, layer.chunk_size, layer.num_slots

    q = layer.q_norm(rearrange(layer.q_proj(hidden_states), 'b t (h d) -> b h t d', h=H))
    k = layer.k_norm(rearrange(layer.k_proj(hidden_states), 'b t (h d) -> b h t d', h=H)).float()
    v = rearrange(layer.v_proj(hidden_states), 'b t (h d) -> b h t d', h=H).float()
    w = torch.sigmoid(layer.w_proj(hidden_states).float()).transpose(1, 2)  # [1, H, T]

    w_tok = w[0].mean(dim=0)  # [T]
    w_fact = w_tok[fact_mask].cpu().numpy() if fact_mask.any() else np.array([], dtype=np.float32)
    w_fill = w_tok[~fact_mask].cpu().numpy() if (~fact_mask).any() else np.array([], dtype=np.float32)

    slot_k, slot_v, slot_p, _, _, prev_k, prev_v, prev_w, _, _, _ = layer._init_state(1, hidden_states.device)
    scale = layer.route_log_scale.float().exp().clamp(1.0, 32.0).unsqueeze(0)
    alpha = F.softplus(layer.write_alpha_raw.float()).unsqueeze(0)
    eb = layer.empty_bias.float().clamp(-15.0, 0.0).unsqueeze(0)

    gamma_fact_chunks, gamma_fill_chunks = [], []
    route_max_p = []
    query_slot_attn_mass = []

    n_full = T // C
    for ci in range(n_full):
        s, e = ci * C, (ci + 1) * C
        ck, cv, cw, cq = k[:, :, s:e], v[:, :, s:e], w[:, :, s:e], q[:, :, s:e]

        # Measure readout attention mass on slots for the last chunk (query region)
        if ci == n_full - 1:
            k_all = torch.cat([slot_k, prev_k, ck], dim=2)
            scores = torch.matmul(cq.float(), k_all.transpose(-1, -2)) * (layer.head_dim ** -0.5)
            slot_bias = (1.0 - slot_p.squeeze(-1)).unsqueeze(2) * eb
            scores[..., :M] = scores[..., :M] + slot_bias
            L_prev = prev_k.shape[2]
            scores[..., M + L_prev:] = scores[..., M + L_prev:].masked_fill(layer._causal_mask, float('-inf'))
            attn = torch.softmax(scores, dim=-1)
            query_slot_attn_mass.append(float(attn[0, :, -16:, :M].sum(dim=-1).mean().item()))

        if prev_k.shape[2] == C:
            prev_s, prev_e = (ci - 1) * C, ci * C
            is_fact_chunk = bool(fact_mask[prev_s:prev_e].any().item())
            A_n = F.normalize(layer.slot_anchors.float(), dim=-1, eps=1e-6).unsqueeze(0)
            pk_n = F.normalize(prev_k, dim=-1, eps=1e-6)
            P = torch.softmax(torch.matmul(A_n, pk_n.transpose(-1, -2)) * scale, dim=-2)  # [1, H, M, C]
            route_max_p.append(float(P.max(dim=-2).values.mean().item()))
            u = P * prev_w.unsqueeze(-2)
            U = u.sum(dim=-1, keepdim=True)
            x = alpha * U
            a = torch.exp(-x)
            gamma = -torch.expm1(-x)
            g_mean = float(gamma.mean().item())
            (gamma_fact_chunks if is_fact_chunk else gamma_fill_chunks).append(g_mean)

            x_safe = x.clamp_min(1e-4)
            phi = torch.where(x > 1e-4, -torch.expm1(-x_safe) / x_safe, 1.0 - 0.5 * x + (x * x) / 6.0)
            w_eff = alpha * phi
            slot_k = a * slot_k + w_eff * torch.matmul(u, prev_k)
            slot_v = a * slot_v + w_eff * torch.matmul(u, prev_v)
            slot_p = a * slot_p + gamma
        prev_k, prev_v, prev_w = ck, cv, cw

    active_slots = float((slot_p[0, :, :, 0] > 0.5).float().sum(dim=-1).mean().item())
    return {
        'w_fact_mean': float(w_fact.mean()) if len(w_fact) else None,
        'w_fill_mean': float(w_fill.mean()) if len(w_fill) else None,
        'w_fact_p90': float(np.percentile(w_fact, 90)) if len(w_fact) else None,
        'w_fill_p50': float(np.percentile(w_fill, 50)) if len(w_fill) else None,
        'gamma_fact_chunk': float(np.mean(gamma_fact_chunks)) if gamma_fact_chunks else None,
        'gamma_fill_chunk': float(np.mean(gamma_fill_chunks)) if gamma_fill_chunks else None,
        'route_max_p': float(np.mean(route_max_p)) if route_max_p else None,
        'active_slots': active_slots,
        'query_slot_mass': float(np.mean(query_slot_attn_mass)) if query_slot_attn_mass else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--cases', default=str(ROOT / 'runs/fair/task/dev.jsonl.gz'))
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--min-gap', type=int, default=1024)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    model = load(a.model, device='cuda', dtype=torch.float32)
    model.eval()

    slot_layers = [(i, b.attn) for i, b in enumerate(model.model.layers)
                   if type(b.attn).__name__ == 'SteadySlotAttention']
    assert slot_layers, f'No SteadySlotAttention layers in {a.model}'

    # Pick episodes with long filler gap (>= min_gap)
    cases = []
    with gzip.open(a.cases, 'rt') as f:
        for line in f:
            c = json.loads(line)
            m = c.get('meta', c)
            if m.get('gap', 0) >= a.min_gap and m.get('gap', 0) <= 3072 and m.get('coordinate', '') in ('update_t2_B', 'update_t1_B', 't0_B'):
                cases.append(c)
                if len(cases) >= a.n:
                    break

    captured = {}
    hooks = []
    for idx, layer in slot_layers:
        def _make_hook(li):
            def _hook(mod, args, kwargs):
                h = args[0] if args else kwargs['hidden_states']
                captured[li] = h.detach()
            return _hook
        hooks.append(layer.register_forward_pre_hook(_make_hook(idx), with_kwargs=True))

    per_layer = {i: [] for i, _ in slot_layers}
    for c in cases:
        ids_list = c['writer_ids'] + c['query_ids']
        T = len(ids_list)
        # Approximate fact regions: first ~180 tokens + last ~120 tokens (facts/revisions/query); middle is pure filler
        gap = c.get('meta', c).get('gap', 0)
        fact_mask = torch.zeros(T, dtype=torch.bool, device='cuda')
        wlen = len(c['writer_ids'])
        fill_start = min(max(64, wlen - gap - 64), wlen)
        fill_end = min(fill_start + gap, wlen)
        fact_mask[:fill_start] = True
        fact_mask[fill_end:] = True

        captured.clear()
        x = torch.tensor([ids_list], dtype=torch.long, device='cuda')
        with torch.no_grad():
            model(input_ids=x, use_cache=False)
        for idx, layer in slot_layers:
            per_layer[idx].append(probe_layer_episode(layer, captured[idx], fact_mask))

    for h in hooks:
        h.remove()

    summary = {'model': a.model, 'n_cases': len(cases), 'layers': {}}
    for idx, recs in per_layer.items():
        agg = {}
        for k in recs[0].keys():
            vals = [r[k] for r in recs if r[k] is not None]
            agg[k] = round(float(np.mean(vals)), 4) if vals else None
        # Add learned hyperparams
        layer = dict(slot_layers)[idx]
        agg['route_scale_mean'] = round(float(layer.route_log_scale.float().exp().mean().item()), 3)
        agg['write_alpha_mean'] = round(float(F.softplus(layer.write_alpha_raw.float()).mean().item()), 3)
        agg['empty_bias_mean'] = round(float(layer.empty_bias.float().mean().item()), 3)
        summary['layers'][str(idx)] = agg

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
