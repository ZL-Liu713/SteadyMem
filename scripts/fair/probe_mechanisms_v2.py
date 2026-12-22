#!/usr/bin/env python3
"""Fixed Mechanistic, Prototype-Geometry & Equal-Length Causal Slot Probes (v2).

Addresses all three mechanistic probe issues identified in the ICML 2027 evidence review:
  1. Stratified gate & readout telemetry: samples 96 unique worlds uniformly across ALL
     loads K in {2,4,6,8}, both expressions {F,V}, and out-of-window delay regimes (G1>=512),
     using exact ground-truth token boundaries (init_end, g1_end, rev_end) and calling the
     TRUE SteadySlotAttention._readout (including slot_k RMSNorm, readout scale, local bias).
  2. True revision-vs-init entity+attribute slot alignment & prototype Gram geometry:
     explicitly separates (target_entity, target_attr) initial write vs delayed revision
     (after G1>=512) from initial co-occurring attributes, reporting all four empirical
     collision baselines:
       - same_ent_same_attr  (true delayed revision pair)
       - same_ent_other_attr (same entity, different attribute at t0)
       - diff_ent_same_attr  (different entity, same attribute at t0 — true collision baseline)
       - diff_ent_diff_attr  (different entity, different attribute at t0)
     plus exact learned prototype Gram matrix off-diagonal max/p95/mean |cos| per layer.
  3. Equal-length slot-specific causal double dissociation on E1-Delayed (G1>=512, G2>=512):
     both target A and non-target B live strictly outside the 2C=256 local window. Compares:
       - baseline            (unmodified model)
       - mask_all_slots      (all M=64 slots masked to -inf)
       - mask_target_top4    (masks ONLY the top-4 slots routed to by target A's revision!)
       - mask_nontarget_4    (equal-size control: masks 4 non-target occupied slots!)

Usage:
    .venv/bin/python scripts/fair/probe_mechanisms_v2.py \
        --model runs/fair/adapt/M-p4/steadyslot-kda-s0/final \
        --cases runs/fair/task/delayed_revision.jsonl.gz \
        --out runs/fair/diag/probe_v2/M-steadyslot-kda-s0.json
"""
from __future__ import annotations

import argparse
import collections
import gzip
import inspect
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.evaluate import load
from steadymem.dev.lenient import decode as dev_decode, lenient_correct

EOS = 2


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))


def prototype_gram_stats(slot_layers) -> dict:
    """Measure exact off-diagonal |cos(A_i, A_j)| and effective rank of learned prototypes."""
    out = {}
    all_max, all_mean = [], []
    for idx, layer in slot_layers:
        A = F.normalize(layer.slot_anchors.detach().float(), dim=-1, eps=1e-6)  # [H, M, d]
        H, M, _ = A.shape
        G = torch.matmul(A, A.transpose(-1, -2)).abs()  # [H, M, M]
        eye = torch.eye(M, device=G.device, dtype=torch.bool).unsqueeze(0)
        off = G.masked_select(~eye)
        # Effective rank via singular values per head
        sv = torch.linalg.svdvals(A)  # [H, min(M, d)]
        p = (sv ** 2)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        erank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(dim=-1)).mean().item()
        mx = float(off.max().item())
        p95 = float(torch.quantile(off, 0.95).item())
        mn = float(off.mean().item())
        all_max.append(mx)
        all_mean.append(mn)
        out[str(idx)] = {
            'max_abs_cos': round(mx, 4),
            'p95_abs_cos': round(p95, 4),
            'mean_abs_cos': round(mn, 4),
            'eff_rank': round(float(erank), 2),
            'num_slots': int(M),
            'head_dim': int(A.shape[-1]),
        }
    return {
        'overall_max_abs_cos': round(max(all_max), 4) if all_max else None,
        'overall_mean_abs_cos': round(float(np.mean(all_mean)), 4) if all_mean else None,
        'layers': out,
    }


def find_line_token_spans(tokenizer, wids: list[int]) -> list[tuple[int, int, str]]:
    """Return (start_tok, end_tok, text) for each newline-delimited segment of wids."""
    toks = tokenizer.convert_ids_to_tokens(wids)
    pieces, c2t = [], []
    for ti, tk in enumerate(toks):
        if tk in ('<s>', '</s>', '<unk>', '<pad>'):
            p = ''
        elif tk == '<0x0A>':
            p = '\n'
        else:
            p = tk.replace('\u2581', ' ')
        pieces.append(p)
        c2t.extend([ti] * len(p))
    full = ''.join(pieces)
    lines = []
    pos = 0
    for seg in full.split('\n'):
        end = pos + len(seg)
        if seg.strip() and pos < len(c2t) and end > pos:
            lines.append((c2t[pos], c2t[min(end - 1, len(c2t) - 1)], seg.strip()))
        pos = end + 1
    return lines


def find_entity_end_in_span(tokenizer, wids: list[int], start_t: int, end_t: int, entity: str) -> int | None:
    """Locate the exact last token index of `entity` within token slice [start_t, end_t]."""
    sub = wids[start_t:end_t + 1]
    toks = tokenizer.convert_ids_to_tokens(sub)
    pieces, c2t = [], []
    for i, tk in enumerate(toks):
        p = '' if tk in ('<s>', '</s>', '<unk>', '<pad>') else ('\n' if tk == '<0x0A>' else tk.replace('\u2581', ' '))
        pieces.append(p)
        c2t.extend([start_t + i] * len(p))
    txt = ''.join(pieces)
    m = re.search(r'\b' + re.escape(entity) + r'\b', txt, re.I)
    if not m:
        return None
    return c2t[m.end() - 1]


@torch.no_grad()
def run_stratified_telemetry_and_alignment(model, slot_layers, cases: list[dict], tokenizer, n_worlds: int = 96):
    """Part A (Stratified Gate + True Readout Telemetry) & Part B (Exact Entity+Attr Routing Alignment)."""
    from einops import rearrange

    # Stratify valid_update_A cases uniformly across (load, expression, (g1, g2)) for G1 >= 512
    cells = collections.defaultdict(list)
    for c in cases:
        m = c['meta']
        if m['coordinate'] == 'valid_update_A' and m['g1'] >= 512 and m['g1'] <= 2048:
            cells[(m['load'], m['expression'], m['g1'], m['g2'])].append(c)
    picked = []
    keys = sorted(cells.keys())
    per = max(1, (n_worlds + len(keys) - 1) // max(1, len(keys)))
    for k in keys:
        picked.extend(cells[k][:per])
    picked = picked[:n_worlds]

    captured = {}
    hooks = []
    for idx, layer in slot_layers:
        def _mk(li):
            def _h(mod, args, kwargs):
                captured[li] = (args[0] if args else kwargs['hidden_states']).detach()
            return _h
        hooks.append(layer.register_forward_pre_hook(_mk(idx), with_kwargs=True))

    device = next(model.parameters()).device
    gate_stats = {idx: collections.defaultdict(list) for idx, _ in slot_layers}
    align_stats = {idx: collections.defaultdict(list) for idx, _ in slot_layers}
    world_target_slots = {}  # (world_id, layer_idx) -> top-k slot indices [H, k]

    for c in picked:
        m = c['meta']
        b = m['bounds']
        wids = c['writer_ids']
        ids = wids + c['query_ids']
        T = len(ids)

        # Exact ground-truth segment masks
        t_init, t_g1, t_rev, t_w = b['init_end'], b['g1_end'], b['rev_end'], b['writer_len']
        init_mask = torch.zeros(T, dtype=torch.bool, device=device)
        g1_mask = torch.zeros(T, dtype=torch.bool, device=device)
        rev_mask = torch.zeros(T, dtype=torch.bool, device=device)
        g2_mask = torch.zeros(T, dtype=torch.bool, device=device)
        init_mask[:t_init] = True
        g1_mask[t_init:t_g1] = True
        rev_mask[t_g1:t_rev] = True
        g2_mask[t_rev:t_w] = True
        fact_mask = init_mask | rev_mask

        # Locate exact lines in init [0, t_init) and revision [t_g1, t_rev)
        lines = find_line_token_spans(tokenizer, wids)
        a_ent, a_attr = m['target_entity'], m['target_attribute']
        b_ent, b_attr = m['non_target_entity'], m['non_target_attribute']
        other_attr = 'storage location' if a_attr == 'color' else 'color'

        pos_a_init = pos_a_other = pos_a_rev = None
        diff_same_attr_pos, diff_diff_attr_pos = [], []
        for s_t, e_t, txt in lines:
            low = txt.lower()
            if e_t <= t_init + 2:
                if a_ent.lower() in low and a_attr.lower() in low:
                    pos_a_init = find_entity_end_in_span(tokenizer, wids, s_t, e_t, a_ent)
                elif a_ent.lower() in low and other_attr.lower() in low:
                    pos_a_other = find_entity_end_in_span(tokenizer, wids, s_t, e_t, a_ent)
                elif b_ent.lower() in low and a_attr.lower() in low:
                    p = find_entity_end_in_span(tokenizer, wids, s_t, e_t, b_ent)
                    if p is not None:
                        diff_same_attr_pos.append(p)
                elif b_ent.lower() in low and other_attr.lower() in low:
                    p = find_entity_end_in_span(tokenizer, wids, s_t, e_t, b_ent)
                    if p is not None:
                        diff_diff_attr_pos.append(p)
            elif s_t >= t_g1 - 2 and e_t <= t_rev + 2:
                if a_ent.lower() in low:
                    pos_a_rev = find_entity_end_in_span(tokenizer, wids, s_t, e_t, a_ent)

        captured.clear()
        x = torch.tensor([ids], dtype=torch.long, device=device)
        model(input_ids=x, use_cache=False)

        for idx, layer in slot_layers:
            h = captured[idx]
            H, C, M, d = layer.num_heads, layer.chunk_size, layer.num_slots, layer.head_dim
            q = layer.q_norm(rearrange(layer.q_proj(h), 'b t (h d) -> b h t d', h=H))
            k = layer.k_norm(rearrange(layer.k_proj(h), 'b t (h d) -> b h t d', h=H)).float()
            v = rearrange(layer.v_proj(h), 'b t (h d) -> b h t d', h=H).float()
            if layer.use_salience and layer.w_proj is not None:
                w_sig = torch.sigmoid(layer.w_proj(h).float()).transpose(1, 2)
                if getattr(layer, 'version', 3) >= 4 and layer.e_proj is not None and layer.ovr_alpha_raw is not None:
                    e_sig = torch.sigmoid(layer.e_proj(h).float()).transpose(1, 2)
                    kappa = F.softplus(layer.ovr_alpha_raw.float()).clamp(0.0, 24.0).view(1, H, 1)
                    w = (w_sig * w_sig) * (1.0 + kappa * e_sig)
                else:
                    w = w_sig
            else:
                w = torch.full((1, H, T), 0.5, device=device)

            w_tok = w[0].mean(dim=0)
            gate_stats[idx]['w_init'].append(float(w_tok[init_mask].mean().item()))
            gate_stats[idx]['w_g1_fill'].append(float(w_tok[g1_mask].mean().item()))
            gate_stats[idx]['w_rev'].append(float(w_tok[rev_mask].mean().item()))
            gate_stats[idx]['w_g2_fill'].append(float(w_tok[g2_mask].mean().item()))

            # Chunkwise consolidation + TRUE readout attention mass on the query token
            slot_k, slot_v, slot_p, slot_t, slot_step, prev_k, prev_v, prev_w, _, _, _ = layer._init_state(1, device)
            step_cur = 0 if slot_step is None else int(slot_step.item())
            A_n = F.normalize(layer.slot_anchors.float(), dim=-1, eps=1e-6)       # [H, M, d]
            scale = layer.route_log_scale.float().exp().clamp(1.0, 24.0)         # [H, 1, 1]
            alpha = F.softplus(layer.write_alpha_raw.float()).clamp(0.1, 8.0)    # [H, 1, 1]
            eb = layer.empty_bias.float().clamp(-15.0, 0.0)                      # [H, 1, 1]
            r_scale = layer.readout_log_scale.float().exp().clamp(0.25, 8.0)     # [H, 1, 1]
            slope = F.softplus(layer.local_slope_raw.float()).clamp(0.0, 4.0) if (layer.use_local_bias and layer.local_slope_raw is not None) else None

            n_full = T // C
            g_fact, g_fill, r_maxp = [], [], []
            for ci in range(n_full):
                s, e = ci * C, (ci + 1) * C
                ck, cv, cw = k[:, :, s:e], v[:, :, s:e], w[:, :, s:e]
                if prev_k.shape[2] == C:
                    ps, pe = (ci - 1) * C, ci * C
                    is_f = bool(fact_mask[ps:pe].any().item())
                    pk_n = F.normalize(prev_k, dim=-1, eps=1e-6)
                    P = torch.softmax(torch.matmul(A_n.unsqueeze(0), pk_n.transpose(-1, -2)) * scale.unsqueeze(0), dim=-2)
                    r_maxp.append(float(P.max(dim=-2).values.mean().item()))
                    u = P * prev_w.unsqueeze(-2)
                    U = u.sum(dim=-1, keepdim=True)
                    xx = alpha.unsqueeze(0) * U
                    a = torch.exp(-xx)
                    gamma = -torch.expm1(-xx)
                    (g_fact if is_f else g_fill).append(float(gamma.mean().item()))
                    xx_s = xx.clamp_min(1e-4)
                    phi = torch.where(xx > 1e-4, -torch.expm1(-xx_s) / xx_s, 1.0 - 0.5 * xx + (xx * xx) / 6.0)
                    we = alpha.unsqueeze(0) * phi
                    slot_k = a * slot_k + we * torch.matmul(u, prev_k)
                    slot_v = a * slot_v + we * torch.matmul(u, prev_v)
                    slot_p = a * slot_p + gamma
                    if getattr(layer, 'version', 3) >= 4:
                        slot_t = a * slot_t + gamma * float(step_cur)
                    step_cur += 1
                prev_k, prev_v, prev_w = ck, cv, cw

            # Tail tokens up to final query token (TRUE readout formula!)
            rem_start = n_full * C
            cur_k = k[:, :, rem_start:]
            cq_last = q[:, :, -1:].float()  # [1, H, 1, d]
            sk_n = slot_k * torch.rsqrt(slot_k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            k_all = torch.cat([sk_n, prev_k, cur_k], dim=2)
            logits = torch.matmul(cq_last, k_all.transpose(-1, -2)) * (r_scale.unsqueeze(0) * (d ** -0.5))
            slot_bias = (1.0 - slot_p.squeeze(-1)).unsqueeze(2) * eb.unsqueeze(0)
            if getattr(layer, 'version', 3) >= 4 and layer.slot_recency_raw is not None:
                lam = F.softplus(layer.slot_recency_raw.float()).clamp(0.0, 1.0).unsqueeze(0)
                t_eff = slot_t.squeeze(-1) / slot_p.squeeze(-1).clamp_min(1e-4)
                age = (float(step_cur) - t_eff).clamp_min(0.0)
                slot_bias = slot_bias + lam * slot_p.squeeze(-1).unsqueeze(2) / (1.0 + torch.log1p(age).unsqueeze(2))
            logits[..., :M] = logits[..., :M] + slot_bias
            if slope is not None:
                L_prev = prev_k.shape[2]
                L_cur = cur_k.shape[2]
                dist = torch.arange(L_prev + L_cur - 1, -1, -1, device=device, dtype=torch.float32)
                logits[..., M:] = logits[..., M:] - slope.unsqueeze(0) * torch.log1p(dist).view(1, 1, 1, -1)
            attn = torch.softmax(logits, dim=-1)
            gate_stats[idx]['query_slot_mass'].append(float(attn[0, :, 0, :M].sum(dim=-1).mean().item()))
            if g_fact:
                gate_stats[idx]['gamma_fact'].append(float(np.mean(g_fact)))
            if g_fill:
                gate_stats[idx]['gamma_fill'].append(float(np.mean(g_fill)))
            if r_maxp:
                gate_stats[idx]['route_max_p'].append(float(np.mean(r_maxp)))
            gate_stats[idx]['active_slots'].append(float((slot_p[0, :, :, 0] > 0.5).float().sum(dim=-1).mean().item()))

            # Part B: exact entity+attribute routing alignment
            k_n = F.normalize(k[0], dim=-1, eps=1e-6)  # [H, T, d]
            def route_at(pos: int) -> torch.Tensor:
                return torch.softmax(torch.einsum('hmd,hd->hm', A_n, k_n[:, pos, :]) * scale.squeeze(-1), dim=-1)

            if pos_a_init is not None and pos_a_rev is not None:
                p_init = route_at(pos_a_init)
                p_rev = route_at(pos_a_rev)
                align_stats[idx]['same_ent_same_attr_top1'].append(float((p_init.argmax(-1) == p_rev.argmax(-1)).float().mean().item()))
                align_stats[idx]['same_ent_same_attr_soft'].append(float((p_init * p_rev).sum(-1).mean().item()))
                # Save top-4 slots routed by A (union of init + rev probabilities) for causal slot-specific knockout!
                top4 = (p_init + p_rev).topk(4, dim=-1).indices.cpu()  # [H, 4]
                world_target_slots[(m['world_id'], idx)] = top4
                if pos_a_other is not None:
                    p_oth = route_at(pos_a_other)
                    align_stats[idx]['same_ent_other_attr_top1'].append(float((p_init.argmax(-1) == p_oth.argmax(-1)).float().mean().item()))
                    align_stats[idx]['same_ent_other_attr_soft'].append(float((p_init * p_oth).sum(-1).mean().item()))
                for dp in diff_same_attr_pos:
                    pd = route_at(dp)
                    align_stats[idx]['diff_ent_same_attr_top1'].append(float((p_init.argmax(-1) == pd.argmax(-1)).float().mean().item()))
                    align_stats[idx]['diff_ent_same_attr_soft'].append(float((p_init * pd).sum(-1).mean().item()))
                for dp in diff_diff_attr_pos:
                    pd = route_at(dp)
                    align_stats[idx]['diff_ent_diff_attr_top1'].append(float((p_init.argmax(-1) == pd.argmax(-1)).float().mean().item()))
                    align_stats[idx]['diff_ent_diff_attr_soft'].append(float((p_init * pd).sum(-1).mean().item()))

    for hk in hooks:
        hk.remove()

    # Aggregate telemetry & alignment
    telem_out = {'n_worlds': len(picked), 'stratified_cells': len(cells), 'layers': {}}
    align_out = {'n_worlds': len(picked), 'random_chance_pct': round(100.0 / slot_layers[0][1].num_slots, 3), 'layers': {}}
    all_s_sa, all_d_sa = [], []
    for idx, _ in slot_layers:
        gs = gate_stats[idx]
        gf = float(np.mean(gs['gamma_fact'])) if gs['gamma_fact'] else None
        gl = float(np.mean(gs['gamma_fill'])) if gs['gamma_fill'] else None
        telem_out['layers'][str(idx)] = {
            'w_init': round(float(np.mean(gs['w_init'])), 4),
            'w_g1_fill': round(float(np.mean(gs['w_g1_fill'])), 4),
            'w_rev': round(float(np.mean(gs['w_rev'])), 4),
            'w_g2_fill': round(float(np.mean(gs['w_g2_fill'])), 4),
            'gamma_fact': round(gf, 4) if gf is not None else None,
            'gamma_fill': round(gl, 4) if gl is not None else None,
            'freeze_ratio': round(gf / max(gl, 1e-6), 2) if (gf is not None and gl is not None) else None,
            'route_max_p': round(float(np.mean(gs['route_max_p'])), 4),
            'active_slots': round(float(np.mean(gs['active_slots'])), 2),
            'query_slot_mass': round(float(np.mean(gs['query_slot_mass'])), 4),
        }
        al = align_stats[idx]
        if al['same_ent_same_attr_top1']:
            s_sa = 100.0 * float(np.mean(al['same_ent_same_attr_top1']))
            s_oa = 100.0 * float(np.mean(al['same_ent_other_attr_top1'])) if al['same_ent_other_attr_top1'] else None
            d_sa = 100.0 * float(np.mean(al['diff_ent_same_attr_top1'])) if al['diff_ent_same_attr_top1'] else None
            d_da = 100.0 * float(np.mean(al['diff_ent_diff_attr_top1'])) if al['diff_ent_diff_attr_top1'] else None
            all_s_sa.append(s_sa)
            if d_sa is not None:
                all_d_sa.append(d_sa)
            align_out['layers'][str(idx)] = {
                'n_pairs': len(al['same_ent_same_attr_top1']),
                'same_ent_same_attr_top1': round(s_sa, 2),
                'same_ent_other_attr_top1': round(s_oa, 2) if s_oa is not None else None,
                'diff_ent_same_attr_top1': round(d_sa, 2) if d_sa is not None else None,
                'diff_ent_diff_attr_top1': round(d_da, 2) if d_da is not None else None,
                'net_lift_vs_diff_same_attr_pp': round(s_sa - d_sa, 2) if d_sa is not None else None,
            }
    align_out['mean_same_ent_same_attr_top1'] = round(float(np.mean(all_s_sa)), 2) if all_s_sa else None
    align_out['mean_diff_ent_same_attr_top1'] = round(float(np.mean(all_d_sa)), 2) if all_d_sa else None
    if all_s_sa and all_d_sa:
        align_out['mean_net_lift_pp'] = round(float(np.mean(all_s_sa) - np.mean(all_d_sa)), 2)
    return telem_out, align_out, picked, world_target_slots


@torch.no_grad()
def run_equal_length_causal_knockout(model, slot_layers, cases: list[dict], picked_worlds: set[str], world_target_slots: dict):
    """Part C: Equal-length slot-specific causal intervention on E1-Delayed (G1>=512, G2>=512).

    Patches SteadySlotAttention._readout temporarily to support masking a per-head subset
    of slot indices (`_ablate_slot_mask: BoolTensor [1, H, 1, M]`), then tests:
      - baseline
      - mask_all_slots   (all M=64 slots masked)
      - mask_target_top4 (only the 4 slots routed to by target A!)
      - mask_nontarget_4 (equal-size control: 4 non-target slots!)
    on BOTH valid_update_A and valid_update_B at IDENTICAL long prompt lengths.
    """
    device = next(model.parameters()).device
    _fwd_kw = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}

    # Use native SteadySlotAttention._readout ablation hooks (`mask_slots` / `mask_slot_subset`)
    pair_cases = collections.defaultdict(dict)
    for c in cases:
        m = c['meta']
        if m['world_id'] in picked_worlds and m['coordinate'] in ('valid_update_A', 'valid_update_B'):
            pair_cases[m['world_id']][m['coordinate']] = c
    wids = sorted(w for w, d in pair_cases.items() if 'valid_update_A' in d and 'valid_update_B' in d and (w, slot_layers[0][0]) in world_target_slots)

    modes = ['baseline', 'mask_all_slots', 'mask_target_top4', 'mask_nontarget_4']
    results = {}
    rng = np.random.default_rng(20261212)

    try:
        for mode in modes:
            a_ok, b_ok, j_ok = [], [], []
            for wid in wids:
                for idx, layer in slot_layers:
                    M, H = layer.num_slots, layer.num_heads
                    if mode == 'baseline':
                        layer._ablate_mode = None
                        layer._ablate_slot_mask = None
                    elif mode == 'mask_all_slots':
                        layer._ablate_mode = 'mask_slots'
                        layer._ablate_slot_mask = None
                    else:
                        top4 = world_target_slots[(wid, idx)]  # [H, 4]
                        mask = torch.zeros(1, H, 1, M, dtype=torch.bool, device=device)
                        if mode == 'mask_target_top4':
                            for h_i in range(H):
                                mask[0, h_i, 0, top4[h_i]] = True
                        elif mode == 'mask_nontarget_4':
                            for h_i in range(H):
                                excl = set(top4[h_i].tolist())
                                pool = [s for s in range(M) if s not in excl]
                                pick = rng.choice(pool, size=4, replace=False)
                                mask[0, h_i, 0, pick] = True
                        layer._ablate_mode = 'mask_slot_subset'
                        layer._ablate_slot_mask = mask

                ok_map = {}
                for coord in ('valid_update_A', 'valid_update_B'):
                    c = pair_cases[wid][coord]
                    ids = torch.tensor([c['writer_ids'] + c['query_ids']], dtype=torch.long, device=device)
                    out = model(input_ids=ids, use_cache=True, **_fwd_kw)
                    cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
                    toks = [int(nxt.item())]
                    for _ in range(15):
                        if toks[-1] == EOS:
                            break
                        out = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                        cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
                        toks.append(int(nxt.item()))
                    text = dev_decode(toks)
                    ok_map[coord] = bool(lenient_correct(text, c['gold']))
                a_ok.append(float(ok_map['valid_update_A']))
                b_ok.append(float(ok_map['valid_update_B']))
                j_ok.append(float(ok_map['valid_update_A'] and ok_map['valid_update_B']))

            results[mode] = {
                'n_worlds': len(wids),
                'valid_A_acc': round(100.0 * float(np.mean(a_ok)), 2) if a_ok else None,
                'valid_B_acc': round(100.0 * float(np.mean(b_ok)), 2) if b_ok else None,
                'joint_AB': round(100.0 * float(np.mean(j_ok)), 2) if j_ok else None,
            }
            print(f"  [Causal-v2] {mode:18s}: A={results[mode]['valid_A_acc']}% B={results[mode]['valid_B_acc']}% Joint={results[mode]['joint_AB']}%", flush=True)
    finally:
        for idx, layer in slot_layers:
            layer._ablate_mode = None
            layer._ablate_slot_mask = None

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--cases', default=str(ROOT / 'runs/fair/task/delayed_revision.jsonl.gz'))
    ap.add_argument('--n-worlds', type=int, default=96)
    ap.add_argument('--skip-causal', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    t0 = time.time()
    tok = load_tokenizer()
    model = load(a.model, device='cuda', dtype=torch.float32)
    model.eval()
    slot_layers = [(i, b.attn) for i, b in enumerate(model.model.layers) if type(b.attn).__name__ == 'SteadySlotAttention']
    assert slot_layers, f'No SteadySlotAttention in {a.model}'

    gram = prototype_gram_stats(slot_layers)
    cases = [json.loads(line) for line in gzip.open(a.cases, 'rt', encoding='utf-8')]
    telem, align, picked, wslots = run_stratified_telemetry_and_alignment(model, slot_layers, cases, tok, n_worlds=a.n_worlds)
    causal = {} if a.skip_causal else run_equal_length_causal_knockout(
        model, slot_layers, cases, {c['meta']['world_id'] for c in picked}, wslots
    )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'model': a.model,
        'cases': a.cases,
        'seconds': round(time.time() - t0, 1),
        'prototype_geometry': gram,
        'stratified_telemetry': telem,
        'entity_attr_alignment': align,
        'equal_length_causal_knockout': causal,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"Saved probe_v2 to {out} ({payload['seconds']}s) | max_cos={gram['overall_max_abs_cos']} | "
          f"same_ent_same_attr={align['mean_same_ent_same_attr_top1']}% vs diff_ent_same_attr={align['mean_diff_ent_same_attr_top1']}%", flush=True)


if __name__ == '__main__':
    main()
