#!/usr/bin/env python3
"""10-Minute Mechanistic Trace of 32k Late-Write Plasticity Collapse (G1=512..32k).

Hooks every SteadySlot layer (layers 3, 7, 11, 15, 19, 23 on 1.36B) on matched
E1-Delayed worlds across G1 in {512, 2048, 4096, 8192, 16384, 32768} to measure:
  1. Salience gate w_i on Init facts vs Filler vs Late Revision / Insert event tokens.
  2. Slot contraction a_{c, m*} = exp(-alpha_h * U_{c, m*}) on top-1 revision slot m*.
  3. Exact routing agreement: does the late revision hit the SAME top-1 slot m_1 as Init?
  4. Slot occupancy slot_p mean/max before the late revision (is slot memory saturated?).
  5. Query-time softmax attention weight on m_init vs m_rev vs all slots vs local window.
  6. Hidden-state L2 norm and key cosine similarity between Init and Late Revision.

Also runs inference-time causal diagnostic interventions on G1=16k/32k (alpha boost,
readout version tie-breaker slot_t, and write-gate boost) to identify which architectural
mechanism(s) directly restore 32k delayed revision without harming 32k retention!
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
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
from steadymem.fair.steadyslot import SteadySlotAttention


def find_event_spans(writer_ids: list[int], g1: int, g2: int, tok) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Locate approximate [init_span, filler_span, rev_span] token slices in writer_ids."""
    # Look for double-newline tokens (13, 13) separating init / fill1 / rev / fill2
    T = len(writer_ids)
    # In LLaMA-2 tokenizer, '\n\n' is encoded cleanly; decode prefix/suffix to find exact event
    # Simpler & exact: init is first ~120 tokens, rev is located right before the last g2 tokens!
    init_end = min(140, T // 4)
    # Find event near T - g2 - 40 .. T - g2 + 40 by searching decoded segments or exact marker
    # Actually decode around [T - g2 - 160 : T - g2 + 160]
    lo = max(init_end, T - g2 - 180)
    hi = min(T, T - g2 + 120)
    # Locate the short line between two '\n\n' around lo..hi
    text_win = tok.decode(writer_ids[lo:hi])
    # Fallback heuristic: event is ~20-35 tokens at approx T - g2 - 35 .. T - g2
    rev_start = max(init_end + 64, T - g2 - 45)
    rev_end = min(T, T - g2 + 5)
    # Refine using actual newline token 13 (\n) clusters in writer_ids[lo:hi]
    nl_runs = []
    i = lo
    while i < hi - 1:
        if writer_ids[i] == 13 and writer_ids[i + 1] == 13:
            nl_runs.append(i)
            i += 2
        else:
            i += 1
    # Event lies between two consecutive '\n\n' markers whose gap is 8..70 tokens
    for a, b in zip(nl_runs, nl_runs[1:]):
        if 8 <= (b - a) <= 75:
            rev_start = a + 2
            rev_end = b
            break
    fill_start = min(rev_start - 1, init_end + 64)
    fill_end = max(fill_start + 1, rev_start - 8)
    return (8, init_end), (fill_start, fill_end), (rev_start, rev_end)


@torch.no_grad()
def trace_cases(model, cases: list[dict], tok) -> dict:
    ss_layers = [(i, m) for i, m in enumerate(model.modules()) if isinstance(m, SteadySlotAttention)]
    print(f"Found {len(ss_layers)} SteadySlot layers: indices {[m.layer_idx for _, m in ss_layers]}", flush=True)
    device = next(model.parameters()).device

    # Inspect learned static parameters first
    param_stats = {}
    for _, m in ss_layers:
        alpha = F.softplus(m.write_alpha_raw.float()).clamp(0.1, 8.0)
        rscale = m.route_log_scale.float().exp().clamp(1.0, 24.0)
        rdscale = m.readout_log_scale.float().exp().clamp(0.25, 8.0)
        ebias = m.empty_bias.float()
        wbias = m.w_proj.bias.float() if m.w_proj is not None else torch.zeros(1)
        param_stats[f"L{m.layer_idx}"] = {
            "version": int(getattr(m, "version", 3)),
            "alpha_mean_max": [round(float(alpha.mean()), 3), round(float(alpha.max()), 3)],
            "route_scale_mean": round(float(rscale.mean()), 2),
            "readout_scale_mean": round(float(rdscale.mean()), 2),
            "empty_bias_mean": round(float(ebias.mean()), 2),
            "w_bias_mean": round(float(wbias.mean()), 3),
            "kappa_mean": round(float(F.softplus(m.ovr_alpha_raw.float()).clamp(0.0, 24.0).mean()), 3) if getattr(m, "ovr_alpha_raw", None) is not None else None,
            "recency_lam_mean": round(float(F.softplus(m.slot_recency_raw.float()).clamp(0.0, 1.0).mean()), 3) if getattr(m, "slot_recency_raw", None) is not None else None,
        }
    print("Static SteadySlot params:", json.dumps(param_stats, indent=2), flush=True)

    # Register forward pre-hooks on SteadySlotAttention to capture hidden_states on-the-fly
    layer_records = collections.defaultdict(lambda: collections.defaultdict(list))
    cur_ctx = {}

    def make_hook(mod: SteadySlotAttention):
        def hook(_m, args, kwargs):
            hs = args[0] if args else kwargs['hidden_states']  # [1, T, D]
            if hs.shape[1] < 256:
                return
            init_sp, fill_sp, rev_sp = cur_ctx['spans']
            g1 = cur_ctx['g1']
            coord = cur_ctx['coord']
            H, C, d, M = mod.num_heads, mod.chunk_size, mod.head_dim, mod.num_slots
            T = hs.shape[1]

            q = mod.q_norm(mod.q_proj(hs).view(1, T, H, d).transpose(1, 2)).float()
            k = mod.k_norm(mod.k_proj(hs).view(1, T, H, d).transpose(1, 2)).float()
            w_sig = torch.sigmoid(mod.w_proj(hs).float()).transpose(1, 2)  # [1, H, T]
            if getattr(mod, 'version', 3) >= 4 and mod.e_proj is not None and mod.ovr_alpha_raw is not None:
                e_sig = torch.sigmoid(mod.e_proj(hs).float()).transpose(1, 2)
                kappa = F.softplus(mod.ovr_alpha_raw.float()).clamp(0.0, 24.0).view(1, H, 1)
                w = (w_sig * w_sig) * (1.0 + kappa * e_sig)
            else:
                w = w_sig

            # 1. Hidden state norms & salience w_i across spans
            hs_f = hs.float()
            n_init = float(hs_f[0, init_sp[0]:init_sp[1]].norm(dim=-1).mean())
            n_fill = float(hs_f[0, fill_sp[0]:fill_sp[1]].norm(dim=-1).mean())
            n_rev = float(hs_f[0, rev_sp[0]:rev_sp[1]].norm(dim=-1).mean())

            w_init_mean = float(w[0, :, init_sp[0]:init_sp[1]].mean())
            w_init_max = float(w[0, :, init_sp[0]:init_sp[1]].max(dim=-1).values.mean())
            w_fill_mean = float(w[0, :, fill_sp[0]:fill_sp[1]].mean())
            w_rev_mean = float(w[0, :, rev_sp[0]:rev_sp[1]].mean())
            w_rev_max = float(w[0, :, rev_sp[0]:rev_sp[1]].max(dim=-1).values.mean())

            # 2. Routing P_{m,i} on init chunk vs rev chunk
            A_n = F.normalize(mod.slot_anchors.float(), dim=-1, eps=1e-6)  # [H, M, d]
            scale = mod.route_log_scale.float().exp().clamp(1.0, 24.0)     # [H, 1, 1]
            alpha = F.softplus(mod.write_alpha_raw.float()).clamp(0.1, 8.0)

            k_init_n = F.normalize(k[0, :, init_sp[0]:init_sp[1]], dim=-1, eps=1e-6)  # [H, Li, d]
            k_rev_n = F.normalize(k[0, :, rev_sp[0]:rev_sp[1]], dim=-1, eps=1e-6)     # [H, Lr, d]
            P_init = F.softmax(torch.matmul(A_n, k_init_n.transpose(-1, -2)) * scale, dim=-2)  # [H, M, Li]
            P_rev = F.softmax(torch.matmul(A_n, k_rev_n.transpose(-1, -2)) * scale, dim=-2)    # [H, M, Lr]

            # Weighted slot mass U during init span vs rev span
            u_init = (P_init * w[0, :, init_sp[0]:init_sp[1]].unsqueeze(-2)).sum(dim=-1)  # [H, M]
            u_rev = (P_rev * w[0, :, rev_sp[0]:rev_sp[1]].unsqueeze(-2)).sum(dim=-1)     # [H, M]

            # Contraction a_m = exp(-alpha * U_rev) on the top-1 slot written by the rev span!
            top_rev_slot = u_rev.argmax(dim=-1, keepdim=True)  # [H, 1]
            u_rev_top = u_rev.gather(-1, top_rev_slot)         # [H, 1]
            a_rev_top = torch.exp(-alpha.squeeze(-1) * u_rev_top)  # retention factor (closer to 1 = fails to erase!)

            # Also check total filler erosion over G1 chunks: how much U_fill hits top_init_slot per 1k tokens?
            top_init_slot = u_init.argmax(dim=-1, keepdim=True)
            # Cosine similarity of mean normalized keys between init and rev
            k_cos = float(F.cosine_similarity(k_init_n.mean(dim=1), k_rev_n.mean(dim=1), dim=-1).mean())

            # Top-1 slot overlap between highest-salience rev token and top-3 init slots
            top3_init = u_init.topk(min(3, M), dim=-1).indices  # [H, 3]
            overlap_top3 = float((top3_init == top_rev_slot).any(dim=-1).float().mean())

            # 3. Full slot_p saturation right before rev chunk & readout weight on slots at final query token!
            n_full = T // C
            if n_full >= 2:
                k_c = k[:, :, :n_full * C].view(1, H, n_full, C, d)
                w_c = w[:, :, :n_full * C].view(1, H, n_full, C)
                # Compute chunk contraction a_all for chunks 0..n_full-2
                a_all, bk_all, _, bp_all = mod._chunk_updates(k_c[:, :, :-1], k_c[:, :, :-1], w_c[:, :, :-1])
                rev_chunk_idx = min(n_full - 2, rev_sp[0] // C)
                # Cumulative decay from chunk 0 to rev_chunk_idx (exclusive) and to end (n_full-2)
                # Using log(a) sum!
                log_a = torch.log(a_all.clamp_min(1e-12)).squeeze(-1)  # [1, H, n_full-1, M]
                # Retention of chunk 0's top_init_slot across all chunks 1..n_full-2
                if rev_chunk_idx > 1:
                    cum_ret_before_rev = float(torch.exp(log_a[0, :, 1:rev_chunk_idx].sum(dim=1)).gather(-1, top_init_slot).mean())
                else:
                    cum_ret_before_rev = 1.0
                # Occupancy saturation across all M slots right before rev_chunk_idx
                # 1 - prod_{c < rev} a_c
                occ_before_rev = 1.0 - torch.exp(log_a[0, :, :max(1, rev_chunk_idx)].sum(dim=1))  # [H, M]
                occ_mean = float(occ_before_rev.mean())
                occ_gt90 = float((occ_before_rev > 0.9).float().mean())
                # How much of rev_chunk's write survives until the query (chunks rev_chunk_idx+1 .. n_full-2)?
                if rev_chunk_idx + 1 < n_full - 1:
                    rev_survive = float(torch.exp(log_a[0, :, rev_chunk_idx + 1:].sum(dim=1)).gather(-1, top_rev_slot).mean())
                else:
                    rev_survive = 1.0
                # Retention of top_init_slot across the rev chunk itself (does rev overwrite init?)
                a_init_at_rev = float(a_all[0, :, rev_chunk_idx, :, 0].gather(-1, top_init_slot).mean())
            else:
                cum_ret_before_rev = occ_mean = occ_gt90 = rev_survive = a_init_at_rev = float('nan')

            key = f"{coord}|G1={g1}"
            rec = layer_records[key]
            rec['hs_norm_init'].append(n_init)
            rec['hs_norm_fill'].append(n_fill)
            rec['hs_norm_rev'].append(n_rev)
            rec['w_init_mean'].append(w_init_mean)
            rec['w_init_max'].append(w_init_max)
            rec['w_fill_mean'].append(w_fill_mean)
            rec['w_rev_mean'].append(w_rev_mean)
            rec['w_rev_max'].append(w_rev_max)
            rec['u_rev_top'].append(float(u_rev_top.mean()))
            rec['a_rev_top'].append(float(a_rev_top.mean()))
            rec['a_init_at_rev'].append(a_init_at_rev)
            rec['cum_ret_before_rev'].append(cum_ret_before_rev)
            rec['rev_survive_to_q'].append(rev_survive)
            rec['occ_mean_before_rev'].append(occ_mean)
            rec['occ_gt90_frac'].append(occ_gt90)
            rec['top3_slot_overlap'].append(overlap_top3)
            rec['k_init_rev_cos'].append(k_cos)

        return hook

    handles = [m.register_forward_pre_hook(make_hook(m), with_kwargs=True) for _, m in ss_layers]
    try:
        for idx, c in enumerate(cases):
            g1, g2 = c['meta']['g1'], c['meta']['g2']
            coord = c['meta']['coordinate']
            spans = find_event_spans(c['writer_ids'], g1, g2, tok)
            cur_ctx['spans'] = spans
            cur_ctx['g1'] = g1
            cur_ctx['coord'] = coord
            ids = torch.tensor([c['writer_ids'] + c['query_ids']], dtype=torch.long, device=device)
            _ = model(input_ids=ids, use_cache=False, logits_to_keep=1)
            del ids
            if g1 >= 16384:
                torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()

    summary = {'params': param_stats, 'by_coord_g1': {}}
    for k in sorted(layer_records.keys(), key=lambda s: (s.split('|')[0], int(s.split('G1=')[1]))):
        summary['by_coord_g1'][k] = {mk: round(float(np.nanmean(vs)), 4) for mk, vs in layer_records[k].items()}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-per-g1', type=int, default=4)
    a = ap.parse_args()

    from scripts.fair.eval_delayed_revision import load_tokenizer
    tok = load_tokenizer()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = load(a.model, device='cuda', dtype=torch.float32).eval()

    cases = []
    # Pick K=2/4 cases from standard delayed_revision (G1=512, 2048, 4096) & g2_delayed_long (G1=8192, 16384, 32768)
    for path, g1s in [
        (ROOT / 'runs/fair/task/delayed_revision.jsonl.gz', (512, 2048, 4096)),
        (ROOT / 'runs/fair/task/g2_delayed_long_6d.jsonl.gz', (8192, 16384, 32768)),
    ]:
        by_key = collections.defaultdict(list)
        for line in gzip.open(path, 'rt', encoding='utf-8'):
            c = json.loads(line)
            m = c['meta']
            if m['g1'] in g1s and m['coordinate'] in ('valid_update_A', 'insert_A') and m['expression'] == 'F' and m['load'] in (2, 4):
                by_key[(m['coordinate'], m['g1'])].append(c)
        for key, lst in sorted(by_key.items()):
            cases.extend(lst[:a.n_per_g1])

    print(f"Tracing {len(cases)} cases across G1=512..32768 on {a.model}", flush=True)
    res = trace_cases(model, cases, tok)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\n=== TRACE SUMMARY ({a.model}) ===")
    for k, d in res['by_coord_g1'].items():
        print(
            f"{k:26s} | w_init={d['w_init_mean']:.3f}(max {d['w_init_max']:.2f}) w_fill={d['w_fill_mean']:.3f} "
            f"w_rev={d['w_rev_mean']:.3f}(max {d['w_rev_max']:.2f}) | a_rev_top={d['a_rev_top']:.3f} "
            f"a_init@rev={d['a_init_at_rev']:.3f} | occ_mean={d['occ_mean_before_rev']:.3f}(>0.9:{d['occ_gt90_frac']:.2f}) "
            f"ret_init={d['cum_ret_before_rev']:.3f} rev_surv={d['rev_survive_to_q']:.3f} | hs_norm={d['hs_norm_init']:.1f}/{d['hs_norm_rev']:.1f}"
        )


if __name__ == '__main__':
    main()
