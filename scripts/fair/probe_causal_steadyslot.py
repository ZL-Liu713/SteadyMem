#!/usr/bin/env python3
"""Causal intervention (P0.2) and same-entity revision slot hit-rate probe (P0.3).

Evaluates a frozen SteadySlot checkpoint on dev.jsonl.gz (never T*!):
  1. Causal Readout Interventions on long-gap worlds (gap in {1024, 2048, 3072}):
     - baseline:      unmodified SteadySlot v3 forward/decode
     - mask_slots:    sets persistent slot logits to -inf at readout (isolates exact 2C=256 local window!)
     - zero_slot_v:   zeros persistent slot values V_slot at readout (preserves slot attention mass sink)
     - shuffle_slots: derangement permutation of V_slot relative to K_slot (breaks content-addressed binding)
     Evaluates all 384 long-gap dev worlds on update_t2_A, update_t2_B (exact Joint>=1k) and t0_B (K=8 capacity).
  2. Same-Entity Revision Slot Hit Rate (P0.3):
     Locates exact entity name occurrences in writer text at initial write (t0) vs revision write (t1/t2)
     across long-gap update_t2 episodes, and computes per-layer, per-head:
       - top1_same_hit:  P(argmax_m P_m(e, rev) == argmax_m P_m(e, init))
       - soft_same_dot:  E[sum_m P_m(e, init) * P_m(e, rev)]
       - top1_diff_hit:  P(argmax_m P_m(e1) == argmax_m P_m(e2)) for distinct entities e1 != e2
       - soft_diff_dot:  E[sum_m P_m(e1) * P_m(e2)]
       - random_chance:  1 / M (= 1.5625% for M=64)
"""
from __future__ import annotations

import argparse
import collections
import gzip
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
from steadymem.dev.lenient import decode as dev_decode, lenient_correct, first_line

EOS = 2
TARGET_COORDS = {'update_t2_A', 'update_t2_B', 't0_B'}
LONG_GAPS = {1024, 2048, 3072}


def set_ablate_mode(slot_layers, mode: str | None, seed: int = 20261207):
    gen = torch.Generator().manual_seed(seed)
    for idx, layer in slot_layers:
        layer._ablate_mode = mode
        if mode == 'shuffle_slots':
            M = layer.num_slots
            # Fixed random derangement (no slot stays at its own index)
            perm = torch.randperm(M, generator=gen)
            for i in range(M):
                if perm[i].item() == i:
                    j = (i + 1) % M
                    perm[i], perm[j] = perm[j].clone(), perm[i].clone()
            layer._ablate_perm = perm.to(next(layer.parameters()).device)
        else:
            layer._ablate_perm = None


@torch.no_grad()
def eval_subset(model, cases: list[dict], tokenizer, max_tokens_per_batch: int = 131072, max_batch: int = 64, cap: int = 32) -> dict:
    device = next(model.parameters()).device
    groups = collections.defaultdict(list)
    for c in cases:
        groups[len(c['writer_ids']) + len(c['query_ids'])].append(c)
    import inspect
    _fwd_kw = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}

    t0 = time.time()
    by_world = collections.defaultdict(dict)
    k8_t0b = []
    all_lenient = []
    all_xt = []
    for length in sorted(groups):
        todo = groups[length]
        bs = max(1, min(max_batch, max_tokens_per_batch // length))
        for i in range(0, len(todo), bs):
            block = todo[i:i + bs]
            ids = torch.tensor([c['writer_ids'] + c['query_ids'] for c in block], dtype=torch.long, device=device)
            out = model(input_ids=ids, use_cache=True, **_fwd_kw)
            cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
            toks = [nxt]
            for _ in range(cap - 1):
                if bool((torch.stack(toks, 1) == EOS).any(1).all()):
                    break
                out = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
                toks.append(nxt)
            gen = torch.stack(toks, 1).tolist()
            for c, g in zip(block, gen):
                if EOS in g:
                    g = g[:g.index(EOS) + 1]
                text = dev_decode(g)
                ok = bool(lenient_correct(text, c['gold']))
                head = first_line(text).split(' (')[0].strip()
                xt = (not ok) and head in {v.lower() for v in c.get('values', ())}
                m = c['meta']
                coord = m['coordinate']
                all_lenient.append(float(ok))
                all_xt.append(float(xt))
                if coord in ('update_t2_A', 'update_t2_B'):
                    by_world[(m['world_id'], m['load'], m['gap'])][coord] = ok
                elif coord == 't0_B' and m['load'] == 8:
                    k8_t0b.append(float(ok))

    j_all, j_k2, j_k8 = [], [], []
    for (_wid, load, _gap), d in by_world.items():
        if 'update_t2_A' in d and 'update_t2_B' in d:
            both = float(d['update_t2_A'] and d['update_t2_B'])
            j_all.append(both)
            if load == 2:
                j_k2.append(both)
            elif load == 8:
                j_k8.append(both)

    return {
        'n_cases': len(cases),
        'n_worlds': len(j_all),
        'joint_1k': round(100.0 * float(np.mean(j_all)), 2) if j_all else None,
        'k2_1k': round(100.0 * float(np.mean(j_k2)), 2) if j_k2 else None,
        'k8_1k': round(100.0 * float(np.mean(j_k8)), 2) if j_k8 else None,
        'k8_t0b_1k': round(100.0 * float(np.mean(k8_t0b)), 2) if k8_t0b else None,
        'lenient_subset': round(100.0 * float(np.mean(all_lenient)), 2) if all_lenient else None,
        'crosstalk_subset': round(100.0 * float(np.mean(all_xt)), 2) if all_xt else None,
        'seconds': round(time.time() - t0, 1),
    }


def score_text(text: str, gold: str, values: list[str]) -> tuple[bool, bool]:
    """Match steadymem.dev.evaluate lenient scoring convention."""
    try:
        from steadymem.research.native_kda_reliability.scoring import score_answer
        r = score_answer(text, gold, values)
        return bool(r['lenient']), bool(r.get('crosstalk', False))
    except Exception:
        norm = lambda s: re.sub(r'\s+', ' ', s.strip().lower()).strip('.,;:!?"\'')
        nt, ng = norm(text), norm(gold)
        ok = (nt == ng) or (ng in nt and len(ng) > 0)
        xt = (not ok) and any(norm(v) != ng and norm(v) in nt for v in values if v)
        return ok, xt


def find_all_subseq(seq: list[int], sub: list[int]) -> list[int]:
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return []
    hits = []
    i = 0
    while i <= n - m:
        if seq[i:i + m] == sub:
            hits.append(i)
            i += m
        else:
            i += 1
    return hits


def find_entity_end_tokens(tokenizer, wids: list[int], ent_re: re.Pattern) -> dict[str, list[int]]:
    """Map each entity string found in decoded wids to exact last-token indices in wids."""
    toks = tokenizer.convert_ids_to_tokens(wids)
    # Build piecewise text mirroring SentencePiece '▁' -> ' ' with exact char->token map
    pieces = []
    char_to_tok = []
    for ti, tk in enumerate(toks):
        if tk in ('<s>', '</s>', '<unk>', '<pad>'):
            p = ' '
        elif tk == '<0x0A>':
            p = '\n'
        else:
            p = tk.replace('\u2581', ' ')
        pieces.append(p)
        char_to_tok.extend([ti] * len(p))
    full_text = ''.join(pieces)
    ent_spans: dict[str, list[int]] = {}
    for m in ent_re.finditer(full_text):
        ent = m.group(1).lower()
        end_tok = char_to_tok[m.end() - 1]
        ent_spans.setdefault(ent, []).append(end_tok)
    # Deduplicate overlapping hits
    for ent in list(ent_spans.keys()):
        ps = sorted(set(ent_spans[ent]))
        dedup = [ps[0]]
        for p in ps[1:]:
            if p - dedup[-1] >= 3:
                dedup.append(p)
        ent_spans[ent] = dedup
    return ent_spans


@torch.no_grad()
def measure_same_slot_hit_rate(model, slot_layers, cases: list[dict], tokenizer, n_worlds: int = 96) -> dict:
    """Measure exact P(m*(e, rev) == m*(e, init)) across entity revisions vs distinct entities."""
    from einops import rearrange
    from steadymem.research.native_kda_reliability import data as native_data

    lex_D = native_data.LEXICONS['D']
    all_entities = [lbl + ' ' + noun for lbl in lex_D['labels'] for noun in lex_D['nouns']]

    # Pick unique update_t2_A episodes evenly across loads K in {2,4,6,8} so K>=4 yields distinct-entity collision pairs
    by_load: dict[int, list[dict]] = collections.defaultdict(list)
    seen_w = set()
    for c in cases:
        m = c['meta']
        if m['coordinate'] == 'update_t2_A' and m['world_id'] not in seen_w:
            seen_w.add(m['world_id'])
            by_load[int(m['load'])].append(c)
    picked = []
    per_load = max(1, n_worlds // max(1, len(by_load)))
    for ld in sorted(by_load):
        picked.extend(by_load[ld][:per_load])
    picked = picked[:n_worlds]

    captured = {}
    hooks = []
    for idx, layer in slot_layers:
        def _mk(li):
            def _h(mod, args, kwargs):
                captured[li] = (args[0] if args else kwargs['hidden_states']).detach()
            return _h
        hooks.append(layer.register_forward_pre_hook(_mk(idx), with_kwargs=True))

    stats = {idx: {'same_top1': [], 'same_soft': [], 'diff_top1': [], 'diff_soft': [], 'n_pairs': 0} for idx, _ in slot_layers}
    ent_re = re.compile(r'\b(' + '|'.join(re.escape(e) for e in sorted(all_entities, key=len, reverse=True)) + r')\b', re.I)

    n_matched_worlds = 0
    for c in picked:
        wids = c['writer_ids']
        ent_spans = find_entity_end_tokens(tokenizer, wids, ent_re)
        rev_ents = [e for e, ps in ent_spans.items() if len(ps) >= 2]
        init_ents = [e for e, ps in ent_spans.items() if len(ps) >= 1]
        if not rev_ents or len(init_ents) < 1:
            continue
        n_matched_worlds += 1

        captured.clear()
        x = torch.tensor([wids], dtype=torch.long, device=next(model.parameters()).device)
        model(input_ids=x, use_cache=False)

        for idx, layer in slot_layers:
            h = captured[idx]
            H = layer.num_heads
            k = layer.k_norm(rearrange(layer.k_proj(h), 'b t (h d) -> b h t d', h=H)).float()[0]  # [H, T, d]
            A_n = F.normalize(layer.slot_anchors.float(), dim=-1, eps=1e-6)                       # [H, M, d]
            k_n = F.normalize(k, dim=-1, eps=1e-6)                                                # [H, T, d]
            scale = layer.route_log_scale.float().exp().clamp(1.0, 24.0)                          # [H, 1, 1]

            def route_at(pos: int) -> torch.Tensor:
                # returns [H, M]
                logits = torch.einsum('hmd,hd->hm', A_n, k_n[:, pos, :]) * scale.squeeze(-1)
                return torch.softmax(logits, dim=-1)

            for e in rev_ents:
                ps = ent_spans[e]
                # Compare earliest occurrence (t0) with latest occurrence (t2 revision across gap!)
                p0, p_last = route_at(ps[0]), route_at(ps[-1])
                top_eq = (p0.argmax(dim=-1) == p_last.argmax(dim=-1)).float().mean().item()
                soft_dot = (p0 * p_last).sum(dim=-1).mean().item()
                stats[idx]['same_top1'].append(top_eq)
                stats[idx]['same_soft'].append(soft_dot)
                stats[idx]['n_pairs'] += 1

            # Distinct-entity collision rate at initial occurrences
            init_routes = [route_at(ent_spans[e][0]) for e in init_ents[:6]]
            for a_i in range(len(init_routes)):
                for b_i in range(a_i + 1, len(init_routes)):
                    pa, pb = init_routes[a_i], init_routes[b_i]
                    stats[idx]['diff_top1'].append((pa.argmax(dim=-1) == pb.argmax(dim=-1)).float().mean().item())
                    stats[idx]['diff_soft'].append((pa * pb).sum(dim=-1).mean().item())

    for hk in hooks:
        hk.remove()

    M = slot_layers[0][1].num_slots
    out = {'n_worlds_matched': n_matched_worlds, 'num_slots': M, 'random_chance_pct': round(100.0 / M, 3), 'layers': {}}
    all_st, all_dt = [], []
    for idx, d in stats.items():
        if not d['same_top1']:
            continue
        st = 100.0 * float(np.mean(d['same_top1']))
        ss = 100.0 * float(np.mean(d['same_soft']))
        dt = 100.0 * float(np.mean(d['diff_top1'])) if d['diff_top1'] else float('nan')
        ds = 100.0 * float(np.mean(d['diff_soft'])) if d['diff_soft'] else float('nan')
        all_st.append(st)
        all_dt.append(dt)
        out['layers'][str(idx)] = {
            'n_pairs': d['n_pairs'],
            'same_top1_pct': round(st, 2),
            'same_soft_pct': round(ss, 2),
            'diff_top1_pct': round(dt, 2),
            'diff_soft_pct': round(ds, 2),
            'lift_vs_random': round(st / (100.0 / M), 2),
            'lift_vs_diff': round(st / max(dt, 1e-6), 2),
        }
    out['mean_same_top1_pct'] = round(float(np.mean(all_st)), 2) if all_st else None
    out['mean_diff_top1_pct'] = round(float(np.mean(all_dt)), 2) if all_dt else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--cases', default=str(ROOT / 'runs/fair/task/dev.jsonl.gz'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--hit-worlds', type=int, default=96)
    ap.add_argument('--max-tokens-per-batch', type=int, default=131072)
    ap.add_argument('--routing-only', action='store_true', help='update only same_slot_routing in existing --out json')
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
    model = load(args.model, device='cuda', dtype=torch.float32)
    model.eval()
    slot_layers = [(i, b.attn) for i, b in enumerate(model.model.layers)
                   if type(b.attn).__name__ == 'SteadySlotAttention']
    assert slot_layers, f'No SteadySlotAttention layers in {args.model}'

    cases = []
    with gzip.open(args.cases, 'rt') as f:
        for line in f:
            c = json.loads(line)
            m = c['meta']
            if m['gap'] in LONG_GAPS and m['coordinate'] in TARGET_COORDS:
                cases.append(c)
    print(f'[causal] loaded {len(cases)} long-gap target cases from {args.cases}', flush=True)

    out = Path(args.out)
    if args.routing_only and out.exists():
        result = json.loads(out.read_text())
    else:
        result = {'model': args.model, 'n_target_cases': len(cases), 'interventions': {}}
        for mode in (None, 'mask_slots', 'zero_slot_v', 'shuffle_slots'):
            key = 'baseline' if mode is None else mode
            set_ablate_mode(slot_layers, mode)
            res = eval_subset(model, cases, tokenizer, max_tokens_per_batch=args.max_tokens_per_batch)
            result['interventions'][key] = res
            print(f'[causal] {key}: {json.dumps(res)}', flush=True)
        set_ablate_mode(slot_layers, None)

    hit = measure_same_slot_hit_rate(model, slot_layers, cases, tokenizer, n_worlds=args.hit_worlds)
    result['same_slot_routing'] = hit
    print(f'[causal] routing hit: matched={hit["n_worlds_matched"]} mean_same={hit["mean_same_top1_pct"]}% vs diff={hit["mean_diff_top1_pct"]}% (rand={hit["random_chance_pct"]}%)', flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f'[causal] wrote {out}', flush=True)


if __name__ == '__main__':
    main()
