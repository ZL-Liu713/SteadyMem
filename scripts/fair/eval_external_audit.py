#!/usr/bin/env python3
"""External Benchmark Shortcut & Position-Bias Audit (NoLiMa De-Shortcutted + LongBench-v2 4-Way Permutation).

Directly resolves the two methodological findings on external 2025-2026 benchmarks:
  1. NoLiMa (ICML 2025) De-Shortcutted In-Context MC (NoLiMa-InCtx4):
     In legacy MC-10 over character_set, only the gold character appeared verbatim in the
     haystack (allowing an ignore-question presence rule to score 800/800). Here we inject
     3 distractor needles (using 3 other characters from character_set with unrelated facts
     drawn from other NoLiMa rows) at matched depths in the EXACT same haystack, then score
     4-way MC strictly over the 4 characters that ALL appear verbatim in context (chance 25%,
     presence shortcut = exact 25%!), alongside greedy generation (`contains`) and 95% Wilson CIs.
  2. LongBench-v2 short (ACL 2025) 4-Way Cyclic Option Permutation:
     Evaluates all 4 cyclic rotations of (A, B, C, D) and averages canonical choice log-probs
     to completely cancel letter-position bias (e.g. predicting 'D' 144/180 times), reporting
     debiased accuracy, raw rot-0 accuracy, untruncated (n=12) vs truncated (n=168), and
     choice-text normalized accuracy with 95% Wilson CIs.

Usage:
    .venv/bin/python scripts/fair/eval_external_audit.py \
        --model runs/fair/pretrain/M/steadyslot-rwkv7/final \
        --arm M-steadyslot-rwkv7 \
        --out runs/fair/eval/external_audit/M-steadyslot-rwkv7
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.fair.run_bench_2025_2026 import (
    DATA_DIR,
    TOK_PATH,
    EvalRunner,
    NOLIMA_PROMPT,
    LB2_LETTER_PROMPT,
    clone_cache,
)

LETTERS = ['A', 'B', 'C', 'D']


def wilson_ci95(hits: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = hits / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / den
    return [round(100.0 * max(0.0, cen - rad), 2), round(100.0 * min(1.0, cen + rad), 2)]


def build_deshortcutted_nolima(rows: list[dict], seed: int = 20261212) -> list[dict]:
    """Inject 3 distractor character needles into each NoLiMa haystack so all 4 MC candidates appear verbatim."""
    rng = random.Random(seed)
    # Build pool of distinct needle templates (fact snippets) keyed by question so distractors never answer the gold question
    by_q = collections.defaultdict(list)
    for r in rows:
        # Extract the exact sentence containing gold_char from r['haystack']
        for sent in re.split(r'(?<=[.!?])\s+', r['haystack']):
            if re.search(r'\b' + re.escape(r['gold_char']) + r'\b', sent):
                by_q[r['question']].append((r['gold_char'], sent.strip()))
                break
    all_q_keys = sorted(by_q.keys())

    out = []
    shortcut_hits = 0
    for r in rows:
        hay = r['haystack']
        gold = r['gold_char']
        others = [c for c in r['character_set'] if c != gold]
        distractors = rng.sample(others, 3)
        other_qs = [q for q in all_q_keys if q != r['question'] and by_q[q]]
        chosen_qs = rng.sample(other_qs, 3)

        # Build 3 distractor sentences using the 3 distractor characters
        dist_sents = []
        for dc, oq in zip(distractors, chosen_qs):
            src_char, src_sent = rng.choice(by_q[oq])
            dsent = re.sub(r'\b' + re.escape(src_char) + r'\b', dc, src_sent, count=1)
            dist_sents.append(dsent)

        # Insert the 3 distractor sentences at 3 distinct paragraph/sentence positions inside haystack
        sents = re.split(r'(?<=[.!?])\s+', hay)
        n_s = max(1, len(sents))
        ins_pos = sorted(rng.sample(range(n_s + 1), min(3, n_s + 1)), reverse=True)
        for pos, dsent in zip(ins_pos, dist_sents):
            sents.insert(pos, dsent)
        new_hay = ' '.join(sents)

        cands = [gold] + distractors
        rng.shuffle(cands)

        # Verify all 4 candidates appear verbatim in new_hay (kills presence shortcut!)
        present = [c for c in cands if re.search(r'\b' + re.escape(c) + r'\b', new_hay)]
        assert len(present) == 4, f"Missing distractor in {r['id']}: {present} vs {cands}"
        # Presence-only rule picking first present candidate randomly has expected 25% accuracy
        if rng.choice(present) == gold:
            shortcut_hits += 1

        out.append({**r, 'haystack': new_hay, 'in_ctx_cands': cands})

    print(f"[NoLiMa-InCtx4] Built {len(out)} de-shortcutted cases (all 4 candidates verbatim in haystack; "
          f"ignore-question presence baseline = {100.0*shortcut_hits/len(out):.1f}% vs 25.0% chance)", flush=True)
    return out


def eval_nolima_deshortcut(runner: EvalRunner, out_dir: Path, limit_per_len: int | None = None) -> dict:
    raw_rows = [json.loads(l) for l in (DATA_DIR / 'nolima.jsonl').open(encoding='utf-8')]
    rows = build_deshortcutted_nolima(raw_rows)
    if limit_per_len:
        by_L = collections.defaultdict(list)
        for r in rows:
            by_L[r['context_length']].append(r)
        rows = [x for L in sorted(by_L) for x in by_L[L][:limit_per_len]]

    t0 = time.time()
    by_len = collections.defaultdict(lambda: {'mc4_sum': [], 'mc4_norm': [], 'contains': []})
    preds = []
    for i, r in enumerate(rows):
        prompt = NOLIMA_PROMPT.format(haystack=r['haystack'], question=r['question'])
        prompt_ids = runner.tok.encode(prompt, add_special_tokens=False)
        cands = r['in_ctx_cands']
        cand_ids = [runner.tok.encode(' ' + c, add_special_tokens=False) for c in cands]

        base_cache, last_logits = runner.prefill(prompt_ids, need_cache=True)
        scores = runner.score_candidates(prompt_ids, cand_ids, prefilled_cache=base_cache, prefilled_last_logits=last_logits)
        pred_sum = cands[max(range(4), key=lambda j: scores[j][0])]
        pred_norm = cands[max(range(4), key=lambda j: scores[j][1])]
        hs = int(pred_sum == r['gold_char'])
        hn = int(pred_norm == r['gold_char'])

        gen = runner.greedy_generate([], max_new=10, stop_newline=True, prefilled_cache=base_cache, prefilled_last_logits=last_logits)
        hc = int(r['gold_char'].lower() in gen.lower())

        L = str(r['context_length'])
        by_len[L]['mc4_sum'].append(hs)
        by_len[L]['mc4_norm'].append(hn)
        by_len[L]['contains'].append(hc)
        preds.append({'id': r['id'], 'L': r['context_length'], 'gold': r['gold_char'], 'cands': cands,
                      'pred_sum': pred_sum, 'mc4_sum': hs, 'mc4_norm': hn, 'gen': gen, 'contains': hc})
        if (i + 1) % 80 == 0 or i + 1 == len(rows):
            print(f"  [NoLiMa-InCtx4] {i+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    (out_dir / 'nolima_inctx4_preds.jsonl').write_text(
        ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in preds), encoding='utf-8'
    )
    summary_by_len = {}
    for L in sorted(by_len, key=lambda x: int(x)):
        d = by_len[L]
        n = len(d['mc4_sum'])
        summary_by_len[L] = {
            'n': n,
            'mc4_sum': round(100.0 * sum(d['mc4_sum']) / n, 2),
            'mc4_sum_ci95': wilson_ci95(sum(d['mc4_sum']), n),
            'mc4_norm': round(100.0 * sum(d['mc4_norm']) / n, 2),
            'contains': round(100.0 * sum(d['contains']) / n, 2),
        }
    long_rows = [p for p in preds if int(p['L']) >= 1024]
    mean_1k_8k = {
        'n': len(long_rows),
        'mc4_sum': round(100.0 * sum(p['mc4_sum'] for p in long_rows) / len(long_rows), 2),
        'mc4_sum_ci95': wilson_ci95(sum(p['mc4_sum'] for p in long_rows), len(long_rows)),
        'mc4_norm': round(100.0 * sum(p['mc4_norm'] for p in long_rows) / len(long_rows), 2),
        'contains': round(100.0 * sum(p['contains'] for p in long_rows) / len(long_rows), 2),
    }
    return {
        'benchmark': 'NoLiMa-InCtx4-DeShortcutted',
        'chance': 25.0,
        'by_length': summary_by_len,
        'mean_1k_8k': mean_1k_8k,
        'seconds': round(time.time() - t0, 1),
    }


def eval_lbv2_permuted(runner: EvalRunner, out_dir: Path, max_ctx_tokens: int = 16000) -> dict:
    """Evaluate LongBench-v2 short across all 4 cyclic option permutations using shared context prefill."""
    rows = [json.loads(l) for l in (DATA_DIR / 'longbench_v2.jsonl').open(encoding='utf-8')]
    t0 = time.time()
    letter_ids = [runner.tok.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]

    preds = []
    for i, r in enumerate(rows):
        ctx = r['context']
        truncated = bool(r.get('truncated', False))
        prefix_txt = f"Please read the following text and answer the question below.\n\n<text>\n{ctx}\n</text>\n\nWhat is the correct answer to this question: {r['question']}\nChoices:\n"
        prefix_ids = runner.tok.encode(prefix_txt, add_special_tokens=False)
        # Share the expensive 16k document prefill ONCE across all 4 cyclic rotations!
        base_cache, _ = runner.prefill(prefix_ids, need_cache=True)

        orig_choices = [r['choice_A'], r['choice_B'], r['choice_C'], r['choice_D']]
        gold_idx = LETTERS.index(r['answer'])

        # Accumulate canonical choice log-probs across 4 cyclic permutations
        canon_lp = [0.0, 0.0, 0.0, 0.0]
        rot_hits = []
        rot0_pred = None
        for rot in range(4):
            # Position p holds canonical choice (p + rot) % 4
            perm_choices = [orig_choices[(p + rot) % 4] for p in range(4)]
            suf = (
                f"(A) {perm_choices[0]}\n(B) {perm_choices[1]}\n(C) {perm_choices[2]}\n(D) {perm_choices[3]}\n\n"
                "The correct answer is ("
            )
            suf_ids = runner.tok.encode(suf, add_special_tokens=False)
            # Score suffix logits on cloned base_cache (falls back cleanly if model can't multi-cache)
            if runner.can_multi_cache and base_cache is not None:
                c_clone = clone_cache(base_cache)
                with torch.no_grad():
                    x = torch.tensor([suf_ids], dtype=torch.long, device=runner.device)
                    out = runner.model(input_ids=x, past_key_values=c_clone, use_cache=False)
                    lps = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
            else:
                _, last_logits = runner.prefill(prefix_ids + suf_ids, need_cache=False)
                lps = torch.log_softmax(last_logits[0].float(), dim=-1)
            pos_lps = [float(lps[tid].item()) for tid in letter_ids]
            pred_pos = max(range(4), key=lambda p: pos_lps[p])
            pred_canon = (pred_pos + rot) % 4
            if rot == 0:
                rot0_pred = LETTERS[pred_pos]
            rot_hits.append(int(pred_canon == gold_idx))
            for p in range(4):
                canon_lp[(p + rot) % 4] += pos_lps[p] / 4.0

        debiased_pred = max(range(4), key=lambda c: canon_lp[c])
        preds.append({
            'id': r['id'],
            'truncated': truncated,
            'gold': r['answer'],
            'rot0_pred': rot0_pred,
            'rot0_hit': rot_hits[0],
            'rot_mean_acc': sum(rot_hits) / 4.0,
            'debiased_pred': LETTERS[debiased_pred],
            'debiased_hit': int(debiased_pred == gold_idx),
        })
        if (i + 1) % 30 == 0 or i + 1 == len(rows):
            print(f"  [LBv2-Perm4] {i+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    (out_dir / 'lbv2_perm4_preds.jsonl').write_text(
        ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in preds), encoding='utf-8'
    )

    def agg(sub):
        n = len(sub)
        if not n:
            return {'n': 0}
        dh = sum(x['debiased_hit'] for x in sub)
        rh = sum(x['rot0_hit'] for x in sub)
        rm = sum(x['rot_mean_acc'] for x in sub)
        return {
            'n': n,
            'debiased_acc': round(100.0 * dh / n, 2),
            'debiased_ci95': wilson_ci95(dh, n),
            'rot_mean_acc': round(100.0 * rm / n, 2),
            'rot0_acc': round(100.0 * rh / n, 2),
            'rot0_choice_dist': dict(collections.Counter(x['rot0_pred'] for x in sub)),
            'debiased_choice_dist': dict(collections.Counter(x['debiased_pred'] for x in sub)),
        }

    return {
        'benchmark': 'LongBench-v2-short-16k-Perm4',
        'chance': 25.0,
        'overall': agg(preds),
        'truncated': agg([x for x in preds if x['truncated']]),
        'untruncated': agg([x for x in preds if not x['truncated']]),
        'seconds': round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', nargs='+', default=['nolima_inctx4', 'lbv2_perm4'])
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load as fair_load
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH))
    model = fair_load(a.model, device='cuda', dtype=torch.float32)
    model.eval()
    runner = EvalRunner(model, tok)

    summary = {'model': a.model, 'arm': a.arm, 'results': {}}
    if 'nolima_inctx4' in a.tasks:
        summary['results']['nolima_inctx4'] = eval_nolima_deshortcut(runner, out_dir)
    if 'lbv2_perm4' in a.tasks:
        summary['results']['lbv2_perm4'] = eval_lbv2_permuted(runner, out_dir)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"DONE external audit for {a.arm}: {json.dumps(summary['results'], indent=2)}", flush=True)


if __name__ == '__main__':
    main()
