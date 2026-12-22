#!/usr/bin/env python3
"""Comprehensive Two-Way (world x seed) Paired Bootstrap & Audit Statistics (v2).

Addresses ALL statistical critiques from the ICML 2027 pre-submission reviews:
  1. Two-way paired bootstrap (resampling worlds AND adaptation seeds jointly, B=20,000),
     matching the exact sensitivity protocol of the independent evidence review, reported
     alongside world-only CIs.
  2. Explicit decomposition of Joint into:
       - valid_A_acc  (update_t2_A / valid_update_A)
       - valid_B_acc  (update_t2_B / valid_update_B)
       - joint_AB     (both A and B)
       - valid_and_ignored (both update_t2_A and ignored_t2_A)
       - gap=8192 extrapolation
  3. Proper resolution-floor p-value reporting (p < 1/B rather than clipped constant floor).
  4. External public benchmark CIs (Wilson / bootstrap) & exact two-sided McNemar tests on
     bench2026 (NoLiMa, OpenAI MRCR, LongBench-v2, MemoryAgentBench CR) and external audit.

Usage:
    python3 scripts/fair/stats_compare_v2.py --out runs/fair/eval/stats_v2_comprehensive.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / 'runs/fair'
PRIMARY_GAPS = {1024, 2048, 3072}


def two_way_bootstrap(D: np.ndarray, rng: np.random.Generator, B: int = 20000, cluster_unit: str = 'world_id') -> dict[str, Any]:
    """Paired two-way (seed x cluster) bootstrap on difference matrix D [n_seeds, n_clusters] (in pp)."""
    n, w = D.shape
    pt = float(np.nanmean(D))
    # 1. Cluster-only bootstrap (fixed seeds, resampling independent clusters)
    d_w = np.nanmean(D, axis=0)  # [w]
    w_samples = []
    chunk = 1000
    for _ in range(B // chunk):
        wi = rng.integers(0, w, size=(chunk, w))
        w_samples.append(np.nanmean(d_w[wi], axis=1))
    w_samples = np.concatenate(w_samples)
    w_lo, w_hi = float(np.percentile(w_samples, 2.5)), float(np.percentile(w_samples, 97.5))
    p_le_w = (np.sum(w_samples < 0.0) + 0.5 * np.sum(w_samples == 0.0) + 0.5) / (B + 1)
    p_world = float(min(1.0, max(1.0 / (B + 1), 2.0 * min(p_le_w, 1.0 - p_le_w))))

    # 2. Two-way (cluster x seed) bootstrap matching exact review formula
    if n > 1:
        tw_samples = []
        for _ in range(B // chunk):
            wi = rng.integers(0, w, size=(chunk, w))
            # means[chunk, n]
            means = np.nanmean(D[:, wi], axis=2).T
            si = rng.integers(0, n, size=(chunk, n))
            tw_samples.append(np.take_along_axis(means, si, axis=1).mean(axis=1))
        tw_samples = np.concatenate(tw_samples)
        tw_lo, tw_hi = float(np.percentile(tw_samples, 2.5)), float(np.percentile(tw_samples, 97.5))
        p_le_tw = (np.sum(tw_samples < 0.0) + 0.5 * np.sum(tw_samples == 0.0) + 0.5) / (B + 1)
        p_tw = float(min(1.0, max(1.0 / (B + 1), 2.0 * min(p_le_tw, 1.0 - p_le_tw))))
    else:
        tw_lo, tw_hi, p_tw = w_lo, w_hi, p_world

    return {
        'delta_pp': round(pt, 2),
        'world_ci95': [round(w_lo, 2), round(w_hi, 2)],
        'p_world': round(p_world, 6),
        'p_world_at_floor': bool(p_world <= 1.01 / (B + 1)),
        'twoway_ci95': [round(tw_lo, 2), round(tw_hi, 2)],
        'p_twoway': round(p_tw, 6),
        'n_seeds': int(n),
        'n_clusters': int(w),
        'n_worlds': int(w),
        'cluster_unit': cluster_unit,
    }


def load_legacy_e1_matrix(eval_dir: Path, arm: str, seeds: list[int], gaps: set[int]):
    """Load [n_seeds, n_worlds] matrices for update_t2_A, update_t2_B, joint_AB, valid_and_ignored, crosstalk."""
    seed_paths = [eval_dir / f'{arm}-s{s}' / 'answers.jsonl' for s in seeds] if seeds else [eval_dir / arm / 'answers.jsonl']
    mats = collections.defaultdict(list)
    keys_ref = None
    for p in seed_paths:
        if not p.exists():
            return None, None
        by_key = collections.defaultdict(dict)
        xt_by_key = collections.defaultdict(list)
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                g = int(r['gap'])
                if g not in gaps:
                    continue
                k = (r['world_id'], g, int(r['load']))
                coord = r['coordinate']
                by_key[k][coord] = bool(r['lenient'])
                if coord != 'missing_A':
                    xt_by_key[k].append(float(r['crosstalk']))
        keys = sorted(k for k, d in by_key.items() if 'update_t2_A' in d and 'update_t2_B' in d)
        if keys_ref is None:
            keys_ref = keys
        else:
            assert keys == keys_ref, f'Key mismatch in {p}'
        mats['A'].append([100.0 * float(by_key[k]['update_t2_A']) for k in keys])
        mats['B'].append([100.0 * float(by_key[k]['update_t2_B']) for k in keys])
        mats['joint'].append([100.0 * float(by_key[k]['update_t2_A'] and by_key[k]['update_t2_B']) for k in keys])
        mats['val_ign'].append([
            100.0 * float(by_key[k]['update_t2_A'] and by_key[k]['ignored_t2_A'])
            if 'ignored_t2_A' in by_key[k] else np.nan
            for k in keys
        ])
        mats['xt'].append([100.0 * float(np.mean(xt_by_key[k])) if xt_by_key[k] else np.nan for k in keys])
    return keys_ref, {m: np.array(v, dtype=np.float64) for m, v in mats.items()}


def load_delayed_matrix(eval_dir: Path, arm: str, seeds: list[int], g1_filter):
    """Load [n_seeds, n_base_ids] matrices from E1-Delayed answers.jsonl, clustered strictly by base_id (R6-2)."""
    seed_paths = [eval_dir / f'{arm}-s{s}' / 'answers.jsonl' for s in seeds] if seeds else [eval_dir / arm / 'answers.jsonl']
    mats = collections.defaultdict(list)
    keys_ref = None
    for p in seed_paths:
        if not p.exists():
            return None, None
        by_w = collections.defaultdict(dict)
        w_to_base = {}
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                if not g1_filter(int(r['g1'])):
                    continue
                wid = r['world_id']
                by_w[wid][r['coordinate']] = r
                if wid not in w_to_base:
                    w_to_base[wid] = r.get('base_id') or wid.rsplit('_', 1)[0]
        valid_w = sorted(w for w, d in by_w.items() if 'valid_update_A' in d and 'valid_update_B' in d)
        by_base = collections.defaultdict(list)
        for w in valid_w:
            by_base[w_to_base[w]].append(w)
        base_keys = sorted(by_base)
        if keys_ref is None:
            keys_ref = base_keys
        else:
            assert base_keys == keys_ref, f'Base-ID mismatch in {p}'

        def base_mean(fn):
            return [float(np.mean([fn(by_w[w]) for w in by_base[b]])) for b in base_keys]

        mats['valid_A'].append(base_mean(lambda d: 100.0 * float(d['valid_update_A']['lenient'])))
        mats['stale_A'].append(base_mean(lambda d: 100.0 * float(d['valid_update_A']['hit_lure'])))
        mats['valid_B'].append(base_mean(lambda d: 100.0 * float(d['valid_update_B']['lenient'])))
        mats['joint_AB'].append(base_mean(lambda d: 100.0 * float(d['valid_update_A']['lenient'] and d['valid_update_B']['lenient'])))
        mats['ignored_A'].append(base_mean(lambda d: 100.0 * float(d['ignored_update_A']['lenient'])))
        mats['false_ovr'].append(base_mean(lambda d: 100.0 * float(d['ignored_update_A']['hit_lure'])))
        mats['val_ign'].append(base_mean(lambda d: 100.0 * float(d['valid_update_A']['lenient'] and d['ignored_update_A']['lenient'])))
        mats['insert_A'].append(base_mean(lambda d: 100.0 * float(d['insert_A']['lenient'])))
    return keys_ref, {m: np.array(v, dtype=np.float64) for m, v in mats.items()}


def audit_ruler(rng: np.random.Generator, B: int = 10000) -> dict[str, Any]:
    """Compute item-level bootstrap 95% CIs and paired comparisons for RULER 4k (R5-10)."""
    rdir = FAIR / 'eval/ruler'
    if not rdir.exists():
        return {}
    tasks = ('niah_multikey_1', 'niah_multivalue', 'vt')
    out: dict[str, Any] = {'arms': {}, 'paired': {}}
    scores_by_arm: dict[str, dict[str, np.ndarray]] = {}

    for p in sorted(rdir.glob('*/summary.json')):
        arm = p.parent.name
        t_vecs = {}
        arm_rec: dict[str, Any] = {}
        ok_all = True
        for t in tasks:
            jp = p.parent / f'{t}.jsonl'
            if not jp.exists():
                ok_all = False
                continue
            rows = [json.loads(l) for l in jp.open()]
            vec = np.array([
                100.0 * sum(1.0 for ref in r['outputs'] if ref.lower() in r['pred'].lower()) / max(1, len(r['outputs']))
                for r in rows
            ], dtype=np.float64)
            t_vecs[t] = vec
            idx = rng.integers(0, len(vec), size=(B, len(vec)))
            bm = vec[idx].mean(axis=1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            arm_rec[t] = {'score': round(float(vec.mean()), 2), 'ci95': [round(float(lo), 2), round(float(hi), 2)], 'n': int(len(vec))}
        if ok_all and len(t_vecs) == 3:
            # Stratified task-average bootstrap across the 3 RULER tasks (n=200 each, 600 total)
            b_mean = np.zeros(B, dtype=np.float64)
            for t in tasks:
                v = t_vecs[t]
                idx = rng.integers(0, len(v), size=(B, len(v)))
                b_mean += v[idx].mean(axis=1) / 3.0
            lo, hi = np.percentile(b_mean, [2.5, 97.5])
            arm_rec['mean'] = {
                'score': round(float(sum(t_vecs[t].mean() for t in tasks) / 3.0), 2),
                'ci95': [round(float(lo), 2), round(float(hi), 2)],
                'n': int(sum(len(v) for v in t_vecs.values())),
            }
            scores_by_arm[arm] = t_vecs
        out['arms'][arm] = arm_rec

    ruler_pairs = [
        ('S-steadyslot-v4-rwkv7', 'S-rwkv7'),
        ('S-steadyslot-v4-rwkv7', 'S-steadyslot-rwkv7'),
        ('S-steadyslot-v4-rwkv7', 'S-gsa-rwkv7'),
        ('S-steadyslot-v4-rwkv7', 'S-steadyslot-v3-orth-rwkv7'),
        ('S-steadyslot-v3-orth-rwkv7', 'S-steadyslot-rwkv7'),
        ('S-steadyslot-v3-orth-rwkv7', 'S-rwkv7'),
        ('S-steadyslot-v3-orth-rwkv7', 'S-gsa-rwkv7'),
        ('S-steadyslot-v4-kda', 'S-kda'),
        ('S-steadyslot-v4-kda', 'S-steadyslot-kda'),
        ('S-steadyslot-v4-kda', 'S-steadyslot-v3-orth-kda'),
        ('S-steadyslot-v3-orth-kda', 'S-steadyslot-kda'),
        ('S-steadyslot-v3-orth-kda', 'S-kda'),
        ('B13-steadyslot-v4-kda', 'B13-steadyslot-kda'),
        ('B13-steadyslot-v4-kda', 'B13-kda-sigmoid-2B'),
        ('B13-steadyslot-v4-kda', 'B13-kda-hybrid-2B'),
        ('B13-steadyslot-kda', 'B13-kda-sigmoid-2B'),
    ]
    for a1, a2 in ruler_pairs:
        if a1 not in scores_by_arm or a2 not in scores_by_arm:
            continue
        prec: dict[str, Any] = {}
        b_tot = np.zeros(B, dtype=np.float64)
        for t in tasks:
            d = scores_by_arm[a1][t] - scores_by_arm[a2][t]
            idx = rng.integers(0, len(d), size=(B, len(d)))
            bm = d[idx].mean(axis=1)
            b_tot += bm / 3.0
            lo, hi = np.percentile(bm, [2.5, 97.5])
            p_le = float((bm < 0.0).mean() + 0.5 * (bm == 0.0).mean())
            p = float(min(1.0, max(1.0 / B, 2.0 * min(p_le, 1.0 - p_le))))
            prec[t] = {'delta_pp': round(float(d.mean()), 2), 'ci95': [round(float(lo), 2), round(float(hi), 2)], 'p': round(p, 4)}
        lo, hi = np.percentile(b_tot, [2.5, 97.5])
        p_le = float((b_tot < 0.0).mean() + 0.5 * (b_tot == 0.0).mean())
        p = float(min(1.0, max(1.0 / B, 2.0 * min(p_le, 1.0 - p_le))))
        mean_d = float(sum((scores_by_arm[a1][t] - scores_by_arm[a2][t]).mean() for t in tasks) / 3.0)
        prec['mean'] = {'delta_pp': round(mean_d, 2), 'ci95': [round(float(lo), 2), round(float(hi), 2)], 'p': round(p, 4)}
        out['paired'][f'{a1}_vs_{a2}'] = prec
    return out


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b wins, c losses)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact sum_{i=0}^k C(n, i) * 2 / 2^n using log-gamma stability
    p = sum(math.comb(n, i) for i in range(k + 1)) * 2.0 / (2.0 ** n)
    return float(min(1.0, p))


def wilson_ci95(hits: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = hits / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / den
    return [round(100.0 * max(0.0, cen - rad), 2), round(100.0 * min(1.0, cen + rad), 2)]


def audit_bench2026(rng: np.random.Generator) -> dict[str, Any]:
    """Compute exact 95% CIs and paired McNemar p-values on bench2026 per-item predictions."""
    bdir = FAIR / 'eval/bench2026'
    if not bdir.exists():
        return {}
    out = {'arms': {}, 'paired': {}}
    preds_by_arm = {}
    for p in sorted(bdir.glob('*/summary.json')):
        arm = p.parent.name
        arm_rec = {}
        preds_by_arm[arm] = {}
        # NoLiMa
        np_p = p.parent / 'nolima_preds.jsonl'
        if np_p.exists():
            rows = [json.loads(l) for l in np_p.open()]
            long_rows = [r for r in rows if int(r['L']) >= 1024]
            r8 = [r for r in rows if int(r['L']) == 8192]
            preds_by_arm[arm]['nolima_1k8k'] = {r['id']: int(r['mc10_sum'] > 0.5) for r in long_rows}
            preds_by_arm[arm]['nolima_8k'] = {r['id']: int(r['mc10_sum'] > 0.5) for r in r8}
            h_l = sum(preds_by_arm[arm]['nolima_1k8k'].values())
            h_8 = sum(preds_by_arm[arm]['nolima_8k'].values())
            h_gen = sum(int(r['contains'] > 0.5) for r in long_rows)
            arm_rec['nolima_1k8k_mc10'] = {'acc': round(100 * h_l / len(long_rows), 2), 'ci95': wilson_ci95(h_l, len(long_rows)), 'n': len(long_rows)}
            arm_rec['nolima_8k_mc10'] = {'acc': round(100 * h_8 / len(r8), 2), 'ci95': wilson_ci95(h_8, len(r8)), 'n': len(r8)}
            arm_rec['nolima_1k8k_gen'] = {'acc': round(100 * h_gen / len(long_rows), 2), 'ci95': wilson_ci95(h_gen, len(long_rows)), 'n': len(long_rows)}
        # MRCR
        mp = p.parent / 'mrcr_preds.jsonl'
        if mp.exists():
            rows = [json.loads(l) for l in mp.open()]
            preds_by_arm[arm]['mrcr'] = {r['id']: int(r['needle_mc'] > 0.5) for r in rows}
            h = sum(preds_by_arm[arm]['mrcr'].values())
            off_mean = round(100.0 * sum(r['official'] for r in rows) / len(rows), 2)
            arm_rec['mrcr_mc'] = {'acc': round(100 * h / len(rows), 2), 'ci95': wilson_ci95(h, len(rows)), 'hits': h, 'n': len(rows), 'official_gen_pct': off_mean}
        # LongBench-v2
        lp = p.parent / 'longbench_v2_preds.jsonl'
        if lp.exists():
            rows = [json.loads(l) for l in lp.open()]
            preds_by_arm[arm]['lbv2'] = {r['id']: int(r['hit_letter'] > 0.5) for r in rows}
            h = sum(preds_by_arm[arm]['lbv2'].values())
            h_cn = sum(int(r['hit_choice_norm'] > 0.5) for r in rows)
            dist = collections.Counter(r.get('pred_letter', '?') for r in rows)
            arm_rec['lbv2_letter'] = {
                'acc': round(100 * h / len(rows), 2),
                'ci95': wilson_ci95(h, len(rows)),
                'choice_norm_acc': round(100 * h_cn / len(rows), 2),
                'choice_norm_ci95': wilson_ci95(h_cn, len(rows)),
                'hits': h,
                'n': len(rows),
                'choice_dist': dict(dist),
            }
        # MAB-CR
        mbp = p.parent / 'memoryagentbench_cr_preds.jsonl'
        if mbp.exists():
            rows = [json.loads(l) for l in mbp.open()]
            sh = [r for r in rows if r['hop'] == 'single_hop']
            u_rows = [r for r in rows if r.get('update_vs_stale_norm') is not None]
            h_sh = sum(int(r['sub_em'] > 0.5) for r in sh)
            h_u = sum(int(r['update_vs_stale_norm'] > 0.5) for r in u_rows)
            arm_rec['mab_sh_subem'] = {'acc': round(100 * h_sh / len(sh), 2), 'ci95': wilson_ci95(h_sh, len(sh)), 'n': len(sh)}
            arm_rec['mab_u_gt_s'] = {'acc': round(100 * h_u / len(u_rows), 2), 'ci95': wilson_ci95(h_u, len(u_rows)), 'n': len(u_rows), 'chance': 50.0}
        out['arms'][arm] = arm_rec

    pairs = [
        ('B13-steadyslot-kda', 'B13-kda-hybrid'),
        ('B13-steadyslot-kda', 'B13-kda'),
        ('M-steadyslot-rwkv7', 'M-rwkv7'),
        ('M-steadyslot-rwkv7', 'M-kda'),
        ('M-steadyslot-rwkv7', 'M-kda-hybrid'),
        ('M-steadyslot-kda', 'M-kda'),
        ('S2-steadyslot-rwkv7', 'S2-rwkv7'),
        ('S2-steadyslot-rwkv7', 'S2-mamba3'),
    ]
    for a, b in pairs:
        if a not in preds_by_arm or b not in preds_by_arm:
            continue
        prec = {}
        for task in ('nolima_1k8k', 'nolima_8k', 'mrcr', 'lbv2'):
            da, db = preds_by_arm[a].get(task), preds_by_arm[b].get(task)
            if not da or not db:
                continue
            keys = sorted(set(da) & set(db))
            wins = sum(1 for k in keys if da[k] == 1 and db[k] == 0)
            losses = sum(1 for k in keys if da[k] == 0 and db[k] == 1)
            delta = 100.0 * (wins - losses) / len(keys)
            prec[task] = {
                'delta_pp': round(delta, 2),
                'wins': wins,
                'losses': losses,
                'n': len(keys),
                'p_mcnemar': round(exact_mcnemar_p(wins, losses), 5),
            }
        out['paired'][f'{a}_vs_{b}'] = prec
    return out


def refresh_b13_section(report: dict[str, Any]) -> None:
    """Refresh section 7 (B13 symmetric B13-dev LR selection + T** 8k diagnostic) in place."""
    b13_dev_diag = {}
    dev_specs = [
        ('kda-hybrid-2B_lr7.5e-5_s384', FAIR / 'eval/B13-dev-diag/kda-hybrid-2B-lr7.5e-5-s384/summary.json'),
        ('kda-hybrid-2B_lr1.5e-4_s384', FAIR / 'eval/B13-dev/kda-hybrid-2B-lora-s0/summary.json'),
        ('kda-hybrid-2B_lr3e-4_s384', FAIR / 'eval/B13-dev-diag/kda-hybrid-2B-lr3e-4-s384/summary.json'),
        ('kda-hybrid-2B_lr6e-4_s384', FAIR / 'eval/B13-dev-diag/kda-hybrid-2B-lr6e-4-s384/summary.json'),
        ('kda-hybrid-2B_lr1.5e-4_s768', FAIR / 'eval/B13-dev-diag/kda-hybrid-2B-lr1.5e-4-s768/summary.json'),
        ('steadyslot-kda_lr7.5e-5_s384', FAIR / 'eval/B13-dev-diag/steadyslot-kda-lr7.5e-5-s384/summary.json'),
        ('steadyslot-kda_lr1.5e-4_s384', FAIR / 'eval/B13-dev/steadyslot-kda-s0/summary.json'),
        ('steadyslot-kda_lr3e-4_s384', FAIR / 'eval/B13-dev-diag/steadyslot-kda-lr3e-4-s384/summary.json'),
        ('steadyslot-kda_lr6e-4_s384', FAIR / 'eval/B13-dev-diag/steadyslot-kda-lr6e-4-s384/summary.json'),
        ('steadyslot-kda_lr1.5e-4_s768', FAIR / 'eval/B13-dev-diag/steadyslot-kda-lr1.5e-4-s768/summary.json'),
        ('steadyslot-v4-kda_lr1.5e-4_s384', FAIR / 'eval/B13-dev/steadyslot-v4-kda-s0/summary.json'),
        ('steadyslot-v4-kda_lr6e-4_s384', FAIR / 'eval/B13-dev-diag/steadyslot-v4-kda-lr6e-4-s384/summary.json'),
        ('kda-sigmoid-2B_lr6e-4_s384', FAIR / 'eval/B13-dev-diag/kda-sigmoid-2B-lr6e-4-s384/summary.json'),
        ('kda-hybrid-100B_lr1.5e-4_s384', FAIR / 'eval/B13-dev/kda-hybrid-s0/summary.json'),
        ('kda-hybrid-100B_lr6e-4_s384', FAIR / 'eval/B13-dev-diag/kda-hybrid-100B-lr6e-4-s384/summary.json'),
        ('kda-sigmoid-100B_lr1.5e-4_s384', FAIR / 'eval/B13-dev/kda-s0/summary.json'),
        ('kda-sigmoid-100B_lr6e-4_s384', FAIR / 'eval/B13-dev-diag/kda-sigmoid-100B-lr6e-4-s384/summary.json'),
    ]
    for k, p in dev_specs:
        if not p.exists():
            continue
        blg = json.loads(p.read_text())['headline']['by_load_gap']
        b13_dev_diag[k] = {
            'gap0': round(sum(blg[f'K{kk}_gap0']['joint_update_t2'] for kk in (2, 4, 6, 8)) / 4.0, 2),
            'in_ctx_1k_3k': round(sum(blg[f'K{kk}_gap{g}']['joint_update_t2'] for kk in (2, 4, 6, 8) for g in (1024, 2048, 3072)) / 12.0, 2),
            't2_A_1k_3k': round(sum(blg[f'K{kk}_gap{g}']['update_t2_A'] for kk in (2, 4, 6, 8) for g in (1024, 2048, 3072)) / 12.0, 2),
            't2_B_1k_3k': round(sum(blg[f'K{kk}_gap{g}']['update_t2_B'] for kk in (2, 4, 6, 8) for g in (1024, 2048, 3072)) / 12.0, 2),
        }
    report['B13_dev_diag'] = b13_dev_diag

    b13_dev_sel = {}
    for arm in ('kda-hybrid-2B', 'steadyslot-kda'):
        grid = {lr: b13_dev_diag[f'{arm}_lr{lr}_s384']['in_ctx_1k_3k']
                for lr in ('7.5e-5', '1.5e-4', '3e-4', '6e-4')
                if f'{arm}_lr{lr}_s384' in b13_dev_diag}
        if grid:
            best_lr = max(grid, key=lambda lr: grid[lr])
            b13_dev_sel[arm] = {
                'grid_1k_3k': grid,
                'dev_selected_lr': best_lr,
                'dev_best_1k_3k': grid[best_lr],
                'interior_optimum': best_lr in ('1.5e-4', '3e-4') and len(grid) == 4,
            }
    report['B13_dev_selection'] = b13_dev_sel

    b13_diag = {}
    diag_specs = [
        ('kda-hybrid-2B_lr7.5e-5_s384', FAIR / 'eval/B13-tstar2-diag/kda-hybrid-2B-lr7.5e-5-s384/summary.json'),
        ('kda-hybrid-2B_lr1.5e-4_s384', FAIR / 'eval/B13-tstar2/kda-hybrid-2B-lora-s0/summary.json'),
        ('kda-hybrid-2B_lr3e-4_s384', FAIR / 'eval/B13-tstar2-diag/kda-hybrid-2B-lr3e-4-s384/summary.json'),
        ('kda-hybrid-2B_lr6e-4_s384', FAIR / 'eval/B13-tstar2-diag/kda-hybrid-2B-lr6e-4-s384/summary.json'),
        ('kda-hybrid-2B_lr1.5e-4_s768', FAIR / 'eval/B13-tstar2-diag/kda-hybrid-2B-lr1.5e-4-s768/summary.json'),
        ('steadyslot-kda_lr7.5e-5_s384', FAIR / 'eval/B13-tstar2-diag/steadyslot-kda-lr7.5e-5-s384/summary.json'),
        ('steadyslot-kda_lr1.5e-4_s384', FAIR / 'eval/B13-tstar2/steadyslot-kda-s0/summary.json'),
        ('steadyslot-kda_lr3e-4_s384', FAIR / 'eval/B13-tstar2-diag/steadyslot-kda-lr3e-4-s384/summary.json'),
        ('steadyslot-kda_lr6e-4_s384', FAIR / 'eval/B13-tstar2-diag/steadyslot-kda-lr6e-4-s384/summary.json'),
        ('steadyslot-kda_lr1.5e-4_s768', FAIR / 'eval/B13-tstar2-diag/steadyslot-kda-lr1.5e-4-s768/summary.json'),
        ('steadyslot-v4-kda_lr1.5e-4_s384', FAIR / 'eval/B13-tstar2/steadyslot-v4-kda-s0/summary.json'),
        ('steadyslot-v4-kda_lr6e-4_s384', FAIR / 'eval/B13-tstar2-diag/steadyslot-v4-kda-lr6e-4-s384/summary.json'),
        ('kda-hybrid-100B_lr1.5e-4_s384', FAIR / 'eval/B13-tstar2/kda-hybrid-s0/summary.json'),
        ('kda-hybrid-100B_lr6e-4_s384', FAIR / 'eval/B13-tstar2-diag/kda-hybrid-100B-lr6e-4-s384/summary.json'),
        ('kda-sigmoid-100B_lr1.5e-4_s384', FAIR / 'eval/B13-tstar2/kda-s0/summary.json'),
        ('kda-sigmoid-100B_lr6e-4_s384', FAIR / 'eval/B13-tstar2-diag/kda-sigmoid-100B-lr6e-4-s384/summary.json'),
    ]
    for k, p in diag_specs:
        if not p.exists():
            continue
        blg = json.loads(p.read_text())['headline']['by_load_gap']
        b13_diag[k] = {
            'gap0': round(sum(blg[f'K{kk}_gap0']['joint_update_t2'] for kk in (2, 4, 6, 8)) / 4.0, 2),
            'in_ctx_1k_3k': round(sum(blg[f'K{kk}_gap{g}']['joint_update_t2'] for kk in (2, 4, 6, 8) for g in (1024, 2048, 3072)) / 12.0, 2),
            'extrap_8k': round(sum(blg[f'K{kk}_gap8192']['joint_update_t2'] for kk in (2, 4, 6, 8)) / 4.0, 2),
            't2_A_8k': round(sum(blg[f'K{kk}_gap8192']['update_t2_A'] for kk in (2, 4, 6, 8)) / 4.0, 2),
            't2_B_8k': round(sum(blg[f'K{kk}_gap8192']['update_t2_B'] for kk in (2, 4, 6, 8)) / 4.0, 2),
        }
    report['B13_diag_8k'] = b13_diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=20000)
    ap.add_argument('--out', default=str(FAIR / 'eval/stats_v2_comprehensive.json'))
    ap.add_argument('--refresh-b13-only', action='store_true',
                    help='Keep existing bootstrap CIs verbatim and refresh only section 7 (B13 dev/T** diagnostic)')
    a = ap.parse_args()
    rng = np.random.default_rng(20261212)

    out_path = Path(a.out)
    if a.refresh_b13_only and out_path.exists():
        report = json.loads(out_path.read_text())
        refresh_b13_section(report)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Refreshed B13 section in {out_path}")
        return

    report: dict[str, Any] = {'boot': a.boot, 'legacy_M_suites': {}, 'delayed_suites': {}, 's_calibrated': {}, 'bench2026_audit': {}}

    # 1. Legacy M-rung blind suites (T*, T** Full-FT, T** LoRA, M-dev) — exact two-way world x seed + A/B decomposition
    m_suites = [
        ('M_tstar_fullft', FAIR / 'eval/M-tstar', [0, 1, 2]),
        ('M_tstar2_fullft', FAIR / 'eval/M-p4-tstar2', [0, 1, 2]),
        ('M_tstar2_lora', FAIR / 'eval/M-p1b-tstar2', [0, 1, 2, 3, 4]),
        ('M_dev_fullft', FAIR / 'eval/M-dev', [0, 1, 2]),
    ]
    m_arms = ['steadyslot-rwkv7', 'rwkv7', 'steadyslot-kda', 'kda', 'kda-hybrid']
    m_pairs = [
        ('steadyslot-rwkv7', 'rwkv7'),
        ('steadyslot-kda', 'kda'),
        ('steadyslot-rwkv7', 'kda-hybrid'),
        ('steadyslot-kda', 'kda-hybrid'),
        ('steadyslot-rwkv7', 'kda'),
    ]

    for sname, sdir, seeds in m_suites:
        if not sdir.exists():
            continue
        srec = {'seeds': seeds, 'in_ctx_1k_3k': {'arms': {}, 'pairs': {}}, 'extrap_8k': {'arms': {}, 'pairs': {}}}
        for regime, gaps in (('in_ctx_1k_3k', PRIMARY_GAPS), ('extrap_8k', {8192})):
            loaded = {}
            for arm in m_arms:
                ks, mat = load_legacy_e1_matrix(sdir, arm, seeds, gaps)
                if ks:
                    loaded[arm] = mat
                    srec[regime]['arms'][arm] = {
                        m: {
                            'mean': round(float(np.nanmean(mat[m])), 2),
                            'by_seed': [round(float(np.nanmean(mat[m][i])), 2) for i in range(mat[m].shape[0])],
                            'seed_sd': round(float(np.std([np.nanmean(mat[m][i]) for i in range(mat[m].shape[0])], ddof=1)), 2) if mat[m].shape[0] > 1 else 0.0,
                        }
                        for m in ('A', 'B', 'joint', 'val_ign', 'xt')
                    }
            for a1, a2 in m_pairs:
                if a1 in loaded and a2 in loaded:
                    srec[regime]['pairs'][f'{a1}_vs_{a2}'] = {
                        m: two_way_bootstrap(loaded[a1][m] - loaded[a2][m], rng, a.boot)
                        for m in ('joint', 'A', 'B', 'val_ign', 'xt')
                    }
        report['legacy_M_suites'][sname] = srec

    # 2. New E1-Delayed suites (if present)
    d_suites = [
        ('M_delayed_fullft', FAIR / 'eval/delayed/M-fullft', [0, 1, 2], m_arms, m_pairs),
        ('M_delayed_lora', FAIR / 'eval/delayed/M-lora', [0, 1, 2, 3, 4], m_arms, m_pairs),
        ('M_delayed_deladapt_v2', FAIR / 'eval/delayed/M-deladapt-v2', [0, 1, 2], m_arms, m_pairs),
        ('B13_delayed', FAIR / 'eval/delayed/B13', [],
         ['steadyslot-kda', 'steadyslot-v4-kda', 'kda-hybrid', 'kda', 'kda-hybrid-2B', 'kda-sigmoid-2B', 'kda-hybrid-2B-lora', 'kda-sigmoid-2B-lora'],
         [('steadyslot-kda', 'kda-hybrid'), ('steadyslot-kda', 'kda'),
          ('steadyslot-kda', 'kda-hybrid-2B-lora'), ('steadyslot-kda', 'kda-sigmoid-2B-lora'),
          ('steadyslot-v4-kda', 'steadyslot-kda'), ('steadyslot-v4-kda', 'kda-hybrid-2B-lora'),
          ('steadyslot-v4-kda', 'kda-sigmoid-2B-lora'),
          ('steadyslot-kda', 'kda-hybrid-2B'), ('steadyslot-kda', 'kda-sigmoid-2B')]),
        ('M_s4242_delayed_deladapt_v2', FAIR / 'eval/delayed/M-seed4242-deladapt-v2', [0, 1, 2],
         ['steadyslot-rwkv7', 'rwkv7'], [('steadyslot-rwkv7', 'rwkv7')]),
        ('S_delayed_deladapt_v2', FAIR / 'eval/delayed/S-deladapt-v2', [0, 1, 2],
         ['steadyslot-rwkv7', 'steadyslot-rwkv7-s4242', 'steadyslot-v3-orth-rwkv7', 'steadyslot-v4-rwkv7',
          'gsa-rwkv7', 'rwkv7', 'kda-hybrid',
          'steadyslot-kda', 'steadyslot-v3-orth-kda', 'steadyslot-v4-kda', 'kda'],
         [('steadyslot-rwkv7', 'gsa-rwkv7'), ('steadyslot-rwkv7-s4242', 'gsa-rwkv7'),
          ('steadyslot-v3-orth-rwkv7', 'steadyslot-rwkv7'), ('steadyslot-v3-orth-rwkv7', 'gsa-rwkv7'),
          ('steadyslot-v3-orth-rwkv7', 'rwkv7'), ('steadyslot-v4-rwkv7', 'steadyslot-v3-orth-rwkv7'),
          ('steadyslot-v4-rwkv7', 'gsa-rwkv7'), ('steadyslot-v4-rwkv7', 'steadyslot-rwkv7'),
          ('steadyslot-v4-rwkv7', 'rwkv7'), ('steadyslot-v4-rwkv7', 'kda-hybrid'),
          ('steadyslot-rwkv7', 'steadyslot-rwkv7-s4242'),
          ('steadyslot-rwkv7', 'rwkv7'), ('steadyslot-rwkv7-s4242', 'rwkv7'),
          ('steadyslot-rwkv7', 'kda-hybrid'), ('steadyslot-kda', 'kda'),
          ('steadyslot-v3-orth-kda', 'steadyslot-kda'), ('steadyslot-v3-orth-kda', 'kda'),
          ('steadyslot-v4-kda', 'steadyslot-v3-orth-kda'),
          ('steadyslot-v4-kda', 'steadyslot-kda'), ('steadyslot-v4-kda', 'kda'),
          ('steadyslot-v4-kda', 'kda-hybrid'), ('steadyslot-kda', 'kda-hybrid')]),
    ]
    for sname, sdir, seeds, arms, pairs in d_suites:
        if not sdir.exists():
            continue
        srec = {'seeds': seeds}
        for reg_name, fn in (('G1_0_in_window', lambda g1: g1 == 0),
                             ('G1_ge_512_out_of_window', lambda g1: g1 >= 512),
                             ('G1_512_2048', lambda g1: 512 <= g1 <= 2048),
                             ('G1_4096', lambda g1: g1 >= 4096)):
            loaded = {}
            rrec = {'arms': {}, 'pairs': {}}
            for arm in arms:
                ks, mat = load_delayed_matrix(sdir, arm, seeds, fn)
                if ks:
                    loaded[arm] = mat
                    rrec['arms'][arm] = {
                        m: {
                            'mean': round(float(np.nanmean(mat[m])), 2),
                            'by_seed': [round(float(np.nanmean(mat[m][i])), 2) for i in range(mat[m].shape[0])],
                            'seed_sd': round(float(np.std([np.nanmean(mat[m][i]) for i in range(mat[m].shape[0])], ddof=1)), 2) if mat[m].shape[0] > 1 else 0.0,
                        }
                        for m in mat
                    }
            for a1, a2 in pairs:
                if a1 in loaded and a2 in loaded:
                    rrec['pairs'][f'{a1}_vs_{a2}'] = {
                        m: two_way_bootstrap(loaded[a1][m] - loaded[a2][m], rng, a.boot, cluster_unit='base_id')
                        for m in ('joint_AB', 'valid_A', 'stale_A', 'valid_B', 'ignored_A', 'false_ovr', 'val_ign', 'insert_A')
                    }
            srec[reg_name] = rrec
        report['delayed_suites'][sname] = srec

    # 3. Calibrated 3-seed S-rung suite (if present)
    scal_dir = FAIR / 'eval/S-calibrated'
    if scal_dir.exists():
        found_arms = sorted({p.parent.name.rsplit('-s', 1)[0] for p in scal_dir.glob('*-s0/answers.jsonl')})
        if found_arms:
            srec = {'seeds': [0, 1, 2], 'gap0_ceiling': {'arms': {}}, 'in_ctx_1k_3k': {'arms': {}, 'pairs': {}}}
            loaded_1k = {}
            for arm in found_arms:
                ks0, m0 = load_legacy_e1_matrix(scal_dir, arm, [0, 1, 2], {0})
                if ks0:
                    srec['gap0_ceiling']['arms'][arm] = {
                        m: {'mean': round(float(np.nanmean(m0[m])), 2),
                            'by_seed': [round(float(np.nanmean(m0[m][i])), 2) for i in range(3)]}
                        for m in ('A', 'B', 'joint')
                    }
                ks1, m1 = load_legacy_e1_matrix(scal_dir, arm, [0, 1, 2], PRIMARY_GAPS)
                if ks1:
                    loaded_1k[arm] = m1
                    srec['in_ctx_1k_3k']['arms'][arm] = {
                        m: {
                            'mean': round(float(np.nanmean(m1[m])), 2),
                            'by_seed': [round(float(np.nanmean(m1[m][i])), 2) for i in range(3)],
                            'seed_sd': round(float(np.std([np.nanmean(m1[m][i]) for i in range(3)], ddof=1)), 2),
                        }
                        for m in ('A', 'B', 'joint', 'val_ign', 'xt')
                    }
            for base in [x for x in found_arms if x != 'steadyslot-rwkv7']:
                if 'steadyslot-rwkv7' in loaded_1k and base in loaded_1k:
                    srec['in_ctx_1k_3k']['pairs'][f'steadyslot-rwkv7_vs_{base}'] = {
                        m: two_way_bootstrap(loaded_1k['steadyslot-rwkv7'][m] - loaded_1k[base][m], rng, a.boot)
                        for m in ('joint', 'A', 'B', 'val_ign')
                    }
            for a1, a2 in (
                ('steadyslot-rwkv7-s4242', 'gsa-rwkv7'),
                ('steadyslot-rwkv7-s4242', 'rwkv7'),
                ('steadyslot-v3-orth-rwkv7', 'steadyslot-rwkv7'),
                ('steadyslot-v3-orth-rwkv7', 'gsa-rwkv7'),
                ('steadyslot-v3-orth-rwkv7', 'rwkv7'),
                ('steadyslot-v4-rwkv7', 'steadyslot-v3-orth-rwkv7'),
                ('steadyslot-v4-rwkv7', 'steadyslot-rwkv7'),
                ('steadyslot-v4-rwkv7', 'gsa-rwkv7'),
                ('steadyslot-v4-rwkv7', 'rwkv7'),
                ('steadyslot-v4-rwkv7', 'kda-hybrid'),
                ('steadyslot-kda', 'kda'),
                ('steadyslot-kda-s4242', 'kda'),
                ('steadyslot-v3-orth-kda', 'steadyslot-kda'),
                ('steadyslot-v3-orth-kda', 'kda'),
                ('steadyslot-v4-kda', 'steadyslot-v3-orth-kda'),
                ('steadyslot-v4-kda', 'steadyslot-kda'),
                ('steadyslot-v4-kda', 'kda'),
                ('steadyslot-v4-kda', 'kda-hybrid'),
            ):
                if a1 in loaded_1k and a2 in loaded_1k:
                    srec['in_ctx_1k_3k']['pairs'][f'{a1}_vs_{a2}'] = {
                        m: two_way_bootstrap(loaded_1k[a1][m] - loaded_1k[a2][m], rng, a.boot)
                        for m in ('joint', 'A', 'B', 'val_ign')
                    }
            report['s_calibrated'] = srec

    # 4. External bench2026 Wilson CIs & McNemar audit + RULER 4k bootstrap CIs (R5-10)
    report['bench2026_audit'] = audit_bench2026(rng)
    report['ruler_audit'] = audit_ruler(rng, B=10000)

    # 5. M-rung second independent initialization seed (seed=4242, matched data order) + descriptive 2-seed summary
    # Note (R3 §3.2): With n_init=2 initialization seeds, pooling nested adaptation runs into an iid
    # bootstrap underestimates between-seed variance; we therefore report each seed's exact within-seed
    # two-way CI individually plus the descriptive 2-seed unweighted mean & seed range (CI non-identifiable).
    m2_suites = [
        ('M_s4242_dev', FAIR / 'eval/M-seed4242-dev', FAIR / 'eval/M-dev', [0, 1, 2]),
        ('M_s4242_tstar', FAIR / 'eval/M-seed4242-tstar', FAIR / 'eval/M-tstar', [0, 1, 2]),
        ('M_s4242_tstar2_fullft', FAIR / 'eval/M-seed4242-tstar2-full', FAIR / 'eval/M-p4-tstar2', [0, 1, 2]),
        ('M_s4242_tstar2_lora', FAIR / 'eval/M-seed4242-tstar2-lora', FAIR / 'eval/M-p1b-tstar2', [0, 1, 2, 3, 4]),
    ]
    report['M_seed4242_suites'] = {}
    report['M_pooled_2pretrain'] = {}
    for sname, d42, d34, seeds in m2_suites:
        if not d42.exists():
            continue
        srec = {'seeds': seeds, 'in_ctx_1k_3k': {'arms': {}, 'pairs': {}}, 'extrap_8k': {'arms': {}, 'pairs': {}}}
        prec = {
            'init_seeds': [3407, 4242], 'order_seed': 2026112610, 'adapt_seeds': seeds,
            'between_seed_ci_identifiable': False,
            'note': 'n_init=2; descriptive unweighted 2-seed mean & range only (nested iid bootstrap omitted).',
            'in_ctx_1k_3k': {'arms': {}, 'pairs': {}}, 'extrap_8k': {'arms': {}, 'pairs': {}},
        }
        for regime, gaps in (('in_ctx_1k_3k', PRIMARY_GAPS), ('extrap_8k', {8192})):
            l42, l34_0 = {}, {}
            for arm in ('steadyslot-rwkv7', 'rwkv7'):
                ks, mat = load_legacy_e1_matrix(d42, arm, seeds, gaps)
                if ks:
                    l42[arm] = mat
                    srec[regime]['arms'][arm] = {
                        m: {
                            'mean': round(float(np.nanmean(mat[m])), 2),
                            'by_seed': [round(float(np.nanmean(mat[m][i])), 2) for i in range(mat[m].shape[0])],
                            'seed_sd': round(float(np.std([np.nanmean(mat[m][i]) for i in range(mat[m].shape[0])], ddof=1)), 2),
                        }
                        for m in ('A', 'B', 'joint', 'val_ign', 'xt')
                    }
                ks0, mat0 = load_legacy_e1_matrix(d34, arm, seeds, gaps)
                if ks0 and ks and ks0 == ks:
                    l34_0[arm] = mat0
                    prec[regime]['arms'][arm] = {
                        m: {
                            'mean': round(0.5 * (float(np.nanmean(mat0[m])) + float(np.nanmean(mat[m]))), 2),
                            'seed3407_mean': round(float(np.nanmean(mat0[m])), 2),
                            'seed4242_mean': round(float(np.nanmean(mat[m])), 2),
                        }
                        for m in ('A', 'B', 'joint')
                    }
            if 'steadyslot-rwkv7' in l42 and 'rwkv7' in l42:
                srec[regime]['pairs']['steadyslot-rwkv7_vs_rwkv7'] = {
                    m: two_way_bootstrap(l42['steadyslot-rwkv7'][m] - l42['rwkv7'][m], rng, a.boot)
                    for m in ('joint', 'A', 'B', 'val_ign', 'xt')
                }
            if 'steadyslot-rwkv7' in l34_0 and 'rwkv7' in l34_0 and 'steadyslot-rwkv7' in l42 and 'rwkv7' in l42:
                pair_rec = {}
                for m in ('joint', 'A', 'B'):
                    d34_v = round(float(np.nanmean(l34_0['steadyslot-rwkv7'][m] - l34_0['rwkv7'][m])), 2)
                    d42_v = round(float(np.nanmean(l42['steadyslot-rwkv7'][m] - l42['rwkv7'][m])), 2)
                    pair_rec[m] = {
                        'delta_mean_pp': round(0.5 * (d34_v + d42_v), 2),
                        'delta_s3407_pp': d34_v,
                        'delta_s4242_pp': d42_v,
                        'delta_range_pp': [min(d34_v, d42_v), max(d34_v, d42_v)],
                        'same_sign': (d34_v > 0 and d42_v > 0) or (d34_v < 0 and d42_v < 0),
                        'between_seed_ci_identifiable': False,
                    }
                prec[regime]['pairs']['steadyslot-rwkv7_vs_rwkv7'] = pair_rec
        report['M_seed4242_suites'][sname] = srec
        report['M_pooled_2pretrain'][sname.replace('M_s4242_', 'M_pooled_')] = prec

    # Descriptive 2-seed E1-Delayed summary across init seed 3407 and init seed 4242
    d_del34 = FAIR / 'eval/delayed/M-deladapt-v2'
    d_del42 = FAIR / 'eval/delayed/M-seed4242-deladapt-v2'
    if d_del34.exists() and d_del42.exists():
        pdel = {
            'init_seeds': [3407, 4242], 'order_seed': 2026112610, 'adapt_seeds': [0, 1, 2],
            'between_seed_ci_identifiable': False,
        }
        for reg_name, fn in (('G1_0_in_window', lambda g1: g1 == 0),
                             ('G1_ge_512_out_of_window', lambda g1: g1 >= 512),
                             ('G1_512_2048', lambda g1: 512 <= g1 <= 2048),
                             ('G1_4096', lambda g1: g1 >= 4096)):
            pl0, pl1 = {}, {}
            rrec = {'arms': {}, 'pairs': {}}
            for arm in ('steadyslot-rwkv7', 'rwkv7'):
                k0, m0 = load_delayed_matrix(d_del34, arm, [0, 1, 2], fn)
                k1, m1 = load_delayed_matrix(d_del42, arm, [0, 1, 2], fn)
                if k0 and k1 and k0 == k1:
                    pl0[arm], pl1[arm] = m0, m1
                    rrec['arms'][arm] = {
                        m: {
                            'mean': round(0.5 * (float(np.nanmean(m0[m])) + float(np.nanmean(m1[m]))), 2),
                            'seed3407_mean': round(float(np.nanmean(m0[m])), 2),
                            'seed4242_mean': round(float(np.nanmean(m1[m])), 2),
                        }
                        for m in ('joint_AB', 'valid_A', 'stale_A', 'valid_B', 'ignored_A')
                    }
            if 'steadyslot-rwkv7' in pl0 and 'rwkv7' in pl0:
                pair_rec = {}
                for m in ('joint_AB', 'valid_A', 'stale_A', 'valid_B', 'ignored_A'):
                    d34_v = round(float(np.nanmean(pl0['steadyslot-rwkv7'][m] - pl0['rwkv7'][m])), 2)
                    d42_v = round(float(np.nanmean(pl1['steadyslot-rwkv7'][m] - pl1['rwkv7'][m])), 2)
                    pair_rec[m] = {
                        'delta_mean_pp': round(0.5 * (d34_v + d42_v), 2),
                        'delta_s3407_pp': d34_v,
                        'delta_s4242_pp': d42_v,
                        'delta_range_pp': [min(d34_v, d42_v), max(d34_v, d42_v)],
                        'same_sign': (d34_v > 0 and d42_v > 0) or (d34_v < 0 and d42_v < 0),
                        'between_seed_ci_identifiable': False,
                    }
                rrec['pairs']['steadyslot-rwkv7_vs_rwkv7'] = pair_rec
            pdel[reg_name] = rrec
        report['M_pooled_2pretrain']['M_pooled_delayed_deladapt_v2'] = pdel

    # 6. S-lr 1B LR sweep audit records (attn 5-point + gsa-rwkv7 3-point)
    slr_out = {}
    for arm, lrs in (('attn', ('3e-4', '5e-4', '1e-3', '2e-3', '4e-3')), ('gsa-rwkv7', ('1e-3', '2e-3', '4e-3'))):
        slr_out[arm] = {}
        for lr in lrs:
            p = FAIR / 'pretrain' / 'S-lr' / f'{arm}-lr{lr}' / 'train.jsonl'
            if p.exists():
                vls = [json.loads(l)['val_loss'] for l in p.open() if 'val_loss' in l]
                if vls:
                    slr_out[arm][lr] = round(float(vls[-1]), 4)
    report['slr_sweeps'] = slr_out

    # 7. B13 1.36B symmetric B13-dev LR selection + T** 8k LoRA sensitivity diagnostic (R3 §3.7 + R4-2)
    refresh_b13_section(report)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"Wrote comprehensive two-way stats to {out}")

    # Print key M-rung decomposition summary immediately
    for sname, srec in report['legacy_M_suites'].items():
        print(f"\n=== {sname} (in_ctx 1k-3k, two-way world x seed 95% CI) ===")
        for pair, d in srec['in_ctx_1k_3k']['pairs'].items():
            j, ma, mb = d['joint'], d['A'], d['B']
            print(f"  {pair:34s}: dJoint={j['delta_pp']:+6.2f} twCI={j['twoway_ci95']} | dA={ma['delta_pp']:+6.2f} | dB={mb['delta_pp']:+6.2f}")


if __name__ == '__main__':
    main()
