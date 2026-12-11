#!/usr/bin/env python3
"""World-cluster bootstrap (B=2000) 95% CIs and paired Holm-corrected p-values.

Evaluates multi-seed (or single-seed) E1 answers.jsonl files for SteadyMem dev or T*.
Because multiple queries share a world_id, resampling at the world_id cluster level
preserves within-world correlation and yields valid CIs and paired two-sided p-values.

Usage:
    # Multi-seed M-rung dev or T*:
    python scripts/fair/stats_compare.py \
        --dir runs/fair/eval/M-tstar \
        --arms steadyslot-rwkv7 rwkv7 steadyslot-kda kda kda-hybrid \
        --seeds 0 1 2 \
        --pairs steadyslot-rwkv7:rwkv7 steadyslot-rwkv7:kda steadyslot-rwkv7:kda-hybrid steadyslot-kda:kda steadyslot-kda:kda-hybrid \
        --out runs/fair/eval/M-tstar/stats.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import numpy as np

PRIMARY_GAPS = {1024, 2048, 3072}


def load_world_metrics(answers_path: Path):
    """Aggregate per-world episode metrics from answers.jsonl.

    For each world_id, computes:
      - joint_1k_pairs: dict[(load, gap)] -> list of bool (both update_t2_A and update_t2_B lenient)
      - per-query stats: lenient_all, nonmiss_ok, crosstalk, false_unk, missing_ok, k8_t0b, extrap_joint
    """
    by_world_upd = collections.defaultdict(lambda: collections.defaultdict(dict))
    world_rows = collections.defaultdict(list)
    with answers_path.open() as f:
        for line in f:
            r = json.loads(line)
            w = r['world_id']
            world_rows[w].append(r)
            coord = r['coordinate']
            if coord in ('update_t2_A', 'update_t2_B'):
                key = (r['load'], r['gap'], r.get('expression', ''))
                by_world_upd[w][key][coord] = bool(r['lenient'])

    worlds = sorted(world_rows.keys())
    per_w = {}
    for w in worlds:
        rows = world_rows[w]
        # Update_t2 joint pairs per (load, gap)
        j1k_all, j1k_k2, j1k_k4, j1k_k6, j1k_k8, j_extrap = [], [], [], [], [], []
        for (load, gap, _expr), d in by_world_upd[w].items():
            if 'update_t2_A' in d and 'update_t2_B' in d:
                both = float(d['update_t2_A'] and d['update_t2_B'])
                if gap in PRIMARY_GAPS:
                    j1k_all.append(both)
                    if load == 2: j1k_k2.append(both)
                    elif load == 4: j1k_k4.append(both)
                    elif load == 6: j1k_k6.append(both)
                    elif load == 8: j1k_k8.append(both)
                elif gap >= 4096:
                    j_extrap.append(both)
        nm = [r for r in rows if r['coordinate'] != 'missing_A']
        ms = [r for r in rows if r['coordinate'] == 'missing_A']
        k8t = [r for r in rows if r['coordinate'] == 't0_B' and r['load'] == 8 and r['gap'] <= 3072]
        per_w[w] = {
            'joint_1k': float(np.mean(j1k_all)) if j1k_all else np.nan,
            'k2_1k': float(np.mean(j1k_k2)) if j1k_k2 else np.nan,
            'k4_1k': float(np.mean(j1k_k4)) if j1k_k4 else np.nan,
            'k6_1k': float(np.mean(j1k_k6)) if j1k_k6 else np.nan,
            'k8_1k': float(np.mean(j1k_k8)) if j1k_k8 else np.nan,
            'extrap_joint': float(np.mean(j_extrap)) if j_extrap else np.nan,
            'k8_t0b': float(np.mean([r['lenient'] for r in k8t])) if k8t else np.nan,
            'lenient_all': float(np.mean([r['lenient'] for r in rows])),
            'crosstalk': float(np.mean([r['crosstalk'] for r in nm])) if nm else np.nan,
            'false_unk': float(np.mean([(not r['lenient']) and ('UNKNOWN' in r['text'].upper()) for r in nm])) if nm else np.nan,
            'missing_ok': float(np.mean([r['lenient'] for r in ms])) if ms else np.nan,
        }
    return worlds, per_w


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='*', default=[])
    ap.add_argument('--pairs', nargs='*', default=[])
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    base = Path(a.dir)
    rng = np.random.default_rng(20261204)
    metrics = ['joint_1k', 'lenient_all', 'k2_1k', 'k4_1k', 'k6_1k', 'k8_1k', 'k8_t0b', 'crosstalk', 'false_unk', 'missing_ok', 'extrap_joint']

    # Load per-arm, per-seed world arrays
    arm_data = {}
    worlds_ref = None
    for arm in a.arms:
        seed_paths = [base / f'{arm}-s{s}' / 'answers.jsonl' for s in a.seeds] if a.seeds else [base / arm / 'answers.jsonl']
        seed_dicts = []
        for p in seed_paths:
            if not p.exists():
                raise FileNotFoundError(p)
            ws, pw = load_world_metrics(p)
            if worlds_ref is None:
                worlds_ref = ws
            else:
                assert ws == worlds_ref, f'world_id mismatch in {p}'
            seed_dicts.append(pw)
        # Average across seeds per world_id for cluster bootstrap, and also record per-seed overall means
        mat = {}
        seed_means = {}
        for m in metrics:
            arr_s = np.array([[sd[w][m] for w in worlds_ref] for sd in seed_dicts], dtype=np.float64)  # [S, W]
            seed_means[m] = [round(100.0 * float(np.nanmean(arr_s[s])), 2) for s in range(len(seed_dicts))]
            mat[m] = np.nanmean(arr_s, axis=0)  # [W]
        arm_data[arm] = {'world': mat, 'seed_means': seed_means}

    W = len(worlds_ref)
    idx = rng.integers(0, W, size=(a.boot, W))

    summary = {'n_worlds': W, 'boot': a.boot, 'seeds': a.seeds, 'arms': {}, 'comparisons': []}
    for arm in a.arms:
        rec = {}
        for m in metrics:
            v = arm_data[arm]['world'][m]
            if np.all(np.isnan(v)):
                continue
            pt = 100.0 * float(np.nanmean(v))
            bs = 100.0 * np.nanmean(v[idx], axis=1)
            lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            sm = arm_data[arm]['seed_means'][m]
            rec[m] = {
                'mean': round(pt, 2),
                'ci95': [round(lo, 2), round(hi, 2)],
                'seed_sd': round(float(np.std(sm, ddof=1)), 2) if len(sm) > 1 else 0.0,
                'by_seed': sm,
            }
        summary['arms'][arm] = rec

    # Paired cluster bootstrap comparisons on primary endpoint + key secondaries
    raw_p_primary = []
    comps = []
    for pair in a.pairs:
        a1, a2 = pair.split(':')
        c_rec = {'a': a1, 'b': a2, 'metrics': {}}
        for m in ('joint_1k', 'lenient_all', 'k2_1k', 'k8_1k', 'k8_t0b', 'crosstalk', 'missing_ok'):
            v1, v2 = arm_data[a1]['world'][m], arm_data[a2]['world'][m]
            if np.all(np.isnan(v1)) or np.all(np.isnan(v2)):
                continue
            diff = v1 - v2
            pt = 100.0 * float(np.nanmean(diff))
            bs = 100.0 * np.nanmean(diff[idx], axis=1)
            lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            # Two-sided bootstrap p-value (exact tail probability with +1 continuity correction)
            p_pos = (np.sum(bs <= 0.0) + 1) / (a.boot + 1)
            p_neg = (np.sum(bs >= 0.0) + 1) / (a.boot + 1)
            pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
            c_rec['metrics'][m] = {
                'delta_pp': round(pt, 2),
                'ci95': [round(lo, 2), round(hi, 2)],
                'p_raw': round(pval, 5),
            }
        raw_p_primary.append(c_rec['metrics']['joint_1k']['p_raw'])
        comps.append(c_rec)

    if comps:
        p_adj = holm_bonferroni(raw_p_primary)
        for c_rec, pa in zip(comps, p_adj):
            c_rec['metrics']['joint_1k']['p_holm'] = round(pa, 5)
    summary['comparisons'] = comps

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    # Print compact readable table
    print(f"=== Cluster Bootstrap Summary (W={W} worlds, B={a.boot}) ===")
    for arm in a.arms:
        r = summary['arms'][arm]
        print(f"  {arm:22s}: Joint>=1k={r['joint_1k']['mean']:5.2f}% {r['joint_1k']['ci95']} (sd={r['joint_1k']['seed_sd']:.2f}) | len={r['lenient_all']['mean']:5.2f}% | K2={r['k2_1k']['mean']:5.2f}% | K8={r['k8_1k']['mean']:5.2f}% | K8_t0B={r['k8_t0b']['mean']:5.2f}% | xt={r['crosstalk']['mean']:4.1f}%")
    if comps:
        print("\n=== Paired World-Cluster Comparisons (Holm-corrected on primary Joint>=1k) ===")
        for c in comps:
            jm = c['metrics']['joint_1k']
            lm = c['metrics']['lenient_all']
            k8 = c['metrics']['k8_t0b']
            print(f"  {c['a']:20s} vs {c['b']:18s}: dJoint={jm['delta_pp']:+6.2f}pp {jm['ci95']} p_holm={jm['p_holm']:.5f} | dLen={lm['delta_pp']:+6.2f}pp | dK8_t0B={k8['delta_pp']:+6.2f}pp")


if __name__ == '__main__':
    main()
