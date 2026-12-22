#!/usr/bin/env python3
"""R8-1 & R8-6: Exact item-level stratified paired bootstrap for RULER length scaling
(4k -> 8k -> 16k -> 32k, B=10,000, n=100/task x 3 tasks) and uncertainty intervals for
extended BABILong (n=250/len = 5 tasks x 50 items) and 6-task zero-shot lm-eval.

Saves canonical results to runs/fair/eval/ruler_scale/stats_ruler_scale.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / 'runs' / 'fair'
TASKS = ('niah_multikey_1', 'niah_multivalue', 'vt')


def item_score(pred: str, refs: list[str]) -> float:
    """Exact RULER string_match_all per-item score (in [0, 100])."""
    p = pred.lower()
    if not refs:
        return 0.0
    hits = sum(1 for r in refs if str(r).lower() in p)
    return 100.0 * hits / len(refs)


def load_task_scores(arm_dir: Path) -> dict[str, np.ndarray] | None:
    out = {}
    for t in TASKS:
        p = arm_dir / f'{t}.jsonl'
        if not p.exists():
            return None
        vals = []
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                vals.append(item_score(r['pred'], r['outputs']))
        out[t] = np.array(vals, dtype=np.float64)
    return out


def paired_item_boot(va: np.ndarray, vb: np.ndarray, B: int = 10000, seed: int = 20261222) -> dict[str, Any]:
    assert len(va) == len(vb) and len(va) > 0
    d = va - vb
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    ple = float((np.sum(means < 0.0) + 0.5 * np.sum(means == 0.0) + 0.5) / (B + 1))
    p = float(min(1.0, max(1.0 / (B + 1), 2.0 * min(ple, 1.0 - ple))))
    return {
        'a_mean': round(float(va.mean()), 2),
        'b_mean': round(float(vb.mean()), 2),
        'delta_pp': round(float(d.mean()), 2),
        'ci95': [round(float(lo), 2), round(float(hi), 2)],
        'p': round(p, 4),
        'sig': bool(lo > 0.0 or hi < 0.0),
        'n': n,
    }


def stratified_macro_boot(sa: dict[str, np.ndarray], sb: dict[str, np.ndarray], B: int = 10000, seed: int = 20261222) -> dict[str, Any]:
    """Stratified item-level paired bootstrap across the 3 equal-weight RULER tasks."""
    rng = np.random.default_rng(seed)
    macro_samples = np.zeros(B, dtype=np.float64)
    a_means, b_means = [], []
    n_tot = 0
    for t in TASKS:
        va, vb = sa[t], sb[t]
        assert len(va) == len(vb)
        n = len(va)
        n_tot += n
        a_means.append(float(va.mean()))
        b_means.append(float(vb.mean()))
        d = va - vb
        idx = rng.integers(0, n, size=(B, n))
        macro_samples += d[idx].mean(axis=1) / len(TASKS)
    lo, hi = np.percentile(macro_samples, [2.5, 97.5])
    delta = float(np.mean(a_means) - np.mean(b_means))
    ple = float((np.sum(macro_samples < 0.0) + 0.5 * np.sum(macro_samples == 0.0) + 0.5) / (B + 1))
    p = float(min(1.0, max(1.0 / (B + 1), 2.0 * min(ple, 1.0 - ple))))
    return {
        'a_mean': round(float(np.mean(a_means)), 2),
        'b_mean': round(float(np.mean(b_means)), 2),
        'delta_pp': round(delta, 2),
        'ci95': [round(float(lo), 2), round(float(hi), 2)],
        'p': round(p, 4),
        'sig': bool(lo > 0.0 or hi < 0.0),
        'n_total': n_tot,
    }


def main() -> None:
    rs_root = FAIR / 'eval' / 'ruler_scale'
    lengths = ('L4096', 'L8192', 'L16384', 'L32768')
    arms_order = [
        'steadyslot-v3-align-lc',
        'steadyslot-v3-naive-lc',
        'kda-hybrid-100B-lc',
        'steadyslot-v3-align',
        'steadyslot-v3-old',
        'kda-hybrid-100B',
        'kda-hybrid-100B-sw4096-sink4',
        'kda-sigmoid-100B',
    ]
    pair_specs = [
        ('steadyslot-v3-align-lc', 'kda-hybrid-100B'),
        ('steadyslot-v3-align-lc', 'kda-hybrid-100B-sw4096-sink4'),
        ('steadyslot-v3-align-lc', 'kda-sigmoid-100B'),
        ('steadyslot-v3-align-lc', 'steadyslot-v3-old'),
        ('steadyslot-v3-align-lc', 'steadyslot-v3-align'),
        ('steadyslot-v3-align-lc', 'steadyslot-v3-naive-lc'),
        ('steadyslot-v3-align-lc', 'kda-hybrid-100B-lc'),
        ('steadyslot-v3-naive-lc', 'steadyslot-v3-old'),
        ('kda-hybrid-100B-lc', 'kda-hybrid-100B'),
    ]

    report: dict[str, Any] = {'boot': 10000, 'tasks': list(TASKS), 'by_length': {}, 'babilong_ext_ci': {}, 'lmeval_se': {}}

    print('=== RULER LENGTH SCALING: STRATIFIED ITEM-LEVEL PAIRED BOOTSTRAP (B=10,000) ===')
    for L in lengths:
        ldir = rs_root / L
        if not ldir.exists():
            continue
        scores = {}
        arm_summary = {}
        for arm in arms_order:
            sc = load_task_scores(ldir / arm)
            if sc is not None:
                scores[arm] = sc
                arm_summary[arm] = {
                    'mean': round(float(np.mean([sc[t].mean() for t in TASKS])), 2),
                    'tasks': {t: round(float(sc[t].mean()), 2) for t in TASKS},
                    'n_per_task': {t: int(len(sc[t])) for t in TASKS},
                }
        pairs_out = {}
        print(f'\n[{L}]')
        for arm, srec in arm_summary.items():
            ts = srec['tasks']
            print(f"  {arm:30s}: mean={srec['mean']:5.2f} | mk1={ts['niah_multikey_1']:5.2f} mv={ts['niah_multivalue']:5.2f} vt={ts['vt']:5.2f}")
        for ca, cb in pair_specs:
            if ca in scores and cb in scores:
                macro = stratified_macro_boot(scores[ca], scores[cb])
                by_t = {t: paired_item_boot(scores[ca][t], scores[cb][t]) for t in TASKS}
                pairs_out[f'{ca}_vs_{cb}'] = {'macro': macro, 'by_task': by_t}
                vt = by_t['vt']
                print(
                    f"  Δ {ca:22s} vs {cb:24s}: macro {macro['delta_pp']:+6.2f} {macro['ci95']} (p={macro['p']:.4f}) | "
                    f"VT {vt['delta_pp']:+6.2f} {vt['ci95']} (p={vt['p']:.4f})"
                )
        report['by_length'][L] = {'arms': arm_summary, 'pairs': pairs_out}

    # BABILong ext binomial uncertainty (n=50 per qa1..qa5 -> n=250 per length)
    be_root = FAIR / 'eval' / 'babilong_ext'
    if be_root.exists():
        print('\n=== BABILONG EXTENDED (8k/16k, n=250/length = 5x50, Binomial SE) ===')
        babi_arms = {}
        for p in sorted(be_root.glob('*/summary.json')):
            d = json.loads(p.read_text())
            name = p.parent.name
            rec = {}
            for lk, lv in d.get('by_length', {}).items():
                # 5 tasks x 50 items = 250 independent binary items; stratified SE = sqrt(sum p_k(1-p_k)/50) / 5
                qas = [lv[q] / 100.0 for q in ('qa1', 'qa2', 'qa3', 'qa4', 'qa5') if q in lv]
                n_q = int(d.get('limit', 50))
                se_pp = 100.0 * math.sqrt(sum(pk * (1.0 - pk) / n_q for pk in qas)) / max(1, len(qas))
                m = float(lv['mean'])
                rec[lk] = {
                    'mean': round(m, 2),
                    'se_pp': round(se_pp, 2),
                    'ci95': [round(max(0.0, m - 1.96 * se_pp), 2), round(min(100.0, m + 1.96 * se_pp), 2)],
                    'n_total': n_q * len(qas),
                }
            babi_arms[name] = rec
            print(f"  {name:30s}: " + ' | '.join(f"{lk}={v['mean']:.1f}±{v['se_pp']:.1f}%" for lk, v in rec.items()))
        # Two-sample normal z-test bounds (conservative independent-item SE)
        babi_pairs = {}
        for ca, cb in [
            ('B13-steadyslot-v3-align-lc', 'B13-kda-hybrid-100B'),
            ('B13-steadyslot-v3-align-lc', 'B13-kda-sigmoid-100B'),
            ('B13-steadyslot-v3-align-lc', 'B13-steadyslot-v3-align'),
            ('B13-steadyslot-v3-align-lc', 'B13-steadyslot-kda'),
            ('B13-steadyslot-v3-align-lc', 'B13-steadyslot-v3-naive-lc'),
            ('B13-steadyslot-v3-align-lc', 'B13-kda-hybrid-100B-lc'),
        ]:
            if ca in babi_arms and cb in babi_arms:
                pr = {}
                for lk in ('8k', '16k'):
                    if lk in babi_arms[ca] and lk in babi_arms[cb]:
                        va, vb = babi_arms[ca][lk], babi_arms[cb][lk]
                        diff = va['mean'] - vb['mean']
                        se = math.hypot(va['se_pp'], vb['se_pp'])
                        z = diff / max(se, 1e-9)
                        p = math.erfc(abs(z) / math.sqrt(2.0))
                        pr[lk] = {
                            'delta_pp': round(diff, 2),
                            'se_indep_pp': round(se, 2),
                            'ci95_indep': [round(diff - 1.96 * se, 2), round(diff + 1.96 * se, 2)],
                            'z': round(z, 2),
                            'p_indep': round(p, 4),
                        }
                babi_pairs[f'{ca}_vs_{cb}'] = pr
                print(f"  Δ {ca:28s} vs {cb:24s}: " + ' | '.join(f"{lk} {v['delta_pp']:+.1f} (SE={v['se_indep_pp']:.1f}, p={v['p_indep']:.3f})" for lk, v in pr.items()))
        report['babilong_ext_ci'] = {'arms': babi_arms, 'pairs': babi_pairs}

    # Zero-shot lm-eval pooled stderr across the 6 tasks
    lm_root = FAIR / 'eval' / 'lmeval'
    if lm_root.exists():
        print('\n=== ZERO-SHOT LM-EVAL 6-TASK POOLED STDERR ===')
        for arm in ('B13-steadyslot-v3-align-lc', 'B13-steadyslot-v3-align', 'B13-steadyslot-v3-naive-lc', 'B13-kda-hybrid-100B-lc', 'B13-steadyslot-kda', 'B13-kda-hybrid', 'B13-kda'):
            sp = lm_root / arm / 'summary.json'
            if not sp.exists():
                continue
            d = json.loads(sp.read_text())
            ses = [float(v['stderr']) for v in d.get('tasks', {}).values() if v.get('stderr') is not None]
            pooled_se = math.sqrt(sum(s * s for s in ses)) / len(ses) if ses else None
            report['lmeval_se'][arm] = {
                'mean_acc': d.get('mean_acc'),
                'pooled_se_pp': round(pooled_se, 3) if pooled_se is not None else None,
            }
            print(f"  {arm:30s}: mean={d.get('mean_acc'):5.2f}% ± {pooled_se:.2f}pp (pooled SE)" if pooled_se else f"  {arm:30s}: mean={d.get('mean_acc'):5.2f}%")

    out = rs_root / 'stats_ruler_scale.json'
    out.write_text(json.dumps(report, indent=2))
    print(f'\nSaved RULER/BABILong/lm-eval stats -> {out}')


if __name__ == '__main__':
    main()
