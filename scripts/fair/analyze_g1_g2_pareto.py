#!/usr/bin/env python3
"""Aggregate Stage-1 Decision Probes (G1 8k/16k/32k Crossover + G2 6D Retention-Revision Pareto),
Blind R6 Validation Splits (G1' / G2'), and R7 Solid Remediation Suite (3-seed G1'/G1-OOD,
StreamingLLM/Window-Adapted Hybrid controls, tf32 vs bf16 precision control, true same-adapter B_ver).

Statistically rigorous aggregation (R5-8 + R6-2 + R7 fixes):
  - Clusters paired bootstrap strictly by `base_id` (averaging F/V expression pairs that share
    identical facts, targets, and 32k filler before resampling independent base worlds).
  - Uses two-way (base_id x seed, B=20,000) bootstrap CIs for all 3-seed 1.36B comparisons.
  - Uses exact tie-splitting two-sided bootstrap p-values clamped to [1/B, 1.0] (eliminating p > 1).
  - Reports n_base_ids, n_worlds, and corr(F, V) alongside delta_pp, ci95, and p.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / 'runs' / 'fair'


def _answer_degradation_stats(ans_path: Path, filter_fn=None) -> dict[str, Any] | None:
    """Compute symmetric output-diversity & degeneration diagnostics (R8-4) from answers.jsonl.

    Separates legitimate `UNKNOWN` abstention from degenerate non-vocab `UN*` garbage
    (e.g., `"UN"`, `"UNUNUNUN"`) and reports `distinct_outputs` symmetrically across ALL rows.
    """
    if not ans_path.exists():
        return None
    n = 0
    n_unk = 0
    n_un = 0
    n_nonvocab_un = 0
    ctr: collections.Counter[str] = collections.Counter()
    with ans_path.open('r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if filter_fn and not filter_fn(r):
                continue
            pred = str(r.get('text', r.get('pred', ''))).strip()
            norm = pred.splitlines()[0].strip() if pred else ''
            up = norm.upper()
            n += 1
            if up == 'UNKNOWN':
                n_unk += 1
            if up.startswith('UN'):
                n_un += 1
                if up != 'UNKNOWN':
                    n_nonvocab_un += 1
            ctr[norm[:24]] += 1
    if n == 0:
        return None
    return {
        'n_cases': n,
        'distinct_outputs': len(ctr),
        'unknown_rate': round(100.0 * n_unk / n, 2),
        'nonvocab_un_rate': round(100.0 * n_nonvocab_un / n, 2),
        'un_prefix_rate': round(100.0 * n_un / n, 2),
        'top_preds': [[k, v] for k, v in ctr.most_common(4)],
    }


def load_world_metrics(ans_path: Path, filter_fn=None) -> tuple[dict[str, dict[str, float]], dict[str, tuple[str, str]]]:
    """Return per-world metrics and mapping world_id -> (base_id, expression)."""
    by_w = collections.defaultdict(dict)
    w_info: dict[str, tuple[str, str]] = {}
    with ans_path.open('r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if filter_fn and not filter_fn(r):
                continue
            wid = r['world_id']
            by_w[wid][r['coordinate']] = r
            if wid not in w_info:
                bid = r.get('base_id') or wid.rsplit('_', 1)[0]
                expr = r.get('expression') or wid.rsplit('_', 1)[-1]
                w_info[wid] = (bid, expr)
    out = {}
    for wid, d in by_w.items():
        va, vb, ia = d.get('valid_update_A'), d.get('valid_update_B'), d.get('ignored_update_A')
        ins, dbl = d.get('insert_A'), d.get('double_update_A')
        rec = {}
        if va:
            rec['A'] = 100.0 * float(va['lenient'])
            rec['stale'] = 100.0 * float(va['hit_lure'])
        if vb:
            rec['B'] = 100.0 * float(vb['lenient'])
        if va and vb:
            rec['joint'] = 100.0 * float(va['lenient'] and vb['lenient'])
        if ia:
            rec['rej'] = 100.0 * float(ia['lenient'])
            rec['fovr'] = 100.0 * float(ia['hit_lure'])
        if ins:
            rec['ins'] = 100.0 * float(ins['lenient'])
        if dbl:
            rec['dbl'] = 100.0 * float(dbl['lenient'])
            rec['dbl_v1'] = 100.0 * float(dbl['hit_lure'])
            rec['dbl_v0'] = 100.0 * float(dbl.get('hit_lure_orig', False))
        if rec:
            out[wid] = rec
    return out, w_info


def paired_boot_ci(
    a_path: Path,
    b_path: Path,
    metric: str,
    filter_fn=None,
    B: int = 20000,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """Base-ID clustered paired bootstrap with exact tie-splitting two-sided p-value in [1/B, 1.0]."""
    if not (a_path.exists() and b_path.exists()):
        return None
    da, info_a = load_world_metrics(a_path, filter_fn)
    db, _ = load_world_metrics(b_path, filter_fn)
    wkeys = sorted(w for w in (set(da) & set(db)) if metric in da[w] and metric in db[w])
    if not wkeys:
        return None

    # Group paired world differences by independent base_id (collapsing shared-filler F/V pairs)
    by_base: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for w in wkeys:
        bid, expr = info_a[w]
        by_base[bid][expr] = da[w][metric] - db[w][metric]

    base_keys = sorted(by_base)
    base_diffs = np.array([float(np.mean(list(by_base[b].values()))) for b in base_keys], dtype=np.float64)

    # Compute empirical F/V correlation on paired differences when both F and V exist
    fv_pairs = [(d['F'], d['V']) for d in by_base.values() if 'F' in d and 'V' in d]
    corr_fv = None
    if len(fv_pairs) >= 3:
        fa = np.array([x[0] for x in fv_pairs], dtype=np.float64)
        vb = np.array([x[1] for x in fv_pairs], dtype=np.float64)
        if np.std(fa) > 1e-12 and np.std(vb) > 1e-12:
            corr_fv = round(float(np.corrcoef(fa, vb)[0, 1]), 3)

    rng = np.random.default_rng(seed)
    n_b = len(base_diffs)
    means = np.empty(B, dtype=np.float64)
    chunk = 2000
    for start in range(0, B, chunk):
        end = min(B, start + chunk)
        idx = rng.integers(0, n_b, size=(end - start, n_b))
        means[start:end] = base_diffs[idx].mean(axis=1)

    lo, hi = np.percentile(means, [2.5, 97.5])
    delta = float(base_diffs.mean())
    p_le = float((means < 0.0).mean() + 0.5 * (means == 0.0).mean())
    p = float(min(1.0, max(1.0 / B, 2.0 * min(p_le, 1.0 - p_le))))
    return {
        'delta_pp': round(delta, 2),
        'ci95': [round(float(lo), 2), round(float(hi), 2)],
        'p': round(p, 4),
        'p_at_floor': bool(p <= 1.01 / B),
        'n_base_ids': n_b,
        'n_worlds': len(wkeys),
        'cluster_unit': 'base_id',
        'corr_fv': corr_fv,
    }


def _collect_g1_group(gdir: Path, arms: list[str], b13_pairs: bool = False) -> dict[str, Any] | None:
    if not gdir.exists():
        return None
    grec: dict[str, Any] = {'arms': {}, 'pairs': {}}
    for arm in arms:
        sp = gdir / arm / 'summary.json'
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        cells = dict(s['by_cell'])
        ap = gdir / arm / 'answers.jsonl'
        if ap.exists():
            deg32 = _answer_degradation_stats(ap, lambda r: r['g2'] == 32768)
            if deg32:
                cells['_output_diag_32k'] = deg32
        grec['arms'][arm] = cells
        row_s = []
        for gap in (8192, 16384, 32768):
            c = s['by_cell'].get(f'G1_0_G2_{gap}')
            if c:
                row_s.append(f'{gap//1024}k={c["joint_AB"]:5.2f}% (A={c["valid_A_acc"]:4.1f}/B={c["valid_B_retain"]:4.1f}/St={c["valid_A_stale"]:4.1f})')
        print(f'  {arm:26s}: ' + ' | '.join(row_s))
    if b13_pairs:
        pair_list = [
            ('steadyslot-kda', 'steadyslot-v4-kda'),
            ('steadyslot-v4-kda', 'kda-hybrid-2B'),
            ('steadyslot-v4-kda', 'kda-sigmoid-2B'),
            ('steadyslot-v4-kda', 'steadyslot-kda'),
            ('steadyslot-v4-kda', 'kda-hybrid-100B'),
            ('steadyslot-v4-kda', 'kda-sigmoid-100B'),
            ('steadyslot-v4-kda', 'kda-hybrid-2B-sw4096'),
            ('steadyslot-v4-kda', 'kda-hybrid-100B-sw4096'),
            ('steadyslot-v4-kda', 'kda-hybrid-100B-sw4096-ft'),
            ('steadyslot-v4-kda', 'kda-hybrid-2B-sw4096-ft'),
            ('steadyslot-v4-kda-nobver', 'steadyslot-v4-kda'),
            ('steadyslot-kda', 'kda-hybrid-2B'),
            ('steadyslot-kda', 'kda-sigmoid-2B'),
            ('steadyslot-kda', 'kda-hybrid-100B'),
            ('steadyslot-kda', 'kda-sigmoid-100B'),
            ('steadyslot-kda', 'kda-hybrid-100B-sw4096-ft'),
            ('steadyslot-kda', 'kda-hybrid-2B-sw4096-ft'),
            ('kda-sigmoid-2B', 'kda-hybrid-2B'),
            ('kda-sigmoid-100B', 'kda-hybrid-100B'),
            ('kda-hybrid-2B-sw4096', 'kda-hybrid-2B'),
            ('kda-hybrid-100B-sw4096', 'kda-hybrid-100B'),
            ('kda-hybrid-100B-sw4096-ft', 'kda-hybrid-100B'),
            ('kda-hybrid-2B-sw4096-ft', 'kda-hybrid-2B'),
        ]
        for cand, base in pair_list:
            if not ((gdir / cand / 'answers.jsonl').exists() and (gdir / base / 'answers.jsonl').exists()):
                continue
            prec = {}
            for gap in (8192, 16384, 32768):
                ci = paired_boot_ci(
                    gdir / cand / 'answers.jsonl',
                    gdir / base / 'answers.jsonl',
                    'joint',
                    filter_fn=lambda r, g=gap: r['g2'] == g,
                )
                if ci:
                    prec[f'{gap//1024}k'] = ci
            if prec:
                grec['pairs'][f'{cand}_vs_{base}'] = prec
                pstr = ' | '.join(f'{k}: {v["delta_pp"]:+.2f} [{v["ci95"][0]:+.1f},{v["ci95"][1]:+.1f}] (p={v["p"]}, nB={v["n_base_ids"]})' for k, v in prec.items())
                print(f'  Δ {cand:22s} vs {base:20s}: {pstr}')
    return grec


def _collect_g2_long(dlng: Path, arms: list[str]) -> dict[str, Any] | None:
    if not dlng.exists():
        return None
    arms_rec, pairs_rec = {}, {}
    for arm in arms:
        sp = dlng / arm / 'summary.json'
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        arms_rec[arm] = s
        print(f'  [{arm}]')
        for g1 in (8192, 16384, 32768):
            c = s['by_cell'].get(f'G1_{g1}_G2_1024')
            if c:
                print(
                    f'    G1={g1//1024:2d}k: Joint={c["joint_AB"]:5.2f}% | A={c["valid_A_acc"]:5.1f}% | '
                    f'Stale={c["valid_A_stale"]:5.1f}% | B={c["valid_B_retain"]:5.1f}% | '
                    f'Rej={c["ignored_A_reject"]:5.1f}% | FO={c["ignored_A_false_overwrite"]:4.1f}% | '
                    f'Ins={c["insert_A_acc"]:5.1f}% | DblUpd={c["double_update_A_acc"]:5.1f}% '
                    f'(v1={c["double_update_stale_v1"]:4.1f}/v0={c["double_update_stale_v0"]:4.1f})'
                )
    pair_list = [
        ('steadyslot-v4-kda', 'steadyslot-kda'),
        ('steadyslot-v4-kda', 'kda-hybrid-2B'),
        ('steadyslot-v4-kda', 'kda-sigmoid-2B'),
        ('steadyslot-v4-kda', 'kda-hybrid-100B'),
        ('steadyslot-v4-kda', 'kda-sigmoid-100B'),
        ('steadyslot-v4-kda-nobver', 'steadyslot-v4-kda'),
        ('steadyslot-kda', 'kda-hybrid-2B'),
        ('steadyslot-kda', 'kda-sigmoid-2B'),
        ('steadyslot-v4-kda-gateft', 'steadyslot-v4-kda'),
        ('steadyslot-v4-kda-gateft', 'steadyslot-v3-kda-gateft'),
    ]
    for cand, base in pair_list:
        if not ((dlng / cand / 'answers.jsonl').exists() and (dlng / base / 'answers.jsonl').exists()):
            continue
        prec = {}
        for g1 in (8192, 16384, 32768):
            prec[f'{g1//1024}k'] = {
                m: paired_boot_ci(dlng / cand / 'answers.jsonl', dlng / base / 'answers.jsonl', m, filter_fn=lambda r, g=g1: r['g1'] == g)
                for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins', 'dbl')
            }
        pairs_rec[f'{cand}_vs_{base}'] = prec
        pstr = ' | '.join(
            f'{k}: J {v["joint"]["delta_pp"]:+.2f} {v["joint"]["ci95"]} (p={v["joint"]["p"]}, nB={v["joint"]["n_base_ids"]})'
            for k, v in prec.items() if v['joint']
        )
        print(f'  Δ {cand:24s} vs {base:20s}: {pstr}')
    return {'arms': arms_rec, 'pairs': pairs_rec}


def main() -> None:
    report: dict[str, Any] = {
        'cluster_unit': 'base_id',
        'boot': 20000,
        'p_method': 'tie_splitting_two_sided_clamped',
        'g1_extrap': {},
        'g1_blind_r6': {},
        'g2_delayed_std': {},
        'g2_delayed_long': {},
        'g2_blind_r6': {},
    }

    b13_g1_arms = [
        'steadyslot-v3-align-lc',
        'steadyslot-v3-align',
        'steadyslot-kda',
        'steadyslot-v4-kda',
        'steadyslot-v4-kda-nobver',
        'kda-hybrid-2B',
        'kda-hybrid-2B-sw4096',
        'kda-hybrid-2B-sw4096-sink4',
        'kda-hybrid-2B-sw4096-ft',
        'kda-sigmoid-2B',
        'kda-hybrid-100B',
        'kda-hybrid-100B-sw4096',
        'kda-hybrid-100B-sw4096-sink4',
        'kda-hybrid-100B-sw4096-ft',
        'kda-sigmoid-100B',
    ]

    # 1. Canonical G1 Length-Scaling Crossover (8k / 16k / 32k, 32 base_ids = 64W per gap)
    print('=== GATE 1: 8k -> 16k -> 32k LENGTH-SCALING CROSSOVER (base_id clustered, B=20,000) ===')
    for group, arms, is_b13 in [
        ('B13-lr1.5e-4', b13_g1_arms, True),
        ('B13-lr6e-4', b13_g1_arms, True),
        ('M-fullft', ['steadyslot-rwkv7-s0', 'rwkv7-s0', 'steadyslot-kda-s0', 'kda-s0', 'kda-hybrid-s0'], False),
    ]:
        gdir = FAIR / 'eval' / 'g1_extrap' / group
        if gdir.exists():
            print(f'\n[{group}]')
            rec = _collect_g1_group(gdir, arms, b13_pairs=is_b13)
            if rec:
                report['g1_extrap'][group] = rec

    # 1b. Pre-Frozen Blind G1' Validation Split (64 base_ids = 128W per gap)
    print('\n=== BLIND R6 VALIDATION: G1\' (64 independent base_ids = 128W per gap) ===')
    for group in ('B13-lr1.5e-4', 'B13-lr6e-4'):
        gdir = FAIR / 'eval' / 'g1_blind_r6' / group
        if gdir.exists():
            print(f'\n[G1\' {group}]')
            rec = _collect_g1_group(gdir, b13_g1_arms, b13_pairs=True)
            if rec:
                report['g1_blind_r6'][group] = rec

    # 2. G2 Standard E1-Delayed (G1=0..4k, 240 base_ids = 480W) on 1.36B deladapt-v2
    print('\n=== GATE 2A: 1.36B deladapt-v2 ON STANDARD E1-DELAYED (G1 >= 512, 240 base_ids / 480W) ===')
    dstd = FAIR / 'eval' / 'delayed' / 'B13-deladapt-v2-lr6e-4'
    g2_arms = [
        'steadyslot-v4-kda',
        'steadyslot-v4-kda-nobver',
        'steadyslot-v4-kda-gateft',
        'steadyslot-kda',
        'steadyslot-v3-kda-gateft',
        'kda-hybrid-2B',
        'kda-sigmoid-2B',
        'kda-hybrid-100B',
        'kda-sigmoid-100B',
    ]
    if dstd.exists():
        arms_rec, pairs_rec = {}, {}
        for arm in g2_arms:
            sp = dstd / arm / 'summary.json'
            if not sp.exists():
                continue
            s = json.loads(sp.read_text())
            o = s['out_of_window_G1_ge_512']
            arms_rec[arm] = {
                'G1_0': s['in_window_G1_0'],
                'G1_ge_512': o,
                'G1_512_2048': s['out_of_window_G1_512_2048'],
                'G1_4096': s['out_of_window_G1_4096'],
                'by_load': s['by_load_out_of_window'],
            }
            k2 = s['by_load_out_of_window']['K2']['joint_AB']
            k8 = s['by_load_out_of_window']['K8']['joint_AB']
            print(
                f'  {arm:24s}: Joint={o["joint_AB"]:5.2f}% | A={o["valid_A_acc"]:5.1f}% | '
                f'Stale={o["valid_A_stale"]:5.1f}% | B={o["valid_B_retain"]:5.1f}% | '
                f'Rej={o["ignored_A_reject"]:5.1f}% | FO={o["ignored_A_false_overwrite"]:4.1f}% | '
                f'Ins={o["insert_A_acc"]:5.1f}% | K2->K8: {k2:.1f}->{k8:.1f}%'
            )
        std_pairs = [
            ('steadyslot-v4-kda', 'steadyslot-kda'),
            ('steadyslot-v4-kda', 'kda-hybrid-2B'),
            ('steadyslot-v4-kda', 'kda-sigmoid-2B'),
            ('steadyslot-v4-kda', 'kda-hybrid-100B'),
            ('steadyslot-v4-kda', 'kda-sigmoid-100B'),
            ('steadyslot-v4-kda-nobver', 'steadyslot-v4-kda'),
            ('steadyslot-kda', 'kda-hybrid-2B'),
            ('steadyslot-kda', 'kda-sigmoid-2B'),
            ('steadyslot-v4-kda-gateft', 'steadyslot-v4-kda'),
            ('steadyslot-v4-kda-gateft', 'steadyslot-v3-kda-gateft'),
        ]
        for cand, base in std_pairs:
            if not ((dstd / cand / 'answers.jsonl').exists() and (dstd / base / 'answers.jsonl').exists()):
                continue
            prec = {}
            for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins'):
                ci = paired_boot_ci(dstd / cand / 'answers.jsonl', dstd / base / 'answers.jsonl', m, filter_fn=lambda r: r['g1'] >= 512)
                if ci:
                    prec[m] = ci
            if prec:
                pairs_rec[f'{cand}_vs_{base}'] = prec
                print(
                    f'  Δ {cand:24s} vs {base:20s}: Joint {prec["joint"]["delta_pp"]:+.2f} {prec["joint"]["ci95"]} '
                    f'(p={prec["joint"]["p"]}, nB={prec["joint"]["n_base_ids"]}) | A {prec["A"]["delta_pp"]:+.2f} | Stale {prec["stale"]["delta_pp"]:+.2f}'
                )
        report['g2_delayed_std'] = {'arms': arms_rec, 'pairs': pairs_rec}

    # 3. Canonical G2 Long-Range 6D Delayed Revision (24 base_ids = 48W per G1)
    print('\n=== GATE 2B: 1.36B deladapt-v2 ON CANONICAL G2 (G1=8k/16k/32k, 24 base_ids / 48W) ===')
    dlng = FAIR / 'eval' / 'g2_delayed_long' / 'B13-deladapt-v2-lr6e-4'
    rec_g2 = _collect_g2_long(dlng, g2_arms)
    if rec_g2:
        report['g2_delayed_long'] = rec_g2

    # 3b. Pre-Frozen Blind G2' Long-Range 6D Validation Split (64 base_ids = 128W per G1)
    print('\n=== BLIND R6 VALIDATION: G2\' (G1=8k/16k/32k, 64 independent base_ids = 128W per G1) ===')
    dlng_b = FAIR / 'eval' / 'g2_blind_r6' / 'B13-deladapt-v2-lr6e-4'
    rec_g2b = _collect_g2_long(dlng_b, g2_arms)
    if rec_g2b:
        report['g2_blind_r6'] = rec_g2b

    # 3c. General Two-Way (base_id x seed, B=20,000) bootstrap helpers
    def _load_seed_matrix(paths: list[Path], filter_fn, metric: str) -> tuple[np.ndarray, list[str]] | None:
        if not all(p.exists() for p in paths):
            return None
        mats, bkeys_ref = [], None
        for p in paths:
            d, info = load_world_metrics(p, filter_fn)
            by_b = collections.defaultdict(list)
            for w, rec in d.items():
                if metric in rec:
                    by_b[info[w][0]].append(rec[metric])
            bkeys = sorted(by_b)
            if not bkeys:
                return None
            if bkeys_ref is None:
                bkeys_ref = bkeys
            else:
                assert bkeys == bkeys_ref, f'Mismatched base_ids across seeds in {p}'
            mats.append([float(np.mean(by_b[b])) for b in bkeys])
        return np.array(mats, dtype=np.float64), (bkeys_ref or [])

    def _arm_3seed_stats(paths: list[Path], filter_fn, metrics: tuple[str, ...]) -> dict[str, Any] | None:
        out_m: dict[str, Any] = {}
        for m in metrics:
            res = _load_seed_matrix(paths, filter_fn, m)
            if res is None:
                continue
            mat, bkeys = res
            per_seed = [round(float(x), 2) for x in mat.mean(axis=1)]
            out_m[m] = {
                'mean': round(float(mat.mean()), 2),
                'sd': round(float(np.std(mat.mean(axis=1), ddof=1)), 2) if len(per_seed) > 1 else 0.0,
                'seeds': per_seed,
                'n_seeds': len(per_seed),
                'n_base_ids': len(bkeys),
            }
        return out_m if out_m else None

    def _twoway_paths(pa: list[Path], pb: list[Path], filter_fn, metric: str, B: int = 20000, seed: int = 20261220):
        ra = _load_seed_matrix(pa, filter_fn, metric)
        rb = _load_seed_matrix(pb, filter_fn, metric)
        if ra is None or rb is None:
            return None
        ma, ba = ra
        mb, bb = rb
        assert ba == bb, 'Mismatched base_ids between arms'
        D = ma - mb
        n, w = D.shape
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(B // 1000):
            wi = rng.integers(0, w, size=(1000, w))
            m = D[:, wi].mean(axis=2).T
            si = rng.integers(0, n, size=(1000, n))
            samples.append(np.take_along_axis(m, si, axis=1).mean(axis=1))
        s = np.concatenate(samples)
        lo, hi = np.percentile(s, [2.5, 97.5])
        ple = float((np.sum(s < 0.0) + 0.5 * np.sum(s == 0.0) + 0.5) / (B + 1))
        p = float(min(1.0, max(1.0 / (B + 1), 2.0 * min(ple, 1.0 - ple))))

        # R8-2: Exact seed-level paired t-interval (df = n_seeds - 1) alongside two-way bootstrap
        seed_diffs = D.mean(axis=1)  # [n_seeds]
        delta = float(seed_diffs.mean())
        sd_diff = float(np.std(seed_diffs, ddof=1)) if n > 1 else 0.0
        se_diff = sd_diff / float(np.sqrt(n)) if n > 1 else 0.0
        t_crit_map = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
        t_crit = t_crit_map.get(n - 1, 1.959963985)
        if se_diff > 1e-12:
            t_stat = float(delta / se_diff)
            t_lo = float(delta - t_crit * se_diff)
            t_hi = float(delta + t_crit * se_diff)
        else:
            t_stat = float('inf') if abs(delta) > 1e-12 else 0.0
            t_lo = delta
            t_hi = delta
        tw_sig = bool(lo > 0.0 or hi < 0.0)
        seed_t_sig = bool(t_lo > 0.0 or t_hi < 0.0)
        return {
            'a_mean': round(float(ma.mean()), 2),
            'a_seeds': [round(float(x), 2) for x in ma.mean(axis=1)],
            'a_sd': round(float(np.std(ma.mean(axis=1), ddof=1)), 2),
            'b_mean': round(float(mb.mean()), 2),
            'b_seeds': [round(float(x), 2) for x in mb.mean(axis=1)],
            'b_sd': round(float(np.std(mb.mean(axis=1), ddof=1)), 2),
            'delta_pp': round(delta, 2),
            'seed_diffs': [round(float(x), 2) for x in seed_diffs],
            'twoway_ci95': [round(float(lo), 2), round(float(hi), 2)],
            'p_twoway': round(p, 4),
            'seed_t_stat': round(t_stat, 2) if np.isfinite(t_stat) else None,
            'seed_t_ci95': [round(t_lo, 2), round(t_hi, 2)],
            'seed_t_df': n - 1,
            'tw_sig': tw_sig,
            'seed_t_sig': seed_t_sig,
            'both_sig': bool(tw_sig and seed_t_sig),
            'n_seeds': n,
            'n_base_ids': w,
        }

    def _twoway_3seed(base_dir: Path, arm_a: str, arm_b: str, filter_fn, metric: str, B: int = 20000, seed: int = 20261220, s0_suffix: bool = False):
        a0 = f'{arm_a}-s0' if s0_suffix else arm_a
        b0 = f'{arm_b}-s0' if s0_suffix else arm_b
        pa = [base_dir / a0 / 'answers.jsonl', base_dir / f'{arm_a}-s1' / 'answers.jsonl', base_dir / f'{arm_a}-s2' / 'answers.jsonl']
        pb = [base_dir / b0 / 'answers.jsonl', base_dir / f'{arm_b}-s1' / 'answers.jsonl', base_dir / f'{arm_b}-s2' / 'answers.jsonl']
        return _twoway_paths(pa, pb, filter_fn, metric, B=B, seed=seed)

    print('\n=== 3-SEED B13 DELADAPT-V2 (bf16, lr=6e-4): V4 vs V3 TWO-WAY (base_id x seed) ===')
    ts_rec: dict[str, Any] = {'std_G1_ge_512': {}, 'blind_g2': {}}
    for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins'):
        r = _twoway_3seed(dstd, 'steadyslot-v4-kda', 'steadyslot-kda', lambda row: row['g1'] >= 512, m)
        if r:
            ts_rec['std_G1_ge_512'][m] = r
    if 'joint' in ts_rec['std_G1_ge_512']:
        j = ts_rec['std_G1_ge_512']['joint']
        print(f"  Std E1-Delayed (nB={j['n_base_ids']}): v4={j['a_mean']}% {j['a_seeds']} vs v3={j['b_mean']}% {j['b_seeds']} | Δ={j['delta_pp']:+.2f} twCI={j['twoway_ci95']} (p={j['p_twoway']})")
    for g1 in (8192, 16384, 32768):
        gk = f'{g1//1024}k'
        ts_rec['blind_g2'][gk] = {}
        for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins', 'dbl'):
            r = _twoway_3seed(dlng_b, 'steadyslot-v4-kda', 'steadyslot-kda', lambda row, g=g1: row['g1'] == g, m)
            if r:
                ts_rec['blind_g2'][gk][m] = r
        if 'joint' in ts_rec['blind_g2'][gk]:
            j = ts_rec['blind_g2'][gk]['joint']
            print(f"  Blind G2' {gk:3s} (nB={j['n_base_ids']}): v4={j['a_mean']}% {j['a_seeds']} vs v3={j['b_mean']}% {j['b_seeds']} | Δ={j['delta_pp']:+.2f} twCI={j['twoway_ci95']} (p={j['p_twoway']})")
    report['b13_deladapt_3seed_v4_vs_v3'] = ts_rec

    # 4. R7 3-Seed Verification on Blind G1' AND Pre-Frozen Out-of-Template G1-OOD
    def _collect_g1_3seed(gdir: Path, arms: list[str], pairs: list[tuple[str, str]], label: str) -> dict[str, Any] | None:
        if not gdir.exists():
            return None
        print(f'\n=== 3-SEED {label} ({gdir.name}, two-way base_id x seed, B=20,000) ===')
        rec: dict[str, Any] = {'arms': {}, 'pairs': {}, 'same_adapter_nobver': {}}
        for arm in arms:
            paths = [gdir / f'{arm}-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
            if not all(p.exists() for p in paths):
                continue
            arm_rec = {}
            parts = []
            for gap in (8192, 16384, 32768):
                gk = f'{gap//1024}k'
                st = _arm_3seed_stats(paths, lambda r, g=gap: r['g2'] == g, ('joint', 'A', 'B', 'stale'))
                if st:
                    # R8-4: symmetric distinct-output & non-vocab UN* diagnostics on EVERY row (averaged across seeds)
                    degs = [_answer_degradation_stats(p, lambda r, g=gap: r['g2'] == g) for p in paths]
                    degs = [d for d in degs if d]
                    if degs:
                        st['output_diag'] = {
                            'distinct_mean': round(float(np.mean([d['distinct_outputs'] for d in degs])), 1),
                            'distinct_seeds': [d['distinct_outputs'] for d in degs],
                            'unknown_rate_mean': round(float(np.mean([d['unknown_rate'] for d in degs])), 1),
                            'nonvocab_un_rate_mean': round(float(np.mean([d['nonvocab_un_rate'] for d in degs])), 2),
                        }
                    arm_rec[gk] = st
                    j = st['joint']
                    parts.append(f"{gk}={j['mean']:5.2f}±{j['sd']:4.1f}% {j['seeds']}")
            rec['arms'][arm] = arm_rec
            print(f'  {arm:20s}: ' + ' | '.join(parts))
        for cand, base in pairs:
            pa = [gdir / f'{cand}-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
            pb = [gdir / f'{base}-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
            if not (all(p.exists() for p in pa) and all(p.exists() for p in pb)):
                continue
            prec = {}
            for gap in (8192, 16384, 32768):
                gk = f'{gap//1024}k'
                ci = _twoway_paths(pa, pb, lambda r, g=gap: r['g2'] == g, 'joint')
                if ci:
                    prec[gk] = ci
            if prec:
                rec['pairs'][f'{cand}_vs_{base}'] = prec
                pstr = ' | '.join(f"{k}: {v['delta_pp']:+.2f} {v['twoway_ci95']} (p={v['p_twoway']})" for k, v in prec.items())
                print(f'  Δ {cand:18s} vs {base:18s}: {pstr}')
        # Same-adapter B_ver knockout on s0 if present
        nv_p = gdir / 'steadyslot-v4-kda-nobver-s0' / 'answers.jsonl'
        v4_p = gdir / 'steadyslot-v4-kda-s0' / 'answers.jsonl'
        if nv_p.exists() and v4_p.exists():
            nv_rec = {}
            for gap in (8192, 16384, 32768):
                gk = f'{gap//1024}k'
                ci = paired_boot_ci(nv_p, v4_p, 'joint', filter_fn=lambda r, g=gap: r['g2'] == g)
                if ci:
                    nv_rec[gk] = ci
            rec['same_adapter_nobver']['s0'] = nv_rec
            pstr = ' | '.join(f"{k}: {v['delta_pp']:+.2f} {v['ci95']} (p={v['p']})" for k, v in nv_rec.items())
            print(f'  Same-adapter B_ver=0 s0 vs v4 s0   : {pstr}')
        return rec

    g1_3s_arms_6 = [
        'steadyslot-v3-align-lc',
        'steadyslot-v3-naive-lc',
        'kda-hybrid-100B-lc',
        'steadyslot-v3-align',
        'steadyslot-kda',
        'steadyslot-v4-kda',
        'kda-hybrid-100B',
        'kda-hybrid-2B',
        'kda-sigmoid-100B',
    ]
    g1_3s_arms_15 = [
        'steadyslot-v3-align-lc',
        'steadyslot-v3-naive-lc',
        'kda-hybrid-100B-lc',
        'steadyslot-v3-align',
        'steadyslot-kda',
        'steadyslot-v4-kda',
        'kda-hybrid-100B',
        'kda-hybrid-2B',
        'kda-sigmoid-100B',
    ]
    g1_3s_pairs = [
        ('steadyslot-v3-align-lc', 'steadyslot-v3-align'),
        ('steadyslot-v3-align-lc', 'steadyslot-v3-naive-lc'),
        ('steadyslot-v3-align-lc', 'kda-hybrid-100B-lc'),
        ('steadyslot-v3-align-lc', 'steadyslot-kda'),
        ('steadyslot-v3-align-lc', 'steadyslot-v4-kda'),
        ('steadyslot-v3-align-lc', 'kda-hybrid-100B'),
        ('steadyslot-v3-align-lc', 'kda-hybrid-2B'),
        ('steadyslot-v3-align-lc', 'kda-sigmoid-100B'),
        ('steadyslot-v3-naive-lc', 'steadyslot-kda'),
        ('steadyslot-v3-naive-lc', 'kda-hybrid-100B-lc'),
        ('steadyslot-v3-naive-lc', 'kda-sigmoid-100B'),
        ('kda-hybrid-100B-lc', 'kda-hybrid-100B'),
        ('kda-hybrid-100B-lc', 'kda-sigmoid-100B'),
        ('steadyslot-kda', 'steadyslot-v4-kda'),
        ('steadyslot-kda', 'kda-hybrid-100B'),
        ('steadyslot-kda', 'kda-hybrid-2B'),
        ('steadyslot-kda', 'kda-sigmoid-100B'),
        ('steadyslot-v4-kda', 'kda-hybrid-100B'),
        ('steadyslot-v4-kda', 'kda-hybrid-2B'),
        ('steadyslot-v4-kda', 'kda-sigmoid-100B'),
        ('kda-sigmoid-100B', 'kda-hybrid-100B'),
        ('kda-sigmoid-100B', 'kda-hybrid-2B'),
    ]

    report['g1_blind_r6_3s'] = {}
    for grp, arms in [('B13-lr6e-4-3s', g1_3s_arms_6), ('B13-lr1.5e-4-3s', g1_3s_arms_15)]:
        r = _collect_g1_3seed(FAIR / 'eval' / 'g1_blind_r6' / grp, arms, g1_3s_pairs, "BLIND G1'")
        if r:
            report['g1_blind_r6_3s'][grp.replace('-3s', '')] = r

    report['g1_ood_r7_3s'] = {}
    for grp, arms in [('B13-lr6e-4-3s', g1_3s_arms_6), ('B13-lr1.5e-4-3s', g1_3s_arms_15)]:
        r = _collect_g1_3seed(FAIR / 'eval' / 'g1_ood_r7' / grp, arms, g1_3s_pairs, 'OUT-OF-TEMPLATE G1-OOD')
        if r:
            report['g1_ood_r7_3s'][grp.replace('-3s', '')] = r

    # 5. R7-1 Complete Sliding-Window Hybrid Controls (Post-hoc sink=0, StreamingLLM sink=4, Window-Adapted sw4096-ft)
    print('\n=== R7-1 SLIDING-WINDOW HYBRID CONTROLS (Post-hoc sink=0, StreamingLLM sink=4, Window-Adapted sw-ft) ===')
    sw_ctrl: dict[str, Any] = {}
    sw_specs = [
        # (key, eval_dir, arm, ref_v3_dir, ref_hyb_dir)
        ('G1_lr1.5e-4_hyb100B_sw4096', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-100B-sw4096', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-100B'),
        ('G1_lr1.5e-4_hyb100B_sw4096_sink4', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-100B-sw4096-sink4', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-100B'),
        ('G1_lr1.5e-4_hyb100B_sw4096_ft', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-100B-sw4096-ft', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-100B'),
        ('G1_lr1.5e-4_hyb2B_sw4096', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-2B-sw4096', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-2B'),
        ('G1_lr1.5e-4_hyb2B_sw4096_sink4', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-2B-sw4096-sink4', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr1.5e-4/kda-hybrid-2B'),
        ('G1_lr6e-4_hyb100B_sw4096', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-100B-sw4096', FAIR / 'eval/g1_extrap/B13-lr6e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-100B'),
        ('G1_lr6e-4_hyb100B_sw4096_sink4', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-100B-sw4096-sink4', FAIR / 'eval/g1_extrap/B13-lr6e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-100B'),
        ('G1_lr6e-4_hyb100B_sw4096_ft', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-100B-sw4096-ft', FAIR / 'eval/g1_extrap/B13-lr6e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-100B'),
        ('G1_lr6e-4_hyb2B_sw4096', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-2B-sw4096', FAIR / 'eval/g1_extrap/B13-lr6e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-2B'),
        ('G1_lr6e-4_hyb2B_sw4096_ft', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-2B-sw4096-ft', FAIR / 'eval/g1_extrap/B13-lr6e-4/steadyslot-kda', FAIR / 'eval/g1_extrap/B13-lr6e-4/kda-hybrid-2B'),
        ('G1blind_lr1.5e-4_hyb100B_sw4096_sink4', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/kda-hybrid-100B-sw4096-sink4', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/kda-hybrid-100B'),
        ('G1blind_lr1.5e-4_hyb100B_sw4096_ft', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/kda-hybrid-100B-sw4096-ft', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/kda-hybrid-100B'),
        ('G1blind_lr1.5e-4_hyb2B_sw4096_sink4', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/kda-hybrid-2B-sw4096-sink4', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/steadyslot-kda', FAIR / 'eval/g1_blind_r6/B13-lr1.5e-4/kda-hybrid-2B'),
        ('G1blind_lr6e-4_hyb100B_sw4096_sink4', FAIR / 'eval/g1_blind_r6/B13-lr6e-4/kda-hybrid-100B-sw4096-sink4', FAIR / 'eval/g1_blind_r6/B13-lr6e-4-3s/steadyslot-kda-s0', FAIR / 'eval/g1_blind_r6/B13-lr6e-4-3s/kda-hybrid-100B-s0'),
        ('G1blind_lr6e-4_hyb100B_sw4096_ft', FAIR / 'eval/g1_blind_r6/B13-lr6e-4/kda-hybrid-100B-sw4096-ft', FAIR / 'eval/g1_blind_r6/B13-lr6e-4-3s/steadyslot-kda-s0', FAIR / 'eval/g1_blind_r6/B13-lr6e-4-3s/kda-hybrid-100B-s0'),
        ('G1blind_lr6e-4_hyb2B_sw4096_ft', FAIR / 'eval/g1_blind_r6/B13-lr6e-4/kda-hybrid-2B-sw4096-ft', FAIR / 'eval/g1_blind_r6/B13-lr6e-4-3s/steadyslot-kda-s0', FAIR / 'eval/g1_blind_r6/B13-lr6e-4-3s/kda-hybrid-2B-s0'),
        ('G1ood_lr1.5e-4_hyb100B_sw4096_ft', FAIR / 'eval/g1_ood_r7/B13-lr1.5e-4/kda-hybrid-100B-sw4096-ft', FAIR / 'eval/g1_ood_r7/B13-lr1.5e-4-3s/steadyslot-kda-s0', FAIR / 'eval/g1_ood_r7/B13-lr1.5e-4-3s/kda-hybrid-100B-s0'),
        ('G1ood_lr6e-4_hyb100B_sw4096_ft', FAIR / 'eval/g1_ood_r7/B13-lr6e-4/kda-hybrid-100B-sw4096-ft', FAIR / 'eval/g1_ood_r7/B13-lr6e-4-3s/steadyslot-kda-s0', FAIR / 'eval/g1_ood_r7/B13-lr6e-4-3s/kda-hybrid-100B-s0'),
        ('G1ood_lr6e-4_hyb2B_sw4096_ft', FAIR / 'eval/g1_ood_r7/B13-lr6e-4/kda-hybrid-2B-sw4096-ft', FAIR / 'eval/g1_ood_r7/B13-lr6e-4-3s/steadyslot-kda-s0', FAIR / 'eval/g1_ood_r7/B13-lr6e-4-3s/kda-hybrid-2B-s0'),
    ]
    for key, edir, v3_ref, hyb_ref in sw_specs:
        sp = edir / 'summary.json'
        ap = edir / 'answers.jsonl'
        if not (sp.exists() and ap.exists()):
            continue
        s = json.loads(sp.read_text())
        cells_out = {}
        vs_v3, vs_hyb = {}, {}
        parts = []
        for gap in (8192, 16384, 32768):
            gk = f'{gap//1024}k'
            c = s['by_cell'].get(f'G1_0_G2_{gap}', {})
            deg = _answer_degradation_stats(ap, lambda r, g=gap: r['g2'] == g) or {}
            cells_out[gk] = {
                'joint_AB': c.get('joint_AB'),
                'valid_A_acc': c.get('valid_A_acc'),
                'valid_B_retain': c.get('valid_B_retain'),
                'valid_A_stale': c.get('valid_A_stale'),
                **deg,
            }
            if (v3_ref / 'answers.jsonl').exists():
                vs_v3[gk] = paired_boot_ci(v3_ref / 'answers.jsonl', ap, 'joint', filter_fn=lambda r, g=gap: r['g2'] == g)
            if (hyb_ref / 'answers.jsonl').exists():
                vs_hyb[gk] = paired_boot_ci(ap, hyb_ref / 'answers.jsonl', 'joint', filter_fn=lambda r, g=gap: r['g2'] == g)
            parts.append(f"{gk}={c.get('joint_AB', 0.0):5.2f}% (unk={deg.get('unknown_rate', 0.0):.0f}%, UN*={deg.get('un_prefix_rate', 0.0):.0f}%)")
        sw_ctrl[key] = {'by_gap': cells_out, 'v3_s0_minus_sw': vs_v3, 'sw_minus_unwindowed_hybrid': vs_hyb}
        print(f'  {key:40s}: ' + ' | '.join(parts))
    report['sw4096_controls'] = sw_ctrl

    # 6. R7-3 & R7-6 3-Seed --precision tf32 Control + True 3-Seed Same-Adapter B_ver Knockout
    print('\n=== R7-3 & R7-6 3-SEED TF32 PRECISION CONTROL + TRUE SAME-ADAPTER B_ver KNOCKOUT ===')
    tf32_rec: dict[str, Any] = {'std_G1_ge_512': {}, 'canonical_g2': {}, 'blind_g2': {}}
    dstd_tf = FAIR / 'eval/delayed/B13-deladapt-v2-tf32'
    dg2_tf = FAIR / 'eval/g2_delayed_long/B13-deladapt-v2-tf32'
    dg2b_tf = FAIR / 'eval/g2_blind_r6/B13-deladapt-v2-tf32'
    if dstd_tf.exists():
        tf32_rec['std_G1_ge_512'] = {
            'v4_vs_v3': {m: _twoway_3seed(dstd_tf, 'steadyslot-v4-kda', 'steadyslot-kda', lambda row: row['g1'] >= 512, m, s0_suffix=True) for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins')},
            'nobver_vs_v4_same_adapter': {m: _twoway_3seed(dstd_tf, 'steadyslot-v4-kda-nobver', 'steadyslot-v4-kda', lambda row: row['g1'] >= 512, m, s0_suffix=True) for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins')},
        }
        j1 = tf32_rec['std_G1_ge_512']['v4_vs_v3']['joint']
        j2 = tf32_rec['std_G1_ge_512']['nobver_vs_v4_same_adapter']['joint']
        if j1:
            print(f"  TF32 Std E1-Delayed v4 vs v3       : v4={j1['a_mean']}% {j1['a_seeds']} vs v3={j1['b_mean']}% {j1['b_seeds']} | Δ={j1['delta_pp']:+.2f} twCI={j1['twoway_ci95']} (p={j1['p_twoway']})")
        if j2:
            print(f"  TF32 Std E1-Delayed nobver vs v4   : nb={j2['a_mean']}% {j2['a_seeds']} vs v4={j2['b_mean']}% {j2['b_seeds']} | Δ={j2['delta_pp']:+.2f} twCI={j2['twoway_ci95']} (p={j2['p_twoway']})")
    for tag, ddir in [('canonical_g2', dg2_tf), ('blind_g2', dg2b_tf)]:
        if not ddir.exists():
            continue
        for g1 in (8192, 16384, 32768):
            gk = f'{g1//1024}k'
            tf32_rec[tag][gk] = {
                'v4_vs_v3': {m: _twoway_3seed(ddir, 'steadyslot-v4-kda', 'steadyslot-kda', lambda row, g=g1: row['g1'] == g, m, s0_suffix=True) for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins', 'dbl')},
                'nobver_vs_v4_same_adapter': {m: _twoway_3seed(ddir, 'steadyslot-v4-kda-nobver', 'steadyslot-v4-kda', lambda row, g=g1: row['g1'] == g, m, s0_suffix=True) for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins', 'dbl')},
            }
            j1 = tf32_rec[tag][gk]['v4_vs_v3']['joint']
            j2 = tf32_rec[tag][gk]['nobver_vs_v4_same_adapter']['joint']
            if j1:
                print(f"  TF32 {tag:12s} {gk:3s} v4 vs v3    : v4={j1['a_mean']}% {j1['a_seeds']} vs v3={j1['b_mean']}% {j1['b_seeds']} | Δ={j1['delta_pp']:+.2f} twCI={j1['twoway_ci95']} (p={j1['p_twoway']})")
            if j2:
                print(f"  TF32 {tag:12s} {gk:3s} nobver vs v4: nb={j2['a_mean']}% {j2['a_seeds']} vs v4={j2['b_mean']}% {j2['b_seeds']} | Δ={j2['delta_pp']:+.2f} twCI={j2['twoway_ci95']} (p={j2['p_twoway']})")
    report['b13_deladapt_tf32_3s'] = tf32_rec

    # 7. Retained bf16 seed-0 same-checkpoint paired G2 vs G2' + true same-adapter nobver
    print('\n=== R7-3 & R7-6 RETAINED BF16 SEED-0 SAME-CHECKPOINT PAIRED G2 vs G2\' + SAME-ADAPTER B_ver ===')
    bf16_pair: dict[str, Any] = {'canonical_g2': {}, 'blind_g2': {}}
    for tag, ddir in [
        ('canonical_g2', FAIR / 'eval/g2_delayed_long/B13-deladapt-v2-bf16-paired'),
        ('blind_g2', FAIR / 'eval/g2_blind_r6/B13-deladapt-v2-bf16-paired'),
    ]:
        if not ddir.exists():
            continue
        arms_d = {}
        for arm in ('steadyslot-kda-s0', 'steadyslot-v4-kda-s0', 'steadyslot-v4-kda-nobver-s0'):
            sp = ddir / arm / 'summary.json'
            if sp.exists():
                arms_d[arm] = json.loads(sp.read_text())['by_cell']
        pairs_d = {}
        for cname, ca, cb in [
            ('v4_vs_v3', 'steadyslot-v4-kda-s0', 'steadyslot-kda-s0'),
            ('nobver_vs_v4_same_adapter', 'steadyslot-v4-kda-nobver-s0', 'steadyslot-v4-kda-s0'),
        ]:
            pa, pb = ddir / ca / 'answers.jsonl', ddir / cb / 'answers.jsonl'
            if pa.exists() and pb.exists():
                pairs_d[cname] = {
                    f'{g1//1024}k': {m: paired_boot_ci(pa, pb, m, filter_fn=lambda r, g=g1: r['g1'] == g) for m in ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins', 'dbl')}
                    for g1 in (8192, 16384, 32768)
                }
                pstr = ' | '.join(f"{k}: J {v['joint']['delta_pp']:+.2f} {v['joint']['ci95']} (p={v['joint']['p']})" for k, v in pairs_d[cname].items() if v['joint'])
                print(f'  BF16-paired {tag:12s} {cname:26s}: {pstr}')
        bf16_pair[tag] = {'arms': arms_d, 'pairs': pairs_d}
    report['b13_deladapt_bf16_paired'] = bf16_pair

    # 8. Spotlight Wave 2: 3-Seed B13 deladapt-v2 for Align-LC & Align-4k (Std E1-Delayed, Canonical G2, Blind G2')
    print('\n=== SPOTLIGHT 3-SEED B13 DELADAPT-V2 (Align-LC & Align-4k vs Old v3 & v4) ===')
    sp_del: dict[str, Any] = {'std_G1_ge_512': {'arms': {}, 'pairs': {}}, 'canonical_g2': {'arms': {}, 'pairs': {}}, 'blind_g2': {'arms': {}, 'pairs': {}}}
    dstd_sp = FAIR / 'eval/delayed/B13-deladapt-v2'
    dg2_sp = FAIR / 'eval/g2_delayed_long/B13-deladapt-v2'
    dg2b_sp = FAIR / 'eval/g2_blind_r6/B13-deladapt-v2'
    for arm in ('steadyslot-v3-align-lc', 'steadyslot-v3-align'):
        p_std = [dstd_sp / f'{arm}-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
        st = _arm_3seed_stats(p_std, lambda r: r['g1'] >= 512, ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins'))
        if st:
            sp_del['std_G1_ge_512']['arms'][arm] = st
            j = st['joint']
            print(f"  Std E1-Delayed {arm:24s}: J={j['mean']:5.2f}±{j['sd']:4.1f}% {j['seeds']} | A={st['A']['mean']:5.1f}% | B={st['B']['mean']:5.1f}% | Rej={st['rej']['mean']:5.1f}%")
        for tag, ddir in [('canonical_g2', dg2_sp), ('blind_g2', dg2b_sp)]:
            p_g = [ddir / f'{arm}-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
            if not all(p.exists() for p in p_g):
                continue
            sp_del[tag]['arms'][arm] = {}
            parts = []
            for g1 in (8192, 16384, 32768):
                gk = f'{g1//1024}k'
                st_g = _arm_3seed_stats(p_g, lambda r, g=g1: r['g1'] == g, ('joint', 'A', 'stale', 'B', 'rej', 'fovr', 'ins', 'dbl'))
                if st_g:
                    sp_del[tag]['arms'][arm][gk] = st_g
                    parts.append(f"{gk}={st_g['joint']['mean']:5.2f}±{st_g['joint']['sd']:4.1f}% {st_g['joint']['seeds']}")
            print(f"  {tag:14s} {arm:24s}: " + ' | '.join(parts))

    # Pairwise two-way tests: Align-LC vs Align-4k, Old v3 (bf16), Old v4 (bf16)
    p_lc_std = [dstd_sp / f'steadyslot-v3-align-lc-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
    p_a4_std = [dstd_sp / f'steadyslot-v3-align-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
    p_v3_std = [dstd / 'steadyslot-kda' / 'answers.jsonl', dstd / 'steadyslot-kda-s1' / 'answers.jsonl', dstd / 'steadyslot-kda-s2' / 'answers.jsonl']
    p_v4_std = [dstd / 'steadyslot-v4-kda' / 'answers.jsonl', dstd / 'steadyslot-v4-kda-s1' / 'answers.jsonl', dstd / 'steadyslot-v4-kda-s2' / 'answers.jsonl']
    for pname, pa, pb in [
        ('align_lc_vs_align4k', p_lc_std, p_a4_std),
        ('align_lc_vs_v3_old', p_lc_std, p_v3_std),
        ('align_lc_vs_v4_old', p_lc_std, p_v4_std),
    ]:
        r = _twoway_paths(pa, pb, lambda r: r['g1'] >= 512, 'joint')
        if r:
            sp_del['std_G1_ge_512']['pairs'][pname] = r
            print(f"  Δ Std {pname:22s}: {r['delta_pp']:+.2f} twCI={r['twoway_ci95']} (p={r['p_twoway']})")

    p_lc_g2 = [dg2_sp / f'steadyslot-v3-align-lc-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
    p_a4_g2 = [dg2_sp / f'steadyslot-v3-align-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
    p_lc_g2b = [dg2b_sp / f'steadyslot-v3-align-lc-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
    p_a4_g2b = [dg2b_sp / f'steadyslot-v3-align-s{s}' / 'answers.jsonl' for s in (0, 1, 2)]
    p_v3_g2b = [dlng_b / 'steadyslot-kda' / 'answers.jsonl', dlng_b / 'steadyslot-kda-s1' / 'answers.jsonl', dlng_b / 'steadyslot-kda-s2' / 'answers.jsonl']
    p_v4_g2b = [dlng_b / 'steadyslot-v4-kda' / 'answers.jsonl', dlng_b / 'steadyslot-v4-kda-s1' / 'answers.jsonl', dlng_b / 'steadyslot-v4-kda-s2' / 'answers.jsonl']
    for tag, pair_specs in [
        ('canonical_g2', [('align_lc_vs_align4k', p_lc_g2, p_a4_g2)]),
        ('blind_g2', [('align_lc_vs_align4k', p_lc_g2b, p_a4_g2b), ('align_lc_vs_v3_old', p_lc_g2b, p_v3_g2b), ('align_lc_vs_v4_old', p_lc_g2b, p_v4_g2b)]),
    ]:
        for pname, pa, pb in pair_specs:
            prec = {}
            for g1 in (8192, 16384, 32768):
                gk = f'{g1//1024}k'
                r = _twoway_paths(pa, pb, lambda row, g=g1: row['g1'] == g, 'joint')
                if r:
                    prec[gk] = r
            if prec:
                sp_del[tag]['pairs'][pname] = prec
                pstr = ' | '.join(f"{k}: {v['delta_pp']:+.2f} {v['twoway_ci95']} (p={v['p_twoway']})" for k, v in prec.items())
                print(f"  Δ {tag:12s} {pname:20s}: {pstr}")
    report['b13_spotlight_deladapt_3s'] = sp_del

    out = FAIR / 'eval' / 'stage1_g1_g2_pareto.json'
    out.write_text(json.dumps(report, indent=2))
    print(f'\nSaved complete R7 base_id + two-way Stage-1/Blind/OOD readout to {out}')


if __name__ == '__main__':
    main()
