#!/usr/bin/env python3
"""Aggregate Stage-1 Decision Probes (G1 8k/16k/32k Crossover + G2 6D Retention-Revision Pareto).

Reads canonical summary.json / answers.jsonl files from runs/fair/eval/ and produces:
  - runs/fair/eval/stage1_g1_g2_pareto.json (with paired world-cluster bootstrap 95% CIs)
  - Clean terminal tables answering Gate 1 (16k/32k crossover) & Gate 2 (Memory Inertia / 6D Pareto).
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / 'runs' / 'fair'


def load_world_metrics(ans_path: Path, filter_fn=None) -> dict[str, dict[str, float]]:
    by_w = collections.defaultdict(dict)
    with ans_path.open('r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if filter_fn and not filter_fn(r):
                continue
            by_w[r['world_id']][r['coordinate']] = r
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
    return out


def paired_boot_ci(a_path: Path, b_path: Path, metric: str, filter_fn=None, B: int = 10000, seed: int = 20261218) -> dict[str, Any] | None:
    if not (a_path.exists() and b_path.exists()):
        return None
    da = load_world_metrics(a_path, filter_fn)
    db = load_world_metrics(b_path, filter_fn)
    keys = sorted(w for w in (set(da) & set(db)) if metric in da[w] and metric in db[w])
    if not keys:
        return None
    diff = np.array([da[w][metric] - db[w][metric] for w in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(B, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    delta = float(diff.mean())
    p = float(2.0 * min((means <= 0).mean(), (means >= 0).mean()))
    return {
        'delta_pp': round(delta, 2),
        'ci95': [round(float(lo), 2), round(float(hi), 2)],
        'p': round(max(p, 1.0 / B), 4),
        'n_worlds': len(keys),
    }


def main() -> None:
    report: dict[str, Any] = {'g1_extrap': {}, 'g2_delayed_std': {}, 'g2_delayed_long': {}}

    # 1. G1 Length-Scaling Crossover (8k / 16k / 32k)
    print('=== GATE 1: 8k -> 16k -> 32k LENGTH-SCALING CROSSOVER ===')
    for group, arms in [
        ('B13-lr1.5e-4', ['steadyslot-v4-kda', 'steadyslot-kda', 'kda-hybrid-2B', 'kda-sigmoid-2B']),
        ('B13-lr6e-4', ['steadyslot-v4-kda', 'steadyslot-kda', 'kda-hybrid-2B', 'kda-sigmoid-2B']),
        ('M-fullft', ['steadyslot-rwkv7-s0', 'rwkv7-s0', 'steadyslot-kda-s0', 'kda-s0', 'kda-hybrid-s0']),
    ]:
        gdir = FAIR / 'eval' / 'g1_extrap' / group
        if not gdir.exists():
            continue
        print(f'\n[{group}]')
        grec = {'arms': {}, 'pairs': {}}
        for arm in arms:
            sp = gdir / arm / 'summary.json'
            if not sp.exists():
                continue
            s = json.loads(sp.read_text())
            grec['arms'][arm] = s['by_cell']
            row_s = []
            for gap in (8192, 16384, 32768):
                c = s['by_cell'].get(f'G1_0_G2_{gap}')
                if c:
                    row_s.append(f'{gap//1024}k={c["joint_AB"]:5.2f}% (A={c["valid_A_acc"]:4.1f}/B={c["valid_B_retain"]:4.1f}/St={c["valid_A_stale"]:4.1f})')
            print(f'  {arm:22s}: ' + ' | '.join(row_s))
        if group.startswith('B13'):
            for cand in ('steadyslot-kda', 'steadyslot-v4-kda'):
                if not (gdir / cand / 'answers.jsonl').exists():
                    continue
                bases = ('kda-hybrid-2B', 'kda-sigmoid-2B') + (('steadyslot-kda',) if cand == 'steadyslot-v4-kda' else ())
                for base in bases:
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
                        pstr = ' | '.join(f'{k}: {v["delta_pp"]:+.2f} [{v["ci95"][0]:+.1f},{v["ci95"][1]:+.1f}] (p={v["p"]})' for k, v in prec.items())
                        print(f'  Δ {cand:17s} vs {base:14s}: {pstr}')
        report['g1_extrap'][group] = grec

    # 2. G2 Standard E1-Delayed (G1=0..4k) on 1.36B deladapt-v2
    print('\n=== GATE 2A: 1.36B deladapt-v2 ON STANDARD E1-DELAYED (G1 >= 512, 480W) ===')
    dstd = FAIR / 'eval' / 'delayed' / 'B13-deladapt-v2-lr6e-4'
    if dstd.exists():
        arms_rec, pairs_rec = {}, {}
        for arm in ('steadyslot-v4-kda', 'steadyslot-v4-kda-gateft', 'steadyslot-kda', 'steadyslot-v3-kda-gateft', 'kda-hybrid-2B', 'kda-sigmoid-2B'):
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
            print(f'  {arm:24s}: Joint={o["joint_AB"]:5.2f}% | A={o["valid_A_acc"]:5.1f}% | Stale={o["valid_A_stale"]:5.1f}% | B={o["valid_B_retain"]:5.1f}% | Rej={o["ignored_A_reject"]:5.1f}% | Ins={o["insert_A_acc"]:5.1f}% | K2->K8: {k2:.1f}->{k8:.1f}%')
        for cand in ('steadyslot-kda', 'steadyslot-v4-kda', 'steadyslot-v4-kda-gateft'):
            if not (dstd / cand / 'answers.jsonl').exists():
                continue
            bases = ('kda-hybrid-2B', 'kda-sigmoid-2B') + (('steadyslot-kda',) if cand != 'steadyslot-kda' else ()) + (('steadyslot-v3-kda-gateft',) if cand == 'steadyslot-v4-kda-gateft' else ())
            for base in bases:
                if not (dstd / base / 'answers.jsonl').exists():
                    continue
                prec = {}
                for m in ('joint', 'A', 'stale', 'B', 'rej', 'ins'):
                    ci = paired_boot_ci(dstd / cand / 'answers.jsonl', dstd / base / 'answers.jsonl', m, filter_fn=lambda r: r['g1'] >= 512)
                    if ci:
                        prec[m] = ci
                if prec:
                    pairs_rec[f'{cand}_vs_{base}'] = prec
                    print(f'  Δ {cand:24s} vs {base:24s}: Joint {prec["joint"]["delta_pp"]:+.2f} {prec["joint"]["ci95"]} | A {prec["A"]["delta_pp"]:+.2f} | Stale {prec["stale"]["delta_pp"]:+.2f} | B {prec["B"]["delta_pp"]:+.2f}')
        report['g2_delayed_std'] = {'arms': arms_rec, 'pairs': pairs_rec}

    # 3. G2 Long-Range 6D Delayed Revision (G1 = 8k / 16k / 32k, G2 = 1024, incl. Double Update!)
    print('\n=== GATE 2B: 1.36B deladapt-v2 ON LONG-RANGE 6D DELAYED REVISION (G1 = 8k / 16k / 32k) ===')
    dlng = FAIR / 'eval' / 'g2_delayed_long' / 'B13-deladapt-v2-lr6e-4'
    if dlng.exists():
        arms_rec, pairs_rec = {}, {}
        for arm in ('steadyslot-v4-kda', 'steadyslot-v4-kda-gateft', 'steadyslot-kda', 'steadyslot-v3-kda-gateft', 'kda-hybrid-2B', 'kda-sigmoid-2B'):
            sp = dlng / arm / 'summary.json'
            if not sp.exists():
                continue
            s = json.loads(sp.read_text())
            arms_rec[arm] = s
            print(f'  [{arm}]')
            for g1 in (8192, 16384, 32768):
                c = s['by_cell'].get(f'G1_{g1}_G2_1024')
                if c:
                    print(f'    G1={g1//1024:2d}k: Joint={c["joint_AB"]:5.2f}% | A={c["valid_A_acc"]:5.1f}% | Stale={c["valid_A_stale"]:5.1f}% | B={c["valid_B_retain"]:5.1f}% | Rej={c["ignored_A_reject"]:5.1f}% | Ins={c["insert_A_acc"]:5.1f}% | DblUpd={c["double_update_A_acc"]:5.1f}% (v1={c["double_update_stale_v1"]:4.1f}/v0={c["double_update_stale_v0"]:4.1f})')
        for cand in ('steadyslot-kda', 'steadyslot-v4-kda', 'steadyslot-v4-kda-gateft'):
            if not (dlng / cand / 'answers.jsonl').exists():
                continue
            bases = ('kda-hybrid-2B', 'kda-sigmoid-2B') + (('steadyslot-kda',) if cand != 'steadyslot-kda' else ()) + (('steadyslot-v3-kda-gateft',) if cand == 'steadyslot-v4-kda-gateft' else ())
            for base in bases:
                if not (dlng / base / 'answers.jsonl').exists():
                    continue
                prec = {}
                for g1 in (8192, 16384, 32768):
                    prec[f'{g1//1024}k'] = {
                        m: paired_boot_ci(dlng / cand / 'answers.jsonl', dlng / base / 'answers.jsonl', m, filter_fn=lambda r, g=g1: r['g1'] == g)
                        for m in ('joint', 'A', 'stale', 'B', 'dbl')
                    }
                pairs_rec[f'{cand}_vs_{base}'] = prec
                pstr = ' | '.join(f'{k}: Joint {v["joint"]["delta_pp"]:+.2f} {v["joint"]["ci95"]} (B {v["B"]["delta_pp"]:+.1f}, A {v["A"]["delta_pp"]:+.1f}, St {v["stale"]["delta_pp"]:+.1f})' for k, v in prec.items() if v['joint'])
                print(f'  Δ {cand:24s} vs {base:24s}: {pstr}')
        report['g2_delayed_long'] = {'arms': arms_rec, 'pairs': pairs_rec}

    out = FAIR / 'eval' / 'stage1_g1_g2_pareto.json'
    out.write_text(json.dumps(report, indent=2))
    print(f'\nSaved Stage-1 decision readout to {out}')


if __name__ == '__main__':
    main()
