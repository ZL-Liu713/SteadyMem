#!/usr/bin/env python3
"""Summarize multi-seed P1 adaptation results with exact F vs V verbalization breakdown."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import numpy as np

IN_CTX_GAPS = {1024, 2048, 3072}


def parse_answers(path: Path) -> dict:
    by_expr = collections.defaultdict(lambda: [0, 0])
    pairs_in = collections.defaultdict(dict)
    pairs_ext = collections.defaultdict(dict)
    k8_t0b = []
    xt = []
    miss = []
    all_ok = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            ok = bool(r['lenient'])
            all_ok.append(ok)
            expr = r.get('expression', '?')
            by_expr[expr][0] += int(ok)
            by_expr[expr][1] += 1
            coord = r['coordinate']
            gap = int(r['gap'])
            load = int(r['load'])
            if coord == 'missing_A':
                miss.append(ok)
            else:
                xt.append(bool(r['crosstalk']))
            if coord == 't0_B' and load == 8 and gap <= 3072:
                k8_t0b.append(ok)
            if coord in ('update_t2_A', 'update_t2_B'):
                key = (expr, r['world_id'], load, gap)
                if gap in IN_CTX_GAPS:
                    pairs_in[key][coord] = ok
                elif gap >= 4096:
                    pairs_ext[key][coord] = ok

    def jrate(d, expr_filter=None):
        vals = [
            float(v['update_t2_A'] and v['update_t2_B'])
            for k, v in d.items()
            if len(v) == 2 and (expr_filter is None or k[0] == expr_filter)
        ]
        return 100.0 * float(np.mean(vals)) if vals else None

    lf = 100.0 * by_expr['F'][0] / max(1, by_expr['F'][1])
    lv = 100.0 * by_expr['V'][0] / max(1, by_expr['V'][1])
    return {
        'joint_1k': jrate(pairs_in),
        'joint_1k_F': jrate(pairs_in, 'F'),
        'joint_1k_V': jrate(pairs_in, 'V'),
        'extrap_8k': jrate(pairs_ext),
        'lenient_all': 100.0 * float(np.mean(all_ok)),
        'len_F': lf,
        'len_V': lv,
        'vf_gap': lv - lf,
        'k8_t0b': 100.0 * float(np.mean(k8_t0b)) if k8_t0b else None,
        'crosstalk': 100.0 * float(np.mean(xt)) if xt else None,
        'missing': 100.0 * float(np.mean(miss)) if miss else None,
    }


def agg_seeds(recs: list[dict]) -> dict:
    out = {'n_seeds': len(recs)}
    for k in recs[0].keys():
        vals = [r[k] for r in recs if r[k] is not None]
        if vals:
            out[k] = {
                'mean': round(float(np.mean(vals)), 2),
                'sd': round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2),
                'by_seed': [round(float(v), 2) for v in vals],
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--recipes', nargs='*', default=[''])
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    base = Path(a.dir)
    summary = {}
    for rec in a.recipes:
        for arm in a.arms:
            prefix = f'{rec}-{arm}' if rec else arm
            seed_recs = []
            for s in a.seeds:
                p = base / f'{prefix}-s{s}' / 'answers.jsonl'
                if p.exists():
                    seed_recs.append(parse_answers(p))
            if seed_recs:
                summary[prefix] = agg_seeds(seed_recs)
                ag = summary[prefix]
                j = ag['joint_1k']
                jv = ag['joint_1k_V']
                lv = ag['len_V']
                vg = ag['vf_gap']
                ext = ag.get('extrap_8k')
                ext_s = f"  8k={ext['mean']:5.2f}±{ext['sd']:.2f}" if ext else ""
                print(
                    f"{prefix:28s} (n={ag['n_seeds']})  "
                    f"J>=1k={j['mean']:5.2f}±{j['sd']:.2f}  "
                    f"JV={jv['mean']:5.2f}±{jv['sd']:.2f}  "
                    f"LenV={lv['mean']:5.2f}±{lv['sd']:.2f}  "
                    f"V-F={vg['mean']:+5.2f}{ext_s}"
                )

    Path(a.out).write_text(json.dumps(summary, indent=2))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
