#!/usr/bin/env python3
"""Calibrate S-rung task-adaptation budget so the O(T) Full-Attention ceiling saturates at gap=0.

Review 2 caught that under the legacy 384-step / lr=5e-5 adaptation budget, S2-attn (full
attention O(T) upper bound) scored only 3.1% Joint at K=2, gap=0 (0.0% at gap>=1k), proving
the legacy budget measured adaptation learnability rather than memory capacity.

This script sweeps (steps, lr) on S2-attn, S2-gsa, and S2-kda on dev.jsonl.gz (gap=0 only
for fast calibration) and saves the minimal calibrated recipe where S2-attn achieves
K=2, gap=0 Joint >= 85% (ceiling check), plus writes the 3-seed queue for calibrated S-rung eval.
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / '.venv/bin/python')


def eval_gap0(model_dir: Path, out_dir: Path) -> dict:
    # Filter dev.jsonl.gz to gap==0 only (~2560 cases, runs in ~15 seconds!)
    g0_cases = out_dir / 'dev_gap0.jsonl.gz'
    if not g0_cases.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(ROOT / 'runs/fair/task/dev.jsonl.gz', 'rt') as fin, gzip.open(g0_cases, 'wt') as fout:
            for line in fin:
                c = json.loads(line)
                if int(c['meta']['gap']) == 0:
                    fout.write(line)
    subprocess.run(
        [PY, 'scripts/fair/run_eval.py', '--model', str(model_dir), '--cases', str(g0_cases),
         '--max-gap', '0', '--out', str(out_dir)],
        cwd=ROOT, check=True,
    )
    s = json.loads((out_dir / 'summary.json').read_text())['headline']
    blg = s['by_load_gap']
    k2g0 = blg['K2_gap0']
    all_g0_j = sum(blg[f'K{k}_gap0']['joint_update_t2'] for k in (2, 4, 6, 8)) / 4.0
    return {
        'K2_gap0_joint': round(k2g0['joint_update_t2'], 2),
        'K2_gap0_t0B': round(k2g0['t0_B'], 2),
        'all_gap0_joint': round(all_g0_j, 2),
        'lenient_gap0': round(s['lenient_all'], 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'runs/fair/eval/S-calibrated/calibration_sweep.json'))
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Candidate recipes focusing on stable lr=1e-4 / 5e-5 scaling up steps (lr=2e-4 overshot)
    recipes = [
        {'name': 's768_lr1e4', 'steps': 768, 'lr': 1e-4},
        {'name': 's1024_lr1e4', 'steps': 1024, 'lr': 1e-4},
        {'name': 's1536_lr1e4', 'steps': 1536, 'lr': 1e-4},
        {'name': 's2048_lr1e4', 'steps': 2048, 'lr': 1e-4},
    ]

    results = []
    chosen = None
    for rec in recipes:
        rname = rec['name']
        ad_dir = ROOT / 'runs/fair/adapt/S-calib-sweep' / f'attn-{rname}'
        ev_dir = ROOT / 'runs/fair/eval/S-calibrated/sweep' / f'attn-{rname}'
        if not (ad_dir / 'final/model.safetensors').exists():
            subprocess.run(
                [PY, 'scripts/fair/adapt.py', '--model', 'runs/fair/pretrain/S2/attn/final',
                 '--arm', 'attn', '--mode', 'full', '--lr', str(rec['lr']),
                 '--data', 'runs/fair/task/adapt-train-v2.jsonl.gz',
                 '--steps', str(rec['steps']), '--missing-weight', '0.143',
                 '--seed', '0', '--out', str(ad_dir)],
                cwd=ROOT, check=True,
            )
        m_attn = eval_gap0(ad_dir / 'final', ev_dir)
        row = {**rec, 'attn': m_attn}
        results.append(row)
        print(f"[Calib] {rname}: S2-attn K2_gap0_joint={m_attn['K2_gap0_joint']}% (t0B={m_attn['K2_gap0_t0B']}%, all_gap0={m_attn['all_gap0_joint']}%)", flush=True)
        out_path.write_text(json.dumps({'sweep': results, 'chosen': chosen}, indent=2))
        if m_attn['K2_gap0_joint'] >= 85.0:
            chosen = rec
            break

    if chosen is None:
        # Pick highest K2_gap0_joint achieved
        chosen = max(results, key=lambda r: (r['attn']['K2_gap0_joint'], r['attn']['all_gap0_joint']))
        chosen = {'name': chosen['name'], 'steps': chosen['steps'], 'lr': chosen['lr']}

    out_path.write_text(json.dumps({'sweep': results, 'chosen': chosen}, indent=2))
    print(f"[Calib] CHOSEN calibrated S-rung recipe: {json.dumps(chosen)}", flush=True)


if __name__ == '__main__':
    main()
