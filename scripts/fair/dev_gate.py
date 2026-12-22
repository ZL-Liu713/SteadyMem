#!/usr/bin/env python3
"""The pre-registered gate between P4's dev evaluation and the one-shot T* evaluation.

The user authorised proceeding to T* automatically when dev shows no obvious anomaly. The
checks below are therefore fixed in advance, and they detect *brokenness*, not weak results:
a genuine null result (a mechanism that simply does not help) must pass the gate, because
blocking it would hide the answer rather than protect it.

Checks
  C1  every expected dev summary exists and parses
  C2  every run answered the expected number of cases
  C3  no run is degenerate: lenient_all > 0 and eos_rate >= 50
  C4  the control arm learned the task at all: kda's gap>=1024 Joint > 0
  C5  no run has every headline metric exactly 0

Selection (also fixed in advance)
  per arm, the adaptation mode whose mean primary metric over the three seeds is higher;
  the primary metric is the in-context gap >= 1024 update_t2 Joint, as pre-registered.

Exit code 0 means proceed to the freeze record and T*; 1 means stop and report.

    python scripts/fair/dev_gate.py --rung M --out runs/fair/dev_gate.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ['kda', 'sw-kda', 'swmt-kda', 'kda-hybrid', 'gdp', 'mom']
GATEKL = {'kda', 'sw-kda', 'swmt-kda', 'kda-hybrid', 'gdp'}
SEEDS = (0, 1, 2)
PRIMARY_GAPS = (1024, 2048, 3072)            # strictly in-context gaps >= 1024 (< 4096); 8192 is extrapolation only


def primary(summary):
    """Mean update_t2 Joint over the dev gaps at or beyond 1024, across loads."""
    vals = []
    for key, cell in summary.get('headline', {}).get('by_load_gap', {}).items():
        gap = int(key.split('_gap')[1])
        if gap in PRIMARY_GAPS and cell.get('joint_update_t2') is not None:
            vals.append(cell['joint_update_t2'])
    return round(statistics.mean(vals), 3) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rung', default='M')
    ap.add_argument('--eval-dir', default=str(ROOT / 'runs/fair/eval'))
    ap.add_argument('--out', default=str(ROOT / 'runs/fair/dev_gate.json'))
    a = ap.parse_args()

    failures, runs = [], {}
    for arm in ARMS:
        for mode in ('full', 'gatekl'):
            if mode == 'gatekl' and arm not in GATEKL:
                continue
            for s in SEEDS:
                tag = f'{a.rung}/{arm}-{mode}-s{s}'
                p = Path(a.eval_dir) / tag / 'dev' / 'summary.json'
                if not p.exists():
                    failures.append(f'C1 missing {p}')
                    continue
                try:
                    d = json.loads(p.read_text())
                except Exception as e:
                    failures.append(f'C1 unparseable {p}: {e}')
                    continue
                h = d.get('headline', {})
                n, lenient, eos = h.get('n'), h.get('lenient_all'), h.get('eos_rate')
                if n != 15360:
                    failures.append(f'C2 {tag}: n={n}, expected 15360')
                if not lenient or lenient <= 0:
                    failures.append(f'C3 {tag}: lenient_all={lenient}')
                if eos is not None and eos < 50:
                    failures.append(f'C3 {tag}: low eos_rate={eos}')
                cells = h.get('by_load_gap', {})
                if cells and all(not v or v == 0 for c in cells.values() for v in c.values() if isinstance(v, (int, float))):
                    failures.append(f'C5 {tag}: every headline metric is 0')
                runs[tag] = {'primary': primary(d), 'lenient_all': lenient, 'eos_rate': eos, 'n': n}

    by_arm_mode = {}
    for tag, r in runs.items():
        arm_mode = tag.split('/')[1].rsplit('-s', 1)[0]
        by_arm_mode.setdefault(arm_mode, []).append(r['primary'])
    means = {k: (round(statistics.mean([v for v in vs if v is not None]), 3)
                 if [v for v in vs if v is not None] else None)
             for k, vs in by_arm_mode.items()}

    if means.get('kda-gatekl') is None and means.get('kda-full') is None:
        failures.append('C4 no kda dev result at all')
    else:
        best_kda = max(v for k, v in means.items() if k.startswith('kda-') and not k.startswith('kda-hybrid') and v is not None)
        if best_kda <= 0:
            failures.append(f'C4 control kda gap>=1024 Joint is {best_kda}: the task was not learned')

    selected = {}
    for arm in ARMS:
        cands = {m: means.get(f'{arm}-{m}') for m in ('full', 'gatekl') if f'{arm}-{m}' in means}
        cands = {m: v for m, v in cands.items() if v is not None}
        if cands:
            selected[arm] = max(cands, key=cands.get)

    report = {'passed': not failures, 'failures': failures, 'runs': runs,
              'mean_primary_by_arm_mode': means, 'selected_mode': selected,
              'primary_metric': 'mean update_t2 Joint over dev gaps >= 1024',
              'tstar_plan': [f'{a.rung}/{arm}-{mode}-s{s}' for arm, mode in selected.items() for s in SEEDS]}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ('passed', 'failures', 'mean_primary_by_arm_mode', 'selected_mode')}, indent=1))
    print(f'T* plan: {len(report["tstar_plan"])} evaluations')
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
