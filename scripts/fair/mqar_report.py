#!/usr/bin/env python3
"""P1 table: best accuracy per (arm, task, d) over the shared lr grid, and the paired
difference of each mechanism against its KDA base."""
import argparse, collections, glob, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ['attn', 'gla', 'deltanet', 'gdn', 'gdp', 'rwkv7', 'mom', 'kda', 'ckda', 'kda-hybrid', 'sw-kda', 'mt-kda', 'swmt-kda']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default=str(ROOT / 'runs/fair/mqar')); ap.add_argument('--out')
    a = ap.parse_args()
    best = collections.defaultdict(lambda: (-1.0, None))
    seen = collections.Counter()
    for f in glob.glob(a.dir + '/*/*.json'):
        d = json.load(open(f))
        k = (d['task'], d['d'], d['arm'])
        seen[k] += 1
        if d['best_acc'] > best[k][0]:
            best[k] = (d['best_acc'], d['lr'])
    tasks = sorted({k[0] for k in best}); ds = sorted({k[1] for k in best})
    lines = ['### P1 MQAR screen: best accuracy % over the shared lr grid {5e-4, 1e-3, 2e-3}\n',
             '| arm | ' + ' | '.join(f'{t} d{d}' for t in tasks for d in ds) + ' |',
             '|---|' + '---|' * (len(tasks) * len(ds))]
    for arm in ORDER:
        cells = []
        for t in tasks:
            for d in ds:
                v, lr = best.get((t, d, arm), (-1, None))
                cells.append('—' if v < 0 else f'{100*v:.1f} ({lr:g})')
        if any(c != '—' for c in cells):
            lines.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    lines.append('\n配对差（百分点，对各自基座）\n')
    lines.append('| 对比 | ' + ' | '.join(f'{t} d{d}' for t in tasks for d in ds) + ' |')
    lines.append('|---|' + '---|' * (len(tasks) * len(ds)))
    for arm, base in (('sw-kda', 'kda'), ('mt-kda', 'kda'), ('swmt-kda', 'kda'), ('gdp', 'gdn'), ('mom', 'gdn'), ('ckda', 'kda')):
        cells = []
        for t in tasks:
            for d in ds:
                v, _ = best.get((t, d, arm), (-1, None)); b, _ = best.get((t, d, base), (-1, None))
                cells.append('—' if v < 0 or b < 0 else f'{100*(v-b):+.1f}')
        if any(c != '—' for c in cells):
            lines.append(f'| {arm} − {base} | ' + ' | '.join(cells) + ' |')
    lines.append(f'\ncells: {sum(seen.values())} runs over {len(seen)} (task, d, arm) combinations')
    text = '\n'.join(lines)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
