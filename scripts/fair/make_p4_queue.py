#!/usr/bin/env python3
"""Write the P4 queues: task adaptation (3 seeds x 2 modes) + E1 evaluation for each arm.

    python scripts/fair/make_p4_queue.py --rung S --arms kda sw-kda ... --gpus 4
Writes runs/fair/queue/p4-<rung>-<gpu>.txt. Dev evaluation for every adapted model;
T* only for the names passed to --tstar (run once, after everything is frozen).
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATEKL = {'kda', 'ckda', 'kda-hybrid', 'sw-kda', 'mt-kda', 'swmt-kda', 'gdn', 'gdp'}
LRS = {'full': 3e-6, 'gatekl': 3e-4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rung', required=True); ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--gpus', type=int, default=4)
    ap.add_argument('--tstar', nargs='*', default=[]); ap.add_argument('--dir', default=str(ROOT / 'runs/fair/queue'))
    a = ap.parse_args()
    jobs = []
    for arm in a.arms:
        for mode in ('full', 'gatekl'):
            if mode == 'gatekl' and arm not in GATEKL:
                continue
            for s in range(a.seeds):
                tag = f'{a.rung}/{arm}-{mode}-s{s}'
                pre = f'runs/fair/pretrain/{a.rung}/{arm}/final'
                ad = f'runs/fair/adapt/{tag}'
                cmds = [f'.venv/bin/python scripts/fair/adapt.py --model {pre} --arm {arm} --mode {mode} '
                        f'--lr {LRS[mode]:g} --seed {s} --out {ad} > {ad}.log 2>&1',
                        f'.venv/bin/python scripts/fair/run_eval.py --model {ad}/final --cases runs/fair/task/dev.jsonl.gz '
                        f'--out runs/fair/eval/{tag}/dev > runs/fair/eval/{tag}-dev.log 2>&1']
                if f'{arm}-{mode}' in a.tstar:
                    cmds.append(f'.venv/bin/python scripts/fair/run_eval.py --model {ad}/final --cases runs/fair/task/Tstar.jsonl.gz '
                                f'--out runs/fair/eval/{tag}/Tstar > runs/fair/eval/{tag}-Tstar.log 2>&1')
                jobs.append(' && '.join(f'mkdir -p $(dirname {ad}) runs/fair/eval/{a.rung}' for _ in [0]) + ' && ' + ' ; '.join(cmds))
    out = Path(a.dir)
    for g in range(a.gpus):
        f = out / f'p4-{a.rung}-{g}.txt'
        mine = [j for i, j in enumerate(jobs) if i % a.gpus == g]
        f.write_text('\n'.join(mine) + '\n')
        print(f, len(mine))


if __name__ == '__main__':
    main()
