#!/usr/bin/env python3
"""Write the freeze record that must exist before T* is evaluated.

The plan requires the freeze record (git commit + checkpoint SHA256) to be committed BEFORE
the single T* evaluation, so that no checkpoint, script or decision can be changed afterwards
without it showing in git history. This script only records; it does not evaluate.

    python scripts/fair/freeze.py --models runs/fair/pretrain/M/*/final runs/fair/adapt/M/*/final
    # review, commit, then run the T* evaluation once
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='checkpoint dirs to freeze')
    ap.add_argument('--out', default=str(ROOT / 'runs/fair/freeze.json'))
    ap.add_argument('--doc', default=str(ROOT / 'docs/RESULTS_FAIR_COMPARISON.md'))
    a = ap.parse_args()

    entries = []
    for m in sorted(a.models):
        d = Path(m)
        f = d / 'model.safetensors'
        if not f.exists():
            print('missing, skipped:', f)
            continue
        entries.append({'path': str(d.relative_to(ROOT)) if d.is_absolute() else str(d),
                        'bytes': f.stat().st_size, 'sha256': sha256(f)})
        print(entries[-1]['path'], entries[-1]['sha256'][:16], flush=True)

    record = {
        'frozen_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'git_commit': git('rev-parse', 'HEAD'),
        'git_branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
        'git_dirty': bool(git('status', '--porcelain')),
        'tstar_cases': 'runs/fair/task/Tstar.jsonl.gz',
        'tstar_seed': 2026112631,
        'checkpoints': entries,
    }
    Path(a.out).write_text(json.dumps(record, indent=1))
    print(f'\nwrote {a.out}: {len(entries)} checkpoints, commit {record["git_commit"][:12]}, '
          f'dirty={record["git_dirty"]}')

    lines = ['', f'**冻结时间**：{record["frozen_at"]}',
             f'**git commit**：`{record["git_commit"]}`（分支 `{record["git_branch"]}`，'
             f'工作区{"有未提交改动" if record["git_dirty"] else "干净"}）',
             f'**T\\* 题集**：`{record["tstar_cases"]}`，种子 {record["tstar_seed"]}', '',
             '| 检查点 | 字节 | SHA256 |', '|---|---|---|']
    lines += [f'| `{e["path"]}` | {e["bytes"]:,} | `{e["sha256"]}` |' for e in entries]
    doc = Path(a.doc)
    text = doc.read_text()
    marker = '待填。T\\* 评测前写入：git commit、每个被评测检查点的 SHA256、评测时间。'
    if marker in text:
        doc.write_text(text.replace(marker, '\n'.join(lines).lstrip('\n')))
        print(f'updated {a.doc} section 8')
    else:
        print(f'section 8 marker not found in {a.doc}; append manually:')
        print('\n'.join(lines))
    if record['git_dirty']:
        print('\nWARNING: the working tree is dirty. Commit first, then rerun, so the recorded '
              'commit actually describes what was evaluated.')


if __name__ == '__main__':
    main()
