#!/usr/bin/env python3
"""Download a minimal 4-shard subset of FineWeb-Edu sample/100BT at the exact pinned revision:
  - 3 train shards (000_00000, 000_00001, 000_00002 -> ~2.59B tokens > 2.0B budget)
  - 1 exact held-out validation shard (003_00001, index 31 -> identical to all R1-R7 evals)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SUBDIR = "sample/100BT"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--indices', type=int, nargs='+', default=[0, 1, 2, 31])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f.path for f in HfApi().list_repo_tree(REPO, path_in_repo=SUBDIR, repo_type='dataset', revision=REVISION)
        if f.path.endswith('.parquet')
    )
    taken = [files[i] for i in a.indices]
    print(f'{len(files)} shards available; taking {taken}', flush=True)
    (out / 'manifest.json').write_text(json.dumps({
        'repo': REPO,
        'revision': REVISION,
        'indices': a.indices,
        'all_shards': files,
        'taken': taken,
    }, indent=1))
    for i, f in enumerate(taken):
        p = hf_hub_download(REPO, f, repo_type='dataset', revision=REVISION, local_dir=str(out))
        print(i, p, Path(p).stat().st_size, flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
