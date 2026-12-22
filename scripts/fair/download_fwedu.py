#!/usr/bin/env python3
"""Download the first N parquet shards of FineWeb-Edu sample/100BT at the revision the
1.3B KDA/CKDA models were trained on (lm_scaling/data/prepare_fineweb_edu.py), plus the
Llama-2 tokenizer at its pinned revision."""
import argparse, json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO, REVISION, SUBDIR = "HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT"

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--shards', type=int, default=32)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
files = sorted(f.path for f in HfApi().list_repo_tree(REPO, path_in_repo=SUBDIR, repo_type='dataset', revision=REVISION) if f.path.endswith('.parquet'))
print(len(files), 'shards available; taking', a.shards, flush=True)
(out / 'manifest.json').write_text(json.dumps({'repo': REPO, 'revision': REVISION, 'all_shards': files, 'taken': files[:a.shards]}, indent=1))
for i, f in enumerate(files[:a.shards]):
    p = hf_hub_download(REPO, f, repo_type='dataset', revision=REVISION, local_dir=str(out))
    print(i, p, Path(p).stat().st_size, flush=True)
print('done', flush=True)
