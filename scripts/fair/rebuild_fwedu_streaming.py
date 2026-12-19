#!/usr/bin/env python3
"""Streaming rebuild of the exact 32-shard tokenized FineWeb-Edu corpus (uint16 .bin).

Uses the exact pinned revision and shard ordering from runs/fair/data/fwedu-raw/manifest.json
so pretrain.py's Corpus(ORDER_SEED=2026112610) produces bit-for-bit identical window order
and the exact same validation shard (003_00001.bin) as the original S2 and M-rung runs.

To keep peak disk usage low (~55 GiB instead of ~125 GiB), each raw parquet shard is
deleted immediately after its tokenized .bin and .bin.json are atomically written.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / 'models/KDA-Sigmoid-1.3B-100B'
RAW_DIR = ROOT / 'runs/fair/data/fwedu-raw'
OUT_DIR = ROOT / 'runs/fair/data/fwedu-tok'
HELLO, EOS, VOCAB = [15043, 3186, 29889], 2, 32000


def load_tok():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    got = tok(['Hello world.'], add_special_tokens=False)['input_ids'][0]
    assert len(tok) == VOCAB and list(got) == HELLO and tok.eos_token_id == EOS, (len(tok), got, tok.eos_token_id)
    return tok


def tokenize_one_shard(pq_path: str, bin_path: str, rel_src: str) -> dict:
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import pyarrow.parquet as pq
    t0 = time.time()
    tok = load_tok()
    pf = pq.ParquetFile(pq_path)
    docs = 0
    tokens = 0
    tmp = bin_path + '.tmp'
    with open(tmp, 'wb') as f:
        for batch in pf.iter_batches(batch_size=2048, columns=['text']):
            texts = batch.column('text').to_pylist()
            ids = tok(texts, add_special_tokens=False)['input_ids']
            buf = np.fromiter((t for d in ids for t in (*d, EOS)), dtype=np.uint16)
            f.write(buf.tobytes())
            docs += len(texts)
            tokens += len(buf)
    os.replace(tmp, bin_path)
    meta = {'src': rel_src, 'docs': docs, 'tokens': tokens}
    Path(bin_path + '.json').write_text(json.dumps(meta))
    # Immediately remove raw parquet to cap disk usage
    try:
        os.unlink(pq_path)
    except OSError:
        pass
    print(f'[tok] done {Path(bin_path).name}: docs={docs:,} tokens={tokens:,} ({time.time()-t0:.1f}s)', flush=True)
    return meta


def download_shard(repo: str, revision: str, shard_rel: str, tmp_dir: Path) -> str:
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    cache_dir = tmp_dir / 'hf_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Download directly into local tmp path without symlinks so unlink frees real bytes immediately
    out_path = hf_hub_download(
        repo_id=repo,
        filename=shard_rel,
        repo_type='dataset',
        revision=revision,
        local_dir=str(tmp_dir),
    )
    # Remove any extra .cache metadata blob under tmp_dir if large
    sz = Path(out_path).stat().st_size
    print(f'[dl]  done {Path(shard_rel).name}: {sz/1e9:.2f} GB ({time.time()-t0:.1f}s)', flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dl-workers', type=int, default=3)
    ap.add_argument('--tok-workers', type=int, default=6)
    ap.add_argument('--shards', type=int, default=32)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_man = json.loads((RAW_DIR / 'manifest.json').read_text())
    repo = raw_man['repo']
    revision = raw_man['revision']
    taken = raw_man['taken'][:args.shards]
    tmp_dir = ROOT / 'runs/fair/data/_tmp_pq'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    load_tok()
    t_start = time.time()
    metas: dict[str, dict] = {}
    todo = []
    for rel in taken:
        stem = Path(rel).stem
        bp = OUT_DIR / f'{stem}.bin'
        mp = OUT_DIR / f'{stem}.bin.json'
        if bp.exists() and mp.exists() and bp.stat().st_size > 1_000_000_000:
            metas[rel] = json.loads(mp.read_text())
        else:
            todo.append(rel)

    print(f'[rebuild] already done: {len(metas)}/{len(taken)}, todo: {len(todo)}', flush=True)

    # Pipeline downloads into a bounded batch so at most (dl_workers + tok_workers) parquets exist on disk
    with cf.ProcessPoolExecutor(max_workers=args.tok_workers) as tok_pool, \
         cf.ThreadPoolExecutor(max_workers=args.dl_workers) as dl_pool:
        dl_futs: dict[cf.Future, str] = {}
        tok_futs: dict[cf.Future, str] = {}
        idx = 0
        max_inflight = args.dl_workers + args.tok_workers

        def submit_dls():
            nonlocal idx
            while idx < len(todo) and len(dl_futs) < args.dl_workers and (len(dl_futs) + len(tok_futs)) < max_inflight:
                rel = todo[idx]
                idx += 1
                f = dl_pool.submit(download_shard, repo, revision, rel, tmp_dir)
                dl_futs[f] = rel

        submit_dls()
        while dl_futs or tok_futs:
            active = list(dl_futs.keys()) + list(tok_futs.keys())
            done, _ = cf.wait(active, return_when=cf.FIRST_COMPLETED)
            for f in done:
                if f in dl_futs:
                    rel = dl_futs.pop(f)
                    pq_path = f.result()
                    stem = Path(rel).stem
                    bp = str(OUT_DIR / f'{stem}.bin')
                    rel_src = f'runs/fair/data/fwedu-raw/{rel}'
                    tf = tok_pool.submit(tokenize_one_shard, pq_path, bp, rel_src)
                    tok_futs[tf] = rel
                else:
                    rel = tok_futs.pop(f)
                    metas[rel] = f.result()
            submit_dls()

    ordered_metas = [metas[rel] for rel in taken]
    total_tok = sum(m['tokens'] for m in ordered_metas)
    manifest = {
        'tokenizer': str(TOKENIZER),
        'eos': EOS,
        'bos': None,
        'dtype': 'uint16',
        'shards': ordered_metas,
        'train_shards': [m['src'] for m in ordered_metas[:-1]],
        'valid_shard': ordered_metas[-1]['src'],
        'total_tokens': total_tok,
    }
    (OUT_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f'[rebuild] COMPLETE: {len(ordered_metas)} shards, total_tokens={total_tok:,}, elapsed={(time.time()-t_start)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
