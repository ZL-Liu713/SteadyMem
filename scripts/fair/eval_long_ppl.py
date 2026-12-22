#!/usr/bin/env python3
"""Pillar 3: Real-Document Long-Context Perplexity Scaling (4k -> 8k -> 16k -> 32k -> 64k).

Evaluates standard position-bucket perplexity across continuous 64k-token real documents:
  1. PG-19 / Gutenberg Literary Books (`runs/fair/data/bench2026/nolima/haystack/rand_book_{1,2,3}.txt`)
     — 4 non-overlapping continuous 65,536-token book excerpts (262,144 tokens total).
  2. Held-out FineWeb-Edu validation shard (`003_00001.bin`)
     — 4 non-overlapping 65,536-token streams (262,144 tokens total).

Feeds each 64k sequence causally in 4,096-token streaming chunks (`use_cache=True`) and
computes exact token-level cross-entropy in 5 position buckets:
    [0..4k), [4k..8k), [8k..16k), [16k..32k), [32k..64k)
plus cumulative 64k PPL, cache footprint, and optional StreamingLLM sliding-window control.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import steadymem.fair  # noqa: F401
from steadymem.fair.evaluate import load
from scripts.fair.run_efficiency import resident_storage_bytes

BUCKETS = [
    ('0-4k', 0, 4096),
    ('4k-8k', 4096, 8192),
    ('8k-16k', 8192, 16384),
    ('16k-32k', 16384, 32768),
    ('32k-64k', 32768, 65535),
]


def load_book_sequences(tok, seq_len: int = 65536, max_seqs: int = 4) -> list[torch.Tensor]:
    book_dir = ROOT / 'runs/fair/data/bench2026/nolima/haystack'
    files = sorted(book_dir.glob('rand_book_*.txt'))
    seqs = []
    for bf in files:
        ids = tok(bf.read_text(encoding='utf-8', errors='ignore'), add_special_tokens=False).input_ids
        for off in range(0, len(ids) - seq_len, seq_len):
            seqs.append(torch.tensor(ids[off:off + seq_len], dtype=torch.long))
            if len(seqs) >= max_seqs:
                return seqs
    return seqs


def load_fwedu_sequences(seq_len: int = 65536, max_seqs: int = 4) -> list[torch.Tensor]:
    data_dir = ROOT / 'runs/fair/data/fwedu-tok'
    man = json.loads((data_dir / 'manifest.json').read_text())
    vname = Path(man['shards'][-1]['src']).stem
    arr = np.memmap(data_dir / f'{vname}.bin', dtype=np.uint16, mode='r')
    # Start after the 128 x 4096 = 524,288 val_loss tokens so completely disjoint from short-context val
    base = 524288
    seqs = []
    for i in range(max_seqs):
        off = base + i * seq_len
        if off + seq_len <= len(arr):
            seqs.append(torch.tensor(np.asarray(arr[off:off + seq_len], dtype=np.int64)))
    return seqs


@torch.no_grad()
def eval_suite(model, seqs: list[torch.Tensor], chunk: int = 4096, dtype=torch.bfloat16) -> dict:
    """Single-shot causal forward through model.model (supports full-attn Hybrid, StreamingLLM, KDA, SteadySlot)
    with chunked lm_head projection so peak VRAM stays <10 GB even at 64k!"""
    n_tok_per_seq = seqs[0].numel() - 1
    pos_nll_sum = np.zeros(n_tok_per_seq, dtype=np.float64)
    res_mb_list = []
    t0 = time.time()
    for seq in seqs:
        x = seq.unsqueeze(0).cuda()
        inp = x[:, :-1]
        tgt = x[:, 1:]
        with torch.autocast('cuda', dtype=dtype):
            base_out = model.model(input_ids=inp, use_cache=True)
            hidden = base_out.last_hidden_state  # [1, L, D] (~268 MB in bf16 at 64k)
            past = base_out.past_key_values
        res_mb_list.append(resident_storage_bytes(past) / 1e6)
        del base_out, past
        L = hidden.shape[1]
        for s0 in range(0, L, chunk):
            s1 = min(s0 + chunk, L)
            with torch.autocast('cuda', dtype=dtype):
                logits = model.lm_head(hidden[:, s0:s1]).float()
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt[:, s0:s1].reshape(-1), reduction='none')
            pos_nll_sum[s0:s1] += nll.cpu().numpy()
            del logits, nll
        del hidden
        torch.cuda.empty_cache()

    mean_nll = pos_nll_sum / len(seqs)
    buckets = {}
    for bname, a, b in BUCKETS:
        b_end = min(b, len(mean_nll))
        if a < b_end:
            mn = float(mean_nll[a:b_end].mean())
            buckets[bname] = {'nll': round(mn, 4), 'ppl': round(math.exp(mn), 3)}
    overall_nll = float(mean_nll.mean())
    return {
        'n_seqs': len(seqs),
        'seq_len': seqs[0].numel(),
        'buckets': buckets,
        'overall_nll': round(overall_nll, 4),
        'overall_ppl': round(math.exp(overall_nll), 3),
        'resident_cache_mb': round(float(np.mean(res_mb_list)), 2),
        'seconds': round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seq-len', type=int, default=65536)
    ap.add_argument('--max-seqs', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=4096)
    ap.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    ap.add_argument('--hybrid-window', type=int, default=None)
    ap.add_argument('--hybrid-sink', type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f'exists {out}', flush=True)
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
    dt = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    model = load(args.model, device='cuda', dtype=dt)
    if args.hybrid_window is not None:
        from steadymem.fair.window_patch import apply_hybrid_window_patch
        apply_hybrid_window_patch(model, window_size=args.hybrid_window, sink_tokens=args.hybrid_sink)

    book_seqs = load_book_sequences(tok, seq_len=args.seq_len, max_seqs=args.max_seqs)
    fw_seqs = load_fwedu_sequences(seq_len=args.seq_len, max_seqs=args.max_seqs)

    res = {
        'name': args.name,
        'model': args.model,
        'dtype': args.dtype,
        'hybrid_window': args.hybrid_window,
        'hybrid_sink': args.hybrid_sink,
        'books': eval_suite(model, book_seqs, chunk=args.chunk, dtype=dt) if book_seqs else None,
        'fwedu': eval_suite(model, fw_seqs, chunk=args.chunk, dtype=dt) if fw_seqs else None,
    }
    out.write_text(json.dumps(res, indent=2))
    print(f'=== {args.name} ({args.dtype}) ===', flush=True)
    for dom in ('books', 'fwedu'):
        if res[dom]:
            bstr = ' | '.join(f'{k}:{v["ppl"]:.2f}' for k, v in res[dom]['buckets'].items())
            print(f'  {dom:5s}: {bstr} | all={res[dom]["overall_ppl"]:.2f} | cache={res[dom]["resident_cache_mb"]:.1f}MB', flush=True)


if __name__ == '__main__':
    main()
