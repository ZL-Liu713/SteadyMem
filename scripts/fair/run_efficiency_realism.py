#!/usr/bin/env python3
"""R6-6 Efficiency Realism Suite: 64k batch-size scaling (B=1,4,8,16) and bf16 vs fp32 comparison.

Directly addresses R6-6:
  1. Measures 1.36B arms (SteadySlot-v4, SteadySlot-v3, KDA-Sigmoid-2B, KDA-Hybrid-2B)
     at L=65536 across batch sizes B in {1, 4, 8, 16} under BOTH:
       - bf16 model/KV-cache (realistic H100 inference; SteadySlot fp32 slot buffers yield ~62x vs bf16 Hybrid KV),
       - fp32 model/KV-cache (exact parity with canonical E6, ~124x).
  2. Records resident cache MB, peak VRAM GB, decode ms/step, aggregate decode tok/s, and exact OOM threshold.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from scripts.fair.run_efficiency import measure


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', type=int, default=65536)
    ap.add_argument('--batches', type=int, nargs='+', default=[1, 4, 8, 16])
    ap.add_argument('--dtypes', nargs='+', default=['bf16', 'fp32'])
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--serving-mode', action='store_true', help='Chunked prefill + logits_to_keep=1 (production serving)')
    ap.add_argument('--prefill-chunk', type=int, default=4096)
    ap.add_argument('--decode-steps', type=int, default=32)
    ap.add_argument('--out', default=str(ROOT / 'runs/fair/eval/efficiency/B13-realism'))
    a = ap.parse_args()

    import torch
    models = {
        'steadyslot-v3-kda': str(ROOT / 'runs/fair/pretrain/B13/steadyslot-kda/final'),
        'steadyslot-v4-kda': str(ROOT / 'runs/fair/pretrain/B13/steadyslot-v4-kda/final'),
        'kda-sigmoid-2B': str(ROOT / 'runs/fair/pretrain/B13/kda-sigmoid-2B/final'),
        'kda-hybrid-2B': str(ROOT / 'runs/fair/pretrain/B13/kda-hybrid-2B/final'),
    }
    if a.arms:
        models = {k: models[k] for k in a.arms}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'efficiency.json'
    rows: dict = json.loads(out_file.read_text()) if out_file.exists() else {}

    for dtype_name in a.dtypes:
        rows.setdefault(dtype_name, {})
        for arm, mpath in models.items():
            rows[dtype_name].setdefault(arm, {})
            for bs in a.batches:
                k = f'B{bs}_L{a.length}'
                if k in rows[dtype_name][arm] and 'error' not in rows[dtype_name][arm][k]:
                    print(f'SKIP {dtype_name} {arm} {k}', flush=True)
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    res = measure(
                        mpath, a.length,
                        decode_steps=a.decode_steps,
                        batch_size=bs,
                        dtype_name=dtype_name,
                        serving_mode=a.serving_mode,
                        prefill_chunk=a.prefill_chunk,
                    )
                    rows[dtype_name][arm][k] = res
                    print(
                        f'{dtype_name:4s} {arm:18s} {k}: res={res["resident_storage_bytes"]/1e6:7.2f}MB | '
                        f'prefill={res["prefill_s"]:6.2f}s | dec={res["decode_ms"]:6.2f}ms ({res["decode_tok_s"]:6.1f} tok/s) | '
                        f'peak={res["peak_gb"]:5.2f}GB',
                        flush=True,
                    )
                except Exception as e:
                    err = f'{type(e).__name__}: {e}'[:300]
                    rows[dtype_name][arm][k] = {'oom': 'OutOfMemory' in err or 'CUDA out of memory' in err, 'error': err}
                    print(f'{dtype_name:4s} {arm:18s} {k}: FAIL {err[:120]}', flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                out_file.write_text(json.dumps(rows, indent=2))
    print(f'Saved realism efficiency matrix to {out_file}')


if __name__ == '__main__':
    main()
