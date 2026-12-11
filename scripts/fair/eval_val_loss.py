#!/usr/bin/env python3
"""Evaluate exact held-out validation cross-entropy loss on FineWeb-Edu valid_windows(128)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.evaluate import load

SEQ = 4096
DATA = ROOT / 'runs/fair/data/fwedu-tok'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='name=path pairs')
    ap.add_argument('--windows', type=int, default=128)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    man = json.loads((DATA / 'manifest.json').read_text())
    vname = Path(man['shards'][-1]['src']).stem
    valid = np.memmap(DATA / f'{vname}.bin', dtype=np.uint16, mode='r')
    wins = [torch.tensor(np.asarray(valid[j * SEQ:(j + 1) * SEQ + 1], dtype=np.int64)).unsqueeze(0)
            for j in range(args.windows)]

    results = {}
    for item in args.models:
        name, mpath = item.split('=', 1)
        t0 = time.time()
        model = load(mpath, device='cuda', dtype=torch.bfloat16)
        n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
        tot = 0.0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for w in wins:
                x = w[:, :-1].cuda().contiguous()
                loss = model(input_ids=x, labels=x).loss
                tot += float(loss)
        vl = tot / len(wins)
        results[name] = {
            'path': mpath,
            'params': n_params,
            'windows': len(wins),
            'val_loss': round(vl, 4),
            'ppl': round(math.exp(vl), 3),
            'seconds': round(time.time() - t0, 1),
        }
        print(f'{name}: val_loss={vl:.4f} ppl={math.exp(vl):.3f} ({n_params/1e6:.2f}M, {time.time()-t0:.1f}s)', flush=True)
        del model
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
