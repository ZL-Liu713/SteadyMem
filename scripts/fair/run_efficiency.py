#!/usr/bin/env python3
"""E6: the cost side of the comparison — state size, inference memory and latency at 8k/16k.

Same hardware, same batch, same decode path for every arm, so the numbers sit next to the
quality numbers honestly. Reports, per arm:
  params            total parameter count
  state_bytes       bytes of recurrent state carried per sequence (0 for pure attention),
                    measured from the cache after a prefill rather than derived from a formula
  prefill_s         seconds to prefill one sequence of the given length
  decode_ms         milliseconds per generated token after that prefill
  peak_gb           torch peak allocation over prefill + 32 decode steps

    python scripts/fair/run_efficiency.py --models runs/fair/pretrain/S2/kda/final ... --out runs/fair/eval/efficiency
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def cache_bytes(cache):
    """Bytes held by whatever the arm returned as its cache, counting each tensor once."""
    import torch
    seen, total = set(), 0

    def walk(o):
        nonlocal total
        if torch.is_tensor(o):
            if o.data_ptr() not in seen:
                seen.add(o.data_ptr())
                total += o.numel() * o.element_size()
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif hasattr(o, '__dict__'):
            for v in vars(o).values():
                walk(v)
    walk(cache)
    return total


def measure(path, length, decode_steps=32):
    import torch
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load
    model = load(path, device='cuda', dtype=torch.float32)
    n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    x = torch.randint(0, 32000, (1, length), device='cuda')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        o = model(input_ids=x[:, :-1], use_cache=True)          # warm up prefill kernels
        # Warm up single-token decode kernels too (avoids Triton compile spike on first length!)
        _wcur, _wpast = x[:, -1:], o.past_key_values
        for _ in range(4):
            _wo = model(input_ids=_wcur, past_key_values=_wpast, use_cache=True)
            _wpast = _wo.past_key_values
            _wcur = _wo.logits[:, -1].argmax(-1, keepdim=True)
        del o, _wo, _wpast
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        o = model(input_ids=x[:, :-1], use_cache=True)
        torch.cuda.synchronize()
        prefill = time.time() - t0
        state = cache_bytes(o.past_key_values)
        cur, past = x[:, -1:], o.past_key_values
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(decode_steps):
            out = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            cur = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        decode = (time.time() - t1) / decode_steps
    peak = torch.cuda.max_memory_allocated() / 1e9
    del model
    torch.cuda.empty_cache()
    return {'params': n_params, 'state_bytes': state, 'prefill_s': round(prefill, 4),
            'decode_ms': round(decode * 1000, 3), 'peak_gb': round(peak, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='paths; the arm name is the parent dir')
    ap.add_argument('--lengths', type=int, nargs='+', default=[8192, 16384])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for m in a.models:
        pm = Path(m)
        arm = pm.parent.name if pm.name == 'final' else pm.name
        rows[arm] = {}
        for L in a.lengths:
            try:
                rows[arm][L] = measure(m, L)
            except Exception as e:                      # an arm that cannot reach 16k is a result
                rows[arm][L] = {'error': f'{type(e).__name__}: {e}'[:300]}
            print(arm, L, json.dumps(rows[arm][L]), flush=True)
            (out / 'efficiency.json').write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
