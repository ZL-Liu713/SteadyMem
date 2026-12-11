#!/usr/bin/env python3
"""E1: evaluate one saved arm (pretrained or adapted) on a Native case file.

fp32 weights + TF32 matmuls; one decoding path for every arm (steadymem.fair.evaluate).
"""
import argparse, gzip, json, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--cases', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--max-tokens-per-batch', type=int, default=131072)
    ap.add_argument('--max-gap', type=int, default=None, help='optional filter: evaluate only cases with gap <= max_gap')
    a = ap.parse_args()
    import torch
    from steadymem.fair.evaluate import load, run_cases, summarize
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    if (out / 'summary.json').exists():
        print('exists', out); return
    cases = [json.loads(l) for l in gzip.open(a.cases, 'rt')]
    if a.max_gap is not None:
        cases = [c for c in cases if c.get('meta', {}).get('gap', 0) <= a.max_gap]
    model = load(a.model, dtype=torch.float32)
    stats = run_cases(model, cases, out, max_tokens_per_batch=a.max_tokens_per_batch)
    s = summarize(out / 'answers.jsonl')
    s['run'] = {**vars(a), **stats}
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s['headline'], indent=1))


if __name__ == '__main__':
    main()
