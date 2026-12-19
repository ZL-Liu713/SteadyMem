#!/usr/bin/env python3
"""E5 guardrail (H5): zero-shot lm-eval on the tasks named in the plan.

H5 asks that a mechanism not cost general language ability: validation perplexity within 2%
of KDA and lm-eval mean accuracy within 1pp. Perplexity comes from the pretraining logs; this
script supplies the second half.

The arms are not HuggingFace hub models, so lm_eval's own HFLM is pointed at an already
built model object together with this study's tokenizer. Evaluation runs in fp32 with the
same `load()` the rest of the suite uses, so the numbers come from the same code path.

    python scripts/fair/run_lmeval.py --model runs/fair/pretrain/S2/kda/final --out runs/fair/eval/lmeval/S2-kda
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('HF_DATASETS_TRUST_REMOTE_CODE', '1')

TASKS = ['lambada_openai', 'piqa', 'hellaswag', 'winogrande', 'arc_easy', 'arc_challenge']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', nargs='*', default=TASKS)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='cases per task; None = the full set')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        print('exists', out / 'summary.json')
        return

    import torch
    from transformers import AutoTokenizer
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
    model = load(a.model, device='cuda', dtype=torch.float32)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch_size,
              max_length=model.config.max_position_embeddings if hasattr(model.config, 'max_position_embeddings') else 4096)
    res = lm_eval.simple_evaluate(model=lm, tasks=list(a.tasks), limit=a.limit, bootstrap_iters=0)

    acc = {}
    for task, m in res['results'].items():
        # acc_norm where the task defines it (ARC, HellaSwag, PIQA), else acc
        key = 'acc_norm,none' if 'acc_norm,none' in m else 'acc,none'
        acc[task] = {'metric': key.split(',')[0], 'value': round(100 * m[key], 2)}
    mean = round(sum(v['value'] for v in acc.values()) / len(acc), 2) if acc else None
    summary = {'model': a.model, 'limit': a.limit, 'tasks': acc, 'mean_acc': mean}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    (out / 'raw.json').write_text(json.dumps(res['results'], indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
