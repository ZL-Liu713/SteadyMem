#!/usr/bin/env python3
"""E3: score one arm on the RULER subset produced by scripts/fair/make_ruler.py.

Decoding matches every other evaluation in this study: greedy, prefill once with cache then
one token at a time, cut at EOS. The metric is RULER's own `string_match_all` (fraction of
the gold strings that appear in the prediction), applied through RULER's own function so the
numbers are comparable to published RULER scores for the same tasks and length.

    python scripts/fair/run_ruler.py --model runs/fair/pretrain/S2/kda/final --out runs/fair/eval/ruler/S2-kda
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

METRIC_TASK = {'niah_multikey_1': 'niah', 'niah_multivalue': 'niah', 'vt': 'variable_tracking'}
GEN_TOKENS = {'niah_multikey_1': 128, 'niah_multivalue': 128, 'vt': 30}


def ruler_metric():
    """RULER's own string_match_all, loaded from its tree so the score is its definition."""
    import importlib.util
    p = ROOT / 'third_party/RULER/scripts/eval/synthetic/constants.py'
    spec = importlib.util.spec_from_file_location('ruler_eval_constants', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.string_match_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default=str(ROOT / 'runs/fair/ruler'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', nargs='*', default=list(METRIC_TASK))
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--dtype', choices=['fp32', 'bf16'], default='fp32')
    ap.add_argument('--hybrid-window', type=int, default=None)
    ap.add_argument('--hybrid-sink', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        print('exists', out / 'summary.json')
        return

    import inspect
    import torch
    from transformers import AutoTokenizer
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load

    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
    dt = torch.bfloat16 if a.dtype == 'bf16' else torch.float32
    model = load(a.model, device='cuda', dtype=dt)
    if a.hybrid_window is not None:
        from steadymem.fair.window_patch import apply_hybrid_window_patch
        apply_hybrid_window_patch(model, window_size=a.hybrid_window, sink_tokens=a.hybrid_sink)
    _has_ltk = 'logits_to_keep' in inspect.signature(model.forward).parameters
    _fwd_kw = {'logits_to_keep': 1} if _has_ltk else {}
    string_match_all = ruler_metric()
    summary = {'model': a.model, 'dtype': a.dtype, 'hybrid_window': a.hybrid_window, 'hybrid_sink': a.hybrid_sink, 'tasks': {}}

    for name in a.tasks:
        path = Path(a.data) / name / 'validation.jsonl'   # RULER's own layout
        rows = [json.loads(l) for l in path.open()]
        if a.limit:
            rows = rows[:a.limit]
        preds = []
        with torch.no_grad():
            for i in range(0, len(rows), a.max_batch):
                chunk = rows[i:i + a.max_batch]
                for r in chunk:                       # one at a time: prompts differ in length
                    prompt = r['input'] + r['answer_prefix']
                    ids = tok(prompt, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
                    past, cur = None, ids
                    pieces = []
                    for _ in range(GEN_TOKENS[name]):
                        o = model(input_ids=cur, past_key_values=past, use_cache=True, **_fwd_kw)
                        past = o.past_key_values
                        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
                        t = int(nxt)
                        if t == tok.eos_token_id:
                            break
                        pieces.append(t)
                        cur = nxt
                    preds.append(tok.decode(pieces, skip_special_tokens=True))
                print(f'{name} {min(i + a.max_batch, len(rows))}/{len(rows)}', flush=True)
        refs = [r['outputs'] for r in rows]
        score = string_match_all(preds, refs)
        summary['tasks'][name] = {'score': score, 'n': len(rows), 'metric': 'string_match_all',
                                  'ruler_task': METRIC_TASK[name]}
        (out / f'{name}.jsonl').write_text(''.join(
            json.dumps({'pred': p, 'outputs': r['outputs']}, ensure_ascii=False) + '\n'
            for p, r in zip(preds, rows)))
        print(name, score, flush=True)

    scores = [v['score'] for v in summary['tasks'].values()]
    summary['mean'] = round(sum(scores) / len(scores), 2) if scores else None
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['tasks'], indent=1))
    print('mean', summary['mean'])


if __name__ == '__main__':
    main()
