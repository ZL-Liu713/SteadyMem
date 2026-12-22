#!/usr/bin/env python3
"""E4: BABILong qa1-qa5 at 0k/1k/2k/4k, with the small-model protocol the plan asks for.

Protocol, identical for every arm:
  train  bAbI (facebook/babi_qa, en-valid-10k-qa{1..5}) short-context question/answer pairs,
         a fixed step budget, the same lr recipe shape as the task adaptation elsewhere
  eval   RMT-team/babilong, splits qa1..qa5 of configs 0k/1k/2k/4k, exact match on the
         first generated line, greedy, capped at 8 tokens (answers are single words)

Fine-tuning on short contexts and evaluating at increasing haystack lengths is BABILong's
own small-model setting: it isolates retention over distance from task knowledge.

Prompt template (a deviation worth stating): BABILong's published templates are
instruction-style for chat models. These arms are 170M/340M base LMs trained on plain text,
so a minimal completion template is used instead. It is byte-identical for every arm, so it
cannot favour one; absolute numbers are therefore not comparable to published chat-model
BABILong scores, while the comparison across arms is.

    python scripts/fair/run_babilong.py --model runs/fair/pretrain/S2/kda/final --arm kda \
        --out runs/fair/eval/babilong/S2-kda
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

TASKS = ['qa1', 'qa2', 'qa3', 'qa4', 'qa5']
LENGTHS = ['0k', '1k', '2k', '4k']
PROMPT = '{context}\nQuestion: {question}\nAnswer:'


def build_train(tok, max_len=1024, seed=0):
    """Short-context bAbI (prompt, answer) pairs for tasks 1-5.

    Source is `Muennighoff/babi`, already flattened to passage/question/answer/task, with 900
    training examples per task. `facebook/babi_qa` would be the more obvious source but that
    repository only exposes qa1 configs, so it cannot cover qa2-qa5.
    """
    from datasets import load_dataset
    import random
    wanted = {int(t[2:]) for t in TASKS}
    ds = load_dataset('Muennighoff/babi', split='train')
    rows = [(PROMPT.format(context=ex['passage'].strip(), question=ex['question'].strip()),
             ' ' + ex['answer'].strip())
            for ex in ds if ex['task'] in wanted]
    random.Random(seed).shuffle(rows)
    out = []
    for prompt, answer in rows:
        p = tok(prompt, add_special_tokens=False).input_ids
        a = tok(answer, add_special_tokens=False).input_ids + [tok.eos_token_id]
        if len(p) + len(a) > max_len:
            continue
        out.append((p, a))
    return out


def finetune(model, data, tok, steps, batch, lr, device='cuda'):
    import torch
    import torch.nn.functional as F
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    losses = []
    for step in range(steps):
        batch_rows = [data[(step * batch + i) % len(data)] for i in range(batch)]
        width = max(len(p) + len(a) for p, a in batch_rows)
        x = torch.full((batch, width), tok.eos_token_id, dtype=torch.long)
        y = torch.full((batch, width), -100, dtype=torch.long)
        for i, (p, a) in enumerate(batch_rows):
            seq = p + a
            x[i, :len(seq)] = torch.tensor(seq)
            y[i, len(p) - 1:len(seq) - 1] = torch.tensor(a)   # predict the answer tokens only
        x, y = x.to(device), y.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % 50 == 0 or step == steps - 1:
            print(json.dumps({'step': step, 'loss': round(float(loss), 4)}), flush=True)
    model.eval()
    return losses


def normalise(s):
    return re.sub(r'[^a-z0-9, ]', '', s.strip().lower().split('\n')[0]).strip()


def evaluate(model, tok, lengths, tasks, limit=None, max_new=8, device='cuda'):
    import inspect
    import torch
    from datasets import load_dataset
    _has_ltk = 'logits_to_keep' in inspect.signature(model.forward).parameters
    _fwd_kw = {'logits_to_keep': 1} if _has_ltk else {}
    res = {}
    with torch.no_grad():
        for L in lengths:
            res[L] = {}
            for t in tasks:
                ds = load_dataset('RMT-team/babilong', L, split=t)
                rows = list(ds)[:limit] if limit else list(ds)
                hit = 0
                for r in rows:
                    prompt = PROMPT.format(context=r['input'], question=r['question'].strip())
                    ids = tok(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
                    past, cur, pieces = None, ids, []
                    for _ in range(max_new):
                        o = model(input_ids=cur, past_key_values=past, use_cache=True, **_fwd_kw)
                        past = o.past_key_values
                        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
                        tid = int(nxt)
                        if tid == tok.eos_token_id:
                            break
                        pieces.append(tid)
                        cur = nxt
                    pred = normalise(tok.decode(pieces, skip_special_tokens=True))
                    hit += pred == normalise(r['target'])
                res[L][t] = round(100 * hit / len(rows), 2)
                print(L, t, res[L][t], flush=True)
            res[L]['mean'] = round(sum(res[L][t] for t in tasks) / len(tasks), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=400, help='equal budget for every arm')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lengths', nargs='*', default=LENGTHS)
    ap.add_argument('--tasks', nargs='*', default=TASKS)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--skip-finetune', action='store_true', help='zero-shot reference')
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

    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
    torch.manual_seed(a.seed)
    model = load(a.model, device='cuda', dtype=torch.float32, for_training=not a.skip_finetune)
    losses = []
    if not a.skip_finetune:
        data = build_train(tok, seed=a.seed)
        print(f'train pairs: {len(data)}', flush=True)
        losses = finetune(model, data, tok, a.steps, a.batch, a.lr)
        from steadymem.fair.archs import fp32_ready
        fp32_ready(model)                      # the fp32 evaluation path, as everywhere else
    res = evaluate(model, tok, a.lengths, a.tasks, limit=a.limit)
    summary = {'model': a.model, 'arm': a.arm, 'steps': 0 if a.skip_finetune else a.steps,
               'batch': a.batch, 'lr': a.lr, 'seed': a.seed, 'prompt': PROMPT,
               'final_train_loss': round(losses[-1], 4) if losses else None,
               'by_length': res}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
