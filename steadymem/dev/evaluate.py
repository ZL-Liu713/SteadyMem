"""Development evaluation: shared-writer greedy generation + lenient/strict scoring.

Writers of identical token length are batched (no padding: recurrent states and
attention caches stay exact). Each query gets its own copy of its writer's
cache. Works for author KDA/CKDA (pure/hybrid) and fla-hub models.
"""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

import torch

from steadymem.research.native_kda_reliability.inference import select_cache
from .lenient import decode, lenient_correct, first_line, strict_correct

EOS = 2


def _forward(model, ids, cache):
    return model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)


@torch.no_grad()
def greedy(model, cache, query, cap):
    out = _forward(model, query, cache)
    logits = out.logits[:, -1].float()
    batch = query.shape[0]
    seqs = [[] for _ in range(batch)]
    stop = ['length'] * batch
    active = torch.arange(batch, device=query.device)
    for step in range(cap):
        nxt = logits.argmax(-1)
        for i, t in zip(active.tolist(), nxt.tolist()):
            seqs[i].append(t)
            if t == EOS:
                stop[i] = 'eos'
        keep = (nxt != EOS).nonzero(as_tuple=False).flatten()
        if keep.numel() == 0 or step + 1 == cap:
            break
        cache = out.past_key_values
        if keep.numel() != active.numel():
            cache = select_cache(cache, keep)
            active, nxt = active.index_select(0, keep), nxt.index_select(0, keep)
        out = _forward(model, nxt[:, None], cache)
        logits = out.logits[:, -1].float()
    return seqs, stop


def _cat(values):
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(values, 0)
    if isinstance(first, dict):
        return {k: _cat([v[k] for v in values]) for k in first}
    if isinstance(first, (tuple, list)):
        return type(first)(_cat([v[i] for v in values]) for i in range(len(first)))
    return first


def cat_caches(caches):
    """Concatenate fixed-size recurrent caches along batch (pure recurrent models only)."""
    result = type(caches[0])(seen_tokens=0)
    result.states = _cat([c.states for c in caches])
    return result


def is_pure_recurrent(model):
    layers = getattr(getattr(model, 'model', None), 'layers', [])
    return bool(layers) and all(type(getattr(l, 'attn', None)).__name__.endswith('KimiDeltaAttention') for l in layers)


def _emit(sink, block, seqs, stops):
    for c, s, st in zip(block, seqs, stops):
        text = decode(s)
        ok = lenient_correct(text, c['gold'])
        head = first_line(text).split(' (')[0].strip()
        head = head.rstrip('.,;:!').strip()
        cross = (not ok) and head in {v.lower() for v in c.get('values', ())}
        sink.write(json.dumps({'id': c['id'], 'gold': c['gold'], 'text': text, 'stop': st, 'lenient': ok,
                               'strict': strict_correct(text, c['gold'], st == 'length'),
                               'crosstalk': cross, **c['meta']}) + '\n')


def run_cases_pooled(model, cases, out_dir, *, write_batch=64, gen_batch=256, cap=32, max_writer_tokens=262144):
    """Recurrent-only fast path: pool fixed-size writer states across lengths, generate in large batches."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    by_writer = collections.defaultdict(list)
    for c in cases:
        by_writer[tuple(c['writer_ids'])].append(c)
    buckets = collections.defaultdict(list)
    for key in by_writer:
        buckets[len(key)].append(key)
    started = time.time(); done = 0; wtokens = 0
    pool_caches, pool_jobs, pool_rows = [], [], 0

    def flush(sink):
        nonlocal pool_caches, pool_jobs, pool_rows, done
        if not pool_caches:
            return
        cache = cat_caches(pool_caches)
        groups = collections.defaultdict(list)
        for row, c in pool_jobs:
            groups[len(c['query_ids'])].append((row, c))
        for qlen, jobs in sorted(groups.items()):
            for o in range(0, len(jobs), gen_batch):
                block = jobs[o:o + gen_batch]
                sel = select_cache(cache, torch.tensor([r for r, _ in block], device=device))
                query = torch.tensor([c['query_ids'] for _, c in block], dtype=torch.long, device=device)
                seqs, stops = greedy(model, sel, query, cap)
                _emit(sink, [c for _, c in block], seqs, stops)
                done += len(block)
        pool_caches, pool_jobs, pool_rows = [], [], 0
        print(json.dumps({'done': done, 'of': len(cases), 'elapsed': round(time.time() - started, 1),
                          'writer_tok_s': round(wtokens / max(time.time() - started, 1e-9))}), flush=True)

    with torch.no_grad(), (out_dir / 'answers.jsonl').open('w') as sink:
        for length in sorted(buckets):
            keys = buckets[length]
            # cap writer tokens per forward (I' has many 8k writers; 64 x 8k OOMed on 80 GB)
            wb = max(1, min(write_batch, max_writer_tokens // length))
            for b in range(0, len(keys), wb):
                chosen = keys[b:b + wb]
                ids = torch.tensor(chosen, dtype=torch.long, device=device)
                pool_caches.append(model(ids, use_cache=True, logits_to_keep=1, **getattr(model, '_dev_writer_kwargs', {})).past_key_values)
                wtokens += ids.numel()
                for pos, key in enumerate(chosen):
                    for c in by_writer[key]:
                        pool_jobs.append((pool_rows + pos, c))
                pool_rows += len(chosen)
                if len(pool_jobs) >= 4 * gen_batch:
                    flush(sink)
        flush(sink)
    return {'rows': done, 'seconds': time.time() - started, 'writer_tokens': wtokens, 'mode': 'pooled'}


def run_cases(model, cases, out_dir, *, max_batch=32, cap=32, log_every=200):
    """cases: dicts with id, writer_ids, query_ids, gold, values (all world values), meta."""
    if is_pure_recurrent(model):
        return run_cases_pooled(model, cases, out_dir, cap=cap)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    by_writer = collections.defaultdict(list)
    writer_ids = {}
    for c in cases:
        key = tuple(c['writer_ids'])
        by_writer[key].append(c)
    buckets = collections.defaultdict(list)
    for key in by_writer:
        buckets[len(key)].append(key)
    started = time.time(); done = 0; wtokens = 0
    with (out_dir / 'answers.jsonl').open('w') as sink:
        for length in sorted(buckets):
            keys = buckets[length]
            for b in range(0, len(keys), max_batch):
                chosen = keys[b:b + max_batch]
                ids = torch.tensor(chosen, dtype=torch.long, device=device)
                cache = model(ids, use_cache=True, logits_to_keep=1, **getattr(model, '_dev_writer_kwargs', {})).past_key_values
                wtokens += ids.numel()
                jobs = collections.defaultdict(list)
                for pos, key in enumerate(chosen):
                    for c in by_writer[key]:
                        jobs[len(c['query_ids'])].append((pos, c))
                for qlen, block_all in sorted(jobs.items()):
                    for o in range(0, len(block_all), max_batch):
                        block = block_all[o:o + max_batch]
                        sel = select_cache(cache, torch.tensor([p for p, _ in block], device=device))
                        query = torch.tensor([c['query_ids'] for _, c in block], dtype=torch.long, device=device)
                        seqs, stops = greedy(model, sel, query, cap)
                        for (_, c), s, st in zip(block, seqs, stops):
                            text = decode(s)
                            ok = lenient_correct(text, c['gold'])
                            head = first_line(text).split(' (')[0].strip()
                            cross = (not ok) and head in {v.lower() for v in c.get('values', ())}
                            sink.write(json.dumps({'id': c['id'], 'gold': c['gold'], 'text': text, 'stop': st,
                                                   'lenient': ok, 'strict': strict_correct(text, c['gold'], st == 'length'),
                                                   'crosstalk': cross, **c['meta']}) + '\n')
                            done += 1
                del cache
                if done // log_every != (done - len(chosen)) // log_every:
                    rate = wtokens / max(time.time() - started, 1e-9)
                    print(json.dumps({'done': done, 'of': len(cases), 'writer_len': length,
                                      'elapsed': round(time.time() - started, 1), 'writer_tok_s': round(rate)}), flush=True)
    return {'rows': done, 'seconds': time.time() - started, 'writer_tokens': wtokens}


def summarize(answers_path):
    rows = [json.loads(l) for l in open(answers_path)]
    acc = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    pairs = collections.defaultdict(dict)
    for r in rows:
        kind = r['coordinate']
        for key in [(kind, 'all', 'all'), (kind, r['load'], 'all'), (kind, 'all', r['gap']), (kind, r['load'], r['gap'])]:
            a = acc[key]; a[0] += r['lenient']; a[1] += r['strict']; a[2] += r['stop'] == 'eos'; a[3] += r['crosstalk']; a[4] += 1
        if not kind.startswith('missing'):
            cond = kind.rsplit('_', 1)[0]
            pairs[(r['world_id'], cond, r['load'], r['gap'])][kind[-1]] = r['lenient']
    table = {'|'.join(map(str, k)): {'lenient': round(100 * v[0] / v[4], 2), 'strict': round(100 * v[1] / v[4], 2),
                                     'eos': round(100 * v[2] / v[4], 2), 'crosstalk': round(100 * v[3] / v[4], 2), 'n': v[4]}
             for k, v in acc.items()}
    joint = collections.defaultdict(lambda: [0, 0])
    for (w, cond, load, gap), v in pairs.items():
        if len(v) == 2:
            for key in [(cond, 'all', 'all'), (cond, load, 'all'), (cond, 'all', gap), (cond, load, gap)]:
                joint[key][0] += v['A'] and v['B']; joint[key][1] += 1
    jt = {'|'.join(map(str, k)): {'joint': round(100 * a / n, 2), 'n': n} for k, (a, n) in joint.items()}

    def g(name, load='all', gap='all', field='lenient'):
        return table.get(f'{name}|{load}|{gap}', {}).get(field)
    gaps = sorted({r['gap'] for r in rows}); loads = sorted({r['load'] for r in rows})
    headline = {
        'n': len(rows), 'eos_rate': round(100 * sum(r['stop'] == 'eos' for r in rows) / len(rows), 2),
        'lenient_all': round(100 * sum(r['lenient'] for r in rows) / len(rows), 2),
        'strict_all': round(100 * sum(r['strict'] for r in rows) / len(rows), 2),
        'by_load_gap': {f'K{l}_gap{gp}': {
            't0_B': g('t0_B', l, gp), 'update_t1_A': g('update_t1_A', l, gp), 'update_t1_B': g('update_t1_B', l, gp),
            'repeat_t2_B': g('repeat_t2_B', l, gp), 'update_t2_A': g('update_t2_A', l, gp), 'update_t2_B': g('update_t2_B', l, gp),
            'missing_A': g('missing_A', l, gp), 'joint_update_t2': jt.get(f'update_t2|{l}|{gp}', {}).get('joint'),
            'R_repeat_minus_update_t2_B': (None if g('repeat_t2_B', l, gp) is None or g('update_t2_B', l, gp) is None
                                           else round(g('repeat_t2_B', l, gp) - g('update_t2_B', l, gp), 2))}
            for l in loads for gp in gaps}}
    return {'headline': headline, 'accuracy': table, 'joint': jt}
