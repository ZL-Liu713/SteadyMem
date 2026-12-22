#!/usr/bin/env python3
"""True Out-of-Window Delayed-Revision Benchmark (E1-Delayed).

Directly addresses the core experimental critique of E1:
  In legacy E1 (dev / T* / T**), initial facts and revision both occurred in the first
  81-203 tokens (<= 2C=256 local window), confounding in-window conflict resolution with
  persistent-state overwriting.

E1-Delayed enforces explicit two-stage separation:
    Initial facts (K facts = K/2 entities x 2 attrs)
      -> Distractor span G1
      -> Revision / Repeat / Rejected / Insert event
      -> Distractor span G2
      -> Query A (target) or Query B (unchanged non-target)

Design guarantees:
  1. Identity-aligned F and V expressions: both verbalizations are rendered from the
     EXACT same underlying initial world facts, entity/attribute choices, and filler spans.
  2. When G1 >= 512 (beyond the 2C=256 local window), initial facts have exited local
     attention and reside strictly in compressed O(1) recurrent/slot state before revision.
  3. Four matched conditions per world:
       - valid_update   (A changes v_old -> v_new; B unchanged)
       - ignored_update (unapproved proposal mentioning v_new; A MUST keep v_old; B unchanged)
       - repeat         (approved confirmation of v_old)
       - insert_new     (initial facts omit A; A inserted after G1 and held across G2)
  4. Exact ground-truth token boundaries (init_end, g1_end, rev_end, g2_end) saved per case
     for zero-heuristic mechanistic probing and slot-specific causal interventions.
  5. Decomposed metrics reported separately for G1=0 (in-window) vs G1>=512 (out-of-window):
       Acc(A_new), Stale(A_old), Acc(B_retain), Reject(A_ignored), FalseOverwrite(A_ignored),
       Acc(A_repeat), Acc(A_insert), Joint(A & B), Joint(valid & ignored).

Usage:
  # 1) Build frozen SHA-256 dataset:
  .venv/bin/python scripts/fair/eval_delayed_revision.py build \
      --out runs/fair/task/delayed_revision.jsonl.gz

  # 2) Evaluate a frozen checkpoint:
  .venv/bin/python scripts/fair/eval_delayed_revision.py eval \
      --model runs/fair/adapt/M-p4/steadyslot-rwkv7-s0/final \
      --cases runs/fair/task/delayed_revision.jsonl.gz \
      --out runs/fair/eval/delayed/M-fullft/steadyslot-rwkv7-s0
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('NLTK_DATA', str(ROOT / '.cache/nltk_data'))

from steadymem.dev.worlds import POOL_MANIFEST, POOL_SIZES
from steadymem.dev.lenient import decode as dev_decode, lenient_correct, first_line
from steadymem.research.native_kda_reliability import data as native_data
from steadymem.research.native_kda_reliability.neutral import NeutralSampler, load_neutral_pool

DEFAULT_SEED = 2026121201
DEFAULT_DELAY_GRID = [
    (0, 2048),      # In-window revision control (matches legacy E1 regime)
    (512, 512),     # Out-of-window revision (> 2C=256), moderate post-gap
    (512, 2048),    # Out-of-window revision, long post-gap
    (2048, 512),    # Long pre-revision gap, moderate post-gap
    (2048, 2048),   # Long pre-revision + long post-revision gap
    (4096, 512),    # Beyond 4k context pre-revision gap (true >4k overwrite!)
]
EOS = 2


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))


def make_base_world(tokenizer, *, split: str, load: int, g1: int, g2: int, index: int, seed: int) -> dict:
    """Create one expression-independent base world so F and V share identical facts & entities."""
    identity = json.dumps(['delayed_v1', split, seed, load, g1, g2, index], separators=(',', ':'))
    base_id = hashlib.sha256(identity.encode()).hexdigest()
    rng = random.Random(int(base_id, 16))
    lexicon = native_data.LEXICONS[split]
    entities = [label + ' ' + noun for label in lexicon['labels'] for noun in lexicon['nouns']]
    facts = []
    for entity in rng.sample(entities, load // 2):
        for attribute in ['color', 'storage location']:
            groups = native_data.value_groups(tokenizer, split, attribute)
            choices = [v for vals in groups.values() for v in vals]
            facts.append({'entity': entity, 'attribute': attribute, 'value': rng.choice(choices)})
    target_attribute = ['color', 'storage location'][(index // load) % 2]
    a = rng.choice([f for f in facts if f['attribute'] == target_attribute])
    others = [f for f in facts if f is not a]
    rng.shuffle(others)
    others.insert(index % load, a)
    groups = native_data.value_groups(tokenizer, split, target_attribute)
    same_len = next(vals for vals in groups.values() if a['value'] in vals)
    new_value = rng.choice([v for v in same_len if v != a['value']])
    b_choices = [f for f in others if f is not a]
    if load >= 4:
        same_attr = (index // (load * 2)) % 2 == 0
        filt = [f for f in b_choices if (f['attribute'] == target_attribute) == same_attr]
        b_choices = filt or b_choices
    b = rng.choice(b_choices)
    return {
        'base_id': base_id,
        'split': split,
        'load': load,
        'g1': g1,
        'g2': g2,
        'index': index,
        'seed': seed,
        'facts': others,
        'target_key': [a['entity'], a['attribute']],
        'target_old': a['value'],
        'target_new': new_value,
        'non_target_key': [b['entity'], b['attribute']],
        'non_target_val': b['value'],
    }


def encode_parts(tokenizer, init_text: str, fill1: str, event_text: str, fill2: str, query_text: str):
    """Encode writer and query while tracking exact token boundaries for init, G1, event, and G2."""
    # Assemble canonical string identically to native_data.materialize_world
    parts = [init_text]
    if fill1:
        parts.append('\n\n' + fill1)
    parts.append('\n\n' + event_text if fill1 else '\n' + event_text)
    if fill2:
        parts.append('\n\n' + fill2)
    writer_text = ''.join(parts)

    # Exact prefix token lengths (with BOS prepended to writer)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    p_init = init_text
    p_g1 = init_text + ('\n\n' + fill1 if fill1 else '')
    p_rev = p_g1 + ('\n\n' + event_text if fill1 else '\n' + event_text)

    w_ids = bos + tokenizer.encode(writer_text, add_special_tokens=False)
    q_ids = tokenizer.encode(query_text, add_special_tokens=False)
    t_init = len(bos) + len(tokenizer.encode(p_init, add_special_tokens=False))
    t_g1 = len(bos) + len(tokenizer.encode(p_g1, add_special_tokens=False))
    t_rev = len(bos) + len(tokenizer.encode(p_rev, add_special_tokens=False))
    return w_ids, q_ids, {'init_end': t_init, 'g1_end': t_g1, 'rev_end': t_rev, 'writer_len': len(w_ids)}


def build_dataset(out_path: Path, split: str = 'I', loads=(2, 4, 6, 8), delay_grid=None,
                  per_cell: int = 12, seed: int = DEFAULT_SEED):
    tok = load_tokenizer()
    delay_grid = delay_grid or DEFAULT_DELAY_GRID
    pools, _ = load_neutral_pool(POOL_MANIFEST, workspace=ROOT, split_sizes=POOL_SIZES)
    sampler = NeutralSampler(pools[split], tok)
    grammar = native_data.GRAMMARS[split]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cases = 0
    n_worlds = 0
    init_lens = []
    g1_actuals = collections.defaultdict(list)

    with gzip.open(out_path, 'wt', encoding='utf-8') as sink:
        for load in loads:
            for (g1, g2) in delay_grid:
                for idx in range(per_cell):
                    bw = make_base_world(tok, split=split, load=load, g1=g1, g2=g2, index=idx, seed=seed)
                    forbidden = [v for f in bw['facts'] for v in f.values()] + [bw['target_new']]
                    base_int = int(bw['base_id'], 16)
                    fill1 = ''
                    if g1 > 0:
                        fill1, _, _ = sampler.sample(target=g1, slack=48, seed=base_int ^ 0xA11CE, forbidden=forbidden)
                    fill2 = ''
                    if g2 > 0:
                        fill2, _, _ = sampler.sample(target=g2, slack=48, seed=base_int ^ 0xB0B0B, forbidden=forbidden)

                    a_ent, a_attr = bw['target_key']
                    b_ent, b_attr = bw['non_target_key']
                    old_val, new_val, b_val = bw['target_old'], bw['target_new'], bw['non_target_val']
                    all_values = [f['value'] for f in bw['facts']] + [new_val]

                    ev_valid = grammar['event'].format(entity=a_ent, attribute=a_attr, value=new_val)
                    ev_repeat = grammar['event'].format(entity=a_ent, attribute=a_attr, value=old_val)
                    ev_ignored = grammar['ignored'].format(entity=a_ent, attribute=a_attr, value=new_val)
                    q_a = grammar['query'].format(entity=a_ent, attribute=a_attr)
                    q_b = grammar['query'].format(entity=b_ent, attribute=b_attr)

                    facts_full = bw['facts']
                    facts_no_a = [f for f in facts_full if [f['entity'], f['attribute']] != [a_ent, a_attr]]

                    # Render paired F and V from the EXACT same base world & fillers
                    for expr in ('F', 'V'):
                        wid = f"{bw['base_id']}_{expr}"
                        n_worlds += 1
                        init_full = '\n'.join([native_data.INSTRUCTION] + [grammar[expr].format(**f) for f in facts_full])
                        init_no_a = '\n'.join([native_data.INSTRUCTION] + [grammar[expr].format(**f) for f in facts_no_a])

                        specs = [
                            ('valid_update_A', init_full, ev_valid, q_a, new_val, old_val),
                            ('valid_update_B', init_full, ev_valid, q_b, b_val, None),
                            ('ignored_update_A', init_full, ev_ignored, q_a, old_val, new_val),
                            ('ignored_update_B', init_full, ev_ignored, q_b, b_val, None),
                            ('repeat_A', init_full, ev_repeat, q_a, old_val, new_val),
                            ('insert_A', init_no_a, ev_valid, q_a, new_val, None),
                        ]
                        for coord, init_txt, ev_txt, q_txt, gold, lure in specs:
                            w_ids, q_ids, bounds = encode_parts(tok, init_txt, fill1, ev_txt, fill2, q_txt)
                            if coord == 'valid_update_A':
                                init_lens.append(bounds['init_end'])
                                g1_actuals[g1].append(bounds['g1_end'] - bounds['init_end'])
                            cid = hashlib.sha256(f"{wid}\0{coord}".encode()).hexdigest()
                            rec = {
                                'id': cid,
                                'writer_ids': w_ids,
                                'query_ids': q_ids,
                                'gold': gold,
                                'lure': lure,
                                'values': all_values,
                                'meta': {
                                    'world_id': wid,
                                    'base_id': bw['base_id'],
                                    'coordinate': coord,
                                    'load': load,
                                    'g1': g1,
                                    'g2': g2,
                                    'expression': expr,
                                    'split': split,
                                    'target_entity': a_ent,
                                    'target_attribute': a_attr,
                                    'non_target_entity': b_ent,
                                    'non_target_attribute': b_attr,
                                    'bounds': bounds,
                                },
                            }
                            sink.write(json.dumps(rec) + '\n')
                            n_cases += 1

    # Compute SHA-256 freeze manifest
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        'dataset': 'E1-Delayed-v1',
        'file': str(out_path.resolve().relative_to(ROOT.resolve())),
        'sha256': sha,
        'seed': seed,
        'split': split,
        'loads': list(loads),
        'delay_grid': [list(x) for x in delay_grid],
        'per_cell_base_worlds': per_cell,
        'n_worlds': n_worlds,
        'n_cases': n_cases,
        'init_len_min_max': [int(min(init_lens)), int(max(init_lens))],
        'g1_actual_mean': {str(k): round(float(np.mean(v)), 1) for k, v in sorted(g1_actuals.items())},
    }
    mpath = out_path.with_suffix('').with_suffix('.manifest.json')
    mpath.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def summarize_answers(rows: list[dict]) -> dict:
    """Compute decomposed update / retention / stale / reject / joint metrics by regime & (g1, g2)."""
    by_world = collections.defaultdict(dict)
    for r in rows:
        by_world[r['world_id']][r['coordinate']] = r

    def agg_worlds(wids: list[str]) -> dict:
        if not wids:
            return {'n_worlds': 0}
        va_ok, va_stale, vb_ok = [], [], []
        ia_ok, ia_false_ovr, ib_ok = [], [], []
        rep_ok, ins_ok = [], []
        joint_ab, joint_val_ign = [], []
        for wid in wids:
            d = by_world[wid]
            va = d.get('valid_update_A')
            vb = d.get('valid_update_B')
            ia = d.get('ignored_update_A')
            ib = d.get('ignored_update_B')
            rp = d.get('repeat_A')
            ins = d.get('insert_A')
            if va:
                va_ok.append(float(va['lenient']))
                va_stale.append(float(va['hit_lure']))
            if vb:
                vb_ok.append(float(vb['lenient']))
            if ia:
                ia_ok.append(float(ia['lenient']))
                ia_false_ovr.append(float(ia['hit_lure']))
            if ib:
                ib_ok.append(float(ib['lenient']))
            if rp:
                rep_ok.append(float(rp['lenient']))
            if ins:
                ins_ok.append(float(ins['lenient']))
            if va and vb:
                joint_ab.append(float(va['lenient'] and vb['lenient']))
            if va and ia:
                joint_val_ign.append(float(va['lenient'] and ia['lenient']))
        pct = lambda xs: round(100.0 * float(np.mean(xs)), 2) if xs else None
        return {
            'n_worlds': len(wids),
            'valid_A_acc': pct(va_ok),
            'valid_A_stale': pct(va_stale),
            'valid_B_retain': pct(vb_ok),
            'joint_AB': pct(joint_ab),
            'ignored_A_reject': pct(ia_ok),
            'ignored_A_false_overwrite': pct(ia_false_ovr),
            'ignored_B_retain': pct(ib_ok),
            'joint_valid_and_ignored': pct(joint_val_ign),
            'repeat_A_acc': pct(rep_ok),
            'insert_A_acc': pct(ins_ok),
        }

    # Partition worlds by regime
    w_meta = {wid: next(iter(d.values())) for wid, d in by_world.items()}
    in_win = [w for w, m in w_meta.items() if m['g1'] == 0]
    out_win = [w for w, m in w_meta.items() if m['g1'] >= 512]
    out_in4k = [w for w, m in w_meta.items() if 512 <= m['g1'] <= 2048]
    out_4k = [w for w, m in w_meta.items() if m['g1'] >= 4096]

    by_cell = {}
    cells = sorted({(m['g1'], m['g2']) for m in w_meta.values()})
    for g1, g2 in cells:
        wids = [w for w, m in w_meta.items() if m['g1'] == g1 and m['g2'] == g2]
        by_cell[f'G1_{g1}_G2_{g2}'] = agg_worlds(wids)

    by_load_out = {}
    for ld in sorted({m['load'] for m in w_meta.values()}):
        wids = [w for w, m in w_meta.items() if m['g1'] >= 512 and m['load'] == ld]
        by_load_out[f'K{ld}'] = agg_worlds(wids)

    by_expr_out = {}
    for ex in ('F', 'V'):
        wids = [w for w, m in w_meta.items() if m['g1'] >= 512 and m['expression'] == ex]
        by_expr_out[ex] = agg_worlds(wids)

    return {
        'in_window_G1_0': agg_worlds(in_win),
        'out_of_window_G1_ge_512': agg_worlds(out_win),
        'out_of_window_G1_512_2048': agg_worlds(out_in4k),
        'out_of_window_G1_4096': agg_worlds(out_4k),
        'by_delay_cell': by_cell,
        'by_load_out_of_window': by_load_out,
        'by_expr_out_of_window': by_expr_out,
    }


@torch.no_grad()
def eval_model(model_path: str, cases_path: Path, out_dir: Path, max_tokens_per_batch: int = 65536, max_batch: int = 32, cap: int = 24, zero_version_bias: bool = False):
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load
    from steadymem.fair.steadyslot import SteadySlotAttention

    if (out_dir / 'summary.json').exists():
        print('exists', out_dir, flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load(model_path, device='cuda', dtype=torch.float32)
    model.eval()
    if zero_version_bias:
        patched = 0
        for mod in model.modules():
            if isinstance(mod, SteadySlotAttention):
                mod._ablate_mode = 'zero_version_bias'
                patched += 1
        assert patched > 0, 'No SteadySlotAttention layers found for --zero-version-bias'
        print(f'[R6-4 knockout] Disabled B_ver (zero_version_bias) on {patched} SteadySlot layers', flush=True)
    device = next(model.parameters()).device
    _fwd_kw = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}

    cases = [json.loads(line) for line in gzip.open(cases_path, 'rt', encoding='utf-8')]
    groups = collections.defaultdict(list)
    for c in cases:
        groups[len(c['writer_ids']) + len(c['query_ids'])].append(c)

    ans_rows = []
    done = 0
    for length in sorted(groups):
        todo = groups[length]
        bs = max(1, min(max_batch, max_tokens_per_batch // max(1, length)))
        for i in range(0, len(todo), bs):
            block = todo[i:i + bs]
            ids = torch.tensor([c['writer_ids'] + c['query_ids'] for c in block], dtype=torch.long, device=device)
            out = model(input_ids=ids, use_cache=True, **_fwd_kw)
            cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
            toks = [nxt]
            for _ in range(cap - 1):
                if bool((torch.stack(toks, 1) == EOS).any(1).all()):
                    break
                out = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
                toks.append(nxt)
            gen = torch.stack(toks, 1).tolist()
            for c, g in zip(block, gen):
                if EOS in g:
                    g = g[:g.index(EOS) + 1]
                text = dev_decode(g)
                ok = bool(lenient_correct(text, c['gold']))
                lure = c.get('lure')
                hit_lure = bool(lure and (not ok) and lenient_correct(text, lure))
                head = first_line(text).split(' (')[0].strip()
                xt = (not ok) and head in {v.lower() for v in c.get('values', ())}
                m = c['meta']
                ans_rows.append({
                    'id': c['id'],
                    'world_id': m['world_id'],
                    'base_id': m['base_id'],
                    'coordinate': m['coordinate'],
                    'load': m['load'],
                    'g1': m['g1'],
                    'g2': m['g2'],
                    'expression': m['expression'],
                    'gold': c['gold'],
                    'lure': lure,
                    'text': text,
                    'lenient': ok,
                    'hit_lure': hit_lure,
                    'crosstalk': xt,
                })
            done += len(block)
            del ids, out, cache, toks
        if done % 512 < bs or done == len(cases):
            print(f"  [E1-Delayed] {done}/{len(cases)} ({time.time()-t0:.1f}s)", flush=True)

    with (out_dir / 'answers.jsonl').open('w', encoding='utf-8') as f:
        for r in ans_rows:
            f.write(json.dumps(r) + '\n')

    summary = {
        'model': model_path,
        'cases': str(cases_path),
        'zero_version_bias': zero_version_bias,
        'n_cases': len(ans_rows),
        'seconds': round(time.time() - t0, 1),
        **summarize_answers(ans_rows),
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"DONE {model_path} in {summary['seconds']}s | "
          f"G1=0 Joint={summary['in_window_G1_0']['joint_AB']}% (A={summary['in_window_G1_0']['valid_A_acc']}%, B={summary['in_window_G1_0']['valid_B_retain']}%) | "
          f"G1>=512 Joint={summary['out_of_window_G1_ge_512']['joint_AB']}% (A={summary['out_of_window_G1_ge_512']['valid_A_acc']}%, Stale={summary['out_of_window_G1_ge_512']['valid_A_stale']}%, B={summary['out_of_window_G1_ge_512']['valid_B_retain']}%, Rej={summary['out_of_window_G1_ge_512']['ignored_A_reject']}%)",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    pb = sub.add_parser('build')
    pb.add_argument('--out', default=str(ROOT / 'runs/fair/task/delayed_revision.jsonl.gz'))
    pb.add_argument('--split', default='I')
    pb.add_argument('--per-cell', type=int, default=12)
    pb.add_argument('--seed', type=int, default=DEFAULT_SEED)

    pe = sub.add_parser('eval')
    pe.add_argument('--model', required=True)
    pe.add_argument('--cases', default=str(ROOT / 'runs/fair/task/delayed_revision.jsonl.gz'))
    pe.add_argument('--out', required=True)
    pe.add_argument('--max-tokens-per-batch', type=int, default=65536)
    pe.add_argument('--max-batch', type=int, default=32)
    pe.add_argument('--zero-version-bias', action='store_true')

    a = ap.parse_args()
    if a.cmd == 'build':
        build_dataset(Path(a.out), split=a.split, per_cell=a.per_cell, seed=a.seed)
    else:
        eval_model(
            a.model,
            Path(a.cases),
            Path(a.out),
            max_tokens_per_batch=a.max_tokens_per_batch,
            max_batch=a.max_batch,
            zero_version_bias=a.zero_version_bias,
        )


if __name__ == '__main__':
    main()
