#!/usr/bin/env python3
"""Stage-1 High-Leverage Decision Probes (G1 + G2):
  - Probe G1 (`g1_extrap_8k16k32k.jsonl.gz`): Length-scaling crossover extending T**
    post-revision retention from 8k -> 16k -> 32k (G1=0, G2 in {8192, 16384, 32768},
    K in {2,4,6,8}, identity-aligned F/V, 64 unique worlds per gap = 192 worlds / 576 cases).
  - Probe G2 (`g2_delayed_long_6d.jsonl.gz`): Out-of-window long-range delayed revision
    at G1 in {8192, 16384, 32768}, G2=1024 with complete 6-dimension Retention-Revision matrix:
      (1) Retention (valid_update_B),
      (2) Valid Update + Stale (valid_update_A),
      (3) Ignored Update Rejection + False Overwrite (ignored_update_A),
      (4) Novel Fact Insertion (insert_A),
      (5) Repeated Sequential Update v0 -> G1/2 -> v1 -> G1/2 -> v2 -> G2 (double_update_A),
      (6) Multi-entity interference stratification (K in {2,4,6,8}).
    48 unique worlds per G1 = 144 worlds / 720 cases.

All datasets use blind split 'I' lexicon & neutral pool with disjoint seeds (2026121801 / 2026121802),
zero overlap with dev / T* / T** / delayed_revision, and SHA-256 manifests.
Evaluation runs strictly in fp32+TF32 on the unified production generation path.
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
from scripts.fair.eval_delayed_revision import load_tokenizer, make_base_world

G1_SEED = 2026121801
G2_SEED = 2026121802
G1_OOD_SEED = 2026122001
EOS = 2

# Brand-new out-of-template & out-of-lexicon OOD grammar/vocabulary (R7-8):
# Zero overlap with GRAMMARS/LEXICONS in train, D, I, engineering, or adapt-train-v2.
OOD_INSTRUCTION = (
    'Review the inventory log chronologically. Report only the latest verified entry when queried. '
    'Output solely the requested value, or UNKNOWN if absent.'
)
OOD_GRAMMAR = {
    'F': 'Log entry: the {entity} has {attribute} set to {value}.',
    'V': 'Log entry: {value} is logged under {attribute} for the {entity}.',
    'event': 'Verified revision: the {entity} now records {value} as its updated {attribute}.',
    'ignored': 'Unverified note: someone proposed {value} for the {entity} {attribute}, but the log was left unchanged.',
    'query': '\n\nQuery: State the latest verified {attribute} for the {entity}.\nResponse:',
}
OOD_LEXICON = {
    'labels': 'Alder Birch Flint Garnet Juniper Laurel Maple Quartz'.split(),
    'nouns': 'amulet barrel cabinet chalice lantern locket pitcher trophy'.split(),
    'color': 'burgundy cerulean chestnut flaxen jade mahogany pearl russet sepia slate topaz carmine'.split(),
    'storage location': 'abbey bakery brewery cloister foundry granary greenhouse lighthouse monastery observatory orchard tower'.split(),
}


def build_g1_ood(
    out_path: Path,
    loads=(2, 4, 6, 8),
    gaps=(8192, 16384, 32768),
    per_cell: int = 16,
    seed: int = G1_OOD_SEED,
):
    """Build pre-frozen out-of-template, out-of-lexicon, out-of-filler-domain G1-OOD split (R7-8)."""
    import re as _re

    tok = load_tokenizer()
    # Programmatically verify ZERO lexicon overlap with ALL native splits (train, D, I, engineering)
    existing_words: set[str] = set()
    for sp, lex in native_data.LEXICONS.items():
        for vals in lex.values():
            existing_words.update(w.lower() for w in vals)
    for k, vals in OOD_LEXICON.items():
        overlap = {w.lower() for w in vals} & existing_words
        assert not overlap, f"OOD_LEXICON[{k}] overlaps native lexicons: {overlap}"

    # Verify equal-length value groups under tokenizer for both attributes
    ood_val_groups = {}
    for attr in ('color', 'storage location'):
        g = {}
        for v in OOD_LEXICON[attr]:
            ids = tok.encode(' ' + v, add_special_tokens=False)
            if ids and not any(x in {0, 1, 2} for x in ids):
                g.setdefault(len(ids), []).append(v)
        ood_val_groups[attr] = {n: tuple(vs) for n, vs in g.items() if len(vs) >= 2}
        assert ood_val_groups[attr], f"No eligible OOD value pairs for {attr}"

    # Load out-of-domain literary prose filler (NoLiMa haystack books, completely outside NeutralSampler)
    book_dir = ROOT / 'runs/fair/data/bench2026/nolima/haystack'
    book_files = sorted(book_dir.glob('rand_book_*.txt'))
    assert book_files, f"No haystack book files in {book_dir}"
    raw_paras = []
    for bf in book_files:
        txt = ' '.join(bf.read_text(encoding='utf-8', errors='ignore').split())
        sents = _re.split(r'(?<=[.!?])\s+', txt)
        buf, wcnt = [], 0
        for s in sents:
            s = s.strip()
            if not s:
                continue
            buf.append(s)
            wcnt += len(s.split())
            if wcnt >= 140:
                raw_paras.append(' '.join(buf))
                buf, wcnt = [], 0
        if buf and wcnt >= 40:
            raw_paras.append(' '.join(buf))
    assert len(raw_paras) >= 200, f"Too few OOD filler paragraphs: {len(raw_paras)}"
    para_tok_lens = [len(tok.encode(p, add_special_tokens=False)) for p in raw_paras]

    def sample_ood_filler(target: int, rng_seed: int, forbidden: list[str]) -> str:
        rng_f = random.Random(rng_seed)
        f_re = _re.compile(r'\b(?:' + '|'.join(_re.escape(w) for w in sorted(set(forbidden), key=len, reverse=True)) + r')\b', _re.IGNORECASE)
        order = list(range(len(raw_paras)))
        rng_f.shuffle(order)
        picked = []
        tot_tok = 0
        for idx in order:
            p = raw_paras[idx]
            if f_re.search(p):
                continue
            picked.append(p)
            tot_tok += para_tok_lens[idx] + 2
            if tot_tok >= target:
                break
        # Trim exact token count to within target..target+64
        txt = '\n\n'.join(picked)
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) > target + 32:
            txt = tok.decode(ids[:target], skip_special_tokens=True)
        return txt

    all_entities = [f"{lbl} {noun}" for lbl in OOD_LEXICON['labels'] for noun in OOD_LEXICON['nouns']]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_worlds, n_cases = 0, 0
    len_by_gap = collections.defaultdict(list)

    with gzip.open(out_path, 'wt', encoding='utf-8') as sink:
        for load in loads:
            for g2 in gaps:
                for idx in range(per_cell):
                    bid = hashlib.sha256(f"OOD|{seed}|{load}|0|{g2}|{idx}".encode()).hexdigest()[:16]
                    rng = random.Random(int(bid, 16))
                    ents = rng.sample(all_entities, load // 2)
                    facts = []
                    for ent in ents:
                        for attr in ('color', 'storage location'):
                            cands = [v for vs in ood_val_groups[attr].values() for v in vs]
                            facts.append({'entity': ent, 'attribute': attr, 'value': rng.choice(cands)})
                    target_attr = ('color', 'storage location')[(idx // load) % 2]
                    a_fact = rng.choice([f for f in facts if f['attribute'] == target_attr])
                    others = [f for f in facts if f is not a_fact]
                    rng.shuffle(others)
                    others.insert(idx % load, a_fact)
                    b_fact = rng.choice([f for f in others if f is not a_fact])
                    same_len = next(vs for vs in ood_val_groups[target_attr].values() if a_fact['value'] in vs)
                    new_val = rng.choice([v for v in same_len if v != a_fact['value']])

                    a_ent, a_attr, old_val = a_fact['entity'], a_fact['attribute'], a_fact['value']
                    b_ent, b_attr, b_val = b_fact['entity'], b_fact['attribute'], b_fact['value']
                    all_values = [f['value'] for f in others] + [new_val]
                    forbidden = list(all_values) + [f['entity'] for f in others] + OOD_LEXICON['labels'] + OOD_LEXICON['nouns']
                    fill2 = sample_ood_filler(g2, int(bid, 16) ^ 0xF00D1234, forbidden)

                    ev_valid = OOD_GRAMMAR['event'].format(entity=a_ent, attribute=a_attr, value=new_val)
                    ev_ignored = OOD_GRAMMAR['ignored'].format(entity=a_ent, attribute=a_attr, value=new_val)
                    q_a = OOD_GRAMMAR['query'].format(entity=a_ent, attribute=a_attr)
                    q_b = OOD_GRAMMAR['query'].format(entity=b_ent, attribute=b_attr)

                    for expr in ('F', 'V'):
                        wid = f"g1ood_{bid}_{expr}"
                        n_worlds += 1
                        init_full = '\n'.join([OOD_INSTRUCTION] + [OOD_GRAMMAR[expr].format(**f) for f in others])
                        specs = [
                            ('valid_update_A', [init_full, '\n' + ev_valid, '\n\n' + fill2], q_a, new_val, old_val, None),
                            ('valid_update_B', [init_full, '\n' + ev_valid, '\n\n' + fill2], q_b, b_val, None, None),
                            ('ignored_update_A', [init_full, '\n' + ev_ignored, '\n\n' + fill2], q_a, old_val, new_val, None),
                        ]
                        for coord, parts, q_txt, gold, lure, lure_orig in specs:
                            w_ids, q_ids = encode_writer_query(tok, parts, q_txt)
                            if coord == 'valid_update_A':
                                len_by_gap[g2].append(len(w_ids) + len(q_ids))
                            cid = hashlib.sha256(f"{wid}\0{coord}".encode()).hexdigest()
                            rec = {
                                'id': cid,
                                'writer_ids': w_ids,
                                'query_ids': q_ids,
                                'gold': gold,
                                'lure': lure,
                                'lure_orig': lure_orig,
                                'values': all_values,
                                'meta': {
                                    'world_id': wid,
                                    'base_id': bid,
                                    'coordinate': coord,
                                    'load': load,
                                    'g1': 0,
                                    'g2': g2,
                                    'expression': expr,
                                    'split': 'OOD',
                                },
                            }
                            sink.write(json.dumps(rec) + '\n')
                            n_cases += 1

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        'dataset': 'G1-OOD-Template-Lexicon-Filler',
        'file': str(out_path.resolve().relative_to(ROOT.resolve())),
        'sha256': sha,
        'seed': seed,
        'split': 'OOD',
        'filler_source': [bf.name for bf in book_files],
        'loads': list(loads),
        'gaps': list(gaps),
        'per_cell_base_worlds': per_cell,
        'n_worlds': n_worlds,
        'n_cases': n_cases,
        'mean_total_len_by_gap': {str(k): round(float(np.mean(v)), 1) for k, v in sorted(len_by_gap.items())},
    }
    mpath = out_path.with_suffix('').with_suffix('.manifest.json')
    mpath.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def sample_long_filler(sampler: NeutralSampler, tok, *, target: int, seed: int, forbidden: list[str], chunk_tok: int = 4096) -> str:
    """Construct exact-length neutral filler up to 32k+ by stitching <=4096-tok NeutralSampler draws."""
    if target <= 0:
        return ''
    if target <= chunk_tok:
        txt, _, _ = sampler.sample(target=target, slack=64, seed=seed, forbidden=forbidden)
        return txt
    pieces = []
    remaining = target
    idx = 0
    while remaining > 0:
        ask = min(chunk_tok, remaining)
        if remaining - ask < 512 and remaining <= chunk_tok + 512:
            ask = remaining
        seg, _, _ = sampler.sample(target=ask, slack=64, seed=seed ^ ((idx + 1) * 0x9E3779B9), forbidden=forbidden)
        pieces.append(seg)
        cur_toks = len(tok.encode('\n\n'.join(pieces), add_special_tokens=False))
        remaining = target - cur_toks
        idx += 1
        if remaining <= 48 or idx > 24:
            break
    return '\n\n'.join(pieces)


def pick_third_value(tok, split: str, attr: str, v0: str, v1: str, rng: random.Random) -> str:
    groups = native_data.value_groups(tok, split, attr)
    same_len = next((vals for vals in groups.values() if v0 in vals), [])
    cands = [v for v in same_len if v not in (v0, v1)]
    if not cands:
        all_vals = [v for vals in groups.values() for v in vals]
        cands = [v for v in all_vals if v not in (v0, v1)]
    return rng.choice(cands)


def encode_writer_query(tok, parts: list[str], query_text: str):
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    writer_text = ''.join(parts)
    w_ids = bos + tok.encode(writer_text, add_special_tokens=False)
    q_ids = tok.encode(query_text, add_special_tokens=False)
    return w_ids, q_ids


def build_g1(out_path: Path, split: str = 'I', loads=(2, 4, 6, 8), gaps=(8192, 16384, 32768), per_cell: int = 8, seed: int = G1_SEED):
    tok = load_tokenizer()
    pools, _ = load_neutral_pool(POOL_MANIFEST, workspace=ROOT, split_sizes=POOL_SIZES)
    sampler = NeutralSampler(pools[split], tok)
    grammar = native_data.GRAMMARS[split]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_worlds, n_cases = 0, 0
    len_by_gap = collections.defaultdict(list)

    with gzip.open(out_path, 'wt', encoding='utf-8') as sink:
        for load in loads:
            for g2 in gaps:
                for idx in range(per_cell):
                    bw = make_base_world(tok, split=split, load=load, g1=0, g2=g2, index=idx, seed=seed)
                    forbidden = [v for f in bw['facts'] for v in f.values()] + [bw['target_new']]
                    base_int = int(bw['base_id'], 16)
                    fill2 = sample_long_filler(sampler, tok, target=g2, seed=base_int ^ 0xB0B0B, forbidden=forbidden)

                    a_ent, a_attr = bw['target_key']
                    b_ent, b_attr = bw['non_target_key']
                    old_val, new_val, b_val = bw['target_old'], bw['target_new'], bw['non_target_val']
                    all_values = [f['value'] for f in bw['facts']] + [new_val]

                    ev_valid = grammar['event'].format(entity=a_ent, attribute=a_attr, value=new_val)
                    ev_ignored = grammar['ignored'].format(entity=a_ent, attribute=a_attr, value=new_val)
                    q_a = grammar['query'].format(entity=a_ent, attribute=a_attr)
                    q_b = grammar['query'].format(entity=b_ent, attribute=b_attr)

                    for expr in ('F', 'V'):
                        wid = f"g1_{bw['base_id']}_{expr}"
                        n_worlds += 1
                        init_full = '\n'.join([native_data.INSTRUCTION] + [grammar[expr].format(**f) for f in bw['facts']])
                        specs = [
                            ('valid_update_A', [init_full, '\n' + ev_valid, '\n\n' + fill2], q_a, new_val, old_val, None),
                            ('valid_update_B', [init_full, '\n' + ev_valid, '\n\n' + fill2], q_b, b_val, None, None),
                            ('ignored_update_A', [init_full, '\n' + ev_ignored, '\n\n' + fill2], q_a, old_val, new_val, None),
                        ]
                        for coord, parts, q_txt, gold, lure, lure_orig in specs:
                            w_ids, q_ids = encode_writer_query(tok, parts, q_txt)
                            if coord == 'valid_update_A':
                                len_by_gap[g2].append(len(w_ids) + len(q_ids))
                            cid = hashlib.sha256(f"{wid}\0{coord}".encode()).hexdigest()
                            rec = {
                                'id': cid,
                                'writer_ids': w_ids,
                                'query_ids': q_ids,
                                'gold': gold,
                                'lure': lure,
                                'lure_orig': lure_orig,
                                'values': all_values,
                                'meta': {
                                    'world_id': wid,
                                    'base_id': bw['base_id'],
                                    'coordinate': coord,
                                    'load': load,
                                    'g1': 0,
                                    'g2': g2,
                                    'expression': expr,
                                    'split': split,
                                },
                            }
                            sink.write(json.dumps(rec) + '\n')
                            n_cases += 1

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        'dataset': 'G1-Extrap-8k16k32k',
        'file': str(out_path.resolve().relative_to(ROOT.resolve())),
        'sha256': sha,
        'seed': seed,
        'split': split,
        'loads': list(loads),
        'gaps': list(gaps),
        'per_cell_base_worlds': per_cell,
        'n_worlds': n_worlds,
        'n_cases': n_cases,
        'mean_total_len_by_gap': {str(k): round(float(np.mean(v)), 1) for k, v in sorted(len_by_gap.items())},
    }
    mpath = out_path.with_suffix('').with_suffix('.manifest.json')
    mpath.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def build_g2(out_path: Path, split: str = 'I', loads=(2, 4, 6, 8), delay_grid=((8192, 1024), (16384, 1024), (32768, 1024)), per_cell: int = 6, seed: int = G2_SEED):
    tok = load_tokenizer()
    pools, _ = load_neutral_pool(POOL_MANIFEST, workspace=ROOT, split_sizes=POOL_SIZES)
    sampler = NeutralSampler(pools[split], tok)
    grammar = native_data.GRAMMARS[split]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_worlds, n_cases = 0, 0
    len_by_g1 = collections.defaultdict(list)

    with gzip.open(out_path, 'wt', encoding='utf-8') as sink:
        for load in loads:
            for (g1, g2) in delay_grid:
                for idx in range(per_cell):
                    bw = make_base_world(tok, split=split, load=load, g1=g1, g2=g2, index=idx, seed=seed)
                    base_int = int(bw['base_id'], 16)
                    rng2 = random.Random(base_int ^ 0xD00B1E)
                    a_ent, a_attr = bw['target_key']
                    b_ent, b_attr = bw['non_target_key']
                    v0, v1, b_val = bw['target_old'], bw['target_new'], bw['non_target_val']
                    v2 = pick_third_value(tok, split, a_attr, v0, v1, rng2)

                    forbidden = [v for f in bw['facts'] for v in f.values()] + [v1, v2]
                    half = g1 // 2
                    fill1_a = sample_long_filler(sampler, tok, target=half, seed=base_int ^ 0xA11CE, forbidden=forbidden)
                    fill1_b = sample_long_filler(sampler, tok, target=g1 - half, seed=base_int ^ 0xA22CF, forbidden=forbidden)
                    fill1_full = fill1_a + '\n\n' + fill1_b
                    fill2 = sample_long_filler(sampler, tok, target=g2, seed=base_int ^ 0xB0B0B, forbidden=forbidden)

                    all_values = [f['value'] for f in bw['facts']] + [v1, v2]
                    ev_v1 = grammar['event'].format(entity=a_ent, attribute=a_attr, value=v1)
                    ev_v2 = grammar['event'].format(entity=a_ent, attribute=a_attr, value=v2)
                    ev_ign = grammar['ignored'].format(entity=a_ent, attribute=a_attr, value=v1)
                    q_a = grammar['query'].format(entity=a_ent, attribute=a_attr)
                    q_b = grammar['query'].format(entity=b_ent, attribute=b_attr)

                    facts_full = bw['facts']
                    facts_no_a = [f for f in facts_full if [f['entity'], f['attribute']] != [a_ent, a_attr]]

                    for expr in ('F', 'V'):
                        wid = f"g2_{bw['base_id']}_{expr}"
                        n_worlds += 1
                        init_full = '\n'.join([native_data.INSTRUCTION] + [grammar[expr].format(**f) for f in facts_full])
                        init_no_a = '\n'.join([native_data.INSTRUCTION] + [grammar[expr].format(**f) for f in facts_no_a])
                        specs = [
                            ('valid_update_A', [init_full, '\n\n' + fill1_full, '\n\n' + ev_v1, '\n\n' + fill2], q_a, v1, v0, None),
                            ('valid_update_B', [init_full, '\n\n' + fill1_full, '\n\n' + ev_v1, '\n\n' + fill2], q_b, b_val, None, None),
                            ('ignored_update_A', [init_full, '\n\n' + fill1_full, '\n\n' + ev_ign, '\n\n' + fill2], q_a, v0, v1, None),
                            ('insert_A', [init_no_a, '\n\n' + fill1_full, '\n\n' + ev_v1, '\n\n' + fill2], q_a, v1, None, None),
                            ('double_update_A', [init_full, '\n\n' + fill1_a, '\n\n' + ev_v1, '\n\n' + fill1_b, '\n\n' + ev_v2, '\n\n' + fill2], q_a, v2, v1, v0),
                        ]
                        for coord, parts, q_txt, gold, lure, lure_orig in specs:
                            w_ids, q_ids = encode_writer_query(tok, parts, q_txt)
                            if coord == 'valid_update_A':
                                len_by_g1[g1].append(len(w_ids) + len(q_ids))
                            cid = hashlib.sha256(f"{wid}\0{coord}".encode()).hexdigest()
                            rec = {
                                'id': cid,
                                'writer_ids': w_ids,
                                'query_ids': q_ids,
                                'gold': gold,
                                'lure': lure,
                                'lure_orig': lure_orig,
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
                                },
                            }
                            sink.write(json.dumps(rec) + '\n')
                            n_cases += 1

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        'dataset': 'G2-Delayed-Long-6D',
        'file': str(out_path.resolve().relative_to(ROOT.resolve())),
        'sha256': sha,
        'seed': seed,
        'split': split,
        'loads': list(loads),
        'delay_grid': [list(x) for x in delay_grid],
        'per_cell_base_worlds': per_cell,
        'n_worlds': n_worlds,
        'n_cases': n_cases,
        'mean_total_len_by_g1': {str(k): round(float(np.mean(v)), 1) for k, v in sorted(len_by_g1.items())},
    }
    mpath = out_path.with_suffix('').with_suffix('.manifest.json')
    mpath.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def summarize_probe(rows: list[dict]) -> dict:
    by_world = collections.defaultdict(dict)
    for r in rows:
        by_world[r['world_id']][r['coordinate']] = r

    def agg(wids: list[str]) -> dict:
        if not wids:
            return {'n_worlds': 0}
        va_ok, va_stale, vb_ok = [], [], []
        ia_ok, ia_fovr = [], []
        ins_ok, dbl_ok, dbl_lure_v1, dbl_lure_v0 = [], [], [], []
        j_ab, j_vi = [], []
        for wid in wids:
            d = by_world[wid]
            va = d.get('valid_update_A')
            vb = d.get('valid_update_B')
            ia = d.get('ignored_update_A')
            ins = d.get('insert_A')
            dbl = d.get('double_update_A')
            if va:
                va_ok.append(float(va['lenient']))
                va_stale.append(float(va['hit_lure']))
            if vb:
                vb_ok.append(float(vb['lenient']))
            if ia:
                ia_ok.append(float(ia['lenient']))
                ia_fovr.append(float(ia['hit_lure']))
            if ins:
                ins_ok.append(float(ins['lenient']))
            if dbl:
                dbl_ok.append(float(dbl['lenient']))
                dbl_lure_v1.append(float(dbl['hit_lure']))
                dbl_lure_v0.append(float(dbl.get('hit_lure_orig', False)))
            if va and vb:
                j_ab.append(float(va['lenient'] and vb['lenient']))
            if va and ia:
                j_vi.append(float(va['lenient'] and ia['lenient']))
        pct = lambda xs: round(100.0 * float(np.mean(xs)), 2) if xs else None
        unk_flags = [
            float(first_line(r['text']).strip().upper() == 'UNKNOWN')
            for wid in wids for r in by_world[wid].values()
        ]
        un_pref_flags = [
            float(first_line(r['text']).strip().upper().startswith('UN'))
            for wid in wids for r in by_world[wid].values()
        ]
        out = {
            'n_worlds': len(wids),
            'valid_A_acc': pct(va_ok),
            'valid_A_stale': pct(va_stale),
            'valid_B_retain': pct(vb_ok),
            'joint_AB': pct(j_ab),
            'ignored_A_reject': pct(ia_ok),
            'ignored_A_false_overwrite': pct(ia_fovr),
            'joint_valid_and_ignored': pct(j_vi),
            'unknown_rate': pct(unk_flags),
            'un_prefix_rate': pct(un_pref_flags),
        }
        if ins_ok:
            out['insert_A_acc'] = pct(ins_ok)
        if dbl_ok:
            out['double_update_A_acc'] = pct(dbl_ok)
            out['double_update_stale_v1'] = pct(dbl_lure_v1)
            out['double_update_stale_v0'] = pct(dbl_lure_v0)
        return out

    w_meta = {wid: next(iter(d.values())) for wid, d in by_world.items()}
    cells = sorted({(m['g1'], m['g2']) for m in w_meta.values()})
    by_cell = {f'G1_{g1}_G2_{g2}': agg([w for w, m in w_meta.items() if m['g1'] == g1 and m['g2'] == g2]) for g1, g2 in cells}
    by_load = {f'K{ld}': agg([w for w, m in w_meta.items() if m['load'] == ld]) for ld in sorted({m['load'] for m in w_meta.values()})}
    return {'overall': agg(list(w_meta.keys())), 'by_cell': by_cell, 'by_load': by_load}


@torch.no_grad()
def eval_model(
    model_path: str,
    cases_path: Path,
    out_dir: Path,
    max_tokens_per_batch: int = 36000,
    max_batch: int = 16,
    cap: int = 24,
    hybrid_window: int | None = None,
    hybrid_sink: int = 0,
    zero_version_bias: bool = False,
):
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load
    from steadymem.fair.steadyslot import SteadySlotAttention

    if (out_dir / 'summary.json').exists():
        print('exists', out_dir, flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    model = load(model_path, device='cuda', dtype=torch.float32)
    model.eval()
    if hybrid_window is not None:
        from steadymem.fair.window_patch import apply_hybrid_window_patch
        apply_hybrid_window_patch(model, window_size=int(hybrid_window), sink_tokens=int(hybrid_sink))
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
                lure_orig = c.get('lure_orig')
                hit_lure = bool(lure and (not ok) and lenient_correct(text, lure))
                hit_lure_orig = bool(lure_orig and (not ok) and (not hit_lure) and lenient_correct(text, lure_orig))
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
                    'lure_orig': lure_orig,
                    'text': text,
                    'lenient': ok,
                    'hit_lure': hit_lure,
                    'hit_lure_orig': hit_lure_orig,
                    'crosstalk': xt,
                })
            done += len(block)
            del ids, out, cache, toks
        if length >= 16000:
            torch.cuda.empty_cache()
        if done % 64 < bs or done == len(cases):
            print(f"  [Probe len={length}] {done}/{len(cases)} ({time.time()-t0:.1f}s)", flush=True)

    with (out_dir / 'answers.jsonl').open('w', encoding='utf-8') as f:
        for r in ans_rows:
            f.write(json.dumps(r) + '\n')

    summary = {
        'model': model_path,
        'cases': str(cases_path),
        'hybrid_window': hybrid_window,
        'hybrid_sink': hybrid_sink,
        'zero_version_bias': zero_version_bias,
        'n_cases': len(ans_rows),
        'seconds': round(time.time() - t0, 1),
        **summarize_probe(ans_rows),
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"DONE {model_path} -> {out_dir} in {summary['seconds']}s", flush=True)
    for cell_k, cv in summary['by_cell'].items():
        extra = f" | Dbl={cv['double_update_A_acc']}%" if 'double_update_A_acc' in cv else ''
        print(f"  {cell_k:18s}: Joint={cv['joint_AB']:5.2f}% (A={cv['valid_A_acc']:5.1f}%, Stale={cv['valid_A_stale']:4.1f}%, B={cv['valid_B_retain']:5.1f}%, Rej={cv['ignored_A_reject']:5.1f}%{extra})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('build-g1')
    p1.add_argument('--out', default=str(ROOT / 'runs/fair/task/g1_extrap_8k16k32k.jsonl.gz'))
    p1.add_argument('--per-cell', type=int, default=8)
    p1.add_argument('--seed', type=int, default=G1_SEED)
    p1o = sub.add_parser('build-g1-ood')
    p1o.add_argument('--out', default=str(ROOT / 'runs/fair/task/g1_ood_r7.jsonl.gz'))
    p1o.add_argument('--per-cell', type=int, default=16)
    p1o.add_argument('--seed', type=int, default=G1_OOD_SEED)
    p2 = sub.add_parser('build-g2')
    p2.add_argument('--out', default=str(ROOT / 'runs/fair/task/g2_delayed_long_6d.jsonl.gz'))
    p2.add_argument('--per-cell', type=int, default=6)
    p2.add_argument('--seed', type=int, default=G2_SEED)
    pe = sub.add_parser('eval')
    pe.add_argument('--model', required=True)
    pe.add_argument('--cases', required=True)
    pe.add_argument('--out', required=True)
    pe.add_argument('--max-tokens-per-batch', type=int, default=36000)
    pe.add_argument('--max-batch', type=int, default=16)
    pe.add_argument('--hybrid-window', type=int, default=None)
    pe.add_argument('--hybrid-sink', type=int, default=0)
    pe.add_argument('--zero-version-bias', action='store_true')

    a = ap.parse_args()
    if a.cmd == 'build-g1':
        build_g1(Path(a.out), per_cell=a.per_cell, seed=a.seed)
    elif a.cmd == 'build-g1-ood':
        build_g1_ood(Path(a.out), per_cell=a.per_cell, seed=a.seed)
    elif a.cmd == 'build-g2':
        build_g2(Path(a.out), per_cell=a.per_cell, seed=a.seed)
    else:
        eval_model(
            a.model,
            Path(a.cases),
            Path(a.out),
            max_tokens_per_batch=a.max_tokens_per_batch,
            max_batch=a.max_batch,
            hybrid_window=a.hybrid_window,
            hybrid_sink=a.hybrid_sink,
            zero_version_bias=a.zero_version_bias,
        )


if __name__ == '__main__':
    main()
