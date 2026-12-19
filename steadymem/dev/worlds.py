"""Generate new Native worlds for the development track (any load, any gap, train views).

Reuses the frozen grammar, lexicons, world construction, neutral sampler and
token encoding; only the load restriction is relaxed (2..8 even) and new seeds
are used, so new data never coincides with the protocol D/I/train worlds.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from pathlib import Path

from steadymem.research.native_kda_reliability import data as native_data
from steadymem.research.native_kda_reliability.data import TRAIN_COORDINATES, materialize_world, value_groups
from steadymem.research.native_kda_reliability.inputs import encode_case, encode_training_view
from steadymem.research.native_kda_reliability.neutral import NeutralSampler, load_neutral_pool

ROOT = Path(__file__).resolve().parents[2]
POOL_MANIFEST = ROOT / 'data/manifests/improvement_training_text_v1.json'
POOL_SIZES = {'train': 1200, 'D': 400, 'I': 400}
DEV_SEEDS = {'train': 2026112510, 'D': 2026112520, 'I': 2026112530}


def make_world_any(tokenizer, *, split, load, expression, gap, index, seed):
    """native_data.make_world with load in {2,4,6,8}; identical logic otherwise."""
    if load not in {2, 4, 6, 8} or expression not in {'F', 'V'}:
        raise ValueError('invalid world cell')
    identity = json.dumps(['dev', split, seed, load, expression, gap, index], separators=(',', ':'))
    world_id = hashlib.sha256(identity.encode()).hexdigest()
    rng = random.Random(int(world_id, 16))
    lexicon = native_data.LEXICONS[split]
    entities = [label + ' ' + noun for label in lexicon['labels'] for noun in lexicon['nouns']]
    facts = []
    for entity in rng.sample(entities, load // 2):
        for attribute in ['color', 'storage location']:
            groups = value_groups(tokenizer, split, attribute)
            choices = [value for values in groups.values() for value in values]
            facts.append({'entity': entity, 'attribute': attribute, 'value': rng.choice(choices)})
    target_attribute = ['color', 'storage location'][(index // load) % 2]
    a = rng.choice([fact for fact in facts if fact['attribute'] == target_attribute])
    others = [fact for fact in facts if fact is not a]
    rng.shuffle(others)
    others.insert(index % load, a)
    groups = value_groups(tokenizer, split, target_attribute)
    same_length = next(values for values in groups.values() if a['value'] in values)
    new_value = rng.choice([value for value in same_length if value != a['value']])
    b_choices = [fact for fact in others if fact is not a]
    if load >= 4:
        same_attribute = (index // (load * 2)) % 2 == 0
        filtered = [f for f in b_choices if (f['attribute'] == target_attribute) == same_attribute]
        b_choices = filtered or b_choices
    b = rng.choice(b_choices)
    return {'id': world_id, 'split': split, 'load': load, 'expression': expression, 'gap': gap,
            'index': index, 'seed': seed, 'facts': others, 'target_key': [a['entity'], a['attribute']],
            'non_target_key': [b['entity'], b['attribute']], 'new_value': new_value}


def _sampler(tokenizer, split):
    pools, _ = load_neutral_pool(POOL_MANIFEST, workspace=ROOT, split_sizes=POOL_SIZES)
    return NeutralSampler(pools[split], tokenizer)


def build(tokenizer, *, split, loads, gaps, per_cell, out, train_views=False, max_tokens=16384, seed=None):
    """Write cases (eval) or 14-view training bundles (train_views=True) to a jsonl.gz file."""
    seed = DEV_SEEDS[split] if seed is None else seed
    sampler = _sampler(tokenizer, split)
    slack = 32 if train_views else 64
    n = 0
    with gzip.open(out, 'wt') as sink:
        for load in loads:
            for expression in ('F', 'V'):
                for gap in gaps:
                    for index in range(per_cell):
                        world = make_world_any(tokenizer, split=split, load=load, expression=expression,
                                               gap=gap, index=index, seed=seed)
                        forbidden = [v for f in world['facts'] for v in f.values()] + [world['new_value']]
                        suffix, _, _ = sampler.sample(target=gap, slack=max(0, slack - 4),
                                                      seed=int(world['id'], 16), forbidden=forbidden)
                        visible, private = materialize_world(world, suffix)
                        writers = {w['id']: w['writer'] for w in visible['writers']}
                        queries = {c['id']: c for c in visible['cases']}
                        values = [f['value'] for f in world['facts']] + [world['new_value']]
                        if train_views:
                            views = {}
                            for name in TRAIN_COORDINATES:
                                c = private['coordinates'][name]; q = queries[c['case_id']]
                                views[name] = encode_training_view(tokenizer, writers[q['writer_id']], q['query'],
                                                                   c['answer'], max_tokens=max_tokens)
                            sink.write(json.dumps({'id': world['id'], 'load': load, 'gap': gap,
                                                   'expression': expression, 'views': views}) + '\n')
                            n += 1
                            continue
                        for name, c in private['coordinates'].items():
                            q = queries[c['case_id']]
                            enc = encode_case(tokenizer, writers[q['writer_id']], q['query'], case_id=c['case_id'])
                            sink.write(json.dumps({'id': c['case_id'], 'writer_ids': enc['writer_ids'],
                                                   'query_ids': enc['query_ids'], 'gold': c['answer'], 'values': values,
                                                   'meta': {'coordinate': name, 'load': load, 'gap': gap,
                                                            'expression': expression, 'world_id': world['id'],
                                                            'split': 'dev-' + split}}) + '\n')
                            n += 1
    return n
