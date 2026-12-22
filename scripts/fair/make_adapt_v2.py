#!/usr/bin/env python3
"""Generate multi-grammar, open-lexicon adaptation training bundles (adapt-train-v2.jsonl.gz).

Why v2 exists:
  In the original single-grammar `adapt-train.jsonl.gz`, all 1,200 bundles used only 24 fixed
  answer values and 1 rigid update phrasing. On 132M/314M base LMs (without 1.3B-100B instruction
  priors), EVERY architecture (including full-attention Transformer and KDA-hybrid) memorized the
  single template and scored 0% on dev's unseen value-first / update phrasings.

Anti-leakage guarantee:
  - Strictly disjoint from D (dev) and I (T*) lexicons (programmatically asserted).
  - Strictly disjoint from D (dev) and I (T*) grammar templates (programmatically asserted).
  - Uses ONLY the frozen 'train' neutral text pool (1,200 FineWeb-Edu docs, disjoint from D and I).
  - Identical adaptation set for every single arm in the fair comparison.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from steadymem.research.native_kda_reliability.data import (
    GRAMMARS, INSTRUCTION, LEXICONS, TRAIN_COORDINATES,
)
from steadymem.research.native_kda_reliability.inputs import encode_training_view
from steadymem.research.native_kda_reliability.neutral import NeutralSampler, load_neutral_pool

POOL_MANIFEST = ROOT / 'data/manifests/improvement_training_text_v1.json'
POOL_SIZES = {'train': 1200, 'D': 400, 'I': 400}

# 10 diverse training-only grammars (strictly distinct from D and I)
TRAIN_V2_GRAMMARS = [
    # 0: Original train grammar
    {
        'F': 'The {attribute} of the {entity} is {value}.',
        'V': 'The {entity} is recorded with {value} as its {attribute}.',
        'event': 'An authorized record now gives {value} as the {attribute} of the {entity}.',
        'ignored': 'A proposal to set the {attribute} of the {entity} to {value} was rejected.',
        'neutral': 'The clerical review is complete.',
        'query': '\n\nQuestion: Which {attribute} is currently recorded for the {entity}?\nAnswer:',
    },
    # 1: Value-first + update-at-end
    {
        'F': 'Record entry: {entity} has {attribute} {value}.',
        'V': '{value} is currently listed as the {attribute} of the {entity}.',
        'event': 'Update confirmed: the {attribute} of the {entity} is now {value}.',
        'ignored': 'A request to change the {entity} {attribute} to {value} was denied.',
        'neutral': 'Routine log check finished.',
        'query': '\n\nQuestion: State the current {attribute} of the {entity}.\nAnswer:',
    },
    # 2: Entity-first + passive update
    {
        'F': 'Regarding the {entity}, its {attribute} is {value}.',
        'V': 'Regarding the {entity}, {value} is noted as its {attribute}.',
        'event': 'A verified change updates the {entity} {attribute} to {value}.',
        'ignored': 'An unverified note suggesting {value} for the {entity} {attribute} was ignored.',
        'neutral': 'The audit note was filed.',
        'query': '\n\nQuestion: What {attribute} does the {entity} currently have?\nAnswer:',
    },
    # 3: Colon / structured + value-first update
    {
        'F': 'Item {entity} — {attribute}: {value}.',
        'V': '{value} serves as the recorded {attribute} for the {entity}.',
        'event': 'Official revision: {value} replaces the prior {attribute} of the {entity}.',
        'ignored': 'A draft mentioning {value} as the {attribute} for the {entity} was declined.',
        'neutral': 'Standard inventory sync completed.',
        'query': '\n\nQuestion: Report the active {attribute} for the {entity}.\nAnswer:',
    },
    # 4: Concise + verb-object update
    {
        'F': 'The {entity} currently carries the {attribute} {value}.',
        'V': 'As the {attribute} for the {entity}, the log shows {value}.',
        'event': 'A signed entry switches the {attribute} of the {entity} to {value}.',
        'ignored': 'Someone proposed {value} for the {attribute} of the {entity}, but it was turned down.',
        'neutral': 'No further entries were added during the check.',
        'query': '\n\nQuestion: Find the present {attribute} of the {entity}.\nAnswer:',
    },
    # 5: Ledger phrasing
    {
        'F': 'On the ledger, the {attribute} assigned to the {entity} is {value}.',
        'V': 'On the ledger, {value} is assigned as the {attribute} of the {entity}.',
        'event': 'The ledger was officially amended so the {entity} now has {attribute} {value}.',
        'ignored': 'A pending edit to make the {entity} {attribute} {value} was cancelled.',
        'neutral': 'The ledger backup succeeded.',
        'query': '\n\nQuestion: What is the latest {attribute} on the ledger for the {entity}?\nAnswer:',
    },
    # 6: Registry phrasing
    {
        'F': 'Registry shows the {entity} has {value} for its {attribute}.',
        'V': 'In the registry, {value} is the stored {attribute} for the {entity}.',
        'event': 'Effective immediately, the {attribute} of the {entity} is changed to {value}.',
        'ignored': 'A tentative suggestion of {value} for the {entity} {attribute} was discarded.',
        'neutral': 'Registry maintenance concluded normally.',
        'query': '\n\nQuestion: Identify the current {attribute} for the {entity}.\nAnswer:',
    },
    # 7: Archive phrasing
    {
        'F': 'Catalog note: the {attribute} for the {entity} equals {value}.',
        'V': 'Catalog note: {value} is the {attribute} recorded under the {entity}.',
        'event': 'Approved amendment: assign {value} to the {attribute} of the {entity}.',
        'ignored': 'An informal memo proposing {value} as the {entity} {attribute} was overruled.',
        'neutral': 'Catalog indexing completed without errors.',
        'query': '\n\nQuestion: Name the currently valid {attribute} of the {entity}.\nAnswer:',
    },
]

# Expanded open-lexicon training vocabulary (strictly disjoint from D and I)
TRAIN_V2_LEXICON = {
    'labels': (
        'Acorn Badger Cedar Dolphin Falcon Ginkgo Hazel Jasper '
        'Alder Birch Clover Drake Finch Granite Harbor Maple '
        'Osprey Pebble Quartz Redwood Summit Timber Walnut Aspen'
    ).split(),
    'nouns': (
        'pouch caddy spool canister crate envelope basket trunk '
        'binder folder hamper kettle lantern ledger mallet satchel_v2 '
        'bucket locker_v2 cabinet drawer locker_t rack shelf stool'
    ).replace('satchel_v2', 'toolbox').replace('locker_v2', 'briefcase').replace('locker_t', 'suitcase').split(),
    'color': (
        'black white red blue green yellow orange purple brown gray pink silver '
        'cobalt ochre rust jade ruby pearl slate ash cream snow berry moss '
        'lemon cherry honey lilac mint plum_v2 wine sand brick steel clay pine'
    ).replace('plum_v2', 'grape').split(),
    'storage location': (
        'kitchen office attic cellar garage balcony pantry hallway garden workshop nursery bedroom '
        'closet porch study den barn shed loft_v2 dock pier yard deck cabin_v2 '
        'boiler storeroom laundry greenhouse sunroom entryway diningmudroom veranda_v2 roof'
    ).replace('loft_v2', 'cellarage').replace('cabin_v2', 'boathouse').replace('diningmudroom', 'mudroom').replace('veranda_v2', 'patio').split(),
}


def verify_disjointness():
    forbidden_words = set()
    for sp in ('D', 'I'):
        for vals in LEXICONS[sp].values():
            forbidden_words.update(v.lower() for v in vals)
    for k, vals in TRAIN_V2_LEXICON.items():
        overlap = {v.lower() for v in vals} & forbidden_words
        assert not overlap, f'Lexicon overlap with D/I in {k}: {overlap}'
    forbidden_templates = set()
    for sp in ('D', 'I'):
        forbidden_templates.update(GRAMMARS[sp].values())
    for idx, g in enumerate(TRAIN_V2_GRAMMARS):
        overlap = set(g.values()) & forbidden_templates
        assert not overlap, f'Grammar overlap with D/I in grammar {idx}: {overlap}'


def make_bundle(tokenizer, sampler, load, expression, gap, index, seed):
    identity = json.dumps(['train_v2', seed, load, expression, gap, index], separators=(',', ':'))
    world_id = hashlib.sha256(identity.encode()).hexdigest()
    rng = random.Random(int(world_id, 16))

    grammar = TRAIN_V2_GRAMMARS[rng.randrange(len(TRAIN_V2_GRAMMARS))]
    entities = [f'{l} {n}' for l in TRAIN_V2_LEXICON['labels'] for n in TRAIN_V2_LEXICON['nouns']]
    facts = []
    for entity in rng.sample(entities, load // 2):
        for attribute in ('color', 'storage location'):
            val = rng.choice(TRAIN_V2_LEXICON[attribute])
            facts.append({'entity': entity, 'attribute': attribute, 'value': val})

    target_attribute = ('color', 'storage location')[(index // load) % 2]
    a = rng.choice([f for f in facts if f['attribute'] == target_attribute])
    others = [f for f in facts if f is not a]
    rng.shuffle(others)
    others.insert(index % load, a)
    new_value = rng.choice([v for v in TRAIN_V2_LEXICON[target_attribute] if v != a['value']])
    b_choices = [f for f in others if f is not a]
    b = rng.choice(b_choices)

    forbidden = [v for f in others for v in f.values()] + [new_value]
    suffix, _, _ = sampler.sample(target=gap, slack=28, seed=int(world_id, 16), forbidden=forbidden)

    a_key = (a['entity'], a['attribute'])
    b_key = (b['entity'], b['attribute'])
    fact_map = {(x['entity'], x['attribute']): x['value'] for x in others}

    def event(val):
        return grammar['event'].format(entity=a_key[0], attribute=a_key[1], value=val)

    def history(kept, event_text='', suf=''):
        # Randomly mix F/V per world (or use requested expression)
        lines = [INSTRUCTION] + [grammar[expression].format(**f) for f in kept]
        if event_text:
            lines.append(event_text)
        prefix = '\n'.join(lines)
        return prefix + ('\n\n' + suf if suf else '')

    histories = {
        't0': history(others),
        'neutral_t2': history(others, grammar['neutral'], suffix),
        'repeat_t2': history(others, event(fact_map[a_key]), suffix),
        'update_t2': history(others, event(new_value), suffix),
        'ignored_t2': history(others, grammar['ignored'].format(entity=a_key[0], attribute=a_key[1], value=new_value), suffix),
        'insert_t2': history([x for x in others if (x['entity'], x['attribute']) != a_key], event(new_value), suffix),
        'missing_A': history([x for x in others if (x['entity'], x['attribute']) != a_key], '', suffix),
        'missing_B': history([x for x in others if (x['entity'], x['attribute']) != b_key], event(new_value), suffix),
    }

    views = {}
    for coord in TRAIN_COORDINATES:
        missing = coord.startswith('missing_')
        cond, role = (coord, coord[-1]) if missing else coord.rsplit('_', 1)
        key = a_key if role == 'A' else b_key
        q = grammar['query'].format(entity=key[0], attribute=key[1])
        changed = role == 'A' and cond.startswith(('update_', 'insert_'))
        ans = 'UNKNOWN' if missing else (new_value if changed else fact_map[key])
        views[coord] = encode_training_view(tokenizer, histories[cond], q, ans, max_tokens=4096)

    return {'id': world_id, 'load': load, 'gap': gap, 'expression': expression, 'views': views}


def main():
    verify_disjointness()
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
    pools, _ = load_neutral_pool(POOL_MANIFEST, workspace=ROOT, split_sizes=POOL_SIZES)
    sampler = NeutralSampler(pools['train'], tok)

    loads = (2, 4, 6, 8)
    gaps = (0, 256, 512, 1024, 2048, 3072)
    per_cell = 32  # 4 loads * 2 expr * 6 gaps * 32 = 1,536 bundles
    seed = 2026120301
    out = ROOT / 'runs/fair/task/adapt-train-v2.jsonl.gz'
    n = 0
    with gzip.open(out, 'wt') as sink:
        for load in loads:
            for expr in ('F', 'V'):
                for gap in gaps:
                    for idx in range(per_cell):
                        b = make_bundle(tok, sampler, load, expr, gap, idx, seed)
                        sink.write(json.dumps(b) + '\n')
                        n += 1
    meta = {
        'bundles': n, 'loads': loads, 'gaps': gaps, 'per_cell': per_cell,
        'seed': seed, 'n_grammars': len(TRAIN_V2_GRAMMARS),
        'lexicon_sizes': {k: len(v) for k, v in TRAIN_V2_LEXICON.items()},
        'disjoint_from_D_and_I': True,
    }
    (ROOT / 'runs/fair/task/adapt-train-v2.meta.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
