#!/usr/bin/env python3
"""Build zero-leakage multi-grammar delayed-revision adaptation bundles (`adapt-train-delayed-v2.jsonl.gz`).

Reuses the exact 8 diverse training grammars (`TRAIN_V2_GRAMMARS`) and 576-entity / 69-value
open lexicon (`TRAIN_V2_LEXICON`) from `make_adapt_v2.py` (programmatically verified 100%
disjoint from dev `'D'` and blind `'I'`), mixing in-window (`G1=0`) and out-of-window (`G1=512`)
pre-revision distractor spans so models learn the two-stage delayed-revision task format
WITHOUT leaking unseen `'I'` entities, attributes, grammars, or unseen longer delays (`G1=2048/4096`).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('NLTK_DATA', str(ROOT / '.cache/nltk_data'))

from scripts.fair.make_adapt_v2 import (
    POOL_MANIFEST,
    POOL_SIZES,
    TRAIN_V2_GRAMMARS,
    TRAIN_V2_LEXICON,
    verify_disjointness,
)
from steadymem.research.native_kda_reliability.data import INSTRUCTION, TRAIN_COORDINATES
from steadymem.research.native_kda_reliability.inputs import encode_training_view
from steadymem.research.native_kda_reliability.neutral import NeutralSampler, load_neutral_pool
from scripts.fair.eval_delayed_revision import load_tokenizer


def build_delayed_adapt_v2(out_path: Path, n_bundles: int = 1536, seed: int = 2026121277):
    verify_disjointness()
    tok = load_tokenizer()
    pools, _ = load_neutral_pool(POOL_MANIFEST, workspace=ROOT, split_sizes=POOL_SIZES)
    sampler = NeutralSampler(pools['train'], tok)

    entities = [f'{l} {n}' for l in TRAIN_V2_LEXICON['labels'] for n in TRAIN_V2_LEXICON['nouns']]
    delay_pairs = [
        (0, 0), (0, 256), (0, 512), (0, 1024),
        (512, 0), (512, 256), (512, 512), (512, 1024),
    ]
    loads = (2, 4, 6, 8)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with gzip.open(out_path, 'wt', encoding='utf-8') as sink:
        for idx in range(n_bundles):
            load = loads[idx % len(loads)]
            g1, g2 = delay_pairs[(idx // len(loads)) % len(delay_pairs)]
            expr = 'F' if (idx // (len(loads) * len(delay_pairs))) % 2 == 0 else 'V'

            identity = json.dumps(['train_delayed_v2', seed, load, expr, g1, g2, idx], separators=(',', ':'))
            world_id = hashlib.sha256(identity.encode()).hexdigest()
            rng = random.Random(int(world_id, 16))
            grammar = TRAIN_V2_GRAMMARS[rng.randrange(len(TRAIN_V2_GRAMMARS))]

            facts = []
            for ent in rng.sample(entities, load // 2):
                for attr in ('color', 'storage location'):
                    facts.append({'entity': ent, 'attribute': attr, 'value': rng.choice(TRAIN_V2_LEXICON[attr])})
            target_attr = ('color', 'storage location')[(idx // load) % 2]
            a = rng.choice([f for f in facts if f['attribute'] == target_attr])
            others = [f for f in facts if f is not a]
            rng.shuffle(others)
            others.insert(idx % load, a)
            new_val = rng.choice([v for v in TRAIN_V2_LEXICON[target_attr] if v != a['value']])
            b = rng.choice([f for f in others if f is not a])

            a_ent, a_attr, old_val = a['entity'], a['attribute'], a['value']
            b_ent, b_attr, b_val = b['entity'], b['attribute'], b['value']
            forbidden = [v for f in others for v in f.values()] + [new_val]
            wint = int(world_id, 16)
            fill1 = sampler.sample(target=g1, slack=32, seed=wint ^ 0x1111, forbidden=forbidden)[0] if g1 > 0 else ''
            fill2 = sampler.sample(target=g2, slack=32, seed=wint ^ 0x2222, forbidden=forbidden)[0] if g2 > 0 else ''

            without_a = [f for f in others if f is not a]
            without_b = [f for f in others if f is not b]

            def mk_writer(kept, ev_txt='', f1='', f2=''):
                init = '\n'.join([INSTRUCTION] + [grammar[expr].format(**f) for f in kept])
                parts = [init]
                if f1:
                    parts.append('\n\n' + f1)
                if ev_txt:
                    parts.append(('\n\n' if f1 else '\n') + ev_txt)
                if f2:
                    parts.append('\n\n' + f2)
                return ''.join(parts)

            ev_upd = grammar['event'].format(entity=a_ent, attribute=a_attr, value=new_val)
            ev_rep = grammar['event'].format(entity=a_ent, attribute=a_attr, value=old_val)
            ev_ign = grammar['ignored'].format(entity=a_ent, attribute=a_attr, value=new_val)
            ev_neu = grammar['neutral']
            q_a = grammar['query'].format(entity=a_ent, attribute=a_attr)
            q_b = grammar['query'].format(entity=b_ent, attribute=b_attr)

            writers = {
                't0': mk_writer(others),
                'neutral_t2': mk_writer(others, ev_neu, fill1, fill2),
                'repeat_t2': mk_writer(others, ev_rep, fill1, fill2),
                'update_t2': mk_writer(others, ev_upd, fill1, fill2),
                'ignored_t2': mk_writer(others, ev_ign, fill1, fill2),
                'insert_t2': mk_writer(without_a, ev_upd, fill1, fill2),
                'missing_A': mk_writer(without_a, '', fill1, fill2),
                'missing_B': mk_writer(without_b, ev_upd, fill1, fill2),
            }

            views = {}
            for name in TRAIN_COORDINATES:
                missing = name.startswith('missing_')
                cond, role = (name, name[-1]) if missing else name.rsplit('_', 1)
                q = q_a if role == 'A' else q_b
                changed = (role == 'A') and cond.startswith(('update_', 'insert_'))
                ans = 'UNKNOWN' if missing else (new_val if changed else (old_val if role == 'A' else b_val))
                views[name] = encode_training_view(tok, writers[cond], q, ans, max_tokens=4096)

            sink.write(json.dumps({
                'id': world_id, 'load': load, 'g1': g1, 'g2': g2,
                'gap': g1 + g2, 'expression': expr, 'views': views,
            }) + '\n')
            written += 1

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {written} multi-grammar zero-leakage delayed bundles to {out_path} (sha256={sha[:16]}...)")


if __name__ == '__main__':
    build_delayed_adapt_v2(ROOT / 'runs/fair/task/adapt-train-delayed-v2.jsonl.gz')
