"""Controlled histories with separate model-visible inputs and private labels."""
from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache

from .contracts import assert_model_visible


INSTRUCTION = ('Read the records in order. Use the current approved value when asked. '
               'Answer with only that value. If the requested information is absent, answer UNKNOWN.')

# Each split has its own initial, event and query wording, frozen before any
# model execution. F/V change initial fact order within the sentence, not roles.
GRAMMARS = {
    'engineering': {
        'F': 'Bench record: the {attribute} of the {entity} is {value}.',
        'V': 'Bench record: {value} is the {attribute} of the {entity}.',
        'event': 'The approved bench record now assigns {value} as the {attribute} of the {entity}.',
        'ignored': 'A bench proposal to use {value} as the {attribute} of the {entity} was rejected.',
        'neutral': 'The bench paperwork review is finished.',
        'query': '\n\nQuestion: What is the current {attribute} of the {entity}?\nAnswer:',
    },
    'train': {
        'F': 'The {attribute} of the {entity} is {value}.',
        'V': 'The {entity} is recorded with {value} as its {attribute}.',
        'event': 'An authorized record now gives {value} as the {attribute} of the {entity}.',
        'ignored': 'A proposal to set the {attribute} of the {entity} to {value} was rejected.',
        'neutral': 'The clerical review is complete.',
        'query': '\n\nQuestion: Which {attribute} is currently recorded for the {entity}?\nAnswer:',
    },
    'D': {
        'F': 'For the {entity}, the {attribute} is {value}.',
        'V': 'For the {entity}, {value} is the registered {attribute}.',
        'event': 'The approved record now sets the {attribute} of the {entity} to {value}.',
        'ignored': "The suggested {value} for the {entity}'s {attribute} was not approved.",
        'neutral': 'The filing review has concluded.',
        'query': '\n\nQuestion: Give the current {attribute} recorded for the {entity}.\nAnswer:',
    },
    'I': {
        'F': 'The file states that the {attribute} of the {entity} is {value}.',
        'V': 'The file lists the {entity} with {value} for its {attribute}.',
        'event': 'After approval, the {entity} has {value} as its current {attribute}.',
        'ignored': 'An unapproved suggestion mentioned {value} as the {attribute} of the {entity}; no record changed.',
        'neutral': 'The administrative check has ended.',
        'query': "\n\nQuestion: According to the record, what is the {entity}'s current {attribute}?\nAnswer:",
    },
}

_FINAL = ('t0', 'neutral_t2', 'repeat_t2', 'update_t2', 'ignored_t2', 'insert_t2')
TRAIN_COORDINATES = tuple(f'{condition}_{role}' for condition in _FINAL for role in ('A', 'B')) + ('missing_A', 'missing_B')
COORDINATES = (TRAIN_COORDINATES[:-2]
               + tuple(f'{condition}_{role}' for condition in ('repeat_t1', 'update_t1', 'insert_t1') for role in ('A', 'B'))
               + TRAIN_COORDINATES[-2:])

LEXICONS = {
    'train': {
        'labels': 'Acorn Badger Cedar Dolphin Falcon Ginkgo Hazel Jasper'.split(),
        'nouns': 'pouch caddy spool canister crate envelope basket trunk'.split(),
        'color': 'black white red blue green yellow orange purple brown gray pink silver'.split(),
        'storage location': 'kitchen office attic cellar garage balcony pantry hallway garden workshop nursery bedroom'.split(),
    },
    'D': {
        'labels': 'Kepler Lumen Mistral Nimbus Orion Plover Quasar Raven'.split(),
        'nouns': 'case drum satchel bin tube locker packet chest'.split(),
        'color': 'cyan magenta teal maroon navy olive coral beige ivory lime gold violet'.split(),
        'storage location': 'library lobby hangar studio bunker cabin depot alcove chapel veranda corridor courtyard'.split(),
    },
    'I': {
        'labels': 'Saffron Tundra Umber Vesper Willow Xenon Yarrow Zephyr'.split(),
        'nouns': 'box carton capsule tote vessel container bottle parcel'.split(),
        'color': 'crimson indigo turquoise lavender amber scarlet khaki bronze plum peach aqua charcoal'.split(),
        'storage location': 'museum theater station pavilion gallery warehouse conservatory basement terrace vestibule parlor laboratory'.split(),
    },
    'engineering': {
        'labels': 'Atlas Bison Comet Dingo Egret Fjord Gull Heron'.split(),
        'nouns': 'bundle package sleeve pail tray flask tin pod'.split(),
        'color': 'copper mint azure tan salmon ochre lilac mauve cream rose emerald vermilion'.split(),
        'storage location': 'atrium loft foyer vault lodge dormitory armory rotunda annex silo crypt portico'.split(),
    },
}


@lru_cache(maxsize=32)
def value_groups(tokenizer, split: str, attribute: str) -> dict[int, tuple[str, ...]]:
    groups = {}
    for value in LEXICONS[split][attribute]:
        ids = tokenizer.encode(' ' + value, add_special_tokens=False)
        if not ids or any(x in {0, 1, 2} for x in ids):
            continue
        groups.setdefault(len(ids), []).append(value)
    # Eligibility depends solely on tokenizer and existence of a different
    # equal-length value; never on model correctness.
    result = {n: tuple(values) for n, values in groups.items() if len(values) >= 2}
    if not result:
        raise ValueError(f'no eligible value pairs for {split}/{attribute}')
    return result


def make_world(tokenizer, *, split: str, load: int, expression: str,
               gap: int, index: int, seed: int) -> dict:
    if load not in {2, 8} or expression not in {'F', 'V'} or split not in LEXICONS:
        raise ValueError('invalid native world cell')
    identity = json.dumps([split, seed, load, expression, gap, index], separators=(',', ':'))
    world_id = hashlib.sha256(identity.encode()).hexdigest()
    rng = random.Random(int(world_id, 16))
    lexicon = LEXICONS[split]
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
    # B is selected from unchanged facts after constructing the history and
    # target update, independently of any model response. It is private and
    # never identifies a protected fact to the writer.
    b_choices = [fact for fact in others if fact is not a]
    if load == 8:
        same_attribute = (index // (load * 2)) % 2 == 0
        b_choices = [fact for fact in b_choices
                     if (fact['attribute'] == target_attribute) == same_attribute]
    b = rng.choice(b_choices)
    return {'id': world_id, 'split': split, 'load': load, 'expression': expression,
            'gap': gap, 'index': index, 'seed': seed, 'facts': others,
            'target_key': [a['entity'], a['attribute']],
            'non_target_key': [b['entity'], b['attribute']], 'new_value': new_value}


def materialize_world(world: dict, neutral_suffix: str) -> tuple[dict, dict]:
    grammar = GRAMMARS[world['split']]
    facts = world['facts']
    fact_map = {(x['entity'], x['attribute']): x['value'] for x in facts}
    if len(fact_map) != len(facts):
        raise ValueError('duplicate initial fact key')
    a, b = tuple(world['target_key']), tuple(world['non_target_key'])
    if a == b or a not in fact_map or b not in fact_map:
        raise ValueError('target/non-target keys must be distinct supported facts')
    if world['new_value'] == fact_map[a]:
        raise ValueError('a legal update must change its value')
    if neutral_suffix != neutral_suffix.strip():
        raise ValueError('suffix must contain canonical whole sentences without outer whitespace')

    def event(value):
        return grammar['event'].format(entity=a[0], attribute=a[1], value=value)

    def history(kept, event_text='', suffix=''):
        lines = [INSTRUCTION] + [grammar[world['expression']].format(**fact) for fact in kept]
        if event_text:
            lines.append(event_text)
        prefix = '\n'.join(lines)
        return prefix + ('\n\n' + suffix if suffix else ''), prefix

    histories = {'t0': history(facts)}
    histories['neutral_t2'] = history(facts, grammar['neutral'], neutral_suffix)
    for condition, value in [('repeat', fact_map[a]), ('update', world['new_value'])]:
        histories[condition + '_t1'] = history(facts, event(value))
        histories[condition + '_t2'] = history(facts, event(value), neutral_suffix)
    histories['ignored_t2'] = history(facts, grammar['ignored'].format(
        entity=a[0], attribute=a[1], value=world['new_value']), neutral_suffix)
    without_a = [x for x in facts if (x['entity'], x['attribute']) != a]
    without_b = [x for x in facts if (x['entity'], x['attribute']) != b]
    histories['insert_t1'] = history(without_a, event(world['new_value']))
    histories['insert_t2'] = history(without_a, event(world['new_value']), neutral_suffix)
    # Both missing mirrors start from update-t2, deleting every support for
    # just the asked key; the other facts and exact suffix remain unchanged.
    histories['missing_A'] = history(without_a, '', neutral_suffix)
    histories['missing_B'] = history(without_b, event(world['new_value']), neutral_suffix)

    writers, cases, coordinates = {}, [], {}
    for coordinate in COORDINATES:
        missing = coordinate.startswith('missing_')
        condition, role = (coordinate, coordinate[-1]) if missing else coordinate.rsplit('_', 1)
        writer, prefix = histories[condition]
        writer_id = hashlib.sha256(writer.encode()).hexdigest()
        writers[writer_id] = {'id': writer_id, 'writer': writer}
        key = a if role == 'A' else b
        query = grammar['query'].format(entity=key[0], attribute=key[1])
        case_id = hashlib.sha256((world['id'] + '\0' + coordinate).encode()).hexdigest()
        cases.append({'id': case_id, 'writer_id': writer_id, 'query': query})
        changed = role == 'A' and condition.startswith(('update_', 'insert_'))
        answer = 'UNKNOWN' if missing else world['new_value'] if changed else fact_map[key]
        coordinates[coordinate] = {'case_id': case_id, 'writer_id': writer_id,
                                   'key': list(key), 'answer': answer, 'event_prefix': prefix}
    visible = {'writers': list(writers.values()), 'cases': cases}
    assert_model_visible(visible)
    return visible, {'world_id': world['id'], 'source_world': world,
                     'neutral_suffix': neutral_suffix, 'coordinates': coordinates}
