"""SHA-partitioned documents and traceable whole-sentence suffix sampling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

from .contracts import file_ref


def load_neutral_pool(manifest: str | Path, *, workspace: str | Path,
                      split_sizes: dict[str, int]) -> tuple[dict, dict]:
    workspace = Path(workspace)
    manifest = Path(manifest)
    bodies = {}
    sources = []
    for item in json.loads(manifest.read_text())['artifacts']:
        if not item.get('training_eligible') or item.get('format') != 'fineweb_rows':
            continue
        source = workspace / item['path']
        ref = file_ref(source)
        if ref['sha256'] != item['sha256']:
            raise ValueError(f'neutral source SHA256 mismatch: {source}')
        sources.append(ref)
        for outer in json.loads(source.read_text())['rows']:
            row = outer.get('row', outer)
            text = row['text']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('invalid neutral document body')
            digest = hashlib.sha256(text.encode()).hexdigest()
            bodies.setdefault(digest, {'id': digest, 'text': text,
                                      'source_path': str(source.resolve()),
                                      'source_row': outer.get('row_idx')})
    if len(bodies) != sum(split_sizes.values()):
        raise ValueError('neutral unique body count differs from fixed split sizes')
    ordered = [bodies[key] for key in sorted(bodies)]
    pools, position = {}, 0
    for split, count in split_sizes.items():
        pools[split] = ordered[position:position + count]
        position += count
    return pools, {'manifest': file_ref(manifest), 'sources': sources,
                   'unique_bodies': len(bodies),
                   'split_document_sha256': {name: [x['id'] for x in docs] for name, docs in pools.items()}}


class NeutralSampler:
    def __init__(self, documents: list[dict], tokenizer):
        from nltk.tokenize import _get_punkt_tokenizer
        self.documents = documents
        self.tokenizer = tokenizer
        self.segmenter = _get_punkt_tokenizer('english')
        self._cache = {}
        for doc in documents:
            if hashlib.sha256(doc['text'].encode()).hexdigest() != doc['id']:
                raise ValueError('neutral document body SHA256 mismatch')

    def _sentences(self, doc: dict) -> list[dict]:
        if doc['id'] not in self._cache:
            sentences = []
            for start, end in self.segmenter.span_tokenize(doc['text']):
                raw = doc['text'][start:end]
                left, right = len(raw) - len(raw.lstrip()), len(raw.rstrip())
                start, end = start + left, start + right
                text = doc['text'][start:end]
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if text and not any(x in {1, 2} for x in ids):
                    sentences.append({'document_sha256': doc['id'], 'start': start,
                                      'end': end, 'text': text, 'token_length_hint': len(ids)})
            self._cache[doc['id']] = sentences
        return self._cache[doc['id']]

    def sample(self, *, target: int, slack: int, seed: int,
               forbidden: list[str]) -> tuple[str, list[dict], list[dict]]:
        if target == 0:
            return '', [], []
        if target < 0 or slack < 0:
            raise ValueError('invalid suffix target/slack')
        rng = random.Random(seed)
        order = list(range(len(self.documents)))
        rng.shuffle(order)
        matcher = (re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(x) for x in forbidden) + r')(?!\w)', re.I)
                   if forbidden else None)
        chosen, texts, proposals = [], [], []
        hint = 0
        for index in order:
            sentences = self._sentences(self.documents[index])
            if not sentences:
                continue
            start = rng.randrange(len(sentences))
            for sentence in sentences[start:]:
                source = {k: v for k, v in sentence.items() if k != 'text'}
                if matcher and matcher.search(sentence['text']):
                    proposals.append({**source, 'decision': 'reject_forbidden_phrase'})
                    continue
                projected = hint + sentence['token_length_hint']
                if projected < target - 4:
                    chosen.append(source)
                    texts.append(sentence['text'])
                    hint = projected
                    proposals.append({**source, 'decision': 'accept'})
                    continue
                candidate = ' '.join(texts + [sentence['text']])
                actual = len(self.tokenizer.encode(candidate, add_special_tokens=False))
                if actual > target + slack:
                    proposals.append({**source, 'decision': 'reject_length', 'actual_candidate_tokens': actual})
                    continue
                chosen.append(source)
                texts.append(sentence['text'])
                hint = actual
                proposals.append({**source, 'decision': 'accept'})
                if actual >= target:
                    return candidate, chosen, proposals
        raise ValueError(f'unable to construct whole-sentence suffix in [{target},{target + slack}]')
