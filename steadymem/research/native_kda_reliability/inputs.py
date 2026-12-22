"""Exact EOS2 and writer/query/answer token boundaries; no silent truncation."""
from __future__ import annotations

from .contracts import assert_model_visible


def _ordinary_ids(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if any(token in {1, 2} for token in ids):
        raise ValueError('special document token present in source text')
    return ids


def _require_prefix(prefix: list[int], full: list[int], name: str) -> None:
    if full[:len(prefix)] != prefix:
        raise ValueError(f'unstable {name} token boundary; cannot stream exact full prompt')


def encode_case(tokenizer, writer: str, query: str, *, case_id: str) -> dict:
    if tokenizer.eos_token_id != 2:
        raise ValueError('native protocol requires tokenizer EOS2')
    writer_ids = _ordinary_ids(tokenizer, writer)
    joint = _ordinary_ids(tokenizer, writer + query)
    _require_prefix(writer_ids, joint, 'writer/query')
    result = {'id': case_id, 'writer': writer, 'query': query,
              'writer_ids': [2] + writer_ids, 'query_ids': joint[len(writer_ids):]}
    assert_model_visible(result)
    return result


def encode_training_view(tokenizer, writer: str, query: str, answer: str,
                         *, max_tokens: int) -> dict:
    if not answer or answer != answer.strip():
        raise ValueError('training answer must be nonempty and canonical')
    case = encode_case(tokenizer, writer, query, case_id='offline-training-view')
    prefix = case['writer_ids'] + case['query_ids']
    full = [2] + _ordinary_ids(tokenizer, writer + query + ' ' + answer)
    _require_prefix(prefix, full, 'query/answer')
    full.append(2)
    if len(full) > max_tokens:
        raise ValueError(f'training length {len(full)} exceeds limit {max_tokens}')
    writer_length = len(case['writer_ids'])
    return {'input_ids': full,
            'labels': [-100] * len(prefix) + full[len(prefix):],
            'writer_mask': [True] * writer_length + [False] * (len(full) - writer_length)}
