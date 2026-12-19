"""Content identities and model-visible label boundaries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_ref(path: str | Path) -> dict:
    path = Path(path)
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            size += len(block)
            digest.update(block)
    return {'path': str(path.resolve()), 'bytes': size, 'sha256': digest.hexdigest()}


def load_protocol(path: str | Path, *, expected_sha256: str) -> dict:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('protocol identity differs from frozen content')
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError('protocol must be an object')
    return result


_GOLD_FIELDS = frozenset({
    'answer', 'answers', 'answerable', 'gold', 'gold_answer', 'truth',
    'support', 'supports', 'support_ids', 'supporting_facts', 'category',
    'condition', 'role', 'events', 'expected', 'expected_answer', 'label', 'labels',
    'target', 'targets', 'target_ids', 'answer_ids',
})


def assert_model_visible(payload: Any, *, _path: str = '$') -> None:
    """Reject semantic labels by field, including false/empty labels.

    Ordinary text can contain words such as 'answer'; string matching there
    would incorrectly forbid the generic instructions used by the protocol.
    """
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized = str(key).casefold().replace('-', '_')
            if normalized in _GOLD_FIELDS or normalized.startswith('gold_'):
                raise ValueError(f'Gold field in model input: {_path}.{key}')
            assert_model_visible(value, _path=f'{_path}.{key}')
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            assert_model_visible(value, _path=f'{_path}[{index}]')
