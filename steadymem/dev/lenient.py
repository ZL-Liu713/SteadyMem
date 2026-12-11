"""Lenient answer extraction and token decoding shared by development probes.

The frozen protocol scores the complete generation by exact match and counts a
length-capped output as zero. Development probes additionally report a lenient
score: the first line, with a trailing parenthetical removed, must start with
the gold answer tokens. Both are always reported side by side.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
TOKENIZER = WORKSPACE / 'models/KDA-Sigmoid-1.3B-100B/tokenizer.json'
EOS = 2


@lru_cache(maxsize=1)
def _inverse_vocab():
    vocab = json.loads(TOKENIZER.read_text())['model']['vocab']
    return {index: piece for piece, index in vocab.items()}


def decode(ids) -> str:
    inv = _inverse_vocab()
    out = bytearray()
    for token in ids:
        if token == EOS:
            break
        piece = inv.get(token, '')
        match = re.fullmatch(r'<0x([0-9A-F]{2})>', piece)
        out += bytes([int(match.group(1), 16)]) if match else piece.replace('▁', ' ').encode()
    return out.decode('utf-8', 'replace').lstrip(' ')


def _norm(text: str) -> str:
    return text.strip().strip('.').strip().lower()


def first_line(prediction: str) -> str:
    return _norm(prediction.split('\n')[0])


def lenient_correct(prediction: str, gold: str) -> bool:
    line = first_line(prediction)
    target = _norm(gold)
    if not line:
        return False
    head = re.sub(r'\s*\(.*$', '', line).strip().rstrip('.,;:!').strip()
    words = [w.strip('.,;:!') for w in line.split()]
    return head == target or words[:len(target.split())] == target.split()


def strict_correct(prediction: str, gold: str, capped: bool) -> bool:
    return (not capped) and _norm(prediction) == _norm(gold)
