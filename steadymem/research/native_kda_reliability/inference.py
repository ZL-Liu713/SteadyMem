"""Complete native greedy generation from isolated S+conv+offset memories."""
from __future__ import annotations

import copy
import json

import torch


def _map(value, function):
    if isinstance(value, torch.Tensor):
        return function(value)
    if isinstance(value, dict):
        return {key: _map(item, function) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map(item, function) for item in value)
    if isinstance(value, list):
        return [_map(item, function) for item in value]
    return copy.deepcopy(value)


def clone_cache(cache):
    result = type(cache)(seen_tokens=cache._seen_tokens)
    result.states = _map(cache.states, lambda value: value.detach().clone())
    return result


def select_cache(cache, indices):
    result = type(cache)(seen_tokens=cache._seen_tokens)
    per_device = {}

    def select(value):
        if value.device not in per_device:
            per_device[value.device] = torch.as_tensor(indices, dtype=torch.long, device=value.device)
        return value.detach().index_select(0, per_device[value.device])

    result.states = _map(cache.states, select)
    return result


def cache_inventory(cache, *, request_metadata=None) -> dict:
    tensors = []

    def describe(value):
        tensors.append(value)
        return {'shape': list(value.shape), 'dtype': str(value.dtype),
                'bytes': value.numel() * value.element_size()}

    header = {'seen_tokens': cache._seen_tokens,
              'states': _map(cache.states, describe),
              'request_metadata': request_metadata}
    tensor_bytes = sum(value.numel() * value.element_size() for value in tensors)
    metadata_bytes = len(json.dumps(header, sort_keys=True, separators=(',', ':')).encode())
    requests = int(tensors[0].shape[0]) if tensors else 0
    total = tensor_bytes + metadata_bytes
    return {'tensor_bytes': tensor_bytes, 'metadata_bytes': metadata_bytes,
            'total_bytes': total, 'requests': requests,
            'bytes_per_request': total / requests if requests else None,
            'format': 'actual tensor dtype bytes plus complete UTF8 inventory/metadata; peak allocator memory separate',
            'tensors': len(tensors)}


@torch.no_grad()
def write_tokens(model, input_ids: torch.Tensor, *, initial_cache=None, policy='native'):
    if input_ids.ndim != 2 or min(input_ids.shape) <= 0 or input_ids.dtype != torch.long:
        raise ValueError('nonempty unpadded [batch,tokens] native IDs required')
    if policy != 'native' and not getattr(model, '_native_gate_adapter_installed', False):
        raise ValueError('suffix diagnostics require the admitted native adapter')
    result = model(input_ids, past_key_values=initial_cache, use_cache=True,
                   native_writer_mask=True, native_suffix_policy=policy, logits_to_keep=1)
    if result.past_key_values is None:
        raise ValueError('writer did not return complete recurrent cache')
    return result.past_key_values


@torch.no_grad()
def write_stream(model,input_ids: torch.Tensor,*,segment_tokens: int,initial_cache=None,policy='native'):
    if type(segment_tokens) is not int or segment_tokens <= 0:
        raise ValueError('positive physical writer segment length required')
    if input_ids.ndim != 2 or min(input_ids.shape) <= 0 or input_ids.dtype != torch.long:
        raise ValueError('nonempty unpadded native writer IDs required')
    cache=initial_cache
    for begin in range(0,input_ids.shape[1],segment_tokens):
        cache=write_tokens(model,input_ids[:,begin:begin+segment_tokens],initial_cache=cache,policy=policy)
    return cache


@torch.no_grad()
def generate_from_cache(model, writer_cache, query_ids: torch.Tensor, *,
                         max_new_tokens: int, capture_first_logits=False) -> dict:
    if query_ids.ndim != 2 or min(query_ids.shape) <= 0 or query_ids.dtype != torch.long:
        raise ValueError('nonempty unpadded [batch,query_tokens] native IDs required')
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError('positive generation cap required')
    batch = query_ids.shape[0]
    cache = clone_cache(writer_cache)
    result = model(query_ids, past_key_values=cache, use_cache=True,
                   native_writer_mask=None, native_suffix_policy='native', logits_to_keep=1)
    logits = result.logits[:, -1].float()
    first = logits.detach().clone() if capture_first_logits else None
    sequences = [{'output_ids': [], 'stop_reason': 'length'} for _ in range(batch)]
    active = torch.arange(batch, device=query_ids.device)
    forward_calls, forward_tokens = 1, query_ids.numel()
    for step in range(max_new_tokens):
        next_ids = logits.argmax(-1)
        for global_index, token in zip(active.tolist(), next_ids.tolist()):
            sequences[global_index]['output_ids'].append(token)
            if token == 2:
                sequences[global_index]['stop_reason'] = 'eos'
        keep = (next_ids != 2).nonzero(as_tuple=False).flatten()
        if keep.numel() == 0 or step + 1 == max_new_tokens:
            break
        cache = result.past_key_values
        if keep.numel() != active.numel():
            cache = select_cache(cache, keep)
            active = active.index_select(0, keep)
            next_ids = next_ids.index_select(0, keep)
        result = model(next_ids[:, None], past_key_values=cache, use_cache=True,
                       native_writer_mask=None, native_suffix_policy='native', logits_to_keep=1)
        logits = result.logits[:, -1].float()
        forward_calls += 1
        forward_tokens += next_ids.numel()
    output = {'sequences': sequences, 'forward_calls': forward_calls,
              'forward_tokens': forward_tokens,
              'generated_tokens': sum(len(row['output_ids']) for row in sequences)}
    if capture_first_logits:
        output['first_logits'] = first
    return output
