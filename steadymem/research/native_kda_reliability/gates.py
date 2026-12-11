"""Writer-only calibration at the author's actual log-alpha/beta boundary."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import math
import sys
from types import MethodType

import torch
from torch import nn


def _select(mask, original, changed):
    if mask is None or mask is False:
        return original
    if mask is True:
        return changed
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != tuple(original.shape[:2]):
        raise ValueError('writer mask must be bool [batch,tokens] or explicit True/None')
    return torch.where(mask.reshape(*mask.shape, *([1] * (original.ndim - 2))), changed, original)


class GateCalibration(nn.Module):
    def __init__(self, layers: int, heads: int):
        super().__init__()
        self.delta_a = nn.Parameter(torch.zeros(layers, heads, dtype=torch.float32))
        self.delta_b = nn.Parameter(torch.zeros(layers, heads, dtype=torch.float32))

    def log_gate(self, g, *, layer, writer_mask):
        if writer_mask is None or writer_mask is False:
            return g
        changed = g * self.delta_a[layer].exp().view(1, 1, -1, 1)
        return _select(writer_mask, g, changed)

    def beta_logits(self, beta, *, layer, writer_mask):
        if writer_mask is None or writer_mask is False:
            return beta
        changed = beta + self.delta_b[layer].view(1, 1, -1)
        return _select(writer_mask, beta, changed)

    def adjust(self, g, beta, *, layer, writer_mask):
        return (self.log_gate(g, layer=layer, writer_mask=writer_mask),
                self.beta_logits(beta, layer=layer, writer_mask=writer_mask))

    @torch.no_grad()
    def project_(self):
        a = self.delta_a.clamp(math.log(.5), math.log(2))
        b = self.delta_b.clamp(-2, 2)
        result = {'delta_a_projected': int(self.delta_a.ne(a).sum().item()),
                  'delta_b_projected': int(self.delta_b.ne(b).sum().item())}
        self.delta_a.copy_(a); self.delta_b.copy_(b)
        return result


@dataclass(frozen=True)
class _Frame:
    attention: nn.Module
    layer: int
    calibration: GateCalibration | None
    writer_mask: object
    policy: str


_FRAME = ContextVar('steadymem_native_gate_frame', default=None)


def _intercept_module(module):
    original = module.compute_gate
    if getattr(original, '_steadymem_native_intercept', False):
        return

    def compute_gate(*args, **kwargs):
        sign, g = original(*args, **kwargs)
        frame = _FRAME.get()
        if frame is None:
            return sign, g
        if sign is not None:
            raise ValueError('native unsigned calibration cannot modify signed CKDA')
        if frame.calibration is not None:
            g = frame.calibration.log_gate(g, layer=frame.layer, writer_mask=frame.writer_mask)
        if frame.policy in {'alpha1', 'both'}:
            g = torch.zeros_like(g)
        return sign, g

    compute_gate._steadymem_native_intercept = True
    module.compute_gate = compute_gate


def install_gate_adapter(model, *, trainable: bool):
    """Add calibration parameters or just diagnostic hooks, never edit sources.

    The mask/policy are explicit forward kwargs saved by non-reentrant gradient
    checkpointing, so recomputation does not depend on a mutable phase flag.
    None disables calibration for queries. A diagnostic policy applies only to
    the particular suffix forward that explicitly supplies it.
    """
    if getattr(model, '_native_gate_adapter_installed', False):
        raise ValueError('native gate adapter already installed')
    layers = model.model.layers
    heads = layers[0].attn.num_v_heads
    for layer in layers:
        attention = layer.attn
        if attention.gate != 'sigmoid' or attention.allow_neg_eigval:
            raise ValueError('native calibration supports unsigned sigmoid KDA only')
        if attention.num_heads != heads or attention.num_v_heads != heads:
            raise ValueError('native gate head geometry differs from protocol')
    calibration = None
    if trainable:
        calibration = GateCalibration(len(layers), heads).to(next(model.parameters()).device)
        model.add_module('native_gate_calibration', calibration)
    handles = []
    for index, layer in enumerate(layers):
        attention = layer.attn
        _intercept_module(sys.modules[type(attention).__module__])
        original = attention.forward

        def forward(self, *args, _original=original, _index=index, **kwargs):
            mask = kwargs.pop('native_writer_mask', None)
            policy = kwargs.pop('native_suffix_policy', 'native')
            if policy not in {'native', 'alpha1', 'beta0', 'both'}:
                raise ValueError('unknown native suffix diagnostic')
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            if isinstance(mask, torch.Tensor) and (mask.dtype != torch.bool or tuple(mask.shape) != tuple(hidden.shape[:2])):
                raise ValueError('writer mask shape/dtype mismatch')
            active = (calibration is not None and mask is not None and mask is not False) or policy != 'native'
            frame = _Frame(self, _index, calibration, mask, policy) if active else None
            token = _FRAME.set(frame)
            try:
                return _original(*args, **kwargs)
            finally:
                _FRAME.reset(token)

        def beta_hook(owner, args, output, _attention=attention):
            frame = _FRAME.get()
            if frame is None or frame.attention is not _attention:
                return output
            if frame.calibration is not None:
                output = frame.calibration.beta_logits(output, layer=frame.layer, writer_mask=frame.writer_mask)
            if frame.policy in {'beta0', 'both'}:
                output = torch.full_like(output, -torch.inf)
            return output

        attention.forward = MethodType(forward, attention)
        handles.append(attention.b_proj.register_forward_hook(beta_hook))
    model._native_gate_adapter_installed = True
    model._native_gate_adapter_handles = handles
    return calibration
