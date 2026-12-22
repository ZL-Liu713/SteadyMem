"""Matched full-answer CE and current-step counterfactual retention training."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .data import TRAIN_COORDINATES
from .gates import install_gate_adapter


ARMS = ('CE-full', 'CE-gate', 'CF-gate')
KEEP_REFERENCES = {
    'neutral_t2_B': 't0_B', 'repeat_t2_B': 't0_B', 'update_t2_B': 't0_B',
    'ignored_t2_B': 't0_B', 'insert_t2_B': 't0_B',
    'neutral_t2_A': 't0_A', 'repeat_t2_A': 't0_A', 'ignored_t2_A': 't0_A',
}


def configure_trainable(model, arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError('unknown native training arm')
    if getattr(model, '_native_gate_adapter_installed', False):
        raise ValueError('each training arm requires a fresh unmodified parent model')
    for parameter in model.parameters():
        parameter.requires_grad_(arm == 'CE-full')
    install_gate_adapter(model, trainable=arm != 'CE-full')
    return {'arm': arm, 'trainable_tensors': sum(p.requires_grad for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def make_optimizer(model, arm: str):
    if arm not in ARMS:
        raise ValueError('unknown native training arm')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError('no trainable parameters')
    return torch.optim.AdamW(parameters, lr=3e-6 if arm == 'CE-full' else 1e-3,
                            betas=(.9, .95), eps=1e-8,
                            weight_decay=.1 if arm == 'CE-full' else 0.,
                            foreach=False, fused=False)


def schedule_lr(step: int, peak: float, *, total_steps: int = 256, warmup: int = 16) -> float:
    if type(step) is not int or not 1 <= step <= total_steps or not 0 < warmup < total_steps:
        raise ValueError('step outside fixed learning-rate schedule')
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total_steps - warmup)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))


def teacher_forced_answer(model, encoded: dict) -> dict:
    labels = encoded['labels']
    positions = [index for index, token in enumerate(labels) if token != -100]
    if (not positions or positions[0] == 0 or positions != list(range(positions[0], len(labels)))
            or labels[-1] != 2 or len(encoded['input_ids']) != len(labels)
            or len(encoded['writer_mask']) != len(labels)):
        raise ValueError('complete contiguous answer and EOS supervision required')
    device = next(model.parameters()).device
    ids = torch.tensor([encoded['input_ids']], dtype=torch.long, device=device)
    mask = torch.tensor([encoded['writer_mask']], dtype=torch.bool, device=device)
    targets = torch.tensor(labels[positions[0]:], dtype=torch.long, device=device)
    # Include the token immediately before the first answer, whose logit
    # predicts it. The last EOS-input logit is unused in next-token CE.
    outputs = model(ids, use_cache=False, native_writer_mask=mask,
                    logits_to_keep=targets.numel() + 1)
    if outputs.logits.shape != (1, targets.numel() + 1, model.config.vocab_size):
        raise ValueError('full-vocabulary complete answer logits required')
    logits = outputs.logits[0, :-1].float()
    return {'logits': logits, 'targets': targets, 'ce': F.cross_entropy(logits, targets)}


def retention_kl(reference_logp: torch.Tensor, current_logits: torch.Tensor) -> torch.Tensor:
    if reference_logp.shape != current_logits.shape or current_logits.ndim != 2:
        raise ValueError('keep pairs must align complete answer tokens and vocabulary')
    reference = reference_logp.detach().float()
    current = F.log_softmax(current_logits.float(), dim=-1)
    return (reference.exp() * (reference - current)).sum(dim=-1).mean()


def backward_bundle(model, views: dict, *, arm: str, bundle_scale: float = 1.) -> dict:
    if arm not in ARMS or set(views) != set(TRAIN_COORDINATES):
        raise ValueError('exact matched14-view bundle and declared arm required')
    if not math.isfinite(bundle_scale) or bundle_scale <= 0:
        raise ValueError('positive finite bundle gradient weight required')
    references = {}
    ce_total, keep_total, input_tokens, target_tokens, pairs = 0., 0., 0, 0, 0
    for name in TRAIN_COORDINATES:
        result = teacher_forced_answer(model, views[name])
        ce_weight = .5 / (2 if name.startswith('missing_') else 12)
        objective = ce_weight * result['ce']
        ce_total += ce_weight * float(result['ce'].detach())
        if arm == 'CF-gate':
            if name in {'t0_A', 't0_B'}:
                references[name] = (F.log_softmax(result['logits'], -1).detach(), result['targets'].detach())
            if name in KEEP_REFERENCES:
                reference, targets = references[KEEP_REFERENCES[name]]
                if not torch.equal(result['targets'], targets):
                    raise ValueError('unchanged-pair answer token identity differs')
                keep = retention_kl(reference, result['logits'])
                keep_total += float(keep.detach()) / 8
                objective = objective + .1 * keep / 8
                pairs += 1
        (bundle_scale * objective).backward()
        input_tokens += len(views[name]['input_ids'])
        target_tokens += int(result['targets'].numel())
    if arm == 'CF-gate' and pairs != 8:
        raise ValueError('incomplete unchanged-fact constraint set')
    return {'ce': ce_total, 'keep': keep_total, 'total': ce_total + .1 * keep_total,
            'gradient_scale': bundle_scale, 'forward_calls': 14, 'extra_teacher_forwards': 0,
            'input_tokens': input_tokens, 'supervised_tokens': target_tokens,
            'keep_pairs': pairs, 'reference': 'same model/current step/bundle; detached; no teacher model'}
