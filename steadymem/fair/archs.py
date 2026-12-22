"""Every arm of the controlled comparison, its geometry, and parameter matching.

Geometry follows the lm_scaling ladder rungs (head_dim 64), with the Llama-2
32k vocabulary, untied embeddings and 4096-token context of the 1.3B KDA/CKDA
campaign. Every arm is matched to the Transformer's total parameter count at the
rung by its MLP width (Mamba-2 family: by block count, as it has no MLP).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import FLA_FORK  # noqa: F401  (fork first on sys.path)

VOCAB, SEQ = 32000, 4096
RUNGS = {
    'S': {'d_model': 576, 'n_heads': 9, 'n_layers': 18},     # lm_scaling 124M rung geometry
    'M': {'d_model': 896, 'n_heads': 14, 'n_layers': 20},    # lm_scaling 302M rung geometry
    'XS': {'d_model': 256, 'n_heads': 4, 'n_layers': 4},     # smoke tests only
}
HEAD_DIM = 64
KDA_KW = {'allow_neg_eigval': False, 'lower_bound': -5.0, 'expand_v': 1.0, 'gate': 'sigmoid',
          'gate_init_style': 'shipped', 'output_gate': 'lowrank'}
CKDA_KW = {**KDA_KW, 'allow_neg_eigval': True, 'gate': 'signed_sigmoid2'}

# arm -> (config class name, kwargs builder, extras)
ARMS = {
    'attn':      'Transformer',
    'gla':       'GLA',
    'mamba2':    'Mamba2',
    'mamba3':    'Mamba3',
    'deltanet':  'DeltaNet',
    'gdn':       'GatedDeltaNet',
    'rwkv7':     'RWKV7',
    'gdp':       'GatedDeltaProduct',
    'mom':       'Mom',
    'llmamba2':  'LogLinearMamba2',
    'kda':       'ComplexKDA',
    'ckda':      'ComplexKDA',
    'kda-hybrid': 'ComplexKDA',
    'sw-kda':    'ComplexKDA',
    'mt-kda':    'ComplexKDA',
    'swmt-kda':  'ComplexKDA',
    'steadyslot-kda':   'ComplexKDA',
    'steadyslot-ckda':  'ComplexKDA',
    'steadyslot-rwkv7': 'RWKV7',
    'gsa-rwkv7': 'RWKV7',
    'gsa':       'GSA',
    'mesanet':   'MesaNet',
    'hgrn2':     'HGRN2',
    'comba':     'Comba',
    'gdn2':      'GatedDeltaNet2',
}
MECHANISM = {
    'sw-kda': 'sw',
    'mt-kda': 'mt',
    'swmt-kda': 'swmt',
    'steadyslot-kda': 'steadyslot',
    'steadyslot-ckda': 'steadyslot',
    'steadyslot-rwkv7': 'steadyslot',
    'gsa-rwkv7': 'gsa3to1',
}
NO_MLP = {'mamba2', 'mamba3', 'llmamba2'}


def config_kwargs(arm, rung, d_ffn=None, n_layers=None):
    g = RUNGS[rung]
    d, H, L = g['d_model'], g['n_heads'], n_layers or g['n_layers']
    common = dict(hidden_size=d, num_hidden_layers=L, vocab_size=VOCAB, tie_word_embeddings=False)
    if arm not in NO_MLP:
        common['intermediate_size'] = d_ffn
        common['max_position_embeddings'] = SEQ
    if arm == 'attn':
        return {**common, 'num_heads': H}
    if arm == 'gla':
        return {**common, 'num_heads': H, 'expand_k': 0.5, 'expand_v': 1.0}
    if arm in ('mamba2', 'mamba3', 'llmamba2'):
        return {**common, 'head_dim': HEAD_DIM, 'expand': 2, 'state_size': 128, 'n_groups': 1}
    if arm == 'deltanet':
        return {**common, 'num_heads': H, 'expand_k': 1.0, 'expand_v': 1.0}
    if arm == 'gdn':
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, 'expand_v': 1.0, 'allow_neg_eigval': False}
    if arm in ('rwkv7', 'steadyslot-rwkv7', 'gsa-rwkv7'):
        # l2warp off: its backward fails under bf16 autocast (dtype mismatch in scatter), and no other arm uses it
        return {**common, 'head_dim': HEAD_DIM, 'use_l2warp': False}
    if arm == 'gdp':
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, 'expand_v': 1.0, 'use_forget_gate': True,
                'num_householder': 2, 'allow_neg_eigval': False}
    if arm == 'mom':
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, 'expand_v': 1.0, 'num_memories': 4, 'topk': 2,
                'mom_backend': 'gated_deltanet'}
    if arm in ('kda', 'sw-kda', 'mt-kda', 'swmt-kda', 'steadyslot-kda'):
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, **KDA_KW}
    if arm in ('ckda', 'steadyslot-ckda'):
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, **CKDA_KW}
    if arm == 'kda-hybrid':
        layers = [i for i in range(L) if (i + 1) % 4 == 0]
        attn = {'layers': layers, 'num_heads': H, 'num_kv_heads': H, 'qkv_bias': False, 'qk_norm': False,
                'output_gate': True, 'use_rope': False, 'rope_theta': 10000.0, 'window_size': None}
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, **KDA_KW, 'attn': attn}
    if arm == 'gsa':
        return {**common, 'num_heads': H, 'num_slots': 64, 'use_short_conv': False}
    if arm == 'mesanet':
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, 'use_short_conv': True, 'lambda_lower_bound': 0.25}
    if arm == 'hgrn2':
        return {**common, 'num_heads': H, 'expand_ratio': HEAD_DIM}
    if arm == 'comba':
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, 'expand_v': 1.0,
                'use_output_gate': True, 'use_short_conv': True,
                'use_output_correction': True, 'use_inner_decay': True}
    if arm == 'gdn2':
        return {**common, 'num_heads': H, 'head_dim': HEAD_DIM, 'expand_v': 1.0,
                'use_short_conv': True, 'allow_neg_eigval': False}
    raise KeyError(arm)


def make_config(arm, rung, d_ffn=None, n_layers=None):
    import fla.models as M
    if arm == 'gdn2':
        from .gdn2_model import GatedDeltaNet2Config
        return GatedDeltaNet2Config(**config_kwargs(arm, rung, d_ffn, n_layers))
    cls = getattr(M, ARMS[arm] + 'Config')
    return cls(**config_kwargs(arm, rung, d_ffn, n_layers))


def build_model(cfg, arm, device=None):
    from transformers import AutoModelForCausalLM
    import torch
    ctx = torch.device(device) if device else torch.device('cpu')
    with ctx:
        model = AutoModelForCausalLM.from_config(cfg)
    if arm in MECHANISM:
        if MECHANISM[arm] == 'steadyslot':
            from .steadyslot import install_steadyslot
            install_steadyslot(model)
        elif MECHANISM[arm] == 'gsa3to1':
            from .steadyslot import install_gsa_3to1
            install_gsa_3to1(model)
        else:
            from .mechanisms import install
            install(model, MECHANISM[arm])
    return model


def count(arm, rung, d_ffn=None, n_layers=None):
    import torch
    cfg = make_config(arm, rung, d_ffn, n_layers)
    model = build_model(cfg, arm, device='meta')
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p)); n += p.numel()
    return n


def match(arm, rung, target):
    """MLP width (multiple of 64) or, for no-MLP arms, block count closest to target."""
    if arm in NO_MLP:
        best = min(range(2, 4 * RUNGS[rung]['n_layers'] + 1), key=lambda L: abs(count(arm, rung, n_layers=L) - target))
        return {'n_layers': best, 'N': count(arm, rung, n_layers=best)}
    lo, hi = 64, 16 * RUNGS[rung]['d_model']
    best = None
    for f in range(lo, hi + 1, 64):
        n = count(arm, rung, d_ffn=f)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (f, n)
        if n > target and best[1] != n:
            break
    return {'d_ffn': best[0], 'N': best[1]}


def matched_table(rung, arms=None):
    d = RUNGS[rung]['d_model']
    ref_ffn = 4 * d
    target = count('attn', rung, d_ffn=ref_ffn)
    out = {'rung': rung, 'target_N': target, 'geometry': RUNGS[rung], 'arms': {}}
    for arm in arms or ARMS:
        m = {'d_ffn': ref_ffn, 'N': target} if arm == 'attn' else match(arm, rung, target)
        m['delta_pct'] = 100 * (m['N'] - target) / target
        out['arms'][arm] = m
    return out


def matched_config(table, arm):
    m = table['arms'][arm]
    return make_config(arm, table['rung'], m.get('d_ffn'), m.get('n_layers'))


def fp32_ready(model):
    """DeltaNet's and GatedDeltaProduct's chunk kernels refuse fp32; in fp32 evaluation they run
    their own exact fused_recurrent path instead."""
    n = 0
    for m in model.modules():
        if type(m).__name__ in ('DeltaNet', 'GatedDeltaProduct') and getattr(m, 'mode', None) == 'chunk':
            m.mode = 'fused_recurrent'; n += 1
    return n
