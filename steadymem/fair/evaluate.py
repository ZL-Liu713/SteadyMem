"""E1 evaluation for every arm through one decoding path.

Each case is (writer + query) prefilled in one forward with use_cache, then greedy
decoding one token at a time against that cache, for up to `cap` tokens; text is
cut at the first EOS. Batches hold cases of identical total prompt length, so no
padding is ever used and every architecture (attention, hybrid, any recurrent
cache class) is decoded the same way. Scoring reuses the phase-1 lenient/strict
scorer and summary.
"""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

import torch

from steadymem.dev.evaluate import _emit, summarize  # noqa: F401  (re-exported)

EOS = 2


@torch.no_grad()
def run_cases(model, cases, out_dir, *, max_tokens_per_batch=131072, max_batch=64, cap=32):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    groups = collections.defaultdict(list)
    for c in cases:
        groups[len(c['writer_ids']) + len(c['query_ids'])].append(c)
    started, done = time.time(), 0
    # Test once whether model.forward supports logits_to_keep=1 (avoids materialising [B, T, V])
    import inspect
    _has_ltk = 'logits_to_keep' in inspect.signature(model.forward).parameters
    _fwd_kw = {'logits_to_keep': 1} if _has_ltk else {}
    with (out_dir / 'answers.jsonl').open('w') as sink:
        for length in sorted(groups):
            todo = groups[length]
            bs = max(1, min(max_batch, max_tokens_per_batch // length))
            for i in range(0, len(todo), bs):
                block = todo[i:i + bs]
                ids = torch.tensor([c['writer_ids'] + c['query_ids'] for c in block], dtype=torch.long, device=device)
                out = model(input_ids=ids, use_cache=True, **_fwd_kw)
                cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
                toks = [nxt]
                for _ in range(cap - 1):
                    if bool((torch.stack(toks, 1) == EOS).any(1).all()):
                        break
                    out = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                    cache, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
                    toks.append(nxt)
                gen = torch.stack(toks, 1).tolist()
                seqs, stops = [], []
                for g in gen:
                    if EOS in g:
                        seqs.append(g[:g.index(EOS) + 1]); stops.append('eos')
                    else:
                        seqs.append(g); stops.append('length')
                _emit(sink, block, seqs, stops)
                done += len(block)
            print(json.dumps({'done': done, 'of': len(cases), 'len': length,
                              'elapsed': round(time.time() - started, 1)}), flush=True)
    return {'rows': done, 'seconds': time.time() - started, 'mode': 'prefill+decode'}


def load(path, device='cuda', dtype=torch.float32, for_training=False):
    """A pretrained/adapted arm saved by scripts/fair: config.json + model.safetensors."""
    import fla.models  # noqa: F401  each arm's package registers its config with AutoConfig on import
    from . import gdn2_model as _gdn2_model  # noqa: F401  registers GatedDeltaNet2Config/ForCausalLM
    from transformers import AutoConfig, AutoModelForCausalLM
    from safetensors.torch import load_file
    path = Path(path)
    cfg = AutoConfig.from_pretrained(path)
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(cfg)
    mech = getattr(cfg, 'steadymem_mechanism', None)
    if mech:
        if mech['name'] == 'steadyslot':
            from .steadyslot import install_steadyslot
            install_steadyslot(
                model,
                num_slots=mech.get('num_slots', 64),
                chunk_size=mech.get('chunk_size', 64),
                stride=mech.get('stride', 4),
                use_salience=mech.get('use_salience', True),
                use_local_bias=mech.get('use_local_bias', True),
                freeze_anchors=mech.get('freeze_anchors', False),
                version=mech.get('version', 3),
            )
        elif mech['name'] == 'gsa3to1':
            from .steadyslot import install_gsa_3to1
            install_gsa_3to1(
                model,
                num_slots=mech.get('num_slots', 64),
                stride=mech.get('stride', 4),
            )
        else:
            from .mechanisms import install
            install(model, mech['name'], slow_frac=mech['slow_frac'], select_init_bias=mech['select_init_bias'])
    state = load_file(str(path / 'model.safetensors'), device=str(device))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'state mismatch: missing {missing[:5]} unexpected {unexpected[:5]}')
    if dtype == torch.float32 and not for_training:
        from .archs import fp32_ready
        fp32_ready(model)
    return model.to(dtype).eval()


def save(model, path):
    """config.json + model.safetensors; shared submodules (SW select gate) saved under every key."""
    from safetensors.torch import save_file
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(path)
    save_file({k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}, str(path / 'model.safetensors'))
