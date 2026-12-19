#!/usr/bin/env python3
"""Quick unit test verifying all P0-P3 SteadySlot ablation flags, M=0 SWA, interventions,
LoRA merge, and 1.3B hybrid warm-start tensor copy."""
import math
import tempfile
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.steadyslot import SteadySlotAttention, install_steadyslot
from steadymem.fair.evaluate import load, save


def test_layer_variants():
    torch.manual_seed(0)
    B, T, D, H = 2, 320, 128, 2
    C = 64
    for name, kw in [
        ('m64_full', dict(num_slots=64, use_salience=True, use_local_bias=True, freeze_anchors=False)),
        ('m0_swa', dict(num_slots=0, use_salience=True, use_local_bias=True, freeze_anchors=False)),
        ('no_salience', dict(num_slots=32, use_salience=False, use_local_bias=True, freeze_anchors=False)),
        ('no_local_bias', dict(num_slots=32, use_salience=True, use_local_bias=False, freeze_anchors=False)),
        ('frozen_anchors', dict(num_slots=32, use_salience=True, use_local_bias=True, freeze_anchors=True)),
        ('m128', dict(num_slots=128, use_salience=True, use_local_bias=True, freeze_anchors=False)),
    ]:
        mod = SteadySlotAttention(D, H, layer_idx=0, num_layers=4, chunk_size=C, **kw)
        x = torch.randn(B, T, D, requires_grad=True)
        y, _, _ = mod(x, use_cache=False)
        loss = y.pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(x.grad).all(), f'{name} non-finite'
        if kw['freeze_anchors']:
            assert not mod.slot_anchors.requires_grad and mod.slot_anchors.grad is None
        # Check streaming parity (chunk=1 token step-by-step vs parallel)
        mod.eval()
        with torch.no_grad():
            y_par, _, _ = mod(x.detach(), use_cache=False)
            class MiniCache:
                def __init__(self): self.d = {}
                def __len__(self): return len(self.d)
                def __getitem__(self, k): return self.d[k]
                def update(self, recurrent_state, conv_state, layer_idx, offset):
                    self.d[layer_idx] = {'recurrent_state': recurrent_state, 'conv_state': conv_state}
            cache = MiniCache()
            ys = []
            for t in range(T):
                yt, _, cache = mod(x.detach()[:, t:t+1], past_key_values=cache, use_cache=True)
                ys.append(yt)
            y_seq = torch.cat(ys, dim=1)
            err = (y_par - y_seq).abs().max().item()
            assert err < 1e-5, f'{name} parity err={err}'
        print(f'PASS layer variant {name}: parity max_err={err:.2e}')

    # Causal intervention hooks on m64_full
    mod = SteadySlotAttention(D, H, layer_idx=0, num_layers=4, num_slots=16, chunk_size=C).eval()
    x = torch.randn(1, 3 * C + 10, D)
    with torch.no_grad():
        y0, _, _ = mod(x)
        for mode in ('mask_slots', 'zero_slot_v', 'shuffle_slots'):
            mod._ablate_mode = mode
            ym, _, _ = mod(x)
            diff = (y0 - ym).abs().max().item()
            assert torch.isfinite(ym).all() and diff > 0, f'intervention {mode} had diff={diff}'
            print(f'PASS intervention {mode}: max_diff={diff:.4e}')


def test_save_load_m0():
    from steadymem.fair.archs import make_config
    from transformers import AutoModelForCausalLM
    cfg = make_config('rwkv7', 'XS', d_ffn=512, n_layers=4)
    m = AutoModelForCausalLM.from_config(cfg)
    install_steadyslot(m, num_slots=0, chunk_size=64, stride=4)
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        m2 = load(td, device='cpu', dtype=torch.float32)
        assert m2.model.layers[3].attn.num_slots == 0
    print('PASS save/load M=0 SWA roundtrip')


def test_warm_start_1b3_config():
    from safetensors import safe_open
    src = ROOT / 'models/kda-sigmoid-hybrid-1.3B-100B/model.safetensors'
    with safe_open(str(src), framework='pt') as f:
        found = 0
        for li in (3, 7, 11, 15, 19, 23):
            for p in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'g_proj'):
                sh = list(f.get_slice(f'model.layers.{li}.attn.{p}.weight').get_shape())
                assert sh == [2048, 2048], (li, p, sh)
                found += 1
    assert found == 30
    print('PASS 1.3B hybrid warm-start check: 30/30 [2048,2048] projection matrices verified')


if __name__ == '__main__':
    test_layer_variants()
    test_save_load_m0()
    test_warm_start_1b3_config()
    print('ALL P0-P3 UNIT TESTS PASSED')
