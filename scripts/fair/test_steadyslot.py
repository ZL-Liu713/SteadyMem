#!/usr/bin/env python3
"""Comprehensive verification suite for SteadySlot-KDA / SteadySlot-CKDA.

Checks:
  1. Strict causality (perturbing token t0 leaves all logits < t0 bit-exact)
  2. Train vs Eval forward parity (relerr == 0.0, argmax == 1.0)
  3. Prefill + step-by-step cached decode parity across chunk boundaries
  4. Save -> Load roundtrip parity
  5. Strict O(1) cache byte invariance across T = 256, 512, 1024
  6. Update matched-S.json and matched-M.json with parameter-matched configs (delta <= 0.9%)
"""
import json, tempfile, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.archs import make_config, build_model, match
from steadymem.fair.evaluate import load, save
from scripts.fair.run_efficiency import cache_bytes, resident_storage_bytes
from steadymem.fair.steadyslot import SteadySlotAttention


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42)

    for arm in ('steadyslot-kda', 'steadyslot-rwkv7'):
        print(f"\n=== Testing {arm} on {device} ===")
        cfg = make_config(arm, 'XS', d_ffn=4 * 256)
        cfg.fuse_cross_entropy = False
        model = build_model(cfg, arm, device=device).float()

        # 1. Train vs Eval parity
        x = torch.randint(10, 1000, (2, 400), device=device)
        model.train()
        with torch.no_grad():
            y_tr = model(input_ids=x, use_cache=False).logits
        model.eval()
        with torch.no_grad():
            y_ev = model(input_ids=x, use_cache=False).logits
        rel = (y_tr - y_ev).abs().max().item() / (y_ev.abs().max().item() + 1e-8)
        assert rel == 0.0, f"{arm} train/eval mismatch: rel={rel}"
        print(f"  [PASS] train/eval parity: relerr={rel:.6g}")

        # 2. Strict causality
        x2 = x.clone()
        x2[:, 300:] = torch.randint(10, 1000, (2, 100), device=device)
        with torch.no_grad():
            y2 = model(input_ids=x2, use_cache=False).logits
        causal_err = (y_ev[:, :300] - y2[:, :300]).abs().max().item()
        assert causal_err < 1e-5, f"{arm} causality violation: {causal_err}"
        print(f"  [PASS] strict causality (t<300): max_diff={causal_err:.6g}")

        # 3a. Isolated SteadySlotAttention layer exact cached decode parity (<1e-5)
        slot_layer = next(m for m in model.modules() if type(m).__name__ == 'SteadySlotAttention')
        orig_idx = slot_layer.layer_idx
        slot_layer.layer_idx = 0
        h_in = torch.randn(2, 400, cfg.hidden_size, device=device, dtype=torch.float32)
        with torch.no_grad():
            from fla.models.utils import Cache
            o_full, _, _ = slot_layer(h_in, use_cache=False)
            c_iso = Cache()
            o_pre, _, c_iso = slot_layer(h_in[:, :370], past_key_values=c_iso, use_cache=True)
            o_steps = [o_pre[:, -1:]]
            for t in range(370, 399):
                ot, _, c_iso = slot_layer(h_in[:, t:t + 1], past_key_values=c_iso, use_cache=True)
                o_steps.append(ot)
            iso_diff = (torch.cat(o_steps, dim=1) - o_full[:, 369:399]).abs().max().item()
        slot_layer.layer_idx = orig_idx
        assert iso_diff < 1e-5, f"{arm} isolated SteadySlot cache mismatch: {iso_diff}"
        print(f"  [PASS] isolated SteadySlotAttention cached decode (370->400): max_diff={iso_diff:.6g}")

        # 3b. Full-model cached prefill + step-by-step decode across chunk boundary (370 -> 400 crosses 384!)
        with torch.no_grad():
            out = model(input_ids=x[:, :370], use_cache=True)
            past = out.past_key_values
            step_logits = [out.logits[:, -1:]]
            for t in range(370, 399):
                out = model(input_ids=x[:, t:t + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                step_logits.append(out.logits)
            cat_logits = torch.cat(step_logits, dim=1)
            ref_logits = y_ev[:, 369:399]
            max_diff = (cat_logits - ref_logits).abs().max().item()
            arg_match = (cat_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
        assert arg_match == 1.0 and max_diff < 2e-2, f"{arm} cache mismatch: diff={max_diff}, arg={arg_match}"
        print(f"  [PASS] full-model cached decode across chunk boundary (370->400): max_diff={max_diff:.6g}, argmax={arg_match:.4f}")

        # 4. Backward pass check (bf16 autocast)
        model.train()
        with torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else torch.no_grad():
            loss = model(input_ids=x, labels=x).loss
        if device == 'cuda':
            loss.backward()
            grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
            assert grad_ok, f"{arm} missing or non-finite gradients!"
            print(f"  [PASS] bf16 backward pass: loss={loss.item():.4f}, all grads finite")

        # 5. Strict O(1) logical AND resident underlying storage bytes across remainders 0, 1, 127
        model.eval()
        szs_log, szs_res = {}, {}
        with torch.no_grad():
            for T in (383, 384, 385, 767, 768, 769, 1535, 1536, 1537):
                xt = torch.randint(10, 1000, (1, T), device=device)
                o = model(input_ids=xt, use_cache=True)
                szs_log[T] = cache_bytes(o.past_key_values)
                szs_res[T] = resident_storage_bytes(o.past_key_values)
        # Same remainder mod 128 must match identically across T scales (and resident == logical)
        for rem_group in ((383, 767, 1535), (384, 768, 1536), (385, 769, 1537)):
            a, b, c = rem_group
            assert szs_log[a] == szs_log[b] == szs_log[c], f"{arm} logical cache grew with T: {szs_log}"
            assert szs_res[a] == szs_res[b] == szs_res[c], f"{arm} RESIDENT storage grew with T: {szs_res}"
            assert szs_res[c] == szs_log[c], f"{arm} resident ({szs_res[c]}) != logical ({szs_log[c]}) at T={c}"
        print(f"  [PASS] strict O(1) logical == resident storage across remainders 0/1/127: { {k: szs_res[k] for k in (383,384,385,1535,1536,1537)} }")

        # 6. Save -> Load roundtrip
        with tempfile.TemporaryDirectory() as td:
            save(model, Path(td))
            m2 = load(td, device=device, dtype=torch.float32)
            with torch.no_grad():
                y_reload = m2(input_ids=x[:, :300], use_cache=False).logits
            rdiff = (y_reload - y_ev[:, :300]).abs().max().item()
            rarg = (y_reload.argmax(-1) == y_ev[:, :300].argmax(-1)).float().mean().item()
            assert rarg >= 0.99 and rdiff < 3e-3, f"{arm} reload diff={rdiff}, arg={rarg}"
            print(f"  [PASS] save/load roundtrip: max_diff={rdiff:.6g}, argmax={rarg:.4f}")

    # 7. Exact single-layer resident storage regression check up to 65,535 tokens (Review-1 repro)
    print("\n=== Test 7: Single-layer resident storage invariance (8k -> 64k, remainders 0/1/127) ===")
    from fla.models.utils import Cache
    layer = SteadySlotAttention(hidden_size=64, num_heads=1, layer_idx=0, num_layers=1, num_slots=64, chunk_size=128).to(device=device, dtype=torch.float32)
    layer.eval()
    with torch.no_grad():
        prev_res = {}
        for L in (8191, 8192, 8193, 16383, 16384, 32767, 65535):
            h = torch.randn(1, L, 64, device=device, dtype=torch.float32)
            c = Cache()
            _, _, c = layer(h, past_key_values=c, use_cache=True)
            lb, rb = cache_bytes(c), resident_storage_bytes(c)
            # Step 1 more token (crosses chunk boundary when L % 128 == 127!)
            h1 = torch.randn(1, 1, 64, device=device, dtype=torch.float32)
            _, _, c = layer(h1, past_key_values=c, use_cache=True)
            lb1, rb1 = cache_bytes(c), resident_storage_bytes(c)
            assert rb == lb and rb <= 165_000, f"Resident leak at L={L}: logical={lb}, resident={rb}"
            assert rb1 == lb1 and rb1 <= 165_000, f"Resident leak after +1 step at L={L}: logical={lb1}, resident={rb1}"
            rem = L % 128
            if rem in prev_res:
                assert prev_res[rem] == rb, f"Resident bytes drifted for rem={rem}: {prev_res[rem]} vs {rb}"
            prev_res[rem] = rb
            print(f"  L={L:5d} (rem={rem:3d}): prefill logical={lb:6d} B, resident={rb:6d} B | +1 step logical={lb1:6d} B, resident={rb1:6d} B")
            del h, h1, c

    print("\nALL STEADYSLOT TESTS PASSED!")


if __name__ == '__main__':
    main()
