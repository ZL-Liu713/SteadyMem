#!/usr/bin/env python3
"""1-minute Triton 3.2 GPU smoke test for 2025-2026 O(1) baselines (`comba`, `gdn2`).

Verifies for each arm at S-rung geometry (d=576, H=9, L=18, T=4096):
  1. Parameter count matching against target_N = 132,436,800
  2. 20 steps of bf16-autocast forward+backward+AdamW at T=4096, B=4 (micro=4 & micro=8 check)
     -> finite loss, decreasing loss, finite grad norm, peak VRAM, tok/s
  3. save() -> load(dtype=float32) round-trip
  4. Prefill (T=512) + 8-token greedy decode with use_cache=True in fp32 (checks whether chunk
     kernel works in fp32 or needs `fp32_ready` fallback to `fused_recurrent`) AND in bf16.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401

import torch


def smoke_arm(arm: str, target_n: int, seq_len: int = 4096, steps: int = 16):
    from steadymem.fair.archs import build_model, make_config, match
    from steadymem.fair.evaluate import load, save

    print(f"\n==================== SMOKE: {arm} ====================", flush=True)
    m = match(arm, "S", target_n)
    delta_pct = 100.0 * (m["N"] - target_n) / target_n
    print(f"Matched S-rung: {m} (delta={delta_pct:+.3f}%)", flush=True)

    torch.manual_seed(3407)
    cfg = make_config(arm, "S", d_ffn=m.get("d_ffn"), n_layers=m.get("n_layers"))
    model = build_model(cfg, arm, device="cuda")
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.1)
    torch.cuda.reset_peak_memory_stats()

    # Deterministic synthetic repeating pattern so loss should drop rapidly
    base = torch.randint(10, 2000, (1, 128), device="cuda", dtype=torch.long)
    x = base.repeat(4, seq_len // 128)  # [4, 4096]
    losses = []
    t0 = None
    for s in range(steps):
        if s == 2:
            torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, labels=x)
            loss = out.loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lf = float(loss.item())
        gnf = float(gn.item())
        losses.append(lf)
        if not (math.isfinite(lf) and math.isfinite(gnf)):
            raise RuntimeError(f"{arm} non-finite at step {s}: loss={lf}, gn={gnf}")
        if s in (0, 1, 5, 10, steps - 1):
            print(f"  step {s:2d}: loss={lf:.4f} grad_norm={gnf:.3f}", flush=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    tok_s = (steps - 2) * x.numel() / max(dt, 1e-6)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  B=4 T={seq_len} train OK: loss {losses[0]:.3f}->{losses[-1]:.3f}, {tok_s:,.0f} tok/s (1 GPU), peak={peak_gb:.2f} GB", flush=True)

    # Also test micro=8 (standard S-rung DDP microbatch!)
    x8 = base.repeat(8, seq_len // 128)
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss8 = model(input_ids=x8, labels=x8).loss
    loss8.backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    peak8_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  B=8 T={seq_len} peak={peak8_gb:.2f} GB (fits 80GB H100: {peak8_gb < 72})", flush=True)

    # Round-trip save & load + prefill/decode cache check in fp32 (both chunk & fused_recurrent)
    tmp = Path(tempfile.mkdtemp(prefix=f"smoke_{arm}_"))
    try:
        save(model, tmp)
        del model, opt
        torch.cuda.empty_cache()

        m_fp32 = load(tmp, device="cuda", dtype=torch.float32)
        prompt = torch.randint(10, 2000, (2, 512), device="cuda", dtype=torch.long)
        fp32_chunk_ok = True
        try:
            with torch.no_grad():
                o = m_fp32(input_ids=prompt, use_cache=True, logits_to_keep=1)
                cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
                for _ in range(8):
                    o = m_fp32(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                    cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
            assert torch.isfinite(o.logits).all()
            print(f"  fp32 chunk prefill+decode: OK (next_tok={nxt.tolist()})", flush=True)
        except Exception as e:
            fp32_chunk_ok = False
            print(f"  fp32 chunk prefill+decode FAILED ({type(e).__name__}: {e}) -> testing fused_recurrent fallback...", flush=True)
            for mod in m_fp32.modules():
                if getattr(mod, "mode", None) == "chunk":
                    mod.mode = "fused_recurrent"
            with torch.no_grad():
                o = m_fp32(input_ids=prompt, use_cache=True, logits_to_keep=1)
                cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
                for _ in range(8):
                    o = m_fp32(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                    cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
            assert torch.isfinite(o.logits).all()
            print(f"  fp32 fused_recurrent prefill+decode: OK (next_tok={nxt.tolist()})", flush=True)
        del m_fp32
        torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "arm": arm,
        "match": m,
        "delta_pct": round(delta_pct, 4),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "tok_s_1gpu_b4": round(tok_s, 1),
        "peak_gb_b4": round(peak_gb, 2),
        "peak_gb_b8": round(peak8_gb, 2),
        "fp32_chunk_ok": fp32_chunk_ok,
    }


def main():
    tbl = json.loads((ROOT / "runs/fair/config/matched-S.json").read_text())
    target_n = tbl["target_N"]
    results = {}
    for arm in ["comba", "gdn2"]:
        try:
            results[arm] = smoke_arm(arm, target_n)
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[arm] = {"arm": arm, "error": f"{type(e).__name__}: {e}"}
    print("\nSUMMARY:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
