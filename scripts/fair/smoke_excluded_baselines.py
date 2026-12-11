#!/usr/bin/env python3
"""GPU smoke test in isolated `.venv-mamba` for all 6 previously excluded/unrun S-rung baselines:
  mamba2, mamba3, llmamba2, mesanet, hgrn2, mom

Verifies for each arm at S-rung geometry (d=576, H=9, L=18 or matched n_layers, T=4096):
  1. Parameter matching against target_N = 132,436,800
  2. 16 steps bf16 training at T=4096, B=4 (lr=1e-3; for mesanet also check lr=5e-4) + B=8 peak VRAM
  3. save() -> load() round-trip
  4. Prefill (T=512) + 8-token greedy decode with use_cache=True in fp32 AND bf16
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401

import torch


def test_decode(model, dtype_name: str, prompt: torch.Tensor) -> tuple[bool, str]:
    try:
        with torch.no_grad():
            if dtype_name == "bf16":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
                    cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
                    for _ in range(8):
                        o = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                        cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
            else:
                o = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
                cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
                for _ in range(8):
                    o = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                    cache, nxt = o.past_key_values, o.logits[:, -1].float().argmax(-1)
        assert torch.isfinite(o.logits).all(), "non-finite logits"
        return True, f"OK next={nxt.tolist()}"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:220]}"


def smoke_arm(arm: str, target_n: int, seq_len: int = 4096, steps: int = 16, lr: float = 1e-3):
    from steadymem.fair.archs import build_model, make_config, match
    from steadymem.fair.evaluate import load, save

    print(f"\n==================== SMOKE: {arm} (lr={lr}) ====================", flush=True)
    m = match(arm, "S", target_n)
    delta_pct = 100.0 * (m["N"] - target_n) / target_n
    print(f"Matched S-rung: {m} (delta={delta_pct:+.3f}%)", flush=True)

    torch.manual_seed(3407)
    cfg = make_config(arm, "S", d_ffn=m.get("d_ffn"), n_layers=m.get("n_layers"))
    model = build_model(cfg, arm, device="cuda")
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    torch.cuda.reset_peak_memory_stats()

    base = torch.randint(10, 2000, (1, 128), device="cuda", dtype=torch.long)
    x = base.repeat(4, seq_len // 128)
    losses = []
    t0 = None
    for s in range(steps):
        if s == 2:
            torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lf, gnf = float(loss.item()), float(gn.item())
        losses.append(lf)
        if not (math.isfinite(lf) and math.isfinite(gnf)):
            raise RuntimeError(f"{arm} non-finite at step {s}: loss={lf}, gn={gnf}")
        if s in (0, 1, 5, 10, steps - 1):
            print(f"  step {s:2d}: loss={lf:.4f} grad_norm={gnf:.3f}", flush=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    tok_s = (steps - 2) * x.numel() / max(dt, 1e-6)
    peak_b4 = torch.cuda.max_memory_allocated() / 1e9
    print(f"  B=4 T={seq_len} train OK: loss {losses[0]:.3f}->{losses[-1]:.3f}, {tok_s:,.0f} tok/s (1 GPU), peak={peak_b4:.2f} GB", flush=True)

    # Check B=8 peak VRAM
    peak_b8 = None
    try:
        x8 = base.repeat(8, seq_len // 128)
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss8 = model(input_ids=x8, labels=x8).loss
        loss8.backward()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        peak_b8 = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print(f"  B=8 T={seq_len} peak={peak_b8:.2f} GB", flush=True)
    except Exception as e:
        print(f"  B=8 failed ({type(e).__name__}: {str(e)[:120]}); micro=4 fallback needed", flush=True)
        torch.cuda.empty_cache()

    tmp = Path(tempfile.mkdtemp(prefix=f"smoke_{arm}_"))
    fp32_ok, fp32_msg = False, ""
    bf16_ok, bf16_msg = False, ""
    try:
        save(model, tmp)
        del model, opt
        torch.cuda.empty_cache()

        prompt = torch.randint(10, 2000, (2, 512), device="cuda", dtype=torch.long)
        m_fp32 = load(tmp, device="cuda", dtype=torch.float32)
        fp32_ok, fp32_msg = test_decode(m_fp32, "fp32", prompt)
        print(f"  fp32 prefill+decode: {fp32_ok} ({fp32_msg})", flush=True)
        del m_fp32
        torch.cuda.empty_cache()

        m_bf16 = load(tmp, device="cuda", dtype=torch.bfloat16)
        bf16_ok, bf16_msg = test_decode(m_bf16, "bf16", prompt)
        print(f"  bf16 prefill+decode: {bf16_ok} ({bf16_msg})", flush=True)
        del m_bf16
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
        "peak_gb_b4": round(peak_b4, 2),
        "peak_gb_b8": peak_b8,
        "fp32_decode_ok": fp32_ok,
        "fp32_decode_msg": fp32_msg,
        "bf16_decode_ok": bf16_ok,
        "bf16_decode_msg": bf16_msg,
    }


def main():
    import triton
    print(f"ENV: torch={torch.__version__} cuda={torch.version.cuda} triton={triton.__version__}", flush=True)
    tbl = json.loads((ROOT / "runs/fair/config/matched-S.json").read_text())
    target_n = tbl["target_N"]
    arms = sys.argv[1:] or ["mamba2", "mamba3", "llmamba2", "mesanet", "hgrn2", "mom"]
    results = {}
    for arm in arms:
        lr = 5e-4 if arm == "mesanet" else 1e-3
        try:
            results[arm] = smoke_arm(arm, target_n, lr=lr)
        except Exception as e:
            traceback.print_exc()
            results[arm] = {"arm": arm, "error": f"{type(e).__name__}: {e}"}
        torch.cuda.empty_cache()
    outp = ROOT / "runs/fair/logs-mamba/smoke_summary.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=2))
    print("\nSUMMARY:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
