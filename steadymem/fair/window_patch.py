"""Exact sliding-window (+ optional StreamingLLM attention-sink) patch for FLA Attention layers.

Patches `fla.layers.attn` so dense causal attention on Hybrid full-attention layers uses a
bounded window of at most `window_size` keys (`sink_tokens` initial sink tokens plus the
most recent `window_size - sink_tokens` local tokens) during training, chunked prefill,
and single-token cached decoding, without touching recurrent (KDA/RWKV-7) or SteadySlot layers.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def windowed_sdpa_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int | None,
    sink_tokens: int = 0,
    block_size: int = 1024,
) -> torch.Tensor:
    """q, k, v: (B, L, H, D) -> (B, L, H, D)."""
    q_t, k_t, v_t = (x.transpose(1, 2) for x in (q, k, v))
    q_len, k_len = q_t.shape[2], k_t.shape[2]
    kw = {"enable_gqa": True} if q_t.shape[1] != k_t.shape[1] else {}

    if window_size is None:
        if q_len == k_len:
            o = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, **kw)
        elif q_len == 1:
            o = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, **kw)
        else:
            raise NotImplementedError(f"SDPA fallback cannot mask q_len={q_len} against k_len={k_len}")
        return o.transpose(1, 2)

    win = int(window_size)
    sink = max(0, int(sink_tokens))
    assert win > sink, f"window_size ({win}) must exceed sink_tokens ({sink})"
    loc = win - sink

    if q_len == 1:
        if k_len <= win:
            o = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, **kw)
        elif sink > 0:
            kk = torch.cat([k_t[:, :, :sink], k_t[:, :, -loc:]], dim=2)
            vv = torch.cat([v_t[:, :, :sink], v_t[:, :, -loc:]], dim=2)
            o = F.scaled_dot_product_attention(q_t, kk, vv, is_causal=False, **kw)
        else:
            o = F.scaled_dot_product_attention(q_t, k_t[:, :, -win:], v_t[:, :, -win:], is_causal=False, **kw)
        return o.transpose(1, 2)

    if q_len != k_len:
        raise NotImplementedError(f"Chunked windowed SDPA expects q_len==k_len or 1, got {q_len}/{k_len}")

    if q_len <= win:
        o = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, **kw)
        return o.transpose(1, 2)

    outs = []
    dev = q_t.device
    for s in range(0, q_len, block_size):
        e = min(q_len, s + block_size)
        qs = q_t[:, :, s:e]
        q_pos = torch.arange(s, e, device=dev).unsqueeze(1)
        if sink > 0:
            k_lo = max(sink, s - loc + 1)
            if k_lo <= sink:
                ks = k_t[:, :, :e]
                vs = v_t[:, :, :e]
                k_pos = torch.arange(0, e, device=dev).unsqueeze(0)
            else:
                ks = torch.cat([k_t[:, :, :sink], k_t[:, :, k_lo:e]], dim=2)
                vs = torch.cat([v_t[:, :, :sink], v_t[:, :, k_lo:e]], dim=2)
                k_pos = torch.cat([
                    torch.arange(0, sink, device=dev),
                    torch.arange(k_lo, e, device=dev),
                ]).unsqueeze(0)
            mask = (k_pos <= q_pos) & ((k_pos < sink) | ((q_pos - k_pos) < loc))
        else:
            k_lo = max(0, s - win + 1)
            ks = k_t[:, :, k_lo:e]
            vs = v_t[:, :, k_lo:e]
            k_pos = torch.arange(k_lo, e, device=dev).unsqueeze(0)
            mask = (k_pos <= q_pos) & ((q_pos - k_pos) < win)
        outs.append(F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, **kw))
    return torch.cat(outs, dim=2).transpose(1, 2)


def apply_hybrid_window_patch(model: torch.nn.Module, window_size: int, sink_tokens: int = 0) -> int:
    """Patch all non-SteadySlot FLA Attention layers in `model` to use (window_size, sink_tokens).

    Keeps `mod.window_size = None` when `sink_tokens > 0` so FLA's `Cache.update()` never
    evicts the initial sink tokens; the bounded window is enforced inside `sdpa_causal`.
    """
    import fla.layers.attn as _fla_attn
    from steadymem.fair.steadyslot import SteadySlotAttention

    win = int(window_size)
    sink = max(0, int(sink_tokens))

    # Force Attention.forward through our exact windowed_sdpa_causal path
    _fla_attn.flash_attn_func = None

    def _patched_sdpa(q, k, v, _ws):
        return windowed_sdpa_causal(q, k, v, window_size=win, sink_tokens=sink)

    _fla_attn.sdpa_causal = _patched_sdpa

    patched = 0
    for mod in model.modules():
        if hasattr(mod, "window_size") and mod.__class__.__name__.endswith("Attention") and not isinstance(mod, SteadySlotAttention):
            # When sink > 0, keep mod.window_size = None so Cache.update retains token 0..sink-1
            mod.window_size = None if sink > 0 else win
            patched += 1
    assert patched > 0, f"No Hybrid Attention layers found to patch (window={win}, sink={sink})"
    print(f"[WindowPatch] Patched {patched} Hybrid Attention layers (window_size={win}, sink_tokens={sink})", flush=True)
    return patched
