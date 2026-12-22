#!/usr/bin/env python3
"""Pure-Python + NumPy safetensors parameter audit for SteadySlot v3/v4 checkpoints (R6-4).

Inspects learned per-layer/per-head scalar parameters vs initialization:
  - slot_recency_raw -> lam = clamp(softplus(x), 0, 1)    [init 0.250]
  - ovr_alpha_raw    -> kappa = clamp(softplus(x), 0, 24) [init 6.000]
  - w_proj.bias                                           [init -1.500 (v4) / 0.000 (v3)]
  - e_proj.bias                                           [init -1.000 (v4)]
  - write_alpha_raw  -> alpha = clamp(softplus(x), 0.1, 8)[init softplus(1.5)=1.701]
  - route_log_scale  -> tau = clamp(exp(x), 1, 24)        [init 8.000; counts heads clamped at 24.0]
  - empty_bias                                            [init -6.000]
  - slot_anchors     -> off-diagonal Gram max|cos| & mean|cos|

Writes runs/fair/diag/v4_param_audit.json.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / 'runs' / 'fair'


def read_safetensors_selected(path: Path, key_pred) -> dict[str, np.ndarray]:
    with path.open('rb') as f:
        hdr_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode('utf-8'))
        data_start = 8 + hdr_len
        out = {}
        for k, meta in header.items():
            if k == '__metadata__' or not key_pred(k):
                continue
            dtype = meta['dtype']
            shape = meta['shape']
            lo, hi = meta['data_offsets']
            f.seek(data_start + lo)
            raw = f.read(hi - lo)
            if dtype == 'F32':
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == 'BF16':
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = (u16.astype(np.uint32) << 16)
                arr = u32.view(np.float32).reshape(shape).copy()
            elif dtype == 'F16':
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
            else:
                continue
            out[k] = arr
        return out


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def audit_checkpoint(ckpt_dir: Path) -> dict[str, Any] | None:
    st_path = ckpt_dir / 'model.safetensors'
    if not st_path.exists():
        return None
    suffixes = (
        '.slot_recency_raw', '.ovr_alpha_raw', '.w_proj.bias', '.e_proj.bias',
        '.write_alpha_raw', '.route_log_scale', '.empty_bias', '.slot_anchors',
    )
    tensors = read_safetensors_selected(st_path, lambda k: k.endswith(suffixes))
    layers: dict[int, dict[str, np.ndarray]] = {}
    for k, arr in tensors.items():
        parts = k.split('.')
        idx = int(parts[2])
        name = '.'.join(parts[4:])
        layers.setdefault(idx, {})[name] = arr

    per_layer = {}
    lam_collapsed_layers = 0
    total_v4_layers = 0
    tau_clamped_heads = 0
    tau_total_heads = 0

    for idx in sorted(layers):
        d = layers[idx]
        lrec: dict[str, Any] = {}
        if 'slot_recency_raw' in d:
            total_v4_layers += 1
            lam = np.clip(softplus(d['slot_recency_raw'].reshape(-1)), 0.0, 1.0)
            mean_v = float(lam.mean())
            if mean_v < 0.25:
                lam_collapsed_layers += 1
            lrec['lam'] = {
                'mean': round(mean_v, 4),
                'min': round(float(lam.min()), 4),
                'max': round(float(lam.max()), 4),
                'n_below_0p05': int((lam < 0.05).sum()),
                'n_heads': int(lam.size),
            }
        if 'ovr_alpha_raw' in d:
            kap = np.clip(softplus(d['ovr_alpha_raw'].reshape(-1)), 0.0, 24.0)
            lrec['kappa'] = {
                'mean': round(float(kap.mean()), 4),
                'min': round(float(kap.min()), 4),
                'max': round(float(kap.max()), 4),
                'max_rel_drift_pct': round(float(np.max(np.abs(kap - 6.0) / 6.0) * 100.0), 2),
            }
        if 'w_proj.bias' in d:
            wb = d['w_proj.bias'].reshape(-1)
            lrec['w_bias'] = {'mean': round(float(wb.mean()), 4), 'min': round(float(wb.min()), 4), 'max': round(float(wb.max()), 4)}
        if 'e_proj.bias' in d:
            eb = d['e_proj.bias'].reshape(-1)
            lrec['e_bias'] = {'mean': round(float(eb.mean()), 4), 'min': round(float(eb.min()), 4), 'max': round(float(eb.max()), 4)}
        if 'write_alpha_raw' in d:
            al = np.clip(softplus(d['write_alpha_raw'].reshape(-1)), 0.1, 8.0)
            lrec['alpha'] = {'mean': round(float(al.mean()), 4), 'min': round(float(al.min()), 4), 'max': round(float(al.max()), 4)}
        if 'route_log_scale' in d:
            tau = np.clip(np.exp(d['route_log_scale'].reshape(-1)), 1.0, 24.0)
            n_cl = int((tau >= 23.99).sum())
            tau_clamped_heads += n_cl
            tau_total_heads += int(tau.size)
            lrec['route_tau'] = {
                'mean': round(float(tau.mean()), 3),
                'min': round(float(tau.min()), 3),
                'max': round(float(tau.max()), 3),
                'n_at_clamp24': n_cl,
                'n_heads': int(tau.size),
            }
        if 'empty_bias' in d:
            em = d['empty_bias'].reshape(-1)
            lrec['empty_bias'] = {'mean': round(float(em.mean()), 4), 'min': round(float(em.min()), 4), 'max': round(float(em.max()), 4)}
        if 'slot_anchors' in d:
            A = d['slot_anchors']  # [H, M, d]
            norms = np.linalg.norm(A, axis=-1, keepdims=True) + 1e-8
            An = A / norms
            G = np.matmul(An, np.swapaxes(An, -1, -2))
            M = G.shape[-1]
            mask = ~np.eye(M, dtype=bool)[None, :, :]
            off = np.abs(G[np.broadcast_to(mask, G.shape)])
            lrec['gram'] = {'max_abs_cos': round(float(off.max()), 4), 'mean_abs_cos': round(float(off.mean()), 4)}
        per_layer[f'L{idx}'] = lrec

    return {
        'checkpoint': str(ckpt_dir.relative_to(ROOT)),
        'n_layers': len(per_layer),
        'lam_decreased_layers': lam_collapsed_layers,
        'total_v4_layers': total_v4_layers,
        'route_tau_clamped24_heads': tau_clamped_heads,
        'route_tau_total_heads': tau_total_heads,
        'layers': per_layer,
    }


def main() -> None:
    targets = {
        'B13-steadyslot-v4-kda': FAIR / 'pretrain/B13/steadyslot-v4-kda/final',
        'B13-steadyslot-v3-kda': FAIR / 'pretrain/B13/steadyslot-kda/final',
        'S2-steadyslot-v4-kda': FAIR / 'pretrain/S2/steadyslot-v4-kda/final',
        'S2-steadyslot-v4-rwkv7': FAIR / 'pretrain/S2/steadyslot-v4-rwkv7/final',
        'S2-steadyslot-v3-kda': FAIR / 'pretrain/S2/steadyslot-kda/final',
        'S2-steadyslot-v3-rwkv7': FAIR / 'pretrain/S2/steadyslot-rwkv7/final',
        'S2-steadyslot-v3-orth-kda': FAIR / 'pretrain/S2/steadyslot-v3-orth-kda/final',
        'S2-steadyslot-v3-orth-rwkv7': FAIR / 'pretrain/S2/steadyslot-v3-orth-rwkv7/final',
    }
    out = {}
    for name, path in targets.items():
        rec = audit_checkpoint(path)
        if rec is not None:
            out[name] = rec
            gmax = max(v['gram']['max_abs_cos'] for v in rec['layers'].values() if 'gram' in v)
            lam_str = ''
            if rec['total_v4_layers'] > 0:
                lams = [v['lam']['mean'] for v in rec['layers'].values() if 'lam' in v]
                lam_str = f" | lam={lams} (dec {rec['lam_decreased_layers']}/{rec['total_v4_layers']})"
            print(f"{name:28s}: max|cos|={gmax:.4f} | tau@24={rec['route_tau_clamped24_heads']}/{rec['route_tau_total_heads']}{lam_str}")

    out_path = FAIR / 'diag/v4_param_audit.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved parameter audit to {out_path}")


if __name__ == '__main__':
    main()
