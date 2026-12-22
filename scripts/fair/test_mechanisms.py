#!/usr/bin/env python3
"""P0 checks for the new mechanisms and every arm (XS geometry, one GPU).

    python scripts/fair/test_mechanisms.py            # mechanism checks + every arm, one subprocess per arm
    python scripts/fair/test_mechanisms.py ARM        # one arm only (what the parent spawns)

1. identity: SW with s == 1 and MT with c_h == 1 give KDA's logits exactly (same weights).
2. exactness: the wrapped pre-activations reproduce f*log(alpha) and s*beta.
3. every arm: forward + backward at T=4096 in bf16 autocast (finite loss and grads);
   cached greedy decoding (prefix + 8 tokens) agrees with the uncached forward.
"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs/fair/p0'


def arm_check(arm):
    import steadymem.fair  # noqa: F401
    import torch
    from steadymem.fair.archs import make_config, build_model
    torch.manual_seed(0)
    cfg = make_config(arm, 'XS', d_ffn=1024, n_layers=8 if arm in ('mamba2', 'llmamba2') else None)
    m = build_model(cfg, arm, device='cuda'); m.train()
    ids = torch.randint(3, 32000, (2, 4096), device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = m(input_ids=ids, labels=ids).loss
    loss.backward()
    finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    m.eval(); m.float(); torch.backends.cuda.matmul.allow_tf32 = True
    from steadymem.fair.archs import fp32_ready; fp32_ready(m)
    pre = torch.randint(3, 32000, (2, 300), device='cuda')
    with torch.no_grad():
        o = m(input_ids=pre, use_cache=True); cache = o.past_key_values
        nxt = o.logits[:, -1].argmax(-1, keepdim=True); seq = [nxt]
        for _ in range(7):
            o = m(input_ids=nxt, past_key_values=cache, use_cache=True); cache = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1, keepdim=True); seq.append(nxt)
        gen = torch.cat(seq, 1)
        full = m(input_ids=torch.cat([pre, gen[:, :-1]], 1)).logits[:, 299:].argmax(-1)
    return {'loss': round(float(loss), 3), 'finite_grad': finite, 'cached_eq_uncached': float((full == gen).float().mean())}


def mechanism_checks():
    import steadymem.fair  # noqa: F401
    import torch
    from steadymem.fair.archs import make_config, build_model
    from steadymem.fair import mechanisms as mech
    from fla.layers.complex_kda_layer import compute_gate
    torch.manual_seed(0); r = {}
    x = torch.randint(3, 32000, (2, 512), device='cuda')
    for name in ('sw', 'mt', 'swmt'):
        a = build_model(make_config('kda', 'XS', d_ffn=1024), 'kda', device='cuda').float().eval()
        b = build_model(make_config('kda', 'XS', d_ffn=1024), 'kda', device='cuda').float().eval()
        b.load_state_dict(a.state_dict()); mech.install(b, name, select_init_bias=40.0)
        for m in b.modules():
            if isinstance(m, mech.ScaledDecay) and m.head_scale is not None:
                m.head_scale.fill_(1.0)
        with torch.no_grad():
            r[f'identity_{name}_maxdiff'] = float((a(x).logits - b(x).logits).abs().max())
    layer = next(m for m in build_model(make_config('sw-kda', 'XS', d_ffn=1024), 'sw-kda', device='cuda').float().modules()
                 if type(m).__name__ == 'ComplexKimiDeltaAttention')
    with torch.no_grad():
        layer.select_gate.proj.weight.normal_(0, 0.5)
        h = torch.randn(1, 64, layer.hidden_size, device='cuda')
        s = layer.select_gate(h)
        z_raw = layer.f_proj.inner(h).float().unflatten(-1, (layer.num_v_heads, layer.head_k_dim))
        _, g_raw = compute_gate('sigmoid', z_raw, layer.A_log, layer.dt_bias, layer.lower_bound)
        z_new = layer.f_proj(h).unflatten(-1, (layer.num_v_heads, layer.head_k_dim))
        _, g_new = compute_gate('sigmoid', z_new, layer.A_log, layer.dt_bias, layer.lower_bound)
        r['decay_rel_err'] = float(((g_new - s.unsqueeze(-1) * g_raw).abs() / g_raw.abs().clamp_min(1e-6)).max())
        r['beta_abs_err'] = float((torch.sigmoid(layer.b_proj(h)) - s * torch.sigmoid(layer.b_proj.inner(h).float())).abs().max())
        r['s_range'] = [float(s.min()), float(s.max())]
    mt = next(m for m in build_model(make_config('mt-kda', 'XS', d_ffn=1024), 'mt-kda', device='cuda').modules()
              if isinstance(m, mech.ScaledDecay))
    r['mt_head_scale'] = [round(float(v), 6) for v in mt.head_scale]
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        print('RESULT ' + json.dumps(arm_check(sys.argv[1])), flush=True); return
    from steadymem.fair.archs import ARMS
    results = {'mechanisms': mechanism_checks(), 'arms': {}}
    print(json.dumps(results['mechanisms']), flush=True)
    for arm in ARMS:
        p = subprocess.run([sys.executable, __file__, arm], capture_output=True, text=True, timeout=1800)
        line = next((l for l in p.stdout.splitlines() if l.startswith('RESULT ')), None)
        results['arms'][arm] = json.loads(line[7:]) if line else {'exit': p.returncode, 'stderr_tail': p.stderr[-600:]}
        print(arm, json.dumps(results['arms'][arm])[:300], flush=True)
        (OUT / 'test_mechanisms.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
