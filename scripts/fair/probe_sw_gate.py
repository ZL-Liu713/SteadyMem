#!/usr/bin/env python3
"""Mechanistic X-ray probe for SW/MT/KDA gates on dev worlds (fact vs filler vs query tokens).

Measures:
  1) SelectGate s_t distribution (mean, std, min, p10, p50, p90) on fact vs neutral-filler vs query spans
  2) Effective decay log(alpha) & write beta on fact vs filler spans
  3) Slow-channel survival fraction: fraction of (layer, head, key_dim) channels retaining > 0.5
     cumulative weight across the neutral filler span (gap=1024 or 2048).
"""
import argparse, gzip, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.evaluate import load
from steadymem.fair.archs import matched_config, build_model


def load_any(path, arm=None, rung=None):
    p = Path(path)
    if p.is_file() and p.suffix == '.pt':
        assert arm and rung, '--arm and --rung required for .pt checkpoint'
        table = json.loads((ROOT / f'runs/fair/config/matched-{rung}.json').read_text())
        cfg = matched_config(table, arm)
        model = build_model(cfg, arm, device='cuda')
        state = torch.load(p, map_location='cuda', weights_only=False)
        model.load_state_dict(state['model'])
        return model.float().eval()
    return load(str(p), device='cuda', dtype=torch.float32)


def find_spans(case):
    # writer_ids = [fact setup + update] + [neutral filler] ; query_ids = question
    # We approximate fact span as first 128 tokens (or writer_len - gap) and filler as last `gap` tokens of writer
    wlen = len(case['writer_ids'])
    gap = int(case['meta']['gap'])
    fact_end = max(16, wlen - gap)
    filler_start = fact_end
    filler_end = wlen
    q_start = wlen
    q_end = wlen + len(case['query_ids'])
    return (0, fact_end), (filler_start, filler_end), (q_start, q_end)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--arm', default=None)
    ap.add_argument('--rung', default=None)
    ap.add_argument('--cases', default=str(ROOT / 'runs/fair/task/dev.jsonl.gz'))
    ap.add_argument('--gap', type=int, default=1024)
    ap.add_argument('--n-cases', type=int, default=16)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_any(a.model, a.arm, a.rung)

    # Pick n_cases update_t2_B cases at the target gap
    picked = []
    for line in gzip.open(a.cases, 'rt'):
        c = json.loads(line)
        m = c.get('meta', {})
        if m.get('gap') == a.gap and m.get('coordinate') == 'update_t2_B':
            picked.append(c)
            if len(picked) >= a.n_cases:
                break
    assert picked, f'no cases found for gap={a.gap}'

    # Hook ComplexKimiDeltaAttention layers to capture s_t (if present), log_alpha, beta
    kda_layers = [m for m in model.modules() if type(m).__name__ == 'ComplexKimiDeltaAttention']
    assert kda_layers, 'no ComplexKimiDeltaAttention layers found'

    records = {'s_fact': [], 's_filler': [], 's_query': [],
               'g_fact': [], 'g_filler': [], 'b_fact': [], 'b_filler': [],
               'slow_frac': []}

    from fla.layers.complex_kda_layer import compute_gate

    cur_spans = [None]
    handles = []

    def make_hook(layer):
        def pre_hook(mod, inp, kwargs):
            x = inp[0] if inp else kwargs['hidden_states']  # [1, T, D]
            with torch.no_grad():
                (f0, f1), (n0, n1), (q0, q1) = cur_spans[0]
                if hasattr(mod, 'select_gate') and mod.select_gate is not None:
                    s = mod.select_gate(x).float()[0]  # [T, H]
                    records['s_fact'].append(s[f0:f1].cpu())
                    records['s_filler'].append(s[n0:n1].cpu())
                    records['s_query'].append(s[q0:q1].cpu())
                g_raw = mod.f_proj(x).float()
                g_raw = g_raw.view(1, x.shape[1], mod.num_v_heads, mod.head_k_dim)
                _, g = compute_gate(mod.gate, g_raw, mod.A_log, mod.dt_bias, mod.lower_bound)
                g = g[0]  # [T, H, K] <= 0
                b = torch.sigmoid(mod.b_proj(x).float())[0]  # [T, H]
                records['g_fact'].append(g[f0:f1].mean().item())
                records['g_filler'].append(g[n0:n1].mean().item())
                records['b_fact'].append(b[f0:f1].mean().item())
                records['b_filler'].append(b[n0:n1].mean().item())
                cum_g = g[n0:n1].sum(dim=0)  # [H, K]
                slow = (cum_g > -0.693147).float().mean().item()  # exp(cum_g) > 0.5
                records['slow_frac'].append(slow)
        return pre_hook

    for lyr in kda_layers:
        handles.append(lyr.register_forward_pre_hook(make_hook(lyr), with_kwargs=True))

    with torch.no_grad():
        for c in picked:
            cur_spans[0] = find_spans(c)
            ids = torch.tensor([c['writer_ids'] + c['query_ids']], dtype=torch.long, device='cuda')
            _ = model(input_ids=ids, use_cache=False)

    for h in handles:
        h.remove()

    def summarize_tensor_list(lst):
        if not lst:
            return None
        t = torch.cat([x.reshape(-1) for x in lst])
        return {
            'mean': round(t.mean().item(), 5),
            'std': round(t.std().item(), 5),
            'min': round(t.min().item(), 5),
            'p05': round(t.quantile(0.05).item(), 5),
            'p10': round(t.quantile(0.10).item(), 5),
            'p50': round(t.quantile(0.50).item(), 5),
            'p90': round(t.quantile(0.90).item(), 5),
            'max': round(t.max().item(), 5),
            'frac_below_0.5': round((t < 0.5).float().mean().item(), 5),
            'frac_below_0.9': round((t < 0.9).float().mean().item(), 5),
        }

    out = {
        'model': a.model,
        'gap': a.gap,
        'n_cases': len(picked),
        'n_kda_layers': len(kda_layers),
        'select_gate': {
            'fact': summarize_tensor_list(records['s_fact']),
            'filler': summarize_tensor_list(records['s_filler']),
            'query': summarize_tensor_list(records['s_query']),
        },
        'log_alpha_fact_mean': round(sum(records['g_fact']) / len(records['g_fact']), 5),
        'log_alpha_filler_mean': round(sum(records['g_filler']) / len(records['g_filler']), 5),
        'beta_fact_mean': round(sum(records['b_fact']) / len(records['b_fact']), 5),
        'beta_filler_mean': round(sum(records['b_filler']) / len(records['b_filler']), 5),
        'slow_channel_frac_gt_half': round(sum(records['slow_frac']) / len(records['slow_frac']), 5),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
