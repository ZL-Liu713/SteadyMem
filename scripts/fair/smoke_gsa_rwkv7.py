#!/usr/bin/env python3
"""Match gsa-rwkv7 (3:1 64-slot GSA inside RWKV-7) to S-rung parameter target and smoke-test on GPU."""
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from steadymem.fair.archs import match, make_config, build_model


def main():
    p = ROOT / 'runs/fair/config/matched-S.json'
    tbl = json.loads(p.read_text())
    m = match('gsa-rwkv7', 'S', tbl['target_N'])
    m['delta_pct'] = 100.0 * (m['N'] - tbl['target_N']) / tbl['target_N']
    tbl['arms']['gsa-rwkv7'] = m
    p.write_text(json.dumps(tbl, indent=1))
    print('Matched gsa-rwkv7:', m, flush=True)

    cfg = make_config('gsa-rwkv7', 'S', m['d_ffn'])
    mdl = build_model(cfg, 'gsa-rwkv7', device='cuda').to(torch.bfloat16)
    x = torch.randint(10, 1000, (1, 256), device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = mdl(input_ids=x, labels=x)
    y.loss.backward()
    with torch.no_grad():
        mdl_f = mdl.float().eval()
        o = mdl_f(input_ids=x[:, :200], use_cache=True)
        o2 = mdl_f(input_ids=x[:, 200:201], past_key_values=o.past_key_values, use_cache=True)
        assert torch.isfinite(o2.logits).all()
    print('gsa-rwkv7 forward/backward/decode OK, loss=', float(y.loss), flush=True)


if __name__ == '__main__':
    main()
