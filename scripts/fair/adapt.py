#!/usr/bin/env python3
"""Task adaptation of a pretrained arm on Native 14-view bundles (identical for every arm).

bf16 autocast with fp32 master weights (the pretraining regime; two arms' chunk kernels
refuse fp32 in training, so one precision for all), 256 steps x 4 bundles,
loss 0.5*mean(12 supported views) + 0.5*mean(2 missing views), cosine with 16-step
warm-up to lr/10, AdamW (0.9, 0.95), grad clip 1.0.

Modes
  full    all parameters, CE                         (primary adaptation, every arm)
  gatekl  only the arm's decay/write gate parameters, CE + retention KL (phase-1 method);
          defined for arms with input-dependent decay/write gates (GATE_PATTERNS)
"""
import argparse, gzip, json, math, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401

GATE_PATTERNS = {
    'kda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias'),
    'ckda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias'),
    'kda-hybrid': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias'),
    'sw-kda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias', 'attn.select_gate'),
    'mt-kda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias'),
    'swmt-kda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias', 'attn.select_gate'),
    'gdn': ('attn.a_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias'),
    'gdp': ('attn.a_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias'),
    'comba': ('attn.a_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias', 'attn.decay'),
    'gdn2': ('attn.f_proj', 'attn.b_proj', 'attn.w_proj', 'attn.A_log', 'attn.dt_bias'),
    'steadyslot-kda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias', 'attn.w_proj', 'attn.route_log_scale', 'attn.write_alpha_raw', 'attn.empty_bias', 'attn.slot_anchors'),
    'steadyslot-ckda': ('attn.f_proj', 'attn.b_proj', 'attn.A_log', 'attn.dt_bias', 'attn.w_proj', 'attn.route_log_scale', 'attn.write_alpha_raw', 'attn.empty_bias', 'attn.slot_anchors'),
}


def lr_at(step, peak, total, warmup=16):
    if step <= warmup:
        return peak * step / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='pretrained dir (config.json + model.safetensors)')
    ap.add_argument('--arm', required=True); ap.add_argument('--mode', required=True, choices=['full', 'gatekl', 'fullkl', 'lora'])
    ap.add_argument('--data', default=str(ROOT / 'runs/fair/task/adapt-train.jsonl.gz'))
    ap.add_argument('--lr', type=float, required=True); ap.add_argument('--kl-weight', type=float, default=1.0)
    ap.add_argument('--l2sp-weight', type=float, default=0.0, help='L2-SP regularization pulling trainable params toward pretrained theta_0')
    ap.add_argument('--freeze-anchors', action='store_true', help='freeze SteadySlot prototype routing anchors and scale')
    ap.add_argument('--lora-rank', type=int, default=16, help='LoRA rank when --mode lora')
    ap.add_argument('--lora-alpha', type=float, default=32.0, help='LoRA alpha when --mode lora')
    ap.add_argument('--unfreeze-slot-gates', action='store_true',
                    help='ablation for --mode lora: also unfreeze tiny SteadySlot salience/overwrite/recency gate params')
    ap.add_argument('--weight-decay', type=float, default=None, help='override AdamW weight decay')
    ap.add_argument('--missing-weight', type=float, default=0.5, help='total loss share on the 2 missing views (default 0.5; uniform is 2/14~0.143)')
    ap.add_argument('--steps', type=int, default=256); ap.add_argument('--bundles-per-step', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', required=True)
    ap.add_argument('--precision', default='bf16', choices=['bf16', 'tf32'],
                    help='bf16 autocast (default) or fp32+TF32 (for precision-sensitive KDA ablation)')
    ap.add_argument('--grad-ckpt', action='store_true', help='enable gradient checkpointing (only needed for 1.3B)')
    ap.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget per causal right-padded micro-batch')
    ap.add_argument('--hybrid-window', type=int, default=None, help='optional sliding-window size on Hybrid full-attention layers during adaptation')
    ap.add_argument('--hybrid-sink', type=int, default=0, help='number of initial StreamingLLM attention-sink tokens when --hybrid-window is set')
    args = ap.parse_args()
    import torch, torch.nn.functional as F
    from steadymem.fair.evaluate import load, save
    from steadymem.research.native_kda_reliability.data import TRAIN_COORDINATES
    from steadymem.research.native_kda_reliability.training import KEEP_REFERENCES
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    bundles = [json.loads(l) for l in gzip.open(args.data, 'rt')]
    random.Random(2026112640 + args.seed).shuffle(bundles)
    need = args.steps * args.bundles_per_step
    order = (bundles * (need // len(bundles) + 1))[:need]
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    import contextlib
    amp_ctx = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if args.precision == 'bf16' else contextlib.nullcontext
    model = load(args.model, dtype=torch.float32, for_training=True); model.train()
    if args.hybrid_window is not None:
        from steadymem.fair.window_patch import apply_hybrid_window_patch
        apply_hybrid_window_patch(model, window_size=args.hybrid_window, sink_tokens=args.hybrid_sink)
    if args.grad_ckpt and hasattr(model, 'gradient_checkpointing_enable'):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        except Exception:
            pass
    pats = GATE_PATTERNS.get(args.arm) if args.mode == 'gatekl' else None
    if args.mode == 'gatekl' and pats is None:
        raise SystemExit(f'gatekl undefined for arm {args.arm}')
    lora_wrappers = []
    if args.mode == 'lora':
        import torch.nn as nn
        class LoRALinear(nn.Module):
            def __init__(self, base: nn.Linear, r: int, alpha: float):
                super().__init__()
                self.base = base
                for bp in self.base.parameters():
                    bp.requires_grad_(False)
                self.scale = alpha / r
                self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
                self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            @property
            def weight(self):
                return self.base.weight + ((self.lora_B @ self.lora_A) * self.scale).to(self.base.weight.dtype)
            @property
            def bias(self):
                return self.base.bias
            def forward(self, x):
                out = self.base(x)
                dx = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
                return out + dx.to(out.dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        for parent_name, mod in list(model.named_modules()):
            if parent_name == '' or 'embed' in parent_name or 'lm_head' in parent_name:
                continue
            for child_name, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= 64 and child_name != 'lm_head':
                    wrap = LoRALinear(child, args.lora_rank, args.lora_alpha)
                    setattr(mod, child_name, wrap)
                    lora_wrappers.append((mod, child_name, wrap))
        if args.unfreeze_slot_gates:
            slot_gate_keys = (
                'w_proj', 'e_proj', 'ovr_alpha_raw', 'write_alpha_raw',
                'slot_recency_raw', 'empty_bias', 'route_log_scale', 'readout_log_scale',
            )
            for n, p in model.named_parameters():
                if any(k in n for k in slot_gate_keys):
                    p.requires_grad_(True)
    else:
        anchor_keys = ('slot_anchors', 'route_log_scale')
        for n, p in model.named_parameters():
            req = (pats is None or any(k in n for k in pats))
            if args.freeze_anchors and any(ak in n for ak in anchor_keys):
                req = False
            p.requires_grad_(req)
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    seen_ids = set()
    params = []
    init_ref = []
    for n, p in named_trainable:
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        params.append(p)
        if args.l2sp_weight > 0.0:
            init_ref.append((p, p.detach().clone()))
    wd = args.weight_decay if args.weight_decay is not None else (0.1 if args.mode in ('full', 'fullkl') else 0.0)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .95), weight_decay=wd)
    use_kl = args.mode in ('gatekl', 'fullkl')
    meta = {**vars(args), 'trainable': sum(p.numel() for p in params), 'bundles': len(bundles)}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    log = (out / 'updates.jsonl').open('w'); t0 = time.time()
    EOS = 2

    def run_microbatches(items, refs, save_refs=False):
        """Run causal right-padded micro-batches sorted by length (exact for causal models)."""
        ce_sum = 0.0
        items = sorted(items, key=lambda it: len(it[2]['input_ids']))
        i = 0
        while i < len(items):
            # Greedily pack items of similar length within max_batch_tokens (cap at 8 seqs)
            batch_items = [items[i]]
            max_len = len(items[i][2]['input_ids'])
            j = i + 1
            while j < len(items) and len(batch_items) < 8:
                cand_len = len(items[j][2]['input_ids'])
                if cand_len * (len(batch_items) + 1) > args.max_batch_tokens:
                    break
                batch_items.append(items[j])
                max_len = cand_len
                j += 1
            i = j

            bsz = len(batch_items)
            # Round padded length up to a small fixed bucket set to avoid Triton autotuning churn
            pad_len = next((b for b in (256, 512, 1024, 2048, 3072, 4096) if b >= max_len), ((max_len + 255) // 256) * 256)
            ids = torch.full((bsz, pad_len), EOS, dtype=torch.long, device='cuda')
            spans = []
            for row, (b_idx, name, v) in enumerate(batch_items):
                seq = v['input_ids']
                L = len(seq)
                ids[row, :L] = torch.tensor(seq, dtype=torch.long, device='cuda')
                first = next(k for k, lab in enumerate(v['labels']) if lab != -100)
                tgt = torch.tensor(v['labels'][first:L], dtype=torch.long, device='cuda')
                spans.append((row, b_idx, name, first, L, tgt))

            with amp_ctx():
                all_logits = model(input_ids=ids, use_cache=False).logits
            obj_batch = None
            for row, b_idx, name, first, L, tgt in spans:
                logits = all_logits[row, first - 1:L - 1].float()
                ce = F.cross_entropy(logits, tgt)
                w_m = args.missing_weight
                obj = ((w_m / 2) if name.startswith('missing_') else ((1.0 - w_m) / 12)) * ce
                ce_sum += float(obj) / args.bundles_per_step
                if use_kl:
                    if save_refs and name in ('t0_A', 't0_B'):
                        refs[(b_idx, name)] = F.log_softmax(logits, -1).detach()
                    elif name in KEEP_REFERENCES:
                        rkey = (b_idx, KEEP_REFERENCES[name])
                        if rkey in refs and refs[rkey].shape == logits.shape:
                            ref = refs[rkey]; cur = F.log_softmax(logits, -1)
                            obj = obj + args.kl_weight * (ref.exp() * (ref - cur)).sum(-1).mean() / 8
                obj_batch = obj if obj_batch is None else (obj_batch + obj)
            (obj_batch / args.bundles_per_step).backward()
        return ce_sum

    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.lr, args.steps)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True); ce_tot = 0.0
        step_bundles = order[(step - 1) * args.bundles_per_step: step * args.bundles_per_step]
        refs = {}
        ref_items, other_items = [], []
        for b_idx, bundle in enumerate(step_bundles):
            for name in TRAIN_COORDINATES:
                v = bundle['views'][name]
                if use_kl and name in ('t0_A', 't0_B'):
                    ref_items.append((b_idx, name, v))
                else:
                    other_items.append((b_idx, name, v))
        if ref_items:
            ce_tot += run_microbatches(ref_items, refs, save_refs=True)
        if other_items:
            ce_tot += run_microbatches(other_items, refs, save_refs=False)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
        if args.l2sp_weight > 0.0 and init_ref:
            # Decoupled L2-SP shrinkage toward pretrained weights theta_0 (AdamW-consistent)
            alpha_sp = min(0.5, lr * args.l2sp_weight)
            with torch.no_grad():
                for p, p0 in init_ref:
                    p.data.add_(p0 - p.data, alpha=alpha_sp)
        log.write(json.dumps({'step': step, 'lr': lr, 'ce': ce_tot, 'gnorm': gn, 'elapsed': round(time.time() - t0, 1)}) + '\n'); log.flush()
    if lora_wrappers:
        with torch.no_grad():
            for mod, child_name, wrap in lora_wrappers:
                delta = (wrap.lora_B @ wrap.lora_A) * wrap.scale
                wrap.base.weight.add_(delta.to(wrap.base.weight.dtype))
                setattr(mod, child_name, wrap.base)
    model.eval(); save(model, out / 'final')
    meta.update(status='complete', seconds=time.time() - t0); (out / 'meta.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
