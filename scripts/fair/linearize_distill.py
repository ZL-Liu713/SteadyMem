#!/usr/bin/env python3
"""Two-Stage Teacher-Aligned O(T) -> O(1) Linearization for 1.36B SteadySlot-v3 (Pillar 2).

Fixes the uniform high-LR (3e-4) continuation drift of the naive 2.0B run at the EXACT
same 2.0B token budget (3,814 steps x 128 x 4096 = 1,999,634,432 tokens):

  Stage 1 (0.3B tokens, 572 steps):
    - Freeze all 18 KDA layers, 24 MLPs, norms, embeddings, and lm_head at their 100B optimum.
    - Train ONLY the 6 warm-started SteadySlot-v3 layers (layers {3,7,11,15,19,23}) with:
        L = 0.3 * CE + 0.7 * KL(p_teacher || p_student) + 1.0 * LayerRelMSE + 0.1 * L_orth
      where LayerRelMSE matches each SteadySlot layer's output [B,T,D] to the frozen
      100B Hybrid teacher's attention output at the same layer.

  Stage 2 (1.7B tokens, 3,242 steps, contiguous non-overlapping FineWeb-Edu windows):
    - Unfreeze all 24 layers with differential learning rates:
        * Backbone (18 KDA + 24 MLPs + norms + embeds + lm_head): peak 3e-5 -> 3e-6
        * 6 SteadySlot layers: peak 2e-4 -> 2e-5
    - Loss: 0.5 * CE + 0.5 * KL(p_teacher || p_student) + 0.1 * L_orth
    - Zero data repetition; exact same held-out validation shard (003_00001).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401
from scripts.fair.pretrain import Corpus, SEQ, ORDER_SEED, lr_at


def chunked_kl_and_ce(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient shifted CE + forward KL(p_teacher || p_student) over flattened tokens.

    Avoids materializing two [B, T, V] fp32 softmax tensors simultaneously on HBM.
    """
    # Shift next-token alignment: predict targets[:, 1:] from logits[:, :-1]
    s_flat = s_logits[:, :-1, :].reshape(-1, s_logits.size(-1))
    t_flat = t_logits[:, :-1, :].reshape(-1, t_logits.size(-1))
    y_flat = targets[:, 1:].reshape(-1)
    N = y_flat.numel()
    ce_sum = s_logits.new_zeros((), dtype=torch.float32)
    kl_sum = s_logits.new_zeros((), dtype=torch.float32)
    for i in range(0, N, chunk_tokens):
        j = min(i + chunk_tokens, N)
        sl = s_flat[i:j].float()
        tl = t_flat[i:j].float()
        yy = y_flat[i:j]
        log_ps = F.log_softmax(sl, dim=-1)
        with torch.no_grad():
            log_pt = F.log_softmax(tl, dim=-1)
            pt = log_pt.exp()
        ce_c = F.nll_loss(log_ps, yy, reduction='sum')
        # KL(pt || ps) = sum_v pt * (log_pt - log_ps)
        kl_c = (pt * (log_pt - log_ps)).sum()
        ce_sum = ce_sum + ce_c
        kl_sum = kl_sum + kl_c
    return ce_sum / N, kl_sum / N


def load_hybrid_base(src: Path, device: str = 'cuda'):
    import fla.models  # noqa: F401
    from transformers import AutoConfig, AutoModelForCausalLM
    from safetensors.torch import load_file
    cfg = AutoConfig.from_pretrained(src)
    cfg.fuse_cross_entropy = False
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(cfg)
    state = load_file(str(src / 'model.safetensors'), device=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'load_hybrid_base mismatch: missing {missing[:5]} unexpected {unexpected[:5]}')
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', default=str(ROOT / 'models/kda-sigmoid-hybrid-1.3B-100B'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage1-tokens', type=float, default=0.3e9)
    ap.add_argument('--stage2-tokens', type=float, default=1.7e9)
    ap.add_argument('--batch-seqs', type=int, default=128)
    ap.add_argument('--micro', type=int, default=4)
    ap.add_argument('--stage1-lr', type=float, default=5e-4)
    ap.add_argument('--stage2-slot-lr', type=float, default=2e-4)
    ap.add_argument('--stage2-backbone-lr', type=float, default=3e-5)
    ap.add_argument('--orth-weight', type=float, default=0.1)
    ap.add_argument('--stage1-mse-weight', type=float, default=1.0)
    ap.add_argument('--stage1-kl-weight', type=float, default=0.7)
    ap.add_argument('--stage2-kl-weight', type=float, default=0.5)
    ap.add_argument('--val-every', type=int, default=250)
    ap.add_argument('--val-windows', type=int, default=128)
    ap.add_argument('--ckpt-every', type=int, default=500)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--max-steps', type=int, default=None, help='smoke test cap')
    args = ap.parse_args()

    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    batch = args.batch_seqs
    assert batch % (world * args.micro) == 0, (batch, world, args.micro)
    accum = batch // (world * args.micro)
    s1_steps = int(args.stage1_tokens // (batch * SEQ))
    s2_steps = int(args.stage2_tokens // (batch * SEQ))
    total_steps = s1_steps + s2_steps
    s1_warmup = max(25, int(0.05 * s1_steps))
    s2_warmup = max(50, int(0.03 * s2_steps))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    teacher_path = Path(args.teacher)

    # 1. Load frozen bf16 teacher
    teacher, _ = load_hybrid_base(teacher_path, device='cuda')
    teacher.to(dtype=torch.bfloat16).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2. Build student warm-started from teacher with SteadySlot-v3 (NO B_ver, Parseval regularized)
    student, cfg = load_hybrid_base(teacher_path, device='cuda')
    from steadymem.fair.steadyslot import SteadySlotAttention, install_steadyslot
    install_steadyslot(
        student,
        num_slots=64,
        chunk_size=128,
        stride=4,
        use_salience=True,
        use_local_bias=True,
        freeze_anchors=False,
        warm_start=True,
        version=3,
    )
    ss_layers = list(student.config.steadymem_mechanism['layers'])
    ss_mods = [student.model.layers[i].attn for i in ss_layers]
    assert all(isinstance(m, SteadySlotAttention) for m in ss_mods)
    n_params = sum(p.numel() for p in {id(p): p for p in student.parameters()}.values())

    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    # Register forward hooks for Stage-1 attention output alignment
    t_outs: dict[int, torch.Tensor] = {}
    s_outs: dict[int, torch.Tensor] = {}
    capture_layer_outs = [False]

    def _make_hook(store: dict, lid: int, detach: bool):
        def _hook(_mod, _inp, output):
            if capture_layer_outs[0]:
                y = output[0] if isinstance(output, tuple) else output
                store[lid] = y.detach() if detach else y
        return _hook

    for lid in ss_layers:
        teacher.model.layers[lid].attn.register_forward_hook(_make_hook(t_outs, lid, detach=True))
        student.model.layers[lid].attn.register_forward_hook(_make_hook(s_outs, lid, detach=False))

    # Build corpus & validation windows
    corpus = Corpus()
    need = total_steps * batch
    assert need <= corpus.n_windows, f'need {need} windows, corpus has {corpus.n_windows}'
    val = torch.tensor(np.stack(corpus.valid_windows(args.val_windows)))

    # Resume state if checkpoint.pt exists
    start_step = 0
    ck = out / 'checkpoint.pt'
    resume_opt_state = None
    resume_stage = None
    if ck.exists():
        st = torch.load(ck, map_location='cuda', weights_only=False)
        student.load_state_dict(st['model'])
        start_step = int(st['step'])
        resume_stage = int(st.get('stage', 1 if start_step < s1_steps else 2))
        resume_opt_state = st.get('opt')
        if rank == 0:
            print(f'[resume] loaded step={start_step} stage={resume_stage}', flush=True)

    meta = {
        **vars(args),
        'world': world,
        'accum': accum,
        's1_steps': s1_steps,
        's2_steps': s2_steps,
        'total_steps': total_steps,
        'n_params': n_params,
        'ss_layers': ss_layers,
        'order_seed': ORDER_SEED,
        'corpus_windows': corpus.n_windows,
        'config': student.config.to_dict(),
    }
    if rank == 0:
        (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
        log = (out / 'train.jsonl').open('a')

    def jlog(rec):
        if rank == 0:
            try:
                log.write(json.dumps(rec) + '\n')
                log.flush()
            except OSError:
                pass

    def validate():
        student.eval()
        capture_layer_outs[0] = False
        tot = 0.0
        n = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for j in range(rank, len(val), world):
                w = val[j:j + 1].cuda()
                x = w[:, :-1].contiguous()
                loss = student(input_ids=x, labels=x).loss
                tot += float(loss)
                n += 1
        t = torch.tensor([tot, n], device='cuda')
        dist.all_reduce(t)
        student.train()
        return float(t[0] / t[1])

    def build_stage(stage: int):
        """Configure trainable params, DDP, and optimizer for Stage 1 or Stage 2."""
        ss_param_ids = {id(p) for m in ss_mods for p in m.parameters()}
        for p in student.parameters():
            if stage == 1:
                p.requires_grad_(id(p) in ss_param_ids)
            else:
                p.requires_grad_(True)
        student.train()
        ddp = DDP(student, device_ids=[local], find_unused_parameters=False, gradient_as_bucket_view=True)

        slot_decay, slot_nodecay, bb_decay, bb_nodecay = [], [], [], []
        seen = set()
        for p in student.parameters():
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            is_nd = (p.ndim < 2 or getattr(p, '_no_weight_decay', False))
            if id(p) in ss_param_ids:
                (slot_nodecay if is_nd else slot_decay).append(p)
            else:
                (bb_nodecay if is_nd else bb_decay).append(p)

        groups = [
            {'params': slot_decay, 'weight_decay': 0.1, 'lr': args.stage1_lr if stage == 1 else args.stage2_slot_lr, 'role': 'slot'},
            {'params': slot_nodecay, 'weight_decay': 0.0, 'lr': args.stage1_lr if stage == 1 else args.stage2_slot_lr, 'role': 'slot'},
        ]
        if stage == 2:
            groups.extend([
                {'params': bb_decay, 'weight_decay': 0.1, 'lr': args.stage2_backbone_lr, 'role': 'backbone'},
                {'params': bb_nodecay, 'weight_decay': 0.0, 'lr': args.stage2_backbone_lr, 'role': 'backbone'},
            ])
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
        n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
        if rank == 0:
            print(f'[stage {stage}] trainable params: {n_train / 1e6:.2f}M / {n_params / 1e6:.2f}M', flush=True)
        return ddp, opt

    # Initial step-0 validation before training
    if start_step == 0:
        v0 = validate()
        if rank == 0:
            rec0 = {'step': 0, 'stage': 1, 'val_loss': round(v0, 4)}
            jlog(rec0)
            print(json.dumps(rec0), flush=True)

    cur_stage = 1 if start_step < s1_steps else 2
    ddp, opt = build_stage(cur_stage)
    if resume_opt_state is not None and resume_stage == cur_stage:
        opt.load_state_dict(resume_opt_state)
        resume_opt_state = None

    t0 = time.time()
    tok_since = 0
    end_step = total_steps if args.max_steps is None else min(total_steps, start_step + args.max_steps)

    for step in range(start_step, end_step):
        stage = 1 if step < s1_steps else 2
        if stage != cur_stage:
            # Save Stage-1 final snapshot & transition cleanly to Stage 2
            if rank == 0:
                from steadymem.fair.evaluate import save
                save(student, out / 'stage1')
                print(f'[stage transition] saved stage1 checkpoint at step {step}', flush=True)
            dist.barrier()
            del ddp, opt
            torch.cuda.empty_cache()
            cur_stage = stage
            ddp, opt = build_stage(cur_stage)

        # Compute stage-specific cosine LRs
        if stage == 1:
            lr_slot = lr_at(step, args.stage1_lr, s1_steps, s1_warmup)
            lr_bb = 0.0
        else:
            s2_i = step - s1_steps
            lr_slot = lr_at(s2_i, args.stage2_slot_lr, s2_steps, s2_warmup)
            lr_bb = lr_at(s2_i, args.stage2_backbone_lr, s2_steps, s2_warmup)
        for g in opt.param_groups:
            g['lr'] = lr_slot if g['role'] == 'slot' else lr_bb

        base = step * batch + rank * accum * args.micro
        ce_acc = 0.0
        kl_acc = 0.0
        mse_acc = 0.0
        orth_acc = 0.0
        use_mse = (stage == 1 and args.stage1_mse_weight > 0.0)

        for m in range(accum):
            idx = range(base + m * args.micro, base + (m + 1) * args.micro)
            w = torch.from_numpy(np.stack([corpus.window(i) for i in idx])).cuda(non_blocking=True)
            x = w[:, :-1].contiguous()
            ctx = ddp.no_sync() if m < accum - 1 else torch.enable_grad()

            t_outs.clear()
            s_outs.clear()
            capture_layer_outs[0] = use_mse
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                t_logits = teacher(input_ids=x).logits

            with ctx, torch.autocast('cuda', dtype=torch.bfloat16):
                s_logits = ddp(input_ids=x).logits
                capture_layer_outs[0] = False
                ce_loss, kl_loss = chunked_kl_and_ce(s_logits, t_logits, x, chunk_tokens=2048)
                if stage == 1:
                    w_kl = args.stage1_kl_weight
                    total_loss = (1.0 - w_kl) * ce_loss + w_kl * kl_loss
                else:
                    w_kl = args.stage2_kl_weight
                    total_loss = (1.0 - w_kl) * ce_loss + w_kl * kl_loss

                mse_loss = s_logits.new_zeros((), dtype=torch.float32)
                if use_mse:
                    for lid in ss_layers:
                        yt = t_outs[lid].float()
                        ys = s_outs[lid].float()
                        denom = yt.pow(2).mean().clamp_min(1e-4)
                        mse_loss = mse_loss + (ys - yt).pow(2).mean() / denom
                    mse_loss = mse_loss / len(ss_layers)
                    total_loss = total_loss + args.stage1_mse_weight * mse_loss

                orth_loss = s_logits.new_zeros((), dtype=torch.float32)
                if args.orth_weight > 0.0:
                    orth_loss = sum(mod.orthogonality_loss() for mod in ss_mods) / len(ss_mods)
                    total_loss = total_loss + args.orth_weight * orth_loss

                loss = total_loss / accum
            loss.backward()
            t_outs.clear()
            s_outs.clear()
            del t_logits, s_logits
            ce_acc += float(ce_loss) / accum
            kl_acc += float(kl_loss) / accum
            mse_acc += float(mse_loss) / accum
            orth_acc += float(orth_loss) / accum

        gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        tok_since += batch * SEQ

        if (step + 1) % 20 == 0 or step == start_step or step + 1 == s1_steps or args.max_steps is not None:
            stats = torch.tensor([ce_acc, kl_acc, mse_acc, orth_acc], device='cuda')
            dist.all_reduce(stats)
            stats /= world
            el = time.time() - t0
            rec = {
                'step': step + 1,
                'stage': stage,
                'ce': round(float(stats[0]), 4),
                'kl': round(float(stats[1]), 4),
                'mse': round(float(stats[2]), 4),
                'orth': round(float(stats[3]), 5),
                'lr_slot': round(lr_slot, 7),
                'lr_bb': round(lr_bb, 7),
                'gnorm': round(gnorm, 3),
                'tok_s': round(tok_since / max(el, 1e-6), 1),
                'elapsed': round(el, 1),
                'mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            if rank == 0:
                jlog(rec)
                if (step + 1) % 100 == 0 or step == start_step or step + 1 == s1_steps or args.max_steps is not None:
                    print(json.dumps(rec), flush=True)
            if not math.isfinite(float(stats[0])) or not math.isfinite(float(stats[1])):
                if rank == 0:
                    print(f'ABORT: non-finite loss at step {step + 1}', flush=True)
                dist.destroy_process_group()
                sys.exit(2)
            t0, tok_since = time.time(), 0

        if (step + 1) % args.val_every == 0 or step + 1 == s1_steps or step + 1 == total_steps:
            v = validate()
            if rank == 0:
                vrec = {'step': step + 1, 'stage': stage, 'val_loss': round(v, 4), 'ppl': round(math.exp(v), 3)}
                jlog(vrec)
                print(json.dumps(vrec), flush=True)

        if rank == 0 and ((step + 1) % args.ckpt_every == 0 or step + 1 == s1_steps):
            try:
                torch.save({'model': student.state_dict(), 'opt': opt.state_dict(), 'step': step + 1, 'stage': stage}, str(ck) + '.tmp')
                os.replace(str(ck) + '.tmp', ck)
            except OSError as e:
                print(f'[warn] ckpt failed at step {step + 1}: {e}', flush=True)

        if step + 1 == total_steps and rank == 0:
            from steadymem.fair.evaluate import save
            save(student, out / 'final')
            meta['status'] = 'complete'
            (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
            if ck.exists():
                ck.unlink()
            print(f'[COMPLETE] saved aligned 1.36B model to {out / "final"}', flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
