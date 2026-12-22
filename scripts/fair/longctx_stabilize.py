#!/usr/bin/env python3
"""Stage-3 Long-Context Coupled Co-Adaptation (16k stabilization) for SteadySlot-v3-Align.

Diagnosed root cause of 4k-only teacher distillation cliff:
  Distilling a 4k-trained NoPE Hybrid teacher on L=4096 with nearly-frozen KDA layers
  (lr_bb=3e-5) recovers 100% of short-context quality (val_loss=1.9777, lm-eval=59.10%),
  but preserves the 18 KDA layers' implicit dependency on 4k full-attention residuals,
  causing hidden-state drift beyond 4k-8k (books 8-16k PPL >2000, G1' 32k = 0%).

Fix:
  Brief 0.25B-token coupled co-adaptation on L=16,384 sequences (all 24 layers unfrozen,
  pure CE + Parseval orth_weight=0.1, gentle cosine lr=1e-4 -> 1e-5, warmup 40 steps).
  Monitors BOTH exact 4k held-out val_loss (128 windows of 003_00001) AND 16k continuous
  book PPL ([0-4k, 4-8k, 8-12k, 12-16k]) every 100 steps.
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
from scripts.fair.pretrain import DATA, lr_at

LC_SEED = 2026122116


class LongCorpus:
    def __init__(self, seq_len: int = 16384, data: Path = DATA):
        man = json.loads((data / 'manifest.json').read_text())
        names = [Path(s['src']).stem for s in man['shards']]
        self.train = [np.memmap(data / f'{n}.bin', dtype=np.uint16, mode='r') for n in names[:-1]]
        self.valid = np.memmap(data / f'{names[-1]}.bin', dtype=np.uint16, mode='r')
        self.seq_len = seq_len
        counts = [(len(a) - 1) // seq_len for a in self.train]
        shard = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])
        offs = np.concatenate([np.arange(c, dtype=np.int64) * seq_len for c in counts])
        perm = np.random.default_rng(LC_SEED).permutation(len(shard))
        self.shard, self.offs = shard[perm], offs[perm]
        self.n_windows = len(perm)

    def window(self, i: int) -> np.ndarray:
        s, o = self.shard[i], self.offs[i]
        return np.asarray(self.train[s][o:o + self.seq_len + 1], dtype=np.int64)

    def valid_4k_windows(self, n: int = 128) -> list[np.ndarray]:
        return [np.asarray(self.valid[j * 4096:(j + 1) * 4096 + 1], dtype=np.int64) for j in range(n)]


def chunked_lm_ce(model_ddp, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Memory-efficient shifted cross-entropy on long sequences (L=16384)."""
    # Call DDP wrapper directly so DDP gradient hooks fire properly
    logits = model_ddp(input_ids=x).logits  # [B, L, V] in bf16 (~1.05 GB for B=1, L=16384)
    s_flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
    y_flat = x[:, 1:].reshape(-1)
    N = y_flat.numel()
    loss_sum = logits.new_zeros((), dtype=torch.float32)
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        loss_sum = loss_sum + F.cross_entropy(s_flat[i:j].float(), y_flat[i:j], reduction='sum')
    return loss_sum / N


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--init-from', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seq-len', type=int, default=16384)
    ap.add_argument('--tokens', type=float, default=0.25e9)
    ap.add_argument('--batch-seqs', type=int, default=32, help='32 x 16384 = 524,288 tok/step')
    ap.add_argument('--micro', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1.0e-4)
    ap.add_argument('--orth-weight', type=float, default=0.1)
    ap.add_argument('--val-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=3407)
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
    total_steps = int(args.tokens // (batch * args.seq_len))
    warmup = max(25, int(0.08 * total_steps))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from steadymem.fair.evaluate import load, save
    from steadymem.fair.steadyslot import SteadySlotAttention
    model = load(args.init_from, device='cuda', dtype=torch.float32, for_training=True)
    model.config.fuse_cross_entropy = False
    for p in model.parameters():
        p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    ddp = DDP(model, device_ids=[local], find_unused_parameters=False, gradient_as_bucket_view=True)

    ss_mods = [m for m in model.modules() if isinstance(m, SteadySlotAttention)]
    n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())

    decay, no_decay, seen = [], [], set()
    for p in model.parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        (no_decay if p.ndim < 2 or getattr(p, '_no_weight_decay', False) else decay).append(p)
    opt = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    corpus = LongCorpus(seq_len=args.seq_len)
    assert total_steps * batch <= corpus.n_windows
    val_4k = torch.tensor(np.stack(corpus.valid_4k_windows(128)))

    # Load 16k book probe on rank 0 for live long-context stability monitoring
    book_16k = None
    if rank == 0:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/KDA-Sigmoid-1.3B-100B'))
        btxt = (ROOT / 'runs/fair/data/bench2026/nolima/haystack/rand_book_1.txt').read_text(encoding='utf-8', errors='ignore')
        book_16k = torch.tensor(tok(btxt, add_special_tokens=False).input_ids[:16384], dtype=torch.long).unsqueeze(0).cuda()

    meta = {
        **vars(args),
        'world': world,
        'accum': accum,
        'total_steps': total_steps,
        'warmup': warmup,
        'n_params': n_params,
        'lc_seed': LC_SEED,
    }
    if rank == 0:
        (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
        log = (out / 'train.jsonl').open('a')

    def jlog(rec):
        if rank == 0:
            log.write(json.dumps(rec) + '\n')
            log.flush()

    def validate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for j in range(rank, len(val_4k), world):
                w = val_4k[j:j + 1].cuda()
                x = w[:, :-1].contiguous()
                tot += float(model(input_ids=x, labels=x).loss)
                n += 1
        t = torch.tensor([tot, n], device='cuda')
        dist.all_reduce(t)
        v4 = float(t[0] / t[1])
        bppls = None
        if rank == 0 and book_16k is not None:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                h = model.model(input_ids=book_16k[:, :-1], use_cache=False).last_hidden_state
                bppls = []
                for s in (0, 4096, 8192, 12288):
                    e = min(s + 4096, h.shape[1])
                    lg = model.lm_head(h[:, s:e]).float()
                    nll = F.cross_entropy(lg.view(-1, lg.size(-1)), book_16k[:, s + 1:e + 1].reshape(-1)).item()
                    bppls.append(round(math.exp(nll), 2))
        dist.barrier()
        model.train()
        return v4, bppls

    v0, bp0 = validate()
    if rank == 0:
        rec0 = {'step': 0, 'val_loss_4k': round(v0, 4), 'book_16k_ppl': bp0}
        jlog(rec0)
        print(json.dumps(rec0), flush=True)

    t0 = time.time()
    tok_since = 0
    for step in range(total_steps):
        lr = lr_at(step, args.lr, total_steps, warmup)
        for g in opt.param_groups:
            g['lr'] = lr
        base = step * batch + rank * accum * args.micro
        ce_acc = 0.0
        orth_acc = 0.0
        for m in range(accum):
            idx = range(base + m * args.micro, base + (m + 1) * args.micro)
            w = torch.from_numpy(np.stack([corpus.window(i) for i in idx])).cuda(non_blocking=True)
            x = w[:, :-1].contiguous()
            ctx = ddp.no_sync() if m < accum - 1 else torch.enable_grad()
            with ctx, torch.autocast('cuda', dtype=torch.bfloat16):
                ce_loss = chunked_lm_ce(ddp, x, chunk=4096)
                orth_loss = sum(mod.orthogonality_loss() for mod in ss_mods) / len(ss_mods) if (args.orth_weight > 0 and ss_mods) else ce_loss.new_zeros(())
                loss = (ce_loss + args.orth_weight * orth_loss) / accum
            loss.backward()
            ce_acc += float(ce_loss) / accum
            orth_acc += float(orth_loss) / accum
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        tok_since += batch * args.seq_len

        if (step + 1) % 20 == 0 or step == 0 or step + 1 == total_steps:
            st = torch.tensor([ce_acc, orth_acc], device='cuda')
            dist.all_reduce(st)
            st /= world
            el = time.time() - t0
            rec = {
                'step': step + 1,
                'ce': round(float(st[0]), 4),
                'orth': round(float(st[1]), 5),
                'lr': round(lr, 7),
                'gnorm': round(gnorm, 3),
                'tok_s': round(tok_since / max(el, 1e-6), 1),
                'elapsed': round(el, 1),
                'mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            if rank == 0:
                jlog(rec)
                print(json.dumps(rec), flush=True)
            if not math.isfinite(float(st[0])):
                if rank == 0:
                    print(f'ABORT non-finite loss at step {step + 1}', flush=True)
                dist.destroy_process_group()
                sys.exit(2)
            t0, tok_since = time.time(), 0

        if (step + 1) % args.val_every == 0 or step + 1 == total_steps:
            v4, bp = validate()
            if rank == 0:
                vrec = {'step': step + 1, 'val_loss_4k': round(v4, 4), 'ppl_4k': round(math.exp(v4), 3), 'book_16k_ppl': bp}
                jlog(vrec)
                print(json.dumps(vrec), flush=True)

    if rank == 0:
        save(model, out / 'final')
        meta['status'] = 'complete'
        (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
        print(f'[COMPLETE] saved long-context stabilized model to {out / "final"}', flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
