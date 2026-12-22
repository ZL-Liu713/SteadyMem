#!/usr/bin/env python3
"""Controlled pretraining of one arm (DDP, bf16 autocast, fp32 master weights).

Identical for every arm: data (one global seeded permutation of 4096-token windows
over the tokenized FineWeb-Edu train shards -- every arm sees the same windows in
the same order), batch, schedule (linear warm-up, cosine to lr/10), AdamW
(0.9, 0.95, wd 0.1 on >=2-D weights), grad clip 1.0, validation windows.

    torchrun --nproc_per_node 4 scripts/fair/pretrain.py --arm kda --rung S \
        --tokens 5e9 --lr 2e-3 --out runs/fair/pretrain/S/kda-lr2e-3
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401

SEQ = 4096
DATA = ROOT / 'runs/fair/data/fwedu-tok'
ORDER_SEED = 2026112610


class Corpus:
    def __init__(self, data=DATA):
        man = json.loads((data / 'manifest.json').read_text())
        names = [Path(s['src']).stem for s in man['shards']]
        self.train = [np.memmap(data / f'{n}.bin', dtype=np.uint16, mode='r') for n in names[:-1]]
        self.valid = np.memmap(data / f'{names[-1]}.bin', dtype=np.uint16, mode='r')
        counts = [(len(a) - 1) // SEQ for a in self.train]
        shard = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])
        offs = np.concatenate([np.arange(c, dtype=np.int64) * SEQ for c in counts])
        perm = np.random.default_rng(ORDER_SEED).permutation(len(shard))
        self.shard, self.offs = shard[perm], offs[perm]
        self.n_windows = len(perm)

    def window(self, i):
        s, o = self.shard[i], self.offs[i]
        return np.asarray(self.train[s][o:o + SEQ + 1], dtype=np.int64)

    def valid_windows(self, n):
        return [np.asarray(self.valid[j * SEQ:(j + 1) * SEQ + 1], dtype=np.int64) for j in range(n)]


def lr_at(step, peak, total, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True); ap.add_argument('--rung', required=True)
    ap.add_argument('--tokens', type=float, required=True); ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--batch-seqs', type=int, default=None, help='global batch in 4096-token sequences')
    ap.add_argument('--micro', type=int, default=8, help='sequences per GPU per micro-step')
    ap.add_argument('--warmup-frac', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-every', type=int, default=1000); ap.add_argument('--val-windows', type=int, default=128)
    ap.add_argument('--ckpt-every', type=int, default=2000)
    ap.add_argument('--grad-ckpt', action='store_true')
    ap.add_argument('--max-steps', type=int, default=None, help='stop early (throughput probes); schedule unchanged')
    ap.add_argument('--init-from', default=None, help='P5: continue from an existing checkpoint dir')
    ap.add_argument('--mechanism', default=None, choices=['sw', 'mt', 'swmt', 'steadyslot'],
                    help='P5: install a mechanism on the loaded checkpoint')
    ap.add_argument('--slot-num', type=int, default=None, help='override SteadySlot num_slots (0 = pure local SWA)')
    ap.add_argument('--slot-chunk', type=int, default=None, help='override SteadySlot chunk_size')
    ap.add_argument('--slot-stride', type=int, default=None, help='override SteadySlot layer stride')
    ap.add_argument('--no-salience', action='store_true', help='ablation: disable SteadySlot write salience gate (w=0.5)')
    ap.add_argument('--no-local-bias', action='store_true', help='ablation: disable SteadySlot local log-distance bias')
    ap.add_argument('--freeze-anchors', action='store_true', help='ablation: freeze orthogonal prototype slot_anchors')
    ap.add_argument('--slot-version', type=int, default=3, choices=[3, 4], help='SteadySlot version (3=v3, 4=v4 decoupled erase + O(1) slot_t)')
    ap.add_argument('--orth-weight', type=float, default=0.0, help='SteadySlot prototype orthogonality penalty weight')
    ap.add_argument('--warm-start-attn', action='store_true', help='copy matching q/k/v/o/g_proj when installing SteadySlot via --init-from')
    args = ap.parse_args()

    import datetime, torch, torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from steadymem.fair.archs import matched_config, build_model
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get('LOCAL_RANK', 0)); torch.cuda.set_device(local)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    batch = args.batch_seqs or {'S': 64, 'M': 128, 'XS': 16}[args.rung]
    assert batch % (world * args.micro) == 0, (batch, world, args.micro)
    accum = batch // (world * args.micro)
    total_steps = int(args.tokens // (batch * SEQ))
    warmup = max(100, int(args.warmup_frac * total_steps))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.init_from:
        # P5 (Tier B): continue pretraining an existing family-A 1.3B checkpoint. `--mechanism`
        # installs SW/MT on it, which is initialization-equivalent to the base, so the upgraded
        # arm and its controls start from the same function and get the same extra tokens.
        import fla.models  # noqa: F401  registers each arm's config with AutoConfig
        from transformers import AutoConfig, AutoModelForCausalLM
        from safetensors.torch import load_file
        src = Path(args.init_from)
        cfg = AutoConfig.from_pretrained(src)
        cfg.fuse_cross_entropy = False
        with torch.device('cuda'):
            model = AutoModelForCausalLM.from_config(cfg)
        state = load_file(str(src / 'model.safetensors'), device='cuda')
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'init_from mismatch: missing {missing[:5]} unexpected {unexpected[:5]}')
        if args.mechanism:
            if args.mechanism == 'steadyslot':
                from steadymem.fair.steadyslot import install_steadyslot
                install_steadyslot(
                    model,
                    num_slots=64 if args.slot_num is None else args.slot_num,
                    chunk_size=128 if args.slot_chunk is None else args.slot_chunk,
                    stride=4 if args.slot_stride is None else args.slot_stride,
                    use_salience=(not args.no_salience),
                    use_local_bias=(not args.no_local_bias),
                    freeze_anchors=args.freeze_anchors,
                    warm_start=args.warm_start_attn,
                    version=args.slot_version,
                )
            else:
                from steadymem.fair.mechanisms import install
                install(model, args.mechanism)
        if rank == 0:
            print(json.dumps({'init_from': str(src), 'mechanism': args.mechanism, 'warm_start': args.warm_start_attn}), flush=True)
    else:
        table = json.loads((ROOT / f'runs/fair/config/matched-{args.rung}.json').read_text()) if args.rung != 'XS' else None
        if table is None:
            from steadymem.fair.archs import make_config
            cfg = make_config(args.arm, 'XS', d_ffn=4 * 256, n_layers=8 if args.arm in ('mamba2', 'llmamba2') else None)
        else:
            cfg = matched_config(table, args.arm)
        model = build_model(cfg, args.arm, device='cuda')
        if args.arm.startswith('steadyslot-') and any([
            args.slot_num is not None, args.slot_chunk is not None, args.slot_stride is not None,
            args.no_salience, args.no_local_bias, args.freeze_anchors, args.slot_version != 3,
        ]):
            # Reinstall fresh SteadySlot layers with the requested version/ablation configuration
            from transformers import AutoModelForCausalLM
            from steadymem.fair.steadyslot import install_steadyslot
            del model
            torch.manual_seed(args.seed)
            with torch.device('cuda'):
                model = AutoModelForCausalLM.from_config(cfg)
            install_steadyslot(
                model,
                num_slots=64 if args.slot_num is None else args.slot_num,
                chunk_size=128 if args.slot_chunk is None else args.slot_chunk,
                stride=4 if args.slot_stride is None else args.slot_stride,
                use_salience=(not args.no_salience),
                use_local_bias=(not args.no_local_bias),
                freeze_anchors=args.freeze_anchors,
                version=args.slot_version,
            )
    n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    ddp = DDP(model, device_ids=[local], find_unused_parameters=False, gradient_as_bucket_view=True)

    decay, no_decay, seen = [], [], set()
    for n, p in model.named_parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        (no_decay if p.ndim < 2 or getattr(p, '_no_weight_decay', False) else decay).append(p)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    corpus = Corpus()
    need = total_steps * batch
    assert need <= corpus.n_windows, f'need {need} windows, corpus has {corpus.n_windows}'
    val = torch.tensor(np.stack(corpus.valid_windows(args.val_windows)))

    start = 0
    ck = out / 'checkpoint.pt'
    if ck.exists():
        state = torch.load(ck, map_location='cuda', weights_only=False)
        model.load_state_dict(state['model']); opt.load_state_dict(state['opt']); start = state['step']
    meta = {**vars(args), 'batch_seqs': batch, 'accum': accum, 'world': world, 'total_steps': total_steps,
            'warmup': warmup, 'n_params': n_params, 'config': cfg.to_dict(), 'order_seed': ORDER_SEED,
            'corpus_windows': corpus.n_windows}
    if rank == 0:
        (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
        log = (out / 'train.jsonl').open('a')

    lost_log_lines = [0]

    def jlog(rec):
        """Write one jsonl record, but never let the *log* end the run.

        A shared-volume quota can refuse a few-hundred-byte write for a few minutes and then
        accept a 2 GiB one (seen 2026-12-01T17:54Z and 2026-12-02T13:21Z). On 2026-12-02 that
        killed mom's S2 re-run two minutes in, on its very first log line. Losing a telemetry
        line costs nothing; losing a 17-hour M-rung run costs the schedule. Checkpoints and the
        final save still raise, because those are the run's actual output.
        """
        try:
            log.write(json.dumps(rec) + '\n'); log.flush()
        except OSError as e:
            lost_log_lines[0] += 1
            if lost_log_lines[0] <= 3 or lost_log_lines[0] % 50 == 0:
                print(f'[warn] train.jsonl write failed ({e}); '
                      f'{lost_log_lines[0]} line(s) lost, continuing', flush=True)

    def validate():
        model.eval(); tot = 0.0; n = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for j in range(rank, len(val), world):
                w = val[j:j + 1].cuda()
                x = w[:, :-1].contiguous(); loss = model(input_ids=x, labels=x).loss
                tot += float(loss); n += 1
        t = torch.tensor([tot, n], device='cuda'); dist.all_reduce(t)
        model.train()
        return float(t[0] / t[1])

    from steadymem.fair.steadyslot import SteadySlotAttention
    ss_mods = [mod for mod in model.modules() if isinstance(mod, SteadySlotAttention)]

    t0 = time.time(); tok_since = 0
    for step in range(start, total_steps):
        if args.max_steps is not None and step >= start + args.max_steps:
            break
        lr = lr_at(step, args.lr, total_steps, warmup)
        for g in opt.param_groups:
            g['lr'] = lr
        base = step * batch + rank * accum * args.micro
        loss_acc = 0.0
        for m in range(accum):
            idx = range(base + m * args.micro, base + (m + 1) * args.micro)
            w = torch.from_numpy(np.stack([corpus.window(i) for i in idx])).cuda(non_blocking=True)
            ctx = ddp.no_sync() if m < accum - 1 else torch.enable_grad()
            with ctx, torch.autocast('cuda', dtype=torch.bfloat16):
                x = w[:, :-1].contiguous()   # fla models shift labels internally (labels = inputs)
                out_ = ddp(input_ids=x, labels=x)
                ce_loss = out_.loss
                total_loss = ce_loss
                if args.orth_weight > 0.0 and ss_mods:
                    orth_loss = sum(mod.orthogonality_loss() for mod in ss_mods) / len(ss_mods)
                    total_loss = total_loss + args.orth_weight * orth_loss
                loss = total_loss / accum
            loss.backward(); loss_acc += float(ce_loss / accum)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step(); opt.zero_grad(set_to_none=True)
        tok_since += batch * SEQ
        if (step + 1) % 20 == 0 or step == start or args.max_steps is not None:
            t = torch.tensor([loss_acc], device='cuda'); dist.all_reduce(t); t /= world
            el = time.time() - t0
            rec = {'step': step + 1, 'loss': float(t), 'lr': lr, 'gnorm': gnorm,
                   'tok_s': tok_since / el, 'elapsed': round(el, 1), 'mem_gb': torch.cuda.max_memory_allocated() / 2**30}
            if rank == 0:
                jlog(rec)
                if (step + 1) % 200 == 0 or step == start:
                    print(json.dumps(rec), flush=True)
            if not math.isfinite(float(t)):
                if rank == 0:
                    print(f'ABORT: non-finite loss at step {step + 1}', flush=True)
                dist.destroy_process_group()
                sys.exit(2)
            t0, tok_since = time.time(), 0
        if (step + 1) % args.val_every == 0 or step + 1 == total_steps:
            v = validate()
            if rank == 0:
                jlog({'step': step + 1, 'val_loss': v})
                print(json.dumps({'step': step + 1, 'val_loss': v}), flush=True)
        if rank == 0 and ((step + 1) % args.ckpt_every == 0):
            try:
                torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step + 1}, str(ck) + '.tmp')
                os.replace(str(ck) + '.tmp', ck)
            except OSError as e:
                # Same transient-quota reasoning as jlog. A missed periodic checkpoint only
                # widens the resume window; the next one, 2000 steps later, usually lands.
                print(f'[warn] checkpoint at step {step + 1} failed ({e}), continuing', flush=True)
                try:
                    os.unlink(str(ck) + '.tmp')
                except OSError:
                    pass
        if step + 1 == total_steps and rank == 0:
            from steadymem.fair.evaluate import save
            save(model, out / 'final')
            meta['status'] = 'complete'; (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
            if ck.exists():
                ck.unlink()
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
