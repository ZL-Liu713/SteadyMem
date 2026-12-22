#!/usr/bin/env python3
"""P1 mechanism screen: MQAR and forgetting-MQAR (Zoology generators) on 2-layer models
built from the same arms as the pretraining study.

Task generators are Zoology's own (third_party/zoology/zoology/data/{multiquery_ar,
forgetting_mqar}.py), loaded with stubs for the pydantic config layer they import.
Protocol (Zoology-style): vocab 8192, 2 layers, d_model in {64,128,256}, AdamW,
cosine with 5% warm-up, 32 epochs over 100k examples, batch 256; lr from the same
three-point grid for every arm, best per (arm, d) reported; accuracy = fraction of
queried values predicted exactly on a fixed held-out split.

    python scripts/fair/mqar.py --arm kda --task mqar --d 128 --lr 1e-3 --seed 0 --out runs/fair/mqar
"""
import argparse, importlib.util, json, math, sys, time, types
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import steadymem.fair  # noqa: F401

TASKS = {
    # name: (generator, kwargs) -- Zoology's standard hard MQAR cell and a revision variant
    'mqar': ('multiquery_ar', dict(input_seq_len=512, num_kv_pairs=32, power_a=0.01)),
    'forget': ('forgetting_mqar', dict(input_seq_len=512, num_kv_pairs=16, num_updates=8, power_a=0.01)),
    # the medium cell saturates at 1.00 for every delta-rule arm at d=64, so a harder one
    # is needed for the screen to separate anything
    'forget-hard': ('forgetting_mqar', dict(input_seq_len=512, num_kv_pairs=64, num_updates=32, power_a=0.01)),
}
VOCAB = 8192


def load_generator(name):
    for mod in ('zoology', 'zoology.config', 'zoology.data', 'zoology.data.utils'):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    sys.modules['zoology.config'].DataSegmentConfig = object

    @dataclass
    class DataSegment:
        inputs: object
        labels: object
        slices: dict
    sys.modules['zoology.data.utils'].DataSegment = DataSegment
    path = ROOT / f'third_party/zoology/zoology/data/{name}.py'
    spec = importlib.util.spec_from_file_location('zoology_gen_' + name, path)
    m = importlib.util.module_from_spec(spec)
    src = path.read_text().replace('class MQARConfig(DataSegmentConfig):', 'class MQARConfig:') \
                          .replace('class ForgettingMQARConfig(DataSegmentConfig):', 'class ForgettingMQARConfig:')
    exec(compile(src, str(path), 'exec'), m.__dict__)
    return getattr(m, name)


def make_model(arm, d):
    from steadymem.fair.archs import ARMS, MECHANISM
    import fla.models as M
    from steadymem.fair.archs import config_kwargs, RUNGS, build_model
    RUNGS['MQ'] = {'d_model': d, 'n_heads': max(1, d // 64), 'n_layers': 2}
    kw = config_kwargs(arm, 'MQ', d_ffn=4 * d, n_layers=4 if arm in ('mamba2', 'llmamba2') else None)
    kw['vocab_size'] = VOCAB
    if 'max_position_embeddings' in kw:
        kw['max_position_embeddings'] = 1024
    if arm == 'kda-hybrid':                               # 2-layer hybrid: one KDA then one attention layer
        kw['attn']['layers'] = [1]
    cfg = getattr(M, ARMS[arm] + 'Config')(**kw)
    # the loss here is computed over unshifted MQAR labels, so every arm must return logits;
    # fla's MoM drops them in training mode whenever fuse_cross_entropy is on
    cfg.fuse_cross_entropy = False
    return build_model(cfg, arm, device='cuda')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True); ap.add_argument('--task', required=True, choices=list(TASKS))
    ap.add_argument('--d', type=int, required=True); ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=32)
    ap.add_argument('--train-examples', type=int, default=100_000); ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch, torch.nn.functional as F
    out = Path(a.out) / a.task / f'{a.arm}-d{a.d}-lr{a.lr:g}-s{a.seed}.json'
    if out.exists():
        print('exists', out); return
    out.parent.mkdir(parents=True, exist_ok=True)
    gen_name, kw = TASKS[a.task]
    gen = load_generator(gen_name)
    tg = time.time()
    train = gen(vocab_size=VOCAB, num_examples=a.train_examples, seed=1000 + a.seed, **kw)
    valid = gen(vocab_size=VOCAB, num_examples=3000, seed=999_999, **kw)
    gen_seconds = round(time.time() - tg, 1)
    torch.manual_seed(a.seed)
    model = make_model(a.arm, a.d)
    n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.98))
    steps = a.epochs * (a.train_examples // a.batch); warm = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    X, Y = train.inputs, train.labels
    t0 = time.time(); step = 0; best = 0.0; curve = []

    def evaluate():
        model.eval(); hit = tot = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(valid.inputs), 256):
                x = valid.inputs[i:i + 256].cuda(); y = valid.labels[i:i + 256].cuda()
                pred = model(input_ids=x).logits.argmax(-1)
                m = y != -100
                hit += int((pred[m] == y[m]).sum()); tot += int(m.sum())
        model.train()
        return hit / tot

    model.train()
    for ep in range(a.epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X) - a.batch + 1, a.batch):
            idx = perm[i:i + a.batch]
            x, y = X[idx].cuda(), Y[idx].cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(input_ids=x)
            logits = out.logits
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            # MoM adds its router load-balancing loss only when it computes the loss itself, i.e.
            # when labels are passed. This screen computes CE over unshifted MQAR labels, so the
            # term has to be added here or MoM trains with no load balancing at all and its router
            # collapses (training loss plateaus near ln(vocab) and accuracy stays at chance).
            if a.arm == 'mom':
                from fla.models.mom.modeling_mom import load_balancing_loss_func
                aux = load_balancing_loss_func(out.router_logits, model.config.num_memories,
                                               model.config.topk, None)
                loss = loss + aux.to(loss.device) * model.config.aux_loss_scale
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if not math.isfinite(float(loss)):
                break
        acc = evaluate(); best = max(best, acc); curve.append(round(acc, 4))
        print(json.dumps({'epoch': ep, 'acc': round(acc, 4), 'loss': round(float(loss), 4),
                          'elapsed': round(time.time() - t0, 1)}), flush=True)
        if not math.isfinite(float(loss)):
            break
    rec = {**vars(a), 'task_kwargs': kw, 'vocab': VOCAB, 'n_params': n_params, 'final_acc': curve[-1] if curve else None,
           'best_acc': best, 'curve': curve, 'seconds': round(time.time() - t0, 1), 'datagen_seconds': gen_seconds, 'final_loss': float(loss)}
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ('arm', 'task', 'd', 'lr', 'seed', 'best_acc', 'seconds')}))


if __name__ == '__main__':
    main()
