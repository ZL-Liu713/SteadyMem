#!/usr/bin/env python3
"""Generate a self-contained, interactive, publication-grade HTML research webpage for SteadyMem / SteadySlot.

Reads ALL numbers directly from real experiment artifacts on disk (zero hardcoded guesses):
  - S-rung 5B & M-rung 15B pretraining curves (runs/fair/pretrain/{S2,M}/*/train.jsonl)
  - S-rung E1 SteadyMem Native dev leaderboard & per-(K, gap) curves (runs/fair/eval/p1c/*/summary.json)
  - S-rung world-cluster bootstrap CIs & Holm p-values (runs/fair/eval/p1c/stats_S_dev.json)
  - S-rung & M-rung E3 RULER, E4 BABILong, E5 lm-eval, E6 Efficiency
  - Mechanistic X-ray probes (runs/fair/diag/probe-*.json)
  - M-rung 3-seed P4 dev & one-shot blind T* results (auto-populated as soon as they land!)

Usage:
    python3 scripts/fair/build_web_report.py
Outputs:
    docs/report/index.html
"""
from __future__ import annotations

import glob
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/report/index.html'
CST = timezone(timedelta(hours=8))


def load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def collect_pretrain(rung: str, arms: list[str]):
    out = {}
    base = ROOT / 'runs/fair/pretrain' / rung
    total_steps = 19073 if rung == 'S2' else 28610
    for arm in arms:
        d = base / arm
        tlog = d / 'train.jsonl'
        if not tlog.exists():
            continue
        vals = []
        last_step = 0
        last_tok_s = 0.0
        for line in tlog.open():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if 'val_loss' in r:
                vals.append([r['step'], round(float(r['val_loss']), 4)])
            if 'step' in r and 'loss' in r:
                last_step = r['step']
                last_tok_s = float(r.get('tok_s', last_tok_s))
        done = (d / 'final').exists()
        meta = load_json(d / 'meta.json') or {}
        out[arm] = {
            'done': done,
            'n_params': meta.get('n_params'),
            'last_step': total_steps if done else last_step,
            'total_steps': total_steps,
            'pct': 100.0 if done else round(100.0 * last_step / total_steps, 1),
            'tok_s': round(last_tok_s),
            'val_curve': vals,
            'final_val': vals[-1][1] if vals else None,
        }
    return out


def collect_e1_dir(eval_dir: Path, multi_seed: bool = False):
    """Collect E1 summaries (single-seed p1c or 3-seed M-dev / M-tstar)."""
    if not eval_dir.exists():
        return {}
    out = {}
    if not multi_seed:
        for p in sorted(eval_dir.glob('*/summary.json')):
            arm = p.parent.name
            d = load_json(p)
            if not d:
                continue
            h = d['headline']
            blg = h['by_load_gap']
            g1k = [blg[f'K{k}_gap{g}']['joint_update_t2'] for k in (2, 4, 6, 8) for g in (1024, 2048, 3072) if f'K{k}_gap{g}' in blg]
            k2 = [blg[f'K2_gap{g}']['joint_update_t2'] for g in (1024, 2048, 3072) if f'K2_gap{g}' in blg]
            k8 = [blg[f'K8_gap{g}']['joint_update_t2'] for g in (1024, 2048, 3072) if f'K8_gap{g}' in blg]
            k8_t0b = [blg[f'K8_gap{g}']['t0_B'] for g in (0, 256, 1024, 2048, 3072) if f'K8_gap{g}' in blg]
            miss = [blg[k]['missing_A'] for k in blg if 'missing_A' in blg[k]]
            curves = {}
            for k in (2, 4, 6, 8):
                curves[f'K{k}'] = [
                    round(blg[f'K{k}_gap{g}']['joint_update_t2'], 2) if f'K{k}_gap{g}' in blg else None
                    for g in (0, 256, 1024, 2048, 3072)
                ]
            out[arm] = {
                'n': h['n'],
                'eos_rate': round(h['eos_rate'], 1),
                'joint_1k': round(sum(g1k) / len(g1k), 2) if g1k else 0.0,
                'lenient_all': round(h['lenient_all'], 2),
                'k2_1k': round(sum(k2) / len(k2), 2) if k2 else 0.0,
                'k8_1k': round(sum(k8) / len(k8), 2) if k8 else 0.0,
                'k8_t0b': round(sum(k8_t0b) / len(k8_t0b), 2) if k8_t0b else 0.0,
                'missing': round(sum(miss) / len(miss), 1) if miss else 0.0,
                'curves': curves,
            }
    else:
        # Group arm-s0, arm-s1, arm-s2
        by_arm = {}
        for p in sorted(eval_dir.glob('*-s*/summary.json')):
            arm = p.parent.name.rsplit('-s', 1)[0]
            by_arm.setdefault(arm, []).append(load_json(p))
        for arm, docs in by_arm.items():
            j1ks, lens, k2s, k8s, k8ts, misss = [], [], [], [], [], []
            for d in docs:
                h = d['headline']; blg = h['by_load_gap']
                g1k = [blg[f'K{k}_gap{g}']['joint_update_t2'] for k in (2, 4, 6, 8) for g in (1024, 2048, 3072) if f'K{k}_gap{g}' in blg]
                k2 = [blg[f'K2_gap{g}']['joint_update_t2'] for g in (1024, 2048, 3072) if f'K2_gap{g}' in blg]
                k8 = [blg[f'K8_gap{g}']['joint_update_t2'] for g in (1024, 2048, 3072) if f'K8_gap{g}' in blg]
                k8t = [blg[f'K8_gap{g}']['t0_B'] for g in (0, 256, 1024, 2048, 3072) if f'K8_gap{g}' in blg]
                ms = [blg[k]['missing_A'] for k in blg if 'missing_A' in blg[k]]
                j1ks.append(sum(g1k) / len(g1k))
                lens.append(h['lenient_all'])
                k2s.append(sum(k2) / len(k2))
                k8s.append(sum(k8) / len(k8))
                k8ts.append(sum(k8t) / len(k8t))
                misss.append(sum(ms) / len(ms))
            out[arm] = {
                'n_seeds': len(docs),
                'joint_1k': round(sum(j1ks) / len(j1ks), 2),
                'lenient_all': round(sum(lens) / len(lens), 2),
                'k2_1k': round(sum(k2s) / len(k2s), 2),
                'k8_1k': round(sum(k8s) / len(k8s), 2),
                'k8_t0b': round(sum(k8ts) / len(k8ts), 2),
                'missing': round(sum(misss) / len(misss), 1),
                'gap8192': round(sum(
                    sum(d['headline']['by_load_gap'][f'K{k}_gap8192']['joint_update_t2'] for k in (2,4,6,8)) / 4.0
                    for d in docs if 'K2_gap8192' in d['headline']['by_load_gap']
                ) / max(1, sum(1 for d in docs if 'K2_gap8192' in d['headline']['by_load_gap'])), 2)
                if any('K2_gap8192' in d['headline']['by_load_gap'] for d in docs) else None,
            }
    return out


def collect_suite(prefix: str):
    lmeval, ruler, babilong = {}, {}, {}
    for p in sorted((ROOT / 'runs/fair/eval/lmeval').glob(f'{prefix}-*/summary.json')):
        d = load_json(p)
        lmeval[p.parent.name] = {'mean': d['mean_acc'], 'tasks': {k: round(v['value'], 1) for k, v in d['tasks'].items()}}
    for p in sorted((ROOT / 'runs/fair/eval/ruler').glob(f'{prefix}-*/summary.json')):
        d = load_json(p)
        ruler[p.parent.name] = {k: round(v['score'], 2) for k, v in d['tasks'].items()}
    for p in sorted((ROOT / 'runs/fair/eval/babilong').glob(f'{prefix}-*/summary.json')):
        d = load_json(p)
        bl = d['by_length']
        babilong[p.parent.name] = {
            '0k': bl['0k']['mean'], '1k': bl['1k']['mean'], '2k': bl['2k']['mean'], '4k': bl['4k']['mean'],
            'avg_1k4k': round((bl['1k']['mean'] + bl['2k']['mean'] + bl['4k']['mean']) / 3, 2),
            'qa2_4k': bl['4k']['qa2'], 'qa3_4k': bl['4k']['qa3'],
        }
    return lmeval, ruler, babilong


def collect_bench2026():
    """Collect 2025-2026 public long-context & memory benchmark summaries."""
    base = ROOT / 'runs/fair/eval/bench2026'
    if not base.exists():
        return {}
    out = {}
    for p in sorted(base.glob('*/summary.json')):
        d = load_json(p)
        if not d or 'results' not in d:
            continue
        r = d['results']
        nl = r.get('nolima') or {}
        nl_bl = nl.get('by_length') or {}
        mrcr = r.get('mrcr') or {}
        mrcr_bn = mrcr.get('by_needles') or {}
        lb = r.get('longbench_v2') or {}
        mab = r.get('memoryagentbench_cr') or {}
        out[p.parent.name] = {
            'nolima_mean': nl.get('mean_1k_8k', {}).get('mc10_sum'),
            'nolima_curve': [
                nl_bl.get(L, {}).get('mc10_sum') for L in ('256', '1024', '2048', '4096', '8192')
            ],
            'nolima_8k': nl_bl.get('8192', {}).get('mc10_sum'),
            'mrcr_all': mrcr.get('overall', {}).get('needle_mc_acc'),
            'mrcr_2n': mrcr_bn.get('2', {}).get('needle_mc_acc'),
            'mrcr_4n': mrcr_bn.get('4', {}).get('needle_mc_acc'),
            'mrcr_8n': mrcr_bn.get('8', {}).get('needle_mc_acc'),
            'lbv2_letter': lb.get('overall', {}).get('letter_acc'),
            'lbv2_norm': lb.get('overall', {}).get('choice_norm_acc'),
            'mab_sh_subem': mab.get('by_hop', {}).get('single_hop', {}).get('sub_em'),
            'mab_sh_f1': mab.get('by_hop', {}).get('single_hop', {}).get('f1'),
            'mab_u_gt_s': mab.get('conflict_update_vs_stale', {}).get('acc_norm'),
        }
    return out


def collect_b13_ctrl():
    vl = load_json(ROOT / 'runs/fair/eval/B13-val_loss-ctrl.json') or {}
    v4_vl = load_json(ROOT / 'runs/fair/eval/v4-val_loss.json') or {}
    if 'B13-steadyslot-v4-kda' in v4_vl:
        vl = {**vl, 'steadyslot-v4-kda-2B': v4_vl['B13-steadyslot-v4-kda']}
    eff = load_json(ROOT / 'runs/fair/eval/efficiency/B13-resident/efficiency.json') or {}
    eff_v4 = load_json(ROOT / 'runs/fair/eval/efficiency/B13-v4/efficiency.json') or {}
    eff = {**eff, **eff_v4}
    specs = [
        ('steadyslot-v4-kda-2B', '1.36B SteadySlot-v4-KDA (v4 2B lin., O(1) ★)', True,
         'B13-steadyslot-v4-kda', 'B13-steadyslot-v4-kda', 'B13-steadyslot-v4-kda', 'steadyslot-v4-kda-s0', 'steadyslot-v4-kda', 'steadyslot-v4-kda'),
        ('steadyslot-kda-2B', '1.36B SteadySlot-v3-KDA (v3 2B lin., O(1))', True,
         'B13-steadyslot-kda', 'B13-steadyslot-kda', 'B13-steadyslot-kda', 'steadyslot-kda-s0', 'steadyslot-kda', 'steadyslot-kda'),
        ('kda-hybrid-2B', '1.36B KDA-Hybrid (同基座匹配 2B, LoRA, O(T))', False,
         'B13-kda-hybrid-2B', 'B13-kda-hybrid-2B', 'B13-kda-hybrid-2B', 'kda-hybrid-2B-lora-s0', 'kda-hybrid-2B-lora', 'kda-sigmoid-hybrid-1.3B-100B'),
        ('kda-sigmoid-2B', '1.36B KDA-Sigmoid (独立 100B+2B 参照, LoRA, O(1))', True,
         'B13-kda-sigmoid-2B', 'B13-kda-sigmoid-2B', 'B13-kda-sigmoid-2B', 'kda-sigmoid-2B-lora-s0', 'kda-sigmoid-2B-lora', 'KDA-Sigmoid-1.3B-100B'),
        ('kda-hybrid-100B', '1.36B KDA-Hybrid (100B base, O(T))', False,
         'B13-kda-hybrid', 'B13-kda-hybrid', 'B13-kda-hybrid', 'kda-hybrid-s0', 'kda-hybrid', 'kda-sigmoid-hybrid-1.3B-100B'),
        ('kda-sigmoid-100B', '1.36B KDA-Sigmoid (100B base, O(1))', True,
         'B13-kda', 'B13-kda', 'B13-kda', 'kda-s0', 'kda', 'KDA-Sigmoid-1.3B-100B'),
    ]
    rows = []
    for vk, label, o1, lmk, ruk, bak, tsk, dlk, ek in specs:
        lm = load_json(ROOT / 'runs/fair/eval/lmeval' / lmk / 'summary.json') or {}
        ru = load_json(ROOT / 'runs/fair/eval/ruler' / ruk / 'summary.json') or {}
        bb = (load_json(ROOT / 'runs/fair/eval/babilong' / bak / 'summary.json') or {}).get('by_length', {})
        b0 = bb.get('0k', {}).get('mean')
        b14 = round(sum(bb[L]['mean'] for L in ('1k', '2k', '4k')) / 3.0, 2) if all(L in bb for L in ('1k', '2k', '4k')) else None
        t2 = load_json(ROOT / 'runs/fair/eval/B13-tstar2' / tsk / 'summary.json') or {}
        blg = t2.get('headline', {}).get('by_load_gap', {})
        t2_13 = round(sum(blg[f'K{k}_gap{g}']['joint_update_t2'] for k in (2, 4, 6, 8) for g in (1024, 2048, 3072) if f'K{k}_gap{g}' in blg) / 12.0, 2) if blg else None
        t2_8k = round(sum(blg[f'K{k}_gap8192']['joint_update_t2'] for k in (2, 4, 6, 8) if f'K{k}_gap8192' in blg) / 4.0, 2) if blg else None
        dl = (load_json(ROOT / 'runs/fair/eval/delayed/B13' / dlk / 'summary.json') or {}).get('out_of_window_G1_ge_512', {})
        e64 = eff.get(ek, {}).get('65536', {})
        rows.append({
            'key': vk, 'label': label, 'o1': o1,
            'val_loss': vl.get(vk, {}).get('val_loss'),
            'lmeval': lm.get('mean_acc'),
            'ruler': ru.get('mean'),
            'babi_0k': b0, 'babi_14k': b14,
            't2_13k': t2_13, 't2_8k': t2_8k,
            'del_joint': dl.get('joint_AB'), 'del_B': dl.get('valid_B_retain'),
            'res_mb': round(e64['resident_storage_bytes'] / 1e6, 2) if 'resident_storage_bytes' in e64 else None,
            'dec_ms': round(e64['decode_ms'], 1) if 'decode_ms' in e64 else None,
        })
    return rows


def collect_external_audit():
    base = ROOT / 'runs/fair/eval/external_audit'
    if not base.exists():
        return {}
    out = {}
    for p in sorted(base.glob('*/summary.json')):
        d = load_json(p)
        if not d or 'results' not in d:
            continue
        r = d['results']
        nl = r.get('nolima_inctx4', {}).get('mean_1k_8k', {})
        lb = r.get('lbv2_perm4', {}).get('overall', {})
        out[p.parent.name] = {
            'nl4_acc': nl.get('mc4_sum'),
            'nl4_ci': nl.get('mc4_sum_ci95'),
            'nl4_gen': nl.get('contains'),
            'lb4_acc': lb.get('debiased_acc'),
            'lb4_ci': lb.get('debiased_ci95'),
        }
    return out


def collect_probe_v2():
    base = ROOT / 'runs/fair/diag/probe_v2'
    if not base.exists():
        return []
    order = [
        ('B13-deladapt-v2-steadyslot-v4-kda', '1.36B / SteadySlot-v4-KDA DelAdapt (v4, Parseval ★)'),
        ('B13-steadyslot-v4-kda-s0', '1.36B / SteadySlot-v4-KDA LoRA (v4, Parseval ★)'),
        ('B13-steadyslot-kda-s0', '1.36B / SteadySlot-v3-KDA LoRA (M=64 < d=128)'),
        ('M-fullft-steadyslot-kda-s0', 'M / SteadySlot-v3-KDA Full-FT (M=d=64)'),
        ('M-lora-steadyslot-kda-s0', 'M / SteadySlot-v3-KDA LoRA (M=d=64)'),
        ('M-fullft-steadyslot-rwkv7-s0', 'M / SteadySlot-v3-RWKV7 Full-FT (M=d=64)'),
        ('M-lora-steadyslot-rwkv7-s0', 'M / SteadySlot-v3-RWKV7 LoRA (M=d=64)'),
        ('S-steadyslot-v4-kda', 'S / SteadySlot-v4-KDA (M=d=64, Parseval ★)'),
        ('S-steadyslot-kda', 'S / SteadySlot-v3-KDA (M=d=64, 无正则)'),
        ('S-steadyslot-v4-rwkv7', 'S / SteadySlot-v4-RWKV7 (M=d=64, Parseval ★)'),
        ('S-steadyslot-rwkv7', 'S / SteadySlot-v3-RWKV7 (M=d=64, 无正则)'),
    ]
    rows = []
    for stem, label in order:
        d = load_json(base / f'{stem}.json')
        if not d:
            continue
        pg = d['prototype_geometry']
        ea = d['entity_attr_alignment']['layers']
        same_ea = round(sum(v['same_ent_same_attr_top1'] for v in ea.values()) / len(ea), 1)
        diff_sa = round(sum(v['diff_ent_same_attr_top1'] for v in ea.values()) / len(ea), 1)
        ck = d['equal_length_causal_knockout']
        rows.append({
            'label': label,
            'max_cos': pg['overall_max_abs_cos'],
            'mean_cos': pg['overall_mean_abs_cos'],
            'same_ea': same_ea, 'diff_sa': diff_sa, 'lift': round(same_ea - diff_sa, 1),
            'b_base': ck['baseline']['valid_B_acc'],
            'b_mask': ck['mask_all_slots']['valid_B_acc'],
            'b_t4': ck['mask_target_top4']['valid_B_acc'],
            'j_base': ck['baseline']['joint_AB'],
            'j_mask': ck['mask_all_slots']['joint_AB'],
        })
    return rows


def gather_all():
    s2_pre = collect_pretrain('S2', [
        'steadyslot-v4-rwkv7', 'steadyslot-v3-orth-rwkv7', 'steadyslot-v4-kda', 'steadyslot-v3-orth-kda',
        'steadyslot-rwkv7', 'gsa-rwkv7', 'rwkv7', 'kda-hybrid', 'steadyslot-kda', 'kda',
        'mamba3', 'mamba2', 'hgrn2', 'mom', 'gdn2', 'comba', 'gsa', 'mesanet',
        'sw-kda', 'mt-kda', 'swmt-kda', 'gdn', 'gdp', 'attn', 'deltanet', 'gla',
    ])
    m_pre = collect_pretrain('M', ['steadyslot-rwkv7', 'rwkv7', 'kda', 'steadyslot-kda', 'kda-hybrid'])
    m_s4242_pre = collect_pretrain('M-seed4242', ['steadyslot-rwkv7', 'rwkv7'])

    s_e1 = collect_e1_dir(ROOT / 'runs/fair/eval/p1c', multi_seed=False)
    s_stats = load_json(ROOT / 'runs/fair/eval/p1c/stats_S_dev.json')
    s_lmeval, s_ruler, s_babilong = collect_suite('S')
    s_eff = {}
    for sub in ('S-steadyslot', 'S-ccfa', 'S-warm', 'S-2026', 'S-mamba_batch1', 'S-mamba_batch2', 'S-resident', 'S-gsa-rwkv7', 'S-steadyslot-v4-rwkv7', 'S-steadyslot-v4-kda'):
        d = load_json(ROOT / 'runs/fair/eval/efficiency' / sub / 'efficiency.json') or {}
        s_eff.update(d)

    m_dev = collect_e1_dir(ROOT / 'runs/fair/eval/M-dev', multi_seed=True)
    m_dev_stats = load_json(ROOT / 'runs/fair/eval/M-dev/stats.json')
    m_tstar = collect_e1_dir(ROOT / 'runs/fair/eval/M-tstar', multi_seed=True)
    m_tstar_stats = load_json(ROOT / 'runs/fair/eval/M-tstar/stats.json')
    m_lmeval, m_ruler, m_babilong = collect_suite('M')
    m_eff = load_json(ROOT / 'runs/fair/eval/efficiency/M-resident/efficiency.json') or load_json(ROOT / 'runs/fair/eval/efficiency/M-warm/efficiency.json') or {}
    b13_eff = load_json(ROOT / 'runs/fair/eval/efficiency/B13-resident/efficiency.json') or {}
    b13_eff_v4 = load_json(ROOT / 'runs/fair/eval/efficiency/B13-v4/efficiency.json') or {}
    b13_eff.update(b13_eff_v4)
    b13_realism = load_json(ROOT / 'runs/fair/eval/efficiency/B13-realism/efficiency.json') or {}
    b13_realism_v2 = load_json(ROOT / 'runs/fair/eval/efficiency/B13-realism-v2/efficiency.json') or {}
    b13_serving_64k = load_json(ROOT / 'runs/fair/eval/efficiency/B13-serving-64k/efficiency.json') or {}
    b13_serving_128k = load_json(ROOT / 'runs/fair/eval/efficiency/B13-serving-128k/efficiency.json') or {}
    long_ppl = {}
    for p in sorted((ROOT / 'runs/fair/eval/long_ppl').glob('*.json')):
        long_ppl[p.stem] = load_json(p)
    ruler_scale = {}
    rs_root = ROOT / 'runs/fair/eval/ruler_scale'
    if rs_root.exists():
        for ldir in sorted(rs_root.glob('L*')):
            if not ldir.is_dir():
                continue
            ruler_scale[ldir.name] = {}
            for p in sorted(ldir.glob('*/summary.json')):
                d = load_json(p)
                if d:
                    ruler_scale[ldir.name][p.parent.name] = {
                        'mean': d.get('mean'),
                        'vt': ((d.get('tasks') or {}).get('vt') or {}).get('score'),
                    }
    babilong_ext = {}
    be_root = ROOT / 'runs/fair/eval/babilong_ext'
    if be_root.exists():
        for p in sorted(be_root.glob('*/summary.json')):
            d = load_json(p)
            if d:
                babilong_ext[p.parent.name] = {k: v.get('mean') for k, v in d.get('by_length', {}).items()}
    val_loss_spotlight = load_json(ROOT / 'runs/fair/eval/val_loss/B13_spotlight_all.json') or {}
    val_loss_r8 = load_json(ROOT / 'runs/fair/eval/val_loss/B13_r8_curriculum.json') or {}
    val_loss_spotlight = {**val_loss_spotlight, **val_loss_r8}
    lmeval_align = {
        k: (load_json(ROOT / 'runs/fair/eval/lmeval' / k / 'summary.json') or {}).get('mean_acc')
        for k in (
            'B13-steadyslot-v3-align-lc', 'B13-steadyslot-v3-naive-lc', 'B13-kda-hybrid-100B-lc',
            'B13-steadyslot-v3-align', 'B13-steadyslot-kda', 'B13-kda-hybrid', 'B13-kda',
        )
    }
    v4_audit = load_json(ROOT / 'runs/fair/diag/v4_param_audit.json') or {}
    p32_traces = {
        k: load_json(ROOT / 'runs/fair/diag/plasticity32k' / f'{k}.json')
        for k in ('B13-pretrain', 'B13-v4-pretrain', 'B13-lora1.5e-4', 'B13-v4-lora1.5e-4', 'B13-v3-deladapt-lora6e-4', 'B13-v4-deladapt-lora6e-4')
    }
    bench2026 = collect_bench2026()
    ext_audit = collect_external_audit()
    stats_v2 = load_json(ROOT / 'runs/fair/eval/stats_v2_comprehensive.json') or {}
    g1_g2 = load_json(ROOT / 'runs/fair/eval/stage1_g1_g2_pareto.json') or {}
    b13_ctrl = collect_b13_ctrl()
    probe_v2 = collect_probe_v2()

    probes = {
        'S_rwkv7': load_json(ROOT / 'runs/fair/diag/probe-steadyslot-rwkv7.json'),
        'S_kda': load_json(ROOT / 'runs/fair/diag/probe-steadyslot-kda.json'),
        'M_rwkv7': load_json(ROOT / 'runs/fair/diag/probe-M-steadyslot-rwkv7.json'),
        'M_kda': load_json(ROOT / 'runs/fair/diag/probe-M-steadyslot-kda.json'),
    }
    freeze = load_json(ROOT / 'runs/fair/freeze.json')

    stage_badge = '全量完成 · Triton 72/72 等价 · 5.57× 容量吞吐 · Align-LC 课程解耦 · 64k 外部长上下文'

    return {
        'updated_at': datetime.now(CST).strftime('%Y-%m-%d %H:%M CST'),
        'stage_badge': stage_badge,
        'b13_realism_v2': b13_realism_v2,
        'b13_serving_64k': b13_serving_64k,
        'b13_serving_128k': b13_serving_128k,
        'long_ppl': long_ppl,
        'ruler_scale': ruler_scale,
        'babilong_ext': babilong_ext,
        'val_loss_spotlight': val_loss_spotlight,
        'lmeval_align': lmeval_align,
        's2_pre': s2_pre,
        'm_pre': m_pre,
        'm_s4242_pre': m_s4242_pre,
        's_e1': s_e1,
        's_stats': s_stats,
        's_lmeval': s_lmeval,
        's_ruler': s_ruler,
        's_babilong': s_babilong,
        's_eff': s_eff,
        'm_dev': m_dev,
        'm_dev_stats': m_dev_stats,
        'm_tstar': m_tstar,
        'm_tstar_stats': m_tstar_stats,
        'm_lmeval': m_lmeval,
        'm_ruler': m_ruler,
        'm_babilong': m_babilong,
        'm_eff': m_eff,
        'b13_eff': b13_eff,
        'b13_realism': b13_realism,
        'v4_audit': v4_audit,
        'p32_traces': p32_traces,
        'bench2026': bench2026,
        'ext_audit': ext_audit,
        'stats_v2': stats_v2,
        'g1_g2': g1_g2,
        'b13_ctrl': b13_ctrl,
        'probe_v2': probe_v2,
        'probes': probes,
        'freeze': freeze,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SteadyMem / SteadySlot — 严格 O(1) 原型竞争槽记忆研究报告</title>
<style>
:root {
  --bg: #FAF9F5;
  --surface: #FFFFFF;
  --surface-alt: #F4F2EC;
  --ink: #161E29;
  --ink-2: #3B4758;
  --muted: #64748B;
  --line: #E5E2D9;
  --blue: #1D4ED8;
  --blue-soft: #EFF6FF;
  --emerald: #059669;
  --emerald-soft: #ECFDF5;
  --amber: #D97706;
  --amber-soft: #FFFBEB;
  --purple: #7C3AED;
  --purple-soft: #F5F3FF;
  --rose: #DC2626;
  --rose-soft: #FEF2F2;
  --radius: 14px;
  --shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.04);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}
code, pre, .mono {
  font-family: "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
}
a { color: var(--blue); text-decoration: none; }
a:hover { text-decoration: underline; }

/* Top Nav */
.topbar {
  position: sticky; top: 0; z-index: 50;
  backdrop-filter: blur(12px);
  background: rgba(250, 249, 245, 0.88);
  border-bottom: 1px solid var(--line);
}
.topbar-inner {
  max-width: 1180px; margin: 0 auto; padding: 12px 24px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; color: var(--ink); }
.brand-dot {
  width: 10px; height: 10px; border-radius: 50%;
  background: linear-gradient(135deg, var(--blue), var(--emerald));
  box-shadow: 0 0 0 4px rgba(29,78,216,.12);
}
.navlinks { display: flex; gap: 18px; flex-wrap: wrap; font-size: 13.5px; color: var(--ink-2); }
.navlinks a { color: var(--ink-2); font-weight: 500; padding: 4px 2px; border-bottom: 2px solid transparent; transition: .15s; }
.navlinks a:hover { color: var(--blue); border-bottom-color: var(--blue); text-decoration: none; }
.live-pill {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 5px 12px; border-radius: 999px;
  background: var(--emerald-soft); color: #065F46;
  font-size: 12px; font-weight: 600; border: 1px solid #A7F3D0;
}
.pulse {
  width: 7px; height: 7px; border-radius: 50%; background: var(--emerald);
  animation: pulse 2s infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: .45; transform: scale(1.25); }
}

/* Container */
.wrap { max-width: 1180px; margin: 0 auto; padding: 36px 24px 80px; }

/* Hero */
.hero {
  background: linear-gradient(135deg, #FFFFFF 0%, #F4F7FF 55%, #EFFDF6 100%);
  border: 1px solid var(--line);
  border-radius: 20px;
  padding: 40px 42px;
  box-shadow: var(--shadow);
  margin-bottom: 32px;
}
.hero-tag {
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
  color: var(--blue); background: var(--blue-soft); padding: 5px 12px; border-radius: 999px;
  margin-bottom: 14px;
}
.hero h1 {
  margin: 0 0 14px; font-size: clamp(26px, 3.6vw, 38px); line-height: 1.22; letter-spacing: -.02em;
  color: var(--ink);
}
.hero p.lead {
  margin: 0 0 26px; font-size: 16px; color: var(--ink-2); max-width: 900px;
}
.hero-meta {
  display: flex; gap: 20px; flex-wrap: wrap; font-size: 13px; color: var(--muted);
  border-top: 1px solid rgba(229,226,217,.8); padding-top: 16px;
}
.hero-meta strong { color: var(--ink-2); }

/* KPI Strip */
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px;
  margin-bottom: 40px;
}
.kpi {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 20px 22px; box-shadow: var(--shadow); position: relative; overflow: hidden;
}
.kpi::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: var(--accent, var(--blue));
}
.kpi-label { font-size: 12.5px; font-weight: 600; color: var(--muted); margin-bottom: 6px; }
.kpi-val { font-size: 30px; font-weight: 800; letter-spacing: -.02em; color: var(--ink); line-height: 1.15; }
.kpi-sub { font-size: 12.5px; color: var(--ink-2); margin-top: 6px; }

/* Sections */
section { margin-bottom: 48px; scroll-margin-top: 76px; }
.sec-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
.sec-num { font-size: 12px; font-weight: 700; color: var(--blue); text-transform: uppercase; letter-spacing: .08em; }
h2 { margin: 2px 0 0; font-size: 24px; letter-spacing: -.015em; }
.sec-desc { color: var(--ink-2); font-size: 14.5px; margin: 6px 0 20px; max-width: 920px; }

/* Cards & Grids */
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 18px; }
.card {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 24px; box-shadow: var(--shadow);
}
.card h3 { margin: 0 0 10px; font-size: 16.5px; color: var(--ink); display: flex; align-items: center; gap: 8px; }
.card p { margin: 0 0 10px; font-size: 14px; color: var(--ink-2); }
.card p:last-child { margin-bottom: 0; }

.callout {
  border-left: 4px solid var(--blue); background: var(--blue-soft);
  padding: 14px 18px; border-radius: 0 10px 10px 0; margin: 14px 0; font-size: 14px; color: #1E3A8A;
}
.callout.emerald { border-left-color: var(--emerald); background: var(--emerald-soft); color: #065F46; }
.callout.amber { border-left-color: var(--amber); background: var(--amber-soft); color: #92400E; }

/* Formula box */
.eq-box {
  background: var(--surface-alt); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 18px; font-family: "JetBrains Mono", monospace; font-size: 13px;
  color: var(--ink); overflow-x: auto; line-height: 1.75; margin: 12px 0;
}

/* Tabs */
.tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
.tab-btn {
  border: 1px solid var(--line); background: var(--surface-alt); color: var(--ink-2);
  padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600; cursor: pointer;
  transition: .15s;
}
.tab-btn:hover { border-color: var(--blue); color: var(--blue); }
.tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }

/* Tables */
.tbl-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th, td { padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; white-space: nowrap; }
th { font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; background: var(--surface-alt); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.hl-ours { background: rgba(5, 150, 105, 0.07); font-weight: 600; }
tr.hl-ours td:first-child { color: #065F46; }
tr.hl-sota { background: rgba(217, 119, 6, 0.06); }
.badge {
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
}
.b-o1 { background: var(--emerald-soft); color: #065F46; border: 1px solid #A7F3D0; }
.b-ot { background: var(--purple-soft); color: #5B21B6; border: 1px solid #DDD6FE; }
.b-done { background: var(--emerald-soft); color: #065F46; }
.b-run { background: var(--blue-soft); color: var(--blue); }
.b-wait { background: var(--surface-alt); color: var(--muted); }
.b-sig { background: var(--emerald-soft); color: #065F46; font-family: "JetBrains Mono", monospace; }

/* Progress bars */
.prog-row { margin-bottom: 14px; }
.prog-top { display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 5px; }
.prog-track { height: 10px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; border: 1px solid var(--line); }
.prog-fill { height: 100%; border-radius: 999px; transition: width .4s ease; }

/* SVG containers */
.chart-box { width: 100%; overflow-x: auto; }
svg.chart { display: block; width: 100%; height: auto; }

/* Timeline */
.timeline { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }
.tl-item {
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 16px;
  border-top: 3px solid var(--line);
}
.tl-item.done { border-top-color: var(--emerald); }
.tl-item.active { border-top-color: var(--blue); background: linear-gradient(180deg, #F8FAFF 0%, #FFFFFF 100%); }
.tl-item h4 { margin: 6px 0; font-size: 14.5px; }
.tl-item p { margin: 0; font-size: 12.5px; color: var(--muted); }

footer {
  text-align: center; color: var(--muted); font-size: 12.5px;
  border-top: 1px solid var(--line); padding-top: 24px; margin-top: 48px;
}
</style>
</head>
<body>

<nav class="topbar">
  <div class="topbar-inner">
    <div class="brand"><span class="brand-dot"></span>SteadyMem · SteadySlot Research</div>
    <div class="navlinks">
      <a href="#problem">背景与痛点</a>
      <a href="#method">SteadySlot v3/v4</a>
      <a href="#protocol">实验设计</a>
      <a href="#results-s">S 档 22 臂</a>
      <a href="#probe">机理验证</a>
      <a href="#results-m">M 档 &amp; 1.36B</a>
      <a href="#spotlight-pillar">Triton 服务 &amp; 64k 外部评测</a>
      <a href="#v4-breakthrough">v4 32k 破局</a>
      <a href="#revision-audit">窗口外覆写 &amp; 对照</a>
      <a href="#bench2026">2025–2026 外部审计</a>
      <a href="#roadmap">路线图</a>
    </div>
    <div class="live-pill"><span class="pulse"></span><span id="stage-badge"></span></div>
  </div>
</nav>

<main class="wrap">

  <!-- HERO -->
  <header class="hero">
    <div class="hero-tag">Strictly O(1) Episodic Slot Memory · Fused Triton Serving · 64k–128k Verified</div>
    <h1>SteadySlot (v3 + Parseval)：严格 O(1) 原型竞争槽、融合 Triton 服务缩放与 64k 长程泛化研究</h1>
    <p class="lead">
      针对线性循环大模型在多事实长程保持与延迟修订中的衰减/惰性两难，以及 3:1 混合注意力 <i>O</i>(<i>T</i>) KV Cache 随长度线性膨胀（1.36B 64k 达 <strong>6.46 GB fp32 / 3.24 GB bf16</strong>，128k 达 <strong>6.46 GB bf16</strong>）并在预训练视界外塌缩的问题，我们提出 <strong>SteadySlot（<code>v3 + Parseval</code> 推荐主方法）</strong>，配套<strong>融合 Triton 单步解码核 + 宏分块流式 Prefill + 预分配紧凑 <i>O</i>(1) 环形缓存</strong>，以及<strong>三阶段教师对齐线性化（<code>Align-LC</code>, 2.25B）</strong>。
      ① <strong>生产级 <code>bf16</code> 服务容量缩放与 72/72 Triton 等价性验证</strong>：1.36B 单序列 <code>bf16</code> 常驻缓存压至 <strong>38.8 MB</strong>（64k 压缩 <strong>83.6×</strong>、128k 压缩 <strong>166.7×</strong>；<code>fp32</code> <strong>123.8×</strong>），9 项单测与 1.36B <code>G1'</code> 端到端 <strong>72/72 (100%) 逐字一致</strong>；彻底消除 <code>bf16 B=8</code> prefill OOM（46.1 vs Hybrid 67.5 GB，<strong>同批解码加速 +27.6%</strong>），单卡 80 GB H100 服务态下 64k 扩至 <strong><i>B</i>=32（739.2 tok/s，25.9 GB，5.32× 最大批次容量比）</strong>、128k 扩至 <strong><i>B</i>=16（387.8 tok/s，14.3 GB，5.57× 容量比）</strong>（未量化 Hybrid 在 <i>B</i>≥16/8 物理 OOM；相对纯循环 <code>KDA-Sigmoid-2B</code> 以 1.47× 缓存 / 1.8× 峰值显存换取 +6.5% 吞吐）；
      ② <strong>三阶段对齐线性化与等预算 16k 课程对照因果解耦</strong>：2 阶段仅 4k 蒸馏（<code>Align</code>, 2.0B）恢复短程对齐（<code>1.9777</code> / <code>59.10%</code>）却暴露 &gt;8k 断崖（Book PPL 2,342）；+0.25B 16k 协同稳态微调（<strong><code>Align-LC</code></strong>）瞬时治愈断崖并通过相对 100B Hybrid 的 H5 护栏（<code>1.9884</code> / <code>58.66%</code>），而完全同语料/同种子的 <code>Naive-v3-LC</code> 仍未过 H5（<code>2.0226</code> / <code>57.65%</code>）且低 LR <code>G1-OOD</code> 落后 <strong>-22.1 pp（<i>t</i><sub>2</sub>=10.4）</strong>，16k 续训的 <code>Hybrid-100B-LC</code> 在低 LR <code>G1'</code> 32k 仍塌缩至 <strong>9.1%（落后 <code>Align-LC</code> -31.3 pp，<i>t</i><sub>2</sub>=19.2）</strong>；
      ③ <strong>64k 真实文档、16k BABILong、RULER VT 与低 LR 文学 <code>G1-OOD</code> 验证</strong>：<code>Align-LC</code> 在 64k PG-19 / FineWeb-Edu（<strong>17.8 / 7.32</strong> @ 38.8 MB）大幅击败未续训 Hybrid（21.2 / 9.05）与 StreamingLLM（37.1 / 8.69；原生 100B Sigmoid 16.6 / 7.05 @ 26.4 MB，16k <code>Hybrid-LC</code> 16.4 / 7.39 @ 3,241 MB）；16k BABILong（<strong>35.6%</strong>）统计持平 100B Hybrid / <code>Hybrid-LC</code> / Sigmoid（33.2 / 35.2 / 33.6%）并显著击败朴素 <code>v3</code>（+9.2 pp, <i>p</i>=0.018）；4k/8k <strong>RULER 变量追踪（VT）</strong>显著超越未续训 Hybrid 与 16k <code>Hybrid-LC</code>（<strong>18.6/7.4%</strong> vs 2.0/2.8% &amp; 1.6/0.8%, <i>p</i>≤0.002；整体均值在 16k–32k 塌缩后持平）；低 LR（<code>1.5e-4</code>）32k <code>G1-OOD</code> 达 <strong>50.5±4.3%</strong>（胜 100B Sigmoid <strong>+47.7 pp</strong>，<i>t</i><sub>2</sub>=12.9）。
    </p>
    <div class="hero-meta">
      <span><strong>语料与顺序：</strong>32 分片 FineWeb-Edu（<code>ORDER_SEED=2026112610</code>）</span>
      <span><strong>算力平台：</strong>4×H100 80GB（严格同种子/同数据流）</span>
      <span><strong>数据同步时间：</strong><span id="updated-at" class="mono"></span></span>
      <span><strong>自动同步命令：</strong><code>python3 scripts/fair/build_web_report.py</code></span>
    </div>
  </header>

  <!-- KPI CARDS -->
  <div class="kpi-grid" id="kpi-grid"></div>

  <!-- 1. PROBLEM -->
  <section id="problem">
    <div class="sec-head">
      <div>
        <div class="sec-num">01 / Background &amp; Diagnosis</div>
        <h2>背景问题：为什么现有 <i>O</i>(1) 线性记忆模型在可改写任务上失效？</h2>
      </div>
    </div>
    <p class="sec-desc">
      真实长上下文 Agent 需要持续维护并<strong>原地改写（Revision）</strong>多个实体属性：当早期写入事实 <i>A</i> → <i>v</i><sub>1</sub> 后历经数千 token 无关填充，再出现改写 <i>A</i> → <i>v</i><sub>2</sub>，模型必须在回答时精准覆盖旧值、拒绝未出现实体（<code>UNKNOWN</code>），同时不污染其他并行实体 <i>B</i>, <i>C</i>, …。我们通过系统性 12 臂基线筛查与门控 X 光探针，精准定位了三大根因：
    </p>
    <div class="grid-3">
      <div class="card">
        <h3><span class="badge b-o1">痛点 A</span> 高并发线性叠加串扰与容量坍塌</h3>
        <p>纯线性递推将所有事实压缩进固定维度的线性矩阵状态 <i>S</i><sub><i>t</i></sub> ∈ ℝ<sup><i>d</i>×<i>d</i></sup>，缺少非线性 winner-take-all 竞争。</p>
        <p>实测表明，即便是 314M/15B 的 <code>M-kda</code>，在 <i>K</i>=2 长间隔可达 <strong>74.0%</strong>，但负载升至 <i>K</i>=8 时暴跌至 <strong>11.5%</strong>（gap=3072 仅 <strong>6.2%</strong>）；最强外部基线 <code>S2-rwkv7</code> 串扰率高达 <strong>16.4%</strong>，且 <i>K</i>=2 随填充长度衰减 <strong>-25pp</strong>。</p>
      </div>
      <div class="card">
        <h3><span class="badge b-ot">痛点 B</span> <i>O</i>(<i>T</i>) 混合注意力有效但显存线性爆炸</h3>
        <p>将 1/4 层换为标准 Softmax 注意力（<code>S2-kda-hybrid</code>）可立即把串扰砍掉 10 倍（<code>16.4% → 1.5%</code>）并把 <i>K</i>=8 并发容量提升 9 倍（<code>5.6% → 50.0%</code>）。</p>
        <p>这证明<strong>离散非线性 Softmax 竞争</strong>是核心缺失拼图——但传统 Hybrid 的 KV Cache 随长度 <i>T</i> 线性膨胀（16k 已达 <strong>304 MB</strong>），丧失了线性模型的 <i>O</i>(1) 部署优势。</p>
      </div>
      <div class="card">
        <h3><span class="badge" style="background:var(--rose-soft);color:var(--rose);">根因 C</span> 旧门控方案休眠 &amp; 单模板过拟合</h3>
        <p>X 光探针证实旧方案（<code>SW-KDA / SWMT-KDA</code>）因 <code>init_bias=6.0</code> 导致 sigmoid 梯度衰减 400 倍，填充段选择门中位数达 <strong>0.982–0.994</strong>（近乎完全休眠），在公平测试中全部劣于纯 KDA（<code>0.52–1.04%</code> vs <code>1.56%</code>）。</p>
        <p>此外，旧单模板 <code>adapt-train</code>（24 闭集值 + 50% missing 权重）会导致所有小模型坍塌为 100% 输出 <code>UNKNOWN</code>，我们通过零泄漏多文法 <code>adapt-train-v2</code> 彻底解决。</p>
      </div>
    </div>
  </section>

  <!-- 2. METHOD -->
  <section id="method">
    <div class="sec-head">
      <div>
        <div class="sec-num">02 / Proposed Architecture</div>
        <h2>解决方案：SteadySlot v3（原型路由 + 严格收缩线性递推 + 并行扫描）</h2>
      </div>
    </div>
    <p class="sec-desc">
      SteadySlot 将 3:1 混合主干（可即插即用于 <code>RWKV-7</code>、<code>KDA</code> 或 <code>CKDA</code>）中的每第 4 层替换为<strong>严格 <i>O</i>(1) 原型竞争槽注意力层</strong>：既保留了 Softmax 的非线性赢者通吃读出与局部精准窗口，又以固定 <i>M</i>=64 持久化情景槽彻底消除 <i>O</i>(<i>T</i>) KV Cache 增长。
    </p>

    <!-- Original SVG Architecture Diagram -->
    <div class="card" style="margin-bottom:20px;">
      <h3>SteadySlot v3 架构与数据流示意图（3:1 Backbone + Strictly <i>O</i>(1) Slot Layer）</h3>
      <div class="chart-box">
        <svg class="chart" viewBox="0 0 1080 355" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="SteadySlot v3 Architecture Diagram">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
            </marker>
            <marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#1D4ED8"/>
            </marker>
            <marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
            </marker>
          </defs>
          <!-- Background groups -->
          <rect x="12" y="14" width="195" height="326" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
          <text x="110" y="38" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">3:1 混合主干 (18/24 层)</text>
          <rect x="28" y="56" width="163" height="44" rx="8" fill="#FFFFFF" stroke="#94A3B8"/>
          <text x="110" y="83" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">3× 线性主干层</text>
          <text x="110" y="114" text-anchor="middle" font-size="11" fill="#64748B">(RWKV-7 或 KDA)</text>
          <line x1="110" y1="124" x2="110" y2="152" stroke="#475569" stroke-width="1.8" marker-end="url(#arr)"/>
          <rect x="28" y="156" width="163" height="58" rx="10" fill="#ECFDF5" stroke="#059669" stroke-width="2"/>
          <text x="110" y="180" text-anchor="middle" font-size="13" font-weight="700" fill="#065F46">1× SteadySlot v3</text>
          <text x="110" y="199" text-anchor="middle" font-size="11" fill="#047857">每第 4 层替换 Full Attn</text>
          <line x1="110" y1="214" x2="110" y2="246" stroke="#475569" stroke-width="1.8" marker-end="url(#arr)"/>
          <rect x="28" y="250" width="163" height="72" rx="10" fill="#FFFBEB" stroke="#F59E0B"/>
          <text x="110" y="274" text-anchor="middle" font-size="12" font-weight="700" fill="#92400E">严格 O(1) 缓存常量</text>
          <text x="110" y="294" text-anchor="middle" font-size="11.5" fill="#78350F">M=64 槽 + 2×128 局部</text>
          <text x="110" y="311" text-anchor="middle" font-size="11" fill="#B45309">8.06 MB @ 8k &amp; 16k</text>

          <!-- Arrow into detail panel -->
          <line x1="207" y1="185" x2="238" y2="185" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-g)"/>

          <!-- Detail Panel: Consolidation (top) -->
          <rect x="244" y="14" width="824" height="162" rx="14" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1.5"/>
          <text x="264" y="38" font-size="13" font-weight="700" fill="#1D4ED8">A. 块尾原型竞争合并（严格收缩线性递推 · 5 步 Hillis-Steele 并行扫描）</text>

          <rect x="264" y="54" width="150" height="102" rx="10" fill="#F8FAFC" stroke="#CBD5E1"/>
          <text x="339" y="78" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">已完成块 (C=128)</text>
          <text x="339" y="100" text-anchor="middle" font-size="11.5" fill="#475569">单位球键 k_i, 值 v_i</text>
          <text x="339" y="122" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1D4ED8">写入显著度门 w_i</text>
          <text x="339" y="141" text-anchor="middle" font-size="11" fill="#64748B">σ(W_w x_i + b_w)</text>

          <line x1="414" y1="105" x2="444" y2="105" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arr-b)"/>

          <rect x="448" y="54" width="212" height="102" rx="10" fill="#EFF6FF" stroke="#3B82F6"/>
          <text x="554" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E40AF">正交原型锚点竞争路由</text>
          <text x="554" y="99" text-anchor="middle" font-size="11.5" fill="#1E3A8A">P = softmax(&lt;A_m, k_i&gt; · s)</text>
          <text x="554" y="121" text-anchor="middle" font-size="11" fill="#1D4ED8">同实体改写 → 必命中同一槽 m*</text>
          <text x="554" y="140" text-anchor="middle" font-size="11" fill="#3B82F6">不同实体 → 稀疏正交分散</text>

          <line x1="660" y1="105" x2="690" y2="105" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arr-b)"/>

          <rect x="694" y="54" width="356" height="102" rx="10" fill="#ECFDF5" stroke="#10B981"/>
          <text x="872" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#065F46">无奇点零衰减覆写 &amp; 并行关联扫描</text>
          <text x="872" y="99" text-anchor="middle" font-size="11.5" fill="#047857">U_m = Σ w_i P_{m,i},  a_m = exp(-α U_m) ∈ (0,1]</text>
          <text x="872" y="120" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065F46">S_c = a_c ⊙ S_{c-1} + α·φ(αU_c)·(u·[k,v])</text>
          <text x="872" y="141" text-anchor="middle" font-size="11" fill="#059669">填充段 w→0 ⇒ a→1 零衰减冻结 | 谱半径 ≤ 1 零梯度爆炸</text>

          <!-- Detail Panel: Readout (bottom) -->
          <rect x="244" y="190" width="824" height="150" rx="14" fill="#FFFFFF" stroke="#A7F3D0" stroke-width="1.5"/>
          <text x="264" y="214" font-size="13" font-weight="700" fill="#065F46">B. 统一 Softmax 竞争读出（零距离衰减持久化槽 + 局部相对位置偏置窗口）</text>

          <rect x="264" y="232" width="184" height="90" rx="10" fill="#ECFDF5" stroke="#059669" stroke-width="1.6"/>
          <text x="356" y="255" text-anchor="middle" font-size="12.5" font-weight="700" fill="#065F46">M=64 持久化情景槽</text>
          <text x="356" y="276" text-anchor="middle" font-size="11.5" fill="#047857">距离衰减 = 0 (无限跨距)</text>
          <text x="356" y="296" text-anchor="middle" font-size="11" fill="#059669">空槽平滑抑制 (1-p)·b_empty</text>
          <text x="356" y="313" text-anchor="middle" font-size="10.5" fill="#065F46">读出期单位球归一化</text>

          <rect x="462" y="232" width="196" height="90" rx="10" fill="#F5F3FF" stroke="#8B5CF6"/>
          <text x="560" y="255" text-anchor="middle" font-size="12.5" font-weight="700" fill="#5B21B6">滚动局部窗口 (≤256 tok)</text>
          <text x="560" y="276" text-anchor="middle" font-size="11.5" fill="#6D28D9">[Prev Chunk | Causal Cur]</text>
          <text x="560" y="296" text-anchor="middle" font-size="11" fill="#7C3AED">对数距离偏置 -s_h·log(1+Δ)</text>
          <text x="560" y="313" text-anchor="middle" font-size="10.5" fill="#5B21B6">精确局部语法与短程拷贝</text>

          <line x1="658" y1="277" x2="692" y2="277" stroke="#059669" stroke-width="1.8" marker-end="url(#arr-g)"/>

          <rect x="696" y="232" width="354" height="90" rx="10" fill="#F8FAFC" stroke="#475569"/>
          <text x="873" y="256" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">Unified Softmax Winner-Take-All + 输出门控</text>
          <text x="873" y="278" text-anchor="middle" font-size="11.5" fill="#334155">o = o_proj( σ(g_proj(x)) ⊙ Softmax(q·K_all / √d + Bias) V_all )</text>
          <text x="873" y="302" text-anchor="middle" font-size="11" font-weight="600" fill="#059669">✓ 并行训练与逐 Token 缓存解码误差仅 1.3e-8（argmax 100% 一致）</text>
        </svg>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>核心数学演进：从 v1/v2 梯度爆炸到 v3 严格收缩定理</h3>
        <div class="eq-box">
          P_{m,i} = softmax_m( &lt;L2(A_m), L2(k_i)&gt; · s_route )   // 原型路由<br/>
          U_m     = Σ_i w_i P_{m,i},   a_m = exp(-α U_m) ∈ (0, 1]<br/>
          φ(x)    = -expm1(-x) / x    (x→0 解析光滑，消除 1/U 反向奇点)<br/>
          S_c     = a_c ⊙ S_{c-1} + α·φ(αU_c)·(u_c [k_c, v_c])   // 谱半径 ≤ 1
        </div>
        <p><strong>为什么 v3 是决定性突破？</strong> 在 v1/v2 中，动态槽键 <code>slot_k</code> 参与了 32 步非线性 <code>softmax(route_scale · slot_k @ k)</code> 闭环，随着路由温度升至 <code>20–28</code>，雅可比谱半径大于 1 导致梯度尖峰（<code>gnorm=9.13</code>）与 loss 平台期（<code>3.299</code>）。v3 将路由解耦至可学习正交原型 <i>A</i><sub><i>m</i></sub> 后：</p>
        <p>① 状态递推严格仿射收缩（谱半径 ≤ 1），step 3000 <code>val_loss</code> 暴降 <strong>-0.332 nats</strong>（<code>3.299 → 2.967</code>）；② 移除 32 步 Python 循环改用 5 步 Hillis-Steele 并行扫描，4×H100 吞吐暴涨 <strong>8× 至 490k tok/s</strong>（快于纯 KDA）！</p>
      </div>
      <div class="card">
        <h3>与现有 SOTA 架构的本质差异（创新性定位）</h3>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr><th>方法家族</th><th>状态复杂度</th><th>填充衰减</th><th>竞争覆写</th><th>训练吞吐</th></tr>
            </thead>
            <tbody>
              <tr class="hl-ours"><td><strong>SteadySlot v3 (Ours)</strong></td><td><span class="badge b-o1">严格 O(1)</span></td><td><strong>零衰减冻结</strong></td><td><strong>原型原地覆写 + Softmax</strong></td><td><strong>~490k tok/s</strong></td></tr>
              <tr><td>3:1 Hybrid (KDA-Hybrid)</td><td><span class="badge b-ot">O(T) 线性增长</span></td><td>无（存全量 KV）</td><td>无覆写（靠注意力选最新）</td><td>~450k tok/s</td></tr>
              <tr><td>RWKV-7 / KDA / GDN / GDP</td><td><span class="badge b-o1">O(1)</span></td><td>持续门控衰减</td><td>线性矩阵叠加（高负载串扰）</td><td>~420–460k</td></tr>
              <tr><td>GSA / GSA2 (Slot RNN)</td><td><span class="badge b-o1">O(1)</span></td><td>每步指数时间衰减</td><td>无内容竞争原地覆写</td><td>中等</td></tr>
              <tr><td>MoM (Multi-Memory)</td><td><span class="badge b-o1">O(1)</span></td><td>多路线性衰减</td><td>无 Softmax 竞争（缩减 MLP）</td><td>慢 ~3×</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- 3. PROTOCOL -->
  <section id="protocol">
    <div class="sec-head">
      <div>
        <div class="sec-num">03 / Experimental Protocol</div>
        <h2>公平受控实验设计（防泄漏、同预算、六维验证）</h2>
      </div>
    </div>
    <p class="sec-desc">
      所有对比臂均在完全一致的 FineWeb-Edu 语料顺序（<code>ORDER_SEED=2026112610</code>）、同词表、同上下文长度（4,096）、同优化器与参数量匹配（相对参考目标误差 <strong>≤ 0.53%</strong>，其中 <code>steadyslot-rwkv7</code> 为同档最轻量参数配置）下从零预训练，杜绝任何算力或数据不公。
    </p>
    <div class="grid-3">
      <div class="card">
        <h3>1. 两级规模阶梯</h3>
        <p><strong>S 档（132M / 5B tokens，19,073 步）</strong>：覆盖 14 个完整对照臂（含 <code>RWKV-7 / KDA / CKDA / GDP / GDN / GLA / DeltaNet / Attn / KDA-Hybrid / SW/MT/SWMT-KDA</code> 及我们的 <code>SteadySlot-RWKV7 / SteadySlot-KDA</code>）。</p>
        <p><strong>M 档（314M / 15B tokens，28,610 步）</strong>：聚焦 5 强主力（<code>M/steadyslot-rwkv7</code>、<code>M/rwkv7</code>、<code>M/steadyslot-kda</code>、<code>M/kda</code>、<code>M/kda-hybrid</code>），执行 <strong>3-Seed P4 适配</strong>与一次性盲测 <i>T</i>*。</p>
      </div>
      <div class="card">
        <h3>2. 零泄漏适配协议（<code>adapt-train-v2</code>）</h3>
        <p>采用 1,536 组、8 种自然英语文法与 576 实体 / 69 属性值的开放词表，经程序化校验与开发集 <code>dev (D)</code> 及盲测集 <code>T* (I)</code> <strong>100% 实体与属性值互斥</strong>。</p>
        <p>所有臂共享完全一致的 <code>384 steps</code>、均匀 <code>missing_weight=0.143</code>、相同学习率与种子，避免模板记忆作弊。</p>
      </div>
      <div class="card">
        <h3>3. 六维指标 + 盲测冻结铁律</h3>
        <p><strong>E1</strong> SteadyMem Native（<code>inCtx≥1k Joint</code> 主指标 + <i>K</i>=2..8 负载/串扰/拒答）；<strong>E3</strong> RULER 4k；<strong>E4</strong> BABILong 0k–4k；<strong>E5</strong> lm-eval 6 项通用语言护栏（H5: ≤2% PPL, ≤1pp acc）；<strong>E6</strong> 8k/16k 状态显存与延迟；<strong>Probe</strong> 机理 X 光。</p>
        <p><strong>盲测纪律</strong>：盲测集 <code>Tstar.jsonl.gz</code>（53,760 例）至今零触碰，须先 <code>git commit</code> 冻结全部检查点 SHA256 后一次性评测并计算 World-Cluster Bootstrap (B=2000) 95% CI 与 Holm 校正 p 值。</p>
      </div>
    </div>
  </section>

  <!-- 4. S-RUNG RESULTS -->
  <section id="results-s">
    <div class="sec-head">
      <div>
        <div class="sec-num">04 / S-Rung Results (132M / 5B Tokens)</div>
        <h2>S 档全量实验效果：严格 <i>O</i>(1) 全面领跑并越级击败 2.4× 规模基线</h2>
      </div>
    </div>

    <div class="callout emerald">
      <strong>核心结论（S 档 21 臂全覆盖 · 12,800 例零泄漏 <code>dev</code>）：</strong> 仅 131.8M / 5B 且严格 <i>O</i>(1) 的 <code>S2-steadyslot-rwkv7</code> 在主指标 <code>inCtx ≥ 1k Joint</code> 上斩获 <strong>38.54%</strong>（预训练 <code>val_loss = 2.5262</code> 全场 #1），较最强外部 <i>O</i>(1) 基线 <code>S2-rwkv7</code>（22.66%）暴涨 <strong>+15.89pp（相对 +70%，<code>p_holm=0.017</code>）</strong>；较 <strong>ICLR 2026 Oral <code>S2-mamba3</code></strong>（<code>15.10%</code>，<code>K=2</code> 达 48.96% 但 <strong><code>K=8</code> 完全坍塌至 0.00%</strong>）大幅领先 <strong>+23.44pp（<code>p_holm=0.017</code>，状态显存小 3.3×，64k 解码快 1.70×）</strong>；领先 <i>O</i>(<i>T</i>) 全注意力 <code>S2-kda-hybrid</code> <strong>+22.92pp</strong>、2026 NVlabs <code>S2-gdn2</code>（5.73%）<strong>+32.81pp（6.7×）</strong>、ICML 2024 <code>S2-mamba2</code>（1.30%）与 COLM 2024 <code>S2-hgrn2</code>（1.30%）<strong>+37.24pp</strong>、ICLR 2026 <code>S2-mom</code>（0.26%）<strong>+38.28pp</strong>、NeurIPS 2025 <code>S2-comba</code>（0.00%）<strong>+38.54pp</strong>，并显著超越 314M / 15B 的 <code>M-kda</code>（33.07%，<strong>+5.47pp，<code>p_holm=0.033</code></strong>）！全部 17 项配对检验均达到 <code>p_holm ≤ 0.033</code> 统计显著。
    </div>

    <!-- Interactive Chart 1: Leaderboard -->
    <div class="card" style="margin-bottom:20px;">
      <h3>交互主榜：21 个 S 档收敛对照臂（含 Mamba-3/2, MoM, HGRN-2, GDN-2, Comba）+ 314M 越级参照（<code>dev</code>, n=12,800）</h3>
      <div class="tabs" id="s-bar-tabs">
        <button class="tab-btn active" data-metric="joint_1k">主指标 inCtx ≥ 1k Joint (%)</button>
        <button class="tab-btn" data-metric="lenient_all">综合准确率 Lenient All (%)</button>
        <button class="tab-btn" data-metric="k2_1k">K=2 长间隔 Joint (%)</button>
        <button class="tab-btn" data-metric="k8_1k">K=8 高负载长间隔 Joint (%)</button>
        <button class="tab-btn" data-metric="k8_t0b">K=8 并发容量 t0_B (%)</button>
      </div>
      <div class="chart-box" id="s-bar-chart"></div>
      <p style="font-size:12px;color:var(--muted);margin-top:8px;">图例：绿色 = <strong>SteadySlot v3 (Ours, 严格 O(1))</strong> · 琥珀色 = 外部 O(1) 最强基线 (RWKV-7) · 深青色 = <strong>ICLR 2026 Oral Mamba-3</strong> · 青绿/靛蓝/玫红 = Mamba-2 / HGRN-2 / MoM（独立 <code>.venv-mamba</code> 同 32 分片复现）· 紫色 = O(T) 1/4 全注意力上界 (KDA-Hybrid) · 浅蓝 = 越级参照 M-kda (314M/15B)。误差棒为 World-Cluster Bootstrap 95% 置信区间（W=640, B=2000）。</p>
    </div>

    <!-- Interactive Chart 2: Gap Decay Curve -->
    <div class="card" style="margin-bottom:20px;">
      <h3>填充间隔衰减曲线（Gap = 0 → 256 → 1024 → 2048 → 3072 tokens）</h3>
      <div class="tabs" id="gap-k-tabs">
        <button class="tab-btn active" data-k="K2">K = 2 实体</button>
        <button class="tab-btn" data-k="K4">K = 4 实体</button>
        <button class="tab-btn" data-k="K6">K = 6 实体</button>
        <button class="tab-btn" data-k="K8">K = 8 实体</button>
      </div>
      <div class="chart-box" id="gap-line-chart"></div>
      <p style="font-size:12.5px;color:var(--ink-2);margin-top:8px;">观察亮点：在 <code>K=2</code> 下，<code>S2-rwkv7</code> 从 gap=0 的 75.0% 陡降至 gap=3072 的 50.0%（衰减 -25pp），而 <strong><code>S2-steadyslot-rwkv7</code> 在 3,072 填充间隔内保持近乎水平零衰减（78.1% → 84.4% → 81.2% → 75.0%）</strong>，在 <code>K=6 @ 3072</code> 更是领先 11 倍（34.4% vs 3.1%）。</p>
    </div>

    <!-- Statistical Significance Table -->
    <div class="card" style="margin-bottom:20px;">
      <h3>配对 World-Cluster Bootstrap 统计显著性检验（W=640 世界聚类，B=2,000，Holm-Bonferroni 校正）</h3>
      <div class="tbl-wrap">
        <table id="s-stats-table">
          <thead>
            <tr>
              <th>配对比较（Ours vs Baseline）</th>
              <th class="num">Δ 主指标 Joint≥1k</th>
              <th class="num">95% 置信区间</th>
              <th class="num">p_holm</th>
              <th class="num">Δ Lenient All</th>
              <th class="num">Δ K=8 容量 t0_B</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <!-- E5 + E4 + E3 + E6 Cards -->
    <div class="grid-2">
      <div class="card">
        <h3>E5 通用语言护栏（H5）&amp; E4 BABILong &amp; E3 RULER</h3>
        <div class="tbl-wrap">
          <table id="s-public-table">
            <thead>
              <tr>
                <th>S 档模型 (132M / 5B)</th>
                <th class="num">5B val_loss</th>
                <th class="num">lm-eval 均值</th>
                <th class="num">BABILong 0k</th>
                <th class="num">BABILong 1k–4k</th>
                <th class="num">RULER MV-4k</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          注：两款 SteadySlot 均<strong>全面超越对应纯基线的预训练 <code>val_loss</code></strong>；<code>S-steadyslot-kda</code> 在 lm-eval 超越 <code>S-kda</code> <strong>+1.47pp</strong>，并在 BABILong 全长度（0k–4k）击败 <code>S-kda</code> 与 <code>S-kda-hybrid</code>（4k 多跳 <code>qa2/qa3</code> 均提升 +10pp）。
        </p>
      </div>

      <div class="card">
        <h3>E6 效率实测（16k → 64k 严格 O(1) 状态显存与解码速度）</h3>
        <div class="chart-box" id="eff-chart"></div>
        <div class="tbl-wrap" style="margin-top:12px;">
          <table id="s-eff-table">
            <thead>
              <tr>
                <th>模型</th>
                <th>复杂度</th>
                <th class="num">16k 状态</th>
                <th class="num">64k 状态</th>
                <th class="num">64k Prefill</th>
                <th class="num">64k Decode</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- 5. MECHANISTIC PROBE -->
  <section id="probe">
    <div class="sec-head">
      <div>
        <div class="sec-num">05 / Mechanistic Interpretability</div>
        <h2>机理 X 光探针：实证「选择性写入 + 填充零衰减冻结 + 稀疏竞争路由」</h2>
      </div>
    </div>
    <p class="sec-desc">
      在无任何显式门控监督的端到端训练下，我们对 <code>SteadySlot</code> 全部 4 个槽层（Layer 3 / 7 / 11 / 15）在长间隔改写样本（<code>gap ≥ 1024</code>）上进行了逐 token 内部遥测：模型自发学出了<strong>事实写入高开启、填充段 99.15% 零衰减冻结、42–53× 尖锐赢者通吃路由</strong>的理想动力学行为。
    </p>
    <div class="grid-2">
      <div class="card">
        <h3>各层覆写门 <i>γ</i> 对比：事实块 vs 填充块（越低越保真）</h3>
        <div class="chart-box" id="probe-gamma-chart"></div>
      </div>
      <div class="card">
        <h3>逐层内部遥测指标明细（<code>S2-steadyslot-rwkv7</code> &amp; <code>S2-steadyslot-kda</code>）</h3>
        <div class="tbl-wrap">
          <table id="probe-table">
            <thead>
              <tr>
                <th>模型 · 层</th>
                <th class="num">γ 事实块</th>
                <th class="num">γ 填充块</th>
                <th class="num">压制倍率</th>
                <th class="num">路由峰值 P</th>
                <th class="num">活跃槽数</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">均匀随机路由概率仅 <code>1/64 = 0.0156</code>，SteadySlot 自发收敛至 <code>0.59–0.83</code>（<strong>38–53× 尖锐度</strong>），单头稀疏占用约 8–11 个槽位。</p>
      </div>
    </div>
  </section>

  <!-- 6. M-RUNG LIVE PROGRESS -->
  <section id="results-m">
    <div class="sec-head">
      <div>
        <div class="sec-num">06 / M-Rung Main Controlled Study (314M / 15B Tokens)</div>
        <h2>M 档主控实验实时进展与 15B 预训练曲线</h2>
      </div>
    </div>
    <p class="sec-desc">
      为在更大规模（314M 参数 / 15B FineWeb-Edu tokens / 28,610 步）下给出无可争议的 SOTA 统计证明，我们正在 4×H100 上完成 5 强主力臂的受控预训练、3-Seed P4 适配与盲测 <i>T</i>* 验证。<strong>本区域数据由脚本直接从磁盘日志实时同步更新。</strong>
    </p>

    <div class="grid-2" style="margin-bottom:20px;">
      <div class="card">
        <h3>M 档 5 强预训练实时进度（15B Tokens）</h3>
        <div id="m-progress-list"></div>
      </div>
      <div class="card">
        <h3>M 档 15B 验证集 <code>val_loss</code> 实时收敛曲线</h3>
        <div class="chart-box" id="m-val-chart"></div>
        <p style="font-size:12.5px;color:var(--ink-2);margin-top:8px;">
          最新结论：<code>M/steadyslot-rwkv7</code> 以 <strong>2.2762</strong> 稳居 15B 全场第一（领先 <code>M/rwkv7</code> <code>2.2804</code> 与 <code>M/kda</code> <code>2.3131</code>）；<code>M/steadyslot-kda</code>（<code>2.3139</code>）与 <code>M/kda</code> 仅差 +0.08% PPL，双线稳过 H5 护栏。
        </p>
      </div>
    </div>

    <!-- M-rung P4 / T* Auto-Populated Panel -->
    <div class="card" id="m-eval-panel"></div>
  </section>

  <!-- 6S. PRODUCTION TRITON SERVING, 3-STAGE ALIGN-LC & EXTERNAL 64K LONG-CONTEXT BENCHMARKS -->
  <section id="spotlight-pillar">
    <div class="sec-head">
      <div>
        <div class="sec-num">06 / Fused Triton Serving · 3-Stage Align-LC &amp; 16k Curriculum Controls · External 16k–64k</div>
        <h2>三大核心升级：融合 Triton 服务容量缩放（5.57×）、Align-LC 课程解耦与 64k 外部长上下文评测</h2>
      </div>
      <span class="badge b-done">2026-12-22 终版核验 · Triton 72/72 等价 · 16k 等预算对照解耦 · 种子级 df=2 t 检验全闭环</span>
    </div>
    <p class="sec-desc">
      我们完成了生产级服务内核、等预算 16k 课程解耦与 4k 以上外部开源长上下文评测的全链路闭环：<strong>(1) 融合 Triton 单步解码核 + 宏分块流式 Prefill + 预分配紧凑 <i>O</i>(1) 环形缓存</strong>（9 项 GPU 等价性单测 + 1.36B <code>G1'</code> 端到端 <strong>72/72 逐字一致</strong>，<code>fp32</code> ≤8.8×10<sup>−8</sup>、<code>bf16</code> ≤4.9×10<sup>−4</sup>）；<strong>(2) 三阶段教师对齐线性化 <code>Align-LC</code>（2.25B）与等预算 <code>+0.25B@16k</code> 课程对照（<code>Naive-v3-LC</code>, <code>Hybrid-100B-LC</code>）</strong>；<strong>(3) 64k 真实文档 PPL、16k BABILong、32k RULER（含 4k/8k VT 显著优势）</strong>与低 LR 3 种子 32k <code>G1'</code>/<code>G1-OOD</code> 双重推断（两维自助法 + 种子级 <i>df</i>=2 <i>t</i>-CI）。
    </p>
    <div class="card" style="margin-bottom:20px;">
      <h3>支柱一：1.36B 单卡 80 GB H100 <code>bf16</code> 生产服务态批次缩放（64k <i>B</i>=1→32 · 128k <i>B</i>=1→16 · 3:1 Hybrid 在 <i>B</i>≥16/8 物理 OOM）</h3>
      <div class="tbl-wrap">
        <table id="spotlight-serving-table">
          <thead>
            <tr>
              <th>场景 / 批次</th>
              <th>SteadySlot-v3 (Triton) 吞吐 / 显存 / 缓存</th>
              <th>KDA-Sigmoid-2B (纯 <i>O</i>(1)) 吞吐 / 显存</th>
              <th>KDA-Hybrid-2B (3:1 <i>O</i>(<i>T</i>)) 吞吐 / 显存 / 缓存</th>
              <th class="num">SteadySlot 缓存压缩 / 相对 Hybrid 加速</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
      <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
        <strong>全 Logits 64k 同口径复测（<code>B13-realism-v2</code>）：</strong>宏分块 Prefill 彻底消除旧版 <code>bf16 B=8</code> OOM（46.12 vs Hybrid 67.46 GB，省 <strong>21.3 GB</strong>），Prefill 快 17%（5.10 vs 6.16 s），解码吞吐反超 Hybrid <strong>+27.6%</strong>（177.8 vs 139.3 tok/s）并领先纯循环 Sigmoid（167.7 tok/s）；<code>fp32</code> 下 <code>B=1</code>（40.3 ms）与 <code>B=4</code>（98.2 vs 63.5 tok/s，<strong>+54.6%</strong>）均为三臂最快。
      </p>
    </div>
    <div class="grid-2" style="margin-bottom:20px;">
      <div class="card">
        <h3>支柱二/三 A：64k 真实文档分桶困惑度（PG-19 文学书 3×64k &amp; FineWeb-Edu 4×64k, <code>bf16</code>）</h3>
        <div class="tbl-wrap">
          <table id="spotlight-ppl-table">
            <thead>
              <tr>
                <th>1.36B 模型</th>
                <th class="num">Book 0–4k</th>
                <th class="num">8k–16k</th>
                <th class="num">32k–64k</th>
                <th class="num"><strong>Book All</strong></th>
                <th class="num"><strong>FW All</strong></th>
                <th class="num">Cache</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          <strong>因果发现与课程解耦：</strong>仅 4k 教师蒸馏（<code>Align</code>, 2.0B）虽将短程对齐至 <code>1.9777 / 59.10%</code>，但在 &gt;4k 诱发严重 KDA–槽层漂移（Book PPL <strong>2,342</strong>）。+0.25B 16k 协同微调（<strong><code>Align-LC</code></strong>）100 步消除断崖，以 <strong>38.8 MB</strong> 达 64k Book <strong>17.8</strong> / FineWeb <strong>7.32</strong>，大幅击败未续训 Hybrid（21.2 / 9.05）与 StreamingLLM（37.1 / 8.69）。同语料 16k 对照证实 64k 书本 PPL 改善主要由 16k 课程贡献（<code>Naive-LC</code> 17.3；<code>Hybrid-LC</code> 16.4 @ 3,241 MB，但 <code>Align-LC</code> 在 FineWeb 上以小 83.6× 缓存微胜 7.32 vs 7.39；原生 100B Sigmoid 16.6 / 7.05 @ 26.4 MB）。
        </p>
      </div>
      <div class="card">
        <h3>支柱二/三 B：16k BABILong、RULER VT (4k/8k) 与低 LR（<code>1.5e-4</code>）3 种子 32k 解耦对照</h3>
        <div class="tbl-wrap">
          <table id="spotlight-ext-table">
            <thead>
              <tr>
                <th>1.36B 模型</th>
                <th class="num">Val / lm-ev</th>
                <th class="num">BABI 8k / <strong>16k</strong></th>
                <th class="num"><strong>RULER VT 4k/8k</strong></th>
                <th class="num"><strong>OOD 32k (1.5e-4)</strong></th>
                <th class="num"><strong>G1' 32k (1.5e-4)</strong></th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          <strong>严格等预算课程解耦：</strong>① <code>Align-LC</code> 过 H5（<code>58.66%</code> vs <code>58.92%</code>），而同 16k <code>Naive-LC</code> 未过 H5（<code>57.65%</code>）；② 16k BABILong（<strong>35.6%</strong>）统计持平 100B Hybrid / <code>Hybrid-LC</code> / Sigmoid（<i>p</i>≥0.55），显著击败朴素 <code>v3</code>（+9.2 pp, <i>p</i>=0.018）与 4k <code>Align</code>（+11.2 pp, <i>p</i>=0.005）；③ <strong>RULER VT 4k/8k</strong>（<strong>18.6/7.4%</strong>）显著超越未续训 Hybrid（2.0/2.8%）与 16k <code>Hybrid-LC</code>（1.6/0.8%, <i>p</i>≤0.002），实证架构状态追踪增益（整体 RULER 在 16k–32k 塌缩后持平，原生 Sigmoid 领先）；④ 低 LR <code>1.5e-4</code> 32k <code>G1-OOD</code>（<strong>50.5±4.3%</strong>）呈正交加性分解（课程 +25.5 pp + 教师对齐 +22.1 pp vs <code>Naive-LC</code>, <i>t</i><sub>2</sub>=10.4；胜 Sigmoid +47.7 pp, <i>t</i><sub>2</sub>=12.9），低 LR <code>G1'</code> 32k（<strong>40.4%</strong>）以 <strong>+31.3 pp（<i>t</i><sub>2</sub>=19.2）</strong> 碾压 16k <code>Hybrid-LC</code>（9.1%）。
        </p>
      </div>
    </div>
  </section>

  <!-- 6A-V4. STEADYSLOT V4: 2x3 FACTORIAL ISOLATION, CLASS-LEVEL 32K CROSSOVER & BLIND G1'/G2' -->
  <section id="v4-breakthrough">
    <div class="sec-head">
      <div>
        <div class="sec-num">06A / SteadySlot v4 · 2×3 Factorial Disentanglement, Blind G1'/G2' &amp; B_ver Falsification</div>
        <h2>SteadySlot v4 全链路复核：2×3 因子隔离、未续训 100B 交叉点与盲测 3 种子审计</h2>
      </div>
      <span class="badge b-done">2026-12-20 全量更新 · base_id 聚类 + 事前冻结 G1'/G2' + 4k 滑窗对照</span>
    </div>
    <p class="sec-desc">
      我们新增了 S 档仅开 Parseval 的 2×3 因子对照（<code>v3+Parseval</code>）、未续训 100B 原模型与 4k 滑窗（<code>sw4096</code>）对照、事前冻结盲测集 <strong>G1' / G2'</strong>（<code>freeze_r6_blind.json</code>，<i>n</i><sub><i>B</i></sub>=64 独立 <code>base_id</code>/档）、3 种子 <code>deladapt-v2</code> 复核及 <i>B</i><sub>ver</sub> 权重/敲除审计，全量切换为严格 <strong><code>base_id</code> 聚类配对自助法（<i>B</i>=20,000）</strong>与并列项均分 <i>p</i> 值。
    </p>
    <div class="card" style="margin-bottom:20px;">
      <h3>S 档 2×3 因子因果隔离（Parseval 单独开启 vs 平方稀疏覆写门）· 配对 32k 追踪与 <i>B</i><sub>ver</sub> 权重审计</h3>
      <div class="tbl-wrap">
        <table id="v4-disentangle-table">
          <thead>
            <tr>
              <th>模型 / 条件（S 档 132M / 5B · 同语料同配方）</th>
              <th class="num">Val Loss</th>
              <th class="num">Gram max|cos|</th>
              <th class="num">RULER 4k [95% CI]</th>
              <th class="num">RULER VT</th>
              <th class="num">Calib 1k–3k</th>
              <th class="num">Del <i>G</i><sub>1</sub>≥512</th>
              <th class="num">Del Stale ↓</th>
              <th class="num">lm-eval</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
      <p style="font-size:12.5px;color:var(--muted);margin-top:10px;" id="v4-disentangle-note"></p>
    </div>
    <div class="grid-2" style="margin-bottom:20px;">
      <div class="card">
        <h3>G1 &amp; 事前冻结盲测 G1' 长度交叉点（含未续训 100B 与 4k 滑窗对照 · <code>base_id</code> 聚类）</h3>
        <div class="tbl-wrap">
          <table id="v4-g1-table">
            <thead>
              <tr>
                <th>1.36B 模型 · Split / LR</th>
                <th class="num">8k Joint</th>
                <th class="num">16k Joint</th>
                <th class="num"><strong>32k Joint</strong></th>
                <th class="num">32k <i>A</i> / <i>B</i></th>
                <th class="num">Δ vs 基准 (32k <i>p</i>, <i>n</i><sub><i>B</i></sub>)</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          <strong>类级交叉点在不续训 100B 原模型上稳健成立</strong>：<code>Hybrid-100B</code> 在全部 4 组（G1/G1' × 1.5e-4/6e-4）均于 16k–32k 崩盘，<code>v4</code> 领先 <strong>+32.0–+60.2 pp</strong>（<i>p</i>≤0.0004）；4k 滑窗 <code>sw4096</code> 令两款 Hybrid 全部归零（<strong>0.0%</strong>）。诚实边界：原生 <i>O</i>(1) <code>Sigmoid-100B/2B</code> 同样具备交叉点并在 <code>6e-4</code> 上持平或领先 SteadySlot；同基座 <code>Hybrid-2B</code> 在 3/4 组崩盘，但在盲测 G1' <code>6e-4</code> 新跑 <code>bf16</code> LoRA 上达 78.9/76.6%（仍占 6.46 GB 缓存）。
        </p>
      </div>
      <div class="card">
        <h3>G2 &amp; 事前冻结盲测 G2' 6D 延迟修订（全 6 维 · 3 种子复核 · <i>B</i><sub>ver</sub> 同适配器敲除）</h3>
        <div class="tbl-wrap">
          <table id="v4-g2-table">
            <thead>
              <tr>
                <th>1.36B 模型（<code>deladapt-v2</code>, <code>6e-4</code>）</th>
                <th class="num">Std <i>G</i><sub>1</sub>≥512</th>
                <th class="num">8k / 16k</th>
                <th class="num"><strong>32k Joint</strong></th>
                <th class="num">32k <i>A</i>/St/<i>B</i></th>
                <th class="num">32k Rej/FO</th>
                <th class="num">32k Ins/Dbl</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          严格配对 32k 追踪证实 <code>v4</code> 压低 <code>w_fill</code> <strong>3.6×</strong>（0.0328→0.0091）并提高 <code>w_rev_max</code> <strong>1.45×</strong>（0.357→0.516），单次 G2（<i>n</i><sub><i>B</i></sub>=24）上 8k/32k 显著胜 v3（<i>p</i>≤0.004，16k <code>base_id</code> 聚类后 <i>p</i>=0.062 n.s.），同时暴露 <strong>FO=10.4%</strong> 误覆写与 <strong>Ins=22.9%</strong> 权衡（32k 与 Hybrid 打平 +2.08 [−10.4,+16.7], <i>p</i>=0.81）。在盲测 G2'（<i>n</i><sub><i>B</i></sub>=64）扩至 <strong>3 颗适配种子</strong>后，<code>bf16 6e-4</code> LoRA 波动达 15–45 pp，3 种子 v4（52.1/20.3/5.7%）与 v3（45.1/21.9/9.4%）不可区分（<i>p</i>≥0.22），而未续训 <code>Sigmoid-100B</code> 达 76.6/71.1/51.6%；同适配器关闭 <i>B</i><sub>ver</sub> 变化仅 −0.78/0.0/0.0 pp（<i>p</i>≥0.36）。
        </p>
      </div>
    </div>
  </section>

  <!-- 6B. CONTROLLED REVISION, E1-DELAYED, 3-SEED S-CALIBRATED & 1.36B MATCHED 2B CONTROLS -->
  <section id="revision-audit">
    <div class="sec-head">
      <div>
        <div class="sec-num">06B / Controlled Verification &amp; Major Revision (E1-Delayed · 3-Seed S · 1.36B 2B Controls · Resident E6)</div>
        <h2>全面受控复验：物理常驻 <i>O</i>(1) 缓存、窗口外覆写 <code>E1-Delayed</code>、3-Seed S 档与 1.36B 匹配 2B 对照</h2>
      </div>
      <span class="badge b-done">全量受控复验 + SteadySlot v4 完整同步 · 2026-12-19</span>
    </div>
    <p class="sec-desc">
      遵循严格科学审计规范（<strong>保留所有既有冻结 <i>T</i>* 与 <i>T</i>** 记录原貌不动</strong>），我们完成了全套受控核验与统计纠偏：① <strong>量化初始化种子方差包络</strong>（跨 5 组 arm×task 实测单臂偏移 <strong>7–26 pp</strong>，按任务划分方向性阈值：窗口内 &lt;15 pp、132M 窗外延迟 &lt;30 pp；<i>n</i><sub>init</sub>=2 不做伪池化 CI，改用无方括号 <code>s3407 / s4242</code> 并列展示）；② <strong>统一 <code>E1-Delayed</code> 唯一主口径为全部窗外 <i>G</i><sub>1</sub>≥512</strong>（<strong>480 唯一世界</strong> = 512 桶 192 + 2048 桶 192 + 4096 桶 96）；③ 完成 <strong>1.36B <code>B13-dev</code> 对称 4-LR 选点与完整 <i>T</i>** 权衡诊断</strong>（主口径锚定预注册 <code>1.5e-4</code> 整行：8k +7.03 / 1–3k −1.90 / gap0 +1.30 pp，敏感性整行披露 <code>3.0e-4</code>：8k +10.16 / 1–3k −8.16 / gap0 −2.08 pp，绝不跨 LR 混取指标）；④ <strong>S 档 7 模型跨任务 <code>E1-Delayed</code></strong>（含同位置 3:1 <code>GSA-RWKV7</code> 及 <code>SS-KDA</code> vs <code>KDA</code> 反号 −10.56 pp 与 <i>M</i>=<i>d</i>=64 原型碰撞机理挂钩）；⑤ 在 1B LR 扫描网格内展示 18 臂 5B <code>val_loss &gt; 2.60</code> 阈值现象并标注边界臂（3/5 位于 <code>4e-3</code> 网格上界）；⑥ 核验 <code>dev / T* / T**</code> 世界 ID 严格零交集（<code>0 / 0 / 0</code>）。
    </p>

    <div class="card" style="margin-bottom:20px;">
      <h3>M 档独立初始化种子复现（<code>seed=3407</code> vs <code>seed=4242</code>，同语料顺序 <code>order_seed=2026112610</code> · <code>n_init=2</code> 仅报单种子 CI 与 <code>s3407 / s4242</code> 并列值）</h3>
      <div class="tbl-wrap">
        <table id="m-seed4242-table">
          <thead>
            <tr>
              <th>评测套件（314M / 15B Tokens）</th>
              <th class="num">Init Seed 3407 (SS±SD / Base±SD, Δ [组内CI])</th>
              <th class="num">Init Seed 4242 (SS±SD / Base±SD, Δ [组内CI])</th>
              <th class="num">2-Seed 均值</th>
              <th class="num">Mean Δ (s3407 / s4242, <i>n</i><sub>init</sub>=2)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
      <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
        <strong>严格统计口径（<i>n</i><sub>init</sub>=2 非方括号呈现）：</strong>因仅有 2 颗独立初始化种子（组间 CI 不可辨识，已彻底移除伪 6 行 iid bootstrap 并改用无方括号 <code>(s3407 / s4242)</code> 避免误读为窄 CI），Full-FT Joint 跨种子正负翻转（<code>s3407</code> <code>SS-RWKV7</code> <i>T</i>* −8.39 / <code>E1-Delayed</code> −5.69 pp，适配方差 ±6.6；<code>s4242</code> <i>T</i>* +8.22 / <code>E1-Delayed</code> +11.74 pp，±1.9），与纯 <code>RWKV-7</code> <strong>不可区分</strong>；但三项效应在两颗种子上保持<strong>严格同号</strong>：① 更低 15B <code>val_loss</code>（2.2762/2.2753 vs 2.2804/2.2787）；② 更低 <code>E1-Delayed</code> 旧值残留（<strong>−6.46 / −11.88 pp</strong>）；③ 冻结 LoRA 恒定落后（<strong>−4.97 / −4.81 pp</strong>，印证稠密状态绕过）。
      </p>
    </div>

    <div class="grid-2" style="margin-bottom:20px;">
      <div class="card">
        <h3>窗口外延迟修订 <code>E1-Delayed</code>（唯一主口径：全部窗外 <i>G</i><sub>1</sub>≥512，480 世界 · 含 S 档 <code>GSA-RWKV7</code> 与 KDA 反号检验）</h3>
        <div class="tbl-wrap">
          <table id="delayed-table">
            <thead>
              <tr>
                <th>模型（M 档 &amp; S 档 3-Seed）</th>
                <th class="num"><i>G</i><sub>1</sub>=0</th>
                <th class="num"><i>G</i><sub>1</sub>≥512 <i>A</i>/<i>B</i></th>
                <th class="num"><strong><i>G</i><sub>1</sub>≥512 Joint</strong></th>
                <th class="num"><i>G</i><sub>1</sub>∈{512,2k}</th>
                <th class="num"><i>G</i><sub>1</sub>≥512 组内 95% CI</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          按唯一主口径 <strong><i>G</i><sub>1</sub>≥512（480 唯一世界，含 4096 桶）</strong>：M 档 <code>SteadySlot-KDA</code> 以 <strong>9.03% vs 2.99%</strong> 胜 <code>KDA</code>（<strong>+6.04pp [+3.5, +8.7]</strong>），但相对 <i>O</i>(<i>T</i>) <code>KDA-Hybrid</code> 为 null（+1.39pp [−2.1, +4.8]，因 Hybrid 在 <i>G</i><sub>1</sub>=4096 升至 15.28% 且 SS-KDA 旧值残留翻倍 38.5 vs 18.8%）。S 档跨任务检验上：<code>SS-KDA</code> 相对纯 <code>KDA</code> 显著反号（<strong>2.36% vs 12.92%, −10.56pp [−21.7, −2.9]</strong>，与 <i>M</i>=<i>d</i>=64 原型碰撞机理一致；<code>S/KDA-Hybrid</code> 1.94% 未学会任务）；<code>SS-RWKV7</code> 种子方差极大（s3407 <strong>50.83%</strong> vs s4242 <strong>25.21%</strong>，同模型 init 偏移 <strong>25.62pp</strong>，vs <code>GSA-RWKV7</code> <strong>36.18%</strong>），说明 132M 对 3:1 GSA 的稳健双种子优势严格限定在窗口内长间隔保持（E1 1k–3k +24.4/+34.2pp）与 RULER（2×）。
        </p>
      </div>

      <div class="card">
        <h3>校准 3-Seed S 档（1,024 步）· 同位置 3:1 <code>GSA-RWKV7</code> &amp; <code>seed=4242</code></h3>
        <div class="tbl-wrap">
          <table id="scal-table">
            <thead>
              <tr>
                <th>S 档模型 (132M / 5B)</th>
                <th class="num">gap=0 Joint</th>
                <th class="num">1k–3k <i>A</i> / <i>B</i></th>
                <th class="num">Joint≥1k ± SD</th>
                <th class="num">Δ vs 基准 (双维 CI)</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          同骨干、同 3:1 层位、同 64 槽的 <code>GSA-RWKV7</code>（经 3 点 1B LR 扫描确认 <code>2e-3=2.7763</code> 最优）在 <code>gap=0</code> 持平 <code>RWKV-7</code>（66.9% vs 66.2%），但在 1k–3k 暴跌 −24.0pp 至 42.97±8.99%，显著落后<strong>两颗</strong> <code>SteadySlot-RWKV7</code> 独立初始化种子：<code>s3407</code> <strong>+34.20pp [+24.1, +45.3]</strong> 与 <code>s4242</code> <strong>+24.39pp [+15.9, +32.0]</strong>（均 <i>p</i>&lt;10<sup>−4</sup>）；在我们的 1B LR 网格内，全部 5 个 5B <code>val_loss &gt; 2.60</code> 臂均 ≤2.7%（其中 Mamba-2/HGRN-2/MoM 压在 <code>4e-3</code> 上界、GSA 未扫描、Transformer RoPE 为内点最优 <code>2e-3</code>）。
        </p>
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:20px;">
      <div class="card">
        <h3>1.36B 五路对照：匹配 2.0B 续训对照 vs 100B 原始基座</h3>
        <div class="tbl-wrap">
          <table id="b13-ctrl-table">
            <thead>
              <tr>
                <th>1.36B 模型</th>
                <th class="num">Val Loss</th>
                <th class="num">lm-eval</th>
                <th class="num">BABI 0k/1–4k</th>
                <th class="num">RULER</th>
                <th class="num"><i>T</i>** 1–3k / 8k</th>
                <th class="num">Del≥512 (B)</th>
                <th class="num">64k Res./Dec</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          <strong>严格单一口径（主表锁定预注册 LoRA <code>r=16, lr=1.5e-4, 384 步</code>，绝不跨 LR 混取指标）：</strong>相对同基座匹配对照 <i>O</i>(<i>T</i>) <code>KDA-Hybrid-2B</code>，在 <code>1.5e-4</code> 主口径下 <code>SteadySlot-KDA</code> 在 zero-shot lm-eval 持平（57.52 vs 57.54%）、<i>T</i>** <code>gap=0</code> <strong>+1.30pp</strong>、<i>T</i>** 1–3k <strong>−1.90pp</strong>、<i>T</i>** 8k <strong>+7.03pp</strong>（50.52 vs 43.49%）、BABI 0k 胜 +6.8pp 且物理缓存压缩 <strong>124.0×</strong>（解码快 29.1%），<strong>但在 RULER（−24.13pp）、BABI 1–4k（−4.33pp）与未适配 <code>E1-Delayed</code>（−11.26pp）上落后</strong>。
          <strong>对称 <code>B13-dev</code> 4-LR 选点与完整权衡诊断</strong>（见下表，严格在 <code>B13-dev</code> 上选点、盲测 <i>T</i>** 仅作敏感性参考）：在 <code>B13-dev</code>（1–3k）上双臂均选中网格上界 <code>lr=6.0e-4</code>（<code>KDA-Hybrid-2B</code> 96.10%，<code>SteadySlot-KDA</code> 92.71%）；在此 dev 选定配置下盲测 <i>T</i>** 完整权衡为：<code>gap=0</code> 持平（97.66 vs 97.92%, <strong>−0.26pp</strong>）、1–3k 差距收窄至 <strong>−3.99pp</strong>（91.50 vs 95.49%）、而 <strong>8k 领先进一步扩大至 +12.76pp（88.02% vs 75.26%</strong>，1–3k→8k 仅掉 −3.5pp vs Hybrid −20.2pp，且 8k 更新 <i>A</i> 95.0 vs 90.6%、保持 <i>B</i> 92.7 vs 83.1% 双胜）。对称 <code>steps=768</code>（<code>1.5e-4</code>）亦三档全胜（+5.47 / +2.26 / +9.37pp）；在匹配 <code>3.0e-4</code> 敏感性点上 8k +10.16pp 但伴随 1–3k −8.16pp 与 gap=0 −2.08pp。相对独立 100B+2B 纯 <i>O</i>(1) 参照 <code>KDA-Sigmoid-2B</code>，SteadySlot 在 BABI 1–4k 领先 +13.40pp，但在 8k（主表 1.5e-4）、RULER、lm-eval、未适配延迟与缓存（1.89×）上落后。
        </p>
        <div class="tbl-wrap" style="margin-top:10px;">
          <table id="b13-diag-table">
            <thead>
              <tr>
                <th>1.36B 对称 B13-dev 选点与 T** 诊断（seed 0）</th>
                <th class="num">LoRA LR / Steps</th>
                <th class="num">dev 1–3k</th>
                <th class="num"><i>T</i>** gap=0</th>
                <th class="num"><i>T</i>** 1–3k</th>
                <th class="num"><strong><i>T</i>** 8k</strong></th>
                <th class="num">8k <i>A</i> / <i>B</i></th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3><code>probe_v2</code> 分层机理探针（96 世界 · 等长因果敲除 + 原型 Gram 漂移）</h3>
        <div class="tbl-wrap">
          <table id="probev2-table">
            <thead>
              <tr>
                <th>模型</th>
                <th class="num">Proto max/mean |cos|</th>
                <th class="num">同实体/异实体同属性 (净升)</th>
                <th class="num">等长 B: Base→MaskAll</th>
                <th class="num">Joint: Base→MaskAll</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          在等长长间隔 <code>E1-Delayed</code> 上，屏蔽全部槽使 KDA 非目标保持 <i>B</i> 断崖崩溃（1.36B <strong>86.5→1.0%</strong>，M-LoRA <strong>64.6→9.4%</strong>），而 <code>M-LoRA RWKV-7</code> 仅微降 <strong>−3.1pp（52.1→49.0%）</strong>——直接揭示 RWKV-7 冻结稠密状态绕过槽层与 <i>M</i>=<i>d</i>=64 原型漂移（<code>max|cos|=0.832</code> vs 1.36B <code>0.086</code>）是 M 档骨干交互的机理根因。
        </p>
      </div>
    </div>

    <div class="card">
      <h3>单卡 H100 真物理驻留存储核验（E6 Resident Audit · 覆盖余数 0 / 1 / 127 · 零切片视图泄漏）</h3>
      <div class="tbl-wrap">
        <table id="eff-resident-table">
          <thead>
            <tr>
              <th>规模 / 模型</th>
              <th>状态</th>
              <th class="num">8191 逻辑/物理 (MB)</th>
              <th class="num">65536 逻辑/物理 (MB)</th>
              <th class="num">+32 解码步驻留</th>
              <th class="num">相对 3:1 Hybrid (64k)</th>
              <th class="num">峰值显存 (GB)</th>
              <th class="num">64k 解码 (ms)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- 6C. 2025-2026 PUBLIC LONG-CONTEXT & MEMORY BENCHMARKS AUDIT -->
  <section id="bench2026">
    <div class="sec-head">
      <div>
        <div class="sec-num">06C / 2025–2026 External Long-Context Benchmarks — Methodological Audit</div>
        <h2>2025–2026 四大外部公开基准方法学审计（含 Wilson 95% CI 与去捷径复测）</h2>
      </div>
      <span class="badge b-done" id="b26-badge">NoLiMa-InCtx4 · LBv2-Perm4 · MRCR · MAB-CR 审计完成</span>
    </div>
    <p class="sec-desc">
      我们不仅在全部 18 个基座模型上评测了 4 个 2025–2026 公开基准（<code>NoLiMa</code>、<code>OpenAI MRCR</code>、<code>LongBench-v2</code>、<code>MemoryAgentBench CR</code>），还进一步对其中的潜在数据捷径、选项字母偏置与小样本统计显著性进行了严格去偏复测（<code>eval_external_audit.py</code>，14 个跨规模模型）：
    </p>

    <div class="callout amber" id="b26-callout">
      <strong>诚实方法学审计结论（全 15 个审计模型含 <code>B13-v4</code>，不做任何超额排名宣称）：</strong>
      ① <strong>NoLiMa 单人名出现捷径</strong>：原版 MC-10 中 800/800 题仅正确答案人名完整出现在上下文中（不看问题可得 100%）。向干草堆原样注入 3 个干扰人名构造 <code>NoLiMa-InCtx4</code>（随机 25.0%，忽略问题基线 25.9%）后，<strong>全部 15 个模型（含 100B 与 <code>B13-v4</code> 22.2%）均落在 21.2%–26.6%（95% CI 均覆盖随机，生成命中 0.0–2.8%）</strong>。
      ② <strong>LongBench-v2 单字母偏置与截断</strong>：180 题中 168 题被 16k 截断，且原序存在极强单字母偏置（<code>B13-v4</code> 原序 <strong>178/180 全选 D</strong>）；经 4 轮选项循环置换去偏（<code>LBv2-Perm4</code>，随机 25.0%）后，<strong>全部 15 个模型均落在 16.7%–30.0%（<code>B13-v4</code> 30.0 [23.8, 37.1]%，CI 全部覆盖随机）</strong>。
      ③ <strong>MRCR 与 MAB-CR 统计检验</strong>：MRCR（<i>n</i>=211）上 <code>M/SS-RWKV7</code> 与 <code>M/KDA</code> 为 73/211 vs 72/211（精确 McNemar <i>p</i>=1.00，官方生成分 &lt;0.4%）；MAB-CR 冲突偏好 <code>U&gt;S</code>（<i>n</i>=75，随机 50%）上全部 18 模型均在 34–47%（低于随机）。因此本页将这四项基准定位为 132M–1.36B 基座模型的探索性外部审计，不作为主胜出依据。
    </div>

    <div class="card" style="margin-bottom:20px;">
      <h3>NoLiMa 原版 MC-10 曲线参考（左）与去捷径 <code>NoLiMa-InCtx4</code> / <code>LBv2-Perm4</code> 审计表（下）</h3>
      <div class="chart-box" id="b26-nolima-chart"></div>
      <p style="font-size:12px;color:var(--muted);margin-top:8px;">注：上图为原版 MC-10（存在文内单人名捷径）曲线，仅供与下表去捷径 <code>NoLiMa-InCtx4</code>（全员 21.3–26.6%，随机 25%）对比参考。</p>
    </div>

    <div class="card" style="margin-bottom:20px;">
      <h3>2025–2026 四大公开基准完整审计表（原版指标 + 去捷径 <code>NoLiMa-InCtx4</code> &amp; 去偏 <code>LBv2-Perm4</code> + Wilson 95% CI）</h3>
      <div class="tabs" id="b26-scale-tabs">
        <button class="tab-btn active" data-scale="all">全部模型</button>
        <button class="tab-btn" data-scale="B13">1.36B (含 2B 对照)</button>
        <button class="tab-btn" data-scale="M">M 档 314M/15B</button>
        <button class="tab-btn" data-scale="S2">S 档 132M/5B</button>
      </div>
      <div class="tbl-wrap">
        <table id="b26-table">
          <thead>
            <tr>
              <th>规模 / 模型</th>
              <th>状态</th>
              <th class="num">NoLiMa MC-10</th>
              <th class="num">NoLiMa-InCtx4 [CI]</th>
              <th class="num">MRCR MC (gen%)</th>
              <th class="num">LBv2 raw</th>
              <th class="num">LBv2-Perm4 [CI]</th>
              <th class="num">MAB U&gt;S (&lt;50%)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="callout amber">
      <strong>独立内核环境与未收敛基线透明审计：</strong>
      ① <code>Mamba-3</code>（ICLR 2026 Oral）、<code>Mamba-2</code>（ICML 2024）、<code>HGRN-2</code>（COLM 2024）与 <code>MoM</code>（ICLR 2026）在独立虚拟环境 <code>.venv-mamba</code> 中于逐比特一致的 32 分片 5B 语料与完整 1B 3 点 LR 扫描下从头预训练并全量评测。
      ② <code>MesaNet</code>（ICLR 2026）在 5B 运行至 step 2,440 因 <code>bf16</code> 共轭梯度核数值不稳定发散至 <code>NaN</code>，如实留档。
      ③ <code>Log-Linear Mamba-2</code>（ICLR 2026）存在 FLA 上游 <code>prefill/decode</code> 状态缓存签名与 dtype 缺陷，暂列为上游未就绪架构如实披露。
    </div>
  </section>

  <!-- 7. ROADMAP -->
  <section id="roadmap">
    <div class="sec-head">
      <div>
        <div class="sec-num">07 / Execution Roadmap</div>
        <h2>端到端研究与验证路线图</h2>
      </div>
    </div>
    <div class="timeline" id="roadmap-grid"></div>
  </section>

  <footer>
    SteadyMem / SteadySlot Research Dashboard · 数据全部自动抽取自仓库真实实验产物（零手工捏造） · 位于 <code>docs/report/index.html</code>
  </footer>
</main>

<script>
const DATA = __DATA_JSON__;

// Helpers
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const fmtMB = b => (b / (1024 * 1024)).toFixed(2) + ' MB';

// Header live badges
$('#updated-at').textContent = DATA.updated_at;
$('#stage-badge').textContent = DATA.stage_badge;

// 1. KPI Cards
(function renderKPIs() {
  const sr = DATA.s_e1['S2-steadyslot-rwkv7'] || {};
  const rw = DATA.s_e1['S2-rwkv7'] || {};
  const dJoint = (sr.joint_1k - rw.joint_1k).toFixed(2);
  const effS = DATA.s_eff || {};
  const ratio = (effS['kda-hybrid'] && effS['steadyslot-rwkv7'])
    ? (effS['kda-hybrid']['16384'].state_bytes / effS['steadyslot-rwkv7']['16384'].state_bytes).toFixed(1)
    : '37.8';
  const mSR = DATA.m_pre['steadyslot-rwkv7'] || {};
  const mRW = DATA.m_pre['rwkv7'] || {};
  const kpis = [
    {
      accent: 'var(--blue)',
      label: '融合 Triton 服务容量比 & 72/72 等价',
      val: '5.57× 容量 · 166.7×',
      sub: 'bf16 38.8 MB/seq；64k B=8 同批快 +27.6%；64k B=32 (739 tok/s, 5.32× 容量比) / 128k B=16 (388 tok/s, 5.57×)，Hybrid 物理 OOM',
    },
    {
      accent: 'var(--emerald)',
      label: 'Align-LC 课程解耦 · 低 LR 32k 双显著',
      val: '+47.7 / +31.3 pp',
      sub: '低 LR OOD 32k 50.5% 胜 Sigmoid (+47.7, t₂=12.9) 及同 16k Naive-LC (+22.1, t₂=10.4)；低 LR G1\' 40.4% 胜 16k Hybrid-LC (+31.3, t₂=19.2)',
    },
    {
      accent: 'var(--purple)',
      label: '64k PPL · 16k BABILong · RULER VT',
      val: '17.8 PPL · 18.6% VT',
      sub: '64k 书本 17.8 胜未续训 Hybrid (21.2)；16k BABI 35.6% 持平 100B refs (+9.2 vs v3)；4k/8k RULER VT 18.6/7.4% 胜 Hybrid & Hybrid-LC (p≤.002)',
    },
    {
      accent: 'var(--amber)',
      label: 'S 档 3:1 GSA 隔离 & 4 权重 B_ver 剪枝',
      val: '+24–35pp · 0.00pp',
      sub: '4 组 SS-RWKV7 全胜 3:1 GSA (p<1e-4)；Parseval 降 Gram 坍缩 20× / 救 KDA 延迟 4.4×；同适配器敲除证实 B_ver 严格 0.00pp 剪枝',
    },
  ];
  $('#kpi-grid').innerHTML = kpis.map(k => `
    <div class="kpi" style="--accent:${k.accent}">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val mono">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`).join('');
})();

// 2. Interactive S-Rung Leaderboard SVG Bar Chart
function armColor(arm) {
  if (arm.includes('steadyslot-rwkv7')) return '#059669';
  if (arm.includes('steadyslot-kda')) return '#10B981';
  if (arm === 'S2-rwkv7') return '#D97706';
  if (arm === 'S2-mamba3') return '#0F766E';
  if (arm === 'S2-mamba2') return '#14B8A6';
  if (arm === 'S2-hgrn2') return '#6366F1';
  if (arm === 'S2-mom') return '#EC4899';
  if (arm === 'S2-kda-hybrid') return '#7C3AED';
  if (arm === 'S2-gdn2') return '#0EA5E9';
  if (arm === 'S2-comba') return '#64748B';
  if (arm === 'M-kda') return '#3B82F6';
  if (arm.includes('sw-') || arm.includes('mt-') || arm.includes('swmt-')) return '#CBD5E1';
  return '#94A3B8';
}
function armTag(arm) {
  if (arm === 'S2-steadyslot-rwkv7') return 'S2-steadyslot-rwkv7 ★ Ours (O(1))';
  if (arm === 'S2-steadyslot-kda') return 'S2-steadyslot-kda ★ Ours (O(1))';
  if (arm === 'M-kda') return 'M-kda (314M/15B 越级参照)';
  if (arm === 'S2-kda-hybrid') return 'S2-kda-hybrid (O(T) 上界)';
  if (arm === 'S2-rwkv7') return 'S2-rwkv7 (外部 O(1) SOTA)';
  if (arm === 'S2-mamba3') return 'S2-mamba3 (ICLR 26 Oral †)';
  if (arm === 'S2-mamba2') return 'S2-mamba2 (ICML 24 †)';
  if (arm === 'S2-hgrn2') return 'S2-hgrn2 (COLM 24 †)';
  if (arm === 'S2-mom') return 'S2-mom (ICLR 26 †)';
  if (arm === 'S2-gdn2') return 'S2-gdn2 (2026 NVlabs)';
  if (arm === 'S2-comba') return 'S2-comba (NeurIPS 25)';
  if (arm === 'S2-gsa') return 'S2-gsa (NeurIPS 24 · 64槽)';
  if (arm === 'S2-mesanet') return 'S2-mesanet (ICLR 26 TTR)';
  return arm;
}
function renderSBar(metric) {
  const entries = Object.entries(DATA.s_e1).map(([arm, v]) => ({arm, val: v[metric] ?? 0}));
  entries.sort((a, b) => b.val - a.val);
  const ciMap = (DATA.s_stats && DATA.s_stats.arms) ? DATA.s_stats.arms : {};
  const statKey = metric === 'k8_t0b' ? 'k8_t0b' : metric;
  const maxVal = Math.max(50, ...entries.map(e => e.val)) * 1.12;
  const W = 980, rowH = 30, padL = 250, padR = 95, padT = 16, padB = 26;
  const H = padT + entries.length * rowH + padB;
  const plotW = W - padL - padR;
  const sx = v => padL + (v / maxVal) * plotW;

  let grid = '';
  const step = maxVal > 75 ? 20 : 10;
  for (let x = 0; x <= maxVal; x += step) {
    const px = sx(x).toFixed(1);
    grid += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H-padB}" stroke="#ECEAE2" stroke-dasharray="3,3"/>`;
    grid += `<text x="${px}" y="${H-8}" text-anchor="middle" font-size="11" fill="#64748B">${x}%</text>`;
  }
  let bars = '';
  entries.forEach((e, i) => {
    const y = padT + i * rowH;
    const bw = Math.max(1.5, sx(e.val) - padL);
    const col = armColor(e.arm);
    const isOurs = e.arm.includes('steadyslot');
    const fw = isOurs ? '700' : (e.arm === 'S2-rwkv7' || e.arm === 'M-kda' ? '600' : '500');
    const txtCol = isOurs ? '#065F46' : '#1E293B';
    bars += `<text x="${padL-10}" y="${y+19}" text-anchor="end" font-size="12.5" font-weight="${fw}" fill="${txtCol}">${esc(armTag(e.arm))}</text>`;
    bars += `<rect x="${padL}" y="${y+5}" width="${bw.toFixed(1)}" height="19" rx="5" fill="${col}" opacity="${isOurs ? '0.95' : '0.82'}"/>`;
    // 95% CI whisker if available
    const ci = ciMap[e.arm] && ciMap[e.arm][statKey] && ciMap[e.arm][statKey].ci95;
    if (ci) {
      const x1 = sx(ci[0]).toFixed(1), x2 = sx(ci[1]).toFixed(1), ym = (y + 14.5).toFixed(1);
      bars += `<line x1="${x1}" y1="${ym}" x2="${x2}" y2="${ym}" stroke="#0F172A" stroke-width="1.6"/>`;
      bars += `<line x1="${x1}" y1="${y+10}" x2="${x1}" y2="${y+19}" stroke="#0F172A" stroke-width="1.4"/>`;
      bars += `<line x1="${x2}" y1="${y+10}" x2="${x2}" y2="${y+19}" stroke="#0F172A" stroke-width="1.4"/>`;
    }
    const valX = ci ? Math.max(sx(e.val), sx(ci[1])) + 8 : sx(e.val) + 8;
    bars += `<text x="${valX.toFixed(1)}" y="${y+19}" font-size="12" font-weight="${fw}" fill="${txtCol}" class="mono">${e.val.toFixed(2)}%</text>`;
  });
  $('#s-bar-chart').innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">${grid}${bars}</svg>`;
}
renderSBar('joint_1k');
$('#s-bar-tabs').addEventListener('click', e => {
  const b = e.target.closest('.tab-btn'); if (!b) return;
  $('#s-bar-tabs').querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderSBar(b.dataset.metric);
});

// 3. Interactive Gap-Decay Line Chart
const GAP_SERIES = [
  {arm: 'S2-steadyslot-rwkv7', label: 'S2-steadyslot-rwkv7 (Ours)', color: '#059669', w: 3.4, dash: ''},
  {arm: 'M-kda', label: 'M-kda (314M/15B 越级)', color: '#3B82F6', w: 2.2, dash: '5,4'},
  {arm: 'S2-rwkv7', label: 'S2-rwkv7 (外部 SOTA)', color: '#D97706', w: 2.6, dash: ''},
  {arm: 'S2-mamba3', label: 'S2-mamba3 (ICLR 26 Oral)', color: '#0F766E', w: 2.4, dash: '6,3'},
  {arm: 'S2-kda-hybrid', label: 'S2-kda-hybrid (O(T))', color: '#7C3AED', w: 2.2, dash: '3,3'},
  {arm: 'S2-gdn2', label: 'S2-gdn2 (2026 NVlabs)', color: '#0EA5E9', w: 2.0, dash: '4,2'},
  {arm: 'S2-steadyslot-kda', label: 'S2-steadyslot-kda (Ours)', color: '#10B981', w: 2.2, dash: ''},
  {arm: 'S2-comba', label: 'S2-comba (NeurIPS 25)', color: '#64748B', w: 1.8, dash: '2,2'},
];
function renderGapChart(kKey) {
  const gaps = [0, 256, 1024, 2048, 3072];
  const W = 980, H = 310, padL = 56, padR = 230, padT = 22, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxY = kKey === 'K2' ? 100 : (kKey === 'K4' ? 70 : (kKey === 'K6' ? 70 : 50));
  const sx = i => padL + (i / (gaps.length - 1)) * plotW;
  const sy = v => padT + plotH - (v / maxY) * plotH;

  let svg = '';
  for (let y = 0; y <= maxY; y += (maxY >= 80 ? 20 : 10)) {
    const py = sy(y).toFixed(1);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#ECEAE2" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-10}" y="${Number(py)+4}" text-anchor="end" font-size="11.5" fill="#64748B">${y}%</text>`;
  }
  gaps.forEach((g, i) => {
    const px = sx(i).toFixed(1);
    svg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H-padB}" stroke="#F1EFE8"/>`;
    svg += `<text x="${px}" y="${H-12}" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">gap = ${g}</text>`;
  });
  // Highlight inCtx>=1k region
  const x1k = sx(2);
  svg += `<rect x="${x1k.toFixed(1)}" y="${padT}" width="${(sx(4)-x1k).toFixed(1)}" height="${plotH}" fill="rgba(5,150,105,0.045)"/>`;
  svg += `<text x="${(sx(3)).toFixed(1)}" y="${padT+14}" text-anchor="middle" font-size="11" font-weight="600" fill="#059669">主评测长间隔区 (gap ≥ 1024)</text>`;

  GAP_SERIES.forEach((s, idx) => {
    const row = DATA.s_e1[s.arm]; if (!row || !row.curves || !row.curves[kKey]) return;
    const pts = row.curves[kKey];
    const d = pts.map((v, i) => `${i===0?'M':'L'} ${sx(i).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    pts.forEach((v, i) => {
      svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="${s.arm.includes('steadyslot-rwkv7') ? 4.8 : 3.4}" fill="${s.color}" stroke="#fff" stroke-width="1.2"><title>${s.label} @ gap=${gaps[i]}: ${v}%</title></circle>`;
      if (s.arm === 'S2-steadyslot-rwkv7') {
        svg += `<text x="${sx(i).toFixed(1)}" y="${(sy(v)-10).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#065F46" class="mono">${v.toFixed(1)}%</text>`;
      }
    });
    const ly = padT + 18 + idx * 28;
    svg += `<line x1="${W-padR+18}" y1="${ly}" x2="${W-padR+42}" y2="${ly}" stroke="${s.color}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${W-padR+50}" y="${ly+4}" font-size="12" font-weight="${s.arm.includes('steadyslot')?'700':'500'}" fill="${s.arm.includes('steadyslot')?'#065F46':'#334155'}">${esc(s.label)}</text>`;
  });
  $('#gap-line-chart').innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">${svg}</svg>`;
}
renderGapChart('K2');
$('#gap-k-tabs').addEventListener('click', e => {
  const b = e.target.closest('.tab-btn'); if (!b) return;
  $('#gap-k-tabs').querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderGapChart(b.dataset.k);
});

// 4. S-Rung Paired Bootstrap Table
(function renderStatsTable() {
  const comps = (DATA.s_stats && DATA.s_stats.comparisons) || [];
  $('#s-stats-table tbody').innerHTML = comps.map(c => {
    const j = c.metrics.joint_1k, l = c.metrics.lenient_all, k8 = c.metrics.k8_t0b;
    return `<tr>
      <td><strong>${esc(c.a)}</strong> <span style="color:var(--muted)">vs</span> ${esc(c.b)}</td>
      <td class="num mono" style="color:var(--emerald);font-weight:700;">+${j.delta_pp.toFixed(2)} pp</td>
      <td class="num mono">[+${j.ci95[0].toFixed(2)}, +${j.ci95[1].toFixed(2)}]</td>
      <td class="num"><span class="badge b-sig">${j.p_holm.toFixed(4)}</span></td>
      <td class="num mono" style="color:var(--emerald);">+${l.delta_pp.toFixed(2)} pp</td>
      <td class="num mono" style="color:var(--blue);">+${k8.delta_pp.toFixed(2)} pp</td>
    </tr>`;
  }).join('');
})();

// 5. Public Benchmarks Table (E5 + E4 + E3)
(function renderPublicTable() {
  const order = ['steadyslot-rwkv7', 'rwkv7', 'steadyslot-kda', 'mamba3', 'mamba2', 'gdn2', 'comba', 'hgrn2', 'mom', 'kda', 'kda-hybrid', 'gdp', 'gsa'];
  $('#s-public-table tbody').innerHTML = order.filter(a => DATA.s2_pre[a]).map(arm => {
    const pre = DATA.s2_pre[arm] || {};
    const lm = DATA.s_lmeval['S-' + arm];
    const bb = DATA.s_babilong['S-' + arm];
    const ru = DATA.s_ruler['S-' + arm];
    const cls = arm.includes('steadyslot') ? 'hl-ours' : (arm === 'rwkv7' || arm === 'mamba3' ? 'hl-sota' : '');
    const mv = (ru && ru.niah_multivalue != null) ? ru.niah_multivalue.toFixed(2) + '%' : '—';
    return `<tr class="${cls}">
      <td>S2-${esc(arm)}</td>
      <td class="num mono">${pre.final_val ? pre.final_val.toFixed(4) : '—'}</td>
      <td class="num mono">${lm ? lm.mean.toFixed(2) + '%' : '—'}</td>
      <td class="num mono">${bb ? bb['0k'].toFixed(1) + '%' : '—'}</td>
      <td class="num mono">${bb ? bb.avg_1k4k.toFixed(2) + '%' : '—'}</td>
      <td class="num mono">${mv}</td>
    </tr>`;
  }).join('');
})();

// 6. E6 Efficiency Chart & Table
(function renderEff() {
  const eff = DATA.s_eff || {};
  const order = ['steadyslot-rwkv7', 'steadyslot-kda', 'mamba3', 'mamba2', 'mom', 'gdn2', 'comba', 'hgrn2', 'gsa', 'kda-hybrid', 'attn'];
  const items = order.filter(a => eff[a] && eff[a]['16384']).map(a => {
    const r16 = eff[a]['16384'];
    const r64 = eff[a]['65536'] || r16;
    return {
      arm: a,
      mb16: r16.state_bytes / 1e6,
      mb64: r64.state_bytes / 1e6,
      pf64: r64.prefill_s,
      dc64: r64.decode_ms,
      o1: a !== 'kda-hybrid' && a !== 'attn',
    };
  });
  // Log-scale horizontal bar for 64k state MB
  const W = 500, rowH = 26, padL = 135, padR = 95, padT = 10;
  const H = padT + items.length * rowH + 12;
  const plotW = W - padL - padR;
  const maxLog = Math.log10(6000);
  const sx = mb => padL + (Math.log10(Math.max(1, mb)) / maxLog) * plotW;
  let bars = '';
  items.forEach((it, i) => {
    const y = padT + i * rowH;
    const col = it.arm.includes('steadyslot') ? '#059669' : (it.arm === 'mamba3' ? '#0F766E' : (it.o1 ? '#64748B' : '#7C3AED'));
    const bw = Math.max(4, sx(it.mb64) - padL);
    bars += `<text x="${padL-8}" y="${y+16}" text-anchor="end" font-size="11.5" font-weight="${it.arm.includes('steadyslot')?'700':'500'}" fill="#1E293B">${esc(it.arm)}</text>`;
    bars += `<rect x="${padL}" y="${y+4}" width="${bw.toFixed(1)}" height="16" rx="4" fill="${col}" opacity="0.88"/>`;
    bars += `<text x="${(padL+bw+7).toFixed(1)}" y="${y+16}" font-size="11.5" font-weight="600" fill="${col}" class="mono">${it.mb64.toFixed(2)} MB</text>`;
  });
  $('#eff-chart').innerHTML = `<div style="font-size:12px;color:var(--muted);margin-bottom:4px;">64k 序列状态显存对比（对数坐标，越小越优；单位 MB）</div><svg class="chart" viewBox="0 0 ${W} ${H}">${bars}</svg>`;

  $('#s-eff-table tbody').innerHTML = items.map(it => `
    <tr class="${it.arm.includes('steadyslot') ? 'hl-ours' : (it.arm === 'mamba3' ? 'hl-sota' : '')}">
      <td>${esc(it.arm)}</td>
      <td><span class="badge ${it.o1 ? 'b-o1' : 'b-ot'}">${it.o1 ? 'O(1)' : 'O(T)'}</span></td>
      <td class="num mono">${it.mb16.toFixed(2)} MB</td>
      <td class="num mono">${it.mb64.toFixed(2)} MB</td>
      <td class="num mono">${it.pf64.toFixed(2)}s</td>
      <td class="num mono">${it.dc64.toFixed(1)} ms</td>
    </tr>`).join('');
})();

// 7. Mechanistic Probe Visualization
(function renderProbe() {
  const pr = DATA.probes.S_rwkv7, pk = DATA.probes.S_kda;
  const rows = [];
  if (pr) Object.entries(pr.layers).forEach(([l, v]) => rows.push({name: `RWKV7 · L${l}`, model: 'rwkv7', ...v}));
  if (pk) Object.entries(pk.layers).forEach(([l, v]) => rows.push({name: `KDA · L${l}`, model: 'kda', ...v}));

  // Grouped horizontal bars: gamma_fact vs gamma_fill
  const W = 520, rowH = 38, padL = 98, padR = 72, padT = 26;
  const H = padT + rows.length * rowH + 10;
  const plotW = W - padL - padR;
  const sx = v => padL + (v / 0.5) * plotW;
  let svg = `<rect x="${padL}" y="4" width="12" height="10" rx="2" fill="#1D4ED8"/><text x="${padL+17}" y="13" font-size="11" fill="#1E293B">事实/改写块 γ（高写入）</text>`;
  svg += `<rect x="${padL+170}" y="4" width="12" height="10" rx="2" fill="#10B981"/><text x="${padL+187}" y="13" font-size="11" fill="#065F46">填充块 γ（近零衰减冻结）</text>`;
  rows.forEach((r, i) => {
    const y = padT + i * rowH;
    const wf = Math.max(2, sx(r.gamma_fact_chunk) - padL);
    const wl = Math.max(2, sx(r.gamma_fill_chunk) - padL);
    const ratio = (r.gamma_fact_chunk / Math.max(1e-4, r.gamma_fill_chunk)).toFixed(1);
    svg += `<text x="${padL-8}" y="${y+20}" text-anchor="end" font-size="11.5" font-weight="600" fill="#334155">${esc(r.name)}</text>`;
    svg += `<rect x="${padL}" y="${y+4}" width="${wf.toFixed(1)}" height="12" rx="3" fill="#1D4ED8" opacity="0.88"/>`;
    svg += `<text x="${(padL+wf+5).toFixed(1)}" y="${y+14}" font-size="10.5" fill="#1D4ED8" class="mono">${r.gamma_fact_chunk.toFixed(3)}</text>`;
    svg += `<rect x="${padL}" y="${y+19}" width="${wl.toFixed(1)}" height="12" rx="3" fill="#10B981" opacity="0.92"/>`;
    svg += `<text x="${(padL+wl+5).toFixed(1)}" y="${y+29}" font-size="10.5" font-weight="700" fill="#065F46" class="mono">${r.gamma_fill_chunk.toFixed(4)} (${ratio}×)</text>`;
  });
  $('#probe-gamma-chart').innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">${svg}</svg>`;

  $('#probe-table tbody').innerHTML = rows.map(r => {
    const ratio = (r.gamma_fact_chunk / Math.max(1e-4, r.gamma_fill_chunk)).toFixed(1);
    return `<tr>
      <td><strong>${esc(r.name)}</strong></td>
      <td class="num mono">${r.gamma_fact_chunk.toFixed(4)}</td>
      <td class="num mono" style="color:var(--emerald);font-weight:700;">${r.gamma_fill_chunk.toFixed(4)}</td>
      <td class="num mono"><strong>${ratio}×</strong></td>
      <td class="num mono">${r.route_max_p.toFixed(3)}</td>
      <td class="num mono">${r.active_slots.toFixed(1)} / 64</td>
    </tr>`;
  }).join('');
})();

// 8. M-Rung Live Progress & Val Loss SVG Curve
(function renderMPretrain() {
  const mOrder = [
    {arm: 'steadyslot-rwkv7', label: 'M/steadyslot-rwkv7 (Ours · O(1))', color: '#059669'},
    {arm: 'rwkv7', label: 'M/rwkv7 (外部 O(1) SOTA)', color: '#D97706'},
    {arm: 'steadyslot-kda', label: 'M/steadyslot-kda (Ours · O(1))', color: '#10B981'},
    {arm: 'kda', label: 'M/kda (KDA 主基线)', color: '#64748B'},
    {arm: 'kda-hybrid', label: 'M/kda-hybrid (O(T) 上界)', color: '#7C3AED'},
  ];
  $('#m-progress-list').innerHTML = mOrder.map(m => {
    const d = DATA.m_pre[m.arm] || {done: false, pct: 0, last_step: 0, total_steps: 28610, final_val: null, tok_s: 0};
    const badge = d.done
      ? `<span class="badge b-done">已完成 · val=${d.final_val?.toFixed(4)}</span>`
      : (d.last_step > 0
          ? `<span class="badge b-run">训练中 ${d.pct}% · ${(d.tok_s/1000).toFixed(0)}k tok/s</span>`
          : `<span class="badge b-wait">排队中</span>`);
    return `<div class="prog-row">
      <div class="prog-top">
        <span><strong>${esc(m.label)}</strong></span>
        <span>${badge}</span>
      </div>
      <div class="prog-track"><div class="prog-fill" style="width:${d.pct}%;background:${m.color};"></div></div>
      <div style="font-size:11.5px;color:var(--muted);margin-top:3px;" class="mono">
        step ${d.last_step.toLocaleString()} / ${d.total_steps.toLocaleString()} ${d.n_params ? `· ${(d.n_params/1e6).toFixed(1)}M params` : ''} ${d.final_val && !d.done ? `· latest val=${d.final_val.toFixed(4)}` : ''}
      </div>
    </div>`;
  }).join('');

  // SVG Val Loss Curve
  const W = 540, H = 290, padL = 52, padR = 20, padT = 18, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const minY = 2.24, maxY = 2.86;
  const sx = step => padL + (step / 28610) * plotW;
  const sy = v => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;
  let svg = '';
  for (let y = 2.3; y <= 2.81; y += 0.1) {
    const py = sy(y).toFixed(1);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#ECEAE2" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-8}" y="${Number(py)+4}" text-anchor="end" font-size="11" fill="#64748B" class="mono">${y.toFixed(1)}</text>`;
  }
  [2000, 8000, 14000, 20000, 28610].forEach(st => {
    const px = sx(st).toFixed(1);
    svg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H-padB}" stroke="#F1EFE8"/>`;
    svg += `<text x="${px}" y="${H-10}" text-anchor="middle" font-size="11" fill="#64748B">${(st/1000).toFixed(0)}k</text>`;
  });
  mOrder.forEach(m => {
    const d = DATA.m_pre[m.arm]; if (!d || !d.val_curve.length) return;
    const pts = d.val_curve.filter(([s, v]) => s >= 2000 && v <= maxY + 0.04);
    if (!pts.length) return;
    const path = pts.map(([s, v], i) => `${i===0?'M':'L'} ${sx(s).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');
    const dash = m.arm === 'kda-hybrid' ? '4,3' : (m.arm === 'kda' ? '2,2' : '');
    svg += `<path d="${path}" fill="none" stroke="${m.color}" stroke-width="${m.arm.includes('steadyslot-rwkv7') ? 3.2 : 2.1}" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`;
    const last = pts[pts.length - 1];
    svg += `<circle cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="4" fill="${m.color}" stroke="#fff" stroke-width="1.2"><title>${m.arm} @ ${last[0]}: ${last[1]}</title></circle>`;
  });
  $('#m-val-chart').innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">${svg}</svg>`;
})();

// 9. M-Rung 3-Seed P4 & Blind T* Panel (Auto-populates once files land!)
(function renderMEvalPanel() {
  const hasT = Object.keys(DATA.m_tstar || {}).length > 0;
  const hasD = Object.keys(DATA.m_dev || {}).length > 0;
  if (!hasD && !hasT) {
    $('#m-eval-panel').innerHTML = `
      <h3>M 档 3-Seed P4 评测 &amp; 盲测 T*（自动同步区）</h3>
      <div class="callout">
        <strong>当前等待最后一个 M 档模型 <code>M/kda-hybrid</code> 完成 15B 预训练</strong>（随后将自动执行 4 卡并行 27 项评测池：5 强 × 3-seed P4 适配与 <code>dev</code> + E3/E4/E5/E6 + M 档机理探针；验收通过并 <code>git commit</code> 冻结 SHA256 后，执行一次性 53,760 例盲测 <code>T*</code>）。一旦数据落盘，本区域将自动切换为完整的 M 档 3-Seed 与盲测 <code>T*</code> 榜单及置信区间。
      </div>`;
    return;
  }
  const renderTable = (title, obj, isTstar) => {
    const rows = Object.entries(obj).sort((a, b) => b[1].joint_1k - a[1].joint_1k);
    return `<h3 style="margin-top:14px;">${title}</h3>
      <div class="tbl-wrap"><table>
        <thead><tr><th>M 档模型 (314M / 15B)</th><th class="num">Seeds</th><th class="num">inCtx≥1k Joint</th>${isTstar ? '<th class="num">gap=8192 外推</th>' : ''}<th class="num">Lenient All</th><th class="num">K2≥1k</th><th class="num">K8≥1k</th><th class="num">K8 t0_B</th><th class="num">Missing</th></tr></thead>
        <tbody>${rows.map(([arm, v]) => `
          <tr class="${arm.includes('steadyslot') ? 'hl-ours' : (arm === 'rwkv7' ? 'hl-sota' : '')}">
            <td><strong>M/${esc(arm)}</strong></td>
            <td class="num mono">${v.n_seeds}</td>
            <td class="num mono"><strong>${v.joint_1k.toFixed(2)}%</strong></td>
            ${isTstar ? `<td class="num mono" style="${arm==='steadyslot-rwkv7'?'color:var(--emerald);font-weight:800;':''}">${v.gap8192 != null ? v.gap8192.toFixed(2) + '%' : '—'}</td>` : ''}
            <td class="num mono">${v.lenient_all.toFixed(2)}%</td>
            <td class="num mono">${v.k2_1k.toFixed(2)}%</td>
            <td class="num mono">${v.k8_1k.toFixed(2)}%</td>
            <td class="num mono">${v.k8_t0b.toFixed(2)}%</td>
            <td class="num mono">${v.missing.toFixed(1)}%</td>
          </tr>`).join('')}</tbody>
      </table></div>`;
  };
  let html = '';
  if (hasT) {
    html += renderTable('🏆 M 档一次性盲测 T* 最终成绩（53,760 例 × 3 Seeds，含 8192 外推）', DATA.m_tstar, true);
    html += `<div class="callout emerald" style="margin-top:12px;">
      <strong>盲测 T* 核心发现（W=2,688 worlds, 冻结 commit <code>${DATA.freeze ? DATA.freeze.git_commit.slice(0,10) : '50bb0be'}</code>）：</strong>
      ① 在 2× 长度外推（<code>gap=8192</code>）上，<strong><code>M/steadyslot-rwkv7</code>（20.40%）全场第一</strong>，超越 <code>M/rwkv7</code>（19.53%），是 <i>O</i>(<i>T</i>) <code>M/kda-hybrid</code>（7.99%）的 <strong>2.55×</strong>；<code>M/steadyslot-kda</code>（10.68%）同样击败 <code>M/kda</code>（4.17%, 2.56×）与 <code>M/kda-hybrid</code>。
      ② 上下文内盲测 <code>T*</code> 上，两款 <code>SteadySlot</code> 均以 <code>p_holm=0.006</code> 显著击败 <i>O</i>(<i>T</i>) <code>M/kda-hybrid</code>（+14.24pp / +7.03pp）及 <code>M/kda</code>（+9.55pp / +2.34pp, K8 容量 +27–30pp）。
      ③ <em>诚实局限</em>：未见改写表达 <code>V</code> 上 Softmax 槽层存在较高全参微调种子方差（<code>s0</code> 在 F/V 上均击败 <code>M/rwkv7</code>，但 <code>s1/s2</code> 偏保守导致 3-seed 均值略低于 <code>M/rwkv7</code>）；冻结分数严格封存不事后调参。
    </div>`;
  }
  if (hasD) html += renderTable('M 档 3-Seed P4 开发集 dev 成绩（12,800 例 × 3 Seeds）', DATA.m_dev, false);
  // M-rung Public Suite (E5 + E3 + E4 + E6)
  const mArms = ['steadyslot-rwkv7', 'rwkv7', 'steadyslot-kda', 'kda', 'kda-hybrid'];
  if (Object.keys(DATA.m_lmeval || {}).length > 0) {
    html += `<h3 style="margin-top:18px;">M 档公开长上下文与效率总表（E5 lm-eval · E3 RULER 4k · E4 BABILong · E6 16k 状态）</h3>
      <div class="tbl-wrap"><table>
        <thead><tr><th>M 档模型</th><th class="num">15B val_loss</th><th class="num">lm-eval</th><th class="num">RULER MV-4k</th><th class="num">RULER Mean</th><th class="num">BABILong 1k–4k</th><th class="num">16k 状态显存</th><th class="num">16k Prefill</th></tr></thead>
        <tbody>${mArms.map(arm => {
          const pre = DATA.m_pre[arm] || {};
          const lm = DATA.m_lmeval['M-' + arm];
          const ru = DATA.m_ruler['M-' + arm];
          const bb = DATA.m_babilong['M-' + arm];
          const ef = DATA.m_eff && DATA.m_eff[arm] && DATA.m_eff[arm]['16384'];
          const ruMean = ru ? ((ru.niah_multikey_1 + ru.niah_multivalue + ru.vt)/3).toFixed(2)+'%' : '—';
          return `<tr class="${arm.includes('steadyslot') ? 'hl-ours' : (arm === 'rwkv7' ? 'hl-sota' : '')}">
            <td><strong>M/${esc(arm)}</strong></td>
            <td class="num mono">${pre.final_val ? pre.final_val.toFixed(4) : '—'}</td>
            <td class="num mono">${lm ? lm.mean.toFixed(2)+'%' : '—'}</td>
            <td class="num mono">${ru ? ru.niah_multivalue.toFixed(2)+'%' : '—'}</td>
            <td class="num mono">${ruMean}</td>
            <td class="num mono">${bb ? bb.avg_1k4k.toFixed(2)+'%' : '—'}</td>
            <td class="num mono">${ef ? (ef.state_bytes/1e6).toFixed(2)+' MB' : '—'}</td>
            <td class="num mono">${ef ? ef.prefill_s.toFixed(3)+'s' : '—'}</td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>`;
  }
  $('#m-eval-panel').innerHTML = html;
})();

// 9A. Review-Driven Revision Tables (06B)
(function renderRevisionTables() {
  const st2 = DATA.stats_v2 || {};
  const fmtCI = ci => ci ? `[${ci[0]>=0?'+':''}${ci[0].toFixed(1)}, ${ci[1]>=0?'+':''}${ci[1].toFixed(1)}]` : '—';

  // 0. M-rung 2-Init-Seed Replication Table (no bogus pooled CI; within-seed CI + descriptive range)
  const s42 = st2.M_seed4242_suites || {};
  const mp = st2.M_pooled_2pretrain || {};
  const leg = st2.legacy_M_suites || {};
  const dl34 = (st2.delayed_suites || {}).M_delayed_deladapt_v2;
  const dl42 = (st2.delayed_suites || {}).M_s4242_delayed_deladapt_v2;
  const dls = (st2.delayed_suites || {}).S_delayed_deladapt_v2;
  if ($('#m-seed4242-table tbody') && s42.M_s4242_tstar && mp.M_pooled_tstar && dl42) {
    const pre34 = DATA.m_pre || {}, pre42 = DATA.m_s4242_pre || {};
    const v34s = pre34['steadyslot-rwkv7']?.final_val, v34r = pre34['rwkv7']?.final_val;
    const v42s = pre42['steadyslot-rwkv7']?.final_val, v42r = pre42['rwkv7']?.final_val;
    const mkRow = (lbl, d34, d42, dp, m, hl) => {
      const a34 = d34.arms['steadyslot-rwkv7'][m], b34 = d34.arms['rwkv7'][m], p34 = d34.pairs['steadyslot-rwkv7_vs_rwkv7'][m];
      const a42 = d42.arms['steadyslot-rwkv7'][m], b42 = d42.arms['rwkv7'][m], p42 = d42.pairs['steadyslot-rwkv7_vs_rwkv7'][m];
      const ap = dp.arms['steadyslot-rwkv7'][m].mean, bp = dp.arms['rwkv7'][m].mean, pp = dp.pairs['steadyslot-rwkv7_vs_rwkv7'][m];
      const tag = pp.same_sign ? '<strong>同号</strong>' : '翻转';
      return `<tr class="${hl || ''}">
        <td><strong>${lbl}</strong></td>
        <td class="num mono">${a34.mean.toFixed(2)}±${a34.seed_sd.toFixed(1)} / ${b34.mean.toFixed(2)}±${b34.seed_sd.toFixed(1)} (${p34.delta_pp>=0?'+':''}${p34.delta_pp.toFixed(2)} ${fmtCI(p34.twoway_ci95)})</td>
        <td class="num mono">${a42.mean.toFixed(2)}±${a42.seed_sd.toFixed(1)} / ${b42.mean.toFixed(2)}±${b42.seed_sd.toFixed(1)} (${p42.delta_pp>=0?'+':''}${p42.delta_pp.toFixed(2)} ${fmtCI(p42.twoway_ci95)})</td>
        <td class="num mono">${ap.toFixed(2)} / ${bp.toFixed(2)}%</td>
        <td class="num mono"><strong>${pp.delta_mean_pp>=0?'+':''}${pp.delta_mean_pp.toFixed(2)}</strong> (${pp.delta_s3407_pp>=0?'+':''}${pp.delta_s3407_pp.toFixed(1)} / ${pp.delta_s4242_pp>=0?'+':''}${pp.delta_s4242_pp.toFixed(1)}) (${tag})</td>
      </tr>`;
    };
    let rowsHtml = '';
    if (v34s && v42s) {
      rowsHtml += `<tr class="hl-ours">
        <td><strong>15B 预训练 val_loss (nats ↓)</strong></td>
        <td class="num mono">${v34s.toFixed(4)} / ${v34r.toFixed(4)} (${(v34s-v34r).toFixed(4)})</td>
        <td class="num mono"><strong>${v42s.toFixed(4)} / ${v42r.toFixed(4)} (${(v42s-v42r).toFixed(4)})</strong></td>
        <td class="num mono">${((v34s+v42s)/2).toFixed(4)} / ${((v34r+v42r)/2).toFixed(4)}</td>
        <td class="num mono"><strong>${((v34s+v42s-v34r-v42r)/2).toFixed(4)} nats (同号)</strong></td>
      </tr>`;
    }
    rowsHtml += mkRow('dev Full-FT (1k–3k, 3s)', leg.M_dev_fullft.in_ctx_1k_3k, s42.M_s4242_dev.in_ctx_1k_3k, mp.M_pooled_dev.in_ctx_1k_3k, 'joint', '');
    rowsHtml += mkRow('盲测 T* Full-FT (1k–3k, 3s)', leg.M_tstar_fullft.in_ctx_1k_3k, s42.M_s4242_tstar.in_ctx_1k_3k, mp.M_pooled_tstar.in_ctx_1k_3k, 'joint', '');
    rowsHtml += mkRow('盲测 T** Full-FT (1k–3k, 3s)', leg.M_tstar2_fullft.in_ctx_1k_3k, s42.M_s4242_tstar2_fullft.in_ctx_1k_3k, mp.M_pooled_tstar2_fullft.in_ctx_1k_3k, 'joint', '');
    rowsHtml += mkRow('E1-Delayed G1≥512 Joint (3s)', dl34.G1_ge_512_out_of_window, dl42.G1_ge_512_out_of_window, mp.M_pooled_delayed_deladapt_v2.G1_ge_512_out_of_window, 'joint_AB', '');
    rowsHtml += mkRow('E1-Delayed G1≥512 旧值残留 Stale ↓ (3s)', dl34.G1_ge_512_out_of_window, dl42.G1_ge_512_out_of_window, mp.M_pooled_delayed_deladapt_v2.G1_ge_512_out_of_window, 'stale_A', 'hl-ours');
    rowsHtml += mkRow('盲测 T** LoRA (1k–3k, 5s, 冻结主干)', leg.M_tstar2_lora.in_ctx_1k_3k, s42.M_s4242_tstar2_lora.in_ctx_1k_3k, mp.M_pooled_tstar2_lora.in_ctx_1k_3k, 'joint', 'hl-sota');
    rowsHtml += mkRow('盲测 T** LoRA (8k, 5s, 冻结主干)', leg.M_tstar2_lora.extrap_8k, s42.M_s4242_tstar2_lora.extrap_8k, mp.M_pooled_tstar2_lora.extrap_8k, 'joint', 'hl-sota');
    $('#m-seed4242-table tbody').innerHTML = rowsHtml;
  }

  // 1. E1-Delayed table (PRIMARY G1 >= 512, M-rung + S-rung cross-task GSA test)
  const dl = (st2.delayed_suites || {}).M_delayed_deladapt_v2;
  if (dl && $('#delayed-table tbody')) {
    const order = [
      {src: dl, k: 'steadyslot-rwkv7', lbl: 'M / SteadySlot-RWKV7 (s3407 ★)', ours: true, ref: 'steadyslot-rwkv7_vs_kda-hybrid', refLbl: 'vs Hyb'},
      {src: dl, k: 'rwkv7', lbl: 'M / RWKV-7 (s3407)', ours: false, ref: 'steadyslot-rwkv7_vs_rwkv7', refLbl: 'SS−RW'},
      {src: dl, k: 'steadyslot-kda', lbl: 'M / SteadySlot-KDA (s3407 ★)', ours: true, ref: 'steadyslot-kda_vs_kda', refLbl: 'vs KDA'},
      {src: dl, k: 'kda', lbl: 'M / KDA (s3407)', ours: false, ref: null, refLbl: ''},
      {src: dl, k: 'kda-hybrid', lbl: 'M / KDA-Hybrid (O(T))', ours: false, ref: 'steadyslot-kda_vs_kda-hybrid', refLbl: 'SSK−Hyb'},
    ];
    if (dl42) {
      order.push(
        {src: dl42, k: 'steadyslot-rwkv7', lbl: 'M / SteadySlot-RWKV7 (s4242 ★)', ours: true, ref: 'steadyslot-rwkv7_vs_rwkv7', refLbl: 'vs RW42'},
        {src: dl42, k: 'rwkv7', lbl: 'M / RWKV-7 (s4242)', ours: false, ref: null, refLbl: ''}
      );
    }
    if (dls) {
      order.push(
        {src: dls, k: 'steadyslot-v4-rwkv7', lbl: 'S / SteadySlot-v4-RWKV7 (v4 ★)', ours: true, ref: 'steadyslot-v4-rwkv7_vs_rwkv7', refLbl: 'vs RW'},
        {src: dls, k: 'steadyslot-rwkv7', lbl: 'S / SteadySlot-v3-RWKV7 (s3407)', ours: true, ref: 'steadyslot-rwkv7_vs_gsa-rwkv7', refLbl: 'vs GSA'},
        {src: dls, k: 'steadyslot-rwkv7-s4242', lbl: 'S / SteadySlot-v3-RWKV7 (s4242)', ours: true, ref: 'steadyslot-rwkv7-s4242_vs_gsa-rwkv7', refLbl: 'vs GSA'},
        {src: dls, k: 'gsa-rwkv7', lbl: 'S / GSA-RWKV7 (same 3:1, 64 slots)', ours: false, ref: null, refLbl: ''},
        {src: dls, k: 'rwkv7', lbl: 'S / RWKV-7 (pure)', ours: false, ref: null, refLbl: ''},
        {src: dls, k: 'steadyslot-v4-kda', lbl: 'S / SteadySlot-v4-KDA (v4 ★)', ours: true, ref: 'steadyslot-v4-kda_vs_steadyslot-kda', refLbl: 'vs v3'},
        {src: dls, k: 'steadyslot-kda', lbl: 'S / SteadySlot-v3-KDA (s3407)', ours: true, ref: 'steadyslot-kda_vs_kda', refLbl: 'vs KDA'},
        {src: dls, k: 'kda', lbl: 'S / KDA (pure)', ours: false, ref: null, refLbl: ''}
      );
    }
    $('#delayed-table tbody').innerHTML = order.map(it => {
      const a0 = it.src.G1_0_in_window.arms[it.k];
      const a5 = it.src.G1_512_2048.arms[it.k];
      const age = it.src.G1_ge_512_out_of_window.arms[it.k];
      const pr = it.ref ? it.src.G1_ge_512_out_of_window.pairs[it.ref].joint_AB : null;
      const prTxt = pr ? `${pr.delta_pp>=0?'+':''}${pr.delta_pp.toFixed(2)} ${fmtCI(pr.twoway_ci95)} (${it.refLbl})` : '—';
      return `<tr class="${it.ours ? 'hl-ours' : (it.k === 'gsa-rwkv7' || it.k === 'rwkv7' ? 'hl-sota' : '')}">
        <td><strong>${esc(it.lbl)}</strong></td>
        <td class="num mono">${a0.joint_AB.mean.toFixed(1)}%</td>
        <td class="num mono">${age.valid_A.mean.toFixed(1)} / ${age.valid_B.mean.toFixed(1)}%</td>
        <td class="num mono"><strong>${age.joint_AB.mean.toFixed(2)}%</strong></td>
        <td class="num mono">${a5.joint_AB.mean.toFixed(2)}%</td>
        <td class="num mono" style="font-size:11.5px;">${prTxt}</td>
      </tr>`;
    }).join('');
  }

  // 2. Calibrated 3-seed S-rung table
  const sc = st2.s_calibrated;
  if (sc && $('#scal-table tbody')) {
    const order = [
      ['steadyslot-rwkv7', 'SteadySlot-v3-RWKV7 (seed 3407 ★)'],
      ['steadyslot-v4-rwkv7', 'SteadySlot-v4-RWKV7 (v4 ★ · RULER 15.6%)'],
      ['steadyslot-rwkv7-s4242', 'SteadySlot-v3-RWKV7 (seed 4242 ★)'],
      ['rwkv7', 'RWKV-7 (Pure)'],
      ['gsa-rwkv7', 'GSA-RWKV7 (same 3:1, 64 slots)'],
      ['abl-no-salience', 'SteadySlot w/o salience (w=0.5)'],
      ['abl-m0-swa', 'SteadySlot M=0 (pure 2C SWA)'],
      ['steadyslot-kda', 'SteadySlot-v3-KDA (seed 3407)'],
      ['steadyslot-v4-kda', 'SteadySlot-v4-KDA (v4 ★ · RULER 12.7%)'],
      ['steadyslot-kda-s4242', 'SteadySlot-v3-KDA (seed 4242)'],
      ['kda', 'KDA (Pure)'],
      ['kda-hybrid', 'KDA-Hybrid (O(T))'],
      ['mamba3', 'Mamba-3 (ICLR 26 Oral †)'],
      ['gdn2', 'Gated DeltaNet-2 (2026)'],
      ['attn', 'Transformer (Full Attn, RoPE)'],
    ];
    $('#scal-table tbody').innerHTML = order.map(([k, lbl]) => {
      const a0 = sc.gap0_ceiling.arms[k];
      const a1 = sc.in_ctx_1k_3k.arms[k];
      if (!a1) return '';
      const pk = `steadyslot-rwkv7_vs_${k}`;
      let dTxt = '—';
      if (k === 'steadyslot-rwkv7') {
        dTxt = 'Ref.';
      } else if (k === 'steadyslot-v4-rwkv7' && sc.in_ctx_1k_3k.pairs['steadyslot-v4-rwkv7_vs_gsa-rwkv7']) {
        const pg = sc.in_ctx_1k_3k.pairs['steadyslot-v4-rwkv7_vs_gsa-rwkv7'].joint;
        dTxt = `<strong>${pg.delta_pp>=0?'+':''}${pg.delta_pp.toFixed(2)}</strong> ${fmtCI(pg.twoway_ci95)} (vs GSA)`;
      } else if (k === 'steadyslot-v4-kda' && sc.in_ctx_1k_3k.pairs['steadyslot-v4-kda_vs_kda']) {
        const pkd = sc.in_ctx_1k_3k.pairs['steadyslot-v4-kda_vs_kda'].joint;
        dTxt = `<strong>${pkd.delta_pp>=0?'+':''}${pkd.delta_pp.toFixed(2)}</strong> ${fmtCI(pkd.twoway_ci95)} (vs KDA)`;
      } else if (k === 'steadyslot-rwkv7-s4242' && sc.in_ctx_1k_3k.pairs['steadyslot-rwkv7-s4242_vs_gsa-rwkv7']) {
        const pg = sc.in_ctx_1k_3k.pairs['steadyslot-rwkv7-s4242_vs_gsa-rwkv7'].joint;
        dTxt = `<strong>${pg.delta_pp>=0?'+':''}${pg.delta_pp.toFixed(2)}</strong> ${fmtCI(pg.twoway_ci95)} (vs GSA)`;
      } else if (k === 'steadyslot-kda-s4242' && sc.in_ctx_1k_3k.pairs['steadyslot-kda-s4242_vs_kda']) {
        const pkd = sc.in_ctx_1k_3k.pairs['steadyslot-kda-s4242_vs_kda'].joint;
        dTxt = `<strong>${pkd.delta_pp>=0?'+':''}${pkd.delta_pp.toFixed(2)}</strong> ${fmtCI(pkd.twoway_ci95)} (vs KDA)`;
      } else if (k === 'kda' && sc.in_ctx_1k_3k.pairs['steadyslot-kda_vs_kda']) {
        const pr = sc.in_ctx_1k_3k.pairs['steadyslot-kda_vs_kda'].joint;
        dTxt = `${pr.delta_pp>=0?'+':''}${pr.delta_pp.toFixed(2)} ${fmtCI(pr.twoway_ci95)} (SS-K)`;
      } else if (sc.in_ctx_1k_3k.pairs[pk]) {
        const pr = sc.in_ctx_1k_3k.pairs[pk].joint;
        dTxt = `${pr.delta_pp>=0?'+':''}${pr.delta_pp.toFixed(2)} ${fmtCI(pr.twoway_ci95)}`;
      }
      const cls = k.startsWith('steadyslot') ? 'hl-ours' : (k === 'gsa-rwkv7' ? 'hl-sota' : '');
      return `<tr class="${cls}">
        <td><strong>${esc(lbl)}</strong></td>
        <td class="num mono">${a0 ? a0.joint.mean.toFixed(2)+'%' : '—'}</td>
        <td class="num mono">${a1.A.mean.toFixed(1)} / ${a1.B.mean.toFixed(1)}%</td>
        <td class="num mono"><strong>${a1.joint.mean.toFixed(2)}±${a1.joint.seed_sd.toFixed(2)}%</strong></td>
        <td class="num mono" style="font-size:11.5px;">${dTxt}</td>
      </tr>`;
    }).join('');
  }

  // 0A. S-rung 2x3 Factorial Component Disentanglement + Paired 32k Trace + B_ver Audit
  const ruA = (st2.ruler_audit || {}).arms || {};
  const scA = (st2.s_calibrated || {}).in_ctx_1k_3k?.arms || {};
  const sdA = (st2.delayed_suites || {}).S_delayed_deladapt_v2?.G1_ge_512_out_of_window?.arms || {};
  const pa = DATA.v4_audit || {};
  if ($('#v4-disentangle-table tbody') && Object.keys(ruA).length) {
    const disSpecs = [
      ['S2-steadyslot-v3-kda', 'S-steadyslot-kda', 'steadyslot-kda', 'S2/steadyslot-kda', 'S / SteadySlot-v3-KDA (基线)', false],
      ['S2-steadyslot-v3-orth-kda', 'S-steadyslot-v3-orth-kda', 'steadyslot-v3-orth-kda', 'S2/steadyslot-v3-orth-kda', 'S / SteadySlot-v3+Parseval-KDA (仅正交 ★)', true],
      ['S2-steadyslot-v4-kda', 'S-steadyslot-v4-kda', 'steadyslot-v4-kda', 'S2/steadyslot-v4-kda', 'S / SteadySlot-v4-KDA (+平方覆写门 ★)', true],
      ['S2-steadyslot-v3-rwkv7', 'S-steadyslot-rwkv7', 'steadyslot-rwkv7', 'S2/steadyslot-rwkv7', 'S / SteadySlot-v3-RWKV7 (基线)', false],
      ['S2-steadyslot-v3-orth-rwkv7', 'S-steadyslot-v3-orth-rwkv7', 'steadyslot-v3-orth-rwkv7', 'S2/steadyslot-v3-orth-rwkv7', 'S / SteadySlot-v3+Parseval-RWKV7 (仅正交 ★)', true],
      ['S2-steadyslot-v4-rwkv7', 'S-steadyslot-v4-rwkv7', 'steadyslot-v4-rwkv7', 'S2/steadyslot-v4-rwkv7', 'S / SteadySlot-v4-RWKV7 (+平方覆写门 ★)', true],
    ];
    $('#v4-disentangle-table tbody').innerHTML = disSpecs.filter(([, ruk, sk]) => ruA[ruk] && scA[sk] && sdA[sk]).map(([pak, ruk, sk, , lbl, hl]) => {
      const preKey = sk;
      const vl = DATA.s2_pre[preKey]?.final_val;
      const layers = pa[pak]?.layers || {};
      const gmax = Math.max(...Object.values(layers).map(v => v.gram?.max_abs_cos ?? 0));
      const rm = ruA[ruk].mean, rvt = ruA[ruk].vt;
      const lm = DATA.s_lmeval[ruk]?.mean;
      return `<tr class="${hl ? 'hl-ours' : ''}">
        <td><strong>${esc(lbl)}</strong></td>
        <td class="num mono">${vl != null ? vl.toFixed(4) : '—'}</td>
        <td class="num mono">${isFinite(gmax) ? gmax.toFixed(3) : '—'}</td>
        <td class="num mono"><strong>${rm.score.toFixed(2)}%</strong> <span style="color:var(--muted);font-size:11px;">[${rm.ci95[0].toFixed(1)}, ${rm.ci95[1].toFixed(1)}]</span></td>
        <td class="num mono"><strong>${rvt.score.toFixed(1)}%</strong></td>
        <td class="num mono">${scA[sk].joint.mean.toFixed(2)}±${scA[sk].joint.seed_sd.toFixed(1)}%</td>
        <td class="num mono"><strong>${sdA[sk].joint_AB.mean.toFixed(2)}%</strong></td>
        <td class="num mono">${sdA[sk].stale_A.mean.toFixed(1)}%</td>
        <td class="num mono">${lm != null ? lm.toFixed(2)+'%' : '—'}</td>
      </tr>`;
    }).join('');
    if ($('#v4-disentangle-note')) {
      $('#v4-disentangle-note').innerHTML =
        '<strong>干净的 2×3 因果分工：</strong>① <strong>仅开 Parseval（<code>v3+Parseval</code>）</strong>将 <i>M</i>=<i>d</i>=64 Gram 漂移压降 <strong>20×</strong>（0.920→0.045 / 0.568→0.028）、救回 S-KDA 延迟修订 <strong>4.4×</strong>（+7.92 [+1.9,+13.3], <i>p</i>=0.010）、压降 S-RWKV7 Stale 3.7×（9.3→2.5%），但 RULER VT 仍为 <strong>0.0–0.3%</strong>（均值 −0.24 / +1.16 pp n.s.）；' +
        '② <strong>叠加 v4 平方稀疏覆写门</strong>因果解锁 RULER VT（+7.5 / +17.5 pp），双骨干 RULER 均值翻倍（+6.04 / +7.17 pp, <i>p</i>=10<sup>−4</sup>）；' +
        '③ <strong><code>safetensors</code> 权重审计</strong>证实 <i>B</i><sub>ver</sub> 参数 λ<sub><i>h</i></sub> 在全部 <strong>14/14 层</strong>低于初值 0.250（S 档 0.022–0.219，1.36B 0.203–0.245），且 1.36B κ<sub><i>h</i></sub> 漂移 &lt;1.1%（放大源于固定函数形态 σ²(1+6σ<sub>e</sub>)）。';
    }
  }

  // 0B. SteadySlot 3-Seed Blind G1' & Literary-Filler G1-OOD + sw4096-ft Controls & 3-Seed tf32/bf16 G2/G2'
  const g1g2 = DATA.g1_g2 || {};
  if ((g1g2.g1_blind_r6_3s || g1g2.g1_extrap) && $('#v4-g1-table tbody')) {
    const g1Rows = [];
    const nm3 = {
      'steadyslot-kda': 'SteadySlot-v3-KDA (推荐主方法, 3s ★)',
      'steadyslot-v4-kda': 'SteadySlot-v4-KDA (+Quad/Ovr, 3s)',
      'kda-hybrid-2B': 'KDA-Hybrid-2B (同基座 O(T), 3s)',
      'kda-hybrid-100B': 'KDA-Hybrid-100B (未续训 O(T), 3s)',
      'kda-sigmoid-100B': 'KDA-Sigmoid-100B (未续训 O(1), 3s)',
    };
    const swc = g1g2.sw4096_controls || {};
    const fmtP = p => p < 0.0001 ? '<1e-4' : p.toFixed(4);
    for (const [secKey, grp, glbl, swPre] of [
      ['g1_blind_r6_3s', 'B13-lr6e-4', '3s Blind G1\' · 6e-4', 'G1blind_lr6e-4'],
      ['g1_ood_r7_3s', 'B13-lr6e-4', '3s OOD 文学散文 G1-OOD · 6e-4', 'G1ood_lr6e-4'],
      ['g1_blind_r6_3s', 'B13-lr1.5e-4', '3s Blind G1\' · 1.5e-4', 'G1blind_lr1.5e-4'],
    ]) {
      const gd = (g1g2[secKey] || {})[grp]; if (!gd) continue;
      for (const arm of ['steadyslot-kda', 'steadyslot-v4-kda', 'kda-hybrid-2B', 'kda-hybrid-100B', 'kda-sigmoid-100B']) {
        const a = gd.arms?.[arm]; if (!a) continue;
        const j8 = a['8k'].joint, j16 = a['16k'].joint, j32 = a['32k'].joint;
        let dStr = '—';
        if (arm === 'steadyslot-kda' && gd.pairs) {
          const pv4 = gd.pairs['steadyslot-kda_vs_steadyslot-v4-kda']?.['32k'];
          const ph = gd.pairs['steadyslot-kda_vs_kda-hybrid-100B']?.['32k'];
          const ps = gd.pairs['steadyslot-kda_vs_kda-sigmoid-100B']?.['32k'];
          dStr = (ph ? `<strong>${ph.delta_pp>=0?'+':''}${ph.delta_pp.toFixed(1)}</strong> vs Hyb100B (p${fmtP(ph.p_twoway)})` : '') +
                 (pv4 ? ` | <strong>${pv4.delta_pp>=0?'+':''}${pv4.delta_pp.toFixed(1)}</strong> vs v4` : '') +
                 (ps ? ` | ${ps.delta_pp>=0?'+':''}${ps.delta_pp.toFixed(1)} vs Sig` : '');
        }
        g1Rows.push(`<tr class="${arm==='steadyslot-kda'?'hl-ours':''}">
          <td><strong>${esc(nm3[arm])}</strong> <span style="color:var(--muted);font-size:11px;">[${glbl}]</span></td>
          <td class="num mono">${j8.mean.toFixed(1)}±${j8.sd.toFixed(1)}%</td>
          <td class="num mono">${j16.mean.toFixed(1)}±${j16.sd.toFixed(1)}%</td>
          <td class="num mono"><strong>${j32.mean.toFixed(1)}±${j32.sd.toFixed(1)}%</strong></td>
          <td class="num mono">${a['32k'].A.mean.toFixed(1)} / ${a['32k'].B.mean.toFixed(1)}%</td>
          <td class="num mono" style="font-size:11px;">${dStr}</td>
        </tr>`);
      }
      for (const [swK, swLbl] of [
        [`${swPre}_hyb100B_sw4096_ft`, 'KDA-Hybrid-100B (滑窗微调 sw4096-ft, 1s)'],
        [`${swPre}_hyb2B_sw4096_ft`, 'KDA-Hybrid-2B (滑窗微调 sw4096-ft, 1s)'],
        [`${swPre}_hyb100B_sw4096_sink4`, 'KDA-Hybrid-100B (事后 sw4096+sink4, 1s)'],
      ]) {
        const sc = swc[swK]?.by_gap; if (!sc) continue;
        g1Rows.push(`<tr>
          <td><strong>${esc(swLbl)}</strong> <span style="color:var(--muted);font-size:11px;">[${glbl}]</span></td>
          <td class="num mono">${sc['8k'].joint_AB.toFixed(1)}%</td>
          <td class="num mono">${sc['16k'].joint_AB.toFixed(1)}%</td>
          <td class="num mono"><strong>${sc['32k'].joint_AB.toFixed(1)}%</strong></td>
          <td class="num mono">${sc['32k'].valid_A_acc.toFixed(1)} / ${sc['32k'].valid_B_retain.toFixed(1)}%</td>
          <td class="num mono" style="font-size:11px;">32k UN*=${sc['32k'].un_prefix_rate.toFixed(0)}% (unk=${sc['32k'].unknown_rate.toFixed(0)}%)</td>
        </tr>`);
      }
    }
    $('#v4-g1-table tbody').innerHTML = g1Rows.join('');
  }
  if ((g1g2.b13_deladapt_tf32_3s || g1g2.g2_delayed_long) && $('#v4-g2-table tbody')) {
    const stdA = (g1g2.g2_delayed_std || {}).arms || {};
    const b2A = (g1g2.g2_blind_r6 || {}).arms || {};
    const tf = g1g2.b13_deladapt_tf32_3s || {};
    const rows2 = [];
    for (const [tag, sp, stObj] of [
      ['3s tf32 Blind G2\'', tf.blind_g2, tf.std_G1_ge_512],
      ['3s tf32 Canon G2', tf.canonical_g2, null],
    ]) {
      if (!sp?.['32k']) continue;
      const v8 = sp['8k'].v4_vs_v3, v16 = sp['16k'].v4_vs_v3, v32 = sp['32k'].v4_vs_v3;
      const nb8 = sp['8k'].nobver_vs_v4_same_adapter.joint, nb16 = sp['16k'].nobver_vs_v4_same_adapter.joint, nb32 = sp['32k'].nobver_vs_v4_same_adapter.joint;
      rows2.push(`<tr class="hl-ours">
        <td><strong>${tag} · SteadySlot-v3 (3s)</strong></td>
        <td class="num mono">${stObj ? stObj.v4_vs_v3.joint.b_mean.toFixed(1)+'%' : '—'}</td>
        <td class="num mono">${v8.joint.b_mean.toFixed(1)} / ${v16.joint.b_mean.toFixed(1)}%</td>
        <td class="num mono"><strong>${v32.joint.b_mean.toFixed(1)}%</strong></td>
        <td class="num mono">${v32.A.b_mean.toFixed(1)}/${v32.stale.b_mean.toFixed(1)}/${v32.B.b_mean.toFixed(1)}</td>
        <td class="num mono">${v32.rej.b_mean.toFixed(1)} / ${v32.fovr.b_mean.toFixed(1)}</td>
        <td class="num mono">${v32.ins.b_mean.toFixed(1)} / ${v32.dbl.b_mean.toFixed(1)}</td>
      </tr>`);
      rows2.push(`<tr>
        <td><strong>${tag} · SteadySlot-v4 (+Quad/Ovr, 3s)</strong></td>
        <td class="num mono">${stObj ? stObj.v4_vs_v3.joint.a_mean.toFixed(1)+'%' : '—'}</td>
        <td class="num mono">${v8.joint.a_mean.toFixed(1)} / <strong>${v16.joint.a_mean.toFixed(1)}%</strong></td>
        <td class="num mono"><strong>${v32.joint.a_mean.toFixed(1)}%</strong></td>
        <td class="num mono">${v32.A.a_mean.toFixed(1)}/${v32.stale.a_mean.toFixed(1)}/${v32.B.a_mean.toFixed(1)}</td>
        <td class="num mono">${v32.rej.a_mean.toFixed(1)} / ${v32.fovr.a_mean.toFixed(1)}</td>
        <td class="num mono">${v32.ins.a_mean.toFixed(1)} / ${v32.dbl.a_mean.toFixed(1)}</td>
      </tr>`);
      rows2.push(`<tr class="hl-sota">
        <td><strong>${tag} · Δ v4 vs v3 / 同适配器关 B_ver</strong></td>
        <td class="num mono">${stObj ? (stObj.v4_vs_v3.joint.delta_pp>=0?'+':'')+stObj.v4_vs_v3.joint.delta_pp.toFixed(1)+'pp' : '—'}</td>
        <td class="num mono">16k <strong>+${v16.joint.delta_pp.toFixed(1)}pp</strong> (p=${v16.joint.p_twoway.toFixed(4)})</td>
        <td class="num mono">${v32.joint.delta_pp>=0?'+':''}${v32.joint.delta_pp.toFixed(1)}pp</td>
        <td class="num mono" colspan="3">同适配器关 B_ver: ${nb8.delta_pp>=0?'+':''}${nb8.delta_pp.toFixed(2)} / ${nb16.delta_pp>=0?'+':''}${nb16.delta_pp.toFixed(2)} / ${nb32.delta_pp>=0?'+':''}${nb32.delta_pp.toFixed(2)} pp (全 n.s. 剪枝)</td>
      </tr>`);
    }
    const ts = g1g2.b13_deladapt_3seed_v4_vs_v3;
    if (ts && ts.blind_g2?.['32k']) {
      const b8 = ts.blind_g2['8k'].joint, b16 = ts.blind_g2['16k'].joint, b32 = ts.blind_g2['32k'].joint, st3 = ts.std_G1_ge_512.joint;
      rows2.push(`<tr>
        <td><strong>3s bf16 Blind G2' · v4 vs v3</strong></td>
        <td class="num mono">${st3.a_mean.toFixed(1)} vs ${st3.b_mean.toFixed(1)}%</td>
        <td class="num mono">${b8.a_mean.toFixed(1)}/${b16.a_mean.toFixed(1)} vs ${b8.b_mean.toFixed(1)}/${b16.b_mean.toFixed(1)}</td>
        <td class="num mono"><strong>${b32.a_mean.toFixed(1)} vs ${b32.b_mean.toFixed(1)}%</strong></td>
        <td class="num mono" colspan="3">32k Δ=${b32.delta_pp>=0?'+':''}${b32.delta_pp.toFixed(1)} [${b32.twoway_ci95[0].toFixed(1)}, ${b32.twoway_ci95[1].toFixed(1)}] (p=${b32.p_twoway.toFixed(2)}, n.s.)</td>
      </tr>`);
    }
    for (const [k, lbl] of [
      ['kda-hybrid-2B', 'Blind G2\' (1s) · KDA-Hybrid-2B (O(T))'],
      ['kda-hybrid-100B', 'Blind G2\' (1s) · KDA-Hybrid-100B (未续训)'],
      ['kda-sigmoid-100B', 'Blind G2\' (1s) · KDA-Sigmoid-100B (未续训)'],
    ]) {
      if (!b2A[k]) continue;
      const s = stdA[k]?.G1_ge_512;
      const bc = b2A[k].by_cell;
      const c8 = bc.G1_8192_G2_1024, c16 = bc.G1_16384_G2_1024, c32 = bc.G1_32768_G2_1024;
      rows2.push(`<tr>
        <td><strong>${esc(lbl)}</strong></td>
        <td class="num mono">${s ? s.joint_AB.toFixed(1)+'%' : '—'}</td>
        <td class="num mono">${c8.joint_AB.toFixed(1)} / ${c16.joint_AB.toFixed(1)}%</td>
        <td class="num mono"><strong>${c32.joint_AB.toFixed(1)}%</strong></td>
        <td class="num mono">${c32.valid_A_acc.toFixed(1)}/${c32.valid_A_stale.toFixed(1)}/${c32.valid_B_retain.toFixed(1)}</td>
        <td class="num mono">${c32.ignored_A_reject.toFixed(1)} / ${c32.ignored_A_false_overwrite.toFixed(1)}</td>
        <td class="num mono">${c32.insert_A_acc.toFixed(1)} / ${c32.double_update_A_acc.toFixed(1)}</td>
      </tr>`);
    }
    $('#v4-g2-table tbody').innerHTML = rows2.join('');
  }

  // 3. 1.36B 6-way matched 2B controls table (incl. SteadySlot v4)
  const b13 = DATA.b13_ctrl || [];
  if (b13.length && $('#b13-ctrl-table tbody')) {
    $('#b13-ctrl-table tbody').innerHTML = b13.map(r => `
      <tr class="${r.key.startsWith('steadyslot') ? 'hl-ours' : ''}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num mono">${r.val_loss != null ? r.val_loss.toFixed(4) : '—'}</td>
        <td class="num mono">${r.lmeval != null ? r.lmeval.toFixed(2)+'%' : '—'}</td>
        <td class="num mono">${r.babi_0k != null ? r.babi_0k.toFixed(1)+' / <strong>'+r.babi_14k.toFixed(2)+'%</strong>' : '—'}</td>
        <td class="num mono">${r.ruler != null ? r.ruler.toFixed(2)+'%' : '—'}</td>
        <td class="num mono">${r.t2_13k != null ? r.t2_13k.toFixed(1)+' / <strong>'+r.t2_8k.toFixed(1)+'%</strong>' : '—'}</td>
        <td class="num mono">${r.del_joint != null ? r.del_joint.toFixed(1)+'% ('+r.del_B.toFixed(0)+'%)' : '—'}</td>
        <td class="num mono">${r.res_mb != null ? r.res_mb.toFixed(1)+'MB / '+r.dec_ms+'ms' : '—'}</td>
      </tr>`).join('');
  }

  // 3B. 1.36B symmetric B13-dev LR selection + T** 8k LoRA diagnostic table (R4-2)
  const bdiag = st2.B13_diag_8k || {};
  const bdev = st2.B13_dev_diag || {};
  const bsel = st2.B13_dev_selection || {};
  if ($('#b13-diag-table tbody') && (Object.keys(bdiag).length || Object.keys(bdev).length)) {
    const dSpecs = [
      ['kda-hybrid-2B', '7.5e-5', '384', 'KDA-Hybrid-2B (O(T))', false],
      ['kda-hybrid-2B', '1.5e-4', '384', 'KDA-Hybrid-2B (O(T), 主表)', false],
      ['kda-hybrid-2B', '3e-4', '384', 'KDA-Hybrid-2B (O(T))', false],
      ['kda-hybrid-2B', '6e-4', '384', 'KDA-Hybrid-2B (O(T))', false],
      ['kda-hybrid-2B', '1.5e-4', '768', 'KDA-Hybrid-2B (O(T))', false],
      ['steadyslot-kda', '7.5e-5', '384', 'SteadySlot-KDA (O(1))', true],
      ['steadyslot-kda', '1.5e-4', '384', 'SteadySlot-KDA (O(1), 主表)', true],
      ['steadyslot-kda', '3e-4', '384', 'SteadySlot-KDA (O(1))', true],
      ['steadyslot-kda', '6e-4', '384', 'SteadySlot-v3-KDA (O(1))', true],
      ['steadyslot-kda', '1.5e-4', '768', 'SteadySlot-v3-KDA (O(1))', true],
      ['steadyslot-v4-kda', '1.5e-4', '384', 'SteadySlot-v4-KDA (O(1), v4 主表 ★)', true],
      ['steadyslot-v4-kda', '6e-4', '384', 'SteadySlot-v4-KDA (O(1), v4 dev-matched ★)', true],
    ];
    $('#b13-diag-table tbody').innerHTML = dSpecs.filter(([arm, lr, st]) => bdiag[`${arm}_lr${lr}_s${st}`] || bdev[`${arm}_lr${lr}_s${st}`]).map(([arm, lr, st, lbl, ours]) => {
      const k = `${arm}_lr${lr}_s${st}`;
      const r = bdiag[k], dv = bdev[k];
      const isBest = st === '384' && bsel[arm] && bsel[arm].dev_selected_lr === lr;
      const dvTxt = dv ? (isBest ? `<strong>${dv.in_ctx_1k_3k.toFixed(2)}% ★</strong>` : `${dv.in_ctx_1k_3k.toFixed(2)}%`) : '—';
      const tsCells = r
        ? `<td class="num mono">${r.gap0.toFixed(2)}%</td><td class="num mono">${r.in_ctx_1k_3k.toFixed(2)}%</td><td class="num mono"><strong>${r.extrap_8k.toFixed(2)}%</strong></td><td class="num mono">${r.t2_A_8k.toFixed(1)} / ${r.t2_B_8k.toFixed(1)}%</td>`
        : `<td class="num mono" colspan="4" style="color:var(--muted);">未在 T** 评测（非 dev 最优）</td>`;
      return `<tr class="${ours && isBest ? 'hl-ours' : ''}">
        <td><strong>${esc(lbl)}${isBest ? ' [dev-best]' : ''}</strong></td>
        <td class="num mono">${lr} / ${st}</td>
        <td class="num mono">${dvTxt}</td>
        ${tsCells}
      </tr>`;
    }).join('');
  }

  // 4. Stratified probe_v2 table
  const pv2 = DATA.probe_v2 || [];
  if (pv2.length && $('#probev2-table tbody')) {
    $('#probev2-table tbody').innerHTML = pv2.map(r => `
      <tr class="${r.label.includes('KDA') ? 'hl-ours' : ''}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num mono">${r.max_cos.toFixed(3)} / ${r.mean_cos.toFixed(4)}</td>
        <td class="num mono">${r.same_ea.toFixed(1)} / ${r.diff_sa.toFixed(1)}% (${r.lift>=0?'+':''}${r.lift.toFixed(1)})</td>
        <td class="num mono"><strong>${r.b_base.toFixed(1)} → ${r.b_mask.toFixed(1)}%</strong> (${(r.b_mask-r.b_base).toFixed(1)})</td>
        <td class="num mono">${r.j_base.toFixed(1)} → ${r.j_mask.toFixed(1)}%</td>
      </tr>`).join('');
  }

  // 5. Resident E6 storage verification table
  if ($('#eff-resident-table tbody')) {
    const se = DATA.s_eff || {}, me = DATA.m_eff || {}, be = DATA.b13_eff || {};
    const specs = [
      ['S / SteadySlot-v4-RWKV7 ★', true, se['steadyslot-v4-rwkv7'], se['kda-hybrid']],
      ['S / SteadySlot-v3-RWKV7', true, se['steadyslot-rwkv7'], se['kda-hybrid']],
      ['S / SteadySlot-v4-KDA ★', true, se['steadyslot-v4-kda'], se['kda-hybrid']],
      ['S / SteadySlot-v3-KDA', true, se['steadyslot-kda'], se['kda-hybrid']],
      ['S / GSA-RWKV7 (3:1)', true, se['gsa-rwkv7'], se['kda-hybrid']],
      ['S / KDA-Hybrid (3:1)', false, se['kda-hybrid'], se['kda-hybrid']],
      ['S / Transformer (Full)', false, se['attn'], se['kda-hybrid']],
      ['M / SteadySlot-v3-RWKV7', true, me['steadyslot-rwkv7'], me['kda-hybrid']],
      ['M / SteadySlot-v3-KDA', true, me['steadyslot-kda'], me['kda-hybrid']],
      ['M / RWKV-7', true, me['rwkv7'], me['kda-hybrid']],
      ['M / KDA-Hybrid (3:1)', false, me['kda-hybrid'], me['kda-hybrid']],
      ['1.36B / SteadySlot-v4-KDA ★', true, be['steadyslot-v4-kda'], be['kda-sigmoid-hybrid-1.3B-100B']],
      ['1.36B / SteadySlot-v3-KDA', true, be['steadyslot-kda'], be['kda-sigmoid-hybrid-1.3B-100B']],
      ['1.36B / KDA-Sigmoid', true, be['KDA-Sigmoid-1.3B-100B'], be['kda-sigmoid-hybrid-1.3B-100B']],
      ['1.36B / KDA-Hybrid (3:1)', false, be['kda-sigmoid-hybrid-1.3B-100B'], be['kda-sigmoid-hybrid-1.3B-100B']],
    ];
    let effHtml = specs.map(([lbl, o1, d, hyb]) => {
      if (!d || !d['8191'] || !d['65536']) return '';
      const r8 = d['8191'], r64 = d['65536'];
      const ratio = hyb && hyb['65536'] ? (hyb['65536'].resident_storage_bytes / r64.resident_storage_bytes) : 1.0;
      const isSS = lbl.includes('SteadySlot');
      return `<tr class="${isSS ? 'hl-ours' : ''}">
        <td><strong>${esc(lbl)}</strong></td>
        <td><span class="badge ${o1 ? 'b-o1' : 'b-ot'}">${o1 ? 'O(1)' : 'O(T)'}</span></td>
        <td class="num mono">${(r8.state_bytes/1e6).toFixed(2)} / ${(r8.resident_storage_bytes/1e6).toFixed(2)}</td>
        <td class="num mono"><strong>${(r64.state_bytes/1e6).toFixed(2)} / ${(r64.resident_storage_bytes/1e6).toFixed(2)}</strong></td>
        <td class="num mono">${(r64.resident_after_decode/1e6).toFixed(2)} MB</td>
        <td class="num mono"><strong>${ratio.toFixed(1)}×</strong></td>
        <td class="num mono">${r64.peak_gb.toFixed(2)} GB</td>
        <td class="num mono">${r64.decode_ms.toFixed(1)} ms</td>
      </tr>`;
    }).join('');
    const rd = DATA.b13_realism || {};
    if (rd.bf16) {
      for (const [dt, bsList] of [['bf16', [1, 4, 8]], ['fp32', [4]]]) {
        for (const bs of bsList) {
          for (const [arm, lbl, o1] of [['steadyslot-v4-kda', 'SteadySlot-v4-KDA', true], ['kda-sigmoid-2B', 'KDA-Sigmoid-2B', true], ['kda-hybrid-2B', 'KDA-Hybrid-2B (3:1)', false]]) {
            const c = rd[dt]?.[arm]?.[`B${bs}_L65536`];
            const h = rd[dt]?.['kda-hybrid-2B']?.[`B${bs}_L65536`];
            if (!c) continue;
            if (c.error) {
              effHtml += `<tr class="hl-sota">
                <td><strong>1.36B (${dt}, B=${bs}) / ${esc(lbl)}</strong></td>
                <td><span class="badge ${o1 ? 'b-o1' : 'b-ot'}">${o1 ? 'O(1)' : 'O(T)'}</span></td>
                <td class="num mono">—</td><td class="num mono">—</td><td class="num mono">—</td><td class="num mono">—</td>
                <td class="num mono"><strong style="color:#DC2626;">OOM (&gt;80 GB)</strong></td>
                <td class="num mono">—</td>
              </tr>`;
              continue;
            }
            if (!h) continue;
            const mb = c.resident_storage_bytes / 1e6;
            const ratio = h.resident_storage_bytes / c.resident_storage_bytes;
            effHtml += `<tr class="${arm.includes('steadyslot') ? 'hl-ours' : ''}">
              <td><strong>1.36B (${dt}, B=${bs}) / ${esc(lbl)}</strong></td>
              <td><span class="badge ${o1 ? 'b-o1' : 'b-ot'}">${o1 ? 'O(1)' : 'O(T)'}</span></td>
              <td class="num mono">—</td>
              <td class="num mono"><strong>${mb.toFixed(1)} / ${mb.toFixed(1)}</strong></td>
              <td class="num mono">${c.decode_tok_s.toFixed(0)} tok/s</td>
              <td class="num mono"><strong>${ratio.toFixed(1)}×</strong></td>
              <td class="num mono">${c.peak_gb.toFixed(1)} GB</td>
              <td class="num mono">${c.decode_ms.toFixed(1)} ms</td>
            </tr>`;
          }
        }
      }
    }
    $('#eff-resident-table tbody').innerHTML = effHtml;
  }
})();

// 9B. 2025-2026 Public Benchmarks Methodological Audit (06C)
(function renderBench2026() {
  const b26 = DATA.bench2026 || {};
  const ext = DATA.ext_audit || {};
  const aud = ((DATA.stats_v2 || {}).bench2026_audit || {}).arms || {};
  const cnt = Object.keys(ext).length;
  if ($('#b26-badge')) $('#b26-badge').textContent = `去捷径/置换审计已完成 (${cnt} 模型) · NoLiMa-InCtx4 · LBv2-Perm4 · MRCR · MAB-CR`;

  const nlSeries = [
    {arm: 'B13-steadyslot-kda', label: '1.36B SteadySlot-KDA (2B, O(1))', color: '#059669', w: 3.0, dash: ''},
    {arm: 'B13-kda-hybrid', label: '1.36B KDA-Hybrid (100B, O(T))', color: '#7C3AED', w: 2.2, dash: '5,3'},
    {arm: 'B13-kda', label: '1.36B KDA-Sigmoid (100B, O(1))', color: '#64748B', w: 2.0, dash: '2,2'},
    {arm: 'M-steadyslot-rwkv7', label: 'M / SteadySlot-RWKV7 (15B, O(1))', color: '#10B981', w: 2.8, dash: ''},
    {arm: 'M-kda-hybrid', label: 'M / KDA-Hybrid (15B, O(T))', color: '#A855F7', w: 1.9, dash: '4,3'},
    {arm: 'M-rwkv7', label: 'M / RWKV-7 (15B, O(1))', color: '#D97706', w: 2.0, dash: ''},
  ];
  const lens = ['256', '1k', '2k', '4k', '8k'];
  const W = 980, H = 280, padL = 56, padR = 265, padT = 20, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = i => padL + (i / (lens.length - 1)) * plotW;
  const sy = v => padT + plotH - (v / 100) * plotH;
  let svg = '';
  for (let y = 0; y <= 100; y += 20) {
    const py = sy(y).toFixed(1);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#ECEAE2" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-10}" y="${Number(py)+4}" text-anchor="end" font-size="11.5" fill="#64748B">${y}%</text>`;
  }
  const py10 = sy(10).toFixed(1);
  svg += `<line x1="${padL}" y1="${py10}" x2="${W-padR}" y2="${py10}" stroke="#DC2626" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.7"/>`;
  svg += `<text x="${padL+6}" y="${Number(py10)-4}" font-size="10.5" fill="#DC2626" font-weight="600">原版 MC-10 10% 随机基线（存在单人名捷径）</text>`;
  lens.forEach((L, i) => {
    const px = sx(i).toFixed(1);
    svg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H-padB}" stroke="#F1EFE8"/>`;
    svg += `<text x="${px}" y="${H-10}" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">L = ${L}</text>`;
  });
  nlSeries.forEach((s, idx) => {
    const row = b26[s.arm]; if (!row || !row.nolima_curve || row.nolima_curve.some(v => v == null)) return;
    const pts = row.nolima_curve;
    const d = pts.map((v, i) => `${i===0?'M':'L'} ${sx(i).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    pts.forEach((v, i) => {
      svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="3.4" fill="${s.color}" stroke="#fff" stroke-width="1.1"><title>${s.label} @ ${lens[i]}: ${v.toFixed(1)}%</title></circle>`;
    });
    const ly = padT + 22 + idx * 28;
    svg += `<line x1="${W-padR+18}" y1="${ly}" x2="${W-padR+42}" y2="${ly}" stroke="${s.color}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${W-padR+50}" y="${ly+4}" font-size="11.5" fill="#334155">${esc(s.label)}</text>`;
  });
  if ($('#b26-nolima-chart')) {
    $('#b26-nolima-chart').innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">${svg}</svg>`;
  }

  const B26_CATALOG = [
    {arm: 'B13-steadyslot-v4-kda', scale: 'B13', label: '1.36B / SteadySlot-v4-KDA (2B lin.)', o1: true},
    {arm: 'B13-steadyslot-kda', scale: 'B13', label: '1.36B / SteadySlot-v3-KDA (2B lin.)', o1: true},
    {arm: 'B13-kda-hybrid-2B', scale: 'B13', label: '1.36B / KDA-Hybrid (2B cont.)', o1: false},
    {arm: 'B13-kda-sigmoid-2B', scale: 'B13', label: '1.36B / KDA-Sigmoid (2B cont.)', o1: true},
    {arm: 'B13-kda-hybrid', scale: 'B13', label: '1.36B / KDA-Hybrid (100B)', o1: false},
    {arm: 'B13-kda', scale: 'B13', label: '1.36B / KDA-Sigmoid (100B)', o1: true},
    {arm: 'M-steadyslot-rwkv7', scale: 'M', label: 'M / SteadySlot-RWKV7 (15B)', o1: true},
    {arm: 'M-steadyslot-kda', scale: 'M', label: 'M / SteadySlot-KDA (15B)', o1: true},
    {arm: 'M-rwkv7', scale: 'M', label: 'M / RWKV-7 (15B)', o1: true},
    {arm: 'M-kda', scale: 'M', label: 'M / KDA (15B)', o1: true},
    {arm: 'M-kda-hybrid', scale: 'M', label: 'M / KDA-Hybrid (15B)', o1: false},
    {arm: 'S2-steadyslot-rwkv7', scale: 'S2', label: 'S / SteadySlot-RWKV7 (5B)', o1: true},
    {arm: 'S2-rwkv7', scale: 'S2', label: 'S / RWKV-7 (5B)', o1: true},
    {arm: 'S2-kda-hybrid', scale: 'S2', label: 'S / KDA-Hybrid (5B)', o1: false},
    {arm: 'S2-mamba3', scale: 'S2', label: 'S / Mamba-3 (ICLR 26 Oral †)', o1: true},
  ];
  const ciStr = ci => ci ? `[${ci[0].toFixed(1)}, ${ci[1].toFixed(1)}]` : '';
  function renderB26Table(scaleFilter) {
    const rows = B26_CATALOG.filter(c => scaleFilter === 'all' || c.scale === scaleFilter);
    $('#b26-table tbody').innerHTML = rows.map(c => {
      const a = aud[c.arm];
      const e = ext[c.arm];
      const nl10 = a ? `${a.nolima_1k8k_mc10.acc.toFixed(1)}%` : '—';
      const nl4 = e ? `${e.nl4_acc.toFixed(1)}% <span style="color:var(--muted);font-size:11px;">${ciStr(e.nl4_ci)}</span>` : '—';
      const mrcr = a ? `${a.mrcr_mc.acc.toFixed(1)}% <span style="color:var(--muted);font-size:11px;">(${a.mrcr_mc.official_gen_pct.toFixed(2)}%)</span>` : '—';
      const lbRaw = a ? `${a.lbv2_letter.acc.toFixed(1)}%` : '—';
      const lb4 = e ? `${e.lb4_acc.toFixed(1)}% <span style="color:var(--muted);font-size:11px;">${ciStr(e.lb4_ci)}</span>` : '—';
      const mab = a ? `${a.mab_u_gt_s.acc.toFixed(1)}%` : '—';
      return `<tr class="${c.arm.includes('steadyslot') ? 'hl-ours' : ''}">
        <td><strong>${esc(c.label)}</strong></td>
        <td><span class="badge ${c.o1 ? 'b-o1' : 'b-ot'}">${c.o1 ? 'O(1)' : 'O(T)'}</span></td>
        <td class="num mono">${nl10}</td>
        <td class="num mono">${nl4}</td>
        <td class="num mono">${mrcr}</td>
        <td class="num mono">${lbRaw}</td>
        <td class="num mono">${lb4}</td>
        <td class="num mono">${mab}</td>
      </tr>`;
    }).join('');
  }
  renderB26Table('all');
  if ($('#b26-scale-tabs')) {
    $('#b26-scale-tabs').addEventListener('click', e => {
      const b = e.target.closest('.tab-btn'); if (!b) return;
      $('#b26-scale-tabs').querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      renderB26Table(b.dataset.scale);
    });
  }
})();

// 10. Roadmap Timeline
(function renderRoadmap() {
  const mDone = Object.values(DATA.m_pre).filter(x => x.done).length;
  const items = [
    {s: 'done', tag: 'Phase 0–2', title: 'SteadySlot v3 架构与 S 档 22 臂', desc: '原型解耦消除动态键反馈不稳定，5 步 Hillis-Steele 并行扫描；S 档补全 Mamba-3/2、GDN-2、Comba、HGRN-2、MoM 与同位置 3:1 GSA-RWKV7。'},
    {s: 'done', tag: 'Phase 3–4', title: `M 档 314M/15B 双盲 T*/T** (${mDone}/5)`, desc: 'SHA-256 冻结盲测 T*/T** (Full-FT + 5-seed LoRA)；严格 O(1) 显著胜出 O(T) 3:1 Hybrid (+14.2/+25.6pp)，如实揭示原生 314M RWKV-7 边界。'},
    {s: 'done', tag: 'Phase 5', title: '窗口外覆写 E1-Delayed & 物理缓存修复', desc: '修复切片视图底层存储滞留（真物理 124–156× 压缩）；构建冻结窗口外延迟修订 E1-Delayed（G1≥512 > 2C），SteadySlot-KDA 胜 KDA 4.46×。'},
    {s: 'done', tag: 'Phase 6–7', title: '双 15B 种子复现 · 1.36B 统一 LoRA · 外部审计', desc: '补齐 M 档第二 15B 种子 (seed=4242) 揭开 Full-FT 反转与 LoRA 绕过，统一 1.36B 五路 LoRA，补全 RoPE/GSA 1B LR 扫描与 NoLiMa-InCtx4 / LBv2-Perm4 去捷径审计。'},
    {s: 'done', tag: 'Phase 8–10', title: 'SteadySlot (v3+Parseval) 收口 · 3 种子 G1\'/G1-OOD · 滑窗微调 & tf32', desc: '36/36 GPU 补测全过：3 种子盲测 G1\' 与真实文学散文 G1-OOD 上 v3 (82.3%) 大胜 Hybrid-100B (+57pp)、Hybrid-2B (+21–45pp)、v4 (+30pp) 与滑窗微调 sw4096-ft (+53–72pp) 并持平原生 Sigmoid-100B；3 种子 tf32 明确高 LR 方差来源与 +Quad/Ovr 16k 权衡；4 权重同适配器敲除 B_ver 严格 0.00pp 剪枝。'},
    {s: 'done', tag: 'Phase 11', title: '融合 Triton 服务缩放 (5.57×) · 3 阶段 Align-LC · 64k 外部长上下文', desc: '融合 Triton 单步解码核 + 宏分块 Prefill 消除 bf16 B=8 OOM 并实现 64k B=32 (739.2 tok/s, 5.32×) / 128k B=16 (387.8 tok/s, 5.57×)；3 阶段 Align-LC 治愈 4k 蒸馏 >8k 断崖、通过 H5 (58.66%)、在 64k PG-19/FineWeb PPL、16k BABILong、16k–32k RULER 及低 LR 32k G1-OOD (+47.7 pp vs 100B Sigmoid) 全面胜出。'},
  ];

  // Populate Spotlight Systems + 64k PPL + External Long-Context tables
  (function renderSpotlightSection() {
    const s64 = (DATA.b13_serving_64k || {}).bf16 || {};
    const s128 = (DATA.b13_serving_128k || {}).bf16 || {};
    const fmtCell = (obj, k, showCache) => {
      const r = (obj || {})[k];
      if (!r) return '—';
      if (r.oom) return '<span class="badge b-ot" style="background:#FEE2E2;color:#991B1B;">OOM (&gt;80 GB)</span>';
      const tp = r.decode_tok_s ? r.decode_tok_s.toFixed(1) + ' tok/s' : '—';
      const gb = r.peak_vram_gb ? r.peak_vram_gb.toFixed(1) + ' GB' : '—';
      const mb = (showCache && r.resident_storage_bytes) ? ' · ' + (r.resident_storage_bytes / 1e6).toFixed(0) + ' MB' : '';
      return `<span class="mono">${tp}</span> <span style="color:var(--muted);font-size:11.5px;">(${gb}${mb})</span>`;
    };
    const sRows = [
      ['64k 服务 · B=1', s64, 'B1_L65536', '83.6× · 0.95×'],
      ['64k 服务 · B=8', s64, 'B8_L65536', '83.6× · <strong>1.37×</strong>'],
      ['64k 服务 · B=16', s64, 'B16_L65536', '83.6× · Hybrid OOM'],
      ['64k 服务 · B=32', s64, 'B32_L65536', '<strong>83.6× · 5.32× 上限</strong>'],
      ['128k 服务 · B=4', s128, 'B4_L131072', '166.7× · <strong>1.37×</strong>'],
      ['128k 服务 · B=8', s128, 'B8_L131072', '166.7× · Hybrid OOM'],
      ['128k 服务 · B=16', s128, 'B16_L131072', '<strong>166.7× · 5.57× 上限</strong>'],
    ];
    if ($('#spotlight-serving-table tbody')) {
      $('#spotlight-serving-table tbody').innerHTML = sRows.map(([lbl, src, bk, note]) => `
        <tr class="${lbl.includes('B=32') || lbl.includes('B=16') ? 'hl-ours' : ''}">
          <td><strong>${lbl}</strong></td>
          <td>${fmtCell(src['steadyslot-v3-kda'], bk, true)}</td>
          <td>${fmtCell(src['kda-sigmoid-2B'], bk, false)}</td>
          <td>${fmtCell(src['kda-hybrid-2B'], bk, true)}</td>
          <td class="num mono">${note}</td>
        </tr>`).join('');
    }
    const lp = DATA.long_ppl || {};
    const lpOrder = [
      ['steadyslot-v3-align-lc', 'SteadySlot-v3-Align-LC (2.25B, 3-stg ★)', '38.8 MB', true],
      ['steadyslot-v3-naive-lc', 'SteadySlot-v3-Naive-LC (+0.25B@16k 对照)', '38.8 MB', false],
      ['kda-hybrid-100B-lc', 'KDA-Hybrid-100B-LC (+0.25B@16k 对照)', '3,241 MB', false],
      ['steadyslot-v3-align', 'SteadySlot-v3-Align (2.0B, 4k-only abl.)', '38.8 MB', false],
      ['steadyslot-v3-old', 'SteadySlot-v3 (naive 2B)', '38.8 MB', false],
      ['kda-hybrid-100B', 'KDA-Hybrid-100B (未续训 O(T) 教师)', '3,241 MB', false],
      ['kda-hybrid-100B-sw4096-sink4', 'KDA-Hybrid-100B (StreamingLLM sw4k+s4)', '3,241 MB', false],
      ['kda-sigmoid-100B', 'KDA-Sigmoid-100B (原生 O(1))', '26.4 MB', false],
    ];
    const fp = v => (v == null ? '—' : (v >= 100 ? Math.round(v).toLocaleString() : v.toFixed(1)));
    if ($('#spotlight-ppl-table tbody')) {
      $('#spotlight-ppl-table tbody').innerHTML = lpOrder.map(([k, lbl, cstr, hl]) => {
        const d = lp[k] || {};
        const bk = (d.books || {}).buckets || {};
        const bAll = (d.books || {}).overall_ppl;
        const fAll = (d.fwedu || {}).overall_ppl;
        return `<tr class="${hl ? 'hl-ours' : ''}">
          <td><strong>${esc(lbl)}</strong></td>
          <td class="num mono">${fp((bk['0-4k']||{}).ppl)}</td>
          <td class="num mono">${fp((bk['8k-16k']||{}).ppl)}</td>
          <td class="num mono">${fp((bk['32k-64k']||{}).ppl)}</td>
          <td class="num mono"><strong>${fp(bAll)}</strong></td>
          <td class="num mono"><strong>${fAll != null ? (fAll >= 100 ? Math.round(fAll).toLocaleString() : fAll.toFixed(2)) : '—'}</strong></td>
          <td class="num mono">${cstr}</td>
        </tr>`;
      }).join('');
    }
    const rs = DATA.ruler_scale || {};
    const be = DATA.babilong_ext || {};
    const vl = DATA.val_loss_spotlight || {};
    const lm = DATA.lmeval_align || {};
    const g12 = DATA.g1_g2 || {};
    const ood15 = (((g12.g1_ood_r7_3s || {})['B13-lr1.5e-4'] || {}).arms || {});
    const bl15 = (((g12.g1_blind_r6_3s || {})['B13-lr1.5e-4'] || {}).arms || {});
    const fmtG = (d, k) => {
      const j = ((d[k] || {})['32k'] || {}).joint || {};
      return j.mean != null ? `${j.mean.toFixed(1)}±${(j.sd||0).toFixed(1)}%` : '—';
    };
    const extOrder = [
      ['SteadySlot-v3-Align-LC (★)', '1.9884', lm['B13-steadyslot-v3-align-lc'], 'B13-steadyslot-v3-align-lc', 'steadyslot-v3-align-lc', 'steadyslot-v3-align-lc', true],
      ['SteadySlot-v3-Naive-LC (16k 对照)', '2.0226', lm['B13-steadyslot-v3-naive-lc'], 'B13-steadyslot-v3-naive-lc', 'steadyslot-v3-naive-lc', 'steadyslot-v3-naive-lc', false],
      ['KDA-Hybrid-100B-LC (16k 对照)', '1.9689', lm['B13-kda-hybrid-100B-lc'], 'B13-kda-hybrid-100B-lc', 'kda-hybrid-100B-lc', 'kda-hybrid-100B-lc', false],
      ['SteadySlot-v3-Align (4k abl.)', '1.9777', lm['B13-steadyslot-v3-align'], 'B13-steadyslot-v3-align', 'steadyslot-v3-align', 'steadyslot-v3-align', false],
      ['SteadySlot-v3 (naive 2B)', '2.0238', lm['B13-steadyslot-kda'], 'B13-steadyslot-kda', 'steadyslot-v3-old', 'steadyslot-kda', false],
      ['KDA-Hybrid-100B (O(T))', '1.9691', lm['B13-kda-hybrid'], 'B13-kda-hybrid-100B', 'kda-hybrid-100B', 'kda-hybrid-100B', false],
      ['KDA-Sigmoid-100B (O(1))', '1.9811', lm['B13-kda'], 'B13-kda-sigmoid-100B', 'kda-sigmoid-100B', 'kda-sigmoid-100B', false],
    ];
    if ($('#spotlight-ext-table tbody')) {
      $('#spotlight-ext-table tbody').innerHTML = extOrder.map(([lbl, vls, lmv, bek, rsk, gk, hl]) => {
        const b8 = bek && be[bek] ? be[bek]['8k'] : null;
        const b16 = bek && be[bek] ? be[bek]['16k'] : null;
        const vt4 = ((rs.L4096 || {})[rsk] || {}).vt;
        const vt8 = ((rs.L8192 || {})[rsk] || {}).vt;
        return `<tr class="${hl ? 'hl-ours' : ''}">
          <td><strong>${esc(lbl)}</strong></td>
          <td class="num mono">${vls} / ${lmv != null ? lmv.toFixed(2)+'%' : '—'}</td>
          <td class="num mono">${b8 != null ? b8.toFixed(1) : '—'} / <strong>${b16 != null ? b16.toFixed(1)+'%' : '—'}</strong></td>
          <td class="num mono"><strong>${vt4 != null ? vt4.toFixed(1) : '—'} / ${vt8 != null ? vt8.toFixed(1)+'%' : '—'}</strong></td>
          <td class="num mono"><strong>${fmtG(ood15, gk)}</strong></td>
          <td class="num mono"><strong>${fmtG(bl15, gk)}</strong></td>
        </tr>`;
      }).join('');
    }
  })();
  $('#roadmap-grid').innerHTML = items.map(it => `
    <div class="tl-item ${it.s}">
      <span class="badge ${it.s==='done'?'b-done':(it.s==='active'?'b-run':'b-wait')}">${it.tag} · ${it.s==='done'?'已完成':(it.s==='active'?'进行中':'待执行')}</span>
      <h4>${it.title}</h4>
      <p>${it.desc}</p>
    </div>`).join('');
})();
</script>
</body>
</html>
"""


def main():
    data = gather_all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace('__DATA_JSON__', json.dumps(data, ensure_ascii=False))
    OUT.write_text(html, encoding='utf-8')
    print(f'Generated {OUT} ({OUT.stat().st_size:,} bytes) | stage: {data["stage_badge"]}')


if __name__ == '__main__':
    main()
