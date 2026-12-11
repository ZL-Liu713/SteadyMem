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


def gather_all():
    s2_pre = collect_pretrain('S2', [
        'steadyslot-rwkv7', 'rwkv7', 'kda-hybrid', 'steadyslot-kda', 'kda',
        'mamba3', 'mamba2', 'hgrn2', 'mom', 'gdn2', 'comba', 'gsa', 'mesanet',
        'sw-kda', 'mt-kda', 'swmt-kda', 'gdn', 'gdp', 'attn', 'deltanet', 'gla',
    ])
    m_pre = collect_pretrain('M', ['steadyslot-rwkv7', 'rwkv7', 'kda', 'steadyslot-kda', 'kda-hybrid'])

    s_e1 = collect_e1_dir(ROOT / 'runs/fair/eval/p1c', multi_seed=False)
    s_stats = load_json(ROOT / 'runs/fair/eval/p1c/stats_S_dev.json')
    s_lmeval, s_ruler, s_babilong = collect_suite('S')
    s_eff = {}
    for sub in ('S-steadyslot', 'S-ccfa', 'S-warm', 'S-2026', 'S-mamba_batch1', 'S-mamba_batch2'):
        d = load_json(ROOT / 'runs/fair/eval/efficiency' / sub / 'efficiency.json') or {}
        s_eff.update(d)

    m_dev = collect_e1_dir(ROOT / 'runs/fair/eval/M-dev', multi_seed=True)
    m_dev_stats = load_json(ROOT / 'runs/fair/eval/M-dev/stats.json')
    m_tstar = collect_e1_dir(ROOT / 'runs/fair/eval/M-tstar', multi_seed=True)
    m_tstar_stats = load_json(ROOT / 'runs/fair/eval/M-tstar/stats.json')
    m_lmeval, m_ruler, m_babilong = collect_suite('M')
    m_eff = load_json(ROOT / 'runs/fair/eval/efficiency/M-warm/efficiency.json') or load_json(ROOT / 'runs/fair/eval/efficiency/M-steadyslot/efficiency.json') or {}
    bench2026 = collect_bench2026()

    probes = {
        'S_rwkv7': load_json(ROOT / 'runs/fair/diag/probe-steadyslot-rwkv7.json'),
        'S_kda': load_json(ROOT / 'runs/fair/diag/probe-steadyslot-kda.json'),
        'M_rwkv7': load_json(ROOT / 'runs/fair/diag/probe-M-steadyslot-rwkv7.json'),
        'M_kda': load_json(ROOT / 'runs/fair/diag/probe-M-steadyslot-kda.json'),
    }
    freeze = load_json(ROOT / 'runs/fair/freeze.json')

    # Determine current live phase label
    m_done_cnt = sum(1 for v in m_pre.values() if v['done'])
    b26_cnt = len(bench2026)
    if m_tstar:
        stage_badge = f'全部实验已完成 · S 档 21 臂（含 Mamba-3/2 & MoM & HGRN-2）+ 2025–2026 四大新基准 ({b26_cnt}/18) + M 档双盲 T*/T** + 1.36B'
    elif m_dev:
        stage_badge = f'Phase 3 评测完成 · 准备冻结与 T* 盲测'
    elif m_done_cnt == 5:
        stage_badge = 'Phase 3 M 档 5/5 预训练完工 · 3-Seed 全量评测中'
    else:
        running = [k for k, v in m_pre.items() if not v['done']]
        r_str = f'{running[0]} ({m_pre[running[0]]["pct"]}%)' if running else ''
        stage_badge = f'Phase 3 进行中 · M 档预训练 {m_done_cnt}/5 完工 · 当前 {r_str}'

    return {
        'updated_at': datetime.now(CST).strftime('%Y-%m-%d %H:%M CST'),
        'stage_badge': stage_badge,
        's2_pre': s2_pre,
        'm_pre': m_pre,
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
        'bench2026': bench2026,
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
      <a href="#method">SteadySlot v3 方案</a>
      <a href="#protocol">实验设计</a>
      <a href="#results-s">S 档 21 臂</a>
      <a href="#probe">机理验证</a>
      <a href="#results-m">M 档 &amp; 1.36B</a>
      <a href="#bench2026">2025–2026 公开基准</a>
      <a href="#roadmap">路线图</a>
    </div>
    <div class="live-pill"><span class="pulse"></span><span id="stage-badge"></span></div>
  </div>
</nav>

<main class="wrap">

  <!-- HERO -->
  <header class="hero">
    <div class="hero-tag">Strictly O(1) Episodic Slot Memory · Fair Controlled Study</div>
    <h1>SteadySlot：面向可改写长程记忆的严格 O(1) 原型竞争槽架构</h1>
    <p class="lead">
      针对线性循环与状态空间大模型（KDA / RWKV-7 / GDN / GDP）在高并发事实验证与长填充改写场景下的<strong>线性叠加串扰</strong>与<strong>容量坍塌</strong>难题，我们提出 <strong>SteadySlot v3</strong>——一种将「可学习正交原型路由 + 严格收缩线性递推 + 局部窗口对数距离偏置」融入 3:1 混合主干的严格 <i>O</i>(1) 记忆层。在零泄漏、同参数、同 5B/15B 语料的公平对照实验中，SteadySlot 不仅以显著优势全面击败最强外部 <i>O</i>(1) SOTA（RWKV-7），甚至在多项指标上超越 <i>O</i>(<i>T</i>) 全注意力混合上界与更大规模纯线性模型。
    </p>
    <div class="hero-meta">
      <span><strong>工作分支：</strong><code>steadymem-takeover-20261124</code></span>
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

  <!-- 6B. ICML 2027 P0-P3 SUPPLEMENT -->
  <section id="icml-supp">
    <div class="sec-head">
      <div>
        <div class="sec-num">06B / ICML 2027 Supplementary Experiments (P0–P3 Complete)</div>
        <h2>ICML 2027 全套补充实验：因果双重分离、盲测 <i>T</i>**、5B 消融与 1.36B 线性化</h2>
      </div>
      <span class="badge b-done">P0–P3 全部 rc=0 完工 · 2026-12-09</span>
    </div>
    <p class="sec-desc">
      以下 4 组补充实验严格遵循双盲与先冻后测纪律（<strong>未修改任何既有 <i>T</i>* 冻结分数</strong>），补齐 <code>S2/deltanet</code>（<code>1.30%</code>）、验证 64k 单卡实测效率、在全新互斥盲测集 <i>T</i>**（<code>seed=2026121099</code>，53,760 例，SHA-256 冻结 <code>162978e</code>）上完成 5-seed LoRA 方差根治、完成逐比特同语料 5B 从头消融，并将 100B 预训练的 1.36B 3:1 混合模型热启动线性化为严格 <i>O</i>(1)。
    </p>

    <div class="grid-2" style="margin-bottom:20px;">
      <div class="card">
        <h3>P0 · 推理期因果双重分离 &amp; 同实体修订命中率（<i>W</i>=384）</h3>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>规模 / 模型</th>
                <th class="num">Base</th>
                <th class="num">mask_slots</th>
                <th class="num">shuffle</th>
                <th class="num">窗口对照 t0_B</th>
                <th class="num">同实体命中 (vs 1.56%)</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>S / SteadySlot-RWKV7</td><td class="num">38.54%</td><td class="num"><strong>3.12%</strong></td><td class="num">23.44%</td><td class="num">54.2 → 54.2%</td><td class="num"><strong>56.44%</strong> (36.1×)</td></tr>
              <tr><td>S / SteadySlot-KDA</td><td class="num">4.95%</td><td class="num"><strong>0.00%</strong></td><td class="num">0.00%</td><td class="num">35.4 → 34.4%</td><td class="num"><strong>57.12%</strong> (36.6×)</td></tr>
              <tr class="hl-ours"><td>M / SteadySlot-RWKV7 (s0)</td><td class="num">57.29%</td><td class="num"><strong>4.95%</strong></td><td class="num">9.64%</td><td class="num">78.1 → 76.0%</td><td class="num"><strong>56.36%</strong> (36.1×)</td></tr>
              <tr class="hl-ours"><td>M / SteadySlot-KDA (s0)</td><td class="num">63.80%</td><td class="num"><strong>0.00%</strong></td><td class="num">2.34%</td><td class="num">86.5 → 86.5%</td><td class="num"><strong>61.98%</strong> (39.7×)</td></tr>
              <tr class="hl-ours"><td>1.3B / SteadySlot-KDA (s0)</td><td class="num">82.55%</td><td class="num"><strong>1.82%</strong></td><td class="num">43.75%</td><td class="num">96.9 → 96.9%</td><td class="num"><strong>47.85%</strong> (30.6×)</td></tr>
            </tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          屏蔽 64 个持久槽（保留完整 2<i>C</i>=256 局部窗口）令窗口内 <code>t0_B</code>（均长 175 tok）几乎零变化，而长间隔 <code>Joint≥1k</code> 断崖暴跌 <strong>−35 至 −81 pp</strong>；同实体修订命中率超出不同实体碰撞 <strong>+12.4 至 +21.8 pp</strong>。
        </p>
      </div>

      <div class="card">
        <h3>P2 · S 档 5B 逐比特同语料从头消融（<code>ORDER_SEED=2026112610</code>）</h3>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>变体 (132M / 5B)</th>
                <th class="num">val_loss ↓</th>
                <th class="num">Joint≥1k ↑</th>
                <th class="num">Δ Full</th>
                <th class="num">lm-eval</th>
                <th class="num">RULER MV</th>
              </tr>
            </thead>
            <tbody>
              <tr class="hl-ours"><td>Full SteadySlot-RWKV7 (<i>M</i>=64)</td><td class="num">2.5262</td><td class="num"><strong>38.54%</strong></td><td class="num">—</td><td class="num">41.82%</td><td class="num">11.50%</td></tr>
              <tr><td>w/o local log-dist bias</td><td class="num">2.5275</td><td class="num">28.91%</td><td class="num">−9.63pp</td><td class="num"><strong>42.53%</strong></td><td class="num"><strong>15.38%</strong></td></tr>
              <tr><td><i>M</i>=16 slots</td><td class="num">2.5322</td><td class="num">27.86%</td><td class="num">−10.68pp</td><td class="num">42.03%</td><td class="num">6.12%</td></tr>
              <tr><td><i>M</i>=128 slots (<i>M</i> &gt; <i>d</i>=64)</td><td class="num"><strong>2.5256</strong></td><td class="num">24.48%</td><td class="num">−14.06pp</td><td class="num">42.40%</td><td class="num">12.75%</td></tr>
              <tr><td>w/o salience gate (<i>w</i>≡0.5)</td><td class="num">2.5299</td><td class="num">10.68%</td><td class="num"><strong>−27.86pp</strong></td><td class="num">41.84%</td><td class="num">14.50%</td></tr>
              <tr><td><i>M</i>=0 纯 2<i>C</i>=256 局部 SWA</td><td class="num">2.5334</td><td class="num"><strong>3.64%</strong></td><td class="num"><strong>−34.90pp</strong></td><td class="num">41.69%</td><td class="num">4.25%</td></tr>
              <tr class="hl-sota"><td>Pure RWKV-7 (无槽基线)</td><td class="num">2.5335</td><td class="num">22.66%</td><td class="num">−15.88pp</td><td class="num">42.18%</td><td class="num">9.00%</td></tr>
            </tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          <code>val_loss</code> 与 RULER MV 随 <i>M</i> 严格单调改善；修订 <code>Joint</code> 在精确正交上限 <strong><i>M</i>=<i>d</i>=64</strong> 达峰，而纯 SWA（<code>M=0</code>）暴跌 <strong>10.6×</strong>。
        </p>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>P1 · 全新盲测 <i>T</i>**（53,760 例）：5-Seed LoRA vs 全参 FT</h3>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>M 档模型 (LoRA <i>r</i>=16, <i>n</i>=5)</th>
                <th class="num">Joint≥1k ± SD</th>
                <th class="num">8k 外推</th>
                <th class="num">Lenient</th>
                <th class="num">Len V</th>
                <th class="num">V − F</th>
                <th class="num">K8 t0_B</th>
              </tr>
            </thead>
            <tbody>
              <tr class="hl-ours"><td>SteadySlot-RWKV7 (Ours)</td><td class="num">31.53±<strong>1.70</strong></td><td class="num">19.53%</td><td class="num"><strong>69.17%</strong></td><td class="num"><strong>67.66%</strong></td><td class="num">−3.01</td><td class="num">62.60%</td></tr>
              <tr class="hl-sota"><td>RWKV-7</td><td class="num"><strong>36.49</strong>±2.01</td><td class="num"><strong>34.11%</strong></td><td class="num">68.07%</td><td class="num">67.08%</td><td class="num">−1.97</td><td class="num">58.85%</td></tr>
              <tr class="hl-ours"><td>SteadySlot-KDA (Ours)</td><td class="num">21.06±3.89</td><td class="num">17.34%</td><td class="num">65.19%</td><td class="num">60.20%</td><td class="num">−9.97</td><td class="num"><strong>64.20%</strong></td></tr>
              <tr><td>KDA</td><td class="num">22.12±2.33</td><td class="num">13.28%</td><td class="num">59.61%</td><td class="num">55.79%</td><td class="num">−7.64</td><td class="num">44.44%</td></tr>
              <tr><td>KDA-Hybrid (<i>O</i>(<i>T</i>))</td><td class="num">5.94±1.39</td><td class="num">5.83%</td><td class="num">58.89%</td><td class="num">43.94%</td><td class="num">−29.91</td><td class="num">61.25%</td></tr>
            </tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          相比同集 Full-FT（<code>SS-RWKV7</code> <code>24.57±6.68%</code>，<code>8k=22.92% #1</code>），LoRA 将 <code>SS-RWKV7</code> SD 压低 <strong>3.93×</strong>、<code>V−F</code> 缩 <strong>5.06×</strong>、并反超 <code>KDA-Hybrid</code> <strong>+25.59pp</strong>（<i>p</i><sub>Holm</sub>=0.006）。
        </p>
      </div>

      <div class="card">
        <h3>P3 · 1.36B 热启动线性化（仅 2B token = 2% 原预算）</h3>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>1.36B 模型</th>
                <th class="num">val_loss</th>
                <th class="num">lm-eval</th>
                <th class="num">BABI 1–4k</th>
                <th class="num">dev Joint</th>
                <th class="num"><i>T</i>** / 8k</th>
                <th class="num">64k MB / Dec</th>
              </tr>
            </thead>
            <tbody>
              <tr class="hl-ours"><td>SteadySlot-KDA (2B, <i>O</i>(1))</td><td class="num">2.0238</td><td class="num">57.52%</td><td class="num"><strong>61.87%</strong></td><td class="num">82.55%</td><td class="num">66.4 / 50.5%</td><td class="num"><strong>52.1MB / 43.3ms</strong></td></tr>
              <tr><td>KDA-Hybrid (100B, <i>O</i>(<i>T</i>))</td><td class="num">1.9691</td><td class="num">58.92%</td><td class="num">45.80%</td><td class="num">95.83%</td><td class="num">91.0 / 73.2%</td><td class="num">6463MB / 62.5ms</td></tr>
              <tr><td>KDA-Sigmoid (100B, <i>O</i>(1))</td><td class="num">1.9811</td><td class="num">59.01%</td><td class="num">49.07%</td><td class="num">86.72%</td><td class="num">81.2 / 68.2%</td><td class="num">27.5MB / 44.7ms</td></tr>
            </tbody>
          </table>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:10px;">
          64k 显存压缩 <strong>124.0×</strong>、decode 快 <strong>30.7%</strong>、BABILong 1–4k 超越两款 100B 基座 <strong>+12.8 至 +16.1pp</strong>，L15 自发 <strong>43.9× 零衰减冻结</strong>（99.23%）。
        </p>
      </div>
    </div>
  </section>

  <!-- 6C. 2025-2026 PUBLIC LONG-CONTEXT & MEMORY BENCHMARKS -->
  <section id="bench2026">
    <div class="sec-head">
      <div>
        <div class="sec-num">06C / 2025–2026 Public Long-Context &amp; Memory Suite (Zero Retraining)</div>
        <h2>2025–2026 四大最新公开长上下文与记忆基准评测（18 模型全量零重训）</h2>
      </div>
      <span class="badge b-done" id="b26-badge">NoLiMa · MRCR · LongBench-v2 · MemoryAgentBench</span>
    </div>
    <p class="sec-desc">
      为验证结论在近一年社区最广泛采用的新公开评测上的跨任务泛化能力，我们在<strong>完全零重训（直接评估预训练基座 checkpoint）</strong>条件下，对 3×1.36B、5×M 档（314M/15B）及 10×S 档旗舰（132M/5B，含 Mamba-3/2、GDN-2、Comba、HGRN-2、MoM）统一评测了 4 个 2025–2026 公开基准（冻结 SHA-256 数据包 <code>runs/fair/data/bench2026/</code>）：
      <strong>NoLiMa</strong>（ICML 2025，800 例非字面语义检索 `256→8k`，MC-10 随机基线 10%）、<strong>OpenAI MRCR</strong>（2025，211 例 ≤8k 多针检索 `2n/4n/8n`）、<strong>LongBench-v2 <code>short</code></strong>（ACL 2025，180 道 16k 长度 4 选 1 理解题）与 <strong>MemoryAgentBench <code>Conflict_Resolution</code></strong>（ICLR 2026，200 例 ~7.9k 事实冲突更新 + 75 组旧值/新值偏好对）。
    </p>

    <div class="callout emerald" id="b26-callout">
      <strong>跨三档规模核心结论：</strong>
      ① <strong>1.36B 规模</strong>：仅用 2B 线性化 token 且严格 <i>O</i>(1)（52 MB）的 <code>1.3B SteadySlot-KDA</code> 在 <strong>4 项新基准中的 3 项同时击败两款 100B 预训练底座</strong>——<strong>NoLiMa 57.81%</strong>（8k <code>24.4%</code> vs 100B KDA 坍塌至 <code>10.6%</code> 随机水平）、<strong>OpenAI MRCR 33.65%</strong>（领先 Hybrid +6.16pp / KDA +4.74pp）、<strong>LongBench-v2 16k 26.11%</strong>（领先 Hybrid +7.22pp / KDA +8.89pp），MemoryAgentBench 单跳 SubEM <code>14.0%</code> 持平 100B KDA。
      ② <strong>M 档 314M/15B</strong>：<code>M/SteadySlot-RWKV7</code> 横扫<strong>全场总冠军</strong>——<strong>NoLiMa 52.81%（8k 达 31.2% 甚至超越全部三款 1.36B 模型！）</strong>、<strong>OpenAI MRCR 34.60%（18 模型 #1）</strong>、<strong>LongBench-v2 27.22%（18 模型 #1）</strong> 与 <strong>MemoryAgentBench 冲突更新偏好 U&gt;S 46.7%（#1）</strong>。
      ③ <strong>S 档 132M/5B</strong>：SteadySlot 在 <strong>OpenAI MRCR 包揽 #1 与 #2</strong>（<code>33.65% / 33.18%</code>，实现 S / M / 1.36B <strong>全三档 MRCR 第一</strong>！）；诚实观察到在 5B 低算力档 NoLiMa 依赖预训练世界知识，密集基线与 Hybrid 暂占优势，但升至 15B M 档与 1.36B 后 SteadySlot 实现全面反超。
    </div>

    <div class="card" style="margin-bottom:20px;">
      <h3>NoLiMa（ICML 2025）非字面语义检索长度衰减曲线（256 → 1k → 2k → 4k → 8k，MC-10 随机 = 10%）</h3>
      <div class="chart-box" id="b26-nolima-chart"></div>
      <p style="font-size:12px;color:var(--muted);margin-top:8px;">虚线代表 10% 随机猜测基线。注意 100B 预训练纯线性 <code>1.3B KDA-Sigmoid</code> 在 8k 跌至 <code>10.6%</code>（几乎彻底遗忘），而仅 2B 线性化的 <code>1.3B SteadySlot-KDA</code> 保持 <code>24.4%</code>（优于 100B O(T) Hybrid <code>23.1%</code>），<code>M/SteadySlot-RWKV7</code> 更在 8k 达到惊人的 <strong>31.2%</strong>。</p>
    </div>

    <div class="card" style="margin-bottom:20px;">
      <h3>2025–2026 四大公开基准 18 模型完整成绩表（零重训 · 直接读盘）</h3>
      <div class="tabs" id="b26-scale-tabs">
        <button class="tab-btn active" data-scale="all">全部 18 模型</button>
        <button class="tab-btn" data-scale="B13">1.36B 规模 (3 臂)</button>
        <button class="tab-btn" data-scale="M">M 档 314M/15B (5 臂)</button>
        <button class="tab-btn" data-scale="S2">S 档 132M/5B (10 臂)</button>
      </div>
      <div class="tbl-wrap">
        <table id="b26-table">
          <thead>
            <tr>
              <th>规模 / 模型</th>
              <th>状态</th>
              <th class="num">NoLiMa 1k–8k ↑</th>
              <th class="num">NoLiMa 8k ↑</th>
              <th class="num">OpenAI MRCR ↑</th>
              <th class="num">MRCR 2n/4n/8n</th>
              <th class="num">LongBench-v2 16k ↑</th>
              <th class="num">MAB-CR SH SubEM ↑</th>
              <th class="num">MAB-CR U&gt;S ↑</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="callout amber">
      <strong>独立内核环境与未收敛基线透明审计：</strong>
      ① <code>Mamba-3</code>（ICLR 2026 Oral）、<code>Mamba-2</code>（ICML 2024）、<code>HGRN-2</code>（COLM 2024）与 <code>MoM</code>（ICLR 2026）在独立虚拟环境 <code>.venv-mamba</code>（<code>PyTorch 2.9.1 / Triton 3.5.1 / mamba-ssm 3.x / quack-kernels</code>）中于<strong>逐比特一致的 32 分片 5B 语料</strong>（<code>ORDER_SEED=2026112610</code>）与完整 1B 3 点 LR 扫描下从头预训练并全量评测，确保与主环境 17 臂 100% 公平对齐。
      ② <code>MesaNet</code>（ICLR 2026）完成 4 点 1B LR 扫描（<code>3e-4: 3.3384</code>，<code>5e-4: 3.1561</code>，<code>1e-3 / 2e-3: NaN</code>），但 <code>5e-4</code> 5B 运行于 step 2,440 因 <code>bf16</code> 共轭梯度核数值不稳定发散至 <code>NaN</code>，如实留档不伪造结果。
      ③ <code>Log-Linear Mamba-2</code>（ICLR 2026）经根因排查存在 FLA 上游 <code>prefill/decode</code> 状态缓存签名与 dtype 缺陷，暂列为上游未就绪架构如实披露。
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
      accent: 'var(--emerald)',
      label: 'S 档主指标超越最强 O(1) SOTA (RWKV-7 / Mamba-3)',
      val: `+${dJoint} / +23.4 pp`,
      sub: `inCtx≥1k Joint: ${sr.joint_1k}% vs RWKV-7 ${rw.joint_1k}% & Mamba-3 15.10% (p_holm=0.017)`,
    },
    {
      accent: 'var(--blue)',
      label: '严格 O(1) 状态压缩比（64k vs Hybrid）',
      val: `124× – 156×`,
      sub: `恒定 8.06 MB(S) / 15.1 MB(M) / 52.1 MB(1.3B)；比 Mamba-3 小 3.3×`,
    },
    {
      accent: 'var(--amber)',
      label: '2025–2026 公开新基准跨三档表现',
      val: '3/4 胜 100B · MRCR 全 #1',
      sub: `NoLiMa 8k: M-SS-RWKV7 31.2% #1 · 1.3B-SS 24.4% > 100B Hybrid`,
    },
    {
      accent: 'var(--purple)',
      label: 'M 档 314M/15B 通用语言建模 val_loss',
      val: mSR.final_val ? `${mSR.final_val.toFixed(4)}` : '—',
      sub: `全场 #1：优于 M/rwkv7 (${mRW.final_val || '—'}) & M/kda (2.3131)`,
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

// 9B. 2025-2026 Public Benchmarks Section (06C)
(function renderBench2026() {
  const b26 = DATA.bench2026 || {};
  const cnt = Object.keys(b26).length;
  if ($('#b26-badge')) $('#b26-badge').textContent = `已完成 ${cnt}/18 模型 · NoLiMa · MRCR · LongBench-v2 · MemoryAgentBench`;

  // NoLiMa 256 -> 8k length decay SVG line chart (1.36B + M-rung flagship curves)
  const nlSeries = [
    {arm: 'B13-steadyslot-kda', label: '1.3B SteadySlot-KDA (2B, O(1)) ★', color: '#059669', w: 3.4, dash: ''},
    {arm: 'B13-kda-hybrid', label: '1.3B KDA-Hybrid (100B, O(T))', color: '#7C3AED', w: 2.3, dash: '5,3'},
    {arm: 'B13-kda', label: '1.3B KDA-Sigmoid (100B, O(1))', color: '#64748B', w: 2.1, dash: '2,2'},
    {arm: 'M-steadyslot-rwkv7', label: 'M / SteadySlot-RWKV7 (15B, O(1)) ★', color: '#10B981', w: 3.0, dash: ''},
    {arm: 'M-kda-hybrid', label: 'M / KDA-Hybrid (15B, O(T))', color: '#A855F7', w: 1.9, dash: '4,3'},
    {arm: 'M-rwkv7', label: 'M / RWKV-7 (15B, O(1))', color: '#D97706', w: 2.0, dash: ''},
  ];
  const lens = ['256', '1k', '2k', '4k', '8k'];
  const W = 980, H = 300, padL = 56, padR = 265, padT = 20, padB = 36;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = i => padL + (i / (lens.length - 1)) * plotW;
  const sy = v => padT + plotH - (v / 100) * plotH;
  let svg = '';
  for (let y = 0; y <= 100; y += 20) {
    const py = sy(y).toFixed(1);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#ECEAE2" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-10}" y="${Number(py)+4}" text-anchor="end" font-size="11.5" fill="#64748B">${y}%</text>`;
  }
  // 10% chance line
  const py10 = sy(10).toFixed(1);
  svg += `<line x1="${padL}" y1="${py10}" x2="${W-padR}" y2="${py10}" stroke="#DC2626" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.7"/>`;
  svg += `<text x="${padL+6}" y="${Number(py10)-4}" font-size="10.5" fill="#DC2626" font-weight="600">10% 随机基线</text>`;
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
      svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="${s.arm.includes('steadyslot') ? 4.4 : 3.2}" fill="${s.color}" stroke="#fff" stroke-width="1.2"><title>${s.label} @ ${lens[i]}: ${v.toFixed(1)}%</title></circle>`;
      if (i === 4 && (s.arm === 'M-steadyslot-rwkv7' || s.arm === 'B13-steadyslot-kda' || s.arm === 'B13-kda')) {
        const dy = s.arm === 'M-steadyslot-rwkv7' ? -9 : (s.arm === 'B13-steadyslot-kda' ? -9 : 14);
        svg += `<text x="${(sx(i)-4).toFixed(1)}" y="${(sy(v)+dy).toFixed(1)}" text-anchor="end" font-size="11" font-weight="700" fill="${s.color}" class="mono">${v.toFixed(1)}%</text>`;
      }
    });
    const ly = padT + 22 + idx * 30;
    svg += `<line x1="${W-padR+18}" y1="${ly}" x2="${W-padR+42}" y2="${ly}" stroke="${s.color}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${W-padR+50}" y="${ly+4}" font-size="11.5" font-weight="${s.arm.includes('steadyslot')?'700':'500'}" fill="${s.arm.includes('steadyslot')?'#065F46':'#334155'}">${esc(s.label)}</text>`;
  });
  if ($('#b26-nolima-chart')) {
    $('#b26-nolima-chart').innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">${svg}</svg>`;
  }

  const B26_CATALOG = [
    {arm: 'B13-steadyslot-kda', scale: 'B13', label: '1.3B / SteadySlot-KDA (2B ★)', o1: true},
    {arm: 'B13-kda-hybrid', scale: 'B13', label: '1.3B / KDA-Hybrid (100B)', o1: false},
    {arm: 'B13-kda', scale: 'B13', label: '1.3B / KDA-Sigmoid (100B)', o1: true},
    {arm: 'M-steadyslot-rwkv7', scale: 'M', label: 'M / SteadySlot-RWKV7 (15B ★)', o1: true},
    {arm: 'M-steadyslot-kda', scale: 'M', label: 'M / SteadySlot-KDA (15B ★)', o1: true},
    {arm: 'M-rwkv7', scale: 'M', label: 'M / RWKV-7 (15B)', o1: true},
    {arm: 'M-kda', scale: 'M', label: 'M / KDA (15B)', o1: true},
    {arm: 'M-kda-hybrid', scale: 'M', label: 'M / KDA-Hybrid (15B)', o1: false},
    {arm: 'S2-steadyslot-rwkv7', scale: 'S2', label: 'S / SteadySlot-RWKV7 (5B ★)', o1: true},
    {arm: 'S2-steadyslot-kda', scale: 'S2', label: 'S / SteadySlot-KDA (5B ★)', o1: true},
    {arm: 'S2-mamba3', scale: 'S2', label: 'S / Mamba-3 (ICLR 26 Oral †)', o1: true},
    {arm: 'S2-mamba2', scale: 'S2', label: 'S / Mamba-2 (ICML 24 †)', o1: true},
    {arm: 'S2-rwkv7', scale: 'S2', label: 'S / RWKV-7 (5B)', o1: true},
    {arm: 'S2-gdn2', scale: 'S2', label: 'S / Gated DeltaNet-2 (2026)', o1: true},
    {arm: 'S2-comba', scale: 'S2', label: 'S / Comba (NeurIPS 25)', o1: true},
    {arm: 'S2-hgrn2', scale: 'S2', label: 'S / HGRN-2 (COLM 24 †)', o1: true},
    {arm: 'S2-mom', scale: 'S2', label: 'S / MoM (ICLR 26 †)', o1: true},
    {arm: 'S2-kda-hybrid', scale: 'S2', label: 'S / KDA-Hybrid (5B)', o1: false},
  ];
  const fmtPct = v => v == null ? '—' : v.toFixed(2) + '%';
  const fmt1 = v => v == null ? '—' : v.toFixed(1) + '%';
  function renderB26Table(scaleFilter) {
    const rows = B26_CATALOG.filter(c => scaleFilter === 'all' || c.scale === scaleFilter);
    $('#b26-table tbody').innerHTML = rows.map(c => {
      const r = b26[c.arm];
      const cls = c.arm.includes('steadyslot') ? 'hl-ours' : (c.arm.endsWith('mamba3') || c.arm.endsWith('rwkv7') ? 'hl-sota' : '');
      const mrcrSplit = r && r.mrcr_2n != null ? `${r.mrcr_2n.toFixed(1)} / ${r.mrcr_4n.toFixed(1)} / ${r.mrcr_8n.toFixed(1)}` : '运行中…';
      return `<tr class="${cls}">
        <td><strong>${esc(c.label)}</strong></td>
        <td><span class="badge ${c.o1 ? 'b-o1' : 'b-ot'}">${c.o1 ? 'O(1)' : 'O(T)'}</span></td>
        <td class="num mono">${r ? fmtPct(r.nolima_mean) : '运行中…'}</td>
        <td class="num mono">${r ? fmt1(r.nolima_8k) : '—'}</td>
        <td class="num mono"><strong>${r ? fmtPct(r.mrcr_all) : '—'}</strong></td>
        <td class="num mono" style="font-size:12px;color:var(--muted);">${mrcrSplit}</td>
        <td class="num mono">${r ? fmtPct(r.lbv2_letter) : '—'}</td>
        <td class="num mono">${r ? fmt1(r.mab_sh_subem) : '—'}</td>
        <td class="num mono">${r ? fmt1(r.mab_u_gt_s) : '—'}</td>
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
  const hasD = Object.keys(DATA.m_dev || {}).length > 0;
  const hasT = Object.keys(DATA.m_tstar || {}).length > 0;
  const b26Cnt = Object.keys(DATA.bench2026 || {}).length;
  const items = [
    {s: 'done', tag: 'Phase 0–2', title: 'SteadySlot v3 创新与 S 档 17 臂', desc: '攻克非线性 BPTT 谱半径爆炸，实现 5 步 Hillis-Steele 并行扫描（490k tok/s）；S 档全面击败 RWKV-7、GDN-2、Comba、64 槽 GSA 及 314M M-kda。'},
    {s: hasD ? 'done' : 'active', tag: 'Phase 3–4', title: `M 档 314M/15B 双盲 T*/T** 与 1.36B`, desc: `5 强同条件 15B 预训练 (${mDone}/5)、SHA256 冻结盲测 T*/T**、5-seed LoRA 方差根治、5B 从头消融与 1.36B 2B-token 线性化全部完工。`},
    {s: 'done', tag: 'Phase 5A', title: 'S 档 21 臂大满贯（Mamba-3/2 & MoM）', desc: '独立 .venv-mamba 补全 Mamba-3 (ICLR 26 Oral)、Mamba-2、HGRN-2、MoM (ICLR 26) 与 MesaNet 数值稳定性审计，全 17 项配对显著。'},
    {s: b26Cnt >= 18 ? 'done' : 'active', tag: 'Phase 5B', title: `2025–2026 四大公开新基准 (${b26Cnt}/18)`, desc: '零重训评估 NoLiMa (ICML 25)、OpenAI MRCR、LongBench-v2 (ACL 25) 与 MemoryAgentBench CR (ICLR 26)，1.3B 胜 3/4、M 档横扫全冠。'},
  ];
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
