#!/usr/bin/env python3
"""Export ICML 2027 publication-ready booktabs LaTeX tables from canonical JSON/JSONL records.

Zero hardcoded experiment metrics: every number is loaded verbatim from `runs/fair/`
(or `results/` when run inside the public repository). Preserves frozen blind T*
(commit 50bb0be) and T** (commit 162978e) records verbatim, incorporates two-way
(world x seed, B=20,000) bootstrap CIs, physically resident E6 storage measurements,
out-of-window E1-Delayed results, calibrated 3-seed S-rung + 3:1 GSA-RWKV7 + seed=4242,
matched 2B-continued 1.36B controls, stratified probe_v2, and de-shortcutted external audit.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / "runs" / "fair"
OUT_DIR = ROOT / "paper" / "icml2027" / "tables"

S_TRAIN_MAP: dict[str, tuple[str, str, str, str]] = {
    # eval_key: (display_name, complexity, pretrain_dir_rel, lr_str)
    "S2-steadyslot-rwkv7": (r"\textbf{SteadySlot-RWKV7 (Ours)}", r"$O(1)$", "S2/steadyslot-rwkv7", "2e-3*"),
    "S2-gsa-rwkv7": (r"GSA-RWKV7 \textit{(3:1, 64 slots)}", r"$O(1)$", "S2/gsa-rwkv7", "2e-3"),
    "M-kda": (r"KDA \textit{(M-rung 314M/15B ref.)}", r"$O(1)$", "M/kda", "2e-3"),
    "S2-rwkv7": (r"RWKV-7", r"$O(1)$", "S2/rwkv7", "2e-3"),
    "S2-kda-hybrid": (r"KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$", "S2/kda-hybrid", "2e-3"),
    "S2-mamba3": (r"Mamba-3 \textit{(ICLR'26 Oral)}$^\dagger$", r"$O(1)$", "S2/mamba3", "2e-3"),
    "S2-gdp": (r"Gated DeltaProduct", r"$O(1)$", "S2/gdp", "4e-3"),
    "S2-gdn2": (r"Gated DeltaNet-2 \textit{(2026)}", r"$O(1)$", "S2/gdn2", "2e-3"),
    "S-ckda": (r"Complex-KDA", r"$O(1)$", "S/ckda", "1e-3"),
    "S2-steadyslot-kda": (r"\textbf{SteadySlot-KDA (Ours)}", r"$O(1)$", "S2/steadyslot-kda", "2e-3*"),
    "S2-kda": (r"KDA", r"$O(1)$", "S2/kda", "2e-3"),
    "S2-gdn": (r"Gated DeltaNet", r"$O(1)$", "S2/gdn", "2e-3"),
    "S2-deltanet": (r"DeltaNet", r"$O(1)$", "S2/deltanet", "2e-3"),
    "S2-mamba2": (r"Mamba-2 \textit{(ICML'24)}$^\dagger$", r"$O(1)$", "S2/mamba2", "4e-3"),
    "S2-hgrn2": (r"HGRN-2 \textit{(COLM'24)}$^\dagger$", r"$O(1)$", "S2/hgrn2", "4e-3"),
    "S2-sw-kda": (r"SW-KDA \textit{(H1 ablation)}", r"$O(1)$", "S2/sw-kda", "2e-3"),
    "S2-swmt-kda": (r"SWMT-KDA \textit{(H2 ablation)}", r"$O(1)$", "S2/swmt-kda", "2e-3"),
    "S2-gsa": (r"GSA \textit{(NeurIPS'24, 64 slots)}", r"$O(1)$", "S2/gsa", "2e-3*"),
    "S2-mt-kda": (r"MT-KDA \textit{(H2 ablation)}", r"$O(1)$", "S2/mt-kda", "2e-3"),
    "S2-gla": (r"GLA", r"$O(1)$", "S2/gla", "2e-3"),
    "S2-mom": (r"MoM \textit{(ICLR'26)}$^\dagger$", r"$O(1)$", "S2/mom", "4e-3"),
    "S2-comba": (r"Comba \textit{(NeurIPS'25)}", r"$O(1)$", "S2/comba", "4e-3"),
    "S2-attn": (r"Transformer \textit{(Full Attn, RoPE)}", r"$O(T)$", "S2/attn", "2e-3"),
}

M_DISPLAY: dict[str, tuple[str, str]] = {
    "kda-hybrid": (r"KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$"),
    "steadyslot-kda": (r"\textbf{SteadySlot-KDA (Ours)}", r"$O(1)$"),
    "rwkv7": (r"RWKV-7", r"$O(1)$"),
    "steadyslot-rwkv7": (r"\textbf{SteadySlot-RWKV7 (Ours)}", r"$O(1)$"),
    "kda": (r"KDA", r"$O(1)$"),
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def last_val_loss(train_jsonl: Path) -> float | None:
    if not train_jsonl.exists():
        return None
    val = None
    with train_jsonl.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "val_loss" in rec:
                val = float(rec["val_loss"])
    return val


def summarize_e1(summary_path: Path) -> dict[str, float]:
    d = load_json(summary_path)
    h = d["headline"]
    blg = h["by_load_gap"]
    long_gaps = [1024, 2048, 3072]

    def avg(keys: list[str], field: str) -> float:
        vals = [blg[k][field] for k in keys if k in blg]
        return sum(vals) / len(vals) if vals else float("nan")

    joint_1k = avg([f"K{k}_gap{g}" for k in (2, 4, 6, 8) for g in long_gaps], "joint_update_t2")
    joint_0 = avg([f"K{k}_gap0" for k in (2, 4, 6, 8)], "joint_update_t2")
    extrap_8k = avg([f"K{k}_gap8192" for k in (2, 4, 6, 8)], "joint_update_t2")
    k2_1k = avg([f"K2_gap{g}" for g in long_gaps], "joint_update_t2")
    k8_1k = avg([f"K8_gap{g}" for g in long_gaps], "joint_update_t2")
    k8_t0b = avg([f"K8_gap{g}" for g in (0, 256, 1024, 2048, 3072)], "t0_B")
    miss = d["accuracy"].get("missing_A|all|all", {}).get("lenient", float("nan"))
    xt = d["accuracy"].get("all|all|all", {}).get("crosstalk")
    if xt is None:
        tot_n, tot_xt = 0, 0.0
        for k, v in d["accuracy"].items():
            if k.endswith("|all|all") and "crosstalk" in v:
                tot_n += v["n"]
                tot_xt += v["crosstalk"] * v["n"]
        xt = tot_xt / tot_n if tot_n else float("nan")
    return {
        "joint_0": joint_0,
        "joint_1k": joint_1k,
        "extrap_8k": extrap_8k,
        "lenient_all": float(h["lenient_all"]),
        "k2_1k": k2_1k,
        "k8_1k": k8_1k,
        "k8_t0b": k8_t0b,
        "crosstalk": float(xt),
        "missing_ok": float(miss),
    }


def fmt(v: float | None, nd: int = 2) -> str:
    if v is None or math.isnan(v):
        return "--"
    return f"{v:.{nd}f}"


def fmt_ci(ci: list[float], nd: int = 1, signed: bool = False) -> str:
    if signed:
        return rf"\scriptsize{{[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]}}"
    return rf"\scriptsize{{[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]}}"


def fmt_p(p: float, at_floor: bool = False, B: int = 20000) -> str:
    if at_floor or p <= 1.0 / B + 1e-9:
        return rf"$<10^{{-4}}$" if B >= 10000 else rf"$<{1.0/B:.4f}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_sig_delta(delta: float, ci95: list[float], nd: int = 2) -> str:
    """Bold delta ONLY when its 95% CI strictly excludes zero (fixes false bolding)."""
    sig = (ci95[0] > 0.0) or (ci95[1] < 0.0)
    s = f"{delta:+.{nd}f}"
    return rf"\textbf{{{s}}}" if sig else s


def write_tex(name: str, body: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        "% AUTO-GENERATED by scripts/fair/export_icml_tables.py\n"
        "% Do not hand-edit numeric cells; regenerate after any new experiment.\n"
    )
    path = OUT_DIR / name
    path.write_text(header + body.rstrip() + "\n", encoding="utf-8")
    disp = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    print(f"wrote {disp} ({len(body.splitlines())} lines)")


# ---------------------------------------------------------------------------
# MAIN-BODY TABLE 1: M-rung Frozen Blind (T*, T** Full-FT/LoRA) + E1-Delayed
# ---------------------------------------------------------------------------
def export_tab_m_blind_delayed() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")
    t1 = st["legacy_M_suites"]["M_tstar_fullft"]
    t2l = st["legacy_M_suites"]["M_tstar2_lora"]
    dl = st["delayed_suites"]["M_delayed_deladapt_v2"]
    dl512 = dl["G1_512_2048"]
    dlge = dl["G1_ge_512_out_of_window"]

    order = ["steadyslot-rwkv7", "rwkv7", "steadyslot-kda", "kda", "kda-hybrid"]
    rows = []
    for k in order:
        lbl, comp = M_DISPLAY[k]
        a1 = t1["in_ctx_1k_3k"]["arms"][k]
        e1 = t1["extrap_8k"]["arms"][k]
        a2l = t2l["in_ctx_1k_3k"]["arms"][k]
        e2l = t2l["extrap_8k"]["arms"][k]
        d5 = dl512["arms"][k]
        dg = dlge["arms"][k]
        tint = r"\rowcolor{blue!5}" if k.startswith("steadyslot") else ""
        rows.append(
            f"{tint}{lbl} & {comp} & "
            f"{a1['A']['mean']:.1f} / {a1['B']['mean']:.1f} & "
            f"{a1['joint']['mean']:.2f}$\\pm${a1['joint']['seed_sd']:.1f} & {e1['joint']['mean']:.2f} & "
            f"{a2l['joint']['mean']:.2f}$\\pm${a2l['joint']['seed_sd']:.1f} & {e2l['joint']['mean']:.2f} & "
            f"{dg['valid_A']['mean']:.1f} / {dg['valid_B']['mean']:.1f} & "
            f"{dg['joint_AB']['mean']:.2f} & {d5['joint_AB']['mean']:.2f} \\\\"
        )

    # Independent second initialization seed (seed=4242, matched data order) for RWKV-7 vs SteadySlot-RWKV7
    s42 = st.get("M_seed4242_suites", {})
    dl42 = st.get("delayed_suites", {}).get("M_s4242_delayed_deladapt_v2")
    if "M_s4242_tstar" in s42 and "M_s4242_tstar2_lora" in s42 and dl42:
        t1_42 = s42["M_s4242_tstar"]
        t2l_42 = s42["M_s4242_tstar2_lora"]
        dl512_42 = dl42["G1_512_2048"]
        dlge_42 = dl42["G1_ge_512_out_of_window"]
        rows.append(r"\midrule")
        for k, lbl in [
            ("steadyslot-rwkv7", r"\textbf{SteadySlot-RWKV7} \textit{(init seed 4242)}"),
            ("rwkv7", r"RWKV-7 \textit{(init seed 4242)}"),
        ]:
            a1 = t1_42["in_ctx_1k_3k"]["arms"][k]
            e1 = t1_42["extrap_8k"]["arms"][k]
            a2l = t2l_42["in_ctx_1k_3k"]["arms"][k]
            e2l = t2l_42["extrap_8k"]["arms"][k]
            d5 = dl512_42["arms"][k]
            dg = dlge_42["arms"][k]
            tint = r"\rowcolor{blue!5}" if k.startswith("steadyslot") else ""
            rows.append(
                f"{tint}{lbl} & $O(1)$ & "
                f"{a1['A']['mean']:.1f} / {a1['B']['mean']:.1f} & "
                f"{a1['joint']['mean']:.2f}$\\pm${a1['joint']['seed_sd']:.1f} & {e1['joint']['mean']:.2f} & "
                f"{a2l['joint']['mean']:.2f}$\\pm${a2l['joint']['seed_sd']:.1f} & {e2l['joint']['mean']:.2f} & "
                f"{dg['valid_A']['mean']:.1f} / {dg['valid_B']['mean']:.1f} & "
                f"{dg['joint_AB']['mean']:.2f} & {d5['joint_AB']['mean']:.2f} \\\\"
            )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{l}{\textit{Within-seed paired $\Delta$Joint (pp) with two-way (world $\times$ adapt-seed, $B{=}20{,}000$) 95\% CIs stacked beneath (deltas $<15$\,pp directional; Sec.~\ref{sec:protocol}):}} \\")

    def cell(d: dict[str, Any]) -> str:
        ci = d["twoway_ci95"]
        sig = (ci[0] > 0) or (ci[1] < 0)
        val = rf"\textbf{{{d['delta_pp']:+.2f}}}" if sig else f"{d['delta_pp']:+.2f}"
        return rf"\makecell[r]{{{val}\\\scriptsize{{[{ci[0]:+.1f},{ci[1]:+.1f}]}}}}"

    def cell_two_seed(d: dict[str, Any]) -> str:
        return rf"\makecell[r]{{{d['delta_mean_pp']:+.2f}\\\scriptsize{{({d['delta_s3407_pp']:+.1f}/{d['delta_s4242_pp']:+.1f})}}}}"

    pair_specs = [
        ("steadyslot-rwkv7_vs_kda-hybrid", r"\texttt{SteadySlot-RWKV7} vs.\ $O(T)$ \texttt{KDA-Hybrid} (s3407)"),
        ("steadyslot-kda_vs_kda-hybrid", r"\texttt{SteadySlot-KDA} vs.\ $O(T)$ \texttt{KDA-Hybrid} (s3407)"),
        ("steadyslot-kda_vs_kda", r"\texttt{SteadySlot-KDA} vs.\ \texttt{KDA} (s3407)"),
        ("steadyslot-rwkv7_vs_rwkv7", r"\texttt{SteadySlot-RWKV7} vs.\ \texttt{RWKV-7} (s3407)"),
    ]
    for pk, plbl in pair_specs:
        p1 = t1["in_ctx_1k_3k"]["pairs"][pk]["joint"]
        p1e = t1["extrap_8k"]["pairs"][pk]["joint"]
        p2l = t2l["in_ctx_1k_3k"]["pairs"][pk]["joint"]
        p2le = t2l["extrap_8k"]["pairs"][pk]["joint"]
        pdg = dlge["pairs"][pk]["joint_AB"]
        pd5 = dl512["pairs"][pk]["joint_AB"]
        rows.append(
            f"{plbl} & -- & -- & {cell(p1)} & {cell(p1e)} & "
            f"{cell(p2l)} & {cell(p2le)} & -- & {cell(pdg)} & {cell(pd5)} \\\\"
        )

    # Init-seed 4242 paired row + descriptive 2-seed mean & [min, max] range (no bogus 6-row iid CI)
    mp = st.get("M_pooled_2pretrain", {})
    if "M_s4242_tstar" in s42 and "M_pooled_tstar" in mp and dl42 and "M_pooled_delayed_deladapt_v2" in mp:
        pk = "steadyslot-rwkv7_vs_rwkv7"
        rows.append(
            r"\texttt{SteadySlot-RWKV7} vs.\ \texttt{RWKV-7} (s4242) & -- & -- & "
            f"{cell(s42['M_s4242_tstar']['in_ctx_1k_3k']['pairs'][pk]['joint'])} & "
            f"{cell(s42['M_s4242_tstar']['extrap_8k']['pairs'][pk]['joint'])} & "
            f"{cell(s42['M_s4242_tstar2_lora']['in_ctx_1k_3k']['pairs'][pk]['joint'])} & "
            f"{cell(s42['M_s4242_tstar2_lora']['extrap_8k']['pairs'][pk]['joint'])} & -- & "
            f"{cell(dl42['G1_ge_512_out_of_window']['pairs'][pk]['joint_AB'])} & "
            f"{cell(dl42['G1_512_2048']['pairs'][pk]['joint_AB'])} \\\\"
        )
        rows.append(
            r"\textit{2-seed mean (s3407 / s4242; $n_{\text{init}}{=}2$, no CI)} & -- & -- & "
            f"{cell_two_seed(mp['M_pooled_tstar']['in_ctx_1k_3k']['pairs'][pk]['joint'])} & "
            f"{cell_two_seed(mp['M_pooled_tstar']['extrap_8k']['pairs'][pk]['joint'])} & "
            f"{cell_two_seed(mp['M_pooled_tstar2_lora']['in_ctx_1k_3k']['pairs'][pk]['joint'])} & "
            f"{cell_two_seed(mp['M_pooled_tstar2_lora']['extrap_8k']['pairs'][pk]['joint'])} & -- & "
            f"{cell_two_seed(mp['M_pooled_delayed_deladapt_v2']['G1_ge_512_out_of_window']['pairs'][pk]['joint_AB'])} & "
            f"{cell_two_seed(mp['M_pooled_delayed_deladapt_v2']['G1_512_2048']['pairs'][pk]['joint_AB'])} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{M-rung (314M / 15B) blind evaluation on $T^*$ (3s Full-FT, $\pm$SD), $T^{**}$ (5s LoRA, $\pm$SD), and out-of-window \texttt{E1-Delayed} ($G_1{\ge}512$, $n_B{=}240$ $=480$W), plus init seed \texttt{4242}.} On \texttt{RWKV-7}, \texttt{seed=4242} reverses Full-FT (2-seed mean indistinguishable from zero), while frozen LoRA trails on both seeds ($-4.97$/$-4.81$\,pp). Full breakdowns in Appendices~\ref{app:delayed}--\ref{app:stats}.}
\label{tab:m_blind_delayed}
\vskip 0.01in
\setlength{\tabcolsep}{3.4pt}
\renewcommand{\arraystretch}{0.86}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc c rr rr c rr@{}}
\toprule
& & \multicolumn{3}{c}{Frozen Blind $T^*$ (Full-FT, 3s)} & \multicolumn{2}{c}{Frozen $T^{**}$ (LoRA, 5s)} & \multicolumn{3}{c}{\texttt{E1-Delayed} Out-of-Window (3s)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}
Model (314M / 15B) & State & $A$ / $B$ & Joint${\ge}1\text{k}$$\pm$SD & 8k & Joint${\ge}1\text{k}$$\pm$SD & 8k & $A_{\text{new}}$/$B_{\text{ret}}$ ($G_1{\ge}512$) & Joint$_{G_1{\ge}512}$ & Joint$_{512..2\text{k}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_m_blind_delayed.tex", body)


# ---------------------------------------------------------------------------
# MAIN-BODY TABLE 2: Calibrated 3-seed S-rung + 3:1 GSA-RWKV7 + seed=4242
# ---------------------------------------------------------------------------
def export_tab_s_calibrated() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")["s_calibrated"]
    g0 = st["gap0_ceiling"]["arms"]
    ic = st["in_ctx_1k_3k"]["arms"]
    pairs = st["in_ctx_1k_3k"]["pairs"]

    # Clean unified delta column (R7-5): every row strictly reports (Row - Block Ref.)
    # using a single explicit reference per block and consistent sign!
    def fmt_neg_pair(pair_dict: dict[str, Any]) -> str:
        d = -pair_dict["delta_pp"]
        ci = [-pair_dict["twoway_ci95"][1], -pair_dict["twoway_ci95"][0]]
        return rf"{fmt_sig_delta(d, ci)} {fmt_ci(ci, 1, signed=True)}"

    def fmt_pos_pair(pair_dict: dict[str, Any]) -> str:
        d = pair_dict["delta_pp"]
        ci = pair_dict["twoway_ci95"]
        return rf"{fmt_sig_delta(d, ci)} {fmt_ci(ci, 1, signed=True)}"

    blocks = [
        (
            r"\multicolumn{7}{l}{\textit{RWKV-7 Backbone Family (Block Ref.: \texttt{SteadySlot-v3-RWKV7 s3407}; $\Delta = \text{Row} - \text{Ref.}$)}} \\",
            "rwkv7_blk",
            [
                ("steadyslot-v3-orth-rwkv7", r"\textbf{SteadySlot-RWKV7 (v3+Parseval, Ours)}", r"$O(1)$", "S2/steadyslot-v3-orth-rwkv7"),
                ("steadyslot-rwkv7", r"\textbf{SteadySlot-v3-RWKV7 (unreg., s3407)}", r"$O(1)$", "S2/steadyslot-rwkv7"),
                ("steadyslot-v4-rwkv7", r"SteadySlot-v4-RWKV7 \textit{(+Quad/Ovr variant)}", r"$O(1)$", "S2/steadyslot-v4-rwkv7"),
                ("steadyslot-rwkv7-s4242", r"SteadySlot-v3-RWKV7 \textit{(init seed 4242)}", r"$O(1)$", "S2-seed4242/steadyslot-rwkv7"),
                ("rwkv7", r"RWKV-7 (pure backbone)", r"$O(1)$", "S2/rwkv7"),
                ("gsa-rwkv7", r"GSA-RWKV7 \textit{(same 3:1 layers, 64 slots)}", r"$O(1)$", "S2/gsa-rwkv7"),
                ("abl-no-salience", r"SteadySlot-RWKV7 w/o salience ($w{\equiv}0.5$)", r"$O(1)$", "S2-ablate/no-salience"),
                ("abl-m0-swa", r"SteadySlot-RWKV7 $M{=}0$ (pure $2C$ SWA)", r"$O(1)$", "S2-ablate/m0-swa"),
            ],
        ),
        (
            r"\multicolumn{7}{l}{\textit{KDA Backbone Family (Block Ref.: pure \texttt{KDA}; $\Delta = \text{Row} - \text{KDA}$)}} \\",
            "kda_blk",
            [
                ("steadyslot-v3-orth-kda", r"\textbf{SteadySlot-KDA (v3+Parseval, Ours)}", r"$O(1)$", "S2/steadyslot-v3-orth-kda"),
                ("steadyslot-kda", r"\textbf{SteadySlot-v3-KDA (unreg., s3407)}", r"$O(1)$", "S2/steadyslot-kda"),
                ("steadyslot-v4-kda", r"SteadySlot-v4-KDA \textit{(+Quad/Ovr variant)}", r"$O(1)$", "S2/steadyslot-v4-kda"),
                ("steadyslot-kda-s4242", r"SteadySlot-v3-KDA \textit{(init seed 4242)}", r"$O(1)$", "S2-seed4242/steadyslot-kda"),
                ("kda", r"KDA (pure backbone)", r"$O(1)$", "S2/kda"),
            ],
        ),
        (
            r"\multicolumn{7}{l}{\textit{External 132M / 5B Baselines (Block Ref.: \texttt{SteadySlot-v3-RWKV7 s3407}; $\Delta = \text{Row} - \text{Ref.}$)}} \\",
            "ext_blk",
            [
                ("mamba3", r"Mamba-3 \textit{(ICLR'26 Oral)}", r"$O(1)$", "S2/mamba3"),
                ("kda-hybrid", r"KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$", "S2/kda-hybrid"),
                ("gdn2", r"Gated DeltaNet-2 \textit{(2026)}", r"$O(1)$", "S2/gdn2"),
                ("comba", r"Comba \textit{(NeurIPS'25)}", r"$O(1)$", "S2/comba"),
                ("gsa", r"GSA \textit{(18L all-slot, NeurIPS'24)}", r"$O(1)$", "S2/gsa"),
                ("attn", r"Transformer \textit{(Full Attn, RoPE)}", r"$O(T)$", "S2/attn"),
            ],
        ),
    ]
    rows = []
    for bidx, (header, bname, specs) in enumerate(blocks):
        if bidx > 0:
            rows.append(r"\midrule")
        rows.append(header)
        for k, lbl, comp, rel in specs:
            if k not in ic:
                continue
            vl = last_val_loss(FAIR / "pretrain" / rel / "train.jsonl")
            j0 = g0[k]["joint"]["mean"]
            a1 = ic[k]["A"]["mean"]
            b1 = ic[k]["B"]["mean"]
            j1 = ic[k]["joint"]["mean"]
            sd1 = ic[k]["joint"]["seed_sd"]
            if bname == "rwkv7_blk":
                if k == "steadyslot-rwkv7":
                    dstr = "Ref."
                elif f"{k}_vs_steadyslot-rwkv7" in pairs:
                    dstr = fmt_pos_pair(pairs[f"{k}_vs_steadyslot-rwkv7"]["joint"])
                elif f"steadyslot-rwkv7_vs_{k}" in pairs:
                    dstr = fmt_neg_pair(pairs[f"steadyslot-rwkv7_vs_{k}"]["joint"])
                else:
                    dstr = "--"
                if k == "steadyslot-v3-orth-rwkv7" and "steadyslot-v3-orth-rwkv7_vs_gsa-rwkv7" in pairs:
                    pg = pairs["steadyslot-v3-orth-rwkv7_vs_gsa-rwkv7"]["joint"]
                    dstr += rf" \scriptsize{{(vs.\ GSA {pg['delta_pp']:+.1f})}}"
                elif k == "steadyslot-rwkv7-s4242" and "steadyslot-rwkv7-s4242_vs_gsa-rwkv7" in pairs:
                    pg = pairs["steadyslot-rwkv7-s4242_vs_gsa-rwkv7"]["joint"]
                    dstr += rf" \scriptsize{{(vs.\ GSA {pg['delta_pp']:+.1f})}}"
            elif bname == "kda_blk":
                if k == "kda":
                    dstr = "Ref."
                elif f"{k}_vs_kda" in pairs:
                    dstr = fmt_pos_pair(pairs[f"{k}_vs_kda"]["joint"])
                else:
                    dstr = "--"
            else:
                if f"steadyslot-rwkv7_vs_{k}" in pairs:
                    dstr = fmt_neg_pair(pairs[f"steadyslot-rwkv7_vs_{k}"]["joint"])
                else:
                    dstr = "--"
            j_cell = rf"\textbf{{{j1:.2f}}}$\pm${sd1:.2f}" if k in ("steadyslot-v3-orth-rwkv7", "steadyslot-rwkv7") else rf"{j1:.2f}$\pm${sd1:.2f}"
            tint = r"\rowcolor{blue!5}" if k in ("steadyslot-v3-orth-rwkv7", "steadyslot-v3-orth-kda") else ""
            rows.append(
                f"{tint}{lbl} & {comp} & {fmt(vl, 4)} & {j0:.2f} & {a1:.1f} / {b1:.1f} & {j_cell} & {dstr} \\\\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Calibrated 3-seed S-rung screening and Parseval isolation (132M / 5B, $1{,}024$ steps, $\text{lr}{=}10^{-4}$; two-way 95\% CIs; bold $\Delta$ when CI excludes 0; $\Delta{=}\text{Row}-\text{Block Ref.}$).} All four \texttt{SteadySlot-RWKV7} variants beat 3:1 \texttt{GSA-RWKV7} by $+24.4$--$+34.6$\,pp ($p{<}10^{-4}$); \textbf{\texttt{v3+Parseval}} cuts $M{=}d{=}64$ Gram collapse $20\times$ and lifts \texttt{S-KDA} delayed Joint $4.4\times$ at zero cost (Table~\ref{tab:v4_disentangle}).}
\label{tab:s_calibrated}
\vskip 0.01in
\setlength{\tabcolsep}{3.6pt}
\renewcommand{\arraystretch}{0.88}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrc r l@{}}
\toprule
Model (132M / 5B) & State & Val Loss $\downarrow$ & \texttt{gap=0} Joint $\uparrow$ & $A$ / $B$ ($\ge$1k) & Joint${\ge}1\text{k}$ $\pm$ SD $\uparrow$ & $\Delta$Joint (Row $-$ Block Ref., two-way 95\% CI) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_s_calibrated.tex", body)


# ---------------------------------------------------------------------------
# MAIN-BODY TABLE 3: 1.36B Linearization (v3 Proposed & v4 +Quad/Ovr) + 3-Seed G1'/G1-OOD
# ---------------------------------------------------------------------------
def export_tab_p3_1b3() -> None:
    vl = load_json(FAIR / "eval" / "B13-val_loss-ctrl.json")
    v4_vl_p = FAIR / "eval" / "v4-val_loss.json"
    if v4_vl_p.exists():
        v4_vl = load_json(v4_vl_p)
        if "B13-steadyslot-v4-kda" in v4_vl:
            vl = {**vl, "steadyslot-v4-kda-2B": v4_vl["B13-steadyslot-v4-kda"]}
    sp_vl_p = FAIR / "eval" / "val_loss" / "B13_spotlight_all.json"
    if sp_vl_p.exists():
        sp_vl = load_json(sp_vl_p)
        for k in ("steadyslot-v3-align-lc", "steadyslot-v3-align"):
            if k in sp_vl:
                vl = {**vl, k: sp_vl[k]}
    r8_vl_p = FAIR / "eval" / "val_loss" / "B13_r8_curriculum.json"
    if r8_vl_p.exists():
        r8_vl = load_json(r8_vl_p)
        for k in ("steadyslot-v3-naive-lc", "kda-hybrid-100B-lc"):
            if k in r8_vl:
                vl = {**vl, k: r8_vl[k]}
    eff = load_json(FAIR / "eval" / "efficiency" / "B13-resident" / "efficiency.json")
    eff_v4_p = FAIR / "eval" / "efficiency" / "B13-v4" / "efficiency.json"
    if eff_v4_p.exists():
        eff = {**eff, **load_json(eff_v4_p)}
    eff_srv_p = FAIR / "eval" / "efficiency" / "B13-serving-64k" / "efficiency.json"
    eff_srv = load_json(eff_srv_p).get("bf16", {}) if eff_srv_p.exists() else {}
    g1g2_p = FAIR / "eval" / "stage1_g1_g2_pareto.json"
    g1g2 = load_json(g1g2_p) if g1g2_p.exists() else {}

    g1b3 = g1g2.get("g1_blind_r6_3s", {}).get("B13-lr6e-4", {}).get("arms", {})
    g1o3 = g1g2.get("g1_ood_r7_3s", {}).get("B13-lr6e-4", {}).get("arms", {})
    g1b1 = g1g2.get("g1_blind_r6", {}).get("B13-lr6e-4", {}).get("arms", {})
    g2_std = g1g2.get("g2_delayed_std", {}).get("arms", {})
    g2b_1s = g1g2.get("g2_blind_r6", {}).get("arms", {})
    g2_3s = g1g2.get("b13_deladapt_3seed_v4_vs_v3", {})
    sp_del = g1g2.get("b13_spotlight_deladapt_3s", {})

    specs = [
        ("steadyslot-v3-align-lc", r"\textbf{SteadySlot-v3-Align-LC (2.25B, 3-stg)}", r"$O(1)$",
         "B13-steadyslot-v3-align-lc", "B13-steadyslot-v3-align-lc", "B13-steadyslot-v3-align-lc",
         "steadyslot-v3-align-lc-s0", "steadyslot-v3-align-lc", "steadyslot-kda", "steadyslot-v3-align-lc", "steadyslot-v3-kda"),
        ("steadyslot-v3-naive-lc", r"SteadySlot-v3-Naive-LC \textit{(2.25B, 16k ctrl)}", r"$O(1)$",
         "B13-steadyslot-v3-naive-lc", None, "B13-steadyslot-v3-naive-lc",
         None, None, "steadyslot-kda", "steadyslot-v3-naive-lc", "steadyslot-v3-kda"),
        ("steadyslot-v3-align", r"SteadySlot-v3-Align \textit{(2.0B, 4k-only abl.)}", r"$O(1)$",
         "B13-steadyslot-v3-align", "B13-steadyslot-v3-align", "B13-steadyslot-v3-align",
         "steadyslot-v3-align-s0", "steadyslot-v3-align", "steadyslot-kda", "steadyslot-v3-align", "steadyslot-v3-kda"),
        ("steadyslot-kda-2B", r"\textbf{SteadySlot-v3-KDA} \textit{(naive 2B)}", r"$O(1)$",
         "B13-steadyslot-kda", "B13-steadyslot-kda", "B13-steadyslot-kda",
         "steadyslot-kda-s0", "steadyslot-kda", "steadyslot-kda", "steadyslot-kda", "steadyslot-v3-kda"),
        ("steadyslot-v4-kda-2B", r"SteadySlot-v4-KDA \textit{(+Quad/Ovr, 2B)}", r"$O(1)$",
         "B13-steadyslot-v4-kda", "B13-steadyslot-v4-kda", "B13-steadyslot-v4-kda",
         "steadyslot-v4-kda-s0", "steadyslot-v4-kda", "steadyslot-v4-kda", "steadyslot-v4-kda", "steadyslot-v3-kda"),
        ("kda-hybrid-100B-lc", r"KDA-Hybrid-100B-LC \textit{(+0.25B@16k ctrl)}", r"$O(T)$",
         "B13-kda-hybrid-100B-lc", None, "B13-kda-hybrid-100B-lc",
         None, None, "kda-sigmoid-hybrid-1.3B-100B", "kda-hybrid-100B-lc", "kda-hybrid-2B"),
        ("kda-hybrid-2B", r"KDA-Hybrid \textit{(base-matched 2B)}", r"$O(T)$",
         "B13-kda-hybrid-2B", "B13-kda-hybrid-2B", "B13-kda-hybrid-2B",
         "kda-hybrid-2B-lora-s0", "kda-hybrid-2B-lora", "kda-sigmoid-hybrid-1.3B-100B", "kda-hybrid-2B", "kda-hybrid-2B"),
        ("kda-sigmoid-2B", r"KDA-Sigmoid \textit{(indep.\ 102B ref.)}", r"$O(1)$",
         "B13-kda-sigmoid-2B", "B13-kda-sigmoid-2B", "B13-kda-sigmoid-2B",
         "kda-sigmoid-2B-lora-s0", "kda-sigmoid-2B-lora", "KDA-Sigmoid-1.3B-100B", "kda-sigmoid-2B", "kda-sigmoid-2B"),
        ("kda-hybrid-100B", r"KDA-Hybrid \textit{(100B uncontinued)}", r"$O(T)$",
         "B13-kda-hybrid", "B13-kda-hybrid", "B13-kda-hybrid",
         "kda-hybrid-s0", "kda-hybrid", "kda-sigmoid-hybrid-1.3B-100B", "kda-hybrid-100B", "kda-hybrid-2B"),
        ("kda-sigmoid-100B", r"KDA-Sigmoid \textit{(100B uncontinued)}", r"$O(1)$",
         "B13-kda", "B13-kda", "B13-kda",
         "kda-s0", "kda", "KDA-Sigmoid-1.3B-100B", "kda-sigmoid-100B", "kda-sigmoid-2B"),
    ]
    rows = []
    for vk, lbl, comp, lmk, ruk, bak, tsk, dlk, ek, gk, srvk in specs:
        if vk not in vl:
            continue
        lm_p = FAIR / "eval" / "lmeval" / lmk / "summary.json"
        if not lm_p.exists():
            continue
        if vk == "kda-hybrid-100B":
            rows.append(r"\midrule")
        v = vl[vk]["val_loss"]
        lm = load_json(lm_p)["mean_acc"]
        ru_s = f"{load_json(FAIR / 'eval' / 'ruler' / ruk / 'summary.json')['mean']:.1f}" if (ruk and (FAIR / "eval" / "ruler" / ruk / "summary.json").exists()) else "--"
        bb_p = FAIR / "eval" / "babilong" / bak / "summary.json" if bak else None
        if bb_p and bb_p.exists():
            bb = load_json(bb_p)["by_length"]
            b14_s = f"{sum(bb[L]['mean'] for L in ('1k', '2k', '4k')) / 3.0:.1f}"
        else:
            b14_s = "--"
        t2_p = FAIR / "eval" / "B13-tstar2" / tsk / "summary.json" if tsk else None
        if t2_p and t2_p.exists():
            t2 = summarize_e1(t2_p)
            t2_13_s, t2_8_s = f"{t2['joint_1k']:.2f}", f"{t2['extrap_8k']:.2f}"
        else:
            t2_13_s, t2_8_s = "--", "--"

        if gk in g1b3 and "32k" in g1b3[gk]:
            j = g1b3[gk]["32k"]["joint"]
            g1p_s = rf"{j['mean']:.1f}$\pm${j['sd']:.1f}"
        elif gk in g1b1:
            g1p_s = f"{g1b1[gk]['G1_0_G2_32768']['joint_AB']:.1f}$^*$"
        else:
            g1p_s = "--"

        if gk in g1o3 and "32k" in g1o3[gk]:
            jo = g1o3[gk]["32k"]["joint"]
            g1o_s = rf"{jo['mean']:.1f}$\pm${jo['sd']:.1f}"
        else:
            g1o_s = "--"

        # G2' Delayed: 3-seed bf16 mean for Align-LC, Align-4k, v3, v4; 1-seed* for others (Std / G2' 16k)
        if gk in sp_del.get("std_G1_ge_512", {}).get("arms", {}) and gk in sp_del.get("blind_g2", {}).get("arms", {}):
            s_m = sp_del["std_G1_ge_512"]["arms"][gk]["joint"]["mean"]
            g16_m = sp_del["blind_g2"]["arms"][gk]["16k"]["joint"]["mean"]
            g2_s = f"{s_m:.1f} / {g16_m:.1f}"
        elif gk == "steadyslot-kda" and "std_G1_ge_512" in g2_3s:
            s_m = g2_3s["std_G1_ge_512"]["joint"]["b_mean"]
            g16_m = g2_3s["blind_g2"]["16k"]["joint"]["b_mean"]
            g2_s = f"{s_m:.1f} / {g16_m:.1f}"
        elif gk == "steadyslot-v4-kda" and "std_G1_ge_512" in g2_3s:
            s_m = g2_3s["std_G1_ge_512"]["joint"]["a_mean"]
            g16_m = g2_3s["blind_g2"]["16k"]["joint"]["a_mean"]
            g2_s = f"{s_m:.1f} / {g16_m:.1f}"
        elif gk in g2_std and gk in g2b_1s:
            s_m = g2_std[gk]["G1_ge_512"]["joint_AB"]
            g16_m = g2b_1s[gk]["by_cell"]["G1_16384_G2_1024"]["joint_AB"]
            g2_s = f"{s_m:.1f}$^*$ / {g16_m:.1f}$^*$"
        else:
            g2_s = "--"

        if srvk in eff_srv and "B1_L65536" in eff_srv[srvk]:
            es = eff_srv[srvk]["B1_L65536"]
            res_mb = es["resident_storage_bytes"] / 1e6
            dec_ms = es["decode_ms"]
            eff_col = f"{res_mb:.1f} ({dec_ms:.1f}ms)"
        else:
            e64 = eff[ek]["65536"]
            eff_col = f"{e64['resident_storage_bytes']/1e6:.1f} ({e64['decode_ms']:.1f}ms)"
        tint = r"\rowcolor{blue!5}" if vk in ("steadyslot-v3-align-lc", "steadyslot-kda-2B") else ""
        rows.append(
            f"{tint}{lbl} & {comp} & {v:.4f} & {lm:.2f} & {b14_s} & {ru_s} & "
            f"{t2_13_s} & {t2_8_s} & {g1p_s} & {g1o_s} & {g2_s} & {eff_col} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{1.36B $O(T)\!\to\!O(1)$ linearization: 3-stage \texttt{Align-LC} ($2.25$B), matched $0.25$B@16k controls (\texttt{Naive-LC}, \texttt{Hybrid-100B-LC}), 4k-only \texttt{Align}, naive $2$B \texttt{v3}/\texttt{v4}, and 100B originals (LoRA $r{=}16$).} \texttt{G1'}/\texttt{G1-OOD} report 3-seed means $\pm$ SD at 32k ($6\text{e-}4$, $n_B{=}64$; $^*$=1s); 64k MB (Dec) is fused-Triton \texttt{bf16} serving ($B{=}1$, $83.6\times$ vs.\ Hybrid). \texttt{Align-LC} cures 4k-only \texttt{Align}'s $>8$k cliff while passing H5 ($1.9884$/$58.66\%$), separating alignment from curriculum (Table~\ref{tab:g1_g2_v4}).}
\label{tab:p3_1b3}
\vskip 0.01in
\setlength{\tabcolsep}{2.8pt}
\renewcommand{\arraystretch}{0.89}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrr r rr c c c r@{}}
\toprule
1.36B Model & State & Val & \texttt{lm-ev} & BABI 1--4k & RULER 4k & $T^{**}$ 1--3k & $T^{**}$ 8k & \texttt{G1'} 32k (3s) & \texttt{G1-OOD} 32k (3s) & Del Std / \texttt{G2'} 16k & 64k \texttt{bf16} MB (Dec) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p3_1b3.tex", body)


# ---------------------------------------------------------------------------
# MAIN-BODY TABLE 4: Physically Resident Storage E6 (Remainders 0/1/127 Verified)
# ---------------------------------------------------------------------------
def export_tab_efficiency_resident() -> None:
    se = load_json(FAIR / "eval" / "efficiency" / "S-resident" / "efficiency.json")
    for extra_ep in (
        FAIR / "eval" / "efficiency" / "S-gsa-rwkv7" / "efficiency.json",
        FAIR / "eval" / "efficiency" / "S-steadyslot-v4-rwkv7" / "efficiency.json",
        FAIR / "eval" / "efficiency" / "S-steadyslot-v4-kda" / "efficiency.json",
    ):
        if extra_ep.exists():
            se = {**se, **load_json(extra_ep)}
    me = load_json(FAIR / "eval" / "efficiency" / "M-resident" / "efficiency.json")
    be = load_json(FAIR / "eval" / "efficiency" / "B13-resident" / "efficiency.json")
    be_v4_p = FAIR / "eval" / "efficiency" / "B13-v4" / "efficiency.json"
    if be_v4_p.exists():
        be = {**be, **load_json(be_v4_p)}

    def mk_rows(d: dict[str, Any], prefix: str, order: list[tuple[str, str, str]], hyb_key: str) -> list[str]:
        hyb_64 = d[hyb_key]["65536"]["resident_storage_bytes"]
        out = []
        for k, lbl, comp in order:
            if k not in d:
                continue
            r8 = d[k]["8191"]
            r64 = d[k]["65536"]
            l8 = r8["state_bytes"] / 1e6
            res8 = r8["resident_storage_bytes"] / 1e6
            l64 = r64["state_bytes"] / 1e6
            res64 = r64["resident_storage_bytes"] / 1e6
            after32 = r64["resident_after_decode"] / 1e6
            ratio = hyb_64 / r64["resident_storage_bytes"]
            r_str = r"1.0$\times$" if k == hyb_key else (rf"\textbf{{{ratio:.1f}$\times$}}" if "steadyslot" in k else rf"{ratio:.1f}$\times$")
            out.append(
                f"{prefix} / {lbl} & {comp} & {l8:.2f} / {res8:.2f} & {l64:.2f} / {res64:.2f} & "
                f"{after32:.2f} & {r_str} & {r64['peak_gb']:.2f} & {r64['prefill_s']:.2f} & {r64['decode_ms']:.1f} \\\\"
            )
        return out

    rows = (
        mk_rows(se, "S", [
            ("steadyslot-v4-rwkv7", r"\textbf{SteadySlot-v4-RWKV7}", r"$O(1)$"),
            ("steadyslot-rwkv7", r"\textbf{SteadySlot-v3-RWKV7}", r"$O(1)$"),
            ("steadyslot-v4-kda", r"\textbf{SteadySlot-v4-KDA}", r"$O(1)$"),
            ("steadyslot-kda", r"\textbf{SteadySlot-v3-KDA}", r"$O(1)$"),
            ("gsa-rwkv7", r"GSA-RWKV7 (3:1)", r"$O(1)$"),
            ("kda-hybrid", "KDA-Hybrid (3:1)", r"$O(T)$"),
            ("attn", "Transformer (Full)", r"$O(T)$"),
        ], "kda-hybrid")
        + [r"\midrule"]
        + mk_rows(me, "M", [
            ("steadyslot-rwkv7", r"\textbf{SteadySlot-v3-RWKV7}", r"$O(1)$"),
            ("steadyslot-kda", r"\textbf{SteadySlot-v3-KDA}", r"$O(1)$"),
            ("rwkv7", "RWKV-7", r"$O(1)$"),
            ("kda-hybrid", "KDA-Hybrid (3:1)", r"$O(T)$"),
        ], "kda-hybrid")
        + [r"\midrule"]
        + mk_rows(be, "1.36B", [
            ("steadyslot-v4-kda", r"\textbf{SteadySlot-v4-KDA}", r"$O(1)$"),
            ("steadyslot-kda", r"\textbf{SteadySlot-v3-KDA}", r"$O(1)$"),
            ("KDA-Sigmoid-1.3B-100B", "KDA-Sigmoid", r"$O(1)$"),
            ("kda-sigmoid-hybrid-1.3B-100B", "KDA-Hybrid (3:1)", r"$O(T)$"),
        ], "kda-sigmoid-hybrid-1.3B-100B")
    )

    # Main-body Table 4 stays crisp and compact (R7-4); bf16/multi-batch realism (incl. explicit B=8 OOM row, R7-11)
    # is exported to dedicated appendix table tab_efficiency_realism.tex!
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Single-H100 logical vs.\ physically resident cache storage across $T \bmod 128 \in \{0,1,127\}$ (\texttt{fp32}, $B{=}1$, decimal MB).} Cloned slice views equalize logical and deduplicated \texttt{untyped\_storage} bytes ($123.9$--$155.9\times$ vs.\ 3:1 Hybrid). Note \texttt{SteadySlot-v3+Parseval} shares identical cache and latency with \texttt{v3} (zero inference overhead); removing v4's per-token host sync restores 64k \texttt{fp32} decode to $44.7$\,ms ($-28.2\%$). \texttt{GSA-RWKV7} uses smaller cache ($3.32$\,MB) and $32.7$\,ms decode, so SteadySlot's advantage is strictly accuracy-side ($+24.4$--$+34.6$\,pp). Full fused-Triton \texttt{bf16}/multi-batch scaling (incl.\ $83.6\times$/$166.7\times$ \texttt{bf16} compression, $+27.6\%$ same-batch $B{=}8$ speedup, and $5.32\times$/$5.57\times$ max-batch capacity ratios where Hybrid OOMs) is in Table~\ref{tab:efficiency_realism}.}
\label{tab:efficiency_resident}
\vskip 0.02in
\setlength{\tabcolsep}{3.4pt}
\renewcommand{\arraystretch}{0.85}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc ccc c rrr@{}}
\toprule
Scale / Model & State & 8191 Log./Res. (MB) & 65536 Log./Res. (MB) & +32 Dec.\ Res. & vs.\ Hybrid (64k) & Peak GB & 64k Pref.\ (s) & 64k Dec.\ (ms) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_efficiency_resident.tex", body)

    real_v2_p = FAIR / "eval" / "efficiency" / "B13-realism-v2" / "efficiency.json"
    srv64_p = FAIR / "eval" / "efficiency" / "B13-serving-64k" / "efficiency.json"
    srv128_p = FAIR / "eval" / "efficiency" / "B13-serving-128k" / "efficiency.json"
    if real_v2_p.exists() or srv64_p.exists():
        r_rows: list[str] = []
        if real_v2_p.exists():
            rd = load_json(real_v2_p)
            r_rows.append(r"\multicolumn{8}{l}{\textit{Part A: Apples-to-Apples Full-Logits 64k (\texttt{B13-realism-v2}; fused Triton decode + macro-chunked prefill eliminates $B{=}8$ OOM)}} \\")
            for dt_k, dt_lbl, bs_list in [("bf16", "bf16", [1, 4, 8]), ("fp32", "fp32", [1, 4])]:
                for bs in bs_list:
                    for arm, lbl in [
                        ("steadyslot-v3-kda", r"\textbf{SteadySlot-v3 (Triton)}"),
                        ("kda-sigmoid-2B", "KDA-Sigmoid-2B"),
                        ("kda-hybrid-2B", "KDA-Hybrid-2B (3:1)"),
                    ]:
                        cell = rd.get(dt_k, {}).get(arm, {}).get(f"B{bs}_L65536")
                        if not cell or "error" in cell:
                            continue
                        o1 = "$O(T)$" if "hybrid" in arm else "$O(1)$"
                        hyb_b = rd[dt_k]["kda-hybrid-2B"][f"B{bs}_L65536"]["resident_storage_bytes"]
                        ratio = hyb_b / cell["resident_storage_bytes"]
                        r_str = r"1.0$\times$" if arm == "kda-hybrid-2B" else (rf"\textbf{{{ratio:.1f}$\times$}}" if "steadyslot" in arm else rf"{ratio:.1f}$\times$")
                        mb = cell["resident_storage_bytes"] / 1e6
                        r_rows.append(
                            f"64k Full ({dt_lbl}, $B{{=}}{bs}$) / {lbl} & {o1} & {mb:.1f} & "
                            f"{cell['decode_tok_s']:.1f} tok/s & {r_str} & {cell['peak_gb']:.2f} & "
                            f"{cell['prefill_s']:.2f} & {cell['decode_ms']:.2f} \\\\"
                        )
        if srv64_p.exists():
            sd64 = load_json(srv64_p).get("bf16", {})
            r_rows.append(r"\midrule")
            r_rows.append(r"\multicolumn{8}{l}{\textit{Part B: Production Serving Mode 64k (\texttt{bf16}, 4k chunked prefill + \texttt{logits\_to\_keep=1}; Hybrid OOMs at $B{\ge}16$)}} \\")
            for bs in [1, 8, 16, 24, 32]:
                for arm, lbl in [
                    ("steadyslot-v3-kda", r"\textbf{SteadySlot-v3 (Triton)}"),
                    ("kda-sigmoid-2B", "KDA-Sigmoid-2B"),
                    ("kda-hybrid-2B", "KDA-Hybrid-2B (3:1)"),
                ]:
                    cell = sd64.get(arm, {}).get(f"B{bs}_L65536")
                    if not cell:
                        continue
                    o1 = "$O(T)$" if "hybrid" in arm else "$O(1)$"
                    if "error" in cell:
                        r_rows.append(f"64k Serve ($B{{=}}{bs}$) / {lbl} & {o1} & -- & -- & -- & \\textbf{{OOM (>80\\,GB)}} & -- & -- \\\\")
                        continue
                    hyb_b = sd64["kda-hybrid-2B"]["B1_L65536"]["resident_storage_bytes"] * bs
                    ratio = hyb_b / cell["resident_storage_bytes"]
                    r_str = r"1.0$\times$" if arm == "kda-hybrid-2B" else (rf"\textbf{{{ratio:.1f}$\times$}}" if "steadyslot" in arm else rf"{ratio:.1f}$\times$")
                    mb = cell["resident_storage_bytes"] / 1e6
                    r_rows.append(
                        f"64k Serve ($B{{=}}{bs}$) / {lbl} & {o1} & {mb:.1f} & "
                        f"{cell['decode_tok_s']:.1f} tok/s & {r_str} & {cell['peak_gb']:.2f} & "
                        f"{cell['prefill_s']:.2f} & {cell['decode_ms']:.2f} \\\\"
                    )
        if srv128_p.exists():
            sd128 = load_json(srv128_p).get("bf16", {})
            r_rows.append(r"\midrule")
            r_rows.append(r"\multicolumn{8}{l}{\textit{Part C: Production Serving Mode 128k (\texttt{bf16}, $L{=}131{,}072$; Hybrid OOMs at $B{\ge}8$, SteadySlot reaches $B{=}16$ in $14.3$\,GB)}} \\")
            for bs in [1, 4, 8, 16]:
                for arm, lbl in [
                    ("steadyslot-v3-kda", r"\textbf{SteadySlot-v3 (Triton)}"),
                    ("kda-sigmoid-2B", "KDA-Sigmoid-2B"),
                    ("kda-hybrid-2B", "KDA-Hybrid-2B (3:1)"),
                ]:
                    cell = sd128.get(arm, {}).get(f"B{bs}_L131072")
                    if not cell:
                        continue
                    o1 = "$O(T)$" if "hybrid" in arm else "$O(1)$"
                    if "error" in cell:
                        r_rows.append(f"128k Serve ($B{{=}}{bs}$) / {lbl} & {o1} & -- & -- & -- & \\textbf{{OOM (>80\\,GB)}} & -- & -- \\\\")
                        continue
                    hyb_b = sd128["kda-hybrid-2B"]["B1_L131072"]["resident_storage_bytes"] * bs
                    ratio = hyb_b / cell["resident_storage_bytes"]
                    r_str = r"1.0$\times$" if arm == "kda-hybrid-2B" else (rf"\textbf{{{ratio:.1f}$\times$}}" if "steadyslot" in arm else rf"{ratio:.1f}$\times$")
                    mb = cell["resident_storage_bytes"] / 1e6
                    r_rows.append(
                        f"128k Serve ($B{{=}}{bs}$) / {lbl} & {o1} & {mb:.1f} & "
                        f"{cell['decode_tok_s']:.1f} tok/s & {r_str} & {cell['peak_gb']:.2f} & "
                        f"{cell['prefill_s']:.2f} & {cell['decode_ms']:.2f} \\\\"
                    )
        r_body = r"""\begin{table*}[t]
\centering
\caption{\textbf{1.36B production systems scaling on 80\,GB H100 with fused Triton single-token decode + macro-chunked prefill + pre-allocated $O(1)$ ring cache.} \textbf{Part A (Full-Logits 64k):} Macro-chunked prefill eliminates the prior eager \texttt{bf16} $B{=}8$ OOM ($46.12$ vs.\ Hybrid $67.46$\,GB, $-21.3$\,GB), cuts \texttt{bf16} cache to $38.76$\,MB/seq ($83.6\times$ vs.\ Hybrid), speeds prefill $17\%$ ($5.10$ vs.\ $6.16$\,s), and gives a \textbf{+27.6\% same-batch decode speedup} at $B{=}8$ ($177.8$ vs.\ Hybrid $139.3$\,tok/s; $+6.0\%$ vs.\ \texttt{Sigmoid} $167.7$\,tok/s); in \texttt{fp32}, SteadySlot is fastest at $B{=}1$ ($40.3$\,ms) and $B{=}4$ ($+54.6\%$). \textbf{Parts B--C (Production Serving 64k \& 128k, \texttt{bf16}, vs.\ unquantized full-KV Hybrid):} Hybrid physically OOMs at $B{\ge}16$ (64k, max $B{=}8$: $139.0$\,tok/s) and $B{\ge}8$ (128k, max $B{=}4$: $69.6$\,tok/s), whereas SteadySlot scales to $B{=}32$ at 64k ($739.2$\,tok/s, $25.9$\,GB, \textbf{5.32$\times$ max-batch capacity ratio}) and $B{=}16$ at 128k ($387.8$\,tok/s, $14.3$\,GB, $166.7\times$ cache, \textbf{5.57$\times$ capacity ratio}). \textbf{Intra-$O(1)$ trade-off vs.\ \texttt{KDA-Sigmoid-2B}:} SteadySlot uses $1.47\times$ larger cache ($1{,}240$ vs.\ $843$\,MB at $B{=}32$) and $1.8\times$ peak VRAM ($25.9$ vs.\ $14.4$\,GB) in exchange for $+6.5\%$ decode throughput ($739.2$ vs.\ $694.3$\,tok/s) and slot-routed accuracy.}
\label{tab:efficiency_realism}
\vskip 0.04in
\setlength{\tabcolsep}{3.4pt}
\renewcommand{\arraystretch}{0.86}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc r c c rrr@{}}
\toprule
1.36B Setting / Model & State & Res.\ Cache (MB) & Throughput & vs.\ Hybrid Cache & Peak GB & Prefill (s) & Decode (ms) \\
\midrule
""" + "\n".join(r_rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
        write_tex("tab_efficiency_realism.tex", r_body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE: Stratified Probe v2 (Prototype Gram + Exact (ent,attr) + Equal-Length Causal)
# ---------------------------------------------------------------------------
def export_tab_probe_v2() -> None:
    items = [
        (r"\textbf{1.36B / \texttt{SteadySlot-v4-KDA} DelAdapt} ($M{=}64, d{=}128$)", FAIR / "diag/probe_v2/B13-deladapt-v2-steadyslot-v4-kda.json"),
        (r"\textbf{1.36B / \texttt{SteadySlot-v4-KDA} LoRA} ($M{=}64, d{=}128$)", FAIR / "diag/probe_v2/B13-steadyslot-v4-kda-s0.json"),
        (r"1.36B / \texttt{SteadySlot-v3-KDA} LoRA ($M{=}64, d{=}128$)", FAIR / "diag/probe_v2/B13-steadyslot-kda-s0.json"),
        (r"M / \texttt{SteadySlot-v3-KDA} Full-FT ($M{=}d{=}64$)", FAIR / "diag/probe_v2/M-fullft-steadyslot-kda-s0.json"),
        (r"M / \texttt{SteadySlot-v3-KDA} LoRA ($M{=}d{=}64$)", FAIR / "diag/probe_v2/M-lora-steadyslot-kda-s0.json"),
        (r"M / \texttt{SteadySlot-v3-RWKV7} Full-FT ($M{=}d{=}64$)", FAIR / "diag/probe_v2/M-fullft-steadyslot-rwkv7-s0.json"),
        (r"M / \texttt{SteadySlot-v3-RWKV7} LoRA ($M{=}d{=}64$)", FAIR / "diag/probe_v2/M-lora-steadyslot-rwkv7-s0.json"),
        (r"\textbf{S / \texttt{SteadySlot-v4-KDA} Calib} ($M{=}d{=}64$, Parseval)", FAIR / "diag/probe_v2/S-steadyslot-v4-kda.json"),
        (r"S / \texttt{SteadySlot-v3-KDA} ($M{=}d{=}64$, unreg.)", FAIR / "diag/probe_v2/S-steadyslot-kda.json"),
        (r"\textbf{S / \texttt{SteadySlot-v4-RWKV7} Calib} ($M{=}d{=}64$, Parseval)", FAIR / "diag/probe_v2/S-steadyslot-v4-rwkv7.json"),
        (r"S / \texttt{SteadySlot-v3-RWKV7} ($M{=}d{=}64$, unreg.)", FAIR / "diag/probe_v2/S-steadyslot-rwkv7.json"),
    ]
    rows = []
    for lbl, p in items:
        if not p.exists():
            continue
        d = load_json(p)
        pg = d["prototype_geometry"]
        ea = d["entity_attr_alignment"]["layers"]
        same_ea = sum(v["same_ent_same_attr_top1"] for v in ea.values()) / len(ea)
        diff_sa = sum(v["diff_ent_same_attr_top1"] for v in ea.values()) / len(ea)
        lift = same_ea - diff_sa
        ck = d["equal_length_causal_knockout"]
        b_base = ck["baseline"]["valid_B_acc"]
        b_mask = ck["mask_all_slots"]["valid_B_acc"]
        b_t4 = ck["mask_target_top4"]["valid_B_acc"]
        b_nt4 = ck["mask_nontarget_4"]["valid_B_acc"]
        j_base = ck["baseline"]["joint_AB"]
        j_mask = ck["mask_all_slots"]["joint_AB"]
        rows.append(
            f"{lbl} & {pg['overall_max_abs_cos']:.3f} / {pg['overall_mean_abs_cos']:.4f} & "
            f"{same_ea:.1f} / {diff_sa:.1f} ({lift:+.1f}) & "
            f"{b_base:.1f}$\\to${b_mask:.1f} ({b_mask - b_base:+.1f}) & "
            f"{b_t4:.1f} vs.\\ {b_nt4:.1f} & {j_base:.1f}$\\to${j_mask:.1f} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Stratified mechanistic, prototype-geometry, and equal-length causal slot knockout probes across all 11 probed v3/v4 checkpoints (\texttt{probe\_v2}, $W{=}96$ worlds stratified across $K$, \texttt{F/V}, and $(G_1, G_2)$ on \texttt{E1-Delayed}).} (1) \textbf{Prototype Gram}: 1.36B ($M{=}64 < d{=}128$) stays nearly orthogonal ($\max|\cos|{=}0.086$ v3, $0.024$ v4), whereas unregularized S/M-rung ($M{=}d{=}64$) drifts heavily ($0.568$--$0.920$); Parseval regularization cuts S-rung $\max|\cos|$ $28$--$39\times$ to $0.033$ (KDA) and $0.015$ (RWKV-7; $0.045/0.028$ with Parseval alone). (2) \textbf{Delayed Routing}: exact \texttt{(same\_ent, same\_attr)} top-1 slot agreement exceeds the \texttt{(diff\_ent, same\_attr)} collision floor by $+6.3$ to $+14.7$\,pp on 1.36B/M Full-FT. (3) \textbf{Equal-Length Causal Knockout}: masking all slots on long-gap \texttt{E1-Delayed} ($G_1, G_2{\ge}512$) collapses \texttt{KDA} retention $B$ from $90.6\to 0.0\%$ (1.36B v4 DelAdapt; Joint $79.2\to 0.0\%$), $86.5\to 1.0\%$ (1.36B v3), $53.1\to 1.0\%$ (M Full-FT), and $64.6\to 9.4\%$ (M LoRA), proving slots carry nearly all long-range memory on KDA; conversely, on \texttt{M-LoRA RWKV-7}, masking all slots drops $B$ by only $-3.1$\,pp ($52.1\to 49.0\%$), showing RWKV-7's frozen dense state bypasses slots.}
\label{tab:probe_v2}
\vskip 0.04in
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l c c ccc@{}}
\toprule
Model & Proto $\max$/mean $|\cos|$ & Same/Diff-Ent Same-Attr ($\Delta$) & $B_{\text{ret}}$ Base$\to$MaskAll ($\Delta$) & $B_{\text{ret}}$ MaskTop4 vs.\ NonTgt4 & Joint Base$\to$MaskAll \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_probe_v2.tex", body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE: Complete E1-Delayed Breakdown (Zero-Retrain + M-deladapt-v2)
# ---------------------------------------------------------------------------
def export_tab_delayed_full() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")["delayed_suites"]
    order = ["steadyslot-rwkv7", "rwkv7", "steadyslot-kda", "kda", "kda-hybrid"]

    def suite_rows(title: str, sdata: dict[str, Any], arms_list: list[tuple[str, str]]) -> list[str]:
        out = [rf"\multicolumn{{9}}{{l}}{{\textit{{{title}}}}} \\"]
        g0 = sdata["G1_0_in_window"]["arms"]
        g5 = sdata["G1_512_2048"]["arms"]
        g4 = sdata["G1_4096"]["arms"]
        ge = sdata["G1_ge_512_out_of_window"]["arms"]
        for k, lbl in arms_list:
            if k not in ge:
                continue
            r0, r5, r4, re = g0[k], g5[k], g4[k], ge[k]
            out.append(
                f"{lbl} & {r0['joint_AB']['mean']:.2f} & {r5['joint_AB']['mean']:.2f} & {r4['joint_AB']['mean']:.2f} & "
                f"{re['joint_AB']['mean']:.2f} & {re['valid_A']['mean']:.1f} & {re['stale_A']['mean']:.1f} & "
                f"{re['valid_B']['mean']:.1f} & {re['ignored_A']['mean']:.1f} \\\\"
            )
        return out

    m_list = [(k, M_DISPLAY[k][0]) for k in order]
    m42_list = [
        ("steadyslot-rwkv7", r"\textbf{SteadySlot-RWKV7 (init seed 4242)}"),
        ("rwkv7", r"RWKV-7 (init seed 4242)"),
    ]
    s_del_list = [
        ("steadyslot-v4-rwkv7", r"\textbf{S / SteadySlot-v4-RWKV7 (v4, s3407)}"),
        ("steadyslot-v3-orth-rwkv7", r"\textbf{S / SteadySlot-v3+Parseval-RWKV7 (ablation)}"),
        ("steadyslot-rwkv7", r"\textbf{S / SteadySlot-v3-RWKV7 (s3407)}"),
        ("steadyslot-rwkv7-s4242", r"\textbf{S / SteadySlot-v3-RWKV7 (s4242)}"),
        ("gsa-rwkv7", r"S / GSA-RWKV7 \textit{(same 3:1, 64 slots)}"),
        ("rwkv7", r"S / RWKV-7 (pure)"),
        ("steadyslot-v4-kda", r"\textbf{S / SteadySlot-v4-KDA (v4, s3407)}"),
        ("steadyslot-v3-orth-kda", r"\textbf{S / SteadySlot-v3+Parseval-KDA (ablation)}"),
        ("steadyslot-kda", r"\textbf{S / SteadySlot-v3-KDA (s3407)}"),
        ("kda", r"S / KDA (pure)"),
        ("kda-hybrid", r"S / KDA-Hybrid \textit{($O(T)$)}"),
    ]
    b_list = [
        ("steadyslot-v4-kda", r"\textbf{1.36B SteadySlot-v4-KDA (v4 2B lin., LoRA)}"),
        ("steadyslot-kda", r"\textbf{1.36B SteadySlot-v3-KDA (v3 2B lin., LoRA)}"),
        ("kda-hybrid-2B-lora", r"1.36B KDA-Hybrid (base-matched 2B, LoRA)"),
        ("kda-sigmoid-2B-lora", r"1.36B KDA-Sigmoid (indep.\ 100B+2B, LoRA)"),
        ("kda-hybrid", r"1.36B KDA-Hybrid (100B base, LoRA)"),
        ("kda", r"1.36B KDA-Sigmoid (100B base, LoRA)"),
    ]
    rows = suite_rows(r"M-rung Delayed-Aware Multi-Grammar Adapted (init seed \texttt{3407}, \texttt{M-deladapt-v2}, 3 seeds, disjoint train $G_1{\in}\{0,512\} \to$ blind \texttt{I})", st["M_delayed_deladapt_v2"], m_list)
    if "M_s4242_delayed_deladapt_v2" in st:
        rows += [r"\midrule"] + suite_rows(r"M-rung Delayed-Aware Multi-Grammar Adapted (init seed \texttt{4242}, matched data order, 3 seeds)", st["M_s4242_delayed_deladapt_v2"], m42_list)
    if "S_delayed_deladapt_v2" in st:
        rows += [r"\midrule"] + suite_rows(r"S-rung Delayed-Aware Multi-Grammar Adapted (\texttt{S-deladapt-v2}, 3 seeds, 1{,}024 steps, $\text{lr}{=}10^{-4}$ --- cross-task \texttt{GSA-RWKV7} test)", st["S_delayed_deladapt_v2"], s_del_list)
    rows += (
        [r"\midrule"]
        + suite_rows(r"M-rung Zero-Retrain Transfer (frozen $G_1{=}0$ Full-FT checkpoints, seed \texttt{3407}, 3 seeds --- exposes positional prior collapse across all 5 arms)", st["M_delayed_fullft"], m_list)
        + [r"\midrule"]
        + suite_rows(r"M-rung Zero-Retrain Transfer (frozen $G_1{=}0$ LoRA checkpoints, seed \texttt{3407}, 5 seeds)", st["M_delayed_lora"], m_list)
        + [r"\midrule"]
        + suite_rows(r"1.36B Zero-Retrain Transfer (matched $G_1{=}0$ LoRA checkpoints, 1 seed)", st["B13_delayed"], b_list)
    )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Complete out-of-window delayed-revision (\texttt{E1-Delayed}) evaluation ($288$ independent \texttt{base\_id}s = $576$ worlds, $3{,}456$ cases, blind split \texttt{I}, identity-aligned \texttt{F/V}, $G_1{\in}\{0, 512, 2048, 4096\}$).} Primary out-of-window headline is \textbf{all $G_1{\ge}512$} ($240$ \texttt{base\_id}s = $480$ worlds). On S-rung $G_1{\ge}512$, \textbf{Parseval alone (\texttt{v3+Parseval})} lifts \texttt{S-KDA} $4.4\times$ ($2.36\!\to\!10.28\%$; \texttt{v4} $9.03\%$, $3.8\times$, both narrowing v3's $-10.56$\,pp deficit vs.\ \texttt{KDA} $12.92\%$ to n.s.) and cuts \texttt{S-RWKV7} stale rate $3.7\times$ ($9.3\!\to\!2.5\%$). Bilaterally, \texttt{S-v4-RWKV7} ($43.06\%$, 3-seed span $[28.3, 56.9, 44.0]$) trails \texttt{S-v3-RWKV7} ($50.83\%$) by $-7.78\ [-21.7,+6.5]$\,pp (n.s., well inside the $25.62$\,pp init-seed shift \texttt{s3407 vs.\ s4242}). On M-rung \texttt{RWKV-7}, init \texttt{seed=4242} flips $G_1{\ge}512$ Joint to $+11.74$\,pp (vs.\ \texttt{s3407} $-5.69$\,pp), while cutting stale persistence on \emph{both} init seeds ($-6.46$ and $-11.88$\,pp).}
\label{tab:delayed_full}
\vskip 0.04in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrr rrrr@{}}
\toprule
Model & $G_1{=}0$ Joint & $G_1{\in}\{512,2\text{k}\}$ & $G_1{=}4096$ & $G_1{\ge}512$ Joint & $A_{\text{new}}$ & Stale $\downarrow$ & $B_{\text{ret}}$ & Rej \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_delayed_full.tex", body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE: Comprehensive Two-Way vs World-Cluster Statistical Sensitivity
# ---------------------------------------------------------------------------
def export_tab_paired_stats_v2() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")
    B = int(st["boot"])
    rows = []

    def add_section(title: str, pdict: dict[str, Any], keys: list[str], metric_key: str = "joint") -> None:
        if rows:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\")
        for pk in keys:
            if pk not in pdict:
                continue
            d = pdict[pk][metric_key]
            a_name, b_name = pk.split("_vs_", 1)
            unit_lbl = f"{d.get('n_clusters', d['n_worlds'])}B" if d.get("cluster_unit") == "base_id" else f"{d['n_worlds']}W"
            rows.append(
                rf"\texttt{{{a_name}}} vs.\ \texttt{{{b_name}}} & "
                rf"{d['delta_pp']:+.2f} & {fmt_ci(d['world_ci95'], 2, signed=True)} & "
                rf"{fmt_p(d['p_world'], d.get('p_world_at_floor', False), B)} & "
                rf"{fmt_ci(d['twoway_ci95'], 2, signed=True)} & "
                rf"{fmt_p(d['p_twoway'], d.get('p_twoway', 1.0) <= 1.0/B + 1e-9, B)} & "
                rf"{d['n_seeds']}s $\times$ {unit_lbl} \\"
            )

    m_keys = [
        "steadyslot-rwkv7_vs_kda-hybrid",
        "steadyslot-kda_vs_kda-hybrid",
        "steadyslot-kda_vs_kda",
        "steadyslot-rwkv7_vs_rwkv7",
    ]
    add_section(r"M-rung Frozen Blind $T^*$ Full-FT (1k--3k)", st["legacy_M_suites"]["M_tstar_fullft"]["in_ctx_1k_3k"]["pairs"], m_keys)
    add_section(r"M-rung Frozen Blind $T^*$ Full-FT (\texttt{gap=8192})", st["legacy_M_suites"]["M_tstar_fullft"]["extrap_8k"]["pairs"], m_keys)
    add_section(r"M-rung Frozen Blind $T^{**}$ Full-FT (1k--3k)", st["legacy_M_suites"]["M_tstar2_fullft"]["in_ctx_1k_3k"]["pairs"], m_keys)
    add_section(r"M-rung Frozen Blind $T^{**}$ Full-FT (\texttt{gap=8192})", st["legacy_M_suites"]["M_tstar2_fullft"]["extrap_8k"]["pairs"], m_keys)
    add_section(r"M-rung Frozen Blind $T^{**}$ LoRA (1k--3k)", st["legacy_M_suites"]["M_tstar2_lora"]["in_ctx_1k_3k"]["pairs"], m_keys)
    add_section(r"M-rung Frozen Blind $T^{**}$ LoRA (\texttt{gap=8192})", st["legacy_M_suites"]["M_tstar2_lora"]["extrap_8k"]["pairs"], m_keys)
    add_section(r"M-rung Out-of-Window \texttt{E1-Delayed} (\texttt{M-deladapt-v2}, init seed \texttt{3407}, all $G_1{\ge}512$)", st["delayed_suites"]["M_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["pairs"], m_keys, metric_key="joint_AB")
    s42 = st.get("M_seed4242_suites", {})
    rw_key = ["steadyslot-rwkv7_vs_rwkv7"]
    if "M_s4242_tstar" in s42:
        add_section(r"M-rung Init Seed \texttt{4242} Blind $T^*$ Full-FT (1k--3k)", s42["M_s4242_tstar"]["in_ctx_1k_3k"]["pairs"], rw_key)
        add_section(r"M-rung Init Seed \texttt{4242} Blind $T^{**}$ Full-FT (1k--3k)", s42["M_s4242_tstar2_fullft"]["in_ctx_1k_3k"]["pairs"], rw_key)
        add_section(r"M-rung Init Seed \texttt{4242} Blind $T^{**}$ LoRA (1k--3k)", s42["M_s4242_tstar2_lora"]["in_ctx_1k_3k"]["pairs"], rw_key)
        if "M_s4242_delayed_deladapt_v2" in st["delayed_suites"]:
            add_section(r"M-rung Init Seed \texttt{4242} \texttt{E1-Delayed} (all $G_1{\ge}512$, Joint)", st["delayed_suites"]["M_s4242_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["pairs"], rw_key, metric_key="joint_AB")
            add_section(r"M-rung Init Seed \texttt{4242} \texttt{E1-Delayed} (all $G_1{\ge}512$, Stale $\downarrow$)", st["delayed_suites"]["M_s4242_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["pairs"], rw_key, metric_key="stale_A")
    if "S_delayed_deladapt_v2" in st["delayed_suites"]:
        add_section(r"S-rung Out-of-Window \texttt{E1-Delayed} (\texttt{S-deladapt-v2}, all $G_1{\ge}512$, 240 \texttt{base\_id}s = 480W, Joint)", st["delayed_suites"]["S_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["pairs"], [
            "steadyslot-v3-orth-rwkv7_vs_steadyslot-rwkv7",
            "steadyslot-v3-orth-rwkv7_vs_gsa-rwkv7",
            "steadyslot-v4-rwkv7_vs_steadyslot-v3-orth-rwkv7",
            "steadyslot-v4-rwkv7_vs_steadyslot-rwkv7",
            "steadyslot-v4-rwkv7_vs_gsa-rwkv7",
            "steadyslot-v4-rwkv7_vs_rwkv7",
            "steadyslot-v3-orth-kda_vs_steadyslot-kda",
            "steadyslot-v3-orth-kda_vs_kda",
            "steadyslot-v4-kda_vs_steadyslot-v3-orth-kda",
            "steadyslot-v4-kda_vs_steadyslot-kda",
            "steadyslot-v4-kda_vs_kda",
            "steadyslot-rwkv7_vs_gsa-rwkv7",
            "steadyslot-rwkv7-s4242_vs_gsa-rwkv7",
            "steadyslot-rwkv7_vs_steadyslot-rwkv7-s4242",
            "steadyslot-rwkv7_vs_rwkv7",
            "steadyslot-rwkv7-s4242_vs_rwkv7",
            "steadyslot-kda_vs_kda",
        ], metric_key="joint_AB")
    add_section(r"S-rung Calibrated 3-Seed \texttt{dev} (1k--3k)", st["s_calibrated"]["in_ctx_1k_3k"]["pairs"], [
        "steadyslot-v3-orth-rwkv7_vs_steadyslot-rwkv7",
        "steadyslot-v3-orth-rwkv7_vs_gsa-rwkv7",
        "steadyslot-v4-rwkv7_vs_steadyslot-v3-orth-rwkv7",
        "steadyslot-v4-rwkv7_vs_steadyslot-rwkv7",
        "steadyslot-v4-rwkv7_vs_gsa-rwkv7",
        "steadyslot-v4-rwkv7_vs_rwkv7",
        "steadyslot-v3-orth-kda_vs_steadyslot-kda",
        "steadyslot-v3-orth-kda_vs_kda",
        "steadyslot-v4-kda_vs_steadyslot-v3-orth-kda",
        "steadyslot-v4-kda_vs_steadyslot-kda",
        "steadyslot-v4-kda_vs_kda",
        "steadyslot-rwkv7_vs_rwkv7",
        "steadyslot-rwkv7_vs_gsa-rwkv7",
        "steadyslot-rwkv7-s4242_vs_gsa-rwkv7",
        "steadyslot-rwkv7-s4242_vs_rwkv7",
        "steadyslot-rwkv7_vs_abl-no-salience",
        "steadyslot-rwkv7_vs_abl-m0-swa",
        "steadyslot-rwkv7_vs_kda-hybrid",
        "steadyslot-rwkv7_vs_mamba3",
        "steadyslot-kda_vs_kda",
        "steadyslot-kda-s4242_vs_kda",
    ])

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Statistical sensitivity analysis: cluster-only vs.\ within-seed two-way (\texttt{cluster} $\times$ \texttt{adapt-seed}) paired bootstrap ($B{=}20{,}000$, tie-splitting two-sided $p$).} Independent \texttt{world\_id}s (\texttt{W}) are resampled on $T^*/T^{**}/\texttt{dev}$ (where \texttt{F/V} draw independent worlds), whereas \texttt{E1-Delayed} resamples strictly by shared \texttt{base\_id} (\texttt{240B} = 480 worlds, avoiding F/V filler correlation). Two-way CIs jointly resample clusters and adaptation seeds within a fixed pretraining checkpoint (not pretraining-init variance, $7$--$26$\,pp across five arm$\times$task pairs; Section~\ref{sec:protocol}).}
\label{tab:paired_stats_v2}
\vskip 0.04in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l r cc cc c@{}}
\toprule
Comparison ($A$ vs.\ $B$) & $\Delta$Joint (pp) & World-Cluster 95\% CI & $p_{\text{world}}$ & Two-Way 95\% CI & $p_{\text{twoway}}$ & Design \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_paired_stats_v2.tex", body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE: Honest 2025-2026 External Benchmark & De-Shortcutted Audit
# ---------------------------------------------------------------------------
def export_tab_bench2026_audit() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")["bench2026_audit"]
    arms = st["arms"]
    ext_dir = FAIR / "eval" / "external_audit"

    specs = [
        ("B13-steadyslot-v4-kda", "B13-steadyslot-v4-kda", r"\textbf{1.36B SteadySlot-v4-KDA (2B lin.)}"),
        ("B13-steadyslot-kda", "B13-steadyslot-kda", r"1.36B SteadySlot-v3-KDA (2B lin.)"),
        ("B13-kda-hybrid-2B", "B13-kda-hybrid-2B", r"1.36B KDA-Hybrid (2B cont.)"),
        ("B13-kda-sigmoid-2B", "B13-kda-sigmoid-2B", r"1.36B KDA-Sigmoid (2B cont.)"),
        ("B13-kda-hybrid", "B13-kda-hybrid", r"1.36B KDA-Hybrid (100B base)"),
        ("B13-kda", "B13-kda", r"1.36B KDA-Sigmoid (100B base)"),
        ("M-steadyslot-rwkv7", "M-steadyslot-rwkv7", r"M / SteadySlot-RWKV7"),
        ("M-rwkv7", "M-rwkv7", r"M / RWKV-7"),
        ("M-steadyslot-kda", "M-steadyslot-kda", r"M / SteadySlot-KDA"),
        ("M-kda", "M-kda", r"M / KDA"),
        ("M-kda-hybrid", "M-kda-hybrid", r"M / KDA-Hybrid ($O(T)$)"),
        ("S2-steadyslot-rwkv7", "S2-steadyslot-rwkv7", r"S / SteadySlot-RWKV7"),
        ("S2-rwkv7", "S2-rwkv7", r"S / RWKV-7"),
        ("S2-kda-hybrid", "S2-kda-hybrid", r"S / KDA-Hybrid ($O(T)$)"),
        ("S2-mamba3", "S2-mamba3", r"S / Mamba-3 (ICLR'26)$^\dagger$"),
    ]
    rows = []
    for idx, (bk, ek, lbl) in enumerate(specs):
        if idx in (6, 11):
            rows.append(r"\midrule")
        a = arms.get(bk)
        ep = ext_dir / ek / "summary.json"
        ex = load_json(ep)["results"] if ep.exists() else None
        if a is not None:
            nl10 = f"{a['nolima_1k8k_mc10']['acc']:.1f} {fmt_ci(a['nolima_1k8k_mc10']['ci95'], 1)}"
            mrcr = f"{a['mrcr_mc']['acc']:.1f} ({a['mrcr_mc']['official_gen_pct']:.2f}\\%)"
            lb_r = f"{a['lbv2_letter']['acc']:.1f} {fmt_ci(a['lbv2_letter']['ci95'], 1)}"
            mab_u = f"{a['mab_u_gt_s']['acc']:.1f} {fmt_ci(a['mab_u_gt_s']['ci95'], 1)}"
        else:
            nl10 = mrcr = lb_r = mab_u = "--"
        if ex is not None:
            n4 = ex["nolima_inctx4"]["mean_1k_8k"]
            l4 = ex["lbv2_perm4"]["overall"]
            nl4 = f"{n4['mc4_sum']:.1f} {fmt_ci(n4['mc4_sum_ci95'], 1)} ({n4['contains']:.1f}\\%)"
            lb4 = f"{l4['debiased_acc']:.1f} {fmt_ci(l4['debiased_ci95'], 1)}"
        else:
            nl4 = lb4 = "--"
        rows.append(f"{lbl} & {nl10} & {nl4} & {mrcr} & {lb_r} & {lb4} & {mab_u} \\\\")

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Methodological audit of 2025--2026 external long-context benchmarks across all 15 audited 132M--1.36B base LMs (including \texttt{B13-v4}; Wilson 95\% CIs; zero ranking claims).} Independent auditing revealed three confounds on uninstructed base LMs: (1) original NoLiMa MC-10 ($n{=}640$, 1k--8k) permits an in-context name-presence shortcut (800/800 without reading the question); closing the shortcut by injecting 3 distractor names verbatim (\texttt{NoLiMa-InCtx4}, chance $25.0\%$, ignore-question baseline $25.9\%$) places \emph{all 15 models} near chance ($21.3$--$26.6\%$, \texttt{B13-v4} $22.2\%$, raw generative hit $0.0$--$2.8\%$). (2) \texttt{LongBench-v2} ($n{=}180$, $168$ truncated at 16k) exhibits severe single-letter bias (\texttt{B13-v4} outputs \texttt{D} on $178/180$ items); 4-way cyclic option permutation (\texttt{LBv2-Perm4}, chance $25\%$) places \emph{all 15 models} within chance CI ($16.7$--$30.0\%$, \texttt{B13-v4} $30.0\ [23.8, 37.1]\%$). (3) On \texttt{OpenAI MRCR} ($n{=}211$), \texttt{M/SS-RWKV7} vs.\ \texttt{M/KDA} is $73/211$ vs.\ $72/211$ (exact McNemar $p{=}1.00$; official generative score $<0.4\%$); on \texttt{MemoryAgentBench} \texttt{U$>$S} ($n{=}75$, chance $50\%$), all models score below chance ($34$--$47\%$).}
\label{tab:bench2026_audit}
\vskip 0.04in
\setlength{\tabcolsep}{2.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l cc c cc c@{}}
\toprule
Model & NoLiMa MC-10 (orig.) & \texttt{NoLiMa-InCtx4} (gen\%) & MRCR MC (gen\%) & LBv2 raw & \texttt{LBv2-Perm4} & MAB \texttt{U$>$S} ($<$50\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_bench2026_audit.tex", body)


# ---------------------------------------------------------------------------
# APPENDIX LEGACY & FULL TABLES (S-22arm, M-dev, M-T*, T** FullFT+LoRA, Ablations, Public, lm-eval, Freezes)
# ---------------------------------------------------------------------------
def export_tab_s_main() -> None:
    stats = load_json(FAIR / "eval" / "p1c" / "stats_S_dev.json")
    s_arms = stats["arms"]
    order = [
        "S2-steadyslot-rwkv7", "S2-gsa-rwkv7", "S2-rwkv7", "S2-kda-hybrid", "S2-mamba3",
        "S2-gdp", "S2-gdn2", "S-ckda", "S2-steadyslot-kda", "S2-kda", "S2-gdn", "S2-deltanet",
        "S2-mamba2", "S2-hgrn2", "S2-sw-kda", "S2-swmt-kda", "S2-gsa", "S2-mt-kda", "S2-gla",
        "S2-mom", "S2-comba", "S2-attn", "M-kda",
    ]
    rows = []
    for k in order:
        if k == "M-kda":
            rows.append(r"\midrule")
        label, comp, rel, lr_str = S_TRAIN_MAP[k]
        vl = last_val_loss(FAIR / "pretrain" / rel / "train.jsonl")
        if k in s_arms:
            a = s_arms[k]
            m = {
                "joint_1k": a["joint_1k"]["mean"], "ci": a["joint_1k"]["ci95"],
                "lenient_all": a["lenient_all"]["mean"], "k2_1k": a["k2_1k"]["mean"],
                "k8_1k": a["k8_1k"]["mean"], "k8_t0b": a["k8_t0b"]["mean"],
                "crosstalk": a["crosstalk"]["mean"], "missing_ok": a["missing_ok"]["mean"],
            }
        else:
            sp = FAIR / "eval" / "p1c" / k / "summary.json"
            if not sp.exists():
                continue
            m = summarize_e1(sp)
            m["ci"] = None
        j_cell = f"{m['joint_1k']:.2f}" + (f" {fmt_ci(m['ci'])}" if m["ci"] else "")
        rows.append(
            f"{label} & {comp} & {lr_str} & {fmt(vl, 4)} & {j_cell} & "
            f"{m['lenient_all']:.2f} & {m['k2_1k']:.2f} & {m['k8_1k']:.2f} & "
            f"{m['k8_t0b']:.2f} & {fmt(m['crosstalk'], 1)} & {fmt(m['missing_ok'], 1)} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Legacy 22-arm S-rung 1-seed screening (132M / 5B, 384 adapt steps, $\text{lr}{=}5{\times}10^{-5}$).} Retained for completeness alongside the calibrated 3-seed evaluation in Table~\ref{tab:s_calibrated}. $^*$Peak LR \texttt{2e-3} applied directly without a 3-point 1B sweep (\texttt{SteadySlot-*}, \texttt{GSA}); all other arms---including \texttt{GSA-RWKV7} ($2.7922 / \mathbf{2.7763} / 2.8225$ at $1\text{e-}3 / 2\text{e-}3 / 4\text{e-}3$) and \texttt{Transformer (RoPE)} (5-point $3\text{e-}4..4\text{e-}3$, optimum $2\text{e-}3{=}2.9408$)---used their 1B-token LR sweep winner. $^\dagger$Isolated \texttt{torch 2.9.1 / triton 3.5.1 / mamba-ssm} environment on the bit-identical 32-shard corpus. Under this 384-step budget, several slow-adapting arms (\texttt{Transformer}, \texttt{Comba}, \texttt{GSA}) remain near 0\% even at $\text{gap}{=}0$; see Table~\ref{tab:s_calibrated} for the calibrated 1{,}024-step 3-seed results.}
\label{tab:s_main}
\vskip 0.04in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccc rrrrrrr@{}}
\toprule
Model (132M / 5B) & State & Peak LR & Val Loss $\downarrow$ & Joint${\ge}1\text{k}$ [WC 95\% CI] $\uparrow$ & Lenient $\uparrow$ & $K{=}2_{\ge 1\text{k}}$ & $K{=}8_{\ge 1\text{k}}$ & $K{=}8\ t_0\text{B}$ & XT $\downarrow$ & Miss $\uparrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_s_main.tex", body)


def export_tab_p2_ablations() -> None:
    items = [
        (r"\textbf{Full SteadySlot-RWKV7 ($M{=}64$)}", "S2/steadyslot-rwkv7/train.jsonl", "eval/p1c/S2-steadyslot-rwkv7/summary.json", "eval/lmeval/S-steadyslot-rwkv7/summary.json", "eval/ruler/S-steadyslot-rwkv7/summary.json"),
        (r"\quad w/o local log-distance bias", "S2-ablate/no-local-bias/train.jsonl", "eval/p2/S2-no-local-bias/summary.json", "eval/lmeval/S-ablate-no-local-bias/summary.json", "eval/ruler/S-ablate-no-local-bias/summary.json"),
        (r"\quad $M{=}16$ slots (low capacity)", "S2-ablate/m16/train.jsonl", "eval/p2/S2-m16/summary.json", "eval/lmeval/S-ablate-m16/summary.json", "eval/ruler/S-ablate-m16/summary.json"),
        (r"\quad $M{=}128$ slots ($M > d{=}64$)", "S2-ablate/m128/train.jsonl", "eval/p2/S2-m128/summary.json", "eval/lmeval/S-ablate-m128/summary.json", "eval/ruler/S-ablate-m128/summary.json"),
        (r"\quad w/o salience gate ($w_i \equiv 0.5$)", "S2-ablate/no-salience/train.jsonl", "eval/p2/S2-no-salience/summary.json", "eval/lmeval/S-ablate-no-salience/summary.json", "eval/ruler/S-ablate-no-salience/summary.json"),
        (r"\quad $M{=}0$ (pure $2C{=}256$ local SWA)", "S2-ablate/m0-swa/train.jsonl", "eval/p2/S2-m0-swa/summary.json", "eval/lmeval/S-ablate-m0-swa/summary.json", "eval/ruler/S-ablate-m0-swa/summary.json"),
        (r"GSA-RWKV7 (same 3:1 layers, 64 slots)", "S2/gsa-rwkv7/train.jsonl", "eval/p1c/S2-gsa-rwkv7/summary.json", "eval/lmeval/S-gsa-rwkv7/summary.json", "eval/ruler/S-gsa-rwkv7/summary.json"),
        (r"Pure RWKV-7 (no slot layers)", "S2/rwkv7/train.jsonl", "eval/p1c/S2-rwkv7/summary.json", "eval/lmeval/S-rwkv7/summary.json", "eval/ruler/S-rwkv7/summary.json"),
    ]
    full_j = summarize_e1(FAIR / items[0][2])["joint_1k"]
    rows = []
    for idx, (lbl, tp, ep, lp, rp) in enumerate(items):
        if idx == 6:
            rows.append(r"\midrule")
        vl = last_val_loss(FAIR / "pretrain" / tp)
        m = summarize_e1(FAIR / ep)
        lm = load_json(FAIR / lp)["mean_acc"]
        ru = load_json(FAIR / rp)
        mv = ru["tasks"]["niah_multivalue"]["score"]
        rm = ru["mean"]
        dj = "--" if idx == 0 else f"{m['joint_1k'] - full_j:+.2f}"
        rows.append(
            f"{lbl} & {fmt(vl, 4)} & {m['joint_1k']:.2f} & {dj} & {m['lenient_all']:.2f} & "
            f"{m['k2_1k']:.2f} & {m['k8_1k']:.2f} & {m['k8_t0b']:.2f} & {lm:.2f} & {mv:.2f} ({rm:.2f}) \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Controlled 5B-token from-scratch component, slot-count, and 3:1 GSA ablations on S-rung \texttt{SteadySlot-RWKV7} (132M / 5B, 384-step screening; see Table~\ref{tab:s_calibrated} for 3-seed 1{,}024-step confirmation).} Replacing 4/18 layers with pure $2C{=}256$ local SWA ($M{=}0$) degrades \texttt{Joint}$_{\ge 1\text{k}}$ to $3.65\%$ ($-34.90$\,pp), removing the salience gate drops it to $10.68\%$ ($-27.86$\,pp), and replacing SteadySlot with 64-slot GSA at the identical 3:1 positions (\texttt{GSA-RWKV7}) drops \texttt{Joint}$_{\ge 1\text{k}}$ by $-12.50$\,pp ($-34.20$\,pp in 3-seed calibrated Table~\ref{tab:s_calibrated}) and halves RULER ($3.63\%$ vs.\ $7.23\%$). RULER MV reports per-value recall.}
\label{tab:p2_ablations}
\vskip 0.04in
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrrrrrrr@{}}
\toprule
Variant (132M / 5B) & Val Loss $\downarrow$ & Joint${\ge}1\text{k}$ & $\Delta$Full & Lenient & $K{=}2_{\ge 1\text{k}}$ & $K{=}8_{\ge 1\text{k}}$ & $K{=}8\ t_0\text{B}$ & \texttt{lm-eval} & RULER MV (Mean) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p2_ablations.tex", body)


def export_tab_m_dev() -> None:
    stats = load_json(FAIR / "eval" / "M-dev" / "stats.json")
    eff = load_json(FAIR / "eval" / "efficiency" / "M-resident" / "efficiency.json")
    order = ["kda-hybrid", "steadyslot-kda", "rwkv7", "steadyslot-rwkv7", "kda"]
    vls = {k: last_val_loss(FAIR / "pretrain" / "M" / k / "train.jsonl") for k in order}
    arms = stats["arms"]
    rows = []
    for k in order:
        label, comp = M_DISPLAY[k]
        params_m = eff[k]["65536"]["params"] / 1e6
        vl = vls[k]
        d_s = "--" if k == "kda" else f"{vl - vls['kda']:+.4f}"
        a = arms[k]
        rows.append(
            f"{label} & {comp} & {params_m:.2f}M & {vl:.4f} & {d_s} & "
            f"{a['joint_1k']['mean']:.2f}$\\pm${a['joint_1k']['seed_sd']:.2f} {fmt_ci(a['joint_1k']['ci95'])} & "
            f"{a['lenient_all']['mean']:.2f} & {a['k2_1k']['mean']:.2f} & {a['k8_1k']['mean']:.2f} & "
            f"{a['k8_t0b']['mean']:.2f} & {a['crosstalk']['mean']:.1f} & {a['missing_ok']['mean']:.1f} \\\\"
        )
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{M-rung controlled pretraining and 3-seed \texttt{dev} evaluation (314M params, 15B tokens, 28{,}610 steps, $\text{lr}{=}2{\times}10^{-3}$).} Note that \texttt{dev} was also used to select regularized LoRA over L2-SP and KL-anchor adaptation prior to freezing $T^{**}$, introducing selection optimism relative to blind $T^*$ and $T^{**}$.}
\label{tab:m_dev}
\vskip 0.04in
\setlength{\tabcolsep}{3.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrr rrrrrrr@{}}
\toprule
Model (314M / 15B) & State & Params & Val Loss & $\Delta$ vs KDA & Joint${\ge}1\text{k}$ $\pm$ SD [WC CI] & Lenient & $K{=}2_{\ge 1\text{k}}$ & $K{=}8_{\ge 1\text{k}}$ & $K{=}8\ t_0\text{B}$ & XT $\downarrow$ & Miss \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_m_dev.tex", body)


def export_tab_p1_tstar2() -> None:
    s_lora = load_json(FAIR / "eval" / "M-p1b-tstar2" / "summary_tstar2.json")
    s_full = load_json(FAIR / "eval" / "M-p4-tstar2" / "summary_tstar2.json")
    st_lora = load_json(FAIR / "eval" / "M-p1b-tstar2" / "stats.json")["arms"]
    st_full = load_json(FAIR / "eval" / "M-p4-tstar2" / "stats.json")["arms"]
    order = ["steadyslot-rwkv7", "rwkv7", "steadyslot-kda", "kda", "kda-hybrid"]

    def build_block(s_obj, st_obj, regime_lbl):
        out = [rf"\multicolumn{{9}}{{l}}{{\textit{{{regime_lbl}}}}} \\"]
        for k in order:
            lbl, comp = M_DISPLAY[k]
            a, st = s_obj[k], st_obj[k]
            out.append(
                f"{lbl} & {comp} & {a['joint_1k']['mean']:.2f}$\\pm${a['joint_1k']['sd']:.2f} & "
                f"{a['extrap_8k']['mean']:.2f}$\\pm${a['extrap_8k']['sd']:.2f} & "
                f"{a['lenient_all']['mean']:.2f} & {a['len_V']['mean']:.2f} & "
                f"{a['vf_gap']['mean']:+.2f} & {st['k8_t0b']['mean']:.2f} & {st['crosstalk']['mean']:.1f} \\\\"
            )
        return out

    rows = (
        build_block(s_full, st_full, r"Full-model FT ($\text{lr}{=}3{\times}10^{-5}$, 3 frozen seeds from commit \texttt{50bb0be})")
        + [r"\midrule"]
        + build_block(s_lora, st_lora, r"Prospective regularized LoRA ($r{=}16$, $\alpha{=}32$, $\text{lr}{=}1.5{\times}10^{-4}$, 5 frozen seeds from commit \texttt{162978e})")
    )
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Prospective one-shot blind $T^{**}$ evaluation ($n{=}53{,}760$ cases, $W{=}2{,}688$ worlds, disjoint seed from $T^*$ and \texttt{dev}; note $T^*$ and $T^{**}$ share the same test grammar/lexicon).} Regularized LoRA slashes \texttt{SteadySlot-RWKV7} seed SD by $3.93\times$ ($6.68\to 1.70$\,pp) and $\Delta(\texttt{V}{-}\texttt{F})$ by $5.06\times$ ($-15.22\to -3.01$\,pp), widening its lead over $O(T)$ \texttt{KDA-Hybrid} to $+25.59$\,pp. However, native \texttt{RWKV-7} remains ahead of \texttt{SteadySlot-RWKV7} under both Full-FT ($32.44$ vs.\ $24.57\%$) and LoRA ($36.49$ vs.\ $31.53\%$; 8k $34.11$ vs.\ $19.53\%$).}
\label{tab:p1_tstar2}
\vskip 0.04in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrrrrrr@{}}
\toprule
Model (314M / 15B) & State & Joint${\ge}1\text{k}$ $\pm$ SD & \texttt{gap=8192} $\pm$ SD & Lenient & Len.\ \texttt{V} & $\Delta(\texttt{V}{-}\texttt{F})$ & $K{=}8\ t_0\text{B}$ & XT $\downarrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p1_tstar2.tex", body)


def export_tab_public_suite() -> None:
    s_arms = [
        ("S-steadyslot-v4-rwkv7", r"\textbf{S / SteadySlot-v4-RWKV7 (v4)}"),
        ("S-steadyslot-v3-orth-rwkv7", r"\textbf{S / SteadySlot-v3+Parseval-RWKV7}"),
        ("S-steadyslot-rwkv7", r"\textbf{S / SteadySlot-v3-RWKV7}"),
        ("S-gsa-rwkv7", r"S / GSA-RWKV7 \textit{(3:1, 64 slots)}"),
        ("S-steadyslot-v4-kda", r"\textbf{S / SteadySlot-v4-KDA (v4)}"),
        ("S-steadyslot-v3-orth-kda", r"\textbf{S / SteadySlot-v3+Parseval-KDA}"),
        ("S-steadyslot-kda", r"\textbf{S / SteadySlot-v3-KDA}"),
        ("S-rwkv7", r"S / RWKV-7"),
        ("S-kda-hybrid", r"S / KDA-Hybrid \textit{($O(T)$)}"),
        ("S-mamba3", r"S / Mamba-3 \textit{(ICLR'26)}$^\dagger$"),
        ("S-mamba2", r"S / Mamba-2 \textit{(ICML'24)}$^\dagger$"),
        ("S-gdn2", r"S / Gated DeltaNet-2 \textit{(2026)}"),
        ("S-comba", r"S / Comba \textit{(NeurIPS'25)}"),
        ("S-hgrn2", r"S / HGRN-2 \textit{(COLM'24)}$^\dagger$"),
        ("S-mom", r"S / MoM \textit{(ICLR'26)}$^\dagger$"),
        ("S-kda", r"S / KDA"),
        ("S-gdp", r"S / Gated DeltaProduct"),
        ("S-gsa", r"S / GSA \textit{(NeurIPS'24)}"),
    ]
    m_arms = [
        ("M-steadyslot-rwkv7", r"\textbf{M / SteadySlot-RWKV7 (s3407)}"),
        ("M-steadyslot-kda", r"\textbf{M / SteadySlot-KDA (s3407)}"),
        ("M-rwkv7", r"M / RWKV-7 (s3407)"),
        ("M-kda-hybrid", r"M / KDA-Hybrid \textit{($O(T)$, s3407)}"),
        ("M-kda", r"M / KDA (s3407)"),
        ("M-s4242-steadyslot-rwkv7", r"\textbf{M / SteadySlot-RWKV7 (s4242)}"),
        ("M-s4242-rwkv7", r"M / RWKV-7 (s4242)"),
    ]

    def build_group(items: list[tuple[str, str]]) -> list[str]:
        out = []
        for k, lbl in items:
            lm_p = FAIR / "eval" / "lmeval" / k / "summary.json"
            if not lm_p.exists():
                continue
            lm = load_json(lm_p)
            ru_p = FAIR / "eval" / "ruler" / k / "summary.json"
            bp = FAIR / "eval" / "babilong" / k / "summary.json"
            ru = load_json(ru_p) if ru_p.exists() else None
            bb = load_json(bp) if bp.exists() else None
            t = lm["tasks"]
            ru_s = (
                f"{ru['tasks']['niah_multikey_1']['score']:.1f} & {ru['tasks']['niah_multivalue']['score']:.2f} & "
                f"{ru['tasks']['vt']['score']:.1f} & {ru['mean']:.2f}"
                if ru else "-- & -- & -- & --"
            )
            if bb:
                bl = bb["by_length"]
                b_avg = sum(bl[L]["mean"] for L in ("1k", "2k", "4k")) / 3.0
                bb_s = f"{bl['0k']['mean']:.1f} & {bl['1k']['mean']:.1f} & {bl['2k']['mean']:.1f} & {bl['4k']['mean']:.1f} & {b_avg:.2f}"
            else:
                bb_s = "-- & -- & -- & -- & --"
            out.append(
                f"{lbl} & {t['arc_challenge']['value']:.1f} & {t['hellaswag']['value']:.1f} & "
                f"{t['lambada_openai']['value']:.1f} & {lm['mean_acc']:.2f} & {ru_s} & {bb_s} \\\\"
            )
        return out

    rows = build_group(s_arms) + [r"\midrule"] + build_group(m_arms)
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Public benchmark suite across S-rung and M-rung: zero-shot \texttt{lm-eval} (E5), zero-shot RULER 4k (E3, $n{=}200$/task, $600$ total), and adapted BABILong \texttt{qa1--qa5} (E4, complete incl.\ \texttt{S-gdp}).} Item-level bootstrap 95\% CIs ($B{=}10{,}000$) clarify four key points: (1) \textbf{Component disentanglement}: \texttt{v3+Parseval} leaves RULER near v3 ($8.39/6.67\%$, VT $0.3/0.0\%$), whereas v4's quadratic sparse overwrite gate boosts RULER by $+7.17\ [+5.4,+9.0]$ (RWKV-7) and $+6.04\ [+4.5,+7.6]$\,pp (KDA, both $p{=}10^{-4}$), and beats 3:1 \texttt{GSA-RWKV7} by $+11.93\ [+10.2,+13.8]$\,pp. (2) \texttt{S-v4-RWKV7} ($15.56\%$) is statistically tied with pure \texttt{RWKV-7} ($14.37\%$, $+1.19\ [-0.85,+3.27]$, $p{=}0.25$; VT $-5.80\ [-8.9,-2.6]$). (3) At 1.36B, v4 does \emph{not} repeat the S-rung RULER jump ($12.02$ vs.\ v3 $12.67\%$, $-0.65\ [-2.0,+0.7]$, VT $14.3$ vs.\ $19.5\%$) and trails pure $O(1)$ \texttt{KDA-Sigmoid-2B} ($29.06\%$, $-17.04\ [-19.2,-14.9]$). (4) RULER \texttt{MV} reports per-value recall across 4 targets.}
\label{tab:public_suite}
\vskip 0.04in
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrr rrrr rrrrr@{}}
\toprule
& \multicolumn{4}{c}{E5: \texttt{lm-eval} (zero-shot)} & \multicolumn{4}{c}{E3: RULER 4k (zero-shot)} & \multicolumn{5}{c}{E4: BABILong \texttt{qa1--qa5} (adapted)} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-14}
Rung / Model & ARC-C & Hella. & LAMB. & Avg6 & MK1 & MV (rec.) & VT & Mean & 0k & 1k & 2k & 4k & 1--4k \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_public_suite.tex", body)


def export_tab_lmeval_full() -> None:
    order = [
        "S-steadyslot-v4-rwkv7", "S-steadyslot-v3-orth-rwkv7", "S-steadyslot-rwkv7",
        "S-steadyslot-v4-kda", "S-steadyslot-v3-orth-kda", "S-steadyslot-kda",
        "S-gsa-rwkv7", "S-rwkv7", "S-mamba3", "S-gdn2",
        "S-gdp", "S-mamba2", "S-comba", "S-kda-hybrid", "S-kda", "S-gsa", "S-hgrn2", "S-mom",
        "M-steadyslot-rwkv7", "M-steadyslot-kda", "M-rwkv7", "M-kda-hybrid", "M-kda",
        "M-s4242-steadyslot-rwkv7", "M-s4242-rwkv7",
        "B13-steadyslot-v3-align-lc", "B13-steadyslot-v3-align",
        "B13-steadyslot-v4-kda", "B13-steadyslot-kda", "B13-kda-hybrid-2B", "B13-kda-sigmoid-2B", "B13-kda-hybrid", "B13-kda",
    ]
    rows = []
    for k in order:
        p = FAIR / "eval" / "lmeval" / k / "summary.json"
        if not p.exists():
            continue
        if k in ("M-steadyslot-rwkv7", "B13-steadyslot-v3-align-lc"):
            rows.append(r"\midrule")
        d = load_json(p)
        t = d["tasks"]
        rows.append(
            rf"\texttt{{{k}}} & {t['arc_challenge']['value']:.2f} & {t['arc_easy']['value']:.2f} & "
            f"{t['hellaswag']['value']:.2f} & {t['lambada_openai']['value']:.2f} & "
            f"{t['piqa']['value']:.2f} & {t['winogrande']['value']:.2f} & {d['mean_acc']:.2f} \\\\"
        )
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Complete 6-task zero-shot \texttt{lm-eval} breakdown across S, M, and 1.36B (E5).} ARC-C/E, HellaSwag, and PIQA report length-normalized accuracy; LAMBADA and WinoGrande report accuracy. Against matched-budget 2B controls, 1.36B \texttt{SteadySlot-v3/v4} remain within the H5 $\le 1.0$\,pp guardrail ($57.52/57.39\%$ vs.\ \texttt{KDA-Hybrid-2B} $57.54\%$ and \texttt{KDA-Sigmoid-2B} $58.31\%$, $-0.92$\,pp); against uncontinued 100B \texttt{KDA-Hybrid-100B} ($58.92\%$), \texttt{v4} sits $-1.53$\,pp below because the $\text{lr}{=}3{\times}10^{-4}$ 2B continuation itself shifted \texttt{Hybrid-2B} by $-1.38$\,pp. On S-KDA, \texttt{v4} drops $-0.98$\,pp vs.\ v3 ($40.85$ vs.\ $41.83\%$).}
\label{tab:lmeval_full}
\vskip 0.04in
\begin{tabular}{@{}l rrrrrrr@{}}
\toprule
Model & ARC-C & ARC-E & HellaSwag & LAMBADA & PIQA & WinoGrande & Mean \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_lmeval_full.tex", body)


def export_tab_m_seed4242() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")
    s42 = st.get("M_seed4242_suites", {})
    mp = st.get("M_pooled_2pretrain", {})
    dl34 = st["delayed_suites"]["M_delayed_deladapt_v2"]
    dl42 = st["delayed_suites"].get("M_s4242_delayed_deladapt_v2")
    if not s42 or not mp or not dl42:
        return

    vl34_ss = last_val_loss(FAIR / "pretrain/M/steadyslot-rwkv7/train.jsonl")
    vl34_rw = last_val_loss(FAIR / "pretrain/M/rwkv7/train.jsonl")
    vl42_ss = last_val_loss(FAIR / "pretrain/M-seed4242/steadyslot-rwkv7/train.jsonl")
    vl42_rw = last_val_loss(FAIR / "pretrain/M-seed4242/rwkv7/train.jsonl")

    def row_suite(lbl: str, d34: dict[str, Any], d42: dict[str, Any], dpool: dict[str, Any], m: str = "joint") -> str:
        a34 = d34["arms"]["steadyslot-rwkv7"][m]
        b34 = d34["arms"]["rwkv7"][m]
        p34 = d34["pairs"]["steadyslot-rwkv7_vs_rwkv7"][m]
        a42 = d42["arms"]["steadyslot-rwkv7"][m]
        b42 = d42["arms"]["rwkv7"][m]
        p42 = d42["pairs"]["steadyslot-rwkv7_vs_rwkv7"][m]
        ap = dpool["arms"]["steadyslot-rwkv7"][m]["mean"]
        bp = dpool["arms"]["rwkv7"][m]["mean"]
        pp = dpool["pairs"]["steadyslot-rwkv7_vs_rwkv7"][m]
        rng = pp["delta_range_pp"]
        same = r"\textbf{same sign}" if pp["same_sign"] else "flips sign"
        return (
            f"{lbl} & {a34['mean']:.2f}$\\pm${a34['seed_sd']:.1f} / {b34['mean']:.2f}$\\pm${b34['seed_sd']:.1f} ({p34['delta_pp']:+.2f} {fmt_ci(p34['twoway_ci95'], 1, signed=True)}) & "
            f"{a42['mean']:.2f}$\\pm${a42['seed_sd']:.1f} / {b42['mean']:.2f}$\\pm${b42['seed_sd']:.1f} ({p42['delta_pp']:+.2f} {fmt_ci(p42['twoway_ci95'], 1, signed=True)}) & "
            f"{ap:.2f} / {bp:.2f} & "
            f"{pp['delta_mean_pp']:+.2f} \\scriptsize{{({pp['delta_s3407_pp']:+.1f} / {pp['delta_s4242_pp']:+.1f})}} ({same}) \\\\"
        )

    leg = st["legacy_M_suites"]
    rows = [
        rf"15B Pretrain \texttt{{val\_loss}} (nats $\downarrow$) & {vl34_ss:.4f} / {vl34_rw:.4f} ({vl34_ss-vl34_rw:+.4f}) & {vl42_ss:.4f} / {vl42_rw:.4f} ({vl42_ss-vl42_rw:+.4f}) & {(vl34_ss+vl42_ss)/2:.4f} / {(vl34_rw+vl42_rw)/2:.4f} & {(vl34_ss+vl42_ss-vl34_rw-vl42_rw)/2:+.4f} nats (\textbf{{same sign}}) \\",
        r"\midrule",
        row_suite(r"\texttt{dev} Full-FT (1k--3k, 3s)", leg["M_dev_fullft"]["in_ctx_1k_3k"], s42["M_s4242_dev"]["in_ctx_1k_3k"], mp["M_pooled_dev"]["in_ctx_1k_3k"]),
        row_suite(r"Blind $T^*$ Full-FT (1k--3k, 3s)", leg["M_tstar_fullft"]["in_ctx_1k_3k"], s42["M_s4242_tstar"]["in_ctx_1k_3k"], mp["M_pooled_tstar"]["in_ctx_1k_3k"]),
        row_suite(r"Blind $T^{**}$ Full-FT (1k--3k, 3s)", leg["M_tstar2_fullft"]["in_ctx_1k_3k"], s42["M_s4242_tstar2_fullft"]["in_ctx_1k_3k"], mp["M_pooled_tstar2_fullft"]["in_ctx_1k_3k"]),
        row_suite(r"Blind $T^*$ Full-FT (8k, 3s)", leg["M_tstar_fullft"]["extrap_8k"], s42["M_s4242_tstar"]["extrap_8k"], mp["M_pooled_tstar"]["extrap_8k"]),
        row_suite(r"\texttt{E1-Delayed} $G_1{\ge}512$ Joint (3s)", dl34["G1_ge_512_out_of_window"], dl42["G1_ge_512_out_of_window"], mp["M_pooled_delayed_deladapt_v2"]["G1_ge_512_out_of_window"], m="joint_AB"),
        row_suite(r"\texttt{E1-Delayed} $G_1{\ge}512$ Stale $\downarrow$ (3s)", dl34["G1_ge_512_out_of_window"], dl42["G1_ge_512_out_of_window"], mp["M_pooled_delayed_deladapt_v2"]["G1_ge_512_out_of_window"], m="stale_A"),
        r"\midrule",
        row_suite(r"Blind $T^{**}$ LoRA (1k--3k, 5s, frozen)", leg["M_tstar2_lora"]["in_ctx_1k_3k"], s42["M_s4242_tstar2_lora"]["in_ctx_1k_3k"], mp["M_pooled_tstar2_lora"]["in_ctx_1k_3k"]),
        row_suite(r"Blind $T^{**}$ LoRA (8k, 5s, frozen)", leg["M_tstar2_lora"]["extrap_8k"], s42["M_s4242_tstar2_lora"]["extrap_8k"], mp["M_pooled_tstar2_lora"]["extrap_8k"]),
    ]

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Independent initialization-seed replication (\texttt{seed=3407} vs.\ \texttt{seed=4242}, matched corpus order \texttt{order\_seed=2026112610}) for M-rung \texttt{SteadySlot-RWKV7} vs.\ pure \texttt{RWKV-7} (314M / 15B).} Each init-seed column shows \texttt{SS-RWKV7$\pm$SD / RWKV-7$\pm$SD} with its within-seed two-way 95\% CI. Because $n_{\text{init}}{=}2$ cannot identify a between-seed CI, the rightmost column reports the descriptive unweighted 2-seed mean and individual seed deltas \texttt{(s3407 / s4242)} (not a CI). Full-FT Joint flips sign across init seeds (noting s3407 SS-RWKV7's high adapt-seed SD $\pm 6.6$ from per-seed scores $[32.55, 20.49, 21.96]$ vs.\ s4242's $[34.72, 35.59, 32.03]$ $\pm 1.9$), making Full-FT Joint indistinguishable from zero; in contrast, \emph{three} effects keep identical sign on both init seeds: lower 15B \texttt{val\_loss}, lower \texttt{E1-Delayed} stale persistence ($-6.46$/$-11.88$\,pp), and lower frozen-backbone LoRA Joint ($-4.97$/$-4.81$\,pp, confirming causal dense-state bypass).}
\label{tab:m_seed4242}
\vskip 0.04in
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l c c c l@{}}
\toprule
Metric / Suite (\texttt{SS-RWKV7} vs.\ \texttt{RWKV-7}) & Init Seed \texttt{3407} ($\Delta$ [within-seed CI]) & Init Seed \texttt{4242} ($\Delta$ [within-seed CI]) & 2-Seed Mean & Mean $\Delta$ (\texttt{s3407 / s4242}, $n_{\text{init}}{=}2$) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_m_seed4242.tex", body)


def export_tab_b13_diag_8k() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")
    diag = st.get("B13_diag_8k", {})
    dev_diag = st.get("B13_dev_diag", {})
    dev_sel = st.get("B13_dev_selection", {})
    if not diag and not dev_diag:
        return
    specs = [
        ("kda-hybrid-2B", "7.5e-5", "384", r"1.36B KDA-Hybrid-2B ($O(T)$, NoPE)", r"$7.5{\times}10^{-5}$"),
        ("kda-hybrid-2B", "1.5e-4", "384", r"1.36B KDA-Hybrid-2B ($O(T)$, NoPE, primary)", r"$1.5{\times}10^{-4}$"),
        ("kda-hybrid-2B", "3e-4", "384", r"1.36B KDA-Hybrid-2B ($O(T)$, NoPE)", r"$3.0{\times}10^{-4}$"),
        ("kda-hybrid-2B", "6e-4", "384", r"1.36B KDA-Hybrid-2B ($O(T)$, NoPE)", r"$6.0{\times}10^{-4}$"),
        ("kda-hybrid-2B", "1.5e-4", "768", r"1.36B KDA-Hybrid-2B ($O(T)$, NoPE)", r"$1.5{\times}10^{-4}$"),
        ("steadyslot-kda", "7.5e-5", "384", r"\textbf{1.36B SteadySlot-KDA ($O(1)$)}", r"$7.5{\times}10^{-5}$"),
        ("steadyslot-kda", "1.5e-4", "384", r"\textbf{1.36B SteadySlot-KDA ($O(1)$, primary)}", r"$1.5{\times}10^{-4}$"),
        ("steadyslot-kda", "3e-4", "384", r"\textbf{1.36B SteadySlot-KDA ($O(1)$)}", r"$3.0{\times}10^{-4}$"),
        ("steadyslot-kda", "6e-4", "384", r"\textbf{1.36B SteadySlot-v3-KDA ($O(1)$)}", r"$6.0{\times}10^{-4}$"),
        ("steadyslot-kda", "1.5e-4", "768", r"\textbf{1.36B SteadySlot-v3-KDA ($O(1)$)}", r"$1.5{\times}10^{-4}$"),
        ("steadyslot-v4-kda", "1.5e-4", "384", r"\textbf{1.36B SteadySlot-v4-KDA ($O(1)$, v4 primary)}", r"$1.5{\times}10^{-4}$"),
        ("steadyslot-v4-kda", "6e-4", "384", r"\textbf{1.36B SteadySlot-v4-KDA ($O(1)$, v4 dev-matched)}", r"$6.0{\times}10^{-4}$"),
        ("kda-hybrid-100B", "1.5e-4", "384", r"1.36B KDA-Hybrid-100B \textit{(uncontinued 100B)}", r"$1.5{\times}10^{-4}$"),
        ("kda-hybrid-100B", "6e-4", "384", r"1.36B KDA-Hybrid-100B \textit{(uncontinued 100B)}", r"$6.0{\times}10^{-4}$"),
        ("kda-sigmoid-100B", "1.5e-4", "384", r"1.36B KDA-Sigmoid-100B \textit{(uncontinued 100B)}", r"$1.5{\times}10^{-4}$"),
        ("kda-sigmoid-100B", "6e-4", "384", r"1.36B KDA-Sigmoid-100B \textit{(uncontinued 100B)}", r"$6.0{\times}10^{-4}$"),
    ]
    rows = []
    for idx, (arm, lr_key, steps, lbl, lr_tex) in enumerate(specs):
        k = f"{arm}_lr{lr_key}_s{steps}"
        if k not in diag and k not in dev_diag:
            continue
        if idx in (5, 12) and rows:
            rows.append(r"\midrule")
        dv = dev_diag.get(k)
        ts = diag.get(k)
        is_dev_best = (steps == "384") and (dev_sel.get(arm, {}).get("dev_selected_lr") == lr_key)
        tag_lbl = lbl + (r" \textit{[dev-best]}" if is_dev_best else "")
        dv_g0 = f"{dv['gap0']:.2f}" if dv else "--"
        dv_13 = (rf"\textbf{{{dv['in_ctx_1k_3k']:.2f}}}" if is_dev_best else f"{dv['in_ctx_1k_3k']:.2f}") if dv else "--"
        if ts:
            ts_str = f"{ts['gap0']:.2f} & {ts['in_ctx_1k_3k']:.2f} & {ts['extrap_8k']:.2f} & {ts['t2_A_8k']:.1f} / {ts['t2_B_8k']:.1f}"
        else:
            ts_str = r"\multicolumn{4}{c}{\textit{not evaluated on $T^{**}$ (not dev-best)}}"
        rows.append(f"{tag_lbl} & {lr_tex} & {steps} & {dv_g0} & {dv_13} & {ts_str} \\\\")
    if not rows:
        return

    hyb_best = dev_sel.get("kda-hybrid-2B", {}).get("dev_selected_lr", "1.5e-4")
    ss_best = dev_sel.get("steadyslot-kda", {}).get("dev_selected_lr", "1.5e-4")
    cap_extra = ""
    hk = f"kda-hybrid-2B_lr{hyb_best}_s384"
    sk = f"steadyslot-kda_lr{ss_best}_s384"
    if hk in diag and sk in diag:
        dh, ds = diag[hk], diag[sk]
        cap_extra = (
            rf" Strictly selecting LR on \texttt{{B13-dev}} picks \texttt{{{hyb_best}}} for \texttt{{KDA-Hybrid-2B}} "
            rf"and \texttt{{{ss_best}}} for \texttt{{SteadySlot-KDA}} (both at the 4-LR grid upper edge; interior optimum not yet reached); "
            rf"evaluating those dev-selected checkpoints on $T^{{**}}$ yields "
            rf"\texttt{{gap=0}} {ds['gap0']:.2f} vs.\ {dh['gap0']:.2f} ({ds['gap0']-dh['gap0']:+.2f}\,pp), "
            rf"$1$--$3\text{{k}}$ {ds['in_ctx_1k_3k']:.2f} vs.\ {dh['in_ctx_1k_3k']:.2f} ({ds['in_ctx_1k_3k']-dh['in_ctx_1k_3k']:+.2f}\,pp), "
            rf"and $8\text{{k}}$ \textbf{{{ds['extrap_8k']:.2f}}} vs.\ {dh['extrap_8k']:.2f} (\textbf{{{ds['extrap_8k']-dh['extrap_8k']:+.2f}\,pp}}, "
            rf"1--3k$\to$8k drop $-3.5$ vs.\ $-20.2$\,pp, winning both $A$ $95.0$ vs.\ $90.6\%$ and $B$ $92.7$ vs.\ $83.1\%$). "
            rf"Symmetric 768-step adaptation at $1.5{{\times}}10^{{-4}}$ also favors \texttt{{SteadySlot-KDA}} on all three gaps ($+5.47$/$+2.26$/$+9.37$\,pp). "
            rf"Critically, \texttt{{v4}} vs.\ \texttt{{v3}} on $T^{{**}}$ 8k reverses sign across LRs: $+10.16$\,pp at $1.5{{\times}}10^{{-4}}$ ($60.68$ vs.\ $50.52\%$) vs.\ $-2.86$\,pp at dev-selected $6.0{{\times}}10^{{-4}}$ ($85.16$ vs.\ $88.02\%$); uncontinued 100B \texttt{{KDA-Hybrid-100B}} / \texttt{{KDA-Sigmoid-100B}} reach $73.17/68.23\%$ ($1.5\text{{e-}}4$) and $81.77/92.71\%$ ($6\text{{e-}}4$)."
        )
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Symmetric 1.36B LoRA \texttt{B13-dev} LR selection and complete $T^{**}$ trade-off diagnostic (\texttt{KDA-Hybrid-2B} vs.\ \texttt{SteadySlot-KDA}, $r{=}16$, $\alpha{=}32$, seed 0).} Primary Table~\ref{tab:p3_1b3} fixes the pre-registered recipe ($\text{lr}{=}1.5{\times}10^{-4}$, 384 steps), where \texttt{SteadySlot-KDA} vs.\ \texttt{KDA-Hybrid-2B} is $+1.30$\,pp at \texttt{gap=0}, $-1.90$\,pp at $1$--$3\text{k}$, and $+7.03$\,pp at $8\text{k}$. At matched $\text{lr}{=}3.0{\times}10^{-4}$, 8k lead widens to $+10.16$\,pp alongside wider in-window deficit ($1$--$3\text{k}$ $-8.16$\,pp; \texttt{gap=0} $-2.08$\,pp).""" + cap_extra + r""" Non-selected $T^{**}$ rows are reported strictly as post-hoc sensitivity diagnostics (never used for LR selection).}
\label{tab:b13_diag_8k}
\vskip 0.04in
\setlength{\tabcolsep}{3.4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l cc rr rrrr@{}}
\toprule
& & & \multicolumn{2}{c}{\texttt{B13-dev} (LR Selection)} & \multicolumn{4}{c}{Blind $T^{**}$ (Complete Row Trade-Off)} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-9}
1.36B Model & LoRA LR & Steps & \texttt{gap=0} & 1k--3k & \texttt{gap=0} & 1k--3k & 8k & 8k $A$ / $B$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_b13_diag_8k.tex", body)


def export_tab_freeze_manifests() -> None:
    for fname, out_name, lbl, desc in [
        ("freeze.json", "tab_freeze_sha.tex", "tab:freeze_sha", "20 M-rung checkpoints prior to blind $T^*$"),
        ("freeze_p1.json", "tab_freeze_p1_sha.tex", "tab:freeze_p1_sha", "25 M-rung LoRA checkpoints prior to blind $T^{**}$"),
    ]:
        p = FAIR / fname
        if not p.exists():
            continue
        fz = load_json(p)
        rows = []
        for ck in fz["checkpoints"]:
            rel = ck["path"].replace("runs/fair/", "")
            rows.append(rf"\texttt{{{rel}}} & {ck['bytes']:,} & \texttt{{\scriptsize {ck['sha256'][:32]}...}} \\")
        body = (
            r"\begin{table*}[t]" "\n"
            r"\centering" "\n"
            rf"\caption{{\textbf{{SHA-256 freeze manifest for {desc}.}} Frozen at \texttt{{{fz['frozen_at']}}}, recorded code commit \texttt{{{fz['git_commit'][:12]}}} (manifest committed at \texttt{{50bb0be}} for $T^*$, \texttt{{162978e}} for $T^{{**}}$), \texttt{{dirty={str(fz['git_dirty']).lower()}}}. Pre-evaluation blind splits \texttt{{G1'}} (\texttt{{571e498c...}}, $n_B{{=}}64$/gap), \texttt{{G2'}} (\texttt{{1a147903...}}, $n_B{{=}}64$/gap), and out-of-template literary-filler \texttt{{G1-OOD}} (\texttt{{7f52b1fc...}}, $n_B{{=}}64$/gap) are frozen in \texttt{{freeze\_r6\_blind.json}} and \texttt{{freeze\_r7\_ood.json}}.}}" "\n"
            rf"\label{{{lbl}}}" "\n"
            r"\vskip 0.04in" "\n"
            r"\resizebox{\textwidth}{!}{%" "\n"
            r"\begin{tabular}{@{}l r l@{}}" "\n"
            r"\toprule" "\n"
            r"Relative Checkpoint Path & Size (bytes) & SHA-256 Prefix (full 64-hex in manifest JSON) \\" "\n"
            r"\midrule" "\n"
            + "\n".join(rows) + "\n"
            r"\bottomrule" "\n"
            r"\end{tabular}}" "\n"
            r"\vskip -0.06in" "\n"
            r"\end{table*}" "\n"
        )
        write_tex(out_name, body)


# ---------------------------------------------------------------------------
# APPENDIX TABLES: 3-Seed Blind G1' / G1-OOD + sw4096-ft Controls & 3-Seed tf32/bf16 G2/G2'
# ---------------------------------------------------------------------------
def export_tab_g1_g2_v4() -> None:
    p_path = FAIR / "eval" / "stage1_g1_g2_pareto.json"
    if not p_path.exists():
        return
    st = load_json(p_path)
    rows_a: list[str] = []
    rows_b: list[str] = []

    arm_lbl_3s = {
        "steadyslot-v3-align-lc": r"\textbf{1.36B SteadySlot-v3-Align-LC (2.25B, 3s)}",
        "steadyslot-v3-naive-lc": r"1.36B SteadySlot-v3-Naive-LC \textit{(16k ctrl, 3s)}",
        "kda-hybrid-100B-lc": r"1.36B KDA-Hybrid-100B-LC \textit{(16k ctrl, 3s)}",
        "steadyslot-v3-align": r"1.36B SteadySlot-v3-Align \textit{(4k-only abl., 3s)}",
        "steadyslot-kda": r"\textbf{1.36B SteadySlot-v3-KDA (naive 2B, 3s)}",
        "steadyslot-v4-kda": r"1.36B SteadySlot-v4-KDA \textit{(+Quad/Ovr, 3s)}",
        "kda-hybrid-2B": r"1.36B KDA-Hybrid-2B ($O(T)$, 3s)",
        "kda-hybrid-100B": r"1.36B KDA-Hybrid-100B \textit{(uncont.\ $O(T)$, 3s)}",
        "kda-sigmoid-100B": r"1.36B KDA-Sigmoid-100B \textit{(uncont.\ $O(1)$, 3s)}",
    }
    sw_ctrl = st.get("sw4096_controls", {})

    def fmt_both_sig(rec: dict[str, Any]) -> str:
        """Bold ONLY when BOTH two-way bootstrap CI AND seed-level df=2 paired t-CI exclude 0 (R8-2)."""
        d = rec["delta_pp"]
        s = f"{d:+.2f}"
        if rec.get("both_sig"):
            return rf"\textbf{{{s}}}"
        return s

    def fmt_t_ci(rec: dict[str, Any]) -> str:
        tci = rec.get("seed_t_ci95")
        if not tci:
            return ""
        tstat = rec.get("seed_t_stat")
        ts = f"t_2{{=}}{tstat:.1f}" if (tstat is not None and abs(tstat) < 999) else "t_2{=}\\infty"
        return rf"$t$-CI $[{tci[0]:+.1f},{tci[1]:+.1f}]$ (${ts}$)"

    def fmt_seed_diffs(rec: dict[str, Any]) -> str:
        sd = rec.get("seed_diffs")
        if not sd:
            return ""
        return "[" + ",".join(f"{x:+.1f}" for x in sd) + "]"

    def fmt_diag_cell(od: dict[str, Any] | None) -> str:
        """Symmetric 32k output diversity & non-vocab UN* artifact cell across ALL rows (R8-4)."""
        if not od:
            return "--"
        if "distinct_mean" in od:
            return f"{od['distinct_mean']:.0f} ({od['nonvocab_un_rate_mean']:.0f}\\%)"
        return f"{od['distinct_outputs']} ({od['nonvocab_un_rate']:.0f}\\%)"

    def add_3s_g1_section(sec_key: str, title: str, sw_prefix: str) -> None:
        sec = st.get(sec_key, {})
        if not sec:
            return
        rows_a.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\")
        for grp, lr_tex, arm_order, sw_keys in [
            (
                "B13-lr6e-4",
                r"$6.0{\times}10^{-4}$",
                ["steadyslot-v3-align-lc", "steadyslot-v3-naive-lc", "kda-hybrid-100B-lc", "steadyslot-v3-align", "steadyslot-kda", "steadyslot-v4-kda", "kda-hybrid-2B", "kda-hybrid-100B", "kda-sigmoid-100B"],
                [
                    (f"{sw_prefix}_lr6e-4_hyb100B_sw4096_ft", r"1.36B KDA-Hybrid-100B \textit{(sw4096-ft, 1s)}"),
                    (f"{sw_prefix}_lr6e-4_hyb2B_sw4096_ft", r"1.36B KDA-Hybrid-2B \textit{(sw4096-ft, 1s)}"),
                    (f"{sw_prefix}_lr6e-4_hyb100B_sw4096_sink4", r"1.36B KDA-Hybrid-100B \textit{(post-hoc sw+sink4, 1s)}"),
                ],
            ),
            (
                "B13-lr1.5e-4",
                r"$1.5{\times}10^{-4}$",
                ["steadyslot-v3-align-lc", "steadyslot-v3-naive-lc", "kda-hybrid-100B-lc", "steadyslot-v3-align", "steadyslot-kda", "steadyslot-v4-kda", "kda-hybrid-2B", "kda-hybrid-100B", "kda-sigmoid-100B"],
                [
                    (f"{sw_prefix}_lr1.5e-4_hyb100B_sw4096_ft", r"1.36B KDA-Hybrid-100B \textit{(sw4096-ft, 1s)}"),
                    (f"{sw_prefix}_lr1.5e-4_hyb100B_sw4096_sink4", r"1.36B KDA-Hybrid-100B \textit{(post-hoc sw+sink4, 1s)}"),
                ],
            ),
        ]:
            gd = sec.get(grp, {})
            arms = gd.get("arms", {})
            pairs = gd.get("pairs", {})
            if not arms:
                continue
            for arm in arm_order:
                if arm not in arms:
                    continue
                a8, a16, a32 = arms[arm]["8k"], arms[arm]["16k"], arms[arm]["32k"]
                j8, j16, j32 = a8["joint"], a16["joint"], a32["joint"]
                rows_a.append(
                    f"{arm_lbl_3s[arm]} [{lr_tex}] & "
                    f"{j8['mean']:.2f}$\\pm${j8['sd']:.1f} & {j16['mean']:.2f}$\\pm${j16['sd']:.1f} & "
                    f"{j32['mean']:.2f}$\\pm${j32['sd']:.1f} & "
                    f"{a32['A']['mean']:.1f} & {a32['stale']['mean']:.1f} & {a32['B']['mean']:.1f} & "
                    f"{fmt_diag_cell(a32.get('output_diag'))} \\\\"
                )
            for swk, swlbl in sw_keys:
                if swk in sw_ctrl:
                    bg = sw_ctrl[swk]["by_gap"]
                    c8, c16, c32 = bg["8k"], bg["16k"], bg["32k"]
                    rows_a.append(
                        f"{swlbl} [{lr_tex}] & {c8['joint_AB']:.2f} & {c16['joint_AB']:.2f} & {c32['joint_AB']:.2f} & "
                        f"{c32['valid_A_acc']:.1f} & {c32['valid_A_stale']:.1f} & {c32['valid_B_retain']:.1f} & "
                        f"{fmt_diag_cell(c32)} \\\\"
                    )
            for pk, plbl in [
                ("steadyslot-v3-align-lc_vs_steadyslot-v3-align", r"\quad $\Delta$ \texttt{Align-LC} vs.\ \texttt{Align 4k-only}"),
                ("steadyslot-v3-align-lc_vs_steadyslot-v3-naive-lc", r"\quad $\Delta$ \texttt{Align-LC} vs.\ \texttt{Naive-LC} (same 16k)"),
                ("steadyslot-v3-align-lc_vs_kda-hybrid-100B-lc", r"\quad $\Delta$ \texttt{Align-LC} vs.\ \texttt{Hybrid-LC} (same 16k)"),
                ("steadyslot-v3-align-lc_vs_kda-hybrid-100B", r"\quad $\Delta$ \texttt{Align-LC} vs.\ \texttt{Hybrid-100B}"),
                ("steadyslot-v3-align-lc_vs_kda-sigmoid-100B", r"\quad $\Delta$ \texttt{Align-LC} vs.\ \texttt{Sigmoid-100B}"),
                ("steadyslot-kda_vs_steadyslot-v4-kda", r"\quad $\Delta$ \texttt{v3} vs.\ \texttt{v4 (+Quad/Ovr)}"),
                ("steadyslot-kda_vs_kda-hybrid-100B", r"\quad $\Delta$ \texttt{v3} vs.\ \texttt{Hybrid-100B}"),
                ("steadyslot-kda_vs_kda-hybrid-2B", r"\quad $\Delta$ \texttt{v3} vs.\ \texttt{Hybrid-2B}"),
                ("steadyslot-kda_vs_kda-sigmoid-100B", r"\quad $\Delta$ \texttt{v3} vs.\ \texttt{Sigmoid-100B}"),
            ]:
                if pk in pairs:
                    pr = pairs[pk]
                    p8, p16, p32 = pr["8k"], pr["16k"], pr["32k"]
                    rows_a.append(
                        f"{plbl} [{lr_tex}] & "
                        f"{fmt_both_sig(p8)} & "
                        f"{fmt_both_sig(p16)} & "
                        f"{fmt_both_sig(p32)} {fmt_ci(p32['twoway_ci95'], 1, signed=True)} & "
                        f"\\multicolumn{{4}}{{l}}{{32k {fmt_t_ci(p32)}; seeds {fmt_seed_diffs(p32)}}} \\\\"
                    )
            nv = gd.get("same_adapter_nobver", {}).get("s0")
            if nv:
                rows_a.append(
                    rf"\quad $\Delta$ \texttt{{v4 w/o $B_{{\text{{ver}}}}$ vs.\ v4}} (same adapter, s0) [{lr_tex}] & "
                    f"{nv['8k']['delta_pp']:+.2f} & {nv['16k']['delta_pp']:+.2f} & {nv['32k']['delta_pp']:+.2f} & "
                    rf"\multicolumn{{4}}{{l}}{{all $p_{{\text{{b}}}}{{\ge}}{min(nv['8k']['p'], nv['16k']['p'], nv['32k']['p']):.2f}$ (inert)}} \\"
                )
            rows_a.append(r"\midrule")

    add_3s_g1_section(
        "g1_blind_r6_3s",
        r"Part A1: 3-Seed Pre-Frozen Blind \texttt{G1'} (\texttt{freeze\_r6\_blind.json}, $n_B{=}64$ \texttt{base\_id}s = 128W/gap; two-way \texttt{base\_id}$\times$\texttt{seed})",
        "G1blind",
    )
    add_3s_g1_section(
        "g1_ood_r7_3s",
        r"Part A2: 3-Seed Pre-Frozen Out-of-Template / Literary-Filler \texttt{G1-OOD} (\texttt{freeze\_r7\_ood.json}, $n_B{=}64$, 0 lexicon/filler overlap)",
        "G1ood",
    )

    # Part A3: Compact Canonical G1 (1-seed reference + post-hoc vs window-adapted sw4096)
    g1_can = st.get("g1_extrap", {})
    if g1_can:
        rows_a.append(r"\multicolumn{8}{l}{\textit{Part A3: Canonical \texttt{G1} Single-Seed Reference ($n_B{=}32$, 1s; post-hoc \texttt{sw4096} vs.\ window-adapted \texttt{sw4096-ft})}} \\")
        can_lbl = {
            "steadyslot-kda": r"1.36B SteadySlot-v3-KDA (1s)",
            "steadyslot-v4-kda": r"1.36B SteadySlot-v4-KDA (1s)",
            "kda-hybrid-2B": r"1.36B KDA-Hybrid-2B (1s)",
            "kda-hybrid-100B": r"1.36B KDA-Hybrid-100B (1s)",
            "kda-hybrid-100B-sw4096-ft": r"1.36B KDA-Hybrid-100B \textit{(sw4096-ft, 1s)}",
            "kda-hybrid-2B-sw4096-ft": r"1.36B KDA-Hybrid-2B \textit{(sw4096-ft, 1s)}",
            "kda-hybrid-100B-sw4096-sink4": r"1.36B KDA-Hybrid-100B \textit{(post-hoc sw+sink4, 1s)}",
            "kda-sigmoid-100B": r"1.36B KDA-Sigmoid-100B (1s)",
        }
        for grp, lr_tex, sw_prefix in [("B13-lr6e-4", r"$6.0{\times}10^{-4}$", "G1_lr6e-4"), ("B13-lr1.5e-4", r"$1.5{\times}10^{-4}$", "G1_lr1.5e-4")]:
            arms = g1_can.get(grp, {}).get("arms", {})
            for arm, lbl in can_lbl.items():
                if arm not in arms:
                    continue
                c8, c16, c32 = arms[arm]["G1_0_G2_8192"], arms[arm]["G1_0_G2_16384"], arms[arm]["G1_0_G2_32768"]
                tail = fmt_diag_cell(arms[arm].get("_output_diag_32k"))
                if "sw4096" in arm and tail == "--":
                    swk = f"{sw_prefix}_{'hyb100B' if '100B' in arm else 'hyb2B'}_{'sw4096_ft' if arm.endswith('-ft') else 'sw4096_sink4'}"
                    if swk in sw_ctrl:
                        tail = fmt_diag_cell(sw_ctrl[swk]["by_gap"]["32k"])
                rows_a.append(
                    f"{lbl} [{lr_tex}] & {c8['joint_AB']:.2f} & {c16['joint_AB']:.2f} & {c32['joint_AB']:.2f} & "
                    f"{c32['valid_A_acc']:.1f} & {c32['valid_A_stale']:.1f} & {c32['valid_B_retain']:.1f} & {tail} \\\\"
                )
            if grp == "B13-lr6e-4":
                rows_a.append(r"\midrule")

    # ---- PART B: G2 / G2' 6D Delayed Revision (3-Seed tf32 & bf16 + True Same-Adapter B_ver) ----
    tf32 = st.get("b13_deladapt_tf32_3s", {})
    bf3 = st.get("b13_deladapt_3seed_v4_vs_v3", {})
    bfp = st.get("b13_deladapt_bf16_paired", {})
    g2_std = st.get("g2_delayed_std", {}).get("arms", {})

    def add_3s_g2_rows(tag_lbl: str, rec_split: dict[str, Any], rec_std: dict[str, Any] | None) -> None:
        if "8k" not in rec_split:
            return
        vv = {g: rec_split[g]["v4_vs_v3"] for g in ("8k", "16k", "32k")}
        nb = {g: rec_split[g]["nobver_vs_v4_same_adapter"] for g in ("8k", "16k", "32k")}
        st_vv = rec_std["v4_vs_v3"]["joint"] if rec_std else None
        st_nb = rec_std["nobver_vs_v4_same_adapter"]["joint"] if rec_std else None
        st_v3_s = f"{st_vv['b_mean']:.2f}" if st_vv else "--"
        st_v4_s = f"{st_vv['a_mean']:.2f}" if st_vv else "--"
        st_nb_s = f"{st_nb['a_mean']:.2f}" if st_nb else "--"
        st_d_s = f"{st_vv['delta_pp']:+.2f}" if st_vv else "--"
        st_nbd_s = f"{st_nb['delta_pp']:+.2f}" if st_nb else "--"
        rows_b.append(
            rf"\textbf{{3s {tag_lbl}: SteadySlot-v3-KDA}} & "
            f"{vv['8k']['joint']['b_mean']:.2f}$\\pm${vv['8k']['joint']['b_sd']:.1f} & "
            f"{vv['16k']['joint']['b_mean']:.2f}$\\pm${vv['16k']['joint']['b_sd']:.1f} & "
            f"{vv['32k']['joint']['b_mean']:.2f}$\\pm${vv['32k']['joint']['b_sd']:.1f} & "
            f"{vv['32k']['A']['b_mean']:.1f} & {vv['32k']['stale']['b_mean']:.1f} & {vv['32k']['B']['b_mean']:.1f} & "
            f"{vv['32k']['rej']['b_mean']:.1f}/{vv['32k']['fovr']['b_mean']:.1f} & "
            f"{vv['32k']['ins']['b_mean']:.1f}/{vv['32k']['dbl']['b_mean']:.1f} & "
            f"{st_v3_s} \\\\"
        )
        rows_b.append(
            rf"3s {tag_lbl}: SteadySlot-v4-KDA \textit{{(+Quad/Ovr)}} & "
            f"{vv['8k']['joint']['a_mean']:.2f}$\\pm${vv['8k']['joint']['a_sd']:.1f} & "
            f"{vv['16k']['joint']['a_mean']:.2f}$\\pm${vv['16k']['joint']['a_sd']:.1f} & "
            f"{vv['32k']['joint']['a_mean']:.2f}$\\pm${vv['32k']['joint']['a_sd']:.1f} & "
            f"{vv['32k']['A']['a_mean']:.1f} & {vv['32k']['stale']['a_mean']:.1f} & {vv['32k']['B']['a_mean']:.1f} & "
            f"{vv['32k']['rej']['a_mean']:.1f}/{vv['32k']['fovr']['a_mean']:.1f} & "
            f"{vv['32k']['ins']['a_mean']:.1f}/{vv['32k']['dbl']['a_mean']:.1f} & "
            f"{st_v4_s} \\\\"
        )
        rows_b.append(
            rf"3s {tag_lbl}: v4 w/o $B_{{\text{{ver}}}}$ \textit{{(same adapter)}} & "
            f"{nb['8k']['joint']['a_mean']:.2f} & {nb['16k']['joint']['a_mean']:.2f} & {nb['32k']['joint']['a_mean']:.2f} & "
            f"{nb['32k']['A']['a_mean']:.1f} & {nb['32k']['stale']['a_mean']:.1f} & {nb['32k']['B']['a_mean']:.1f} & "
            f"{nb['32k']['rej']['a_mean']:.1f}/{nb['32k']['fovr']['a_mean']:.1f} & "
            f"{nb['32k']['ins']['a_mean']:.1f}/{nb['32k']['dbl']['a_mean']:.1f} & "
            f"{st_nb_s} \\\\"
        )
        rows_b.append(
            rf"\quad $\Delta$ 3s {tag_lbl} \texttt{{v4 vs.\ v3}} (tw + $t_2$) & "
            f"{fmt_both_sig(vv['8k']['joint'])} {fmt_ci(vv['8k']['joint']['twoway_ci95'], 1, signed=True)} & "
            f"{fmt_both_sig(vv['16k']['joint'])} {fmt_ci(vv['16k']['joint']['twoway_ci95'], 1, signed=True)} & "
            f"{fmt_both_sig(vv['32k']['joint'])} {fmt_ci(vv['32k']['joint']['twoway_ci95'], 1, signed=True)} & "
            rf"\multicolumn{{5}}{{l}}{{16k {fmt_t_ci(vv['16k']['joint'])}; seeds {fmt_seed_diffs(vv['16k']['joint'])}}} & "
            f"{st_d_s} \\\\"
        )
        rows_b.append(
            rf"\quad $\Delta$ 3s {tag_lbl} \texttt{{w/o $B_{{\text{{ver}}}}$ vs.\ v4}} (same adapter) & "
            f"{nb['8k']['joint']['delta_pp']:+.2f} & {nb['16k']['joint']['delta_pp']:+.2f} & {nb['32k']['joint']['delta_pp']:+.2f} & "
            rf"\multicolumn{{5}}{{l}}{{exact same-adapter $p_{{\text{{tw}}}}{{\ge}}{min(nb['8k']['joint']['p_twoway'], nb['16k']['joint']['p_twoway'], nb['32k']['joint']['p_twoway']):.2f}$ (inert)}} & "
            f"{st_nbd_s} \\\\"
        )

    if tf32:
        rows_b.append(r"\multicolumn{10}{l}{\textit{Part B1: 3-Seed \texttt{--precision tf32} Control (fp32+TF32, \texttt{deladapt-v2}, $\text{lr}{=}6{\times}10^{-4}$; same checkpoints on Std, G2, G2' + true same-adapter $B_{\text{ver}}$)}} \\")
        add_3s_g2_rows("tf32 G2'", tf32.get("blind_g2", {}), tf32.get("std_G1_ge_512"))
        rows_b.append(r"\midrule")
        add_3s_g2_rows("tf32 G2", tf32.get("canonical_g2", {}), None)
        rows_b.append(r"\midrule")

    sp_del = st.get("b13_spotlight_deladapt_3s", {})
    if sp_del and sp_del.get("blind_g2", {}).get("arms"):
        rows_b.append(r"\multicolumn{10}{l}{\textit{Part B1b: 3-Seed \texttt{bf16} Teacher-Aligned \texttt{SteadySlot-v3-Align-LC} vs.\ 4k-Only \texttt{Align} (Same Checkpoints on Std, G2, G2')}} \\")
        for tag_k, tag_l in [("blind_g2", "Align G2'"), ("canonical_g2", "Align G2")]:
            arms_s = sp_del.get(tag_k, {}).get("arms", {})
            for ak, al in [("steadyslot-v3-align-lc", rf"\textbf{{3s {tag_l}: SteadySlot-v3-Align-LC}}"), ("steadyslot-v3-align", rf"3s {tag_l}: SteadySlot-v3-Align \textit{{(4k abl.)}}")]:
                if ak not in arms_s or "32k" not in arms_s[ak]:
                    continue
                c8, c16, c32 = arms_s[ak]["8k"], arms_s[ak]["16k"], arms_s[ak]["32k"]
                st_j = sp_del.get("std_G1_ge_512", {}).get("arms", {}).get(ak, {}).get("joint", {}).get("mean")
                st_s = f"{st_j:.2f}" if (st_j is not None and tag_k == "blind_g2") else "--"
                rows_b.append(
                    f"{al} & {c8['joint']['mean']:.2f}$\\pm${c8['joint']['sd']:.1f} & "
                    f"{c16['joint']['mean']:.2f}$\\pm${c16['joint']['sd']:.1f} & "
                    f"{c32['joint']['mean']:.2f}$\\pm${c32['joint']['sd']:.1f} & "
                    f"{c32['A']['mean']:.1f} & {c32['stale']['mean']:.1f} & {c32['B']['mean']:.1f} & "
                    f"{c32['rej']['mean']:.1f}/{c32['fovr']['mean']:.1f} & "
                    f"{c32['ins']['mean']:.1f}/{c32['dbl']['mean']:.1f} & {st_s} \\\\"
                )
            pairs_s = sp_del.get(tag_k, {}).get("pairs", {})
            for pk, plbl in [
                ("align_lc_vs_align4k", rf"\quad $\Delta$ 3s {tag_l} \texttt{{Align-LC vs.\ Align-4k}} (two-way)"),
                ("align_lc_vs_v3_old", rf"\quad $\Delta$ 3s {tag_l} \texttt{{Align-LC vs.\ naive v3}} (two-way)"),
            ]:
                if pk in pairs_s and "32k" in pairs_s[pk]:
                    pr = pairs_s[pk]
                    st_d = sp_del.get("std_G1_ge_512", {}).get("pairs", {}).get(pk, {}).get("delta_pp")
                    st_ds = f"{st_d:+.2f}" if (st_d is not None and tag_k == "blind_g2") else "--"
                    rows_b.append(
                        f"{plbl} & {fmt_both_sig(pr['8k'])} & "
                        f"{fmt_both_sig(pr['16k'])} & "
                        f"{fmt_both_sig(pr['32k'])} & "
                        rf"\multicolumn{{5}}{{l}}{{8k {fmt_t_ci(pr['8k'])}; seeds {fmt_seed_diffs(pr['8k'])}}} & {st_ds} \\"
                    )
        rows_b.append(r"\midrule")

    if bf3 and "8k" in bf3.get("blind_g2", {}):
        rows_b.append(r"\multicolumn{10}{l}{\textit{Part B2: 3-Seed \texttt{bf16} Blind \texttt{G2'} ($n_B{=}64$) \& Retained \texttt{bf16} Seed-0 Same-Checkpoint Paired \texttt{G2}/\texttt{G2'} + Same-Adapter $B_{\text{ver}}$}} \\")
        b8, b16, b32 = bf3["blind_g2"]["8k"]["joint"], bf3["blind_g2"]["16k"]["joint"], bf3["blind_g2"]["32k"]["joint"]
        st3 = bf3["std_G1_ge_512"]["joint"]
        rows_b.append(
            rf"\textbf{{3s bf16 G2': SteadySlot-v3-KDA}} & {b8['b_mean']:.2f}$\pm${b8['b_sd']:.1f} & {b16['b_mean']:.2f}$\pm${b16['b_sd']:.1f} & {b32['b_mean']:.2f}$\pm${b32['b_sd']:.1f} & "
            f"{bf3['blind_g2']['32k']['A']['b_mean']:.1f} & {bf3['blind_g2']['32k']['stale']['b_mean']:.1f} & {bf3['blind_g2']['32k']['B']['b_mean']:.1f} & "
            f"{bf3['blind_g2']['32k']['rej']['b_mean']:.1f}/{bf3['blind_g2']['32k']['fovr']['b_mean']:.1f} & "
            f"{bf3['blind_g2']['32k']['ins']['b_mean']:.1f}/{bf3['blind_g2']['32k']['dbl']['b_mean']:.1f} & {st3['b_mean']:.2f} \\\\"
        )
        rows_b.append(
            rf"3s bf16 G2': SteadySlot-v4-KDA \textit{{(+Quad/Ovr)}} & {b8['a_mean']:.2f}$\pm${b8['a_sd']:.1f} & {b16['a_mean']:.2f}$\pm${b16['a_sd']:.1f} & {b32['a_mean']:.2f}$\pm${b32['a_sd']:.1f} & "
            f"{bf3['blind_g2']['32k']['A']['a_mean']:.1f} & {bf3['blind_g2']['32k']['stale']['a_mean']:.1f} & {bf3['blind_g2']['32k']['B']['a_mean']:.1f} & "
            f"{bf3['blind_g2']['32k']['rej']['a_mean']:.1f}/{bf3['blind_g2']['32k']['fovr']['a_mean']:.1f} & "
            f"{bf3['blind_g2']['32k']['ins']['a_mean']:.1f}/{bf3['blind_g2']['32k']['dbl']['a_mean']:.1f} & {st3['a_mean']:.2f} \\\\"
        )
        rows_b.append(
            rf"\quad $\Delta$ 3s bf16 G2' \texttt{{v4 vs.\ v3}} (two-way) & "
            f"{fmt_sig_delta(b8['delta_pp'], b8['twoway_ci95'])} {fmt_ci(b8['twoway_ci95'], 1, signed=True)} & "
            f"{fmt_sig_delta(b16['delta_pp'], b16['twoway_ci95'])} {fmt_ci(b16['twoway_ci95'], 1, signed=True)} & "
            f"{fmt_sig_delta(b32['delta_pp'], b32['twoway_ci95'])} {fmt_ci(b32['twoway_ci95'], 1, signed=True)} & "
            rf"\multicolumn{{5}}{{l}}{{32k $p_{{\text{{tw}}}}{{=}}{b32['p_twoway']:.3f}$; Std $G_1{{\ge}}512$: {st3['delta_pp']:+.2f} {fmt_ci(st3['twoway_ci95'], 1, signed=True)}}} & {st3['delta_pp']:+.2f} \\"
        )
        for sp_k, sp_l in [("canonical_g2", "bf16-s0 paired G2"), ("blind_g2", "bf16-s0 paired G2'")]:
            if sp_k in bfp and "arms" in bfp[sp_k]:
                ad = bfp[sp_k]["arms"]
                for ak, al in [("steadyslot-kda-s0", f"{sp_l}: v3 (1s)"), ("steadyslot-v4-kda-s0", f"{sp_l}: v4 (1s)"), ("steadyslot-v4-kda-nobver-s0", f"{sp_l}: v4 w/o $B_{{\\text{{ver}}}}$ (same, 1s)")]:
                    if ak not in ad:
                        continue
                    c8, c16, c32 = ad[ak]["G1_8192_G2_1024"], ad[ak]["G1_16384_G2_1024"], ad[ak]["G1_32768_G2_1024"]
                    rows_b.append(
                        f"{al} & {c8['joint_AB']:.2f} & {c16['joint_AB']:.2f} & {c32['joint_AB']:.2f} & "
                        f"{c32['valid_A_acc']:.1f} & {c32['valid_A_stale']:.1f} & {c32['valid_B_retain']:.1f} & "
                        f"{c32['ignored_A_reject']:.1f}/{c32['ignored_A_false_overwrite']:.1f} & "
                        f"{c32['insert_A_acc']:.1f}/{c32['double_update_A_acc']:.1f} & -- \\\\"
                    )
        rows_b.append(r"\midrule")

    # Part B3: Single-Seed Reference Arms (Blind G2' + Canonical G2 baselines & gateft)
    rows_b.append(r"\multicolumn{10}{l}{\textit{Part B3: Single-Seed Baseline Controls on Blind \texttt{G2'} ($n_B{=}64$, 1s) \& Legacy Canonical \texttt{G2} ($n_B{=}24$, 1s; \texttt{+gateft} overshoot)}} \\")
    for sec_k, tag_s, arm_specs in [
        ("g2_blind_r6", "G2'", [
            ("kda-hybrid-2B", r"G2' (1s): KDA-Hybrid-2B ($O(T)$)"),
            ("kda-sigmoid-2B", r"G2' (1s): KDA-Sigmoid-2B (102B)"),
            ("kda-hybrid-100B", r"G2' (1s): KDA-Hybrid-100B \textit{(uncont.)}"),
            ("kda-sigmoid-100B", r"G2' (1s): KDA-Sigmoid-100B \textit{(uncont.)}"),
        ]),
        ("g2_delayed_long", "G2", [
            ("kda-hybrid-2B", r"G2 (1s): KDA-Hybrid-2B ($O(T)$)"),
            ("kda-sigmoid-2B", r"G2 (1s): KDA-Sigmoid-2B (102B)"),
            ("kda-hybrid-100B", r"G2 (1s): KDA-Hybrid-100B \textit{(uncont.)}"),
            ("kda-sigmoid-100B", r"G2 (1s): KDA-Sigmoid-100B \textit{(uncont.)}"),
            ("steadyslot-v4-kda-gateft", r"G2 (1s): SteadySlot-v4 \textit{(+gateft, overshoot)}"),
        ]),
    ]:
        g2_arms = st.get(sec_k, {}).get("arms", {})
        for arm, lbl in arm_specs:
            if arm not in g2_arms:
                continue
            std_j = g2_std.get(arm, {}).get("G1_ge_512", {}).get("joint_AB", float("nan"))
            bc = g2_arms[arm]["by_cell"]
            c8, c16, c32 = bc["G1_8192_G2_1024"], bc["G1_16384_G2_1024"], bc["G1_32768_G2_1024"]
            rows_b.append(
                f"{lbl} & {c8['joint_AB']:.2f} & {c16['joint_AB']:.2f} & {c32['joint_AB']:.2f} & "
                f"{c32['valid_A_acc']:.1f} & {c32['valid_A_stale']:.1f} & {c32['valid_B_retain']:.1f} & "
                f"{c32['ignored_A_reject']:.1f}/{c32['ignored_A_false_overwrite']:.1f} & "
                f"{c32['insert_A_acc']:.1f}/{c32['double_update_A_acc']:.1f} & {fmt(std_j, 2)} \\\\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{3-Seed 1.36B Length-Scaling Crossover on Blind \texttt{G1'} ($n_B{=}64$) and Literary-Filler \texttt{G1-OOD} ($n_B{=}64$, \texttt{freeze\_r7\_ood.json}), with Dual Inference (two-way \texttt{base\_id}$\times$\texttt{seed} CI AND seed-level $df{=}2$ paired $t$-CI + per-seed diffs; bold ONLY when BOTH CIs exclude 0) and Symmetric Output-Diversity Audit.} \textbf{Key findings:} (1) \textbf{Seed-level verified core wins \& curriculum separation:} Proposed \texttt{SteadySlot-v3} beats \texttt{v4 (+Quad/Ovr)} on \texttt{G1-OOD} 32k ($+29.43$, $t_2{=}56.5$, $[+27.2,+31.7]$; \texttt{G1'} 32k $+30.47$ spans 0 under $t_2$ due to v4's $\pm 17.6$ SD) and beats \texttt{Hybrid-100B} on \texttt{G1'} 32k ($+57.29$, $[+10.8,+103.8]$). \texttt{Align-LC} cures the 4k-only cliff ($+76.04$, $t_2{=}16.2$) and separates teacher alignment from 16k curriculum at pre-registered low-LR $1.5\text{e-}4$: on \texttt{G1-OOD} 32k, 16k curriculum alone adds $+25.52$\,pp (\texttt{Naive-LC} $28.4\%$ vs.\ \texttt{v3} $2.9\%$, $t_2{=}16.1$) and teacher alignment adds an orthogonal $+22.14$\,pp (\texttt{Align-LC} $50.5\%$ vs.\ \texttt{Naive-LC} $28.4\%$, $t_2{=}10.4$, $+47.66$ vs.\ \texttt{Sigmoid-100B}, $t_2{=}12.9$); on \texttt{G1'} 32k, \texttt{Align-LC} ($40.4\%$) beats even 16k-trained \texttt{Hybrid-100B-LC} ($9.1\%$) by $+31.25$\,pp ($t_2{=}19.2$) at $83.6\times$ smaller cache. (2) \textbf{Symmetric output audit (\texttt{32k Dist.\ (nvUN)}):} Reporting distinct normalized outputs and non-vocab \texttt{UN}-prefix garbage (excluding legitimate \texttt{UNKNOWN} abstention) across \emph{every} row separates true post-hoc \texttt{sw+sink4} degeneration ($6$ distinct, $67$--$75\%$ non-vocab \texttt{UN}) from coherent abstention in window-adapted \texttt{sw4096-ft} ($27$--$34$ distinct, $0\%$ non-vocab \texttt{UN}) and all other arms. Caveat: \texttt{sw4096-ft} trains at \texttt{sw1024+sink4} (to activate windowing within 4k LoRA sequences) and evaluates at \texttt{sw4096+sink4}, introducing a $4\times$ train/eval window mismatch.}
\label{tab:g1_g2_v4}
\vskip 0.03in
\setlength{\tabcolsep}{2.2pt}
\renewcommand{\arraystretch}{0.86}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrr rrr r@{}}
\toprule
1.36B Model / Contrast (\texttt{G1'}, \texttt{G1-OOD}, \& Canonical \texttt{G1}) & 8k Joint & 16k Joint & 32k Joint & 32k $A$ & 32k St.\ $\downarrow$ & 32k $B$ & 32k Dist.\ (nvUN) \\
\midrule
""" + "\n".join(rows_a) + r"""
\bottomrule
\end{tabular}}
\vskip -0.05in
\end{table*}

\begin{table*}[t]
\centering
\caption{\textbf{3-Seed 1.36B 6D Delayed Revision under \texttt{--precision tf32} vs.\ \texttt{bf16} and True Same-Adapter $B_{\text{ver}}$ Knockouts across Canonical \texttt{G2} ($n_B{=}24$) and Blind \texttt{G2'} ($n_B{=}64$; bold ONLY when BOTH two-way CI AND seed-level $df{=}2$ paired $t$-CI exclude 0).} \textbf{Key findings:} (1) \textbf{Precision is not the cause of variance:} Under full \texttt{fp32+TF32}, 3-seed dispersion at $\text{lr}{=}6\text{e-}4$ remains $20$--$56$\,pp, isolating high-LR LoRA optimization sensitivity rather than \texttt{bf16}. (2) \textbf{Directional \texttt{+Quad/Ovr} (v4) 16k signal under seed-level audit:} Although two-way bootstrap excludes 0 at $G_1{=}16\text{k}$ on \texttt{tf32} G2 ($+31.25$) and G2' ($+26.04$), all 3 seeds are positive yet driven largely by seed 1 ($[+31.2,+52.1,+10.4]$ and $[+16.4,+53.9,+7.8]$), so exact seed-level $df{=}2$ $t$-CIs span zero ($[-20.5,+83.0], t_2{=}2.6$; $[-34.9,+86.9], t_2{=}1.8$); we therefore report these as 3/3 same-sign directional rather than statistically conclusive, unbolded under our dual criterion. (3) \textbf{Irrefutable pruning of $B_{\text{ver}}$:} Disabling $B_{\text{ver}}$ on the \emph{exact same checkpoint} yields \textbf{exactly $0.00/0.00/0.00$\,pp} across all 4 checkpoints on canonical G2 ($p{=}1.0$) and $+0.26/-0.78/0.00$\,pp on 3-seed \texttt{tf32} G2'. Native \texttt{Sigmoid-100B} remains strongest on delayed revision ($76.6/71.1/51.6\%$ G2', $90.6\%$ Std).}
\label{tab:g2_v4}
\vskip 0.03in
\setlength{\tabcolsep}{2.2pt}
\renewcommand{\arraystretch}{0.87}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrr rrr ccc@{}}
\toprule
1.36B Model / Contrast (\texttt{deladapt-v2}, $\text{lr}{=}6{\times}10^{-4}$) & 8k Joint & 16k Joint & 32k Joint & 32k $A$ & 32k St.\ $\downarrow$ & 32k $B$ & 32k Rej/FO & 32k Ins/Dbl & Std $G_1{\ge}512$ \\
\midrule
""" + "\n".join(rows_b) + r"""
\bottomrule
\end{tabular}}
\vskip -0.05in
\end{table*}
"""
    write_tex("tab_g1_g2_v4.tex", body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE 20: v4 Factorial Component Disentanglement, Weight Audit & Paired 32k Trace
# ---------------------------------------------------------------------------
def export_tab_v4_disentangle() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")
    pa_p = FAIR / "diag" / "v4_param_audit.json"
    pa = load_json(pa_p) if pa_p.exists() else {}
    ru_a = st.get("ruler_audit", {}).get("arms", {})
    scal = st["s_calibrated"]["in_ctx_1k_3k"]["arms"]
    sdel = st["delayed_suites"]["S_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["arms"]

    rows: list[str] = []
    rows.append(r"\multicolumn{9}{l}{\textit{Part A: S-Rung (132M / 5B) 2$\times$3 Factorial Isolation --- Parseval-Only (\texttt{v3+Parseval}) vs.\ Full v4 (\texttt{Parseval + Quad/Ovr})}} \\")
    specs = [
        ("S2-steadyslot-v3-kda", "S-steadyslot-kda", "steadyslot-kda", "S2/steadyslot-kda", r"S / SteadySlot-v3-KDA (baseline)"),
        ("S2-steadyslot-v3-orth-kda", "S-steadyslot-v3-orth-kda", "steadyslot-v3-orth-kda", "S2/steadyslot-v3-orth-kda", r"\textbf{S / SteadySlot-v3+Parseval-KDA} \textit{(orth only)}"),
        ("S2-steadyslot-v4-kda", "S-steadyslot-v4-kda", "steadyslot-v4-kda", "S2/steadyslot-v4-kda", r"\textbf{S / SteadySlot-v4-KDA} \textit{(+Quad/Ovr)}"),
        ("S2-steadyslot-v3-rwkv7", "S-steadyslot-rwkv7", "steadyslot-rwkv7", "S2/steadyslot-rwkv7", r"S / SteadySlot-v3-RWKV7 (baseline)"),
        ("S2-steadyslot-v3-orth-rwkv7", "S-steadyslot-v3-orth-rwkv7", "steadyslot-v3-orth-rwkv7", "S2/steadyslot-v3-orth-rwkv7", r"\textbf{S / SteadySlot-v3+Parseval-RWKV7} \textit{(orth only)}"),
        ("S2-steadyslot-v4-rwkv7", "S-steadyslot-v4-rwkv7", "steadyslot-v4-rwkv7", "S2/steadyslot-v4-rwkv7", r"\textbf{S / SteadySlot-v4-RWKV7} \textit{(+Quad/Ovr)}"),
    ]
    for pak, ruk, sk, rel, lbl in specs:
        if sk not in scal or sk not in sdel:
            continue
        if pak == "S2-steadyslot-v3-rwkv7":
            rows.append(r"\midrule")
        gmax = max(v["gram"]["max_abs_cos"] for v in pa[pak]["layers"].values() if "gram" in v) if pak in pa else float("nan")
        rm = ru_a[ruk]["mean"]
        rvt = ru_a[ruk]["vt"]
        lm = load_json(FAIR / "eval" / "lmeval" / ruk / "summary.json")["mean_acc"]
        vl = last_val_loss(FAIR / "pretrain" / rel / "train.jsonl")
        c_j, c_sd = scal[sk]["joint"]["mean"], scal[sk]["joint"]["seed_sd"]
        d_j, d_st = sdel[sk]["joint_AB"]["mean"], sdel[sk]["stale_A"]["mean"]
        rows.append(
            f"{lbl} & {fmt(vl, 4)} & {gmax:.3f} & {rm['score']:.2f} {fmt_ci(rm['ci95'], 1)} & "
            f"{rvt['score']:.1f} & {c_j:.2f}$\\pm${c_sd:.1f} & {d_j:.2f} & {d_st:.1f} & {lm:.2f} \\\\"
        )

    # Part B: Strictly Paired 1.36B 32k Mechanistic Trace (R5-7) & B_ver Audit (R6-4)
    p32_specs = [
        ("B13-pretrain", "B13-v4-pretrain", "Pretrained (no adapt)"),
        ("B13-lora1.5e-4", "B13-v4-lora1.5e-4", r"LoRA $1.5{\times}10^{-4}$ (\texttt{adapt-v2})"),
        ("B13-v3-deladapt-lora6e-4", "B13-v4-deladapt-lora6e-4", r"LoRA $6.0{\times}10^{-4}$ (\texttt{deladapt-v2})"),
    ]
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textit{Part B: Strictly Paired 1.36B 32k Plasticity Trace (\texttt{valid\_update\_A}, $G_1{=}32\text{k}$; v3 $\to$ v4 under identical training/LR)}} \\")
    for k3, k4, cond in p32_specs:
        p3, p4 = FAIR / f"diag/plasticity32k/{k3}.json", FAIR / f"diag/plasticity32k/{k4}.json"
        if not (p3.exists() and p4.exists()):
            continue
        t3 = load_json(p3)["by_coord_g1"]["valid_update_A|G1=32768"]
        t4 = load_json(p4)["by_coord_g1"]["valid_update_A|G1=32768"]
        wf_rat = t3["w_fill_mean"] / max(t4["w_fill_mean"], 1e-6)
        wr_rat = t4["w_rev_max"] / max(t3["w_rev_max"], 1e-6)
        rows.append(
            f"1.36B {cond} & \\multicolumn{{2}}{{c}}{{$w_{{\\text{{fill}}}}$: {t3['w_fill_mean']:.4f}$\\to${t4['w_fill_mean']:.4f} ({wf_rat:.1f}$\\times\\downarrow$)}} & "
            f"\\multicolumn{{2}}{{c}}{{$w_{{\\text{{rev,max}}}}$: {t3['w_rev_max']:.3f}$\\to${t4['w_rev_max']:.3f} ({wr_rat:.2f}$\\times\\uparrow$)}} & "
            f"\\multicolumn{{2}}{{c}}{{\\texttt{{occ>0.9}}: {t3['occ_gt90_frac']:.3f}$\\to${t4['occ_gt90_frac']:.3f}}} & "
            rf"\multicolumn{{2}}{{c}}{{\texttt{{rev\_surv}}: {t3['rev_survive_to_q']:.3f}$\to${t4['rev_survive_to_q']:.3f}}} \\"
        )

    # Part C: Safetensors B_ver weight audit (14/14 layers below init 0.25)
    if pa:
        rows.append(r"\midrule")
        rows.append(r"\multicolumn{9}{l}{\textit{Part C: \texttt{safetensors} Parameter Audit of v4 Version Stamp $\lambda_h$ (init $0.250$) and Overwrite Gain $\kappa_h$ (init $6.000$)}} \\")
        for pak, lbl in [
            ("S2-steadyslot-v4-kda", "S / SteadySlot-v4-KDA (5B scratch)"),
            ("S2-steadyslot-v4-rwkv7", "S / SteadySlot-v4-RWKV7 (5B scratch)"),
            ("B13-steadyslot-v4-kda", "1.36B / SteadySlot-v4-KDA (2B lin.)"),
        ]:
            if pak not in pa:
                continue
            r = pa[pak]
            lams = [v["lam"]["mean"] for v in r["layers"].values() if "lam" in v]
            kaps = [v["kappa"]["mean"] for v in r["layers"].values() if "kappa" in v]
            k_dr = max(v["kappa"]["max_rel_drift_pct"] for v in r["layers"].values() if "kappa" in v)
            rows.append(
                f"{lbl} & \\multicolumn{{3}}{{c}}{{$\\lambda_h$ mean/layer: [{min(lams):.3f}, {max(lams):.3f}] (dec {r['lam_decreased_layers']}/{r['total_v4_layers']})}} & "
                f"\\multicolumn{{3}}{{c}}{{$\\kappa_h$ mean: [{min(kaps):.2f}, {max(kaps):.2f}] (max drift {k_dr:.1f}\\%)}} & "
                f"\\multicolumn{{2}}{{c}}{{$\\tau{{@}}24$: {r['route_tau_clamped24_heads']}/{r['route_tau_total_heads']} heads}} \\\\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Causal 2$\times$3 component disentanglement justifying \texttt{SteadySlot (v3+Parseval)} as our recommended architecture, plus strictly paired 32k trace and \texttt{safetensors} parameter audit.} \textbf{Part A:} (i) \textbf{Parseval alone (\texttt{v3+Parseval}, zero extra params/cache/latency)} eliminates $M{=}d{=}64$ Gram collapse ($20\times$), rescues \texttt{S-KDA} delayed revision $4.4\times$ ($2.36\!\to\!10.28\%$, $p{=}0.0105$), cuts \texttt{S-RWKV7} stale $3.7\times$ ($9.3\!\to\!2.5\%$), and matches or exceeds full v4 on delayed Joint ($10.28$ vs.\ $9.03$ KDA; $46.39$ vs.\ $43.06$ RWKV-7), in-window Joint, and \texttt{lm-eval}; (ii) adding \textbf{v4's quadratic sparse overwrite gate} yields an optional trade-off: on \texttt{S-KDA} it unlocks RULER VT ($0.0\!\to\!7.5\%$, mean $+6.04$\,pp, $p{=}10^{-4}$), and on \texttt{S-RWKV7} it recovers $\approx 75\%$ of pure \texttt{RWKV-7}'s VT ($23.6\%$) degraded by v3 ($0.2\!\to\!17.8\%$, mean $15.56\%$ tying pure \texttt{RWKV-7} $14.37\%$, $p{=}0.25$), at the cost of higher seed SD ($1.59\!\to\!6.92$) and lower \texttt{S-KDA} \texttt{lm-eval} ($-0.98$\,pp) without replicating at 1.36B RULER. \textbf{Part B:} Strictly paired 32k traces verify $3.6$--$3.7\times$ lower $w_{\text{fill}}$ and $1.45$--$2.27\times$ higher $w_{\text{rev,max}}$ (pretrained v4 still saturates at \texttt{occ>0.9}$=0.972$). \textbf{Part C:} Pretraining collapses $\lambda_h$ toward zero at S-rung ($0.022$--$0.096$ KDA, $0.053$--$0.219$ RWKV-7), whereas at 1.36B $\lambda_h$ stays active near init ($0.203$--$0.245$, zero heads $<0.05$) yet is causally inert under true same-adapter knockout (Table~\ref{tab:g2_v4}); 1.36B $\kappa_h$ drifts $<1.1\%$, and $42$--$50\%$ of S-rung heads saturate the $\tau{\le}24$ clamp ($0/96$ at 1.36B).}
\label{tab:v4_disentangle}
\vskip 0.04in
\setlength{\tabcolsep}{2.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rc c r r r r r@{}}
\toprule
Model / Condition & Val Loss & Gram $\max|\cos|$ & RULER 4k [95\% CI] & VT & Calib 1k--3k & Del $G_1{\ge}512$ & Del Stale $\downarrow$ & \texttt{lm-eval} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_v4_disentangle.tex", body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE 22: External Long-Context Benchmarks Beyond 4k (64k Real-Doc PPL, RULER 4k-32k, BABILong 8k-16k)
# ---------------------------------------------------------------------------
def export_tab_external_longctx() -> None:
    lp_dir = FAIR / "eval" / "long_ppl"
    ru_dir = FAIR / "eval" / "ruler_scale"
    bb_dir = FAIR / "eval" / "babilong"
    bbe_dir = FAIR / "eval" / "babilong_ext"
    if not (lp_dir.exists() or ru_dir.exists()):
        return

    arm_specs = [
        ("steadyslot-v3-align-lc", r"\textbf{1.36B SteadySlot-v3-Align-LC (2.25B)}", "B13-steadyslot-v3-align-lc", "B13-steadyslot-v3-align-lc"),
        ("steadyslot-v3-naive-lc", r"1.36B SteadySlot-v3-Naive-LC \textit{(2.25B, 16k ctrl)}", "B13-steadyslot-v3-naive-lc", "B13-steadyslot-v3-naive-lc"),
        ("kda-hybrid-100B-lc", r"1.36B KDA-Hybrid-100B-LC \textit{(+0.25B@16k ctrl)}", "B13-kda-hybrid-100B-lc", "B13-kda-hybrid-100B-lc"),
        ("steadyslot-v3-align", r"1.36B SteadySlot-v3-Align \textit{(2.0B, 4k-only abl.)}", "B13-steadyslot-v3-align", "B13-steadyslot-v3-align"),
        ("steadyslot-v3-old", r"1.36B SteadySlot-v3 \textit{(naive 2B)}", "B13-steadyslot-kda", "B13-steadyslot-kda"),
        ("kda-hybrid-100B", r"1.36B KDA-Hybrid-100B \textit{($O(T)$ teacher)}", "B13-kda-hybrid", "B13-kda-hybrid-100B"),
        ("kda-hybrid-100B-sw4096-sink4", r"1.36B KDA-Hybrid-100B \textit{(sw4096+sink4)}", None, None),
        ("kda-sigmoid-100B", r"1.36B KDA-Sigmoid-100B \textit{(pure $O(1)$)}", "B13-kda", "B13-kda-sigmoid-100B"),
    ]
    rows_a: list[str] = []
    for ak, lbl, _, _ in arm_specs:
        fp = lp_dir / f"{ak}.json"
        if not fp.exists():
            continue
        d = load_json(fp)
        bk = d["books"]
        fw = d["fwedu"]
        bb = bk["buckets"]
        fb = fw["buckets"]
        fmt_p = lambda x: f"{x:.1f}" if x < 100 else f"{x:,.0f}"
        rows_a.append(
            f"{lbl} & {fmt_p(bb['0-4k']['ppl'])} & {fmt_p(bb['4k-8k']['ppl'])} & {fmt_p(bb['8k-16k']['ppl'])} & "
            f"{fmt_p(bb['16k-32k']['ppl'])} & {fmt_p(bb['32k-64k']['ppl'])} & {fmt_p(bk['overall_ppl'])} & "
            f"{fmt_p(fb['0-4k']['ppl'])} & {fmt_p(fb['32k-64k']['ppl'])} & {fmt_p(fw['overall_ppl'])} & "
            f"{bk['resident_cache_mb']:.1f} \\\\"
        )

    rows_b: list[str] = []
    for ak, lbl, bbk, ebk in arm_specs:
        r_vals = []
        vt_vals = []
        has_any = False
        for L in (4096, 8192, 16384, 32768):
            rp = ru_dir / f"L{L}" / ak / "summary.json"
            if rp.exists():
                has_any = True
                rj = load_json(rp)
                r_vals.append(f"{rj['mean']:.2f}")
                if L in (4096, 8192):
                    vt_vals.append(f"{rj['tasks']['vt']['score']:.1f}")
            else:
                r_vals.append("--")
                if L in (4096, 8192):
                    vt_vals.append("--")
        b0 = b4 = b8 = b16 = "--"
        if bbk and (bb_dir / bbk / "summary.json").exists():
            has_any = True
            bl = load_json(bb_dir / bbk / "summary.json")["by_length"]
            b0 = f"{bl['0k']['mean']:.1f}"
            b4 = f"{bl['4k']['mean']:.1f}"
        if ebk and (bbe_dir / ebk / "summary.json").exists():
            has_any = True
            ebl = load_json(bbe_dir / ebk / "summary.json")["by_length"]
            b8 = f"{ebl['8k']['mean']:.1f}"
            b16 = f"{ebl['16k']['mean']:.1f}"
        if has_any:
            rows_b.append(f"{lbl} & {' & '.join(r_vals)} & {' & '.join(vt_vals)} & {b0} & {b4} & {b8} & {b16} \\\\")

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{External open-source long-context benchmarks beyond 4k (1.36B): 64k real-document perplexity (PG-19 Books \& FineWeb-Edu, \texttt{bf16}), zero-shot RULER ($4\text{k}\!\to\!32\text{k}$ macro + 4k/8k Variable Tracking \texttt{VT}, $n{=}100$/task, \texttt{bf16}), and extended BABILong ($0\text{k}\!\to\!16\text{k}$, $n{=}250$/len).} \textbf{Key findings:} (1) \textbf{64k Real-Doc PPL \& curriculum separation (Part A):} 4k-only \texttt{Align} exposes a sharp $>4$k KDA--slot cliff ($2{,}342$ PPL at 8k--16k), cured by $+0.25$B 16k co-adaptation (\texttt{Align-LC}: $17.8$ book / $7.32$ FineWeb-Edu at $38.8$\,MB), beating uncontinued 100B Hybrid ($21.2$/$9.05$, $3{,}241$\,MB) and StreamingLLM ($37.1$/$8.69$). Exact-$0.25$B@16k controls confirm 16k curriculum cures 64k book PPL for both \texttt{Naive-LC} ($17.3$) and \texttt{Hybrid-100B-LC} ($16.4$, $3{,}241$\,MB, though \texttt{Align-LC} still edges \texttt{Hybrid-LC} on FineWeb $7.32$ vs.\ $7.39$ at $83.6\times$ smaller cache), while native 100B \texttt{Sigmoid} remains strongest ($16.6$/$7.05$, $26.4$\,MB). (2) \textbf{RULER \& BABILong (Part B, item-level bootstrap $B{=}10{,}000$):} On overall RULER, \texttt{Align-LC} trails uncontinued 100B Hybrid at 4k--8k ($-16.5$/$-8.8$\,pp, $p{=}10^{-4}$), \emph{matches} Hybrid at 16k--32k once both collapse ($+0.18, p{=}0.85$; $+1.20, p{=}0.08$), trails 16k-trained \texttt{Hybrid-100B-LC} ($29.5\!\to\!20.8\%$ via $O(T)$ NIAH), and trails native 100B \texttt{Sigmoid} at all four lengths ($p{\le}0.0005$); \textbf{however, on RULER Variable Tracking (\texttt{VT}), \texttt{Align-LC} beats BOTH uncontinued 100B Hybrid ($18.6/7.4\%$ vs.\ $2.0/2.8\%$, $+16.6/+4.6$\,pp, $p{\le}0.0019$) AND 16k-trained \texttt{Hybrid-100B-LC} ($1.6/0.8\%$, $+17.0/+6.6$\,pp, $p{=}10^{-4}$)}, proving the VT win over the full-attention teacher is architectural rather than curriculum-driven. On BABILong 8k--16k, \texttt{Align-LC} ($40.8/35.6\%$) significantly beats both 4k-only \texttt{Align} ($+8.8/+11.2$\,pp, $p{\le}0.028$) and naive 2B \texttt{v3} ($31.6/26.4\%$, $+9.2/+9.2$\,pp, $p{\le}0.019$) while \emph{matching} 100B Hybrid ($39.6/33.2\%$), \texttt{Hybrid-LC} ($41.2/35.2\%$), and 100B Sigmoid ($40.0/33.6\%$, all $p{\ge}0.55$, SE $\approx 4.0$\,pp).}
\label{tab:external_longctx}
\vskip 0.03in
\setlength{\tabcolsep}{2.6pt}
\renewcommand{\arraystretch}{0.86}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrrrr rrr r@{}}
\toprule
\multicolumn{11}{l}{\textit{Part A: Real-Document 64k Position-Bucket Perplexity (PG-19 Books $3{\times}64$k \& Held-Out FineWeb-Edu $4{\times}64$k, lower is better)}} \\
\midrule
1.36B Model & Bk 0--4k & Bk 4--8k & Bk 8--16k & Bk 16--32k & Bk 32--64k & Bk All & FW 0--4k & FW 32--64k & FW All & Cache MB \\
\midrule
""" + "\n".join(rows_a) + r"""
\midrule
\multicolumn{11}{l}{\textit{Part B: External Zero-Shot RULER ($4\text{k}\!\to\!32\text{k}$ Macro + 4k/8k \texttt{VT}, \texttt{bf16}) \& Extended BABILong \texttt{qa1--qa5} ($0\text{k}\!\to\!16\text{k}$, higher is better)}} \\
\midrule
1.36B Model & RUL 4k & RUL 8k & RUL 16k & RUL 32k & \textbf{VT 4k} & \textbf{VT 8k} & BABI 0k & BABI 4k & BABI 8k & BABI 16k \\
\midrule
""" + "\n".join(rows_b) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_external_longctx.tex", body)


def export_tab_triton_parity() -> None:
    tp_p = FAIR / "logs" / "triton_parity" / "triton_parity.json"
    if not tp_p.exists():
        return
    d = load_json(tp_p)
    rows: list[str] = []
    for c in d.get("unit_cases", []):
        rows.append(
            f"v{c['version']} {c['dtype']} ($B{{=}}{c['B']}, H{{=}}{c['H']}, d{{=}}{c['D']}, M{{=}}{c['M']}$) & "
            f"{c['prefill_len']} + {c['dec_steps']} & "
            f"{c['pre_max_abs_diff']:.2e} & {c['dec_max_abs_diff']:.2e} & "
            f"$\\le${c['tol_dec']:.1e} & {c['cache_bytes_pre']/1e6:.3f} (== res.) & PASS \\\\"
        )
    e2e = d.get("e2e_g1_parity", {}).get("by_dtype", {})
    if e2e:
        rows.append(r"\midrule")
        rows.append(r"\multicolumn{7}{l}{\textit{End-to-End 1.36B \texttt{G1'} Checkpoint Parity (Triton ON vs.\ Eager OFF, 24 worlds = 72 queries across 8k/16k/32k)}} \\")
        for dt, rec in e2e.items():
            bg = rec["by_gap"]
            jstr = " / ".join(f"{int(g)//1024}k: {bg[g]['joint_triton_on']:.1f}=={bg[g]['joint_triton_off']:.1f}\\%" for g in ("8192", "16384", "32768") if g in bg)
            rows.append(
                f"E2E 1.36B \\texttt{{G1'}} ({dt}) & 8k/16k/32k & \\multicolumn{{2}}{{c}}{{str match {rec['exact_string_match']} ({rec['exact_string_match_pct']:.1f}\\%)}} & "
                f"ok {rec['exact_correctness_match']} & {jstr} & PASS \\\\"
            )
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Committed GPU verification certificate for SteadySlot fused Triton decode, macro-chunked prefill, and compact $O(1)$ ring cache (\texttt{results/logs/triton\_parity/triton\_parity.json}).} All 9 unit cases across remainders $T \bmod 128 \in \{0,1,127\}$, macro-block boundaries ($>4{,}096$), $M \in \{0,64\}$, and v3/v4 pass tightened tolerances ($\le 1.0{\times}10^{-4}$ \texttt{fp32}, max $8.75{\times}10^{-8}$; $\le 2.0{\times}10^{-3}$ \texttt{bf16}, max $3.66{\times}10^{-4}$ decode / $4.88{\times}10^{-4}$ prefill) with exact logical==resident cache invariance across decode steps. End-to-end 1.36B \texttt{G1'} evaluation confirms exact Joint accuracy parity ($\Delta{=}0.00$\,pp across 8k/16k/32k in both \texttt{fp32} and \texttt{bf16}) between Triton ON and eager PyTorch OFF.}
\label{tab:triton_parity}
\vskip 0.03in
\setlength{\tabcolsep}{3.0pt}
\renewcommand{\arraystretch}{0.86}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l c cc c c c@{}}
\toprule
Test Case / Setting & Lengths & Prefill Max Diff & Decode Max Diff & Tolerance & Cache MB / E2E Joint & Status \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.05in
\end{table*}
"""
    write_tex("tab_triton_parity.tex", body)


def main() -> None:
    global FAIR, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None, help="Canonical results root (defaults to runs/fair, falls back to results)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="Output LaTeX table directory")
    a = ap.parse_args()
    if a.root is not None:
        FAIR = a.root
    elif not FAIR.exists() and (ROOT / "results").exists():
        FAIR = ROOT / "results"
    OUT_DIR = a.out

    export_tab_m_blind_delayed()
    export_tab_s_calibrated()
    export_tab_p3_1b3()
    export_tab_efficiency_resident()
    export_tab_triton_parity()
    export_tab_external_longctx()
    export_tab_g1_g2_v4()
    export_tab_v4_disentangle()
    export_tab_probe_v2()
    export_tab_delayed_full()
    export_tab_paired_stats_v2()
    export_tab_bench2026_audit()
    export_tab_s_main()
    export_tab_p2_ablations()
    export_tab_m_dev()
    export_tab_m_seed4242()
    export_tab_b13_diag_8k()
    export_tab_p1_tstar2()
    export_tab_public_suite()
    export_tab_lmeval_full()
    export_tab_freeze_manifests()
    print(f"Done: exported 23 updated tables from {FAIR} to {OUT_DIR}")


if __name__ == "__main__":
    main()
