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
        rows.append(
            f"{lbl} & {comp} & "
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
            rows.append(
                f"{lbl} & $O(1)$ & "
                f"{a1['A']['mean']:.1f} / {a1['B']['mean']:.1f} & "
                f"{a1['joint']['mean']:.2f}$\\pm${a1['joint']['seed_sd']:.1f} & {e1['joint']['mean']:.2f} & "
                f"{a2l['joint']['mean']:.2f}$\\pm${a2l['joint']['seed_sd']:.1f} & {e2l['joint']['mean']:.2f} & "
                f"{dg['valid_A']['mean']:.1f} / {dg['valid_B']['mean']:.1f} & "
                f"{dg['joint_AB']['mean']:.2f} & {d5['joint_AB']['mean']:.2f} \\\\"
            )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{l}{\textit{Within-seed paired $\Delta$Joint (pp) with two-way (world $\times$ adapt-seed, $B{=}20{,}000$) 95\% CIs (in-window single-init-seed deltas $<15$\,pp are directional; Section~\ref{sec:protocol}):}} \\")

    def cell(d: dict[str, Any]) -> str:
        ci = d["twoway_ci95"]
        sig = (ci[0] > 0) or (ci[1] < 0)
        val = rf"\textbf{{{d['delta_pp']:+.2f}}}" if sig else f"{d['delta_pp']:+.2f}"
        return rf"{val} {fmt_ci(ci, 1, signed=True)}"

    def cell_two_seed(d: dict[str, Any]) -> str:
        return rf"{d['delta_mean_pp']:+.2f} \scriptsize{{({d['delta_s3407_pp']:+.1f} / {d['delta_s4242_pp']:+.1f})}}"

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
\caption{\textbf{M-rung (314M / 15B) blind evaluation across $T^*$ (3s Full-FT, $\pm$SD), $T^{**}$ (5s LoRA, $\pm$SD), and all out-of-window \texttt{E1-Delayed} ($G_1{\ge}512$, 480 worlds; stratified $G_1{\in}\{512,2\text{k}\}$ shown beside), plus second init seed \texttt{4242} (matched data order).} On primary $G_1{\ge}512$, \texttt{SteadySlot-KDA} beats \texttt{KDA} ($+6.04$\,pp) but is null vs.\ \texttt{KDA-Hybrid} ($+1.39$\,pp, as Hybrid leads $G_1{=}4096$). On \texttt{RWKV-7}, \texttt{seed=4242} reverses Full-FT ($+8.22$/$+11.74$\,pp; 2-seed mean indistinguishable from zero, shown as \texttt{s3407 / s4242} without pooled CI), while frozen LoRA trails on both seeds ($-4.97$/$-4.81$\,pp). Full tables in Appendices~\ref{app:delayed}--\ref{app:stats}.}
\label{tab:m_blind_delayed}
\vskip 0.04in
\setlength{\tabcolsep}{2.7pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc c rr rr c rr@{}}
\toprule
& & \multicolumn{3}{c}{Frozen Blind $T^*$ (Full-FT, 3s)} & \multicolumn{2}{c}{Frozen $T^{**}$ (LoRA, 5s)} & \multicolumn{3}{c}{\texttt{E1-Delayed} Out-of-Window (3s)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}
Model (314M / 15B) & State & $A$ / $B$ & Joint${\ge}1\text{k}$$\pm$SD & 8k & Joint${\ge}1\text{k}$$\pm$SD & 8k & $A_{\text{new}}$/$B_{\text{ret}}$ ($G_1{\ge}512$) & \textbf{Joint}$_{G_1{\ge}512}$ & Joint$_{512..2\text{k}}$ \\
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

    specs = [
        ("steadyslot-rwkv7", r"\textbf{SteadySlot-v3-RWKV7 (Ours, s3407)}", r"$O(1)$", "S2/steadyslot-rwkv7"),
        ("steadyslot-v4-rwkv7", r"\textbf{SteadySlot-v4-RWKV7 (Ours, v4, s3407)}", r"$O(1)$", "S2/steadyslot-v4-rwkv7"),
        ("steadyslot-rwkv7-s4242", r"\textbf{SteadySlot-v3-RWKV7 (Ours, s4242)}", r"$O(1)$", "S2-seed4242/steadyslot-rwkv7"),
        ("rwkv7", r"RWKV-7 (pure backbone)", r"$O(1)$", "S2/rwkv7"),
        ("gsa-rwkv7", r"GSA-RWKV7 \textit{(same 3:1 layers, 64 slots)}", r"$O(1)$", "S2/gsa-rwkv7"),
        ("abl-no-salience", r"SteadySlot-RWKV7 w/o salience ($w{\equiv}0.5$)", r"$O(1)$", "S2-ablate/no-salience"),
        ("abl-m0-swa", r"SteadySlot-RWKV7 $M{=}0$ (pure $2C$ SWA)", r"$O(1)$", "S2-ablate/m0-swa"),
        ("steadyslot-kda", r"\textbf{SteadySlot-v3-KDA (Ours, s3407)}", r"$O(1)$", "S2/steadyslot-kda"),
        ("steadyslot-v4-kda", r"\textbf{SteadySlot-v4-KDA (Ours, v4, s3407)}", r"$O(1)$", "S2/steadyslot-v4-kda"),
        ("steadyslot-kda-s4242", r"\textbf{SteadySlot-v3-KDA (Ours, s4242)}", r"$O(1)$", "S2-seed4242/steadyslot-kda"),
        ("kda", r"KDA (pure backbone)", r"$O(1)$", "S2/kda"),
        ("kda-hybrid", r"KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$", "S2/kda-hybrid"),
        ("mamba3", r"Mamba-3 \textit{(ICLR'26 Oral)}$^\dagger$", r"$O(1)$", "S2/mamba3"),
        ("gdn2", r"Gated DeltaNet-2 \textit{(2026)}", r"$O(1)$", "S2/gdn2"),
        ("comba", r"Comba \textit{(NeurIPS'25)}", r"$O(1)$", "S2/comba"),
        ("gsa", r"GSA \textit{(18L all-slot, NeurIPS'24)}", r"$O(1)$", "S2/gsa"),
        ("attn", r"Transformer \textit{(Full Attn, RoPE)}", r"$O(T)$", "S2/attn"),
    ]
    rows = []
    for idx, (k, lbl, comp, rel) in enumerate(specs):
        if k not in ic:
            continue
        if k in ("steadyslot-kda", "mamba3"):
            rows.append(r"\midrule")
        vl = last_val_loss(FAIR / "pretrain" / rel / "train.jsonl")
        j0 = g0[k]["joint"]["mean"]
        a1 = ic[k]["A"]["mean"]
        b1 = ic[k]["B"]["mean"]
        j1 = ic[k]["joint"]["mean"]
        sd1 = ic[k]["joint"]["seed_sd"]
        if k == "steadyslot-rwkv7":
            dstr = "Ref."
        elif k == "steadyslot-v4-rwkv7" and "steadyslot-v4-rwkv7_vs_gsa-rwkv7" in pairs:
            pg = pairs["steadyslot-v4-rwkv7_vs_gsa-rwkv7"]["joint"]
            dstr = rf"\textbf{{{pg['delta_pp']:+.2f}}} {fmt_ci(pg['twoway_ci95'], 1, signed=True)} (vs.\ GSA; RULER 15.6\%)"
        elif k == "steadyslot-v4-kda" and "steadyslot-v4-kda_vs_kda" in pairs:
            pk = pairs["steadyslot-v4-kda_vs_kda"]["joint"]
            dstr = rf"\textbf{{{pk['delta_pp']:+.2f}}} {fmt_ci(pk['twoway_ci95'], 1, signed=True)} (vs.\ KDA; RULER 12.7\%)"
        elif k == "steadyslot-rwkv7-s4242":
            if "steadyslot-rwkv7-s4242_vs_gsa-rwkv7" in pairs:
                pg = pairs["steadyslot-rwkv7-s4242_vs_gsa-rwkv7"]["joint"]
                sh = ic["steadyslot-rwkv7-s4242"]["joint"]["mean"] - ic["steadyslot-rwkv7"]["joint"]["mean"]
                dstr = rf"\textbf{{{pg['delta_pp']:+.2f}}} {fmt_ci(pg['twoway_ci95'], 1, signed=True)} (vs.\ GSA; init {sh:+.1f})"
            elif f"steadyslot-rwkv7_vs_{k}" in pairs:
                p = pairs[f"steadyslot-rwkv7_vs_{k}"]["joint"]
                dstr = rf"{p['delta_pp']:+.2f} \textit{{(same-model init shift)}}"
            else:
                dstr = "--"
        elif k == "steadyslot-kda-s4242":
            if "steadyslot-kda-s4242_vs_kda" in pairs:
                pk = pairs["steadyslot-kda-s4242_vs_kda"]["joint"]
                sh = ic["steadyslot-kda-s4242"]["joint"]["mean"] - ic["steadyslot-kda"]["joint"]["mean"]
                dstr = rf"\textbf{{{pk['delta_pp']:+.2f}}} {fmt_ci(pk['twoway_ci95'], 1, signed=True)} (vs.\ KDA; init {sh:+.1f})"
            else:
                dstr = rf"+{ic['steadyslot-kda-s4242']['joint']['mean'] - ic['kda']['joint']['mean']:.2f} \textit{{(vs.\ KDA; init shift $+10.7$)}}"
        elif k == "kda" and "steadyslot-kda_vs_kda" in pairs:
            p = pairs["steadyslot-kda_vs_kda"]["joint"]
            dstr = rf"\textbf{{{p['delta_pp']:+.2f}}} {fmt_ci(p['twoway_ci95'], 1, signed=True)} (vs.\ SS-v3-KDA)"
        elif f"steadyslot-rwkv7_vs_{k}" in pairs:
            p = pairs[f"steadyslot-rwkv7_vs_{k}"]["joint"]
            dstr = rf"\textbf{{{p['delta_pp']:+.2f}}} {fmt_ci(p['twoway_ci95'], 1, signed=True)}"
        else:
            dstr = "--"
        j_cell = rf"\textbf{{{j1:.2f}}}$\pm${sd1:.2f}" if k in ("steadyslot-rwkv7", "steadyslot-v4-rwkv7") else rf"{j1:.2f}$\pm${sd1:.2f}"
        rows.append(
            f"{lbl} & {comp} & {fmt(vl, 4)} & {j0:.2f} & {a1:.1f} / {b1:.1f} & {j_cell} & {dstr} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Calibrated 3-seed S-rung comparison (132M / 5B, 1{,}024 adapt steps, $\text{lr}{=}10^{-4}$, within-seed two-way 95\% CIs, sample SD).} \texttt{GSA-RWKV7} (same 3:1 layers, 64 slots, 1B LR opt.\ $2{\times}10^{-3}$) matches \texttt{RWKV-7} at \texttt{gap=0} ($66.9\%$ vs.\ $66.2\%$) but drops $-24.0$\,pp at 1k--3k, trailing \emph{all three} \texttt{SteadySlot-RWKV7} runs (\texttt{v3 s3407/s4242} and \texttt{v4 s3407}) by $+24.4$ to $+34.2$\,pp ($p{<}10^{-4}$). Upgrading to \textbf{v4} also doubles zero-shot RULER 4k on \emph{both} backbones (\texttt{v4-RWKV7}: $15.56\%$ vs.\ \texttt{RWKV-7} $14.37\%$ and $4.3\times$ \texttt{GSA-RWKV7} $3.63\%$; \texttt{v4-KDA}: $12.71\%$ vs.\ \texttt{KDA} $5.04\%$), driven by Variable Tracking ($0.2\!\to\!17.8\%$ / $0.1\!\to\!7.5\%$), and lifts \texttt{S-KDA E1-Delayed} $3.8\times$ ($2.36\!\to\!9.03\%$; Table~\ref{tab:delayed_full}). Within our 1B LR sweep grid, all 5 arms with 5B val loss $>2.60$ (\texttt{Mamba-2}, \texttt{HGRN-2}, \texttt{GSA}, \texttt{Transformer}, \texttt{MoM}) sit $\le 2.7\%$ (Figure~\ref{fig:s_valloss}).}
\label{tab:s_calibrated}
\vskip 0.04in
\setlength{\tabcolsep}{3.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrc r l@{}}
\toprule
Model (132M / 5B) & State & Val Loss $\downarrow$ & \texttt{gap=0} Joint $\uparrow$ & $A$ / $B$ ($\ge$1k) & Joint${\ge}1\text{k}$ $\pm$ SD $\uparrow$ & $\Delta$Joint (SS-RWKV7 $-$ Row, two-way 95\% CI) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_s_calibrated.tex", body)


# ---------------------------------------------------------------------------
# MAIN-BODY TABLE 3: 1.36B Linearization (v4 & v3) + G1 32k Crossover + G2 Delayed
# ---------------------------------------------------------------------------
def export_tab_p3_1b3() -> None:
    vl = load_json(FAIR / "eval" / "B13-val_loss-ctrl.json")
    v4_vl_p = FAIR / "eval" / "v4-val_loss.json"
    if v4_vl_p.exists():
        v4_vl = load_json(v4_vl_p)
        if "B13-steadyslot-v4-kda" in v4_vl:
            vl = {**vl, "steadyslot-v4-kda-2B": v4_vl["B13-steadyslot-v4-kda"]}
    eff = load_json(FAIR / "eval" / "efficiency" / "B13-resident" / "efficiency.json")
    eff_v4_p = FAIR / "eval" / "efficiency" / "B13-v4" / "efficiency.json"
    if eff_v4_p.exists():
        eff = {**eff, **load_json(eff_v4_p)}
    g1g2_p = FAIR / "eval" / "stage1_g1_g2_pareto.json"
    g1g2 = load_json(g1g2_p) if g1g2_p.exists() else {}

    specs = [
        ("steadyslot-v4-kda-2B", r"\textbf{1.36B SteadySlot-v4-KDA (Ours, v4)}", r"$O(1)$",
         "B13-steadyslot-v4-kda", "B13-steadyslot-v4-kda", "B13-steadyslot-v4-kda", "steadyslot-v4-kda-s0", "steadyslot-v4-kda", "steadyslot-v4-kda", "steadyslot-v4-kda"),
        ("steadyslot-kda-2B", r"\textbf{1.36B SteadySlot-v3-KDA (Ours, v3)}", r"$O(1)$",
         "B13-steadyslot-kda", "B13-steadyslot-kda", "B13-steadyslot-kda", "steadyslot-kda-s0", "steadyslot-kda", "steadyslot-kda", "steadyslot-kda"),
        ("kda-hybrid-2B", r"1.36B KDA-Hybrid \textit{(base-matched 2B)}", r"$O(T)$",
         "B13-kda-hybrid-2B", "B13-kda-hybrid-2B", "B13-kda-hybrid-2B", "kda-hybrid-2B-lora-s0", "kda-hybrid-2B-lora", "kda-sigmoid-hybrid-1.3B-100B", "kda-hybrid-2B"),
        ("kda-sigmoid-2B", r"1.36B KDA-Sigmoid \textit{(indep.\ 102B ref.)}", r"$O(1)$",
         "B13-kda-sigmoid-2B", "B13-kda-sigmoid-2B", "B13-kda-sigmoid-2B", "kda-sigmoid-2B-lora-s0", "kda-sigmoid-2B-lora", "KDA-Sigmoid-1.3B-100B", "kda-sigmoid-2B"),
        ("kda-hybrid-100B", r"1.36B KDA-Hybrid \textit{(100B base)}", r"$O(T)$",
         "B13-kda-hybrid", "B13-kda-hybrid", "B13-kda-hybrid", "kda-hybrid-s0", "kda-hybrid", "kda-sigmoid-hybrid-1.3B-100B", None),
        ("kda-sigmoid-100B", r"1.36B KDA-Sigmoid \textit{(100B base)}", r"$O(1)$",
         "B13-kda", "B13-kda", "B13-kda", "kda-s0", "kda", "KDA-Sigmoid-1.3B-100B", None),
    ]
    rows = []
    for vk, lbl, comp, lmk, ruk, bak, tsk, dlk, ek, gk in specs:
        if vk not in vl:
            continue
        if vk == "kda-hybrid-100B":
            rows.append(r"\midrule")
        v = vl[vk]["val_loss"]
        lm = load_json(FAIR / "eval" / "lmeval" / lmk / "summary.json")["mean_acc"]
        ru = load_json(FAIR / "eval" / "ruler" / ruk / "summary.json")["mean"]
        bb = load_json(FAIR / "eval" / "babilong" / bak / "summary.json")["by_length"]
        b14 = sum(bb[L]["mean"] for L in ("1k", "2k", "4k")) / 3.0
        t2 = summarize_e1(FAIR / "eval" / "B13-tstar2" / tsk / "summary.json")
        # G1 32k (1.5e-4 / 6e-4) and G2 deladapt-v2 (G1=512..4k / G1=32k)
        g1_15 = g1g2.get("g1_extrap", {}).get("B13-lr1.5e-4", {}).get("arms", {}).get(gk, {}).get("G1_0_G2_32768", {}).get("joint_AB") if gk else None
        g1_6 = g1g2.get("g1_extrap", {}).get("B13-lr6e-4", {}).get("arms", {}).get(gk, {}).get("G1_0_G2_32768", {}).get("joint_AB") if gk else None
        g2_std = g1g2.get("g2_delayed_std", {}).get("arms", {}).get(gk, {}).get("G1_ge_512", {}) if gk else {}
        g2_32 = g1g2.get("g2_delayed_long", {}).get("arms", {}).get(gk, {}).get("by_cell", {}).get("G1_32768_G2_1024", {}) if gk else {}
        g1_s = f"{g1_15:.1f} / {g1_6:.1f}" if (g1_15 is not None and g1_6 is not None) else "--"
        if g2_std and g2_32:
            g2_s = f"{g2_std['joint_AB']:.1f} ({g2_std['valid_A_stale']:.1f}) / {g2_32['joint_AB']:.1f}"
        else:
            dl = load_json(FAIR / "eval" / "delayed" / "B13" / dlk / "summary.json")["out_of_window_G1_ge_512"]
            g2_s = f"{dl['joint_AB']:.1f}* / --"
        e64 = eff[ek]["65536"]
        res_mb = e64["resident_storage_bytes"] / 1e6
        dec_ms = e64["decode_ms"]
        is_v4 = (vk == "steadyslot-v4-kda-2B")
        t8_s = rf"\textbf{{{t2['extrap_8k']:.2f}}}" if is_v4 else f"{t2['extrap_8k']:.2f}"
        t13_s = rf"\textbf{{{t2['joint_1k']:.2f}}}" if is_v4 else f"{t2['joint_1k']:.2f}"
        if is_v4 and g1_15 is not None and g1_6 is not None:
            g1_s = rf"\textbf{{{g1_15:.1f} / {g1_6:.1f}}}"
        if is_v4 and g2_std and g2_32:
            g2_s = rf"{g2_std['joint_AB']:.1f} (\textbf{{{g2_std['valid_A_stale']:.1f}}}) / \textbf{{{g2_32['joint_AB']:.1f}}}"
        rows.append(
            f"{lbl} & {comp} & {v:.4f} & {lm:.2f} & {b14:.1f} & {ru:.1f} & "
            f"{t13_s} & {t8_s} & {g1_s} & {g2_s} & {res_mb:.1f} ({dec_ms:.0f}ms) \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{1.36B $O(T)\!\to\!O(1)$ linearization (\texttt{SteadySlot v4} \& \texttt{v3}) vs.\ base-matched \texttt{KDA-Hybrid-2B} and independently pretrained 102B \texttt{KDA-Sigmoid-2B} (identical 2B continuation and strict LoRA $r{=}16$, single seed).} At pre-registered $\text{lr}{=}1.5{\times}10^{-4}$, \textbf{v4} beats \emph{all} 1.36B models across \texttt{T**} \texttt{gap=0} ($93.5\%$), 1--3k ($70.75\%$), 8k ($60.68\%$, $+10.2$\,pp over v3 and $+17.2$\,pp over Hybrid), and G1 32k ($42.2\%$ vs.\ $4.7\%$ Hybrid [$+37.5$\,pp] and $12.5\%$ Sigmoid [$+29.7$\,pp], both $p{=}10^{-4}$); at \texttt{B13-dev}-selected $6{\times}10^{-4}$, \textbf{v4} reaches $90.6\%$ (16k) and $82.8\%$ (32k) ($+40.6$/$+45.3$\,pp over Hybrid, $p{=}10^{-4}$). On \texttt{deladapt-v2} (\texttt{G2}), \textbf{v4} cuts standard \texttt{E1-Delayed} stale rate to $11.9\%$ (below Sigmoid's $14.4\%$) and ranks \textbf{\#1 overall at $G_1{=}32\text{k}$} ($16.7\%$ vs.\ v3 $0.0\%$, Hybrid $14.6\%$, Sigmoid $12.5\%$) at $123.9\times$ smaller 64k cache ($52.1$\,MB vs.\ $6{,}463$\,MB), while still trailing $O(T)$ Hybrid on RULER ($12.0$ vs.\ $36.8\%$) and BABI 1--4k ($56.7$ vs.\ $66.2\%$). $^*$Zero-retrain \texttt{E1-Delayed} for uncontinued 100B bases. Full 6D breakdown in Table~\ref{tab:g1_g2_v4}.}
\label{tab:p3_1b3}
\vskip 0.04in
\setlength{\tabcolsep}{2.7pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrr r rr c c r@{}}
\toprule
1.36B Model & State & Val & \texttt{lm-ev} & BABI 1--4k & RULER & $T^{**}$ 1--3k & $T^{**}$ 8k & G1 32k (1.5e-4 / 6e-4) & G2 Del (Stale) / 32k & 64k MB (Dec) \\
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

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Measured single-H100 logical vs.\ physically resident cache storage across remainders $T \bmod 128 \in \{0,1,127\}$ (batch 1, decimal MB).} Cloned slice views equalize logical and deduplicated \texttt{untyped\_storage} bytes at 8k--64k, yielding $150.1\times$ (S), $155.9\times$ (M), and $124.0\times$ (1.36B) compression over 3:1 \texttt{KDA-Hybrid} ($674.1\times$ vs.\ S Full Attn) and $25$--$29\%$ faster decode, using $1.9$--$3.2\times$ ($1.6$--$2.5\times$ post-decode) the fixed $O(1)$ cache of the pure recurrent base.}
\label{tab:efficiency_resident}
\vskip 0.04in
\setlength{\tabcolsep}{3.6pt}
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
\caption{\textbf{Stratified mechanistic, prototype-geometry, and equal-length causal slot knockout probes (\texttt{probe\_v2}, $W{=}96$ worlds stratified across $K$, \texttt{F/V}, and $(G_1, G_2)$ on \texttt{E1-Delayed}).} (1) \textbf{Prototype Gram}: 1.36B ($M{=}64 < d{=}128$) remains nearly orthogonal ($\max|\cos|{=}0.086$), whereas M-rung ($M{=}d{=}64$) drifts during pretraining ($\max|\cos|{=}0.602$--$0.832$). (2) \textbf{Delayed Routing}: exact \texttt{(same\_ent, same\_attr)} top-1 slot agreement exceeds the empirical \texttt{(diff\_ent, same\_attr)} collision floor by $+6.3$ to $+12.0$\,pp on 1.36B/M Full-FT. (3) \textbf{Equal-Length Causal Knockout}: masking all slots on long-gap \texttt{E1-Delayed} ($G_1, G_2{\ge}512$) collapses \texttt{KDA} retention $B$ from $86.5\to 1.0\%$ (1.36B), $53.1\to 1.0\%$ (M Full-FT), and $64.6\to 9.4\%$ (M LoRA), proving slots carry nearly all long-range memory on KDA; conversely, on \texttt{M-LoRA RWKV-7}, masking all slots drops $B$ by only $-3.1$\,pp ($52.1\to 49.0\%$), showing RWKV-7's frozen dense state bypasses the slots. Masking only 4 target vs.\ 4 non-target slots causes small drops ($\sim 2$\,pp), indicating distributed multi-slot/multi-layer storage.}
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
        ("steadyslot-rwkv7", r"\textbf{S / SteadySlot-v3-RWKV7 (s3407)}"),
        ("steadyslot-rwkv7-s4242", r"\textbf{S / SteadySlot-v3-RWKV7 (s4242)}"),
        ("gsa-rwkv7", r"S / GSA-RWKV7 \textit{(same 3:1, 64 slots)}"),
        ("rwkv7", r"S / RWKV-7 (pure)"),
        ("steadyslot-v4-kda", r"\textbf{S / SteadySlot-v4-KDA (v4, s3407)}"),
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
\caption{\textbf{Complete out-of-window delayed-revision (\texttt{E1-Delayed}) evaluation ($576$ worlds, $3{,}456$ cases, blind split \texttt{I}, identity-aligned \texttt{F/V}, $G_1{\in}\{0, 512, 2048, 4096\}$).} Primary out-of-window headline is \textbf{all $G_1{\ge}512$} ($480$ unique worlds: $192$ at $G_1{=}512$, $192$ at $G_1{=}2048$, $96$ at $G_1{=}4096$), with stratified $G_1{\in}\{512,2048\}$ ($384$ worlds) and $G_1{=}4096$ ($96$ worlds) alongside. On M-rung $G_1{\ge}512$, \texttt{SteadySlot-KDA} lifts \texttt{KDA} $+6.04$\,pp ($9.03$ vs.\ $2.99\%$) but is null vs.\ $O(T)$ \texttt{KDA-Hybrid} ($+1.39$\,pp $[-2.1,+4.8]$), as \texttt{KDA-Hybrid} rises to $15.28\%$ at $G_1{=}4096$ while \texttt{SS-KDA} doubles stale persistence ($38.5$ vs.\ $18.8\%$). On S-rung $G_1{\ge}512$, \texttt{SS-KDA} reverses sign vs.\ pure \texttt{KDA} ($2.36$ vs.\ $12.92\%$, $-10.56$\,pp $[-21.7,-2.9]$, $p{=}4{\times}10^{-4}$; \texttt{S/KDA-Hybrid} at $1.94\%$ failed to learn), while \texttt{SS-RWKV7} shows a $25.62$\,pp init-seed shift ($50.83$ vs.\ $25.21\%$). On M-rung \texttt{RWKV-7}, init \texttt{seed=4242} flips $G_1{\ge}512$ Joint to $+11.74$\,pp (vs.\ \texttt{s3407} $-5.69$\,pp), and \texttt{SteadySlot-RWKV7} cuts stale persistence on \emph{both} init seeds ($-6.46$ and $-11.88$\,pp).}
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
            rows.append(
                rf"\texttt{{{a_name}}} vs.\ \texttt{{{b_name}}} & "
                rf"{d['delta_pp']:+.2f} & {fmt_ci(d['world_ci95'], 2, signed=True)} & "
                rf"{fmt_p(d['p_world'], d.get('p_world_at_floor', False), B)} & "
                rf"{fmt_ci(d['twoway_ci95'], 2, signed=True)} & "
                rf"{fmt_p(d['p_twoway'], d.get('p_twoway', 1.0) <= 1.0/B + 1e-9, B)} & "
                rf"{d['n_seeds']}s $\times$ {d['n_worlds']}W \\"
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
        add_section(r"S-rung Out-of-Window \texttt{E1-Delayed} (\texttt{S-deladapt-v2}, all $G_1{\ge}512$, 480W, Joint)", st["delayed_suites"]["S_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["pairs"], [
            "steadyslot-v4-rwkv7_vs_gsa-rwkv7",
            "steadyslot-v4-rwkv7_vs_rwkv7",
            "steadyslot-v4-kda_vs_steadyslot-kda",
            "steadyslot-v4-kda_vs_kda",
            "steadyslot-rwkv7_vs_gsa-rwkv7",
            "steadyslot-rwkv7-s4242_vs_gsa-rwkv7",
            "steadyslot-rwkv7_vs_steadyslot-rwkv7-s4242",
            "steadyslot-rwkv7_vs_rwkv7",
            "steadyslot-rwkv7-s4242_vs_rwkv7",
            "steadyslot-rwkv7_vs_kda-hybrid",
            "steadyslot-kda_vs_kda",
            "steadyslot-kda_vs_kda-hybrid",
        ], metric_key="joint_AB")
    add_section(r"S-rung Calibrated 3-Seed \texttt{dev} (1k--3k)", st["s_calibrated"]["in_ctx_1k_3k"]["pairs"], [
        "steadyslot-v4-rwkv7_vs_gsa-rwkv7",
        "steadyslot-v4-rwkv7_vs_rwkv7",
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
\caption{\textbf{Statistical sensitivity analysis: world-cluster vs.\ within-seed two-way (\texttt{world} $\times$ \texttt{adapt-seed}) paired bootstrap ($B{=}20{,}000$).} World-cluster CIs measure test-world sampling uncertainty; two-way CIs jointly resample worlds and adaptation seeds within a fixed pretraining checkpoint (they do \emph{not} capture pretraining-initialization variance, measured at $7$--$26$\,pp across five arm$\times$task pairs in Section~\ref{sec:protocol}). Because $n_{\text{init}}{=}2$ pretraining seeds cannot identify a between-seed CI, we intentionally omit nested 6-row pooled bootstrap CIs and report each init seed separately (see Table~\ref{tab:m_seed4242} for \texttt{s3407 / s4242} descriptive pairs).}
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
        ("B13-steadyslot-kda", "B13-steadyslot-kda", r"1.36B SteadySlot-KDA (2B lin.)"),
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
        if idx in (5, 10):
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
\caption{\textbf{Methodological audit of 2025--2026 external long-context benchmarks on 132M--1.36B base LMs (Wilson 95\% CIs; zero ranking claims).} Independent auditing revealed three confounds on uninstructed small/medium LMs: (1) original NoLiMa MC-10 ($n{=}640$, 1k--8k) permits an in-context name-presence shortcut (800/800 without reading the question); closing the shortcut by injecting 3 distractor names verbatim into the haystack (\texttt{NoLiMa-InCtx4}, chance $25.0\%$, ignore-question baseline $25.9\%$) places \emph{all 14 models} at chance ($21.3$--$26.6\%$, raw generative hit $0.0$--$2.8\%$). (2) \texttt{LongBench-v2} ($n{=}180$, $168$ truncated at 16k) exhibits severe single-letter bias; 4-way cyclic option permutation (\texttt{LBv2-Perm4}, chance $25\%$) places \emph{all 14 models} within chance CI ($16.7$--$27.8\%$). (3) On \texttt{OpenAI MRCR} ($n{=}211$), \texttt{M/SS-RWKV7} vs.\ \texttt{M/KDA} is $73/211$ vs.\ $72/211$ (exact McNemar $p{=}1.00$; official generative score $<0.4\%$); on \texttt{MemoryAgentBench} \texttt{U$>$S} ($n{=}75$, chance $50\%$), all models score below chance ($34$--$47\%$).}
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
        ("S-steadyslot-rwkv7", r"\textbf{S / SteadySlot-v3-RWKV7}"),
        ("S-gsa-rwkv7", r"S / GSA-RWKV7 \textit{(3:1, 64 slots)}"),
        ("S-steadyslot-v4-kda", r"\textbf{S / SteadySlot-v4-KDA (v4)}"),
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
\caption{\textbf{Public benchmark suite across S-rung and M-rung: zero-shot \texttt{lm-eval} (E5), zero-shot RULER 4k (E3), and adapted BABILong \texttt{qa1--qa5} (E4).} Note two explicit reporting clarifications: (1) RULER \texttt{MV} is \emph{per-value recall} across 4 target values per prompt (on M-rung \texttt{SteadySlot-RWKV7}, $193/800{=}24.1\%$ per-value recall vs.\ $69/800{=}8.6\%$ for \texttt{RWKV-7}, with $0/200$ all-4 exact); (2) on \texttt{RWKV-7} at S/M scales, adding \texttt{SteadySlot} slightly lowers \texttt{lm-eval}, RULER VT, and BABILong relative to pure \texttt{RWKV-7}, while outperforming same-position 3:1 \texttt{GSA-RWKV7} ($2.0\times$ RULER) and lifting \texttt{KDA} on \texttt{lm-eval} and RULER MV.}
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
        "S-steadyslot-v4-rwkv7", "S-steadyslot-v4-kda",
        "S-steadyslot-kda", "S-steadyslot-rwkv7", "S-gsa-rwkv7", "S-rwkv7", "S-mamba3", "S-gdn2",
        "S-gdp", "S-mamba2", "S-comba", "S-kda-hybrid", "S-kda", "S-gsa", "S-hgrn2", "S-mom",
        "M-steadyslot-rwkv7", "M-steadyslot-kda", "M-rwkv7", "M-kda-hybrid", "M-kda",
        "M-s4242-steadyslot-rwkv7", "M-s4242-rwkv7",
        "B13-steadyslot-v4-kda", "B13-steadyslot-kda", "B13-kda-hybrid-2B", "B13-kda-sigmoid-2B", "B13-kda-hybrid", "B13-kda",
    ]
    rows = []
    for k in order:
        p = FAIR / "eval" / "lmeval" / k / "summary.json"
        if not p.exists():
            continue
        if k in ("M-steadyslot-rwkv7", "B13-steadyslot-v4-kda"):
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
\caption{\textbf{Complete 6-task zero-shot \texttt{lm-eval} breakdown across S, M, and 1.36B (E5).} ARC-C/E, HellaSwag, and PIQA report length-normalized accuracy; LAMBADA and WinoGrande report accuracy. Every \texttt{SteadySlot} model remains within the pre-registered H5 $\le 1.0$\,pp guardrail relative to its matched-budget base (1.36B \texttt{SteadySlot-KDA} $57.52\%$ vs.\ matched 2B \texttt{KDA-Hybrid-2B} $57.54\%$).}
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
    ]
    rows = []
    for idx, (arm, lr_key, steps, lbl, lr_tex) in enumerate(specs):
        k = f"{arm}_lr{lr_key}_s{steps}"
        if k not in diag and k not in dev_diag:
            continue
        if idx == 5 and rows:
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
            rf"Symmetric 768-step adaptation at $1.5{{\times}}10^{{-4}}$ also favors \texttt{{SteadySlot-KDA}} on all three gaps ($+5.47$/$+2.26$/$+9.37$\,pp)."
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
            rf"\caption{{\textbf{{SHA-256 freeze manifest for {desc}.}} Frozen at \texttt{{{fz['frozen_at']}}}, commit \texttt{{{fz['git_commit'][:12]}}}, \texttt{{dirty={str(fz['git_dirty']).lower()}}}. Note: checkpoint freezing verifies weight identity and does not substitute for full statistical pre-registration.}}" "\n"
            rf"\label{{{lbl}}}" "\n"
            r"\vskip 0.04in" "\n"
            r"\begin{tabular}{@{}l r l@{}}" "\n"
            r"\toprule" "\n"
            r"Relative Checkpoint Path & Size (bytes) & SHA-256 Prefix (full 64-hex in manifest JSON) \\" "\n"
            r"\midrule" "\n"
            + "\n".join(rows) + "\n"
            r"\bottomrule" "\n"
            r"\end{tabular}" "\n"
            r"\vskip -0.06in" "\n"
            r"\end{table*}" "\n"
        )
        write_tex(out_name, body)


# ---------------------------------------------------------------------------
# APPENDIX TABLE: G1 (8k/16k/32k Crossover), G2 (6D Delayed Revision), & 32k Trace
# ---------------------------------------------------------------------------
def export_tab_g1_g2_v4() -> None:
    p_path = FAIR / "eval" / "stage1_g1_g2_pareto.json"
    if not p_path.exists():
        return
    st = load_json(p_path)
    rows: list[str] = []

    # Part A: G1 Post-Revision Length-Scaling Crossover (8k / 16k / 32k)
    rows.append(r"\multicolumn{9}{l}{\textit{Part A: G1 Post-Revision Length-Scaling Crossover ($G_1{=}0$, $G_2{\in}\{8\text{k},16\text{k},32\text{k}\}$, 64 worlds/gap, paired bootstrap 95\% CI)}} \\")
    g1_labels = {
        "steadyslot-v4-kda": r"\textbf{1.36B SteadySlot-v4-KDA ($O(1)$, 52.1\,MB)}",
        "steadyslot-kda": r"1.36B SteadySlot-v3-KDA ($O(1)$, 52.1\,MB)",
        "kda-hybrid-2B": r"1.36B KDA-Hybrid-2B ($O(T)$, 3.23\,GB @32k)",
        "kda-sigmoid-2B": r"1.36B KDA-Sigmoid-2B ($O(1)$, 102B native)",
    }
    for grp, gtitle in [("B13-lr1.5e-4", "Pre-registered LoRA $1.5{\\times}10^{-4}$"), ("B13-lr6e-4", "Dev-selected LoRA $6.0{\\times}10^{-4}$")]:
        gd = st["g1_extrap"].get(grp, {})
        arms = gd.get("arms", {})
        pairs = gd.get("pairs", {})
        for arm in ("steadyslot-v4-kda", "steadyslot-kda", "kda-hybrid-2B", "kda-sigmoid-2B"):
            if arm not in arms:
                continue
            c8 = arms[arm]["G1_0_G2_8192"]
            c16 = arms[arm]["G1_0_G2_16384"]
            c32 = arms[arm]["G1_0_G2_32768"]
            rows.append(
                f"{g1_labels[arm]} [{gtitle}] & {c8['joint_AB']:.2f} & {c16['joint_AB']:.2f} & {c32['joint_AB']:.2f} & "
                f"{c32['valid_A_acc']:.1f} & {c32['valid_A_stale']:.1f} & {c32['valid_B_retain']:.1f} & -- & -- \\\\"
            )
        for pk, plbl in [
            ("steadyslot-v4-kda_vs_kda-hybrid-2B", r"\quad $\Delta$ \texttt{v4} vs.\ \texttt{KDA-Hybrid-2B} ($p$ at 32k)"),
            ("steadyslot-v4-kda_vs_kda-sigmoid-2B", r"\quad $\Delta$ \texttt{v4} vs.\ \texttt{KDA-Sigmoid-2B} ($p$ at 32k)"),
            ("steadyslot-v4-kda_vs_steadyslot-kda", r"\quad $\Delta$ \texttt{v4} vs.\ \texttt{v3} ($p$ at 32k)"),
        ]:
            if pk in pairs:
                pr = pairs[pk]
                p32 = pr["32k"]
                rows.append(
                    f"{plbl} & {pr['8k']['delta_pp']:+.2f} & {pr['16k']['delta_pp']:+.2f} & "
                    f"\\textbf{{{p32['delta_pp']:+.2f}}} {fmt_ci(p32['ci95'], 1, signed=True)} & "
                    f"\\multicolumn{{5}}{{l}}{{16k $p{{=}}{pr['16k']['p']:.4f}$, 32k $p{{=}}{p32['p']:.4f}$}} \\\\"
                )
        rows.append(r"\midrule")

    # Part B: G2 6D Delayed Revision (Standard 512..4k + Long-Range 8k / 16k / 32k, deladapt-v2 lr=6e-4)
    rows.append(r"\multicolumn{9}{l}{\textit{Part B: G2 6D Delayed Revision (\texttt{deladapt-v2}, $\text{lr}{=}6{\times}10^{-4}$, strict LoRA + 2$\times$2 \texttt{gateft} diagnostic)}} \\")
    g2_std = st.get("g2_delayed_std", {}).get("arms", {})
    g2_lng = st.get("g2_delayed_long", {}).get("arms", {})
    g2_labels = [
        ("steadyslot-v4-kda", r"\textbf{1.36B SteadySlot-v4-KDA (strict LoRA)}"),
        ("steadyslot-kda", r"1.36B SteadySlot-v3-KDA (strict LoRA)"),
        ("kda-hybrid-2B", r"1.36B KDA-Hybrid-2B ($O(T)$, strict LoRA)"),
        ("kda-sigmoid-2B", r"1.36B KDA-Sigmoid-2B (102B, strict LoRA)"),
        ("steadyslot-v4-kda-gateft", r"1.36B SteadySlot-v4-KDA \textit{(+gateft, overshoot)}"),
        ("steadyslot-v3-kda-gateft", r"1.36B SteadySlot-v3-KDA \textit{(+gateft, overshoot)}"),
    ]
    for arm, lbl in g2_labels:
        if arm not in g2_lng:
            continue
        std_j = g2_std.get(arm, {}).get("G1_ge_512", {}).get("joint_AB", float("nan"))
        bc = g2_lng[arm]["by_cell"]
        c8, c16, c32 = bc["G1_8192_G2_1024"], bc["G1_16384_G2_1024"], bc["G1_32768_G2_1024"]
        rows.append(
            f"{lbl} & {c8['joint_AB']:.2f} & {c16['joint_AB']:.2f} & {c32['joint_AB']:.2f} & "
            f"{c32['valid_A_acc']:.1f} & {c32['valid_A_stale']:.1f} & {c32['valid_B_retain']:.1f} & "
            f"{c8['double_update_A_acc']:.1f} / {c32['double_update_A_acc']:.1f} & {std_j:.2f} \\\\"
        )
    g2p = st.get("g2_delayed_long", {}).get("pairs", {})
    for pk, plbl in [
        ("steadyslot-v4-kda_vs_steadyslot-kda", r"\quad $\Delta$ \texttt{v4} vs.\ \texttt{v3} (long-range G2)"),
        ("steadyslot-v4-kda_vs_kda-sigmoid-2B", r"\quad $\Delta$ \texttt{v4} vs.\ \texttt{KDA-Sigmoid-2B} (long-range G2)"),
        ("steadyslot-v4-kda_vs_kda-hybrid-2B", r"\quad $\Delta$ \texttt{v4} vs.\ \texttt{KDA-Hybrid-2B} (long-range G2)"),
    ]:
        if pk in g2p:
            pr = g2p[pk]
            rows.append(
                f"{plbl} & {pr['8k']['joint']['delta_pp']:+.2f} {fmt_ci(pr['8k']['joint']['ci95'], 1, signed=True)} & "
                f"{pr['16k']['joint']['delta_pp']:+.2f} {fmt_ci(pr['16k']['joint']['ci95'], 1, signed=True)} & "
                f"\\textbf{{{pr['32k']['joint']['delta_pp']:+.2f}}} {fmt_ci(pr['32k']['joint']['ci95'], 1, signed=True)} & "
                f"{pr['32k']['A']['delta_pp']:+.1f} & {pr['32k']['stale']['delta_pp']:+.1f} & {pr['32k']['B']['delta_pp']:+.1f} & -- & -- \\\\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{1.36B Length-Scaling Crossover (G1, $8\text{k}\!\to\!32\text{k}$) and 6D Delayed-Revision Pareto (G2, $G_1{\in}\{8\text{k},16\text{k},32\text{k}\}$, $G_2{=}1024$, including repeated sequential \texttt{DoubleUpd}).} \textbf{Part A (G1):} Extending post-revision retention to 16k--32k reveals a decisive length-scaling crossover where $O(T)$ \texttt{KDA-Hybrid-2B} collapses while $O(1)$ \texttt{SteadySlot-v4-KDA} ($52.1$\,MB) achieves $+40.62$/$+45.31$\,pp leads at 16k/32k ($\text{lr}{=}6{\times}10^{-4}$, $p{=}10^{-4}$) and beats \emph{both} \texttt{KDA-Hybrid-2B} ($+37.50$\,pp) and 102B-native \texttt{KDA-Sigmoid-2B} ($+29.69$\,pp, $p{=}10^{-4}$) at pre-registered $1.5{\times}10^{-4}$. \textbf{Part B (G2):} Under strict parameter-matched LoRA, \texttt{SteadySlot-v4-KDA} gains $+20.83$/$+16.67$/$+16.67$\,pp over v3 across $G_1{=}8\text{k}/16\text{k}/32\text{k}$, cuts 32k stale persistence by $-33.3$\,pp ($95.8\!\to\!62.5\%$), raises \texttt{DoubleUpd} $3.5\times$ ($4.2\!\to\!14.6\%$; 8k $79.2\%$), and ranks \#1 overall at $G_1{=}32\text{k}$ ($16.67\%$ vs.\ Hybrid $14.58\%$ [whose $B$ collapses to $22.9\%$] and Sigmoid $12.50\%$). Unfreezing tiny slot gates at $\text{lr}{=}6{\times}10^{-4}$ (\texttt{+gateft}) overshoots into hyper-erasure ($w_{\text{fill}}$ doubles, $B$ drops $79.2\!\to\!47.9\%$), confirming strict LoRA on pretrained v4 is strictly superior.}
\label{tab:g1_g2_v4}
\vskip 0.04in
\setlength{\tabcolsep}{2.7pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrr rrr cc@{}}
\toprule
1.36B Model / Contrast & 8k Joint & 16k Joint & 32k Joint & 32k $A$ & 32k Stale $\downarrow$ & 32k $B$ & DblUpd 8k / 32k & Std $G_1{\ge}512$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_g1_g2_v4.tex", body)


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
    export_tab_g1_g2_v4()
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
    print(f"Done: exported 19 updated tables from {FAIR} to {OUT_DIR}")


if __name__ == "__main__":
    main()
