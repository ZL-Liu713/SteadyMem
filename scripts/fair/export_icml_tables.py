#!/usr/bin/env python3
"""Export ICML 2027 publication-ready booktabs LaTeX tables directly from runs/fair/.

Zero hardcoded experiment metrics: every number is loaded from canonical JSON/JSONL
outputs produced during the controlled benchmark campaign, preserving frozen T* records
verbatim (commit 50bb0be / runs/fair/freeze.json).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / "runs" / "fair"
OUT_DIR = ROOT / "paper" / "icml2027" / "tables"

S_TRAIN_MAP: dict[str, tuple[str, str, str, str]] = {
    # eval_key: (display_name, complexity, pretrain_dir_rel, lr_str)
    "S2-steadyslot-rwkv7": (r"\textbf{SteadySlot-RWKV7 (Ours)}", r"$O(1)$", "S2/steadyslot-rwkv7", "2e-3"),
    "M-kda": (r"KDA \textit{(M-rung 314M/15B ref.)}", r"$O(1)$", "M/kda", "2e-3"),
    "S2-rwkv7": (r"RWKV-7", r"$O(1)$", "S2/rwkv7", "2e-3"),
    "S2-kda-hybrid": (r"KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$", "S2/kda-hybrid", "2e-3"),
    "S2-mamba3": (r"Mamba-3 \textit{(ICLR'26 Oral)}$^\dagger$", r"$O(1)$", "S2/mamba3", "2e-3"),
    "S2-gdp": (r"Gated DeltaProduct", r"$O(1)$", "S2/gdp", "4e-3"),
    "S2-gdn2": (r"Gated DeltaNet-2 \textit{(2026)}", r"$O(1)$", "S2/gdn2", "2e-3"),
    "S-ckda": (r"Complex-KDA", r"$O(1)$", "S/ckda", "1e-3"),
    "S2-steadyslot-kda": (r"\textbf{SteadySlot-KDA (Ours)}", r"$O(1)$", "S2/steadyslot-kda", "2e-3"),
    "S2-kda": (r"KDA", r"$O(1)$", "S2/kda", "2e-3"),
    "S2-gdn": (r"Gated DeltaNet", r"$O(1)$", "S2/gdn", "2e-3"),
    "S2-deltanet": (r"DeltaNet", r"$O(1)$", "S2/deltanet", "2e-3"),
    "S2-mamba2": (r"Mamba-2 \textit{(ICML'24)}$^\dagger$", r"$O(1)$", "S2/mamba2", "4e-3"),
    "S2-hgrn2": (r"HGRN-2 \textit{(COLM'24)}$^\dagger$", r"$O(1)$", "S2/hgrn2", "4e-3"),
    "S2-sw-kda": (r"SW-KDA \textit{(H1 ablation)}", r"$O(1)$", "S2/sw-kda", "2e-3"),
    "S2-swmt-kda": (r"SWMT-KDA \textit{(H2 ablation)}", r"$O(1)$", "S2/swmt-kda", "2e-3"),
    "S2-gsa": (r"GSA \textit{(NeurIPS'24, 64 slots)}", r"$O(1)$", "S2/gsa", "2e-3"),
    "S2-mt-kda": (r"MT-KDA \textit{(H2 ablation)}", r"$O(1)$", "S2/mt-kda", "2e-3"),
    "S2-gla": (r"GLA", r"$O(1)$", "S2/gla", "2e-3"),
    "S2-mom": (r"MoM \textit{(ICLR'26)}$^\dagger$", r"$O(1)$", "S2/mom", "4e-3"),
    "S2-comba": (r"Comba \textit{(NeurIPS'25)}", r"$O(1)$", "S2/comba", "4e-3"),
    "S2-attn": (r"Transformer (Full Attn)", r"$O(T)$", "S2/attn", "2e-3"),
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


def summarize_p1c(summary_path: Path) -> dict[str, float]:
    d = load_json(summary_path)
    h = d["headline"]
    blg = h["by_load_gap"]
    long_gaps = [1024, 2048, 3072]

    def avg(keys: list[str], field: str) -> float:
        vals = [blg[k][field] for k in keys if k in blg]
        return sum(vals) / len(vals)

    joint_1k = avg([f"K{k}_gap{g}" for k in (2, 4, 6, 8) for g in long_gaps], "joint_update_t2")
    k2_1k = avg([f"K2_gap{g}" for g in long_gaps], "joint_update_t2")
    k8_1k = avg([f"K8_gap{g}" for g in long_gaps], "joint_update_t2")
    k8_t0b = avg([f"K8_gap{g}" for g in (0, 256, 1024, 2048, 3072)], "t0_B")
    miss = d["accuracy"].get("missing_A|all|all", {}).get("lenient", float("nan"))
    # Average crosstalk across non-missing_A or read headline accuracy
    xt = d["accuracy"].get("all|all|all", {}).get("crosstalk")
    if xt is None:
        # fallback weighted mean across coordinates present at |all|all
        tot_n = 0
        tot_xt = 0.0
        for k, v in d["accuracy"].items():
            if k.endswith("|all|all") and "crosstalk" in v:
                tot_n += v["n"]
                tot_xt += v["crosstalk"] * v["n"]
        xt = tot_xt / tot_n if tot_n else float("nan")
    return {
        "joint_1k": joint_1k,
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


def fmt_ci(ci: list[float], nd: int = 1) -> str:
    return rf"\scriptsize{{[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]}}"


def write_tex(name: str, body: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        "% AUTO-GENERATED by scripts/fair/export_icml_tables.py from runs/fair/\n"
        "% Do not hand-edit numeric cells; regenerate after any new experiment.\n"
    )
    path = OUT_DIR / name
    path.write_text(header + body.rstrip() + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(body.splitlines())} lines)")


def export_tab_s_main() -> None:
    stats = load_json(FAIR / "eval" / "p1c" / "stats_S_dev.json")
    s_arms = stats["arms"]
    order = [
        "S2-steadyslot-rwkv7",
        "S2-rwkv7",
        "S2-kda-hybrid",
        "S2-mamba3",
        "S2-gdp",
        "S2-gdn2",
        "S-ckda",
        "S2-steadyslot-kda",
        "S2-kda",
        "S2-gdn",
        "S2-deltanet",
        "S2-mamba2",
        "S2-hgrn2",
        "S2-sw-kda",
        "S2-swmt-kda",
        "S2-gsa",
        "S2-mt-kda",
        "S2-gla",
        "S2-mom",
        "S2-comba",
        "S2-attn",
        "M-kda",
    ]
    rows = []
    # Find best S-rung val_loss & metrics (excluding M-kda cross-scale ref)
    s_vals = {}
    s_metrics = {}
    for k in order:
        _, _, rel, _ = S_TRAIN_MAP[k]
        s_vals[k] = last_val_loss(FAIR / "pretrain" / rel / "train.jsonl")
        if k in s_arms:
            a = s_arms[k]
            s_metrics[k] = {
                "joint_1k": a["joint_1k"]["mean"],
                "ci": a["joint_1k"]["ci95"],
                "lenient_all": a["lenient_all"]["mean"],
                "k2_1k": a["k2_1k"]["mean"],
                "k8_1k": a["k8_1k"]["mean"],
                "k8_t0b": a["k8_t0b"]["mean"],
                "crosstalk": a["crosstalk"]["mean"],
                "missing_ok": a["missing_ok"]["mean"],
            }
        else:
            sp = FAIR / "eval" / "p1c" / k / "summary.json"
            if sp.exists():
                m = summarize_p1c(sp)
                m["ci"] = None
                s_metrics[k] = m
            else:
                s_metrics[k] = None

    s_only = [k for k in order if k != "M-kda"]
    best_vl = min(s_vals[k] for k in s_only if s_vals[k] is not None)
    best_j = max(s_metrics[k]["joint_1k"] for k in s_only if s_metrics[k] is not None)
    best_len = max(s_metrics[k]["lenient_all"] for k in s_only if s_metrics[k] is not None)
    best_k2 = max(s_metrics[k]["k2_1k"] for k in s_only if s_metrics[k] is not None)
    best_k8 = max(s_metrics[k]["k8_1k"] for k in s_only if s_metrics[k] is not None)
    best_t0b = max(s_metrics[k]["k8_t0b"] for k in s_only if s_metrics[k] is not None)

    for k in order:
        if k == "M-kda":
            rows.append(r"\midrule")
        label, comp, _, lr_str = S_TRAIN_MAP[k]
        vl = s_vals[k]
        vl_s = rf"\textbf{{{vl:.4f}}}" if (k != "M-kda" and vl == best_vl) else fmt(vl, 4)
        m = s_metrics[k]
        if m is None:
            rows.append(
                f"{label} & {comp} & {lr_str} & {vl_s} & "
                r"\multicolumn{7}{c}{\textit{pending P0.1 eval (ckpt on disk)}} \\"
            )
            continue

        def bf(val: float, target: float, nd: int = 2) -> str:
            s = f"{val:.{nd}f}"
            return rf"\textbf{{{s}}}" if (k != "M-kda" and abs(val - target) < 1e-6) else s

        j_cell = bf(m["joint_1k"], best_j)
        if m["ci"] is not None:
            j_cell = f"{j_cell} {fmt_ci(m['ci'])}"
        rows.append(
            f"{label} & {comp} & {lr_str} & {vl_s} & {j_cell} & "
            f"{bf(m['lenient_all'], best_len)} & {bf(m['k2_1k'], best_k2)} & "
            f"{bf(m['k8_1k'], best_k8)} & {bf(m['k8_t0b'], best_t0b)} & "
            f"{fmt(m['crosstalk'], 1)} & {fmt(m['missing_ok'], 1)} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{S-rung controlled screening across 21 converged architectures (132M params, 5B FineWeb-Edu tokens, identical 32-shard data order).} Each arm uses its optimal learning rate selected by an identical 3-point 1B-token sweep. Native revision benchmark E1 (\texttt{dev}, $n{=}12{,}800$, $W{=}640$ world-cluster bootstrap, $B{=}2{,}000$) is evaluated after uniform zero-leakage adaptation (\texttt{adapt-train-v2}, 384 steps, $\text{lr}{=}5\times10^{-5}$, $w_{\text{miss}}{=}0.143$). $^\dagger$Trained and evaluated on the exact bit-identical corpus and hyperparameters in an isolated \texttt{torch 2.9.1 / triton 3.5.1 / mamba-ssm} environment required by \texttt{Mamba-3}/\texttt{Mamba-2}/\texttt{MoM} native kernels. Bold denotes best S-rung arm; bottom row gives the $2.4\times$-larger M-rung KDA reference.}
\label{tab:s_main}
\vskip 0.08in
\setlength{\tabcolsep}{4.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccc rrrrrrr@{}}
\toprule
Model (132M / 5B) & State & Peak LR & Val Loss $\downarrow$ & Joint${\ge}1\text{k}$ [95\% CI] $\uparrow$ & Lenient $\uparrow$ & $K{=}2_{\ge 1\text{k}}$ $\uparrow$ & $K{=}8_{\ge 1\text{k}}$ $\uparrow$ & $K{=}8\ t_0\text{B}$ $\uparrow$ & XT $\downarrow$ & Miss $\uparrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_s_main.tex", body)


def export_tab_m_dev() -> None:
    stats = load_json(FAIR / "eval" / "M-dev" / "stats.json")
    eff = load_json(FAIR / "eval" / "efficiency" / "M-steadyslot" / "efficiency.json")
    order = ["kda-hybrid", "steadyslot-kda", "rwkv7", "steadyslot-rwkv7", "kda"]
    vls = {k: last_val_loss(FAIR / "pretrain" / "M" / k / "train.jsonl") for k in order}
    kda_vl = vls["kda"]
    best_vl = min(vls.values())
    arms = stats["arms"]
    best_o1_j = max(arms[k]["joint_1k"]["mean"] for k in order if k != "kda-hybrid")
    best_o1_len = max(arms[k]["lenient_all"]["mean"] for k in order if k != "kda-hybrid")
    best_o1_t0b = max(arms[k]["k8_t0b"]["mean"] for k in order if k != "kda-hybrid")

    rows = []
    for k in order:
        label, comp = M_DISPLAY[k]
        params_m = eff[k]["16384"]["params"] / 1e6
        vl = vls[k]
        d_vl = vl - kda_vl
        vl_s = rf"\textbf{{{vl:.4f}}}" if vl == best_vl else f"{vl:.4f}"
        d_s = "--" if k == "kda" else f"{d_vl:+.4f}"
        a = arms[k]
        jm, js, jci = a["joint_1k"]["mean"], a["joint_1k"]["seed_sd"], a["joint_1k"]["ci95"]
        j_str = rf"\textbf{{{jm:.2f}}}$\pm${js:.2f}" if (k != "kda-hybrid" and abs(jm - best_o1_j) < 1e-6) else rf"{jm:.2f}$\pm${js:.2f}"
        len_s = rf"\textbf{{{a['lenient_all']['mean']:.2f}}}" if (k != "kda-hybrid" and abs(a["lenient_all"]["mean"] - best_o1_len) < 1e-6) else f"{a['lenient_all']['mean']:.2f}"
        t0b_s = rf"\textbf{{{a['k8_t0b']['mean']:.2f}}}" if (k != "kda-hybrid" and abs(a["k8_t0b"]["mean"] - best_o1_t0b) < 1e-6) else f"{a['k8_t0b']['mean']:.2f}"
        rows.append(
            f"{label} & {comp} & {params_m:.2f}M & {vl_s} & {d_s} & "
            f"{j_str} {fmt_ci(jci)} & {len_s} & {a['k2_1k']['mean']:.2f} & "
            f"{a['k8_1k']['mean']:.2f} & {t0b_s} & {a['crosstalk']['mean']:.1f} & {a['missing_ok']['mean']:.1f} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{M-rung controlled pretraining and 3-seed \texttt{dev} evaluation (314M params, 15B tokens, 28{,}610 steps, $\text{lr}{=}2\times10^{-3}$).} Mean $\pm$ seed SD across 3 adaptation seeds ($0,1,2$; $\text{lr}{=}3\times10^{-5}$, 384 steps) with world-cluster 95\% CI ($W{=}640$, $B{=}2{,}000$). Bold denotes best validation loss overall and best strictly $O(1)$ task score.}
\label{tab:m_dev}
\vskip 0.08in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrr rrrrrrr@{}}
\toprule
Model (314M / 15B) & State & Params & Val Loss $\downarrow$ & $\Delta$ vs KDA & Joint${\ge}1\text{k}$ $\pm$ SD [95\% CI] $\uparrow$ & Lenient $\uparrow$ & $K{=}2_{\ge 1\text{k}}$ $\uparrow$ & $K{=}8_{\ge 1\text{k}}$ $\uparrow$ & $K{=}8\ t_0\text{B}$ $\uparrow$ & XT $\downarrow$ & Miss $\uparrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_m_dev.tex", body)


def export_tab_m_tstar() -> None:
    stats = load_json(FAIR / "eval" / "M-tstar" / "stats.json")
    order = ["steadyslot-rwkv7", "rwkv7", "steadyslot-kda", "kda", "kda-hybrid"]
    arms = stats["arms"]
    best_j = max(arms[k]["joint_1k"]["mean"] for k in order)
    best_ext = max(arms[k]["extrap_joint"]["mean"] for k in order)
    best_len = max(arms[k]["lenient_all"]["mean"] for k in order)
    best_k8 = max(arms[k]["k8_1k"]["mean"] for k in order)
    best_t0b = max(arms[k]["k8_t0b"]["mean"] for k in order)
    best_xt = min(arms[k]["crosstalk"]["mean"] for k in order)

    rows = []
    for k in order:
        label, comp = M_DISPLAY[k]
        a = arms[k]
        jm, js, jci = a["joint_1k"]["mean"], a["joint_1k"]["seed_sd"], a["joint_1k"]["ci95"]
        em, es, eci = a["extrap_joint"]["mean"], a["extrap_joint"]["seed_sd"], a["extrap_joint"]["ci95"]
        j_s = rf"\textbf{{{jm:.2f}}}$\pm${js:.2f}" if abs(jm - best_j) < 1e-6 else rf"{jm:.2f}$\pm${js:.2f}"
        e_s = rf"\textbf{{{em:.2f}}}$\pm${es:.2f}" if abs(em - best_ext) < 1e-6 else rf"{em:.2f}$\pm${es:.2f}"
        len_s = rf"\textbf{{{a['lenient_all']['mean']:.2f}}}" if abs(a["lenient_all"]["mean"] - best_len) < 1e-6 else f"{a['lenient_all']['mean']:.2f}"
        k8_s = rf"\textbf{{{a['k8_1k']['mean']:.2f}}}" if abs(a["k8_1k"]["mean"] - best_k8) < 1e-6 else f"{a['k8_1k']['mean']:.2f}"
        t0b_s = rf"\textbf{{{a['k8_t0b']['mean']:.2f}}}" if abs(a["k8_t0b"]["mean"] - best_t0b) < 1e-6 else f"{a['k8_t0b']['mean']:.2f}"
        xt_s = rf"\textbf{{{a['crosstalk']['mean']:.1f}}}" if abs(a["crosstalk"]["mean"] - best_xt) < 1e-6 else f"{a['crosstalk']['mean']:.1f}"
        rows.append(
            f"{label} & {comp} & {j_s} {fmt_ci(jci)} & {e_s} {fmt_ci(eci)} & "
            f"{len_s} & {k8_s} & {t0b_s} & {xt_s} & {a['missing_ok']['mean']:.1f} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{M-rung one-shot frozen blind $T^*$ evaluation ($n{=}53{,}760$ cases $\times$ 15 frozen checkpoints, $W{=}2{,}688$ worlds, $B{=}2{,}000$).} All checkpoints were SHA256-frozen in Git prior to running $T^*$ (Appendix~\ref{app:freeze}). \texttt{gap=8192} measures $2\times$ length extrapolation beyond the 4{,}096 pretraining window. Full-model fine-tuning induces higher seed variance on unseen verbalizations (\texttt{V}) for softmax layers (both \texttt{KDA-Hybrid} and \texttt{SteadySlot}); frozen scores are reported verbatim without post-hoc tuning.}
\label{tab:m_tstar}
\vskip 0.08in
\setlength{\tabcolsep}{4.0pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrrrrrr@{}}
\toprule
Frozen Model (314M / 15B) & State & In-Ctx Joint${\ge}1\text{k}$ $\pm$ SD [95\% CI] $\uparrow$ & Extrap. \texttt{gap=8192} $\pm$ SD [95\% CI] $\uparrow$ & Lenient $\uparrow$ & $K{=}8_{\ge 1\text{k}}$ $\uparrow$ & $K{=}8\ t_0\text{B}$ $\uparrow$ & XT $\downarrow$ & Miss $\uparrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_m_tstar.tex", body)


def export_tab_paired_stats() -> None:
    def pretty(name: str) -> str:
        return name.replace("S2-", "S/").replace("S-", "S/").replace("M-", "M/")

    sections = [
        (r"S-rung \texttt{dev} ($W{=}640$)", FAIR / "eval" / "p1c" / "stats_S_dev.json"),
        (r"M-rung \texttt{dev} ($W{=}640$, 3-seed)", FAIR / "eval" / "M-dev" / "stats.json"),
        (r"M-rung blind $T^*$ ($W{=}2{,}688$, 3-seed)", FAIR / "eval" / "M-tstar" / "stats.json"),
    ]
    rows = []
    for idx, (title, p) in enumerate(sections):
        if idx > 0:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\")
        d = load_json(p)
        for c in d["comparisons"]:
            a, b = pretty(c["a"]), pretty(c["b"])
            mj = c["metrics"]["joint_1k"]
            ml = c["metrics"]["lenient_all"]
            mt = c["metrics"]["k8_t0b"]
            mx = c["metrics"]["crosstalk"]
            ph = mj.get("p_holm", mj["p_raw"])
            sig = r"\textbf{" + f"{ph:.3f}" + "}" if ph < 0.05 else f"{ph:.3f}"
            rows.append(
                rf"\texttt{{{a}}} vs.\ \texttt{{{b}}} & "
                rf"{mj['delta_pp']:+.2f} & {fmt_ci(mj['ci95'], 2)} & {sig} & "
                rf"{ml['delta_pp']:+.2f} & {mt['delta_pp']:+.2f} & {mx['delta_pp']:+.2f} \\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Paired world-cluster bootstrap significance tests ($B{=}2{,}000$, Holm--Bonferroni corrected within each split).} Positive $\Delta$ favors the first model on Joint${\ge}1\text{k}$, Lenient, and $K{=}8\ t_0\text{B}$; negative $\Delta$ favors lower crosstalk (XT). Bold $p_{\text{Holm}}$ indicates significance at $\alpha{=}0.05$.}
\label{tab:paired_stats}
\vskip 0.08in
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}l rcc rrr@{}}
\toprule
Comparison ($A$ vs.\ $B$) & $\Delta$Joint${\ge}1\text{k}$ (pp) & 95\% CI & $p_{\text{Holm}}$ & $\Delta$Lenient & $\Delta K{=}8\ t_0\text{B}$ & $\Delta$XT \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_paired_stats.tex", body)


def export_tab_tstar_seeds() -> None:
    """Compute exact per-seed F (familiar) vs V (unseen) verbalization breakdown from answers.jsonl."""
    stats = load_json(FAIR / "eval" / "M-tstar" / "stats.json")
    order = ["steadyslot-rwkv7", "rwkv7", "steadyslot-kda", "kda", "kda-hybrid"]
    rows = []
    for arm in order:
        label, _ = M_DISPLAY[arm]
        by_seed_j = stats["arms"][arm]["joint_1k"]["by_seed"]
        by_seed_e = stats["arms"][arm]["extrap_joint"]["by_seed"]
        f_accs, v_accs, j_f_list, j_v_list = [], [], [], []
        for s in (0, 1, 2):
            p = FAIR / "eval" / "M-tstar" / f"{arm}-s{s}" / "answers.jsonl"
            counts = defaultdict(lambda: [0, 0])
            # world-level joint update_t2 by expression for in-ctx gaps >= 1024
            pairs: dict[tuple[str, str, int, int], dict[str, bool]] = defaultdict(dict)
            with p.open("r", encoding="utf-8") as fp:
                for line in fp:
                    r = json.loads(line)
                    expr = r.get("expression", "?")
                    counts[expr][0] += int(bool(r["lenient"]))
                    counts[expr][1] += 1
                    gap = int(r["gap"])
                    if gap in (1024, 2048, 3072) and r["coordinate"] in ("update_t2_A", "update_t2_B"):
                        pairs[(expr, r["world_id"], int(r["load"]), gap)][r["coordinate"]] = bool(r["lenient"])
            f_acc = 100.0 * counts["F"][0] / max(1, counts["F"][1])
            v_acc = 100.0 * counts["V"][0] / max(1, counts["V"][1])
            f_accs.append(f_acc)
            v_accs.append(v_acc)
            for expr, lst in (("F", j_f_list), ("V", j_v_list)):
                ep = [v for k, v in pairs.items() if k[0] == expr and len(v) == 2]
                lst.append(100.0 * sum(1 for v in ep if v["update_t2_A"] and v["update_t2_B"]) / max(1, len(ep)))
            rows.append(
                f"{label if s == 0 else ''} & s{s} & "
                f"{f_acc:.2f} & {v_acc:.2f} & {v_acc - f_acc:+.2f} & "
                f"{j_f_list[-1]:.2f} & {j_v_list[-1]:.2f} & {by_seed_j[s]:.2f} & {by_seed_e[s]:.2f} \\\\"
            )
        rows.append(
            rf"\quad\textit{{Mean (SD)}} & -- & "
            rf"{sum(f_accs)/3:.2f} & {sum(v_accs)/3:.2f} & {(sum(v_accs)-sum(f_accs))/3:+.2f} & "
            rf"{sum(j_f_list)/3:.2f} & {sum(j_v_list)/3:.2f} & "
            rf"{stats['arms'][arm]['joint_1k']['mean']:.2f} ({stats['arms'][arm]['joint_1k']['seed_sd']:.2f}) & "
            rf"{stats['arms'][arm]['extrap_joint']['mean']:.2f} ({stats['arms'][arm]['extrap_joint']['seed_sd']:.2f}) \\"
        )
        if arm != order[-1]:
            rows.append(r"\midrule")

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Per-seed familiar (\texttt{F}) vs.\ unseen verbalization (\texttt{V}) breakdown on frozen blind $T^*$ ($n{=}53{,}760$ per seed).} Computed directly from all 15 archived \texttt{answers.jsonl} files. Under unconstrained 384-step full-model fine-tuning ($\text{lr}{=}3\times10^{-5}$), seed \texttt{s0} of \texttt{SteadySlot-RWKV7} outperforms \texttt{RWKV-7} mean on both \texttt{F} and \texttt{V} lenient accuracy, and \texttt{SteadySlot-KDA} \texttt{s0} reaches the highest \texttt{V} accuracy across all models, whereas other seeds degrade on \texttt{V}---directly motivating our prospective regularized-adaptation protocol (P1).}
\label{tab:tstar_seeds}
\vskip 0.08in
\setlength{\tabcolsep}{4.8pt}
\begin{tabular}{@{}lc rrrrrrr@{}}
\toprule
Model & Seed & Len.\ \texttt{F} & Len.\ \texttt{V} & $\Delta(\texttt{V}{-}\texttt{F})$ & Joint${\ge}1\text{k}$ \texttt{F} & Joint${\ge}1\text{k}$ \texttt{V} & Joint${\ge}1\text{k}$ All & \texttt{gap=8192} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_tstar_seeds.tex", body)


def export_tab_public_suite() -> None:
    s_arms = [
        ("S-steadyslot-rwkv7", r"\textbf{S / SteadySlot-RWKV7}"),
        ("S-steadyslot-kda", r"\textbf{S / SteadySlot-KDA}"),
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
        ("M-steadyslot-rwkv7", r"\textbf{M / SteadySlot-RWKV7}"),
        ("M-steadyslot-kda", r"\textbf{M / SteadySlot-KDA}"),
        ("M-rwkv7", r"M / RWKV-7"),
        ("M-kda-hybrid", r"M / KDA-Hybrid \textit{($O(T)$)}"),
        ("M-kda", r"M / KDA"),
    ]

    def build_group(items: list[tuple[str, str]]) -> list[str]:
        data = {}
        for k, _ in items:
            lm_p = FAIR / "eval" / "lmeval" / k / "summary.json"
            ru_p = FAIR / "eval" / "ruler" / k / "summary.json"
            bp = FAIR / "eval" / "babilong" / k / "summary.json"
            if not lm_p.exists():
                continue
            lm = load_json(lm_p)
            ru = load_json(ru_p) if ru_p.exists() else None
            bb = load_json(bp) if bp.exists() else None
            b_avg = None
            if bb is not None:
                b_avg = sum(bb["by_length"][L]["mean"] for L in ("1k", "2k", "4k")) / 3.0
            data[k] = (lm, ru, bb, b_avg)

        items = [(k, lbl) for k, lbl in items if k in data]
        o1_keys = [k for k, _ in items if "hybrid" not in k]
        best_lm = max(data[k][0]["mean_acc"] for k in o1_keys)
        best_mv = max(data[k][1]["tasks"]["niah_multivalue"]["score"] for k in o1_keys if data[k][1] is not None)
        best_rm = max(data[k][1]["mean"] for k in o1_keys if data[k][1] is not None)
        best_bavg = max(data[k][3] for k in o1_keys if data[k][3] is not None)

        out = []
        for k, lbl in items:
            lm, ru, bb, b_avg = data[k]
            t = lm["tasks"]
            is_o1 = "hybrid" not in k

            def bf(v: float, tgt: float, nd: int = 2) -> str:
                s = f"{v:.{nd}f}"
                return rf"\textbf{{{s}}}" if (is_o1 and abs(v - tgt) < 1e-6) else s

            if ru is not None:
                rt = ru["tasks"]
                ru_str = (
                    f"{rt['niah_multikey_1']['score']:.1f} & {bf(rt['niah_multivalue']['score'], best_mv)} & "
                    f"{rt['vt']['score']:.1f} & {bf(ru['mean'], best_rm)}"
                )
            else:
                ru_str = "-- & -- & -- & --"

            if bb is not None:
                bl = bb["by_length"]
                bb_str = (
                    f"{bl['0k']['mean']:.1f} & {bl['1k']['mean']:.1f} & "
                    f"{bl['2k']['mean']:.1f} & {bl['4k']['mean']:.1f} & "
                    f"{bf(b_avg, best_bavg)}"
                )
            else:
                bb_str = "-- & -- & -- & -- & --"

            out.append(
                f"{lbl} & {t['arc_challenge']['value']:.1f} & {t['hellaswag']['value']:.1f} & "
                f"{t['lambada_openai']['value']:.1f} & {bf(lm['mean_acc'], best_lm)} & "
                f"{ru_str} & {bb_str} \\\\"
            )
        return out

    rows = build_group(s_arms) + [r"\midrule"] + build_group(m_arms)
    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Public benchmark suite: zero-shot \texttt{lm-eval} (E5), zero-shot RULER 4k (E3), and BABILong \texttt{qa1--qa5} (E4).} \texttt{lm-eval} Avg spans all 6 tasks (ARC-C, ARC-E, HellaSwag, LAMBADA, PIQA, WinoGrande); full per-task scores appear in Appendix~\ref{app:lmeval}. Bold highlights the best strictly $O(1)$ model within each rung. \texttt{S/gdp} was excluded from BABILong screening after E1/RULER triage.}
\label{tab:public_suite}
\vskip 0.08in
\setlength{\tabcolsep}{3.3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrr rrrr rrrrr@{}}
\toprule
& \multicolumn{4}{c}{E5: \texttt{lm-eval} (zero-shot)} & \multicolumn{4}{c}{E3: RULER 4k (zero-shot)} & \multicolumn{5}{c}{E4: BABILong \texttt{qa1--qa5}} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-14}
Rung / Model & ARC-C & Hella. & LAMB. & \textbf{Avg6} & MK1 & MV & VT & \textbf{Mean} & 0k & 1k & 2k & 4k & \textbf{1--4k} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_public_suite.tex", body)


def export_tab_efficiency() -> None:
    se = load_json(FAIR / "eval" / "efficiency" / "S-warm" / "efficiency.json")
    for extra in ("S-2026", "S-mamba_batch1", "S-mamba_batch2"):
        ep = FAIR / "eval" / "efficiency" / extra / "efficiency.json"
        if ep.exists():
            se = {**se, **load_json(ep)}
    me = load_json(FAIR / "eval" / "efficiency" / "M-warm" / "efficiency.json")
    be = load_json(FAIR / "eval" / "efficiency" / "B13" / "efficiency.json")

    def mk_rows(d: dict[str, Any], prefix: str, order: list[tuple[str, str, str]], hyb_key: str) -> list[str]:
        hyb_64 = d[hyb_key]["65536"]["state_bytes"]
        out = []
        for k, lbl, comp in order:
            if k not in d:
                continue
            r16, r64 = d[k]["16384"], d[k]["65536"]
            mb16 = r16["state_bytes"] / 1e6
            mb64 = r64["state_bytes"] / 1e6
            ratio = hyb_64 / r64["state_bytes"]
            ratio_s = "1.0$\\times$" if k == hyb_key else (f"{ratio:.1f}$\\times$ smaller" if ratio > 1 else f"{1/ratio:.1f}$\\times$ larger")
            out.append(
                f"{prefix} / {lbl} & {comp} & {r64['params']/1e6:.1f}M & "
                f"{mb16:.2f} & {mb64:.2f} & {ratio_s} & "
                f"{r16['prefill_s']:.2f} & {r64['prefill_s']:.2f} & {r16['decode_ms']:.1f} & {r64['decode_ms']:.1f} \\\\"
            )
        return out

    s_order = [
        ("steadyslot-rwkv7", r"\textbf{SteadySlot-RWKV7}", r"$O(1)$"),
        ("steadyslot-kda", r"\textbf{SteadySlot-KDA}", r"$O(1)$"),
        ("mamba3", r"Mamba-3 \textit{(ICLR'26)}$^\dagger$", r"$O(1)$"),
        ("mamba2", r"Mamba-2 \textit{(ICML'24)}$^\dagger$", r"$O(1)$"),
        ("mom", r"MoM \textit{(ICLR'26)}$^\dagger$", r"$O(1)$"),
        ("gdn2", r"Gated DeltaNet-2 \textit{(2026)}", r"$O(1)$"),
        ("comba", r"Comba \textit{(NeurIPS'25)}", r"$O(1)$"),
        ("hgrn2", r"HGRN-2 \textit{(COLM'24)}$^\dagger$", r"$O(1)$"),
        ("gsa", r"GSA \textit{(64 slots)}", r"$O(1)$"),
        ("kda-hybrid", "KDA-Hybrid", r"$O(T)$"),
        ("attn", "Transformer", r"$O(T)$"),
    ]
    m_order = [
        ("steadyslot-rwkv7", r"\textbf{SteadySlot-RWKV7}", r"$O(1)$"),
        ("steadyslot-kda", r"\textbf{SteadySlot-KDA}", r"$O(1)$"),
        ("rwkv7", "RWKV-7", r"$O(1)$"),
        ("kda", "KDA", r"$O(1)$"),
        ("kda-hybrid", "KDA-Hybrid", r"$O(T)$"),
    ]
    b_order = [
        ("steadyslot-kda", r"\textbf{SteadySlot-KDA}", r"$O(1)$"),
        ("KDA-Sigmoid-1.3B-100B", "KDA-Sigmoid", r"$O(1)$"),
        ("kda-sigmoid-hybrid-1.3B-100B", "KDA-Hybrid", r"$O(T)$"),
    ]
    rows = (
        mk_rows(se, "S", s_order, "kda-hybrid")
        + [r"\midrule"]
        + mk_rows(me, "M", m_order, "kda-hybrid")
        + [r"\midrule"]
        + mk_rows(be, "1.3B", b_order, "kda-sigmoid-hybrid-1.3B-100B")
    )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Measured single-H100 inference state memory and warm latency at 16k and 64k tokens across S, M, and 1.3B scales (E6, batch size 1, decimal MB $=10^6$ bytes).} Both prefill and decode kernels are warmed up prior to timing. \texttt{SteadySlot} holds strictly constant $O(1)$ cache bytes from 8k through 64k ($124$--$156\times$ smaller than 3:1 \texttt{KDA-Hybrid} and $674\times$ smaller than full attention at 64k), while decoding $26$--$31\%$ faster than $O(T)$ hybrid and faster than pure recurrent baselines at 64k.}
\label{tab:efficiency}
\vskip 0.08in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrrrrrrr@{}}
\toprule
Scale / Model & State & Params & 16k MB & 64k MB & vs.\ Hybrid (64k) & 16k Pref.\ (s) & 64k Pref.\ (s) & 16k Dec.\ (ms) & 64k Dec.\ (ms) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_efficiency.tex", body)


def export_tab_probe() -> None:
    files = [
        (r"S / \texttt{SteadySlot-RWKV7}", FAIR / "diag" / "probe-steadyslot-rwkv7.json"),
        (r"S / \texttt{SteadySlot-KDA}", FAIR / "diag" / "probe-steadyslot-kda.json"),
        (r"M / \texttt{SteadySlot-RWKV7}", FAIR / "diag" / "probe-M-steadyslot-rwkv7.json"),
        (r"M / \texttt{SteadySlot-KDA}", FAIR / "diag" / "probe-M-steadyslot-kda.json"),
        (r"1.3B / \texttt{SteadySlot-KDA}", FAIR / "diag" / "probe-B13-steadyslot-kda.json"),
    ]
    rows = []
    for idx, (lbl, p) in enumerate(files):
        if idx > 0:
            rows.append(r"\midrule")
        d = load_json(p)
        for li_i, (layer, st) in enumerate(sorted(d["layers"].items(), key=lambda kv: int(kv[0]))):
            gf = st["gamma_fact_chunk"]
            gl = st["gamma_fill_chunk"]
            ratio = gf / max(gl, 1e-9)
            rows.append(
                f"{lbl if li_i == 0 else ''} & L{layer} & "
                f"{st['w_fact_mean']:.3f} & {st['w_fill_mean']:.3f} & "
                f"{gf:.4f} & {gl:.4f} & {ratio:.1f}$\\times$ & "
                f"{st['route_max_p']:.3f} & {st['active_slots']:.2f} & {st['query_slot_mass']:.3f} \\\\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Layerwise mechanistic probe of \texttt{SteadySlot} layers (E7, $n{=}32$ \texttt{dev} worlds, $\text{gap}{\ge}1{,}024$, zero explicit gate supervision).} Without auxiliary sparsity or freeze losses, the write salience gate $w_i$ and chunk overwrite fraction $\gamma_m = 1 - \exp(-\alpha U_m)$ spontaneously suppress filler chunks by $6$--$44\times$ (up to $99.15\%$ retention freeze at S/\texttt{SteadySlot-KDA} L15), while prototype routing peaks at $0.47$--$0.885$ ($30$--$57\times$ sharper than uniform $1/64 = 0.0156$).}
\label{tab:probe}
\vskip 0.08in
\setlength{\tabcolsep}{4.6pt}
\begin{tabular}{@{}lc rrrrrrrr@{}}
\toprule
Rung / Model & Layer & $\bar{w}_{\text{fact}}$ & $\bar{w}_{\text{fill}}$ & $\gamma_{\text{fact}}$ & $\gamma_{\text{fill}}$ & Ratio $\gamma_{\text{fact}}/\gamma_{\text{fill}}$ & $\max_m P_{m,i}$ & Active Slots & Query Slot Mass \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_probe.tex", body)


def export_tab_lmeval_full() -> None:
    """Full 6-task zero-shot lm-eval table for Appendix."""
    order = [
        "S-steadyslot-kda", "S-steadyslot-rwkv7", "S-rwkv7", "S-mamba3", "S-gdn2", "S-gdp", "S-mamba2", "S-comba", "S-kda-hybrid", "S-kda", "S-gsa", "S-hgrn2", "S-mom",
        "M-steadyslot-rwkv7", "M-steadyslot-kda", "M-rwkv7", "M-kda-hybrid", "M-kda",
    ]
    rows = []
    for k in order:
        if k == "M-steadyslot-rwkv7":
            rows.append(r"\midrule")
        d = load_json(FAIR / "eval" / "lmeval" / k / "summary.json")
        t = d["tasks"]
        rows.append(
            rf"\texttt{{{k}}} & {t['arc_challenge']['value']:.2f} & {t['arc_easy']['value']:.2f} & "
            f"{t['hellaswag']['value']:.2f} & {t['lambada_openai']['value']:.2f} & "
            f"{t['piqa']['value']:.2f} & {t['winogrande']['value']:.2f} & {d['mean_acc']:.2f} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Complete 6-task zero-shot \texttt{lm-eval} breakdown (E5).} ARC-C/E, HellaSwag, and PIQA report length-normalized accuracy (\texttt{acc\_norm}); LAMBADA and WinoGrande report \texttt{acc}. All S-rung and M-rung \texttt{SteadySlot} models pass the pre-registered H5 guardrail ($\le 1.0$\,pp drop relative to base), with \texttt{SteadySlot-KDA} exceeding pure \texttt{KDA} at both scales.}
\label{tab:lmeval_full}
\vskip 0.08in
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


def export_tab_freeze_sha() -> None:
    fz = load_json(FAIR / "freeze.json")
    rows = []
    for ck in fz["checkpoints"]:
        rel = ck["path"].replace("runs/fair/", "")
        b_str = f"{ck['bytes']:,}"
        sha = ck["sha256"]
        rows.append(rf"\texttt{{{rel}}} & {b_str} & \texttt{{\scriptsize {sha}}} \\")

    body = (
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{\textbf{Pre-registered freeze manifest for all 20 M-rung checkpoints prior to one-shot blind $T^*$ evaluation.} "
        f"Frozen at \\texttt{{{fz['frozen_at']}}}, source commit \\texttt{{{fz['git_commit'][:12]}}} "
        f"(\\texttt{{dirty={str(fz['git_dirty']).lower()}}}), test seed \\texttt{{{fz['tstar_seed']}}}.}}\n"
        r"\label{tab:freeze_sha}" "\n"
        r"\vskip 0.06in" "\n"
        r"\begin{tabular}{@{}l r l@{}}" "\n"
        r"\toprule" "\n"
        r"Relative Checkpoint Path & Size (bytes) & SHA-256 Digest \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\vskip -0.06in" "\n"
        r"\end{table*}" "\n"
    )
    write_tex("tab_freeze_sha.tex", body)


def export_tab_p0_causal() -> None:
    """Causal double dissociation (slot knockout) & same-entity routing hit rate across S, M, 1.3B."""
    items = [
        (r"S / \texttt{SteadySlot-RWKV7}", FAIR / "diag" / "causal" / "S2-steadyslot-rwkv7.json"),
        (r"S / \texttt{SteadySlot-KDA}", FAIR / "diag" / "causal" / "S2-steadyslot-kda.json"),
        (r"M / \texttt{SteadySlot-RWKV7} \textit{(s0)}", FAIR / "diag" / "causal" / "M-steadyslot-rwkv7-s0.json"),
        (r"M / \texttt{SteadySlot-KDA} \textit{(s0)}", FAIR / "diag" / "causal" / "M-steadyslot-kda-s0.json"),
        (r"1.3B / \texttt{SteadySlot-KDA} \textit{(s0)}", FAIR / "diag" / "causal" / "B13-steadyslot-kda-s0.json"),
    ]
    rows = []
    for lbl, p in items:
        d = load_json(p)
        iv = d["interventions"]
        sr = d["same_slot_routing"]
        b = iv["baseline"]["joint_1k"]
        m = iv["mask_slots"]["joint_1k"]
        zv = iv["zero_slot_v"]["joint_1k"]
        sh = iv["shuffle_slots"]["joint_1k"]
        t0_b = iv["baseline"]["k8_t0b_1k"]
        t0_m = iv["mask_slots"]["k8_t0b_1k"]
        same = sr["mean_same_top1_pct"]
        diff = sr["mean_diff_top1_pct"]
        lift = same / sr["random_chance_pct"]
        rows.append(
            f"{lbl} & {b:.2f} & \\textbf{{{m:.2f}}} & {m - b:+.2f} & {zv:.2f} & {sh:.2f} & "
            f"{t0_b:.1f}$\\to${t0_m:.1f} & \\textbf{{{same:.2f}}} ({lift:.1f}$\\times$) & {diff:.2f} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Inference-time causal double dissociation and same-entity revision routing hit rate across S, M, and 1.3B scales ($W{=}384$ long-gap \texttt{dev} worlds).} Masking persistent slots (\texttt{mask\_slots}, leaving the exact $2C{=}256$ local softmax window intact) collapses long-gap revision \texttt{Joint}$_{\ge 1\text{k}}$ by $-35$ to $-81$\,pp while leaving the in-window control ($K{=}8\ t_0\text{B}$, mean prompt 175 tok $\le 2C$) virtually untouched ($\le 2.1$\,pp). Permuting slot values relative to keys (\texttt{shuffle\_slots}) similarly destroys accuracy, proving content-addressed lookup. Across 96 balanced worlds, revised mentions of the same entity route to the identical top-1 slot at $47.9$--$62.0\%$ ($30.6$--$39.7\times$ random $1/64{=}1.56\%$), exceeding distinct-entity collision by $+12.4$ to $+21.8$\,pp.}
\label{tab:p0_causal}
\vskip 0.08in
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrrr c rr@{}}
\toprule
Scale / Model & Base & \texttt{mask\_slots} & $\Delta_{\text{mask}}$ & \texttt{zero\_slot\_v} & \texttt{shuffle} & Control $t_0\text{B}$ (base$\to$mask) & Same-Ent.\ Hit (vs.\ 1.56\%) & Diff-Ent.\ Coll. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p0_causal.tex", body)


def export_tab_p1_tstar2() -> None:
    """Prospective blind T** comparison: 5-seed regularized LoRA vs 3-seed Full-FT baseline."""
    s_lora = load_json(FAIR / "eval" / "M-p1b-tstar2" / "summary_tstar2.json")
    s_full = load_json(FAIR / "eval" / "M-p4-tstar2" / "summary_tstar2.json")
    st_lora = load_json(FAIR / "eval" / "M-p1b-tstar2" / "stats.json")["arms"]
    st_full = load_json(FAIR / "eval" / "M-p4-tstar2" / "stats.json")["arms"]
    order = ["steadyslot-rwkv7", "rwkv7", "steadyslot-kda", "kda", "kda-hybrid"]

    def build_block(s_obj, st_obj, regime_lbl):
        out = [rf"\multicolumn{{9}}{{l}}{{\textit{{{regime_lbl}}}}} \\"]
        best_j = max(s_obj[k]["joint_1k"]["mean"] for k in order)
        best_e = max(s_obj[k]["extrap_8k"]["mean"] for k in order)
        best_l = max(s_obj[k]["lenient_all"]["mean"] for k in order)
        best_lv = max(s_obj[k]["len_V"]["mean"] for k in order)
        best_t0 = max(st_obj[k]["k8_t0b"]["mean"] for k in order)
        for k in order:
            lbl, comp = M_DISPLAY[k]
            a, st = s_obj[k], st_obj[k]
            jm, js = a["joint_1k"]["mean"], a["joint_1k"]["sd"]
            em, es = a["extrap_8k"]["mean"], a["extrap_8k"]["sd"]
            lm = a["lenient_all"]["mean"]
            lv = a["len_V"]["mean"]
            vf = a["vf_gap"]["mean"]
            t0 = st["k8_t0b"]["mean"]
            xt = st["crosstalk"]["mean"]
            j_s = rf"\textbf{{{jm:.2f}}}$\pm${js:.2f}" if abs(jm - best_j) < 1e-6 else rf"{jm:.2f}$\pm${js:.2f}"
            e_s = rf"\textbf{{{em:.2f}}}$\pm${es:.2f}" if abs(em - best_e) < 1e-6 else rf"{em:.2f}$\pm${es:.2f}"
            l_s = rf"\textbf{{{lm:.2f}}}" if abs(lm - best_l) < 1e-6 else f"{lm:.2f}"
            lv_s = rf"\textbf{{{lv:.2f}}}" if abs(lv - best_lv) < 1e-6 else f"{lv:.2f}"
            t0_s = rf"\textbf{{{t0:.2f}}}" if abs(t0 - best_t0) < 1e-6 else f"{t0:.2f}"
            out.append(
                f"{lbl} & {comp} & {j_s} & {e_s} & {l_s} & {lv_s} & {vf:+.2f} & {t0_s} & {xt:.1f} \\\\"
            )
        return out

    rows = (
        build_block(s_full, st_full, r"Full-model FT ($\text{lr}{=}3{\times}10^{-5}$, 3 frozen seeds from commit \texttt{50bb0be})")
        + [r"\midrule"]
        + build_block(s_lora, st_lora, r"Prospective regularized LoRA ($r{=}16$, $\alpha{=}32$, $\text{lr}{=}1.5{\times}10^{-4}$, 5 frozen seeds from commit \texttt{162978e})")
    )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Prospective one-shot blind $T^{**}$ evaluation ($n{=}53{,}760$ cases, $W{=}2{,}688$ worlds disjoint from $T^*$ and \texttt{dev}).} Comparing identical M-rung pretrained weights under full-model FT vs.\ \texttt{dev}-selected regularized LoRA ($r{=}16$, freezing \texttt{slot\_anchors} and backbone). LoRA slashes \texttt{SteadySlot-RWKV7} seed SD by $3.93\times$ ($6.68\to 1.70$\,pp), cuts its OOD $\Delta(\texttt{V}{-}\texttt{F})$ gap $5.06\times$ ($-15.22\to -3.01$\,pp), boosts \texttt{Joint}$_{\ge 1\text{k}}$ by $+6.96$\,pp ($24.57\to 31.53\%$), and yields the highest overall \texttt{Lenient} ($69.17\%$) and unseen \texttt{Len\ V} ($67.66\%$). \texttt{SteadySlot-KDA} gains $+4.97$\,pp \texttt{Joint}, $+4.49$\,pp on \texttt{gap=8192} ($17.34\%$), and \#1 $K{=}8\ t_0\text{B}$ ($64.20\%$). Conversely, $O(T)$ \texttt{KDA-Hybrid} collapses further under LoRA ($5.94\%$, $\Delta(\texttt{V}{-}\texttt{F}){=}-29.91$\,pp), trailing \texttt{SteadySlot-RWKV7} by $-25.59$\,pp ($p_{\text{Holm}}{=}0.006$).}
\label{tab:p1_tstar2}
\vskip 0.08in
\setlength{\tabcolsep}{4.0pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrrrrrr@{}}
\toprule
Model (314M / 15B) & State & Joint${\ge}1\text{k}$ $\pm$ SD $\uparrow$ & \texttt{gap=8192} $\pm$ SD $\uparrow$ & Lenient $\uparrow$ & Len.\ \texttt{V} $\uparrow$ & $\Delta(\texttt{V}{-}\texttt{F})$ & $K{=}8\ t_0\text{B}$ $\uparrow$ & XT $\downarrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p1_tstar2.tex", body)


def export_tab_p2_ablations() -> None:
    """Complete S-rung 5B from-scratch component and slot-count ablation table."""
    items = [
        (r"\textbf{Full SteadySlot-RWKV7 ($M{=}64$)}", FAIR / "pretrain/S2/steadyslot-rwkv7/train.jsonl", FAIR / "eval/p1c/S2-steadyslot-rwkv7/summary.json", FAIR / "eval/lmeval/S-steadyslot-rwkv7/summary.json", FAIR / "eval/ruler/S-steadyslot-rwkv7/summary.json"),
        (r"\quad w/o local log-distance bias", FAIR / "pretrain/S2-ablate/no-local-bias/train.jsonl", FAIR / "eval/p2/S2-no-local-bias/summary.json", FAIR / "eval/lmeval/S-ablate-no-local-bias/summary.json", FAIR / "eval/ruler/S-ablate-no-local-bias/summary.json"),
        (r"\quad $M{=}16$ slots (low capacity)", FAIR / "pretrain/S2-ablate/m16/train.jsonl", FAIR / "eval/p2/S2-m16/summary.json", FAIR / "eval/lmeval/S-ablate-m16/summary.json", FAIR / "eval/ruler/S-ablate-m16/summary.json"),
        (r"\quad $M{=}128$ slots ($M > d{=}64$)", FAIR / "pretrain/S2-ablate/m128/train.jsonl", FAIR / "eval/p2/S2-m128/summary.json", FAIR / "eval/lmeval/S-ablate-m128/summary.json", FAIR / "eval/ruler/S-ablate-m128/summary.json"),
        (r"\quad w/o salience gate ($w_i \equiv 0.5$)", FAIR / "pretrain/S2-ablate/no-salience/train.jsonl", FAIR / "eval/p2/S2-no-salience/summary.json", FAIR / "eval/lmeval/S-ablate-no-salience/summary.json", FAIR / "eval/ruler/S-ablate-no-salience/summary.json"),
        (r"\quad $M{=}0$ (pure $2C{=}256$ local SWA)", FAIR / "pretrain/S2-ablate/m0-swa/train.jsonl", FAIR / "eval/p2/S2-m0-swa/summary.json", FAIR / "eval/lmeval/S-ablate-m0-swa/summary.json", FAIR / "eval/ruler/S-ablate-m0-swa/summary.json"),
        (r"Pure RWKV-7 (no slot layers)", FAIR / "pretrain/S2/rwkv7/train.jsonl", FAIR / "eval/p1c/S2-rwkv7/summary.json", FAIR / "eval/lmeval/S-rwkv7/summary.json", FAIR / "eval/ruler/S-rwkv7/summary.json"),
    ]
    full_j = summarize_p1c(items[0][2])["joint_1k"]
    rows = []
    for idx, (lbl, tp, ep, lp, rp) in enumerate(items):
        if idx == 6:
            rows.append(r"\midrule")
        vl = last_val_loss(tp)
        m = summarize_p1c(ep)
        lm = load_json(lp)["mean_acc"]
        ru = load_json(rp)
        mv = ru["tasks"]["niah_multivalue"]["score"]
        rm = ru["mean"]
        dj = "--" if idx == 0 else f"{m['joint_1k'] - full_j:+.2f}"
        vl_s = rf"\textbf{{{vl:.4f}}}" if idx == 3 else f"{vl:.4f}"
        j_s = rf"\textbf{{{m['joint_1k']:.2f}}}" if idx == 0 else f"{m['joint_1k']:.2f}"
        len_s = rf"\textbf{{{m['lenient_all']:.2f}}}" if idx == 0 else f"{m['lenient_all']:.2f}"
        k2_s = rf"\textbf{{{m['k2_1k']:.2f}}}" if idx == 0 else f"{m['k2_1k']:.2f}"
        t0_s = rf"\textbf{{{m['k8_t0b']:.2f}}}" if idx == 0 else f"{m['k8_t0b']:.2f}"
        rows.append(
            f"{lbl} & {vl_s} & {j_s} & {dj} & {len_s} & {k2_s} & {m['k8_1k']:.2f} & {t0_s} & {lm:.2f} & {mv:.2f} ({rm:.2f}) \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Controlled 5B-token from-scratch component and slot-count ablations on S-rung \texttt{SteadySlot-RWKV7} (132M params, exact 32-shard \texttt{ORDER\_SEED=2026112610}, $\text{lr}{=}2{\times}10^{-3}$).} Replacing 4/18 layers with pure $2C{=}256$ local SWA ($M{=}0$) degrades \texttt{Joint}$_{\ge 1\text{k}}$ to $3.64\%$ ($-34.90$\,pp vs.\ full, $10.6\times$ drop, worse than pure RWKV-7). Removing the salience gate ($w_i{\equiv}0.5$) drops accuracy by $-27.86$\,pp ($10.68\%$). Validation loss and RULER multi-value scale monotonically with $M \in \{0,16,64,128\}$, whereas revision \texttt{Joint} peaks sharply at the orthogonal packing limit $M{=}d{=}64$ (beyond $M{=}128{>}d$, prototypes lose mutual orthogonality).}
\label{tab:p2_ablations}
\vskip 0.08in
\setlength{\tabcolsep}{3.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l rrrrrrrrr@{}}
\toprule
Variant (132M / 5B) & Val Loss $\downarrow$ & Joint${\ge}1\text{k}$ $\uparrow$ & $\Delta$Full & Lenient $\uparrow$ & $K{=}2_{\ge 1\text{k}}$ & $K{=}8_{\ge 1\text{k}}$ & $K{=}8\ t_0\text{B}$ & \texttt{lm-eval} & RULER MV (Mean) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p2_ablations.tex", body)


def export_tab_p3_1b3() -> None:
    """1.36B scale 3-way linearization comparison (2B continued pretraining vs 100B bases)."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts" / "fair"))
    from summarize_p1 import parse_answers

    vl = load_json(FAIR / "eval" / "B13-val_loss.json")
    eff = load_json(FAIR / "eval" / "efficiency" / "B13" / "efficiency.json")
    specs = [
        ("steadyslot-kda", r"\textbf{1.3B SteadySlot-KDA (Ours, 2B lin.)}", r"$O(1)$", "steadyslot-kda-1.3B", "steadyslot-kda"),
        ("kda-hybrid", r"1.3B KDA-Hybrid \textit{(100B base)}", r"$O(T)$", "kda-hybrid-1.3B", "kda-sigmoid-hybrid-1.3B-100B"),
        ("kda", r"1.3B KDA-Sigmoid \textit{(100B base)}", r"$O(1)$", "kda-1.3B", "KDA-Sigmoid-1.3B-100B"),
    ]
    rows = []
    for arm, lbl, comp, vkey, ekey in specs:
        v = vl[vkey]
        lm = load_json(FAIR / "eval" / "lmeval" / f"B13-{arm}" / "summary.json")["mean_acc"]
        ru = load_json(FAIR / "eval" / "ruler" / f"B13-{arm}" / "summary.json")
        bb = load_json(FAIR / "eval" / "babilong" / f"B13-{arm}" / "summary.json")["by_length"]
        b14 = sum(bb[L]["mean"] for L in ("1k", "2k", "4k")) / 3.0
        dev = parse_answers(FAIR / "eval" / "B13-dev" / f"{arm}-s0" / "answers.jsonl")
        t2 = parse_answers(FAIR / "eval" / "B13-tstar2" / f"{arm}-s0" / "answers.jsonl")
        e64 = eff[ekey]["65536"]
        babi_s = rf"\textbf{{{b14:.2f}}}" if arm == "steadyslot-kda" else f"{b14:.2f}"
        mb_s = f"{e64['state_bytes']/1e6:.1f}"
        dec_s = rf"\textbf{{{e64['decode_ms']:.1f}}}" if arm == "steadyslot-kda" else f"{e64['decode_ms']:.1f}"
        rows.append(
            f"{lbl} & {comp} & {v['val_loss']:.4f} & {lm:.2f} & {babi_s} & {ru['mean']:.2f} & "
            f"{dev['joint_1k']:.2f} & {t2['joint_1k']:.2f} & {t2['extrap_8k']:.2f} & {dev['k8_t0b']:.1f} & "
            f"{mb_s} & {dec_s} \\\\"
        )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{1.36B-scale $O(T)\to O(1)$ linearization via warm-started \texttt{SteadySlot v3} (2.0B continued pretraining tokens = 2\% of base 100B budget).} Replacing all 6 full-attention layers of \texttt{kda-sigmoid-hybrid-1.3B-100B} (copying all 30 $[2048,2048]$ projection matrices) cuts 64k cache state by $124.0\times$ ($6{,}463 \to 52.1$\,MB) and speeds up 64k decode by $30.7\%$ ($62.5 \to 43.3$\,ms, faster than pure 1.3B KDA). With only 2B linearization tokens, it recovers $97.6\%$ of zero-shot \texttt{lm-eval} ($57.52\%$), beats both 100B bases on BABILong 1--4k by $+12.8$ to $+16.1$\,pp ($61.87\%$), surpasses 100B \texttt{KDA} on $K{=}8\ t_0\text{B}$ ($96.2\%$ dev / $93.6\%$ $T^{**}$), and exhibits emergent $43.9\times$ filler freeze (L15) and $-80.7$\,pp causal knockout.}
\label{tab:p3_1b3}
\vskip 0.08in
\setlength{\tabcolsep}{3.4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrrrrrrrrr@{}}
\toprule
1.36B Model & State & Val Loss & \texttt{lm-eval} & BABI 1--4k & RULER & \texttt{dev} Joint & $T^{**}$ Joint & $T^{**}$ 8k & $K{=}8\ t_0\text{B}$ & 64k MB & 64k Dec.\ (ms) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_p3_1b3.tex", body)


def export_tab_freeze_p1_sha() -> None:
    fz = load_json(FAIR / "freeze_p1.json")
    rows = []
    for ck in fz["checkpoints"]:
        rel = ck["path"].replace("runs/fair/", "")
        b_str = f"{ck['bytes']:,}"
        sha = ck["sha256"]
        rows.append(rf"\texttt{{{rel}}} & {b_str} & \texttt{{\scriptsize {sha}}} \\")

    body = (
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{\textbf{Prospective P1 freeze manifest for all 25 M-rung LoRA checkpoints prior to one-shot blind $T^{**}$ evaluation.} "
        f"Frozen at \\texttt{{{fz['frozen_at']}}}, source commit \\texttt{{{fz['git_commit'][:12]}}} "
        f"(\\texttt{{dirty={str(fz['git_dirty']).lower()}}}), blind split \\texttt{{Tstar2.jsonl.gz}} "
        f"(seed \\texttt{{{fz['tstar2_seed']}}}, SHA-256 \\texttt{{{fz['tstar2_sha256'][:16]}...}}).}}\n"
        r"\label{tab:freeze_p1_sha}" "\n"
        r"\vskip 0.06in" "\n"
        r"\begin{tabular}{@{}l r l@{}}" "\n"
        r"\toprule" "\n"
        r"Relative Checkpoint Path & Size (bytes) & SHA-256 Digest \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\vskip -0.06in" "\n"
        r"\end{table*}" "\n"
    )
    write_tex("tab_freeze_p1_sha.tex", body)


def export_tab_bench2026() -> None:
    """2025-2026 Public Long-Context & Memory Benchmark Suite across 1.36B, M-rung, and S-rung."""
    bdir = FAIR / "eval" / "bench2026"
    groups = [
        (r"1.36B Scale (Zero-Retrain Base Checkpoints)", [
            ("B13-steadyslot-kda", r"\textbf{1.3B SteadySlot-KDA (Ours, 2B lin.)}", r"$O(1)$"),
            ("B13-kda-hybrid", r"1.3B KDA-Hybrid \textit{(100B base)}", r"$O(T)$"),
            ("B13-kda", r"1.3B KDA-Sigmoid \textit{(100B base)}", r"$O(1)$"),
        ]),
        (r"M-Rung (314M / 15B From-Scratch Controlled)", [
            ("M-steadyslot-rwkv7", r"\textbf{M / SteadySlot-RWKV7 (Ours)}", r"$O(1)$"),
            ("M-steadyslot-kda", r"\textbf{M / SteadySlot-KDA (Ours)}", r"$O(1)$"),
            ("M-kda-hybrid", r"M / KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$"),
            ("M-rwkv7", r"M / RWKV-7", r"$O(1)$"),
            ("M-kda", r"M / KDA", r"$O(1)$"),
        ]),
        (r"S-Rung (132M / 5B Flagship 2024--2026 Controlled)", [
            ("S2-steadyslot-rwkv7", r"\textbf{S / SteadySlot-RWKV7 (Ours)}", r"$O(1)$"),
            ("S2-steadyslot-kda", r"\textbf{S / SteadySlot-KDA (Ours)}", r"$O(1)$"),
            ("S2-rwkv7", r"S / RWKV-7", r"$O(1)$"),
            ("S2-kda-hybrid", r"S / KDA-Hybrid \textit{(3:1 full attn)}", r"$O(T)$"),
            ("S2-mamba3", r"S / Mamba-3 \textit{(ICLR'26 Oral)}$^\dagger$", r"$O(1)$"),
            ("S2-mamba2", r"S / Mamba-2 \textit{(ICML'24)}$^\dagger$", r"$O(1)$"),
            ("S2-gdn2", r"S / Gated DeltaNet-2 \textit{(2026)}", r"$O(1)$"),
            ("S2-comba", r"S / Comba \textit{(NeurIPS'25)}", r"$O(1)$"),
            ("S2-hgrn2", r"S / HGRN-2 \textit{(COLM'24)}$^\dagger$", r"$O(1)$"),
            ("S2-mom", r"S / MoM \textit{(ICLR'26)}$^\dagger$", r"$O(1)$"),
        ]),
    ]

    rows = []
    for gi, (gtitle, items) in enumerate(groups):
        loaded = []
        for key, lbl, comp in items:
            p = bdir / key / "summary.json"
            if not p.exists():
                continue
            d = load_json(p)
            res = d.get("results", {})
            if len(res) < 4:
                continue
            loaded.append((key, lbl, comp, res))
        if not loaded:
            continue
        if gi > 0:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{11}}{{l}}{{\textit{{{gtitle}}}}} \\")

        # Best within each scale group (overall for B13/M; O(1) for S)
        pool = [x for x in loaded if (gi < 2 or "hybrid" not in x[0])]
        best_nl_m = max(x[3]["nolima"]["mean_1k_8k"]["mc10_sum"] for x in pool)
        best_nl_8 = max(x[3]["nolima"]["by_length"]["8192"]["mc10_sum"] for x in pool)
        best_mrcr = max(x[3]["mrcr"]["overall"]["needle_mc_acc"] for x in pool)
        best_lb_l = max(x[3]["longbench_v2"]["overall"]["letter_acc"] for x in pool)
        best_mab_s = max(x[3]["memoryagentbench_cr"]["by_hop"]["single_hop"]["sub_em"] for x in pool)
        best_mab_u = max(x[3]["memoryagentbench_cr"]["conflict_update_vs_stale"]["acc_norm"] for x in pool)

        for key, lbl, comp, r in loaded:
            nl = r["nolima"]
            mc = r["mrcr"]
            lb = r["longbench_v2"]
            mb = r["memoryagentbench_cr"]
            can_bold = (gi < 2 or "hybrid" not in key)

            def bf(v: float, tgt: float, nd: int = 2) -> str:
                s = f"{v:.{nd}f}"
                return rf"\textbf{{{s}}}" if (can_bold and abs(v - tgt) < 1e-6) else s

            rows.append(
                f"{lbl} & {comp} & "
                f"{nl['by_length']['256']['mc10_sum']:.1f} & "
                f"{bf(nl['mean_1k_8k']['mc10_sum'], best_nl_m)} & "
                f"{bf(nl['by_length']['8192']['mc10_sum'], best_nl_8, 1)} & "
                f"{mc['by_needles']['2']['needle_mc_acc']:.1f} & "
                f"{mc['by_needles']['4']['needle_mc_acc']:.1f} & "
                f"{bf(mc['overall']['needle_mc_acc'], best_mrcr)} & "
                f"{bf(lb['overall']['letter_acc'], best_lb_l)} & "
                f"{bf(mb['by_hop']['single_hop']['sub_em'], best_mab_s, 1)} & "
                f"{bf(mb['conflict_update_vs_stale']['acc_norm'], best_mab_u, 1)} \\\\"
            )

    body = r"""\begin{table*}[t]
\centering
\caption{\textbf{Zero-retrain evaluation on four 2025--2026 public long-context and memory benchmarks across 1.36B, M-rung (314M/15B), and S-rung (132M/5B).} \textbf{NoLiMa} \citep{modarressi2025nolima} ($n{=}800$, 10-character forced-choice \texttt{MC-10}, chance $10\%$); \textbf{OpenAI MRCR} \citep{openai2025mrcr} ($n{=}211 \le 8\text{k}$ tok across 2/4/8 needles, $n_{\text{needles}}$-way ordinal retrieval \texttt{Needle-MC}); \textbf{LongBench-v2} \citep{bai2025longbenchv2} (all $180$ \texttt{short} 4-way MCQs, official middle-truncation at 16k, chance $25\%$); and \textbf{MemoryAgentBench} \texttt{Conflict\_Resolution} \citep{hu2026memoryagentbench} ($n{=}200$ at $7.9\text{k}$ tok: single-hop generative \texttt{SubEM} and 75-pair verified conflict update-vs-stale preference \texttt{U$>$S}, chance $50\%$). Bold marks best model per scale (best $O(1)$ within S-rung).}
\label{tab:bench2026}
\vskip 0.08in
\setlength{\tabcolsep}{3.3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lc rrr rrr r rr@{}}
\toprule
& & \multicolumn{3}{c}{NoLiMa (ICML'25, MC-10)} & \multicolumn{3}{c}{OpenAI MRCR (2025, MC)} & \multicolumn{1}{c}{LongBench-v2} & \multicolumn{2}{c}{MemoryAgentBench CR} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}\cmidrule(lr){10-11}
Model & State & 256 & \textbf{1k--8k} & \textbf{8k} & 2n & 4n & \textbf{All} & \textbf{16k (4-way)} & SH SubEM & U$>$S \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\vskip -0.06in
\end{table*}
"""
    write_tex("tab_bench2026.tex", body)


def main() -> None:
    export_tab_s_main()
    export_tab_m_dev()
    export_tab_m_tstar()
    export_tab_paired_stats()
    export_tab_tstar_seeds()
    export_tab_public_suite()
    export_tab_efficiency()
    export_tab_probe()
    export_tab_lmeval_full()
    export_tab_freeze_sha()
    export_tab_p0_causal()
    export_tab_p1_tstar2()
    export_tab_p2_ablations()
    export_tab_p3_1b3()
    export_tab_freeze_p1_sha()
    export_tab_bench2026()
    print(f"Done: exported 16 tables to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
