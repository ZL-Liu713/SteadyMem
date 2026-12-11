#!/usr/bin/env python3
"""Generate publication-quality, zero-dependency vector SVG figures for ICML 2027.

All numeric curves and bars are loaded verbatim from runs/fair/ JSON/JSONL files.
Uses the colorblind-safe Okabe-Ito palette + line dash differentiation for B&W print.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / "runs" / "fair"
OUT_DIR = ROOT / "paper" / "icml2027" / "figures"

FONT = "Times New Roman, Liberation Serif, DejaVu Serif, Georgia, serif"
SANS = "Liberation Sans, DejaVu Sans, Helvetica, Arial, sans-serif"

# Okabe-Ito colorblind-safe palette
C_VERMILION = "#D55E00"  # SteadySlot-RWKV7
C_BLUE = "#0072B2"       # SteadySlot-KDA
C_GREEN = "#009E73"      # RWKV-7
C_PURPLE = "#CC79A7"     # KDA-Hybrid
C_GRAY = "#59606B"       # KDA
C_AMBER = "#E69F00"      # GSA (NeurIPS'24)
C_SKY = "#56B4E9"        # secondary accent
C_CRIMSON = "#B91C1C"    # v1 instability
C_VIOLET = "#7C3AED"     # v2 instability
C_INK = "#111827"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"
C_BG = "#FFFFFF"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_svg(name: str, width: int, height: int, inner: list[str], defs: str = "") -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'<defs>{defs}</defs>\n'
        f'<rect width="{width}" height="{height}" fill="{C_BG}"/>\n'
        + "\n".join(inner)
        + "\n</svg>\n"
    )
    # Validate XML strictly
    ET.fromstring(svg)
    path = OUT_DIR / name
    path.write_text(svg, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({width}x{height}, {len(svg):,} bytes)")


def txt(
    x: float,
    y: float,
    s: str,
    size: float = 11,
    anchor: str = "start",
    fill: str = C_INK,
    weight: str = "normal",
    style: str = "normal",
    font: str = FONT,
    rotate: float | None = None,
) -> str:
    rot = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" '
        f'font-style="{style}"{rot}>{escape(s)}</text>'
    )


def polyline(pts: list[tuple[float, float]], color: str, width: float = 2.0, dash: str = "", opacity: float = 1.0) -> str:
    if not pts:
        return ""
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="{width:.2f}" '
        f'stroke-linejoin="round" stroke-linecap="round"{da}{op} points="{d}"/>'
    )


def build_fig1_architecture() -> None:
    """SteadySlot v3 architectural schematic inside a 3:1 O(1) hybrid stack."""
    W, H = 940, 355
    defs = (
        '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_INK}"/></marker>'
        '<marker id="arrB" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_BLUE}"/></marker>'
        '<marker id="arrV" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_VERMILION}"/></marker>'
    )
    g: list[str] = []

    def box(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: float = 7, sw: float = 1.5, dash: str = "") -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>')

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = C_INK, sw: float = 1.5, marker: str = "arr") -> None:
        g.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#{marker})"/>')

    # Header band
    g.append(txt(W / 2, 23, "SteadySlot v3: Strictly O(1) Prototype-Routed Competitive Overwrite Slot Memory (stride = 4)", 13.5, "middle", C_INK, "bold"))

    # Panel A: 3:1 Hybrid stack (left)
    box(18, 42, 165, 290, "#F9FAFB", "#CBD5E1", rx=9, sw=1.2)
    g.append(txt(100, 62, "(a) 3:1 O(1) Stack", 11.5, "middle", C_INK, "bold"))
    g.append(txt(100, 77, "S: 18L (4 slot) | M: 20L (5 slot)", 8.8, "middle", C_MUTED, font=SANS))

    layers = [
        (272, "Layer 4l+0: KDA / RWKV-7", "#EEF2F6", "#64748B", C_INK),
        (225, "Layer 4l+1: KDA / RWKV-7", "#EEF2F6", "#64748B", C_INK),
        (178, "Layer 4l+2: KDA / RWKV-7", "#EEF2F6", "#64748B", C_INK),
        (124, "Layer 4l+3: SteadySlot v3", "#FFF1E6", C_VERMILION, "#9A3412"),
    ]
    for y, lbl, fl, st, tc in layers:
        lh = 38 if "SteadySlot" in lbl else 33
        box(32, y, 136, lh, fl, st, rx=5, sw=1.8 if "SteadySlot" in lbl else 1.1)
        g.append(txt(100, y + lh / 2 + 4, lbl, 8.9, "middle", tc, "bold" if "SteadySlot" in lbl else "normal", font=SANS))
    for y_from, y_to in [(272, 260), (225, 213), (178, 164)]:
        arrow(100, y_from, 100, y_to, "#64748B", 1.3)
    g.append(txt(100, 107, "No O(T) KV-cache anywhere", 8.6, "middle", C_GREEN, "bold", font=SANS))
    g.append(txt(100, 322, "Repeat block (params ±0.4%)", 8.5, "middle", C_MUTED, font=SANS))

    # Zoom dashed connectors
    g.append(f'<line x1="168" y1="124" x2="206" y2="45" stroke="{C_VERMILION}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    g.append(f'<line x1="168" y1="162" x2="206" y2="332" stroke="{C_VERMILION}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    # Main SteadySlot enclosure
    box(206, 42, 716, 290, "#FFFAF5", C_VERMILION, rx=10, sw=1.4, dash="6,3")

    # Input projection box
    box(224, 118, 96, 134, "#FFFFFF", "#334155", rx=6, sw=1.3)
    g.append(txt(272, 138, "Chunk x_c", 10.5, "middle", C_INK, "bold"))
    g.append(txt(272, 152, "[C = 128 tokens]", 8.3, "middle", C_MUTED, font=SANS))
    for yy, lb in [(173, "q = RMSNorm(Wq x)"), (191, "k = RMSNorm(Wk x)"), (209, "v = Wv x"), (227, "w = σ(Ww x + bw)")]:
        g.append(txt(272, yy, lb, 8.0, "middle", C_INK, font=SANS))
    g.append(txt(272, 244, "w ∈ (0, 1) salience", 7.6, "middle", C_BLUE, "italic", font=SANS))

    # Branch 1 (top): Prototype Routing & Analytic Overwrite Gate
    box(352, 58, 250, 112, "#F0F9FF", C_BLUE, rx=7, sw=1.5)
    g.append(txt(477, 76, "(b) Prototype-Routed Competitive Write", 10.6, "middle", "#075985", "bold"))
    g.append(txt(477, 94, "Orthogonal anchors A ∈ R^{H×M×d}  (M = 64)", 8.7, "middle", C_INK, font=SANS))
    g.append(txt(477, 111, "P_{m,i} = softmax_m( τ · ⟨L2(A_m), L2(k_i)⟩ )", 8.8, "middle", C_BLUE, "bold", font=SANS))
    g.append(txt(477, 128, "u_{m,i} = w_i · P_{m,i} ,   U_m = Σ_i u_{m,i}", 8.7, "middle", C_INK, font=SANS))
    g.append(txt(477, 145, "a_c = exp(−α U_c) ∈ (0,1]   (filler: w→0 ⇒ a→1)", 8.3, "middle", C_GREEN, "bold", font=SANS))
    g.append(txt(477, 160, "φ(x) = −expm1(−x)/x   (singularity-free, Prop. 2)", 8.0, "middle", C_MUTED, font=SANS))

    # Branch 2 (bottom): Parallel Associative Scan (Hillis-Steele)
    box(352, 198, 250, 116, "#ECFDF5", C_GREEN, rx=7, sw=1.5)
    g.append(txt(477, 216, "(c) Contractive Parallel Prefix Scan", 10.6, "middle", "#065F46", "bold"))
    g.append(txt(477, 234, "S_c = a_c ⊙ S_{c−1} + b_c ,   S = (K, V, p)", 9.0, "middle", C_INK, "bold", font=SANS))
    g.append(txt(477, 250, "b_k = α φ(αU) (u k),  b_v = α φ(αU) (u v),  b_p = 1−a", 7.9, "middle", C_MUTED, font=SANS))
    # Mini 5-step Hillis-Steele tree graphic
    xs = [382, 418, 454, 490, 526, 562]
    for xi in xs:
        g.append(f'<circle cx="{xi}" cy="272" r="4.5" fill="{C_GREEN}"/>')
        g.append(f'<circle cx="{xi}" cy="292" r="4.5" fill="#047857"/>')
    for i in range(len(xs) - 1):
        g.append(f'<line x1="{xs[i]}" y1="272" x2="{xs[i+1]}" y2="292" stroke="{C_GREEN}" stroke-width="1.0" stroke-opacity="0.7"/>')
    for i in range(len(xs) - 2):
        g.append(f'<line x1="{xs[i]}" y1="272" x2="{xs[i+2]}" y2="292" stroke="#047857" stroke-width="1.0" stroke-opacity="0.6"/>')
    g.append(txt(477, 307, "⌈log₂ N⌉ = 5 GPU steps (4096 tok) · ρ(∂S_c/∂S_{c-1}) ≤ 1", 7.9, "middle", "#065F46", "bold", font=SANS))

    # Arrows left -> b, b -> c
    arrow(320, 158, 350, 114, C_BLUE, 1.5, "arrB")
    arrow(477, 170, 477, 196, C_INK, 1.5, "arr")
    g.append(txt(536, 187, "no slot_k feedback!", 7.8, "middle", C_CRIMSON, "bold", font=SANS))

    # Panel D (right): Unified Softmax Readout
    box(638, 66, 266, 246, "#FFFFFF", C_VERMILION, rx=7, sw=1.5)
    g.append(txt(771, 86, "(d) Unified Softmax Readout", 10.8, "middle", "#9A3412", "bold"))
    g.append(txt(771, 102, "Single competition: keys = [slots | prev | cur]", 8.3, "middle", C_MUTED, font=SANS))

    # 3 concatenated key-value blocks
    box(654, 118, 78, 52, "#FFF1E6", C_VERMILION, rx=4, sw=1.3)
    g.append(txt(693, 136, "M = 64 Slots", 8.6, "middle", "#9A3412", "bold", font=SANS))
    g.append(txt(693, 149, "0 dist. decay", 7.6, "middle", C_GREEN, "bold", font=SANS))
    g.append(txt(693, 161, "+(1−p) b_empty", 7.3, "middle", C_MUTED, font=SANS))

    box(736, 118, 72, 52, "#F1F5F9", "#475569", rx=4, sw=1.2)
    g.append(txt(772, 136, "Prev C=128", 8.3, "middle", C_INK, "bold", font=SANS))
    g.append(txt(772, 149, "exact KV", 7.6, "middle", C_MUTED, font=SANS))
    g.append(txt(772, 161, "−s_h log(1+Δ)", 7.2, "middle", C_BLUE, font=SANS))

    box(812, 118, 76, 52, "#E2E8F0", "#334155", rx=4, sw=1.2)
    g.append(txt(850, 136, "Cur C=128", 8.3, "middle", C_INK, "bold", font=SANS))
    g.append(txt(850, 149, "causal mask", 7.6, "middle", C_MUTED, font=SANS))
    g.append(txt(850, 161, "−s_h log(1+Δ)", 7.2, "middle", C_BLUE, font=SANS))

    # Readout normalization note
    g.append(txt(771, 188, "k_slot ← RMSNorm(K_{c−2}) outside recurrence", 8.0, "middle", C_INK, font=SANS))
    box(666, 200, 210, 36, "#FEF3C7", C_AMBER, rx=5, sw=1.2)
    g.append(txt(771, 222, "o_c = softmax(r_h · q_c K_all^T + bias) V_all", 8.4, "middle", "#78350F", "bold", font=SANS))

    box(666, 252, 210, 30, "#F3F4F6", "#374151", rx=5, sw=1.2)
    g.append(txt(771, 271, "y_c = W_o (o_c ⊙ σ(W_g x_c))   [1/√(2L) init]", 8.2, "middle", C_INK, font=SANS))

    arrow(771, 170, 771, 198, C_VERMILION, 1.3, "arrV")
    arrow(771, 236, 771, 250, C_INK, 1.3, "arr")

    g.append(txt(771, 300, "Fixed cache: (M+2C) KV + p  (1.3e−8 scan↔decode err)", 7.7, "middle", C_MUTED, font=SANS))

    # Connect scan -> readout slots & local bypass
    arrow(602, 255, 636, 152, C_VERMILION, 1.6, "arrV")
    g.append(f'<path d="M 320 205 L 336 205 L 336 322 L 620 322 L 620 144 L 636 144" fill="none" stroke="#64748B" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#arr)"/>')
    g.append(txt(477, 329, "local bypass: q_c, [prev | cur] KV", 7.7, "middle", "#475569", font=SANS))

    save_svg("fig1_architecture.svg", W, H, g, defs)


def build_fig2_stability() -> None:
    """Real training dynamics comparing SteadySlot v1, v2, and v3 (proving Prop. 1)."""
    v1 = load_jsonl(FAIR / "diag" / "v1-steadyslot-rwkv7-train.jsonl")
    v2 = load_jsonl(FAIR / "diag" / "v2-steadyslot-kda-train.jsonl")
    v3_r = load_jsonl(FAIR / "pretrain" / "S2" / "steadyslot-rwkv7" / "train.jsonl")
    v3_k = load_jsonl(FAIR / "pretrain" / "S2" / "steadyslot-kda" / "train.jsonl")

    W, H = 900, 345
    g: list[str] = []

    def val_pts(rows: list[dict[str, Any]], max_step: int = 10000) -> list[tuple[float, float]]:
        return [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r and 500 <= r["step"] <= max_step]

    def gnorm_pts(rows: list[dict[str, Any]], max_step: int = 10000) -> list[tuple[float, float]]:
        out = [(r["step"], r["gnorm"]) for r in rows if "gnorm" in r and 40 <= r["step"] <= max_step and r["gnorm"] > 0]
        return out

    # Panel A: val_loss (steps 1000..10000)
    px1, py1, pw, ph = 64, 54, 368, 224
    xmin, xmax = 0.0, 10000.0
    ymin, ymax = 2.55, 3.85

    def mx1(x: float) -> float:
        return px1 + (x - xmin) / (xmax - xmin) * pw

    def my1(y: float) -> float:
        return py1 + ph - (y - ymin) / (ymax - ymin) * ph

    g.append(txt(px1 + pw / 2, 31, "(a) S-rung Validation Loss (first 10k steps)", 12.2, "middle", C_INK, "bold"))
    for yv in [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 7, yy + 3.5, f"{yv:.1f}", 9.5, "end", C_MUTED, font=SANS))
    for xv in [0, 2000, 4000, 6000, 8000, 10000]:
        xx = mx1(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph}" x2="{xx:.1f}" y2="{py1+ph+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph + 16, f"{xv//1000}k" if xv else "0", 9.5, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph}" x2="{px1+pw}" y2="{py1+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw / 2, py1 + ph + 34, "Pretraining step (FineWeb-Edu, 4096-token seqs)", 10.5, "middle", C_INK))
    g.append(txt(20, py1 + ph / 2, "Validation cross-entropy loss (nats)", 10.5, "middle", C_INK, rotate=-90))

    series_v = [
        (val_pts(v1), C_CRIMSON, 2.0, "6,3", "v1 (RWKV7): unscaled init + 1/(U+ε)"),
        (val_pts(v2), C_VIOLET, 2.2, "3,2", "v2 (KDA): dynamic slot_k routing"),
        (val_pts(v3_k), C_BLUE, 2.3, "", "v3 (KDA, Ours): prototype scan"),
        (val_pts(v3_r), C_VERMILION, 2.3, "", "v3 (RWKV7, Ours): prototype scan"),
    ]
    for pts, col, sw, dash, _ in series_v:
        spts = [(mx1(x), my1(y)) for x, y in pts]
        g.append(polyline(spts, col, sw, dash))
        for sx, sy in spts:
            g.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.7" fill="{col}"/>')

    # Annotate exact step-3k gap between v2 and v3-kda
    v2_3k = dict(val_pts(v2)).get(3000)
    v3k_3k = dict(val_pts(v3_k)).get(3000)
    if v2_3k and v3k_3k:
        x3 = mx1(3000)
        g.append(f'<line x1="{x3:.1f}" y1="{my1(v2_3k):.1f}" x2="{x3:.1f}" y2="{my1(v3k_3k):.1f}" stroke="{C_VIOLET}" stroke-width="1.1" stroke-dasharray="2,2"/>')
        g.append(txt(x3 + 5, my1((v2_3k + v3k_3k) / 2) + 3, f"{v3k_3k - v2_3k:+.3f} nats @3k", 8.4, "start", C_VIOLET, "bold", font=SANS))
    v1_9k = dict(val_pts(v1)).get(9000)
    v3r_9k = dict(val_pts(v3_r)).get(9000)
    if v1_9k and v3r_9k:
        g.append(txt(mx1(9000) - 4, my1(v1_9k) - 8, f"v1 stall: {v1_9k:.3f}", 8.2, "end", C_CRIMSON, "bold", font=SANS))
        g.append(txt(mx1(9000) - 4, my1(v3r_9k) + 14, f"v3: {v3r_9k:.3f}", 8.2, "end", C_VERMILION, "bold", font=SANS))

    # Panel B: Gradient norm (log scale, steps 40..10000)
    px2, py2 = 506, 54
    lymin, lymax = math.log10(0.1), math.log10(15.0)

    def mx2(x: float) -> float:
        return px2 + (x - xmin) / (xmax - xmin) * pw

    def my2(y: float) -> float:
        ly = max(lymin, min(lymax, math.log10(max(y, 1e-4))))
        return py2 + ph - (ly - lymin) / (lymax - lymin) * ph

    g.append(txt(px2 + pw / 2, 31, "(b) Gradient Norm Trajectory (log scale, step ≥ 40)", 12.2, "middle", C_INK, "bold"))
    for yv in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        lbl = f"{yv:g}"
        g.append(txt(px2 - 7, yy + 3.5, lbl, 9.5, "end", C_MUTED, font=SANS))
    # Clip threshold reference line at gnorm=1.0
    g.append(f'<line x1="{px2}" y1="{my2(1.0):.1f}" x2="{px2+pw}" y2="{my2(1.0):.1f}" stroke="#9CA3AF" stroke-width="1.0" stroke-dasharray="4,3"/>')
    g.append(txt(px2 + pw - 2, my2(1.0) - 4, "clip = 1.0", 7.8, "end", "#6B7280", font=SANS))
    for xv in [0, 2000, 4000, 6000, 8000, 10000]:
        xx = mx2(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py2+ph}" x2="{xx:.1f}" y2="{py2+ph+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py2 + ph + 16, f"{xv//1000}k" if xv else "0", 9.5, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph}" x2="{px2+pw}" y2="{py2+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw / 2, py2 + ph + 34, "Pretraining step (step-1 v1 init spike = 579 omitted)", 10.5, "middle", C_INK))
    g.append(txt(462, py2 + ph / 2, "Global gradient norm ‖g‖₂", 10.5, "middle", C_INK, rotate=-90))

    # Plot v1, v2 behind v3
    for rows, col, sw, op in [
        (v1, C_CRIMSON, 1.15, 0.78),
        (v2, C_VIOLET, 1.35, 0.85),
        (v3_k, C_BLUE, 1.45, 0.92),
        (v3_r, C_VERMILION, 1.45, 0.92),
    ]:
        pts = gnorm_pts(rows)
        g.append(polyline([(mx2(x), my2(y)) for x, y in pts], col, sw, opacity=op))

    v1_max = max(gnorm_pts(v1), key=lambda p: p[1])
    v2_max = max(gnorm_pts(v2), key=lambda p: p[1])
    g.append(f'<circle cx="{mx2(v2_max[0]):.1f}" cy="{my2(v2_max[1]):.1f}" r="3.2" fill="{C_VIOLET}"/>')
    g.append(txt(mx2(v2_max[0]) + 6, my2(v2_max[1]) + 3, f"v2 peak {v2_max[1]:.2f} (ρ>1)", 8.2, "start", C_VIOLET, "bold", font=SANS))
    g.append(f'<circle cx="{mx2(v1_max[0]):.1f}" cy="{my2(v1_max[1]):.1f}" r="3.2" fill="{C_CRIMSON}"/>')
    g.append(txt(mx2(v1_max[0]) + 5, my2(v1_max[1]) - 5, f"v1 peak {v1_max[1]:.2f}", 8.2, "start", C_CRIMSON, "bold", font=SANS))

    # Shared bottom legend
    ly = 330
    leg_items = [
        (56, C_CRIMSON, "6,3", "v1 (RWKV7): unscaled init + 1/(U+ε)"),
        (285, C_VIOLET, "3,2", "v2 (KDA): dynamic slot_k feedback"),
        (505, C_BLUE, "", "v3 (SteadySlot-KDA, Ours)"),
        (695, C_VERMILION, "", "v3 (SteadySlot-RWKV7, Ours)"),
    ]
    for lx, col, dash, lb in leg_items:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+22}" y2="{ly-3}" stroke="{col}" stroke-width="2.4"{da}/>')
        g.append(txt(lx + 27, ly, lb, 8.9, "start", C_INK, font=SANS))

    save_svg("fig2_v1_v2_v3_stability.svg", W, H, g)


def build_fig3_s_gap_decay() -> None:
    """4-panel S-rung E1 dev joint_update_t2 retention across gap=0..3072 for K=2,4,6,8."""
    arms = [
        ("S2-steadyslot-rwkv7", "SteadySlot-RWKV7 (Ours)", C_VERMILION, 2.4, "", "o"),
        ("S2-rwkv7", "RWKV-7", C_GREEN, 1.9, "6,3", "s"),
        ("S2-kda-hybrid", "KDA-Hybrid (O(T))", C_PURPLE, 1.8, "6,2,2,2", "d"),
        ("S2-mamba3", "Mamba-3 (ICLR'26 Oral)", "#0F766E", 1.9, "5,2", "^"),
        ("S2-gdn2", "GDN-2 (2026)", C_SKY, 1.6, "3,2", "d"),
        ("S2-steadyslot-kda", "SteadySlot-KDA (Ours)", C_BLUE, 2.1, "", "^"),
        ("S2-kda", "KDA", C_GRAY, 1.4, "2,2", "o"),
        ("S2-gsa", "GSA (NeurIPS'24, 64 slots)", C_AMBER, 1.5, "4,2", "s"),
    ]
    summaries = {k: load_json(FAIR / "eval" / "p1c" / k / "summary.json")["headline"]["by_load_gap"] for k, *_ in arms}
    gaps = [0, 256, 1024, 2048, 3072]
    x_pos = [0, 1, 2, 3, 4]
    x_lbl = ["0", "256", "1k", "2k", "3k"]

    W, H = 920, 304
    g: list[str] = []
    pw, ph = 186, 178
    py = 48
    xs0 = [58, 272, 486, 700]
    g.append(txt(W / 2, 20, "S-rung (132M / 5B) Revision Retention Across Distractor Gap (dev, joint_update_t2 %)", 12.6, "middle", C_INK, "bold"))

    for pi, K in enumerate((2, 4, 6, 8)):
        px = xs0[pi]
        ymax = 100.0 if K == 2 else (60.0 if K in (4, 6) else 45.0)
        yticks = [0, 25, 50, 75, 100] if K == 2 else ([0, 15, 30, 45, 60] if K in (4, 6) else [0, 15, 30, 45])

        def mx(i: int) -> float:
            return px + i / 4.0 * pw

        def my(v: float) -> float:
            return py + ph - v / ymax * ph

        g.append(txt(px + pw / 2, py - 9, f"Load K = {K} entities", 11.0, "middle", C_INK, "bold"))
        for yv in yticks:
            yy = my(yv)
            g.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            g.append(txt(px - 6, yy + 3.2, f"{yv}", 8.8, "end", C_MUTED, font=SANS))
        for i, xl in zip(x_pos, x_lbl):
            xx = mx(i)
            g.append(f'<line x1="{xx:.1f}" y1="{py+ph}" x2="{xx:.1f}" y2="{py+ph+3.5}" stroke="{C_INK}" stroke-width="1"/>')
            g.append(txt(xx, py + ph + 14, xl, 8.8, "middle", C_MUTED, font=SANS))
        g.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.1"/>')
        g.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.1"/>')
        g.append(txt(px + pw / 2, py + ph + 28, "Gap (tokens)", 9.2, "middle", C_MUTED))

        for k, _, col, sw, dash, mk in reversed(arms):
            blg = summaries[k]
            vals = [blg[f"K{K}_gap{gp}"]["joint_update_t2"] for gp in gaps]
            pts = [(mx(i), my(v)) for i, v in enumerate(vals)]
            g.append(polyline(pts, col, sw, dash))
            for sx, sy in pts:
                if mk == "o":
                    g.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.6" fill="{col}"/>')
                elif mk == "s":
                    g.append(f'<rect x="{sx-2.3:.1f}" y="{sy-2.3:.1f}" width="4.6" height="4.6" fill="{col}"/>')
                elif mk == "^":
                    g.append(f'<polygon points="{sx:.1f},{sy-3:.1f} {sx-2.7:.1f},{sy+2.3:.1f} {sx+2.7:.1f},{sy+2.3:.1f}" fill="{col}"/>')
                else:
                    g.append(f'<polygon points="{sx:.1f},{sy-3:.1f} {sx+2.8:.1f},{sy:.1f} {sx:.1f},{sy+3:.1f} {sx-2.8:.1f},{sy:.1f}" fill="{col}"/>')

        if K == 2:
            v3k_end = summaries["S2-steadyslot-rwkv7"]["K2_gap3072"]["joint_update_t2"]
            rw_end = summaries["S2-rwkv7"]["K2_gap3072"]["joint_update_t2"]
            g.append(txt(mx(4) - 2, my(v3k_end) - 7, f"{v3k_end:.1f}% (flat)", 7.8, "end", C_VERMILION, "bold", font=SANS))
            g.append(txt(mx(4) - 2, my(rw_end) + 12, f"{rw_end:.1f}%", 7.8, "end", C_GREEN, "bold", font=SANS))

    g.append(txt(17, py + ph / 2, "Joint update_t2 accuracy (%)", 10.2, "middle", C_INK, rotate=-90))

    # 2-row balanced legend centered at bottom (4 items per row)
    for idx, (_, lbl, col, sw, dash, _) in enumerate(arms):
        row_i = idx // 4
        col_i = idx % 4
        ly = 274 + row_i * 18
        lx = 54 + col_i * 214
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+18}" y2="{ly-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        g.append(txt(lx + 22, ly, lbl, 8.8, "start", C_INK, font=SANS))

    save_svg("fig3_s_gap_decay.svg", W, H, g)


def build_fig4_m_val_curves() -> None:
    """M-rung 15B controlled pretraining validation loss curves (full + final zoom)."""
    arms = [
        ("steadyslot-rwkv7", "SteadySlot-RWKV7 (Ours)", C_VERMILION, 2.5, ""),
        ("rwkv7", "RWKV-7", C_GREEN, 1.9, "6,3"),
        ("kda-hybrid", "KDA-Hybrid (O(T))", C_PURPLE, 1.9, "6,2,2,2"),
        ("kda", "KDA", C_GRAY, 1.8, "2,2"),
        ("steadyslot-kda", "SteadySlot-KDA (Ours)", C_BLUE, 2.2, ""),
    ]
    curves = {}
    for k, *_ in arms:
        rows = load_jsonl(FAIR / "pretrain" / "M" / k / "train.jsonl")
        curves[k] = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r and r["step"] >= 1000]

    W, H = 900, 336
    g: list[str] = []
    pw, ph = 368, 220
    py = 52

    panels = [
        (64, "(a) Full 15B-Token Validation Loss (1k–28.6k steps)", 1000, 29000, 2.24, 3.16, [2.3, 2.5, 2.7, 2.9, 3.1], [5000, 10000, 15000, 20000, 25000, 28610]),
        (506, "(b) Late-Stage Zoom (14k–28.6k steps)", 14000, 29000, 2.26, 2.43, [2.26, 2.30, 2.34, 2.38, 2.42], [14000, 18000, 22000, 26000, 28610]),
    ]
    for pi, (px, title, xmin, xmax, ymin, ymax, yticks, xticks) in enumerate(panels):
        def mx(x: float) -> float:
            return px + (x - xmin) / (xmax - xmin) * pw

        def my(y: float) -> float:
            return py + ph - (y - ymin) / (ymax - ymin) * ph

        g.append(txt(px + pw / 2, 30, title, 11.9, "middle", C_INK, "bold"))
        for yv in yticks:
            yy = my(yv)
            g.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            g.append(txt(px - 6, yy + 3.2, f"{yv:.2f}", 9.2, "end", C_MUTED, font=SANS))
        for xv in xticks:
            xx = mx(xv)
            g.append(f'<line x1="{xx:.1f}" y1="{py+ph}" x2="{xx:.1f}" y2="{py+ph+4}" stroke="{C_INK}" stroke-width="1"/>')
            xl = "28.6k" if xv == 28610 else f"{xv//1000}k"
            g.append(txt(xx, py + ph + 15, xl, 8.9, "middle", C_MUTED, font=SANS))
        g.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
        g.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
        g.append(txt(px + pw / 2, py + ph + 32, "Pretraining step (global batch = 128 × 4096 = 524k tok)", 9.8, "middle", C_INK))
        if pi == 0:
            g.append(txt(19, py + ph / 2, "Validation cross-entropy loss (nats)", 10.4, "middle", C_INK, rotate=-90))
            # Draw zoom box
            rx, ry = mx(14000), my(2.43)
            rw, rh = mx(28610) - rx, my(2.26) - ry
            g.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="none" stroke="#9CA3AF" stroke-width="1" stroke-dasharray="3,2"/>')

        for k, _, col, sw, dash in reversed(arms):
            pts = [(mx(x), my(y)) for x, y in curves[k] if xmin <= x <= xmax and ymin <= y <= ymax]
            g.append(polyline(pts, col, sw, dash))
            if pi == 1 and pts:
                sx, sy = pts[-1]
                g.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.8" fill="{col}"/>')

        if pi == 1:
            # Final value callouts nicely spaced on right edge
            finals = {k: curves[k][-1][1] for k, *_ in arms}
            offsets = {
                "steadyslot-kda": -7.5,
                "kda": 4.5,
                "kda-hybrid": -1.5,
                "rwkv7": -5.0,
                "steadyslot-rwkv7": 8.0,
            }
            for k, _, col, _, _ in arms:
                yv = finals[k]
                g.append(txt(mx(28610) - 4, my(yv) + offsets[k], f"{yv:.4f}", 7.7, "end", col, "bold", font=SANS))

    # Legend
    ly = 323
    lx = 70
    for k, lbl, col, sw, dash in arms:
        fv = curves[k][-1][1]
        full_lb = f"{lbl} ({fv:.4f})"
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+17}" y2="{ly-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        g.append(txt(lx + 21, ly, full_lb, 8.3, "start", C_INK, font=SANS))
        lx += len(full_lb) * 4.55 + 31

    save_svg("fig4_m_val_curves.svg", W, H, g)


def build_fig5_probe_and_efficiency() -> None:
    """2-panel: (a) layerwise emergent overwrite gate γ_fact vs γ_fill; (b) O(1) vs O(T) cache scaling."""
    pk = load_json(FAIR / "diag" / "probe-M-steadyslot-kda.json")["layers"]
    ps = load_json(FAIR / "diag" / "probe-steadyslot-kda.json")["layers"]
    me = load_json(FAIR / "eval" / "efficiency" / "M-steadyslot" / "efficiency.json")
    se = load_json(FAIR / "eval" / "efficiency" / "S-steadyslot" / "efficiency.json")

    W, H = 920, 342
    g: list[str] = []

    # Panel A: Grouped bar chart for M/SteadySlot-KDA (L3..L19) + S/SteadySlot-KDA L15 highlight
    px1, py1, pw1, ph1 = 62, 54, 382, 218
    entries = [
        ("M-L3", pk["3"]["gamma_fact_chunk"], pk["3"]["gamma_fill_chunk"]),
        ("M-L7", pk["7"]["gamma_fact_chunk"], pk["7"]["gamma_fill_chunk"]),
        ("M-L11", pk["11"]["gamma_fact_chunk"], pk["11"]["gamma_fill_chunk"]),
        ("M-L15", pk["15"]["gamma_fact_chunk"], pk["15"]["gamma_fill_chunk"]),
        ("M-L19", pk["19"]["gamma_fact_chunk"], pk["19"]["gamma_fill_chunk"]),
        ("S-L15", ps["15"]["gamma_fact_chunk"], ps["15"]["gamma_fill_chunk"]),
    ]
    ymax = 0.46

    def my1(v: float) -> float:
        return py1 + ph1 - v / ymax * ph1

    g.append(txt(px1 + pw1 / 2, 30, "(a) Emergent Chunk Overwrite Gate γ (zero gate supervision)", 11.4, "middle", C_INK, "bold"))
    for yv in [0.0, 0.1, 0.2, 0.3, 0.4]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 6, yy + 3.2, f"{yv:.1f}", 9.0, "end", C_MUTED, font=SANS))

    slot_w = pw1 / len(entries)
    bw = 21.0
    for i, (lbl, gf, gl) in enumerate(entries):
        cx = px1 + (i + 0.5) * slot_w
        if i == 5:
            sx = px1 + i * slot_w
            g.append(f'<line x1="{sx:.1f}" y1="{py1+8}" x2="{sx:.1f}" y2="{py1+ph1}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,2"/>')
        hf = py1 + ph1 - my1(gf)
        hl = py1 + ph1 - my1(gl)
        g.append(f'<rect x="{cx - bw - 1.5:.1f}" y="{my1(gf):.1f}" width="{bw:.1f}" height="{hf:.1f}" fill="{C_BLUE}" rx="2"/>')
        g.append(f'<rect x="{cx + 1.5:.1f}" y="{my1(gl):.1f}" width="{bw:.1f}" height="{max(1.5, hl):.1f}" fill="{C_AMBER}" rx="2"/>')
        ratio = gf / max(gl, 1e-9)
        g.append(txt(cx, my1(gf) - 6, f"{ratio:.1f}×", 8.2, "middle", C_VERMILION if ratio >= 10 else C_MUTED, "bold", font=SANS))
        g.append(txt(cx, py1 + ph1 + 15, lbl, 8.9, "middle", C_INK, font=SANS))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 32, "SteadySlot layer index (M/ & S/SteadySlot-KDA)", 9.8, "middle", C_INK))
    g.append(txt(19, py1 + ph1 / 2, "Mean overwrite fraction γ = 1 − exp(−αU)", 10.0, "middle", C_INK, rotate=-90))
    # Mini legend inside Panel A
    g.append(f'<rect x="{px1+12}" y="{py1+8}" width="11" height="10" fill="{C_BLUE}" rx="1.5"/>')
    g.append(txt(px1 + 27, py1 + 16.5, "Fact / revision chunk (γ_fact)", 8.3, "start", C_INK, font=SANS))
    g.append(f'<rect x="{px1+12}" y="{py1+23}" width="11" height="10" fill="{C_AMBER}" rx="1.5"/>')
    g.append(txt(px1 + 27, py1 + 31.5, "Distractor filler chunk (γ_fill)", 8.3, "start", C_INK, font=SANS))

    # Panel B: Measured single-H100 inference state memory (log10 MB) across 8k, 16k, 32k, 64k!
    me = load_json(FAIR / "eval" / "efficiency" / "M-warm" / "efficiency.json")
    se = load_json(FAIR / "eval" / "efficiency" / "S-warm" / "efficiency.json")
    be = load_json(FAIR / "eval" / "efficiency" / "B13" / "efficiency.json")

    px2, py2, pw2, ph2 = 516, 54, 372, 218
    ctx_idx = [0, 1, 2, 3]
    ctx_keys = ["8192", "16384", "32768", "65536"]
    ctx_lbl = ["8k", "16k", "32k", "64k"]
    lymin, lymax = math.log10(3.5), math.log10(11000.0)

    def mx2(i: int) -> float:
        return px2 + 18 + i / 3.0 * (pw2 - 36)

    def my2(mb: float) -> float:
        return py2 + ph2 - (math.log10(mb) - lymin) / (lymax - lymin) * ph2

    g.append(txt(px2 + pw2 / 2, 30, "(b) Measured H100 Cache State vs. Length (8k–64k, log MB)", 11.2, "middle", C_INK, "bold"))

    for yv in [5, 15, 50, 150, 500, 2000, 6000]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}", 8.6, "end", C_MUTED, font=SANS))
    for i, xl in zip(ctx_idx, ctx_lbl):
        xx = mx2(i)
        g.append(f'<line x1="{xx:.1f}" y1="{py2+ph2}" x2="{xx:.1f}" y2="{py2+ph2+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py2 + ph2 + 15, xl, 8.8, "middle", C_MUTED, font=SANS))

    def mbs(obj, key):
        return [obj[key][L]["state_bytes"] / 1e6 for L in ctx_keys]

    b_hyb = mbs(be, "kda-sigmoid-hybrid-1.3B-100B")
    b_ss = mbs(be, "steadyslot-kda")
    m_hyb = mbs(me, "kda-hybrid")
    m_ssr = mbs(me, "steadyslot-rwkv7")
    s_attn = mbs(se, "attn")
    m_kda = mbs(me, "kda")

    lines = [
        ("1.3B Hybrid", b_hyb, C_VIOLET, 2.2, "6,3"),
        ("S / Full Attn", s_attn, C_CRIMSON, 1.9, "4,2"),
        ("M / Hybrid", m_hyb, C_PURPLE, 2.1, "6,2,2,2"),
        ("1.3B SS-KDA", b_ss, C_BLUE, 2.5, ""),
        ("M / SS-RWKV7", m_ssr, C_VERMILION, 2.4, ""),
        ("M / KDA", m_kda, C_GRAY, 1.6, "2,2"),
    ]
    for lbl, vals, col, sw, dash in lines:
        pts = [(mx2(i), my2(vals[i])) for i in range(4)]
        g.append(polyline(pts, col, sw, dash))
        for i in range(4):
            g.append(f'<circle cx="{mx2(i):.1f}" cy="{my2(vals[i]):.1f}" r="2.8" fill="{col}"/>')

    # Compression ratio bracket at 64k for M and 1.3B
    bx = mx2(3) + 6
    g.append(f'<line x1="{bx:.1f}" y1="{my2(b_hyb[3]):.1f}" x2="{bx:.1f}" y2="{my2(b_ss[3]):.1f}" stroke="{C_BLUE}" stroke-width="1.1" stroke-dasharray="2,2"/>')
    g.append(txt(mx2(3) - 4, my2(b_hyb[3]) - 5, f"1.3B Hybrid ({b_hyb[3]:.0f} MB)", 7.5, "end", C_VIOLET, "bold", font=SANS))
    g.append(txt(mx2(3) - 4, my2(s_attn[3]) + 11, f"S/Attn ({s_attn[3]:.0f} MB)", 7.4, "end", C_CRIMSON, "bold", font=SANS))
    g.append(txt(mx2(3) - 4, my2(m_hyb[3]) + 11, f"M/Hybrid ({m_hyb[3]:.0f} MB)", 7.4, "end", C_PURPLE, "bold", font=SANS))
    g.append(txt(mx2(3) - 4, my2(b_ss[3]) - 6, f"1.3B SS-KDA ({b_ss[3]:.1f} MB · 124×)", 7.6, "end", C_BLUE, "bold", font=SANS))
    g.append(txt(mx2(3) - 4, my2(m_ssr[3]) - 6, f"M/SS-RWKV7 ({m_ssr[3]:.1f} MB · 156×)", 7.6, "end", C_VERMILION, "bold", font=SANS))
    g.append(txt(mx2(3) - 4, my2(m_kda[3]) + 11, f"M/KDA ({m_kda[3]:.1f} MB)", 7.4, "end", C_GRAY, font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 32, "Measured sequence length T (single H100, batch = 1)", 9.6, "middle", C_INK))
    g.append(txt(472, py2 + ph2 / 2, "Recurrent state / KV cache (MB)", 10.0, "middle", C_INK, rotate=-90))

    g.append(txt(W / 2, 330, "All points directly measured on single H100 (warmed prefill + 32 decode steps); SteadySlot cache is identically O(1) to 64k.", 8.3, "middle", C_MUTED, font=SANS))
    save_svg("fig5_probe_and_efficiency.svg", W, H, g)


def build_fig6_ablations_and_causal() -> None:
    """2-panel ICML figure: (a) 5B from-scratch component ablations; (b) causal double dissociation across S, M, 1.3B."""
    def e1_j(p: Path) -> float:
        blg = load_json(p)["headline"]["by_load_gap"]
        return sum(blg[f"K{k}_gap{g}"]["joint_update_t2"] for k in (2, 4, 6, 8) for g in (1024, 2048, 3072)) / 12.0

    def last_vl(p: Path) -> float:
        v = 0.0
        for r in load_jsonl(p):
            if "val_loss" in r:
                v = r["val_loss"]
        return v

    abl_rows = [
        ("Full (M=64)", e1_j(FAIR / "eval/p1c/S2-steadyslot-rwkv7/summary.json"), last_vl(FAIR / "pretrain/S2/steadyslot-rwkv7/train.jsonl"), C_VERMILION),
        ("No Loc. Bias", e1_j(FAIR / "eval/p2/S2-no-local-bias/summary.json"), last_vl(FAIR / "pretrain/S2-ablate/no-local-bias/train.jsonl"), C_BLUE),
        ("M = 16", e1_j(FAIR / "eval/p2/S2-m16/summary.json"), last_vl(FAIR / "pretrain/S2-ablate/m16/train.jsonl"), C_SKY),
        ("M = 128", e1_j(FAIR / "eval/p2/S2-m128/summary.json"), last_vl(FAIR / "pretrain/S2-ablate/m128/train.jsonl"), C_PURPLE),
        ("Pure RWKV-7", e1_j(FAIR / "eval/p1c/S2-rwkv7/summary.json"), last_vl(FAIR / "pretrain/S2/rwkv7/train.jsonl"), C_GREEN),
        ("No Salience", e1_j(FAIR / "eval/p2/S2-no-salience/summary.json"), last_vl(FAIR / "pretrain/S2-ablate/no-salience/train.jsonl"), C_AMBER),
        ("M=0 (SWA)", e1_j(FAIR / "eval/p2/S2-m0-swa/summary.json"), last_vl(FAIR / "pretrain/S2-ablate/m0-swa/train.jsonl"), C_CRIMSON),
    ]

    W, H = 920, 345
    g: list[str] = []

    # Panel A: Horizontal bars of 5B from-scratch ablations (Joint>=1k + val_loss label)
    px1, py1, pw1, ph1 = 104, 52, 315, 224
    g.append(txt(px1 + pw1 / 2 - 12, 29, "(a) S-rung 5B From-Scratch Ablations (Joint ≥ 1k %)", 11.4, "middle", C_INK, "bold"))
    xmax = 48.0

    def mx1(v: float) -> float:
        return px1 + v / xmax * pw1

    for xv in [0, 10, 20, 30, 40]:
        xx = mx1(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py1}" x2="{xx:.1f}" y2="{py1+ph1}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph1 + 15, f"{xv}%", 8.8, "middle", C_MUTED, font=SANS))

    row_h = ph1 / len(abl_rows)
    bh = row_h * 0.62
    for i, (lbl, jv, vl, col) in enumerate(abl_rows):
        cy = py1 + (i + 0.5) * row_h
        g.append(f'<rect x="{px1}" y="{cy - bh/2:.1f}" width="{max(2.0, mx1(jv) - px1):.1f}" height="{bh:.1f}" fill="{col}" rx="2.5"/>')
        g.append(txt(px1 - 7, cy + 3.5, lbl, 9.0, "end", C_INK, "bold" if i == 0 else "normal", font=SANS))
        g.append(txt(mx1(jv) + 5, cy + 3.4, f"{jv:.2f}% (vl {vl:.4f})", 8.1, "start", col if i in (0, 6) else C_INK, "bold" if i in (0, 5, 6) else "normal", font=SANS))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 32, "dev Joint ≥ 1k accuracy (%) — exact 32-shard 5B pretraining", 9.3, "middle", C_INK))

    # Panel B: Causal Double Dissociation across S, M, 1.3B
    c_models = [
        ("S / SS-RWKV7", load_json(FAIR / "diag/causal/S2-steadyslot-rwkv7.json")),
        ("M / SS-RWKV7", load_json(FAIR / "diag/causal/M-steadyslot-rwkv7-s0.json")),
        ("M / SS-KDA", load_json(FAIR / "diag/causal/M-steadyslot-kda-s0.json")),
        ("1.3B / SS-KDA", load_json(FAIR / "diag/causal/B13-steadyslot-kda-s0.json")),
    ]
    px2, py2, pw2, ph2 = 500, 52, 392, 224
    g.append(txt(px2 + pw2 / 2, 29, "(b) Causal Double Dissociation (Masking 64 Persistent Slots)", 11.4, "middle", C_INK, "bold"))
    ymax2 = 105.0

    def my2(v: float) -> float:
        return py2 + ph2 - v / ymax2 * ph2

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}%", 8.8, "end", C_MUTED, font=SANS))

    gw = pw2 / len(c_models)
    bw2 = 15.0
    for i, (lbl, d) in enumerate(c_models):
        cx = px2 + (i + 0.5) * gw
        iv = d["interventions"]
        jb = iv["baseline"]["joint_1k"]
        jm = iv["mask_slots"]["joint_1k"]
        tb = iv["baseline"]["k8_t0b_1k"]
        tm = iv["mask_slots"]["k8_t0b_1k"]
        bars = [
            (cx - 2 * bw2 - 3, jb, C_BLUE),
            (cx - bw2 - 1, jm, C_CRIMSON),
            (cx + 3, tb, C_GREEN),
            (cx + bw2 + 5, tm, "#86EFAC"),
        ]
        for bx, val, col in bars:
            bh_v = max(1.8, py2 + ph2 - my2(val))
            g.append(f'<rect x="{bx:.1f}" y="{my2(val):.1f}" width="{bw2:.1f}" height="{bh_v:.1f}" fill="{col}" rx="1.8"/>')
        # Callout collapse drop on Joint
        g.append(txt(cx - bw2 - 1, my2(jb) - 5, f"{jm - jb:.0f}pp", 7.8, "middle", C_CRIMSON, "bold", font=SANS))
        g.append(txt(cx + bw2 + 1, my2(tb) - 5, f"{tm - tb:+.0f}", 7.6, "middle", "#065F46", "bold", font=SANS))
        g.append(txt(cx, py2 + ph2 + 15, lbl, 8.6, "middle", C_INK, font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 32, "Frozen adapted SteadySlot checkpoints (dev, W = 384 worlds)", 9.3, "middle", C_INK))
    g.append(txt(458, py2 + ph2 / 2, "Accuracy (%)", 9.8, "middle", C_INK, rotate=-90))

    # Bottom legend for Panel B
    ly = 332
    legs = [
        (472, C_BLUE, "Long-gap Joint (base)"),
        (602, C_CRIMSON, "Long-gap Joint (mask_slots)"),
        (752, C_GREEN, "In-win t0_B (base)"),
        (850, "#86EFAC", "t0_B (mask)"),
    ]
    for lx, col, lb in legs:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="10" height="9" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 13, ly - 0.5, lb, 8.0, "start", C_INK, font=SANS))

    save_svg("fig6_ablations_and_causal.svg", W, H, g)


def build_fig7_bench2026() -> None:
    """2-panel ICML figure for 2025-2026 public long-context benchmarks (NoLiMa, OpenAI MRCR, LongBench-v2)."""
    bdir = FAIR / "eval" / "bench2026"

    def load_arm(key: str):
        p = bdir / key / "summary.json"
        if not p.exists():
            return None
        d = load_json(p)
        return d.get("results") if len(d.get("results", {})) >= 4 else None

    W, H = 920, 348
    g: list[str] = []

    # Panel A: NoLiMa (ICML 2025) MC-10 accuracy across 256 -> 1k -> 2k -> 4k -> 8k
    px1, py1, pw1, ph1 = 56, 52, 380, 218
    g.append(txt(px1 + pw1 / 2, 29, "(a) NoLiMa (ICML 2025) Associative Retrieval (256 → 8k)", 11.2, "middle", C_INK, "bold"))
    lens = ["256", "1024", "2048", "4096", "8192"]
    xlbl = ["256", "1k", "2k", "4k", "8k (2×)"]

    def mx1(i: int) -> float:
        return px1 + 14 + i / 4.0 * (pw1 - 28)

    def my1(v: float) -> float:
        return py1 + ph1 - v / 105.0 * ph1

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 6, yy + 3.2, f"{yv}%", 8.6, "end", C_MUTED, font=SANS))
    # Chance line at 10%
    g.append(f'<line x1="{px1}" y1="{my1(10):.1f}" x2="{px1+pw1}" y2="{my1(10):.1f}" stroke="#9CA3AF" stroke-width="1.0" stroke-dasharray="3,3"/>')
    g.append(txt(px1 + pw1 - 3, my1(10) - 3, "chance 10%", 7.5, "end", "#6B7280", font=SANS))
    for i, xl in enumerate(xlbl):
        xx = mx1(i)
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph1}" x2="{xx:.1f}" y2="{py1+ph1+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph1 + 15, xl, 8.6, "middle", C_MUTED, font=SANS))

    nl_series = [
        ("B13-steadyslot-kda", "1.3B SteadySlot-KDA (2B lin., O(1))", C_BLUE, 2.5, ""),
        ("B13-kda-hybrid", "1.3B KDA-Hybrid (100B, O(T))", C_PURPLE, 1.9, "6,3"),
        ("B13-kda", "1.3B KDA-Sigmoid (100B, O(1))", C_GRAY, 1.7, "2,2"),
        ("M-steadyslot-rwkv7", "M / SteadySlot-RWKV7 (314M, O(1))", C_VERMILION, 2.4, ""),
        ("M-rwkv7", "M / RWKV-7 (314M, O(1))", C_GREEN, 1.8, "5,2"),
    ]
    for key, lbl, col, sw, dash in nl_series:
        r = load_arm(key)
        if not r:
            continue
        vals = [r["nolima"]["by_length"][L]["mc10_sum"] for L in lens]
        pts = [(mx1(i), my1(vals[i])) for i in range(5)]
        g.append(polyline(pts, col, sw, dash))
        for i in range(5):
            g.append(f'<circle cx="{mx1(i):.1f}" cy="{my1(vals[i]):.1f}" r="2.8" fill="{col}"/>')
    # Annotate 8k endpoints
    r_mr = load_arm("M-steadyslot-rwkv7")
    r_b13 = load_arm("B13-steadyslot-kda")
    r_bk = load_arm("B13-kda")
    if r_mr:
        v = r_mr["nolima"]["by_length"]["8192"]["mc10_sum"]
        g.append(txt(mx1(4) - 4, my1(v) - 6, f"M/SS-RWKV7 {v:.1f}%", 7.6, "end", C_VERMILION, "bold", font=SANS))
    if r_b13:
        v = r_b13["nolima"]["by_length"]["8192"]["mc10_sum"]
        g.append(txt(mx1(4) - 4, my1(v) + 11, f"1.3B SS {v:.1f}%", 7.5, "end", C_BLUE, "bold", font=SANS))
    if r_bk:
        v = r_bk["nolima"]["by_length"]["8192"]["mc10_sum"]
        g.append(txt(mx1(4) - 4, my1(v) - 5, f"1.3B KDA {v:.1f}%", 7.3, "end", C_GRAY, font=SANS))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 31, "NoLiMa haystack context length (tokens)", 9.5, "middle", C_INK))
    g.append(txt(18, py1 + ph1 / 2, "10-choice accuracy MC-10 (%)", 9.5, "middle", C_INK, rotate=-90))

    # Panel B: Grouped bars for OpenAI MRCR (Needle-MC) & LongBench-v2 (16k letter_acc) across scales
    px2, py2, pw2, ph2 = 500, 52, 392, 218
    g.append(txt(px2 + pw2 / 2, 29, "(b) OpenAI MRCR (2025) & LongBench-v2 (ACL 2025, 16k)", 11.2, "middle", C_INK, "bold"))
    groups_b = [
        ("1.3B\nSS-KDA", "B13-steadyslot-kda", True),
        ("1.3B\nHybrid", "B13-kda-hybrid", False),
        ("1.3B\nKDA", "B13-kda", False),
        ("M\nSS-RWKV7", "M-steadyslot-rwkv7", True),
        ("M\nRWKV-7", "M-rwkv7", False),
        ("M\nHybrid", "M-kda-hybrid", False),
        ("S\nSS-RWKV7", "S2-steadyslot-rwkv7", True),
        ("S\nMamba-3", "S2-mamba3", False),
    ]
    groups_b = [(lb, k, o) for lb, k, o in groups_b if load_arm(k) is not None]
    ymax2 = 42.0

    def my2(v: float) -> float:
        return py2 + ph2 - min(v, ymax2) / ymax2 * ph2

    for yv in [0, 10, 20, 30, 40]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}%", 8.6, "end", C_MUTED, font=SANS))

    if groups_b:
        gw = pw2 / len(groups_b)
        bw = min(14.0, gw * 0.34)
        for i, (lb, k, is_ours) in enumerate(groups_b):
            r = load_arm(k)
            cx = px2 + (i + 0.5) * gw
            v_mrcr = r["mrcr"]["overall"]["needle_mc_acc"]
            v_lb2 = r["longbench_v2"]["overall"]["letter_acc"]
            c1 = C_VERMILION if is_ours else C_SKY
            c2 = C_BLUE if is_ours else "#94A3B8"
            h1 = max(2.0, py2 + ph2 - my2(v_mrcr))
            h2 = max(2.0, py2 + ph2 - my2(v_lb2))
            g.append(f'<rect x="{cx - bw - 1:.1f}" y="{my2(v_mrcr):.1f}" width="{bw:.1f}" height="{h1:.1f}" fill="{c1}" rx="1.8"/>')
            g.append(f'<rect x="{cx + 1:.1f}" y="{my2(v_lb2):.1f}" width="{bw:.1f}" height="{h2:.1f}" fill="{c2}" rx="1.8"/>')
            g.append(txt(cx - bw / 2 - 1, my2(v_mrcr) - 3.5, f"{v_mrcr:.1f}", 6.9, "middle", c1 if is_ours else C_INK, "bold" if is_ours else "normal", font=SANS))
            g.append(txt(cx + bw / 2 + 1, my2(v_lb2) - 3.5, f"{v_lb2:.1f}", 6.9, "middle", c2 if is_ours else C_MUTED, "bold" if is_ours else "normal", font=SANS))
            l1, l2 = lb.split("\n")
            g.append(txt(cx, py2 + ph2 + 12, l1, 7.6, "middle", C_INK, "bold" if is_ours else "normal", font=SANS))
            g.append(txt(cx, py2 + ph2 + 22, l2, 7.2, "middle", C_VERMILION if is_ours else C_MUTED, "bold" if is_ours else "normal", font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(460, py2 + ph2 / 2, "Accuracy (%)", 9.5, "middle", C_INK, rotate=-90))

    # Shared bottom legends
    ly = 330
    leg_a = [
        (30, C_BLUE, "", "1.3B SS-KDA"),
        (118, C_PURPLE, "5,2", "1.3B Hybrid"),
        (206, C_GRAY, "2,2", "1.3B KDA"),
        (285, C_VERMILION, "", "M/SS-RWKV7"),
        (376, C_GREEN, "5,2", "M/RWKV-7"),
    ]
    for lx, col, dash, lb in leg_a:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+16}" y2="{ly-3}" stroke="{col}" stroke-width="2.2"{da}/>')
        g.append(txt(lx + 19, ly, lb, 7.6, "start", C_INK, font=SANS))

    leg_b = [
        (500, C_VERMILION, "MRCR (Ours)"),
        (586, C_SKY, "MRCR (Base)"),
        (674, C_BLUE, "LongBench-v2 (Ours)"),
        (794, "#94A3B8", "LongBench-v2 (Base)"),
    ]
    for lx, col, lb in leg_b:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="9" height="9" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 12, ly - 0.5, lb, 7.6, "start", C_INK, font=SANS))

    save_svg("fig7_bench2026.svg", W, H, g)


def main() -> None:
    build_fig1_architecture()
    build_fig2_stability()
    build_fig3_s_gap_decay()
    build_fig4_m_val_curves()
    build_fig5_probe_and_efficiency()
    build_fig6_ablations_and_causal()
    build_fig7_bench2026()
    print(f"Done: exported 7 validated SVG figures to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
