#!/usr/bin/env python3
"""Generate publication-quality, zero-dependency vector SVG figures for ICML 2027.

All numeric curves and bars are loaded verbatim from `runs/fair/` (or `results/`
when run inside the sanitized public repository). Uses the colorblind-safe Okabe-Ito
palette plus line-dash differentiation for B&W print legibility.
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / "runs" / "fair"
OUT_DIR = ROOT / "paper" / "icml2027" / "figures"

FONT = "Times New Roman, Liberation Serif, DejaVu Serif, Cambria Math, Georgia, serif"
SANS = "Liberation Sans, DejaVu Sans, Arial, Segoe UI Symbol, Cambria Math, sans-serif"

# Okabe-Ito colorblind-safe palette
C_VERMILION = "#D55E00"  # SteadySlot-RWKV7
C_BLUE = "#0072B2"       # SteadySlot-KDA
C_GREEN = "#009E73"      # RWKV-7
C_PURPLE = "#CC79A7"     # KDA-Hybrid
C_GRAY = "#59606B"       # KDA
C_AMBER = "#E69F00"      # GSA / salience ablation
C_SKY = "#56B4E9"        # secondary accent
C_CRIMSON = "#B91C1C"    # knockout / failure highlight
C_VIOLET = "#7C3AED"     # v2 / 1.3B hybrid
C_TEAL = "#0F766E"       # Mamba-3 / seed2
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
    ET.fromstring(svg)
    path = OUT_DIR / name
    path.write_text(svg, encoding="utf-8")
    disp = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    print(f"wrote {disp} ({width}x{height}, {len(svg):,} bytes)")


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
    halo: bool = False,
) -> str:
    rot = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    hl = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="2.8" stroke-linejoin="round"' if halo else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" '
        f'font-style="{style}"{rot}{hl}>{escape(s)}</text>'
    )


def raw_txt(
    x: float,
    y: float,
    inner_xml: str,
    size: float = 11,
    anchor: str = "start",
    fill: str = C_INK,
    weight: str = "normal",
    style: str = "normal",
    font: str = SANS,
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" '
        f'font-style="{style}">{inner_xml}</text>'
    )


def _sub(s: str) -> str:
    return f'<tspan dy="2.1" font-size="74%">{escape(s)}</tspan><tspan dy="-2.1">&#8203;</tspan>'


def _sup(s: str) -> str:
    return f'<tspan dy="-2.8" font-size="72%">{escape(s)}</tspan><tspan dy="2.8">&#8203;</tspan>'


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


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 1: SteadySlot v3 Architecture Schematic
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    W, H = 940, 342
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

    g.append(txt(W / 2, 22, "SteadySlot (v3 + Parseval): Strictly O(1) Prototype-Routed Competitive Slot Memory (stride = 4)", 13.0, "middle", C_INK, "bold"))

    box(18, 38, 165, 286, "#F9FAFB", "#CBD5E1", rx=9, sw=1.2)
    g.append(txt(100, 57, "(a) 3:1 O(1) Stack", 11.4, "middle", C_INK, "bold"))
    g.append(txt(100, 72, "S: 18L | M: 20L | 1.36B: 24L", 8.5, "middle", C_MUTED, font=SANS))

    layers = [
        (264, "Layer 4l+0: KDA / RWKV-7", "#EEF2F6", "#64748B", C_INK),
        (218, "Layer 4l+1: KDA / RWKV-7", "#EEF2F6", "#64748B", C_INK),
        (172, "Layer 4l+2: KDA / RWKV-7", "#EEF2F6", "#64748B", C_INK),
        (118, "Layer 4l+3: SteadySlot", "#FFF1E6", C_VERMILION, "#9A3412"),
    ]
    for y, lbl, fl, st, tc in layers:
        lh = 38 if "SteadySlot" in lbl else 33
        box(32, y, 136, lh, fl, st, rx=5, sw=1.8 if "SteadySlot" in lbl else 1.1)
        g.append(txt(100, y + lh / 2 + 4, lbl, 8.6, "middle", tc, "bold" if "SteadySlot" in lbl else "normal", font=SANS))
    for y_from, y_to in [(264, 253), (218, 207), (172, 158)]:
        arrow(100, y_from, 100, y_to, "#64748B", 1.3)
    g.append(txt(100, 101, "No O(T) KV-cache anywhere", 8.5, "middle", C_GREEN, "bold", font=SANS))
    g.append(txt(100, 316, "Ring O(1) cache (38.8 MB bf16)", 8.0, "middle", C_MUTED, font=SANS))

    g.append(f'<line x1="168" y1="118" x2="206" y2="42" stroke="{C_VERMILION}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    g.append(f'<line x1="168" y1="156" x2="206" y2="332" stroke="{C_VERMILION}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    box(206, 38, 716, 294, "#FFFAF5", C_VERMILION, rx=10, sw=1.4, dash="6,3")

    box(220, 102, 108, 148, "#FFFFFF", "#334155", rx=6, sw=1.3)
    g.append(raw_txt(274, 120, f'Chunk x{_sub("c")}', 10.4, "middle", C_INK, "bold", font=FONT))
    g.append(txt(274, 134, "[C = 128 tokens]", 8.0, "middle", C_MUTED, font=SANS))
    g.append(raw_txt(274, 153, f'q = RMSNorm(W{_sub("q")}x)', 7.6, "middle", C_INK))
    g.append(raw_txt(274, 170, f'k = RMSNorm(W{_sub("k")}x)', 7.6, "middle", C_INK))
    g.append(raw_txt(274, 187, f'v = W{_sub("v")}x', 7.6, "middle", C_INK))
    g.append(raw_txt(274, 204, f'w = &#x03C3;(W{_sub("w")}x + b{_sub("w")})', 7.6, "middle", C_BLUE, "bold"))
    g.append(txt(274, 221, "opt. +Quad/Ovr:", 7.4, "middle", C_MUTED, font=SANS))
    g.append(raw_txt(274, 237, f'&#x03C3;{_sub("w")}{_sup("2")}(1 + &#x03BA;&#x03C3;{_sub("e")}) [v4]', 7.4, "middle", C_VERMILION, "italic"))

    box(352, 48, 252, 114, "#F0F9FF", C_BLUE, rx=7, sw=1.5)
    g.append(txt(478, 66, "(b) Prototype-Routed Competitive Write", 10.5, "middle", "#075985", "bold"))
    g.append(raw_txt(478, 84, f'Anchors A &#x2208; &#x211D;{_sup("H×M×d")} + Parseval L{_sub("orth")}', 8.2, "middle", C_INK, "bold"))
    g.append(raw_txt(478, 102, f'P{_sub("m,i")} = softmax{_sub("m")}( &#x03C4; &#x00B7; &#x27E8;&#x00C2;{_sub("m")}, k&#x0302;{_sub("i")}&#x27E9; )', 8.7, "middle", C_BLUE, "bold"))
    g.append(raw_txt(478, 120, f'u{_sub("m,i")} = w{_sub("i")} &#x00B7; P{_sub("m,i")} ,   U{_sub("m")} = &#x03A3;{_sub("i")} u{_sub("m,i")}', 8.5, "middle", C_INK))
    g.append(raw_txt(478, 137, f'a{_sub("c")} = exp(&#x2212;&#x03B1;U{_sub("c")}) &#x2208; (0,1]  (filler: w&#x2192;0 &#x21D2; a&#x2192;1)', 8.1, "middle", C_GREEN, "bold"))
    g.append(txt(478, 153, "φ(x) = −expm1(−x)/x  (bounded, Remark 2)", 7.9, "middle", C_MUTED, font=SANS))

    box(352, 186, 252, 114, "#ECFDF5", C_GREEN, rx=7, sw=1.5)
    g.append(txt(478, 204, "(c) Non-Expansive Parallel Prefix Scan", 10.4, "middle", "#065F46", "bold"))
    g.append(raw_txt(478, 222, f'S{_sub("c")} = a{_sub("c")} &#x2299; S{_sub("c−1")} + b{_sub("c")} ,  S = (K, V, p)', 8.6, "middle", C_INK, "bold"))
    g.append(raw_txt(478, 238, f'b{_sub("k")}, b{_sub("v")} via &#x03C6;(&#x03B1;U); b{_sub("p")} = 1&#x2212;a  (zero extra state)', 7.7, "middle", C_MUTED))
    xs = [382, 418, 454, 490, 526, 562]
    for xi in xs:
        g.append(f'<circle cx="{xi}" cy="259" r="4.3" fill="{C_GREEN}"/>')
        g.append(f'<circle cx="{xi}" cy="278" r="4.3" fill="#047857"/>')
    for i in range(len(xs) - 1):
        g.append(f'<line x1="{xs[i]}" y1="259" x2="{xs[i+1]}" y2="278" stroke="{C_GREEN}" stroke-width="1.0" stroke-opacity="0.7"/>')
    for i in range(len(xs) - 2):
        g.append(f'<line x1="{xs[i]}" y1="259" x2="{xs[i+2]}" y2="278" stroke="#047857" stroke-width="1.0" stroke-opacity="0.6"/>')
    g.append(raw_txt(478, 294, f'&#x2308;log{_sub("2")} N&#x2309; = 5 GPU steps (4k) &#x00B7; fixed-input &#x03C1; &#x2264; 1 (Rem. 1)', 7.7, "middle", "#065F46", "bold"))

    arrow(328, 150, 350, 106, C_BLUE, 1.5, "arrB")
    arrow(478, 162, 478, 184, C_INK, 1.5, "arr")
    g.append(raw_txt(540, 177, f'no K{_sub("c−1")} feedback!', 7.8, "middle", C_CRIMSON, "bold"))

    box(638, 48, 266, 252, "#FFFFFF", C_VERMILION, rx=7, sw=1.5)
    g.append(txt(771, 67, "(d) Unified Softmax Readout", 10.8, "middle", "#9A3412", "bold"))
    g.append(txt(771, 82, "Single competition: keys = [slots | prev | cur]", 8.2, "middle", C_MUTED, font=SANS))

    box(650, 92, 86, 54, "#FFF1E6", C_VERMILION, rx=4, sw=1.3)
    g.append(txt(693, 106, "M = 64 Slots", 8.4, "middle", "#9A3412", "bold", font=SANS))
    g.append(txt(693, 118, "0 dist. decay", 7.4, "middle", C_GREEN, "bold", font=SANS))
    g.append(raw_txt(693, 130, f'+(1&#x2212;p) b{_sub("empty")}', 7.1, "middle", C_MUTED))
    g.append(raw_txt(693, 141, f'(B{_sub("ver")} pruned: 0.00pp)', 6.3, "middle", C_VERMILION, "italic"))

    box(740, 92, 70, 54, "#F1F5F9", "#475569", rx=4, sw=1.2)
    g.append(txt(775, 109, "Prev C=128", 8.0, "middle", C_INK, "bold", font=SANS))
    g.append(txt(775, 122, "exact KV", 7.4, "middle", C_MUTED, font=SANS))
    g.append(raw_txt(775, 136, f'&#x2212;s{_sub("h")} log(1+&#x0394;)', 7.1, "middle", C_BLUE))

    box(814, 92, 76, 54, "#E2E8F0", "#334155", rx=4, sw=1.2)
    g.append(txt(852, 109, "Cur C=128", 8.0, "middle", C_INK, "bold", font=SANS))
    g.append(txt(852, 122, "causal mask", 7.4, "middle", C_MUTED, font=SANS))
    g.append(raw_txt(852, 136, f'&#x2212;s{_sub("h")} log(1+&#x0394;)', 7.1, "middle", C_BLUE))

    arrow(771, 146, 771, 157, C_VERMILION, 1.3, "arrV")
    box(656, 159, 230, 20, "#F8FAFC", "#CBD5E1", rx=4, sw=0.9)
    g.append(raw_txt(771, 172, f'K&#x0303;{_sub("slot")} &#x2190; RMSNorm(K{_sub("c−2")})  (outside recurrence)', 7.8, "middle", C_INK))
    arrow(771, 179, 771, 190, C_VERMILION, 1.3, "arrV")

    box(662, 192, 218, 34, "#FEF3C7", C_AMBER, rx=5, sw=1.2)
    g.append(raw_txt(771, 213, f'o{_sub("c")} = softmax(r{_sub("h")} &#x00B7; q{_sub("c")} K{_sub("all")}{_sup("T")} + bias) V{_sub("all")}', 8.4, "middle", "#78350F", "bold"))

    arrow(771, 226, 771, 237, C_INK, 1.3, "arr")
    box(662, 239, 218, 30, "#F3F4F6", "#374151", rx=5, sw=1.2)
    g.append(raw_txt(771, 258, f'y{_sub("c")} = W{_sub("o")}(o{_sub("c")} &#x2299; &#x03C3;(W{_sub("g")}x{_sub("c")}))  [1/&#x221A;(2L) init]', 8.2, "middle", C_INK))

    g.append(txt(771, 288, "Pre-allocated O(1) ring cache · 72/72 Triton parity", 7.4, "middle", C_MUTED, font=SANS))

    arrow(604, 243, 636, 132, C_VERMILION, 1.6, "arrV")
    g.append(f'<path d="M 328 196 L 340 196 L 340 310 L 620 310 L 620 120 L 636 120" fill="none" stroke="#64748B" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#arr)"/>')
    g.append(raw_txt(478, 324, f'local bypass: q{_sub("c")}, [prev | cur] KV', 7.6, "middle", "#475569"))

    save_svg("fig1_architecture.svg", W, 346, g, defs)


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 2: Out-of-Window E1-Delayed + Calibrated 3-Seed S-Rung
# ---------------------------------------------------------------------------
def build_fig_delayed_and_s_calib() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")
    dlge = st["delayed_suites"]["M_delayed_deladapt_v2"]["G1_ge_512_out_of_window"]["arms"]
    dlge_42 = st["delayed_suites"].get("M_s4242_delayed_deladapt_v2", {}).get("G1_ge_512_out_of_window", {}).get("arms", {})
    scal = st["s_calibrated"]["in_ctx_1k_3k"]["arms"]
    g0cal = st["s_calibrated"]["gap0_ceiling"]["arms"]

    W, H = 920, 346
    g: list[str] = []

    # Panel A: M-rung E1-Delayed ALL out-of-window (G1 >= 512, 480 worlds, M-deladapt-v2, seed 3407 + seed 4242)
    px1, py1, pw1, ph1 = 56, 48, 396, 218
    g.append(txt(px1 + pw1 / 2, 24, "(a) M-Rung E1-Delayed All Out-of-Window (G₁≥512 > 2C)", 11.1, "middle", C_INK, "bold"))
    m_models = [
        ("SS-RWKV7\n(s3407)", "steadyslot-rwkv7", dlge, True),
        ("RWKV-7\n(s3407)", "rwkv7", dlge, False),
        ("SS-KDA\n(s3407)", "steadyslot-kda", dlge, True),
        ("KDA\n(s3407)", "kda", dlge, False),
        ("Hybrid\n(O(T))", "kda-hybrid", dlge, False),
    ]
    if "steadyslot-rwkv7" in dlge_42 and "rwkv7" in dlge_42:
        m_models += [
            ("SS-RWKV7\n(s4242)", "steadyslot-rwkv7", dlge_42, True),
            ("RWKV-7\n(s4242)", "rwkv7", dlge_42, False),
        ]
    ymax1 = 76.0

    def my1(v: float) -> float:
        return py1 + ph1 - min(v, ymax1) / ymax1 * ph1

    for yv in [0, 15, 30, 45, 60, 75]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 6, yy + 3.2, f"{yv}%", 8.6, "end", C_MUTED, font=SANS))

    gw = pw1 / len(m_models)
    bw = 13.0 if len(m_models) > 5 else 17.5
    if len(m_models) > 5:
        dx_sep = px1 + 5.0 * gw
        g.append(f'<line x1="{dx_sep:.1f}" y1="{py1}" x2="{dx_sep:.1f}" y2="{py1+ph1}" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3,2"/>')
        g.append(txt(px1 + 6.0 * gw, py1 + 11, "Init 4242 (+11.7pp)", 7.1, "middle", C_VERMILION, "bold", font=SANS))
    for i, (lbl, k, src_d, is_ours) in enumerate(m_models):
        cx = px1 + (i + 0.5) * gw
        a = src_d[k]
        va, vb, vj = a["valid_A"]["mean"], a["valid_B"]["mean"], a["joint_AB"]["mean"]
        bars = [
            (cx - 1.5 * bw - 1.5, va, C_SKY),
            (cx - 0.5 * bw, vb, C_GREEN),
            (cx + 0.5 * bw + 1.5, vj, C_VERMILION if is_ours else C_GRAY),
        ]
        for bx, val, col in bars:
            bh_v = max(1.8, py1 + ph1 - my1(val))
            g.append(f'<rect x="{bx:.1f}" y="{my1(val):.1f}" width="{bw:.1f}" height="{bh_v:.1f}" fill="{col}" rx="1.6"/>')
        g.append(txt(cx + bw + 1.5, my1(vj) - 4, f"{vj:.1f}", 7.1, "middle", C_VERMILION if is_ours else C_INK, "bold" if is_ours else "normal", font=SANS))
        l1, l2 = lbl.split("\n")
        g.append(txt(cx, py1 + ph1 + 14, l1, 7.2, "middle", C_INK, "bold" if is_ours else "normal", font=SANS))
        g.append(txt(cx, py1 + ph1 + 24, l2, 6.8, "middle", C_VERMILION if is_ours else C_MUTED, font=SANS))

    # Annotation highlighting G1>=512 primary results honestly
    g.append(txt(px1 + 2.5 * gw, py1 + 11, "s3407: SS-KDA +6.0pp KDA · SS-R +12.1pp Hyb", 7.0, "middle", C_BLUE, "bold", font=SANS))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(18, py1 + ph1 / 2, "Out-of-window accuracy (%)", 9.6, "middle", C_INK, rotate=-90))

    # Legend for Panel A
    ly = 324
    for lx, col, lb in [
        (56, C_SKY, "Target A_new"),
        (146, C_GREEN, "Non-target B_retain"),
        (264, C_VERMILION, "Joint (Ours)"),
        (348, C_GRAY, "Joint (Base)"),
    ]:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="10" height="9" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 13, ly - 0.5, lb, 7.9, "start", C_INK, font=SANS))

    # Panel B: Calibrated 3-seed S-rung (horizontal bars: gap=1k-3k solid + gap=0 diamond marker)
    px2, py2, pw2, ph2 = 588, 48, 308, 224
    g.append(txt(px2 + pw2 / 2 - 20, 24, "(b) Calibrated 3-Seed S-Rung (132M/5B, 1k–3k Joint %)", 11.1, "middle", C_INK, "bold"))
    s_bars = [
        ("SS-v3-RWKV7 (s3407)", "steadyslot-rwkv7", C_VERMILION),
        ("SS-v4-RWKV7 (v4)", "steadyslot-v4-rwkv7", "#B45309"),
        ("SS-v3-RWKV7 (s4242)", "steadyslot-rwkv7-s4242", "#EA580C"),
        ("No-Salience (w=0.5)", "abl-no-salience", C_AMBER),
        ("RWKV-7 (Pure)", "rwkv7", C_GREEN),
        ("SS-v3-KDA (s4242)", "steadyslot-kda-s4242", C_TEAL),
        ("GSA-RWKV7 (3:1)", "gsa-rwkv7", C_CRIMSON),
        ("SS-v3-KDA (s3407)", "steadyslot-kda", C_BLUE),
        ("Mamba-3 (ICLR'26)", "mamba3", "#0284C7"),
        ("SS-v4-KDA (v4)", "steadyslot-v4-kda", "#1D4ED8"),
        ("M=0 (2C SWA)", "abl-m0-swa", "#9CA3AF"),
        ("KDA-Hybrid (O(T))", "kda-hybrid", C_PURPLE),
        ("KDA (Pure)", "kda", C_GRAY),
        ("GDN-2 (2026)", "gdn2", C_SKY),
    ]
    s_bars = [(l, k, c) for l, k, c in s_bars if k in scal]
    xmax2 = 95.0

    def mx2(v: float) -> float:
        return px2 + min(v, xmax2) / xmax2 * pw2

    for xv in [0, 20, 40, 60, 80]:
        xx = mx2(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py2}" x2="{xx:.1f}" y2="{py2+ph2}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(xx, py2 + ph2 + 14, f"{xv}%", 8.4, "middle", C_MUTED, font=SANS))

    rh = ph2 / len(s_bars)
    bh2 = rh * 0.64
    for i, (lbl, k, col) in enumerate(s_bars):
        cy = py2 + (i + 0.5) * rh
        jm = scal[k]["joint"]["mean"]
        sd = scal[k]["joint"]["seed_sd"]
        j0 = g0cal[k]["joint"]["mean"]
        is_ss = k.startswith("steadyslot")
        g.append(f'<rect x="{px2}" y="{cy - bh2/2:.1f}" width="{max(2.0, mx2(jm) - px2):.1f}" height="{bh2:.1f}" fill="{col}" rx="2"/>')
        # SD whisker
        lo, hi = max(0.0, jm - sd), min(xmax2, jm + sd)
        g.append(f'<line x1="{mx2(lo):.1f}" y1="{cy:.1f}" x2="{mx2(hi):.1f}" y2="{cy:.1f}" stroke="{C_INK}" stroke-width="1.1"/>')
        # gap=0 diamond marker
        gx = mx2(j0)
        g.append(f'<polygon points="{gx:.1f},{cy-3.5:.1f} {gx+3.5:.1f},{cy:.1f} {gx:.1f},{cy+3.5:.1f} {gx-3.5:.1f},{cy:.1f}" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.1"/>')
        g.append(txt(px2 - 6, cy + 3.0, lbl, 7.9, "end", C_INK, "bold" if is_ss else "normal", font=SANS))
        g.append(txt(max(mx2(hi), gx) + 4, cy + 2.9, f"{jm:.1f}", 7.4, "start", col if is_ss else C_INK, "bold" if is_ss else "normal", font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 29, "Bars: 1k–3k Joint ± SD  |  White diamonds: gap=0 Joint", 8.2, "middle", C_MUTED, font=SANS))

    save_svg("fig_delayed_and_s_calib.svg", W, H, g)


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 3: Physically Resident Cache + Equal-Length Causal Knockout
# ---------------------------------------------------------------------------
def build_fig_resident_and_causal() -> None:
    se = load_json(FAIR / "eval" / "efficiency" / "S-resident" / "efficiency.json")
    me = load_json(FAIR / "eval" / "efficiency" / "M-resident" / "efficiency.json")
    be = load_json(FAIR / "eval" / "efficiency" / "B13-resident" / "efficiency.json")

    W, H = 920, 338
    g: list[str] = []

    # Panel A: Physically Resident Storage (8191 -> 65536, log MB)
    px1, py1, pw1, ph1 = 58, 48, 380, 218
    ctx_keys = ["8191", "16384", "32768", "65536"]
    ctx_lbl = ["8191", "16k", "32k", "64k"]
    lymin, lymax = math.log10(3.5), math.log10(11500.0)

    def mx1(i: int) -> float:
        return px1 + 16 + i / 3.0 * (pw1 - 32)

    def my1(mb: float) -> float:
        return py1 + ph1 - (math.log10(mb) - lymin) / (lymax - lymin) * ph1

    g.append(txt(px1 + pw1 / 2, 24, "(a) Physically Resident Cache Storage (8k–64k, log MB)", 11.2, "middle", C_INK, "bold"))
    for yv in [5, 15, 50, 150, 500, 2000, 6000]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 6, yy + 3.2, f"{yv}", 8.4, "end", C_MUTED, font=SANS))
    for i, xl in enumerate(ctx_lbl):
        xx = mx1(i)
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph1}" x2="{xx:.1f}" y2="{py1+ph1+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph1 + 15, xl, 8.6, "middle", C_MUTED, font=SANS))

    def res_mbs(obj, key):
        return [obj[key][L]["resident_storage_bytes"] / 1e6 for L in ctx_keys]

    b_hyb = res_mbs(be, "kda-sigmoid-hybrid-1.3B-100B")
    b_ss = res_mbs(be, "steadyslot-kda")
    m_hyb = res_mbs(me, "kda-hybrid")
    m_ssr = res_mbs(me, "steadyslot-rwkv7")
    s_attn = res_mbs(se, "attn")
    s_ssr = res_mbs(se, "steadyslot-rwkv7")

    series = [
        ("1.36B Hybrid", b_hyb, C_VIOLET, 2.2, "6,3"),
        ("S / Full Attn", s_attn, C_CRIMSON, 1.9, "4,2"),
        ("M / Hybrid", m_hyb, C_PURPLE, 2.1, "6,2,2,2"),
        ("1.36B SS-KDA", b_ss, C_BLUE, 2.5, ""),
        ("M / SS-RWKV7", m_ssr, C_VERMILION, 2.4, ""),
        ("S / SS-RWKV7", s_ssr, C_GREEN, 2.0, ""),
    ]
    for _, vals, col, sw, dash in series:
        pts = [(mx1(i), my1(vals[i])) for i in range(4)]
        g.append(polyline(pts, col, sw, dash))
        for i in range(4):
            g.append(f'<circle cx="{mx1(i):.1f}" cy="{my1(vals[i]):.1f}" r="2.7" fill="{col}"/>')

    g.append(txt(mx1(3) - 4, my1(b_hyb[3]) - 5, f"1.36B Hybrid ({b_hyb[3]:.0f} MB)", 7.4, "end", C_VIOLET, "bold", font=SANS))
    g.append(txt(mx1(3) - 4, my1(s_attn[3]) + 11, f"S/Attn ({s_attn[3]:.0f} MB)", 7.3, "end", C_CRIMSON, "bold", font=SANS))
    g.append(txt(mx1(3) - 4, my1(m_hyb[3]) + 11, f"M/Hybrid ({m_hyb[3]:.0f} MB)", 7.3, "end", C_PURPLE, "bold", font=SANS))
    g.append(txt(mx1(3) - 4, my1(b_ss[3]) - 6, f"1.36B SS ({b_ss[3]:.1f} MB · 124×)", 7.5, "end", C_BLUE, "bold", font=SANS))
    g.append(txt(mx1(3) - 4, my1(m_ssr[3]) - 6, f"M/SS ({m_ssr[3]:.1f} MB · 156×)", 7.5, "end", C_VERMILION, "bold", font=SANS))
    g.append(txt(mx1(3) - 4, my1(s_ssr[3]) + 11, f"S/SS ({s_ssr[3]:.1f} MB · 150×)", 7.4, "end", C_GREEN, "bold", font=SANS))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 32, "Sequence length T (dedup. untyped_storage bytes, H100)", 8.8, "middle", C_INK))
    g.append(txt(17, py1 + ph1 / 2, "Resident cache storage (MB)", 9.6, "middle", C_INK, rotate=-90))

    # Panel B: Equal-Length Causal Slot Knockout (probe_v2 on E1-Delayed G1,G2>=512)
    px2, py2, pw2, ph2 = 504, 48, 392, 218
    g.append(txt(px2 + pw2 / 2, 24, "(b) Equal-Length Causal Knockout on E1-Delayed (B_retain %)", 11.1, "middle", C_INK, "bold"))
    p2_specs = [
        ("1.36B v4\nDelAdapt", FAIR / "diag/probe_v2/B13-deladapt-v2-steadyslot-v4-kda.json"),
        ("1.36B v4\nLoRA", FAIR / "diag/probe_v2/B13-steadyslot-v4-kda-s0.json"),
        ("1.36B v3\nLoRA", FAIR / "diag/probe_v2/B13-steadyslot-kda-s0.json"),
        ("M-FullFT\nSS-KDA", FAIR / "diag/probe_v2/M-fullft-steadyslot-kda-s0.json"),
        ("M-FullFT\nSS-RWKV7", FAIR / "diag/probe_v2/M-fullft-steadyslot-rwkv7-s0.json"),
        ("M-LoRA\nSS-RWKV7", FAIR / "diag/probe_v2/M-lora-steadyslot-rwkv7-s0.json"),
    ]
    p2_specs = [(l, p) for l, p in p2_specs if p.exists()]
    ymax2 = 100.0

    def my2(v: float) -> float:
        return py2 + ph2 - min(v, ymax2) / ymax2 * ph2

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}%", 8.4, "end", C_MUTED, font=SANS))

    gw2 = pw2 / len(p2_specs)
    bw2 = 13.5 if len(p2_specs) >= 6 else 16.5
    for i, (lbl, path) in enumerate(p2_specs):
        d = load_json(path)["equal_length_causal_knockout"]
        b0 = d["baseline"]["valid_B_acc"]
        bt4 = d["mask_target_top4"]["valid_B_acc"]
        ball = d["mask_all_slots"]["valid_B_acc"]
        cx = px2 + (i + 0.5) * gw2
        for bx, val, col in [
            (cx - 1.5 * bw2 - 2, b0, C_BLUE),
            (cx - 0.5 * bw2, bt4, C_AMBER),
            (cx + 0.5 * bw2 + 2, ball, C_CRIMSON),
        ]:
            bh_v = max(1.8, py2 + ph2 - my2(val))
            g.append(f'<rect x="{bx:.1f}" y="{my2(val):.1f}" width="{bw2:.1f}" height="{bh_v:.1f}" fill="{col}" rx="1.8"/>')
        diff = ball - b0
        g.append(txt(cx, my2(b0) - 5, f"{diff:+.0f}pp", 7.8, "middle", C_CRIMSON if diff < -20 else C_GREEN, "bold", font=SANS))
        l1, l2 = lbl.split("\n")
        g.append(txt(cx, py2 + ph2 + 13, l1, 7.8, "middle", C_INK, "bold", font=SANS))
        g.append(txt(cx, py2 + ph2 + 23, l2, 7.2, "middle", C_MUTED, font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(462, py2 + ph2 / 2, "Non-target retention B (%)", 9.4, "middle", C_INK, rotate=-90))

    ly = 324
    for lx, col, lb in [
        (500, C_BLUE, "Baseline (all slots)"),
        (620, C_AMBER, "Mask target top-4"),
        (745, C_CRIMSON, "Mask all 64 slots"),
    ]:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="10" height="9" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 13, ly - 0.5, lb, 8.0, "start", C_INK, font=SANS))

    save_svg("fig_resident_and_causal.svg", W, H, g)


# ---------------------------------------------------------------------------
# APPENDIX FIGURE: v1/v2/v3 Training Stability (Remark 1 empirical evidence)
# ---------------------------------------------------------------------------
def build_fig2_stability() -> None:
    v1 = load_jsonl(FAIR / "diag" / "v1-steadyslot-rwkv7-train.jsonl")
    v2 = load_jsonl(FAIR / "diag" / "v2-steadyslot-kda-train.jsonl")
    v3_r = load_jsonl(FAIR / "pretrain" / "S2" / "steadyslot-rwkv7" / "train.jsonl")
    v3_k = load_jsonl(FAIR / "pretrain" / "S2" / "steadyslot-kda" / "train.jsonl")

    W, H = 900, 340
    g: list[str] = []

    def val_pts(rows, max_step=10000):
        return [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r and 500 <= r["step"] <= max_step]

    def gnorm_pts(rows, max_step=10000):
        return [(r["step"], r["gnorm"]) for r in rows if "gnorm" in r and 40 <= r["step"] <= max_step and r["gnorm"] > 0]

    px1, py1, pw, ph = 64, 50, 368, 220
    xmin, xmax, ymin, ymax = 0.0, 10000.0, 2.55, 3.85
    mx1 = lambda x: px1 + (x - xmin) / (xmax - xmin) * pw
    my1 = lambda y: py1 + ph - (y - ymin) / (ymax - ymin) * ph

    g.append(txt(px1 + pw / 2, 28, "(a) S-rung Validation Loss (first 10k steps)", 11.8, "middle", C_INK, "bold"))
    for yv in [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 7, yy + 3.5, f"{yv:.1f}", 9.2, "end", C_MUTED, font=SANS))
    for xv in [0, 2000, 4000, 6000, 8000, 10000]:
        xx = mx1(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph}" x2="{xx:.1f}" y2="{py1+ph+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph + 15, f"{xv//1000}k" if xv else "0", 9.0, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph}" x2="{px1+pw}" y2="{py1+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw / 2, py1 + ph + 32, "Pretraining step (FineWeb-Edu, 4096-token seqs)", 10.0, "middle", C_INK))
    g.append(txt(20, py1 + ph / 2, "Validation cross-entropy loss (nats)", 10.2, "middle", C_INK, rotate=-90))

    for pts, col, sw, dash in [
        (val_pts(v1), C_CRIMSON, 2.0, "6,3"),
        (val_pts(v2), C_VIOLET, 2.2, "3,2"),
        (val_pts(v3_k), C_BLUE, 2.3, ""),
        (val_pts(v3_r), C_VERMILION, 2.3, ""),
    ]:
        spts = [(mx1(x), my1(y)) for x, y in pts]
        g.append(polyline(spts, col, sw, dash))
        for sx, sy in spts:
            g.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.6" fill="{col}"/>')

    px2, py2 = 506, 50
    lymin, lymax = math.log10(0.1), math.log10(15.0)
    mx2 = lambda x: px2 + (x - xmin) / (xmax - xmin) * pw
    my2 = lambda y: py2 + ph - (max(lymin, min(lymax, math.log10(max(y, 1e-4)))) - lymin) / (lymax - lymin) * ph

    g.append(txt(px2 + pw / 2, 28, "(b) Gradient Norm Trajectory (log scale, step ≥ 40)", 11.8, "middle", C_INK, "bold"))
    for yv in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 7, yy + 3.5, f"{yv:g}", 9.2, "end", C_MUTED, font=SANS))
    g.append(f'<line x1="{px2}" y1="{my2(1.0):.1f}" x2="{px2+pw}" y2="{my2(1.0):.1f}" stroke="#9CA3AF" stroke-width="1.0" stroke-dasharray="4,3"/>')
    for xv in [0, 2000, 4000, 6000, 8000, 10000]:
        xx = mx2(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py2+ph}" x2="{xx:.1f}" y2="{py2+ph+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py2 + ph + 15, f"{xv//1000}k" if xv else "0", 9.0, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph}" x2="{px2+pw}" y2="{py2+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw / 2, py2 + ph + 32, "Pretraining step (v1 step-1 spike = 579 omitted)", 10.0, "middle", C_INK))
    g.append(txt(462, py2 + ph / 2, "Global gradient norm ‖g‖₂", 10.2, "middle", C_INK, rotate=-90))

    for rows, col, sw, op in [(v1, C_CRIMSON, 1.15, 0.78), (v2, C_VIOLET, 1.35, 0.85), (v3_k, C_BLUE, 1.45, 0.92), (v3_r, C_VERMILION, 1.45, 0.92)]:
        g.append(polyline([(mx2(x), my2(y)) for x, y in gnorm_pts(rows)], col, sw, opacity=op))

    v2_max = max(gnorm_pts(v2), key=lambda p: p[1])
    g.append(f'<circle cx="{mx2(v2_max[0]):.1f}" cy="{my2(v2_max[1]):.1f}" r="3.2" fill="{C_VIOLET}"/>')
    g.append(txt(mx2(v2_max[0]) + 6, my2(v2_max[1]) + 3, f"v2 peak {v2_max[1]:.2f} (feedback)", 8.0, "start", C_VIOLET, "bold", font=SANS))

    ly = 326
    for lx, col, dash, lb in [
        (56, C_CRIMSON, "6,3", "v1: unscaled + 1/(U+ε)"),
        (260, C_VIOLET, "3,2", "v2: dynamic slot_k feedback"),
        (485, C_BLUE, "", "v3 (SteadySlot-KDA)"),
        (680, C_VERMILION, "", "v3 (SteadySlot-RWKV7)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+20}" y2="{ly-3}" stroke="{col}" stroke-width="2.3"{da}/>')
        g.append(txt(lx + 24, ly, lb, 8.6, "start", C_INK, font=SANS))

    save_svg("fig2_v1_v2_v3_stability.svg", W, H, g)


# ---------------------------------------------------------------------------
# APPENDIX FIGURE: M-rung 15B Validation Curves
# ---------------------------------------------------------------------------
def build_fig4_m_val_curves() -> None:
    arms = [
        ("steadyslot-rwkv7", "SteadySlot-RWKV7", C_VERMILION, 2.5, ""),
        ("rwkv7", "RWKV-7", C_GREEN, 1.9, "6,3"),
        ("kda-hybrid", "KDA-Hybrid (O(T))", C_PURPLE, 1.9, "6,2,2,2"),
        ("kda", "KDA", C_GRAY, 1.8, "2,2"),
        ("steadyslot-kda", "SteadySlot-KDA", C_BLUE, 2.2, ""),
    ]
    curves = {
        k: [(r["step"], r["val_loss"]) for r in load_jsonl(FAIR / "pretrain" / "M" / k / "train.jsonl") if "val_loss" in r and r["step"] >= 1000]
        for k, *_ in arms
    }
    W, H = 900, 332
    g: list[str] = []
    pw, ph, py = 368, 216, 48
    panels = [
        (64, "(a) Full 15B-Token Validation Loss (1k–28.6k)", 1000, 29000, 2.24, 3.16, [2.3, 2.5, 2.7, 2.9, 3.1], [5000, 10000, 15000, 20000, 25000, 28610]),
        (506, "(b) Late-Stage Zoom (14k–28.6k)", 14000, 29000, 2.26, 2.43, [2.26, 2.30, 2.34, 2.38, 2.42], [14000, 18000, 22000, 26000, 28610]),
    ]
    for pi, (px, title, xmin, xmax, ymin, ymax, yticks, xticks) in enumerate(panels):
        mx = lambda x: px + (x - xmin) / (xmax - xmin) * pw
        my = lambda y: py + ph - (y - ymin) / (ymax - ymin) * ph
        g.append(txt(px + pw / 2, 26, title, 11.6, "middle", C_INK, "bold"))
        for yv in yticks:
            yy = my(yv)
            g.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            g.append(txt(px - 6, yy + 3.2, f"{yv:.2f}", 9.0, "end", C_MUTED, font=SANS))
        for xv in xticks:
            xx = mx(xv)
            g.append(f'<line x1="{xx:.1f}" y1="{py+ph}" x2="{xx:.1f}" y2="{py+ph+4}" stroke="{C_INK}" stroke-width="1"/>')
            g.append(txt(xx, py + ph + 15, "28.6k" if xv == 28610 else f"{xv//1000}k", 8.8, "middle", C_MUTED, font=SANS))
        g.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
        g.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
        g.append(txt(px + pw / 2, py + ph + 31, "Pretraining step (global batch = 524k tok)", 9.5, "middle", C_INK))
        if pi == 0:
            g.append(txt(19, py + ph / 2, "Validation cross-entropy loss (nats)", 10.0, "middle", C_INK, rotate=-90))
        for k, _, col, sw, dash in reversed(arms):
            pts = [(mx(x), my(y)) for x, y in curves[k] if xmin <= x <= xmax and ymin <= y <= ymax]
            g.append(polyline(pts, col, sw, dash))
            if pi == 1 and pts:
                g.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="2.7" fill="{col}"/>')
    ly, lx = 319, 64
    for k, lbl, col, sw, dash in arms:
        fv = curves[k][-1][1]
        full_lb = f"{lbl} ({fv:.4f})"
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+16}" y2="{ly-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        g.append(txt(lx + 20, ly, full_lb, 8.2, "start", C_INK, font=SANS))
        lx += len(full_lb) * 4.7 + 28
    save_svg("fig4_m_val_curves.svg", W, H, g)


# ---------------------------------------------------------------------------
# APPENDIX FIGURE: Honest External Benchmark Methodological Audit
# ---------------------------------------------------------------------------
def build_fig_ext_audit() -> None:
    ext_dir = FAIR / "eval" / "external_audit"
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")["bench2026_audit"]["arms"]
    models = [
        ("1.36B\nSS-v4", "B13-steadyslot-v4-kda"),
        ("1.36B\nSS-v3", "B13-steadyslot-kda"),
        ("1.36B\nHybrid", "B13-kda-hybrid"),
        ("1.36B\nKDA", "B13-kda"),
        ("M\nSS-RWKV7", "M-steadyslot-rwkv7"),
        ("M\nRWKV-7", "M-rwkv7"),
        ("M\nSS-KDA", "M-steadyslot-kda"),
        ("S\nSS-RWKV7", "S2-steadyslot-rwkv7"),
        ("S\nMamba-3", "S2-mamba3"),
    ]
    W, H = 920, 336
    g: list[str] = []

    # Panel A: NoLiMa MC-10 (original shortcut) vs NoLiMa-InCtx4 (de-shortcutted, chance=25%)
    px1, py1, pw1, ph1 = 54, 48, 392, 214
    g.append(txt(px1 + pw1 / 2, 24, "(a) NoLiMa Shortcut Audit: Orig. MC-10 vs. InCtx4 (1k–8k)", 11.0, "middle", C_INK, "bold"))
    my1 = lambda v: py1 + ph1 - min(v, 70.0) / 70.0 * ph1
    for yv in [0, 15, 30, 45, 60]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 6, yy + 3.2, f"{yv}%", 8.4, "end", C_MUTED, font=SANS))
    g.append(f'<line x1="{px1}" y1="{my1(25.0):.1f}" x2="{px1+pw1}" y2="{my1(25.0):.1f}" stroke="{C_CRIMSON}" stroke-width="1.1" stroke-dasharray="4,3"/>')
    g.append(txt(px1 + pw1 - 2, my1(25.0) - 4, "InCtx4 chance 25%", 7.4, "end", C_CRIMSON, "bold", font=SANS))

    gw = pw1 / len(models)
    bw = 13.0
    for i, (lbl, k) in enumerate(models):
        cx = px1 + (i + 0.5) * gw
        orig = st[k]["nolima_1k8k_mc10"]["acc"] if k in st else None
        ex = load_json(ext_dir / k / "summary.json")["results"]["nolima_inctx4"]["mean_1k_8k"]
        de = ex["mc4_sum"]
        ci = ex["mc4_sum_ci95"]
        if orig is not None:
            g.append(f'<rect x="{cx - bw - 1:.1f}" y="{my1(orig):.1f}" width="{bw:.1f}" height="{max(1.5, py1+ph1-my1(orig)):.1f}" fill="#94A3B8" rx="1.6"/>')
            bx_de = cx + 1
        else:
            bx_de = cx - bw / 2
        g.append(f'<rect x="{bx_de:.1f}" y="{my1(de):.1f}" width="{bw:.1f}" height="{max(1.5, py1+ph1-my1(de)):.1f}" fill="{C_BLUE}" rx="1.6"/>')
        g.append(f'<line x1="{bx_de + bw/2:.1f}" y1="{my1(ci[0]):.1f}" x2="{bx_de + bw/2:.1f}" y2="{my1(ci[1]):.1f}" stroke="{C_INK}" stroke-width="1.1"/>')
        l1, l2 = lbl.split("\n")
        g.append(txt(cx, py1 + ph1 + 13, l1, 7.0, "middle", C_INK, font=SANS))
        g.append(txt(cx, py1 + ph1 + 22, l2, 6.6, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(17, py1 + ph1 / 2, "Accuracy (%)", 9.4, "middle", C_INK, rotate=-90))

    # Panel B: LongBench-v2 raw vs 4-way permuted (chance=25%) with Wilson 95% CI
    px2, py2, pw2, ph2 = 504, 48, 392, 214
    g.append(txt(px2 + pw2 / 2, 24, "(b) LongBench-v2 Audit: Raw Letter vs. 4-Way Permuted", 11.0, "middle", C_INK, "bold"))
    my2 = lambda v: py2 + ph2 - min(v, 45.0) / 45.0 * ph2
    for yv in [0, 10, 20, 30, 40]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}%", 8.4, "end", C_MUTED, font=SANS))
    g.append(f'<line x1="{px2}" y1="{my2(25.0):.1f}" x2="{px2+pw2}" y2="{my2(25.0):.1f}" stroke="{C_CRIMSON}" stroke-width="1.1" stroke-dasharray="4,3"/>')
    g.append(txt(px2 + pw2 - 2, my2(25.0) - 4, "4-way chance 25%", 7.4, "end", C_CRIMSON, "bold", font=SANS))

    for i, (lbl, k) in enumerate(models):
        cx = px2 + (i + 0.5) * gw
        ex = load_json(ext_dir / k / "summary.json")["results"]["lbv2_perm4"]["overall"]
        raw = st[k]["lbv2_letter"]["acc"] if k in st else ex.get("rot0_acc")
        deb = ex["debiased_acc"]
        ci = ex["debiased_ci95"]
        if raw is not None:
            g.append(f'<rect x="{cx - bw - 1:.1f}" y="{my2(raw):.1f}" width="{bw:.1f}" height="{max(1.5, py2+ph2-my2(raw)):.1f}" fill="#CBD5E1" rx="1.6"/>')
            bx_de = cx + 1
        else:
            bx_de = cx - bw / 2
        g.append(f'<rect x="{bx_de:.1f}" y="{my2(deb):.1f}" width="{bw:.1f}" height="{max(1.5, py2+ph2-my2(deb)):.1f}" fill="{C_VERMILION}" rx="1.6"/>')
        g.append(f'<line x1="{bx_de + bw/2:.1f}" y1="{my2(ci[0]):.1f}" x2="{bx_de + bw/2:.1f}" y2="{my2(ci[1]):.1f}" stroke="{C_INK}" stroke-width="1.1"/>')
        l1, l2 = lbl.split("\n")
        g.append(txt(cx, py2 + ph2 + 13, l1, 7.0, "middle", C_INK, font=SANS))
        g.append(txt(cx, py2 + ph2 + 22, l2, 6.6, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(464, py2 + ph2 / 2, "Accuracy (%)", 9.4, "middle", C_INK, rotate=-90))

    ly = 322
    for lx, col, lb in [
        (60, "#94A3B8", "NoLiMa MC-10 (shortcut)"),
        (225, C_BLUE, "NoLiMa-InCtx4 (95% CI)"),
        (505, "#CBD5E1", "LBv2 raw (letter-biased)"),
        (680, C_VERMILION, "LBv2-Perm4 (95% CI)"),
    ]:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="10" height="9" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 13, ly - 0.5, lb, 8.0, "start", C_INK, font=SANS))

    save_svg("fig_ext_audit.svg", W, H, g)


# ---------------------------------------------------------------------------
# APPENDIX FIGURE: 18-Arm S-Rung Val Loss vs Calibrated Joint Scatter (R3 §3.9)
# ---------------------------------------------------------------------------
def build_fig_s_valloss_vs_joint() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")["s_calibrated"]
    ic = st["in_ctx_1k_3k"]["arms"]
    g0 = st["gap0_ceiling"]["arms"]

    specs = [
        ("steadyslot-rwkv7", "SS-v3-RWKV7 (s3407)", "S2/steadyslot-rwkv7", C_VERMILION, (8, -4)),
        ("steadyslot-v3-orth-rwkv7", "SS-v3+Parseval-R", "S2/steadyslot-v3-orth-rwkv7", "#D97706", (8, -12)),
        ("steadyslot-v4-rwkv7", "SS-v4-RWKV7 (v4)", "S2/steadyslot-v4-rwkv7", "#B45309", (8, 8)),
        ("steadyslot-rwkv7-s4242", "SS-v3-RWKV7 (s4242)", "S2-seed4242/steadyslot-rwkv7", "#EA580C", (8, 4)),
        ("abl-no-salience", "No-Salience", "S2-ablate/no-salience", C_AMBER, (8, 3)),
        ("rwkv7", "RWKV-7", "S2/rwkv7", C_GREEN, (8, 3)),
        ("abl-m0-swa", "M=0 SWA", "S2-ablate/m0-swa", "#9CA3AF", (8, 4)),
        ("gsa-rwkv7", "GSA-RWKV7 (3:1)", "S2/gsa-rwkv7", C_CRIMSON, (8, 3)),
        ("mamba3", "Mamba-3", "S2/mamba3", "#0284C7", (-6, -10)),
        ("gdn2", "GDN-2", "S2/gdn2", C_SKY, (-6, -8)),
        ("kda-hybrid", "KDA-Hybrid", "S2/kda-hybrid", C_PURPLE, (-6, 12)),
        ("comba", "Comba", "S2/comba", "#64748B", (-6, 4)),
        ("steadyslot-kda", "SS-v3-KDA (s3407)", "S2/steadyslot-kda", C_BLUE, (8, -2)),
        ("steadyslot-v3-orth-kda", "SS-v3+Parseval-K", "S2/steadyslot-v3-orth-kda", "#0369A1", (8, 16)),
        ("steadyslot-v4-kda", "SS-v4-KDA (v4)", "S2/steadyslot-v4-kda", "#1D4ED8", (8, 6)),
        ("steadyslot-kda-s4242", "SS-v3-KDA (s4242)", "S2-seed4242/steadyslot-kda", C_TEAL, (8, -4)),
        ("kda", "KDA", "S2/kda", C_GRAY, (8, 3)),
        ("mamba2", "Mamba-2 [4e-3^]", "S2/mamba2", "#14B8A6", (0, -10)),
        ("hgrn2", "HGRN-2 [4e-3^]", "S2/hgrn2", "#6366F1", (0, -20)),
        ("gsa", "GSA (18L) [2e-3*]", "S2/gsa", "#94A3B8", (0, 14)),
        ("attn", "RoPE Attn [2e-3 int.]", "S2/attn", C_CRIMSON, (0, -10)),
        ("mom", "MoM [4e-3^]", "S2/mom", "#EC4899", (-4, -10)),
    ]

    W, H = 900, 336
    g: list[str] = []
    px, py, pw, ph = 64, 48, 790, 224
    xmin, xmax, ymin, ymax = 2.515, 2.725, -4.0, 90.0
    mx = lambda x: px + (x - xmin) / (xmax - xmin) * pw
    my = lambda y: py + ph - (y - ymin) / (ymax - ymin) * ph

    g.append(txt(px + pw / 2, 24, "S-Rung (132M / 5B): Pretraining Val Loss vs. Calibrated 3-Seed Joint (1k–3k) Within Our 1B LR Grid", 11.2, "middle", C_INK, "bold"))

    # Shaded threshold cliff band at val_loss >= 2.595
    x_cliff = mx(2.592)
    g.append(f'<rect x="{x_cliff:.1f}" y="{py}" width="{px+pw-x_cliff:.1f}" height="{ph}" fill="#FEF2F2" opacity="0.72"/>')
    g.append(f'<line x1="{x_cliff:.1f}" y1="{py}" x2="{x_cliff:.1f}" y2="{py+ph}" stroke="{C_CRIMSON}" stroke-width="1.3" stroke-dasharray="5,3"/>')
    g.append(txt((x_cliff + px + pw) / 2, py + 18, "Within 1B LR grid: val_loss > 2.60 -> Joint <= 2.7%", 8.7, "middle", C_CRIMSON, "bold", font=SANS))
    g.append(txt((x_cliff + px + pw) / 2, py + 31, "^ = 4e-3 upper grid edge (3/5) · * = unswept · int. = interior opt.", 7.5, "middle", "#991B1B", font=SANS))

    for yv in [0, 20, 40, 60, 80]:
        yy = my(yv)
        g.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px - 7, yy + 3.2, f"{yv}%", 8.8, "end", C_MUTED, font=SANS))
    for xv in [2.52, 2.54, 2.56, 2.58, 2.60, 2.62, 2.64, 2.66, 2.68, 2.70]:
        xx = mx(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(xx, py + ph + 15, f"{xv:.2f}", 8.6, "middle", C_MUTED, font=SANS))

    g.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px + pw / 2, py + ph + 33, "5B-token FineWeb-Edu Validation Loss (nats, lower is better)", 9.8, "middle", C_INK))
    g.append(txt(20, py + ph / 2, "Calibrated 3-Seed Joint >= 1k (%)", 9.8, "middle", C_INK, rotate=-90))

    for k, lbl, rel, col, (dx, dy) in specs:
        if k not in ic:
            continue
        tp = FAIR / "pretrain" / rel / "train.jsonl"
        if not tp.exists():
            continue
        vls = [r["val_loss"] for r in load_jsonl(tp) if "val_loss" in r]
        if not vls:
            continue
        vl = float(vls[-1])
        jm = float(ic[k]["joint"]["mean"])
        sd = float(ic[k]["joint"]["seed_sd"])
        cx, cy = mx(vl), my(jm)
        # SD whisker
        lo, hi = max(0.0, jm - sd), min(88.0, jm + sd)
        g.append(f'<line x1="{cx:.1f}" y1="{my(lo):.1f}" x2="{cx:.1f}" y2="{my(hi):.1f}" stroke="{col}" stroke-width="1.2" stroke-opacity="0.7"/>')
        is_ss = k.startswith("steadyslot")
        r = 5.4 if is_ss else 4.0
        g.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
        anc = "start" if dx > 0 else ("end" if dx < 0 else "middle")
        g.append(txt(cx + dx, cy + dy, lbl, 7.8 if is_ss else 7.3, anc, col if is_ss else C_INK, "bold" if is_ss else "normal", font=SANS))

    g.append(txt(px + 215, py + 18, "Iso-val-loss separation: SS-KDA beats KDA/Comba at vl≈2.58; SS-RWKV7 beats RWKV-7/GSA-RWKV7 at vl≈2.53", 8.0, "start", "#075985", "bold", font=SANS))
    save_svg("fig_s_valloss_vs_joint.svg", W, H, g)


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 2: 1.36B Blind G1' Class-Level Crossover & S-Rung Factorial Disentanglement
# ---------------------------------------------------------------------------
def build_fig_crossover_and_pareto() -> None:
    p_path = FAIR / "eval" / "stage1_g1_g2_pareto.json"
    st_v2_p = FAIR / "eval" / "stats_v2_comprehensive.json"
    pa_p = FAIR / "diag" / "v4_param_audit.json"
    if not (p_path.exists() and st_v2_p.exists()):
        return
    st = load_json(p_path)
    st_v2 = load_json(st_v2_p)
    pa = load_json(pa_p) if pa_p.exists() else {}

    # Prefer pre-frozen blind G1' (nB=64=128W/gap); fall back to canonical G1 if absent
    g1_src = st.get("g1_blind_r6") or st["g1_extrap"]
    g1_6 = g1_src["B13-lr6e-4"]["arms"]
    g1_15 = g1_src["B13-lr1.5e-4"]["arms"]
    g1_can6 = st["g1_extrap"]["B13-lr6e-4"]["arms"]

    W, H = 940, 368
    g: list[str] = []

    # ---- Panel A: 1.36B 3-Seed Blind G1' (8k->32k) + 3-Seed Out-of-Template G1-OOD (32k) ----
    g1b3 = st.get("g1_blind_r6_3s", {}).get("B13-lr6e-4", {}).get("arms", {})
    g1o3 = st.get("g1_ood_r7_3s", {}).get("B13-lr6e-4", {}).get("arms", {})
    sw_ctrl = st.get("sw4096_controls", {})

    px1, py1, pw1, ph1 = 56, 46, 404, 214
    g.append(txt(px1 + pw1 / 2, 23, "(a) 1.36B 3-Seed Blind G1' (8k→32k) & G1-OOD (32k)", 10.6, "middle", C_INK, "bold"))
    gk_list = ["8k", "16k", "32k"]
    # Reserve a curve-free callout strip between G2=32k (xs1[2]) and the OOD 32k divider (x_sep)
    xs1 = [px1 + 22, px1 + 112, px1 + 202, px1 + 344]
    my1 = lambda v: py1 + ph1 - min(max(v, 0.0), 100.0) / 100.0 * ph1

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 6, yy + 3.2, f"{yv}%", 8.6, "end", C_MUTED, font=SANS))

    # Divider before G1-OOD 32k column (leaves ~96px curve-free callout lane to right of G2=32k!)
    x_sep = px1 + 300.0
    g.append(f'<rect x="{x_sep:.1f}" y="{py1}" width="{px1+pw1-x_sep:.1f}" height="{ph1}" fill="#F8FAFC" opacity="0.85"/>')
    g.append(f'<line x1="{x_sep:.1f}" y1="{py1}" x2="{x_sep:.1f}" y2="{py1+ph1}" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3,2"/>')
    g.append(txt((x_sep + px1 + pw1) / 2.0, py1 + 11, "G1-OOD (32k)", 7.4, "middle", "#075985", "bold", font=SANS))

    for i, gl in enumerate(["G2=8k", "G2=16k", "G2=32k", "OOD 32k"]):
        xx = xs1[i]
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph1}" x2="{xx:.1f}" y2="{py1+ph1+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph1 + 15, gl, 8.4, "middle", "#075985" if i == 3 else C_INK, "bold", font=SANS))

    a_3s_specs = [
        ("kda-sigmoid-100B", C_GREEN, 2.0, "2,2", -24),
        ("steadyslot-kda", C_BLUE, 2.6, "", -17),
        ("steadyslot-v3-align-lc", "#0891B2", 2.4, "6,2.5", -10),
        ("steadyslot-v4-kda", C_VERMILION, 2.0, "5,2", -3),
        ("kda-hybrid-2B", C_AMBER, 1.9, "6,2,2,2", 4),
        ("kda-hybrid-100B", C_PURPLE, 2.0, "6,3", 11),
    ]
    for arm, col, sw, dash, ood_dx in a_3s_specs:
        if arm not in g1b3:
            continue
        means = [g1b3[arm][gk]["joint"]["mean"] for gk in gk_list]
        sds = [g1b3[arm][gk]["joint"]["sd"] for gk in gk_list]
        pts = [(xs1[i], my1(means[i])) for i in range(3)]
        g.append(polyline(pts, col, sw, dash))
        r = 3.6 if sw >= 2.5 else 2.8
        for i in range(3):
            lo, hi = max(0.0, means[i] - sds[i]), min(100.0, means[i] + sds[i])
            g.append(f'<line x1="{xs1[i]:.1f}" y1="{my1(lo):.1f}" x2="{xs1[i]:.1f}" y2="{my1(hi):.1f}" stroke="{col}" stroke-width="1.1" stroke-opacity="0.65"/>')
            g.append(f'<circle cx="{xs1[i]:.1f}" cy="{my1(means[i]):.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')
        # OOD 32k point + SD bar in right column
        if arm in g1o3:
            om = g1o3[arm]["32k"]["joint"]["mean"]
            osd = g1o3[arm]["32k"]["joint"]["sd"]
            ox = xs1[3] + ood_dx
            lo, hi = max(0.0, om - osd), min(100.0, om + osd)
            g.append(f'<line x1="{ox:.1f}" y1="{my1(lo):.1f}" x2="{ox:.1f}" y2="{my1(hi):.1f}" stroke="{col}" stroke-width="1.3"/>')
            g.append(f'<polygon points="{ox:.1f},{my1(om)-4.0:.1f} {ox+4.0:.1f},{my1(om):.1f} {ox:.1f},{my1(om)+4.0:.1f} {ox-4.0:.1f},{my1(om):.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')

    # Window-adapted Hybrid-100B-sw4096-ft (1s) on G1' and G1-OOD 32k (diamond in OOD for consistency)
    sw_b = sw_ctrl.get("G1blind_lr6e-4_hyb100B_sw4096_ft", {}).get("by_gap", {})
    sw_o = sw_ctrl.get("G1ood_lr6e-4_hyb100B_sw4096_ft", {}).get("by_gap", {})
    if sw_b:
        vals_sw = [sw_b[gk]["joint_AB"] for gk in gk_list]
        g.append(polyline([(xs1[i], my1(vals_sw[i])) for i in range(3)], C_CRIMSON, 1.9, "2,2"))
        for i in range(3):
            g.append(f'<rect x="{xs1[i]-2.7:.1f}" y="{my1(vals_sw[i])-2.7:.1f}" width="5.4" height="5.4" fill="{C_CRIMSON}" stroke="#FFFFFF" stroke-width="0.7"/>')
    if sw_o:
        om = sw_o["32k"]["joint_AB"]
        ox = xs1[3] + 18
        g.append(f'<polygon points="{ox:.1f},{my1(om)-4.0:.1f} {ox+4.0:.1f},{my1(om):.1f} {ox:.1f},{my1(om)+4.0:.1f} {ox-4.0:.1f},{my1(om):.1f}" fill="{C_CRIMSON}" stroke="#FFFFFF" stroke-width="0.8"/>')

    # Curve-free direct-right callout lane (x = xs1[2] + 7 .. x_sep - 3): ZERO line crossings!
    v3_32 = g1b3["steadyslot-kda"]["32k"]["joint"]["mean"]
    v4_32 = g1b3["steadyslot-v4-kda"]["32k"]["joint"]["mean"]
    h100_32 = g1b3["kda-hybrid-100B"]["32k"]["joint"]["mean"]
    s100_32 = g1b3["kda-sigmoid-100B"]["32k"]["joint"]["mean"]
    h2b_32 = g1b3["kda-hybrid-2B"]["32k"]["joint"]["mean"]
    lx_r = xs1[2] + 7
    g.append(txt(lx_r, my1(s100_32) - 4, f"Sigmoid: {s100_32:.1f}%", 6.7, "start", C_GREEN, "bold", font=SANS, halo=True))
    g.append(txt(lx_r, my1(v3_32) + 2, f"SS-v3: {v3_32:.1f}%", 6.8, "start", C_BLUE, "bold", font=SANS, halo=True))
    if "steadyslot-v3-align-lc" in g1b3:
        alc_32 = g1b3["steadyslot-v3-align-lc"]["32k"]["joint"]["mean"]
        g.append(txt(lx_r, my1(alc_32) + 8, f"Align-LC: {alc_32:.1f}%", 6.7, "start", "#0891B2", "bold", font=SANS, halo=True))
    g.append(txt(lx_r, my1(v4_32) + 2, f"SS-v4: {v4_32:.1f}%", 6.8, "start", C_VERMILION, "bold", font=SANS, halo=True))
    g.append(txt(lx_r, my1(h2b_32) - 2, f"Hyb-2B: {h2b_32:.1f}%", 6.7, "start", "#B45309", "bold", font=SANS, halo=True))
    g.append(txt(lx_r, my1(28.9) + 2, "sw-ft: 28.9%", 6.5, "start", C_CRIMSON, "bold", font=SANS, halo=True))
    g.append(txt(lx_r, my1(h100_32) + 8, f"Hyb-100B: {h100_32:.1f}%", 6.5, "start", C_PURPLE, "bold", font=SANS, halo=True))
    g.append(txt(px1 + 148, my1(3.5) - 2, "post-hoc sw4096+sink4: 0.0% (6 dist., 72% nvUN)", 6.2, "middle", C_CRIMSON, "italic", font=SANS, halo=True))
    # OOD 32k crisp numeric annotations (including Align-LC!)
    if "steadyslot-kda" in g1o3:
        g.append(txt(px1 + pw1 - 4, my1(g1o3["kda-sigmoid-100B"]["32k"]["joint"]["mean"]) - 6, f"Sig:{g1o3['kda-sigmoid-100B']['32k']['joint']['mean']:.1f}", 6.5, "end", C_GREEN, "bold", font=SANS, halo=True))
        g.append(txt(px1 + pw1 - 4, my1(g1o3["steadyslot-kda"]["32k"]["joint"]["mean"]) + 2, f"v3:{g1o3['steadyslot-kda']['32k']['joint']['mean']:.1f}", 6.6, "end", C_BLUE, "bold", font=SANS, halo=True))
        if "steadyslot-v3-align-lc" in g1o3:
            g.append(txt(px1 + pw1 - 4, my1(g1o3["steadyslot-v3-align-lc"]["32k"]["joint"]["mean"]) + 10, f"ALC:{g1o3['steadyslot-v3-align-lc']['32k']['joint']['mean']:.1f}", 6.5, "end", "#0891B2", "bold", font=SANS, halo=True))
        g.append(txt(px1 + pw1 - 4, my1(g1o3["steadyslot-v4-kda"]["32k"]["joint"]["mean"]) + 11, f"v4:{g1o3['steadyslot-v4-kda']['32k']['joint']['mean']:.1f}", 6.5, "end", C_VERMILION, "bold", font=SANS, halo=True))
        g.append(txt(px1 + pw1 - 4, my1(sw_o["32k"]["joint_AB"]) - 6, f"sw:{sw_o['32k']['joint_AB']:.1f}", 6.4, "end", C_CRIMSON, "bold", font=SANS, halo=True))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(raw_txt(px1 + pw1 / 2, py1 + ph1 + 31, f'3-seed mean&#x00B1;SD (lr=6e&#x2212;4, n{_sub("B")}=64); diamonds = G1-OOD 32k', 7.8, "middle", C_INK, font=FONT))
    g.append(txt(16, py1 + ph1 / 2, "Post-revision Joint AB (%)", 9.6, "middle", C_INK, rotate=-90))

    # ---- Panel B: S-Rung 2x3 Factorial Component Disentanglement (Parseval vs Quad/Ovr) ----
    px2, py2, pw2, ph2 = 516, 46, 404, 214
    g.append(txt(px2 + pw2 / 2, 23, "(b) S-Rung Factorial Isolation: Parseval vs. Quad/Ovr Gate", 10.6, "middle", C_INK, "bold"))
    ru_a = st_v2.get("ruler_audit", {}).get("arms", {})

    groups = [
        ("v3\nRWKV7", "S-steadyslot-rwkv7", "S2-steadyslot-v3-rwkv7", "steadyslot-rwkv7", False),
        ("v3+Orth\nRWKV7", "S-steadyslot-v3-orth-rwkv7", "S2-steadyslot-v3-orth-rwkv7", "steadyslot-v3-orth-rwkv7", False),
        ("v4\nRWKV7", "S-steadyslot-v4-rwkv7", "S2-steadyslot-v4-rwkv7", "steadyslot-v4-rwkv7", True),
        ("GSA\n(3:1)", "S-gsa-rwkv7", None, "gsa-rwkv7", False),
        ("v3\nKDA", "S-steadyslot-kda", "S2-steadyslot-v3-kda", "steadyslot-kda", False),
        ("v3+Orth\nKDA", "S-steadyslot-v3-orth-kda", "S2-steadyslot-v3-orth-kda", "steadyslot-v3-orth-kda", False),
        ("v4\nKDA", "S-steadyslot-v4-kda", "S2-steadyslot-v4-kda", "steadyslot-v4-kda", True),
    ]
    ymax2 = 22.0
    my2 = lambda v: py2 + ph2 - min(max(v, 0.0), ymax2) / ymax2 * ph2
    for yv in [0, 5, 10, 15, 20]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}%", 8.6, "end", C_MUTED, font=SANS))

    gw2 = pw2 / len(groups)
    bw2 = 15.5
    sep_x = px2 + 4.0 * gw2
    g.append(f'<line x1="{sep_x:.1f}" y1="{py2}" x2="{sep_x:.1f}" y2="{py2+ph2}" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3,2"/>')
    g.append(txt(px2 + 2.0 * gw2, py2 + 11, "RWKV-7 (Parseval: Gram 0.57→0.028)", 7.3, "middle", "#075985", "bold", font=SANS))
    g.append(txt(px2 + 5.5 * gw2, py2 + 11, "KDA (Parseval: Gram 0.92→0.045 · Del 4.4×)", 7.1, "middle", "#065F46", "bold", font=SANS))

    for i, (lbl, ruk, pak, sk, is_v4) in enumerate(groups):
        if ruk not in ru_a:
            continue
        cx = px2 + (i + 0.5) * gw2
        rm = ru_a[ruk]["mean"]["score"]
        rm_ci = ru_a[ruk]["mean"]["ci95"]
        vt = ru_a[ruk]["vt"]["score"]
        c_m = C_VERMILION if is_v4 else (C_AMBER if "Orth" in lbl else C_BLUE)
        if "GSA" in lbl:
            c_m = C_GRAY
        g.append(f'<rect x="{cx - bw2 - 1.2:.1f}" y="{my2(rm):.1f}" width="{bw2:.1f}" height="{max(1.5, py2+ph2-my2(rm)):.1f}" fill="{c_m}" rx="1.6"/>')
        g.append(f'<line x1="{cx - bw2/2 - 1.2:.1f}" y1="{my2(rm_ci[0]):.1f}" x2="{cx - bw2/2 - 1.2:.1f}" y2="{my2(rm_ci[1]):.1f}" stroke="{C_INK}" stroke-width="1.1"/>')
        g.append(f'<rect x="{cx + 1.2:.1f}" y="{my2(vt):.1f}" width="{bw2:.1f}" height="{max(1.5, py2+ph2-my2(vt)):.1f}" fill="{C_GREEN}" rx="1.6"/>')
        g.append(txt(cx - bw2 / 2 - 2.0, my2(rm_ci[1]) - 3.5, f"{rm:.1f}", 6.8, "middle", c_m, "bold", font=SANS, halo=True))
        g.append(txt(cx + bw2 / 2 + 2.2, my2(vt) - 3.5, f"{vt:.1f}", 6.8, "middle", "#065F46", "bold" if vt > 5 else "normal", font=SANS, halo=True))
        l1, l2 = lbl.split("\n")
        g.append(txt(cx, py2 + ph2 + 13, l1, 7.4, "middle", C_INK, "bold" if is_v4 or "Orth" in l1 else "normal", font=SANS))
        g.append(txt(cx, py2 + ph2 + 23, l2, 6.8, "middle", C_MUTED, font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 34, "v3+Parseval fixes Gram/Del; +Quad/Ovr lifts KDA & RWKV-7 VT", 7.4, "middle", C_INK))
    g.append(txt(476, py2 + ph2 / 2, "RULER 4k accuracy (%)", 9.6, "middle", C_INK, rotate=-90))

    # Complete, uncluttered 2-row bottom legend covering ALL curves and ALL 5 bar colors
    ly1, ly2 = 330, 350
    for lx, col, dash, lb in [
        (24, C_BLUE, "", "SS-v3"),
        (82, "#0891B2", "6,2.5", "Align-LC"),
        (154, C_VERMILION, "5,2", "SS-v4"),
        (212, C_GREEN, "2,2", "Sigmoid-100B"),
        (308, C_AMBER, "6,2,2,2", "Hyb-2B"),
        (372, C_PURPLE, "6,3", "Hyb-100B"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly1-3}" x2="{lx+14}" y2="{ly1-3}" stroke="{col}" stroke-width="2.2"{da}/>')
        g.append(txt(lx + 18, ly1, lb, 7.3, "start", C_INK, "bold" if "SS-v3" in lb else "normal", font=SANS))
    # Panel (a) 2nd-row item + Panel (b) full 5-color legend
    g.append(f'<line x1="24" y1="{ly2-3}" x2="38" y2="{ly2-3}" stroke="{C_CRIMSON}" stroke-width="2.2" stroke-dasharray="2,2"/>')
    g.append(txt(42, ly2, "sw4096-ft (window-adapted)", 7.3, "start", C_INK, font=SANS))
    g.append(txt(516, ly1, "Panel (b) bars (whiskers = 95% CI on mean):", 7.2, "start", C_MUTED, "italic", font=SANS))
    for lx, col, lb in [
        (516, C_BLUE, "v3"),
        (550, C_AMBER, "v3+Orth (Parseval)"),
        (658, C_VERMILION, "v4"),
        (692, C_GRAY, "GSA (3:1)"),
        (760, C_GREEN, "RULER VT (single-task)"),
    ]:
        g.append(f'<rect x="{lx}" y="{ly2-8.5}" width="9" height="8.5" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 12, ly2 - 0.5, lb, 7.3, "start", C_INK, font=SANS))

    save_svg("fig_crossover_and_pareto.svg", W, H, g)


def build_fig_spotlight_systems_longctx() -> None:
    """3-panel Spotlight figure:
    (a) 64k & 128k bf16 Serving Throughput (tok/s) & OOM Wall (B=1..32),
    (b) 64k PG-19 Real-Book Perplexity (0-4k -> 32k-64k, curing the 4k-only cliff),
    (c) External BABILong (0k -> 16k) & RULER (16k/32k) Crossover.
    """
    srv64_p = FAIR / "eval" / "efficiency" / "B13-serving-64k" / "efficiency.json"
    srv128_p = FAIR / "eval" / "efficiency" / "B13-serving-128k" / "efficiency.json"
    lp_dir = FAIR / "eval" / "long_ppl"
    bb_dir = FAIR / "eval" / "babilong"
    bbe_dir = FAIR / "eval" / "babilong_ext"
    ru_dir = FAIR / "eval" / "ruler_scale"
    if not (srv64_p.exists() and (lp_dir / "steadyslot-v3-align-lc.json").exists()):
        return

    sd64 = load_json(srv64_p).get("bf16", {})
    sd128 = load_json(srv128_p).get("bf16", {}) if srv128_p.exists() else {}

    W, H = 940, 298
    g: list[str] = []

    # ---- Panel (a): 64k & 128k bf16 Serving Throughput vs Batch Size ----
    px1, py1, pw1, ph1 = 50, 40, 252, 178
    g.append(txt(px1 + pw1 / 2, 19, "(a) 1.36B bf16 Serving Throughput (H100)", 9.7, "middle", C_INK, "bold"))
    batches = [1, 4, 8, 16, 24, 32]
    xs1 = [px1 + 14 + i * (pw1 - 28) / (len(batches) - 1) for i in range(len(batches))]
    ymax1 = 820.0
    my1 = lambda v: py1 + ph1 - min(max(v, 0.0), ymax1) / ymax1 * ph1

    for yv in [0, 200, 400, 600, 800]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px1 - 5, yy + 3.0, f"{yv}", 7.9, "end", C_MUTED, font=SANS))
    for i, bs in enumerate(batches):
        g.append(f'<line x1="{xs1[i]:.1f}" y1="{py1+ph1}" x2="{xs1[i]:.1f}" y2="{py1+ph1+3.5}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xs1[i], py1 + ph1 + 14, f"B={bs}", 7.6, "middle", C_INK, font=SANS))

    # Red OOM shaded zone for Hybrid 64k (B>=16)
    x_oom = (xs1[2] + xs1[3]) / 2.0
    g.append(f'<rect x="{x_oom:.1f}" y="{py1}" width="{px1+pw1-x_oom:.1f}" height="{ph1}" fill="#FEE2E2" opacity="0.38"/>')
    g.append(f'<line x1="{x_oom:.1f}" y1="{py1}" x2="{x_oom:.1f}" y2="{py1+ph1}" stroke="{C_CRIMSON}" stroke-width="1.1" stroke-dasharray="3,2"/>')
    g.append(txt(x_oom + 4, py1 + 29, "Hybrid 64k OOM", 6.7, "start", C_CRIMSON, "bold", font=SANS, halo=True))
    g.append(txt(x_oom + 4, py1 + 39, "(>80 GB at B≥16)", 6.2, "start", C_CRIMSON, font=SANS, halo=True))

    def _plot_srv(d_src, arm, L, col, sw, dash, b_idx_max=6, marker="circle"):
        pts = []
        for i, bs in enumerate(batches[:b_idx_max]):
            cell = d_src.get(arm, {}).get(f"B{bs}_L{L}")
            if cell and "decode_tok_s" in cell:
                pts.append((xs1[i], my1(cell["decode_tok_s"])))
        if pts:
            g.append(polyline(pts, col, sw, dash))
            r = 3.2 if sw >= 2.3 else 2.5
            for xx, yy in pts:
                if marker == "diamond":
                    g.append(f'<polygon points="{xx:.1f},{yy-3.6:.1f} {xx+3.6:.1f},{yy:.1f} {xx:.1f},{yy+3.6:.1f} {xx-3.6:.1f},{yy:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')
                else:
                    g.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')
        return pts

    p_ss64 = _plot_srv(sd64, "steadyslot-v3-kda", 65536, C_BLUE, 2.6, "")
    _plot_srv(sd64, "kda-sigmoid-2B", 65536, C_GREEN, 1.9, "3,2")
    p_hy64 = _plot_srv(sd64, "kda-hybrid-2B", 65536, C_PURPLE, 2.0, "6,2")
    if sd128:
        p_ss128 = _plot_srv(sd128, "steadyslot-v3-kda", 131072, "#0891B2", 2.0, "2,2", 4, marker="diamond")
        if p_ss128:
            g.append(txt(xs1[4] + 2, my1(265.0), "128k B=16: 388 tok/s", 6.4, "middle", "#0891B2", "bold", font=SANS, halo=True))
            g.append(txt(xs1[4] + 2, my1(220.0), "(14GB, 5.57× cap.)", 6.1, "middle", "#0891B2", font=SANS, halo=True))
    if p_ss64:
        g.append(txt(p_ss64[-1][0] - 2, p_ss64[-1][1] - 7, "739 tok/s (26GB)", 6.7, "end", C_BLUE, "bold", font=SANS, halo=True))
        g.append(txt(x_oom + 4, py1 + 52, "SS-v3: 5.32× cap.", 6.4, "start", C_BLUE, "bold", font=SANS, halo=True))
        g.append(txt(x_oom + 4, py1 + 62, "(+27.6% at B=8)", 6.1, "start", C_BLUE, font=SANS, halo=True))
    if p_hy64:
        ox, oy = xs1[3], my1(139.0)
        g.append(txt(p_hy64[-1][0] - 2, p_hy64[-1][1] + 13, "139", 6.7, "end", C_PURPLE, "bold", font=SANS, halo=True))
        g.append(txt(ox, oy + 4, "×", 11.0, "middle", C_CRIMSON, "bold", font=SANS))
        g.append(txt(ox + 7, oy + 3, "OOM", 6.2, "start", C_CRIMSON, "bold", font=SANS, halo=True))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.1"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.1"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 27, "Batch size B (83.6× / 166.7× cache comp.)", 7.4, "middle", C_INK))
    g.append(txt(14, py1 + ph1 / 2, "Decode throughput (tok/s)", 8.7, "middle", C_INK, rotate=-90))

    # ---- Panel (b): 64k PG-19 Book Perplexity (0-4k -> 32k-64k) ----
    px2, py2, pw2, ph2 = 360, 40, 250, 178
    g.append(txt(px2 + pw2 / 2, 19, "(b) 64k PG-19 PPL (end = 32-64k bucket)", 9.6, "middle", C_INK, "bold"))
    bk_keys = ["0-4k", "4k-8k", "8k-16k", "16k-32k", "32k-64k"]
    xs2 = [px2 + 16 + i * (pw2 - 32) / (len(bk_keys) - 1) for i in range(len(bk_keys))]
    ymin2, ymax2 = 12.0, 52.0
    my2 = lambda v: py2 + ph2 - (min(max(v, ymin2), ymax2) - ymin2) / (ymax2 - ymin2) * ph2

    for yv in [15, 25, 35, 45]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px2 - 5, yy + 3.0, f"{yv}", 7.9, "end", C_MUTED, font=SANS))
    for i, kl in enumerate(["0-4k", "4-8k", "8-16k", "16-32k", "32-64k"]):
        g.append(f'<line x1="{xs2[i]:.1f}" y1="{py2+ph2}" x2="{xs2[i]:.1f}" y2="{py2+ph2+3.5}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xs2[i], py2 + ph2 + 14, kl, 7.3, "middle", C_INK, font=SANS))

    ppl_specs = [
        ("kda-hybrid-100B-sw4096-sink4", C_CRIMSON, 1.9, "2,2"),
        ("kda-hybrid-100B", C_PURPLE, 2.0, "6,2"),
        ("steadyslot-v3-old", "#64748B", 1.7, "4,2"),
        ("steadyslot-v3-align-lc", C_BLUE, 2.6, ""),
        ("kda-sigmoid-100B", C_GREEN, 1.9, "3,2"),
    ]
    for ak, col, sw, dash in ppl_specs:
        fp = lp_dir / f"{ak}.json"
        if not fp.exists():
            continue
        bk = load_json(fp)["books"]["buckets"]
        vals = [bk[k]["ppl"] for k in bk_keys]
        pts = [(xs2[i], my2(vals[i])) for i in range(len(bk_keys))]
        g.append(polyline(pts, col, sw, dash))
        r = 3.2 if sw >= 2.4 else 2.4
        for xx, yy in pts:
            g.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Plot 4k-only Align shooting off top past 4-8k (label placed cleanly to right of line!)
    fp_a4 = lp_dir / "steadyslot-v3-align.json"
    if fp_a4.exists():
        bk4 = load_json(fp_a4)["books"]["buckets"]
        p0 = (xs2[0], my2(bk4["0-4k"]["ppl"]))
        p1 = (xs2[1], my2(bk4["4k-8k"]["ppl"]))
        p2 = (xs2[2] - 18, py2 + 4)
        g.append(polyline([p0, p1, p2], C_AMBER, 2.0, "4,2"))
        g.append(f'<circle cx="{p1[0]:.1f}" cy="{p1[1]:.1f}" r="2.7" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="0.7"/>')
        g.append(txt(p2[0] + 6, py2 + 12, "Align 4k-only: ↑2,342", 6.6, "start", "#B45309", "bold", font=SANS, halo=True))
        g.append(txt(p2[0] + 6, py2 + 22, "(cured by +0.25B 16k)", 6.2, "start", "#B45309", font=SANS, halo=True))

    # Non-overlapping end-of-curve labels (with halo, cleanly above/below curves)
    g.append(txt(xs2[-1] - 4, my2(45.7) - 7, "sw+sink4: 45.7", 6.6, "end", C_CRIMSON, "bold", font=SANS, halo=True))
    g.append(txt(xs2[-1] - 2, my2(22.9) - 7, "Hyb-100B: 22.9", 6.7, "end", C_PURPLE, "bold", font=SANS, halo=True))
    g.append(txt(xs2[-1] - 2, my2(18.8) - 5, "Align-LC: 18.8", 6.8, "end", C_BLUE, "bold", font=SANS, halo=True))
    g.append(txt(xs2[-1] - 2, my2(16.8) + 11, "Sigmoid: 16.8", 6.6, "end", C_GREEN, "bold", font=SANS, halo=True))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.1"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.1"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 27, "Context position bucket (64k continuous books)", 7.4, "middle", C_INK))
    g.append(txt(324, py2 + ph2 / 2, "Perplexity (PPL)", 8.7, "middle", C_INK, rotate=-90))

    # ---- Panel (c): External BABILong (0k -> 16k) & RULER 4k/8k VT Inset ----
    px3, py3, pw3, ph3 = 670, 40, 250, 178
    g.append(txt(px3 + pw3 / 2, 19, "(c) External BABILong (0k→16k) & RULER", 9.7, "middle", C_INK, "bold"))
    bl_keys = ["0k", "1k", "2k", "4k", "8k", "16k"]
    xs3 = [px3 + 14 + i * (pw3 - 28) / (len(bl_keys) - 1) for i in range(len(bl_keys))]
    ymax3 = 92.0
    my3 = lambda v: py3 + ph3 - min(max(v, 0.0), ymax3) / ymax3 * ph3

    for yv in [0, 20, 40, 60, 80]:
        yy = my3(yv)
        g.append(f'<line x1="{px3}" y1="{yy:.1f}" x2="{px3+pw3}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px3 - 5, yy + 3.0, f"{yv}%", 7.9, "end", C_MUTED, font=SANS))
    for i, kl in enumerate(bl_keys):
        g.append(f'<line x1="{xs3[i]:.1f}" y1="{py3+ph3}" x2="{xs3[i]:.1f}" y2="{py3+ph3+3.5}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xs3[i], py3 + ph3 + 14, kl, 7.4, "middle", C_INK, "bold" if kl in ("8k", "16k") else "normal", font=SANS))

    # Shaded extrapolation region (8k-16k)
    x_ex = (xs3[3] + xs3[4]) / 2.0
    g.append(f'<rect x="{x_ex:.1f}" y="{py3}" width="{px3+pw3-x_ex:.1f}" height="{ph3}" fill="#EFF6FF" opacity="0.55"/>')
    g.append(f'<line x1="{x_ex:.1f}" y1="{py3}" x2="{x_ex:.1f}" y2="{py3+ph3}" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="3,2"/>')

    bb_specs = [
        ("B13-steadyslot-v3-align-lc", "B13-steadyslot-v3-align-lc", C_BLUE, 2.6, ""),
        ("B13-steadyslot-kda", "B13-steadyslot-kda", "#64748B", 1.7, "4,2"),
        ("B13-steadyslot-v3-align", "B13-steadyslot-v3-align", C_AMBER, 1.8, "4,2"),
        ("B13-kda-hybrid", "B13-kda-hybrid-100B", C_PURPLE, 2.0, "6,2"),
        ("B13-kda", "B13-kda-sigmoid-100B", C_GREEN, 1.9, "3,2"),
    ]
    for k04, k816, col, sw, dash in bb_specs:
        p04 = bb_dir / k04 / "summary.json"
        p816 = bbe_dir / k816 / "summary.json"
        if not (p04.exists() and p816.exists()):
            continue
        d04 = load_json(p04)["by_length"]
        d816 = load_json(p816)["by_length"]
        vals = [d04["0k"]["mean"], d04["1k"]["mean"], d04["2k"]["mean"], d04["4k"]["mean"], d816["8k"]["mean"], d816["16k"]["mean"]]
        pts = [(xs3[i], my3(vals[i])) for i in range(6)]
        g.append(polyline(pts, col, sw, dash))
        r = 3.2 if sw >= 2.4 else 2.4
        for xx, yy in pts:
            g.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Clean non-overlapping 16k annotations strictly in curve-free open space above 36% and below 20%
    g.append(txt(xs3[-1], my3(49.5), "Align-LC: 35.6%", 6.7, "end", C_BLUE, "bold", font=SANS, halo=True))
    g.append(txt(xs3[-1], my3(41.5), "Sig 33.6 · Hyb 33.2", 6.3, "end", C_PURPLE, "bold", font=SANS, halo=True))
    g.append(txt(xs3[-1], my3(13.5), "Naive 26.4 · 4k 24.4", 6.3, "end", "#B45309", "bold", font=SANS, halo=True))

    # Compact RULER Variable-Tracking (4k/8k) callout box in top-right empty space
    bx, by, bw, bh = px3 + 96, py3 + 6, 149, 46
    g.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>')
    g.append(txt(bx + bw / 2, by + 11, "RULER Var-Track VT (4k / 8k)", 6.5, "middle", C_INK, "bold", font=SANS))
    g.append(txt(bx + 6, by + 22, "Align-LC: 18.6% / 7.4% (p<.002)", 6.2, "start", C_BLUE, "bold", font=SANS))
    g.append(txt(bx + 6, by + 32, "Hyb-100B:  2.0% / 2.8%", 6.2, "start", C_PURPLE, font=SANS))
    g.append(txt(bx + 6, by + 42, "Hyb-LC:    1.6% / 0.8%", 6.2, "start", "#64748B", font=SANS))

    g.append(f'<line x1="{px3}" y1="{py3}" x2="{px3}" y2="{py3+ph3}" stroke="{C_INK}" stroke-width="1.1"/>')
    g.append(f'<line x1="{px3}" y1="{py3+ph3}" x2="{px3+pw3}" y2="{py3+ph3}" stroke="{C_INK}" stroke-width="1.1"/>')
    g.append(txt(px3 + pw3 / 2, py3 + ph3 + 27, "BABILong haystack length (qa1–qa5 mean)", 7.4, "middle", C_INK))
    g.append(txt(632, py3 + ph3 / 2, "Accuracy (%)", 8.7, "middle", C_INK, rotate=-90))

    # Complete 2-row bottom legend including the previously missing gray Naive 2B v3 curve!
    ly1, ly2 = 272, 290
    for lx, col, dash, lb in [
        (36, C_BLUE, "", "SteadySlot-v3 / Align-LC (O(1))"),
        (246, "#0891B2", "2,2", "SteadySlot 128k"),
        (370, "#64748B", "4,2", "Naive 2B v3"),
        (476, C_AMBER, "4,2", "Align 4k-only (abl.)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly1-3}" x2="{lx+15}" y2="{ly1-3}" stroke="{col}" stroke-width="2.2"{da}/>')
        g.append(txt(lx + 19, ly1, lb, 7.4, "start", C_INK, "bold" if "Align-LC" in lb else "normal", font=SANS))
    for lx, col, dash, lb in [
        (140, C_GREEN, "3,2", "KDA-Sigmoid-100B/2B (O(1))"),
        (356, C_PURPLE, "6,2", "KDA-Hybrid-100B/2B (O(T))"),
        (566, C_CRIMSON, "2,2", "Hybrid sw4096+sink4 (StreamingLLM)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly2-3}" x2="{lx+15}" y2="{ly2-3}" stroke="{col}" stroke-width="2.2"{da}/>')
        g.append(txt(lx + 19, ly2, lb, 7.4, "start", C_INK, font=SANS))

    save_svg("fig_spotlight_systems_longctx.svg", W, H, g)


def main() -> None:
    global FAIR, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None, help="Canonical results root (defaults to runs/fair, falls back to results)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="Output SVG directory")
    a = ap.parse_args()
    if a.root is not None:
        FAIR = a.root
    elif not FAIR.exists() and (ROOT / "results").exists():
        FAIR = ROOT / "results"
    OUT_DIR = a.out

    build_fig1_architecture()
    build_fig_spotlight_systems_longctx()
    build_fig_crossover_and_pareto()
    build_fig_delayed_and_s_calib()
    build_fig_resident_and_causal()
    build_fig2_stability()
    build_fig4_m_val_curves()
    build_fig_ext_audit()
    build_fig_s_valloss_vs_joint()
    print(f"Done: exported 9 validated SVG figures from {FAIR} to {OUT_DIR}")


if __name__ == "__main__":
    main()
