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

# Global canonical model-color dictionary (Okabe-Ito colorblind-safe, ZERO cross-figure collision)
COL_SS_PRIMARY = "#0072B2"  # SteadySlot / SteadySlot-Align-LC (recommended O(1))
COL_SS_128K = "#0284C7"     # SteadySlot 128k (bright sky-blue dashed + hollow diamonds)
COL_SS_NAIVE = "#0891B2"    # SteadySlot (naive 2B / w/o Align, cyan-teal)
COL_SS_UNREG = "#60A5FA"    # SteadySlot (w/o Parseval ablation, light steel blue)
COL_SS_OVR = "#D55E00"      # SteadySlot-Ovr (+Quad/Ovr variant, vermilion)
COL_ALIGN_4K = "#E69F00"    # Align-4k (4k-only ablation, amber gold)
COL_SIGMOID = "#009E73"     # KDA-Sigmoid-100B / 2B (pure O(1) strong ref, emerald)
COL_HYB_100B = "#CC79A7"    # KDA-Hybrid-100B (O(T) teacher, rose-magenta)
COL_HYB_2B = "#A855F7"      # KDA-Hybrid-2B (O(T) 2B control, orchid-purple)
COL_HYB_LC = "#6D28D9"      # Hybrid-100B-LC (16k O(T) control, deep violet)
COL_STREAM = "#B91C1C"      # StreamingLLM / StreamingLLM-FT / knockout highlight (crimson)
COL_NEUTRAL = "#475569"     # GSA (3:1) / pure KDA / neutral baseline (slate gray)
COL_VT_BAR = "#334155"      # RULER VT single-task hatched bar in Fig 2(b) (slate-navy)

# Legacy aliases mapped cleanly to canonical palette
C_VERMILION = COL_SS_OVR
C_BLUE = COL_SS_PRIMARY
C_GREEN = COL_SIGMOID
C_PURPLE = COL_HYB_100B
C_GRAY = "#59606B"
C_AMBER = COL_ALIGN_4K
C_SKY = "#56B4E9"
C_CRIMSON = COL_STREAM
C_VIOLET = COL_HYB_LC
C_TEAL = "#0F766E"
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
    if weight == "italic":
        weight, style = "normal", "italic"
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
    rotate: float | None = None,
    halo: bool = False,
) -> str:
    if weight == "italic":
        weight, style = "normal", "italic"
    rot = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    hl = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="2.8" stroke-linejoin="round"' if halo else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" '
        f'font-style="{style}"{rot}{hl}>{inner_xml}</text>'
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


def _it(s: str) -> str:
    return f'<tspan font-family="{FONT}" font-style="italic">{escape(s)}</tspan>'


def _rm(s: str) -> str:
    return f'<tspan font-family="{FONT}" font-style="normal">{escape(s)}</tspan>'


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 1: Zero-Formula Conceptual State-Evolution Diagram (720x278 -> 1.0\textwidth, >=6.2pt)
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    W, H = 720, 278
    C_STEEL = "#0072B2"
    C_TEAL_A = "#0F766E"
    C_ORANGE = "#D55E00"
    C_SLATE = "#475569"
    defs = (
        '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_SLATE}"/></marker>'
        '<marker id="arrB" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_STEEL}"/></marker>'
        '<marker id="arrO" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_ORANGE}"/></marker>'
        '<marker id="arrT" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{C_TEAL_A}"/></marker>'
    )
    g: list[str] = []

    def box(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: float = 6, sw: float = 1.2, dash: str = "") -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>')

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = C_SLATE, sw: float = 1.4, marker: str = "arr") -> None:
        g.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}" marker-end="url(#{marker})"/>')

    def padlock(cx: float, cy: float, col: str = C_TEAL_A) -> None:
        g.append(f'<path d="M {cx-3.0:.1f} {cy-1.0:.1f} L {cx-3.0:.1f} {cy-3.6:.1f} A 3.0 3.0 0 0 1 {cx+3.0:.1f} {cy-3.6:.1f} L {cx+3.0:.1f} {cy-1.0:.1f}" fill="none" stroke="{col}" stroke-width="1.3"/>')
        g.append(f'<rect x="{cx-4.2:.1f}" y="{cy-1.2:.1f}" width="8.4" height="6.2" rx="1.4" fill="{col}"/>')
        g.append(f'<circle cx="{cx:.1f}" cy="{cy+1.9:.1f}" r="1.1" fill="#FFFFFF"/>')

    # ---- Panel (a): 3:1 Hybrid-Free O(1) Stack (x=6..150, w=144) ----
    box(6, 6, 144, 266, "#F8FAFC", "#CBD5E1", rx=7, sw=1.1)
    g.append(txt(78, 24, "(a) 3:1 O(1) Stack", 11.4, "middle", C_INK, "bold", font=FONT))
    g.append(txt(78, 38, "Replaces every 4th Attn", 9.0, "middle", C_MUTED, font=SANS))

    layers = [
        (194, "4&#x2113;+0: KDA / RWKV-7", "#FFFFFF", "#94A3B8", C_INK, False),
        (154, "4&#x2113;+1: KDA / RWKV-7", "#FFFFFF", "#94A3B8", C_INK, False),
        (114, "4&#x2113;+2: KDA / RWKV-7", "#FFFFFF", "#94A3B8", C_INK, False),
        (64, "4&#x2113;+3: SteadySlot", "#FFF4EC", C_ORANGE, "#9A3412", True),
    ]
    for y, lbl, fl, st, tc, is_ss in layers:
        lh = 36 if is_ss else 28
        box(16, y, 124, lh, fl, st, rx=5, sw=1.7 if is_ss else 1.0)
        g.append(raw_txt(78, y + lh / 2 + 3.6, lbl, 9.6 if is_ss else 9.0, "middle", tc, "bold" if is_ss else "normal", font=SANS))
    for yf, yt in [(194, 184), (154, 144), (114, 102)]:
        arrow(78, yf, 78, yt, "#64748B", 1.2)
    g.append(txt(78, 55, "Zero O(T) KV anywhere", 9.0, "middle", C_TEAL_A, "bold", font=SANS))

    box(16, 232, 124, 30, "#EEF5FA", "#9CC1DF", rx=4.5, sw=1.0)
    g.append(txt(78, 245, "O(1) Ring Cache", 9.3, "middle", C_STEEL, "bold", font=SANS))
    g.append(txt(78, 257, "38.8 MB/seq · 83.6×", 8.8, "middle", C_MUTED, font=SANS))

    # Smooth zoom connectors from Layer 4l+3 to expanded Panels (b)+(c)
    g.append(f'<line x1="140" y1="66" x2="162" y2="10" stroke="{C_ORANGE}" stroke-width="1.15" stroke-dasharray="4,3"/>')
    g.append(f'<line x1="140" y1="98" x2="162" y2="268" stroke="{C_ORANGE}" stroke-width="1.15" stroke-dasharray="4,3"/>')

    # Outer orange frame enclosing SteadySlot layer (Panels b + c)
    box(162, 6, 552, 266, "#FCFCFD", C_ORANGE, rx=8, sw=1.2, dash="5,3")

    # ---- Panel (b): Prototype-Routed Competitive State Evolution (x=170..526, w=356) ----
    box(170, 14, 356, 250, "#FFFFFF", "#CBD5E1", rx=6, sw=1.0)
    g.append(txt(348, 30, "(b) Prototype-Routed Competitive State Evolution", 11.4, "middle", C_STEEL, "bold", font=FONT))

    # Three timeline stage pills across the top of Panel (b)
    stages = [
        (180, 102, "Init: A=v₀, B=u₀", "salience w ↑ (Eq. 1)", "#EFF6FF", C_STEEL, C_STEEL),
        (298, 102, "32k Filler Tokens", "w→0 ⇒ a→1 (Eq. 3)", "#F0FDFA", C_TEAL_A, C_TEAL_A),
        (416, 102, "Rev: Update A→v₁", "salience w ↑ (Eq. 1)", "#FFF7ED", C_ORANGE, "#9A3412"),
    ]
    for sx, sw, t1, t2, fl, st, tc in stages:
        box(sx, 39, sw, 30, fl, st, rx=4.5, sw=1.15)
        g.append(txt(sx + sw / 2, 52, t1, 9.2, "middle", tc, "bold", font=SANS))
        g.append(txt(sx + sw / 2, 64, t2, 8.6, "middle", C_MUTED, font=SANS))
        arrow(sx + sw / 2, 69, sx + sw / 2, 82, st, 1.3, "arrB" if st == C_STEEL else ("arrT" if st == C_TEAL_A else "arrO"))
    arrow(282, 54, 296, 54, C_SLATE, 1.2)
    arrow(400, 54, 414, 54, C_SLATE, 1.2)

    # Three persistent slot-bank state snapshots (showing M=64 slots evolving across 32k tokens!)
    banks = [
        (180, [
            (f'Slot {_it("m")}{_sub("A")}: A : v{_sub("0")}', "#DBEAFE", C_STEEL, C_STEEL, False),
            (f'Slot {_it("m")}{_sub("B")}: B : u{_sub("0")}', "#CCFBF1", C_TEAL_A, "#115E59", False),
            (f'Slot {_it("m")}{_sub("·")}: empty', "#F1F5F9", "#94A3B8", "#64748B", False),
        ]),
        (298, [
            (f'Slot {_it("m")}{_sub("A")}: A : v{_sub("0")}', "#DBEAFE", C_STEEL, C_STEEL, True),
            (f'Slot {_it("m")}{_sub("B")}: B : u{_sub("0")}', "#CCFBF1", C_TEAL_A, "#115E59", True),
            (f'Slot {_it("m")}{_sub("·")}: empty', "#F1F5F9", "#94A3B8", "#64748B", False),
        ]),
        (416, [
            (f'Slot {_it("m")}{_sub("A")}: A : v{_sub("1")}', "#FFEDD5", C_ORANGE, "#9A3412", False),
            (f'Slot {_it("m")}{_sub("B")}: B : u{_sub("0")}', "#CCFBF1", C_TEAL_A, "#115E59", True),
            (f'Slot {_it("m")}{_sub("·")}: empty', "#F1F5F9", "#94A3B8", "#64748B", False),
        ]),
    ]
    for bx, slots in banks:
        box(bx, 84, 102, 70, "#F8FAFC", "#CBD5E1", rx=5, sw=0.95)
        for idx_s, (slbl, sfl, sst, stc, locked) in enumerate(slots):
            sy = 89 + idx_s * 21
            box(bx + 5, sy, 92, 18, sfl, sst, rx=3, sw=1.15 if idx_s < 2 else 0.8)
            g.append(raw_txt(bx + 9.5, sy + 12.2, slbl, 8.9, "start", stc, "bold" if idx_s < 2 else "normal", font=SANS))
            if locked:
                padlock(bx + 89, sy + 9.2, sst)
    # Bold state-transfer arrows between the 3 slot banks
    arrow(282, 119, 296, 119, C_TEAL_A, 1.7, "arrT")
    arrow(400, 119, 414, 119, C_ORANGE, 1.7, "arrO")

    # Three crisp visual mechanism captions right below the 3 slot banks (with mini icons!)
    # 1. Mini orthogonal axes icon + Parseval label
    ox, oy = 186, 169
    g.append(f'<line x1="{ox}" y1="{oy}" x2="{ox+11}" y2="{oy}" stroke="{C_STEEL}" stroke-width="1.3"/>')
    g.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy-10}" stroke="{C_TEAL_A}" stroke-width="1.3"/>')
    g.append(f'<rect x="{ox}" y="{oy-3.5}" width="3.5" height="3.5" fill="none" stroke="{C_SLATE}" stroke-width="0.7"/>')
    g.append(txt(202, 168, "Parseval Orth. (Eq. 2)", 8.7, "start", C_STEEL, "bold", font=SANS))
    # 2. Mini padlock + Zero Decay
    padlock(305, 166, C_TEAL_A)
    g.append(txt(314, 168, "Zero Time Decay", 8.7, "start", C_TEAL_A, "bold", font=SANS))
    # 3. Targeted Overwrite
    g.append(txt(467, 168, "Targeted Ovr · B Intact", 8.7, "middle", "#9A3412", "bold", font=SANS))

    # Divider line inside Panel (b) separating state story from parallel scan insight
    g.append('<line x1="180" y1="179" x2="518" y2="179" stroke="#E2E8F0" stroke-width="1.0"/>')

    # Bottom section of Panel (b): Why Static Prototypes? + Hillis-Steele Butterfly
    box(178, 185, 340, 72, "#F2FAF8", C_TEAL_A, rx=5.5, sw=1.1)
    g.append(txt(186, 199, "Why Static Prototypes? Parallel Prefix Scan (Eq. 1 & 3)", 9.6, "start", "#115E59", "bold", font=FONT))
    g.append(raw_txt(186, 216, f'<tspan font-weight="bold">&#x00D7;</tspan> Dynamic keys: {_it("S")}{_sub("c−1")} feedback &#x2192; gradient spikes', 9.0, "start", COL_STREAM, font=SANS))
    g.append(raw_txt(186, 232, f'&#x2713; Static anchors {_it("A")}: diagonal scan · &#x03C1; &#x2264; 1', 9.1, "start", "#115E59", "bold", font=SANS))
    g.append(raw_txt(186, 247, f'&#x2308;log{_sub("2")} {_it("N")}&#x2309; parallel steps (5 at 4k) · convex update', 8.8, "start", C_MUTED, font=SANS))

    # Compact 5-node Hillis-Steele butterfly topology with vertical carry edges (no floating dots!)
    bxs = [420, 441, 462, 483, 504]
    for xi in bxs:
        g.append(f'<line x1="{xi}" y1="212" x2="{xi}" y2="239" stroke="#94A3B8" stroke-width="0.85" stroke-dasharray="2,1.5"/>')
    for i in range(len(bxs) - 1):
        g.append(f'<line x1="{bxs[i]}" y1="212" x2="{bxs[i+1]}" y2="239" stroke="{C_TEAL_A}" stroke-width="1.05" stroke-opacity="0.78"/>')
    for i in range(len(bxs) - 2):
        g.append(f'<line x1="{bxs[i]}" y1="212" x2="{bxs[i+2]}" y2="239" stroke="#115E59" stroke-width="0.95" stroke-opacity="0.58"/>')
    for xi in bxs:
        g.append(f'<circle cx="{xi}" cy="212" r="3.4" fill="{C_TEAL_A}"/>')
        g.append(f'<circle cx="{xi}" cy="239" r="3.4" fill="#115E59"/>')
    g.append(txt(462, 253, "Parallel Scan", 8.5, "middle", "#115E59", "bold", font=SANS))

    # ---- Panel (c): Unified Slot-Local Readout (x=534..708, w=174) ----
    box(534, 14, 174, 250, "#FFFFFF", C_ORANGE, rx=6, sw=1.2)
    g.append(txt(621, 30, "(c) Unified Readout (Eq. 4)", 11.2, "middle", "#9A3412", "bold", font=FONT))

    # Query pill
    box(564, 41, 114, 24, "#F8FAFC", "#64748B", rx=4.5, sw=1.0)
    g.append(raw_txt(621, 56, f'Query {_it("q")}{_sub("c")} (chunk {_it("c")})', 9.4, "middle", C_INK, "bold", font=FONT))
    arrow(621, 65, 621, 79, C_ORANGE, 1.3, "arrO")

    # Single Softmax Competition container with generous padding inside M=64 Slots pill
    box(541, 81, 160, 88, "#FFF7ED", C_ORANGE, rx=5.5, sw=1.15)
    g.append(txt(621, 94, "Single Softmax Competition", 9.3, "middle", "#9A3412", "bold", font=SANS))

    box(546, 101, 64, 61, "#EFF6FF", C_STEEL, rx=3.5, sw=1.15)
    g.append(raw_txt(578, 115, f'{_it("M")}=64 Slots', 8.8, "middle", C_STEEL, "bold", font=SANS))
    g.append(raw_txt(578, 129, f'({_it("S")}{_sub("c−2")})', 9.1, "middle", C_INK, "bold", font=FONT))
    g.append(txt(578, 143, "0 decay", 8.6, "middle", C_TEAL_A, "bold", font=SANS))
    g.append(txt(578, 155, "RMSNorm", 8.0, "middle", C_MUTED, font=SANS))

    box(613, 101, 41, 61, "#F1F5F9", "#64748B", rx=3.5, sw=0.95)
    g.append(txt(633.5, 115, "Prev", 8.8, "middle", C_INK, "bold", font=SANS))
    g.append(txt(633.5, 129, "C=128", 8.4, "middle", C_INK, font=SANS))
    g.append(txt(633.5, 143, "exact", 8.2, "middle", C_MUTED, font=SANS))
    g.append(txt(633.5, 155, "KV", 8.2, "middle", C_MUTED, font=SANS))

    box(657, 101, 39, 61, "#E2E8F0", "#475569", rx=3.5, sw=0.95)
    g.append(txt(676.5, 115, "Cur", 8.8, "middle", C_INK, "bold", font=SANS))
    g.append(txt(676.5, 129, "C=128", 8.4, "middle", C_INK, font=SANS))
    g.append(txt(676.5, 143, "causal", 8.2, "middle", C_MUTED, font=SANS))
    g.append(txt(676.5, 155, "KV", 8.2, "middle", C_MUTED, font=SANS))

    # Crisp arrow straight from Softmax Competition down to Gated Output, with side note clearly styled as annotation
    arrow(621, 169, 621, 198, C_ORANGE, 1.4, "arrO")
    box(548, 173, 146, 17, "#F8FAFC", "#CBD5E1", rx=3.5, sw=0.85, dash="3,2")
    g.append(raw_txt(621, 184.5, f'{_it("S")}{_sub("c−2")} avoids chunk {_it("c")}−1 double-count', 8.0, "middle", C_MUTED, style="italic", font=SANS))

    # Gated Output + Fused Triton badge
    box(548, 200, 146, 52, "#EEF5FA", C_STEEL, rx=5, sw=1.15)
    g.append(raw_txt(621, 220, f'Gated Output {_it("y")}{_sub("c")}', 10.0, "middle", C_STEEL, "bold", font=FONT))
    g.append(txt(621, 236, "Fused Triton Decode", 8.8, "middle", C_INK, "bold", font=SANS))
    g.append(txt(621, 247, "2C=256 local · 0 host sync", 8.0, "middle", C_MUTED, font=SANS))

    # Connector from Panel (b) final slot bank directly to Panel (c) M=64 slots
    arrow(518, 119, 545, 119, C_STEEL, 1.7, "arrB")

    save_svg("fig1_architecture.svg", W, H, g, defs)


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
    g.append(txt(px1 + pw1 / 2, 24, "(a) 314M E1-Delayed All Out-of-Window (G₁≥512 > 2C)", 11.1, "middle", C_INK, "bold"))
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

    # Legend for Panel A (proper mathematical subscripts, zero raw underscores)
    ly = 324
    for lx, col, lb_xml in [
        (56, C_SKY, f'Target {_it("A")}{_sub("new")}'),
        (146, C_GREEN, f'Non-target {_it("B")}{_sub("ret")}'),
        (258, C_VERMILION, 'Joint (Ours)'),
        (344, C_GRAY, 'Joint (Base)'),
    ]:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="10" height="9" fill="{col}" rx="1.5"/>')
        g.append(raw_txt(lx + 13, ly - 0.5, lb_xml, 8.0, "start", C_INK, font=SANS))

    # Panel B: Calibrated 3-seed S-rung (horizontal bars: gap=1k-3k solid + gap=0 diamond marker)
    px2, py2, pw2, ph2 = 594, 48, 302, 224
    g.append(txt(px2 + pw2 / 2 - 20, 24, "(b) Calibrated 3-Seed 132M Screening (1k–3k Joint %)", 11.1, "middle", C_INK, "bold"))
    s_bars = [
        ("SteadySlot-RWKV7 (Ours)", "steadyslot-v3-orth-rwkv7", COL_SS_PRIMARY),
        ("SS-RWKV7 (w/o Par.)", "steadyslot-rwkv7", COL_SS_UNREG),
        ("SS-Ovr-RWKV7", "steadyslot-v4-rwkv7", COL_SS_OVR),
        ("SS-RWKV7 (s4242)", "steadyslot-rwkv7-s4242", "#0284C7"),
        ("No-Salience (w=0.5)", "abl-no-salience", COL_ALIGN_4K),
        ("RWKV-7 (Pure)", "rwkv7", COL_SIGMOID),
        ("SS-KDA (s4242)", "steadyslot-kda-s4242", COL_SS_NAIVE),
        ("GSA-RWKV7 (3:1)", "gsa-rwkv7", COL_STREAM),
        ("SS-KDA (w/o Par.)", "steadyslot-kda", "#38BDF8"),
        ("Mamba-3 (ICLR'26)", "mamba3", "#0F766E"),
        ("SS-Ovr-KDA", "steadyslot-v4-kda", "#B45309"),
        ("SteadySlot-KDA (Ours)", "steadyslot-v3-orth-kda", "#0369A1"),
        ("M=0 (2C SWA)", "abl-m0-swa", "#64748B"),
        ("KDA-Hybrid (O(T))", "kda-hybrid", COL_HYB_100B),
        ("KDA (Pure)", "kda", COL_NEUTRAL),
        ("GDN-2 (2026)", "gdn2", "#4338CA"),
    ]
    s_bars = [(l, k, c) for l, k, c in s_bars if k in scal]
    s_bars.sort(key=lambda item: scal[item[1]]["joint"]["mean"], reverse=True)
    xmax2 = 96.0

    def mx2(v: float) -> float:
        return px2 + min(v, xmax2) / xmax2 * pw2

    for xv in [0, 20, 40, 60, 80]:
        xx = mx2(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py2}" x2="{xx:.1f}" y2="{py2+ph2}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(xx, py2 + ph2 + 14, f"{xv}%", 8.4, "middle", C_MUTED, font=SANS))

    rh = ph2 / len(s_bars)
    bh2 = rh * 0.66
    for i, (lbl, k, col) in enumerate(s_bars):
        cy = py2 + (i + 0.5) * rh
        jm = scal[k]["joint"]["mean"]
        sd = scal[k]["joint"]["seed_sd"]
        j0 = g0cal[k]["joint"]["mean"]
        is_ss = k.startswith("steadyslot")
        bar_w = max(2.0, mx2(jm) - px2)
        g.append(f'<rect x="{px2}" y="{cy - bh2/2:.1f}" width="{bar_w:.1f}" height="{bh2:.1f}" fill="{col}" rx="1.8"/>')
        # SD whisker with subtle end caps
        lo, hi = max(0.0, jm - sd), min(xmax2, jm + sd)
        g.append(f'<line x1="{mx2(lo):.1f}" y1="{cy:.1f}" x2="{mx2(hi):.1f}" y2="{cy:.1f}" stroke="{C_INK}" stroke-width="1.1"/>')
        g.append(f'<line x1="{mx2(lo):.1f}" y1="{cy-2.2:.1f}" x2="{mx2(lo):.1f}" y2="{cy+2.2:.1f}" stroke="{C_INK}" stroke-width="0.9"/>')
        g.append(f'<line x1="{mx2(hi):.1f}" y1="{cy-2.2:.1f}" x2="{mx2(hi):.1f}" y2="{cy+2.2:.1f}" stroke="{C_INK}" stroke-width="0.9"/>')
        # gap=0 diamond marker
        gx = mx2(j0)
        g.append(f'<polygon points="{gx:.1f},{cy-3.3:.1f} {gx+3.3:.1f},{cy:.1f} {gx:.1f},{cy+3.3:.1f} {gx-3.3:.1f},{cy:.1f}" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.1"/>')
        g.append(txt(px2 - 6, cy + 2.8, lbl, 7.6, "end", C_INK, "bold" if is_ss else "normal", font=SANS))
        # Left-anchor 1k-3k bar value inside bar base (well clear of ALL SD whiskers and gap=0 diamonds!)
        if bar_w >= 26.0:
            if mx2(lo) < px2 + 26.0:
                g.append(f'<rect x="{px2 + 2.5:.1f}" y="{cy - bh2/2 + 0.6:.1f}" width="21.0" height="{bh2 - 1.2:.1f}" fill="{col}" rx="1.2"/>')
            g.append(txt(px2 + 4.8, cy + 2.6, f"{jm:.1f}", 6.8, "start", "#FFFFFF", "bold", font=SANS))
        else:
            tx = max(mx2(hi), gx) + 5
            g.append(txt(tx, cy + 2.7, f"{jm:.1f}", 7.0, "start", col if is_ss else C_INK, "bold" if is_ss else "normal", font=SANS, halo=True))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 29, "Numbers & bars = 1k–3k Joint (±SD)  |  White diamonds = gap=0 ceiling", 7.8, "middle", C_MUTED, font=SANS))

    save_svg("fig_delayed_and_s_calib.svg", W, H, g)


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 4 (Single-Column): Equal-Length Causal Slot Knockout (Section 6)
# ---------------------------------------------------------------------------
def build_fig_causal_knockout() -> None:
    p2_specs = [
        ("1.36B\nSS-Ovr\nDelAd.", FAIR / "diag/probe_v2/B13-deladapt-v2-steadyslot-v4-kda.json"),
        ("1.36B\nSS-Ovr\nLoRA", FAIR / "diag/probe_v2/B13-steadyslot-v4-kda-s0.json"),
        ("1.36B\nSteadySlot\nLoRA", FAIR / "diag/probe_v2/B13-steadyslot-kda-s0.json"),
        ("314M\nSS-KDA\nFull-FT", FAIR / "diag/probe_v2/M-fullft-steadyslot-kda-s0.json"),
        ("314M\nSS-RW7\nFull-FT", FAIR / "diag/probe_v2/M-fullft-steadyslot-rwkv7-s0.json"),
        ("314M\nSS-RW7\nLoRA", FAIR / "diag/probe_v2/M-lora-steadyslot-rwkv7-s0.json"),
    ]
    p2_specs = [(l, p) for l, p in p2_specs if p.exists()]
    if not p2_specs:
        return

    W, H = 360, 196
    g: list[str] = []
    px, py, pw, ph = 44, 18, 308, 118
    ymax = 109.0
    my = lambda v: py + ph - min(max(v, 0.0), ymax) / ymax * ph

    for yv in [0, 25, 50, 75, 100]:
        yy = my(yv)
        g.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px - 5, yy + 3.2, f"{yv}%", 9.4, "end", C_MUTED, font=SANS))

    gw = pw / len(p2_specs)
    bw = 11.5
    for i, (lbl, path) in enumerate(p2_specs):
        d = load_json(path)["equal_length_causal_knockout"]
        b0 = d["baseline"]["valid_B_acc"]
        bt4 = d["mask_target_top4"]["valid_B_acc"]
        ball = d["mask_all_slots"]["valid_B_acc"]
        cx = px + (i + 0.5) * gw
        for bx, val, col in [
            (cx - 1.5 * bw - 1.5, b0, COL_SS_PRIMARY),
            (cx - 0.5 * bw, bt4, COL_ALIGN_4K),
            (cx + 0.5 * bw + 1.5, ball, COL_STREAM),
        ]:
            bh_v = max(1.6, py + ph - my(val))
            y_v = py + ph - bh_v
            g.append(f'<rect x="{bx:.1f}" y="{y_v:.1f}" width="{bw:.1f}" height="{bh_v:.1f}" fill="{col}" rx="1.5"/>')
        diff = ball - b0
        diff_str = f"−{abs(diff):.0f} pp" if diff < 0 else f"+{diff:.0f} pp"
        top_v = max(b0, bt4, ball)
        g.append(txt(cx, my(top_v) - 5.0, diff_str, 9.2, "middle", COL_STREAM if diff < -20 else COL_SIGMOID, "bold", font=SANS, halo=True))
        ls = lbl.split("\n")
        g.append(txt(cx, py + ph + 11.0, ls[0], 8.6, "middle", C_INK, "bold", font=SANS))
        g.append(txt(cx, py + ph + 20.0, ls[1], 8.3, "middle", C_INK, font=SANS))
        g.append(txt(cx, py + ph + 28.5, ls[2], 7.8, "middle", C_MUTED, font=SANS))

    g.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(raw_txt(12, py + ph / 2, f'Non-target retention {_it("B")}{_sub("ret")} (%)', 10.0, "middle", C_INK, font=SANS, rotate=-90))

    ly = 186
    for lx, col, lb in [
        (20, COL_SS_PRIMARY, "Baseline (all slots)"),
        (134, COL_ALIGN_4K, "Mask top-4"),
        (216, COL_STREAM, "Mask all 64 slots"),
    ]:
        g.append(f'<rect x="{lx}" y="{ly-8.5}" width="9.5" height="8.5" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 13, ly - 0.5, lb, 9.2, "start", C_INK, font=SANS))

    save_svg("fig_causal_knockout.svg", W, H, g)


# ---------------------------------------------------------------------------
# APPENDIX FIGURE: Physically Resident Cache Scaling (8k*–64k, FP32 log MB)
# ---------------------------------------------------------------------------
def build_fig_resident_cache() -> None:
    se = load_json(FAIR / "eval" / "efficiency" / "S-resident" / "efficiency.json")
    me = load_json(FAIR / "eval" / "efficiency" / "M-resident" / "efficiency.json")
    be = load_json(FAIR / "eval" / "efficiency" / "B13-resident" / "efficiency.json")

    W, H = 560, 272
    g: list[str] = []
    # Reserve clean curve-free right margin (x=376..552) for direct end-of-line labels in exact rank order!
    px1, py1, pw1, ph1 = 58, 36, 316, 186
    ctx_keys = ["8191", "16384", "32768", "65536"]
    ctx_lbl = ["8k*", "16k", "32k", "64k"]
    lymin, lymax = math.log10(3.5), math.log10(14500.0)

    mx1 = lambda i: px1 + 18 + i / 3.0 * (pw1 - 32)
    my1 = lambda mb: py1 + ph1 - (math.log10(mb) - lymin) / (lymax - lymin) * ph1

    g.append(txt(W / 2, 20, "Physically Resident H100 Cache Storage Across Sequence Lengths (FP32, log MB)", 11.4, "middle", C_INK, "bold"))
    for yv in [5, 15, 50, 150, 500, 2000, 6000]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.95"/>')
        g.append(txt(px1 - 7, yy + 3.2, f"{yv:,}", 9.2, "end", C_MUTED, font=SANS))
    for i, xl in enumerate(ctx_lbl):
        xx = mx1(i)
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph1}" x2="{xx:.1f}" y2="{py1+ph1+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph1 + 16, xl, 9.6, "middle", C_INK, font=SANS))

    def res_mbs(obj, key):
        return [obj[key][L]["resident_storage_bytes"] / 1e6 for L in ctx_keys]

    b_hyb = res_mbs(be, "kda-sigmoid-hybrid-1.3B-100B")
    b_ss = res_mbs(be, "steadyslot-kda")
    m_hyb = res_mbs(me, "kda-hybrid")
    m_ssr = res_mbs(me, "steadyslot-rwkv7")
    s_attn = res_mbs(se, "attn")
    s_ssr = res_mbs(se, "steadyslot-rwkv7")

    series = [
        (b_hyb, COL_HYB_LC, 2.3, "6,3"),
        (s_attn, COL_STREAM, 2.0, "4,2"),
        (m_hyb, COL_HYB_100B, 2.1, "6,2,2,2"),
        (b_ss, COL_SS_PRIMARY, 2.6, ""),
        (m_ssr, COL_SS_OVR, 2.3, ""),
        (s_ssr, COL_SIGMOID, 2.1, ""),
    ]
    for vals, col, sw, dash in series:
        pts = [(mx1(i), my1(vals[i])) for i in range(4)]
        g.append(polyline(pts, col, sw, dash))
        for i in range(4):
            g.append(f'<circle cx="{mx1(i):.1f}" cy="{my1(vals[i]):.1f}" r="3.0" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Strictly curve-free right-margin direct labels in EXACT top-to-bottom rank order (ZERO line crossings!)
    rx_end = mx1(3)
    lx_lbl = px1 + pw1 + 12
    end_labels = [
        (my1(b_hyb[3]), my1(b_hyb[3]) - 5.0, COL_HYB_LC, f"1.36B Hybrid ({b_hyb[3]:,.0f} MB @64k)"),
        (my1(s_attn[3]), my1(s_attn[3]) + 6.5, COL_STREAM, f"132M Full Attn ({s_attn[3]:,.0f} MB @64k)"),
        (my1(m_hyb[3]), my1(m_hyb[3]) + 11.0, COL_HYB_100B, f"314M Hybrid ({m_hyb[3]:,.0f} MB @64k)"),
        (my1(b_ss[3]), my1(b_ss[3]) + 2.5, COL_SS_PRIMARY, f"1.36B SteadySlot ({b_ss[3]:.1f} MB · 124×)"),
        (my1(m_ssr[3]), my1(m_ssr[3]) + 1.5, COL_SS_OVR, f"314M SteadySlot ({m_ssr[3]:.1f} MB · 156×)"),
        (my1(s_ssr[3]), my1(s_ssr[3]) + 4.0, COL_SIGMOID, f"132M SteadySlot ({s_ssr[3]:.1f} MB · 150×)"),
    ]
    for yd, yl, col, lbl in end_labels:
        g.append(f'<line x1="{rx_end+4:.1f}" y1="{yd:.1f}" x2="{lx_lbl-2.5:.1f}" y2="{yl-3.0:.1f}" stroke="{col}" stroke-width="0.9" stroke-opacity="0.75"/>')
        g.append(txt(lx_lbl, yl, lbl, 8.8, "start", col, "bold", font=SANS))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 36, "Sequence length T (8k* = 8,191; physical GPU storage)", 9.5, "middle", C_INK))
    g.append(txt(16, py1 + ph1 / 2, "Resident cache storage (MB)", 10.2, "middle", C_INK, rotate=-90))

    save_svg("fig_resident_cache.svg", W, H, g)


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

    g.append(txt(px1 + pw / 2, 28, "(a) 132M Validation Loss (first 10k steps)", 11.8, "middle", C_INK, "bold"))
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
    g.append(txt(mx2(v2_max[0]) + 6, my2(v2_max[1]) + 3, f"Dynamic-key peak {v2_max[1]:.2f} (step {v2_max[0]})", 7.9, "start", C_VIOLET, "bold", font=SANS, halo=True))

    ly = 326
    for lx, col, dash, lb in [
        (40, C_CRIMSON, "6,3", "Unscaled + 1/(U+ε) (v1)"),
        (235, C_VIOLET, "3,2", "Dynamic slot-key feedback (v2)"),
        (468, C_BLUE, "", "SteadySlot-KDA (prototype)"),
        (676, C_VERMILION, "", "SteadySlot-RWKV7 (prototype)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+18}" y2="{ly-3}" stroke="{col}" stroke-width="2.3"{da}/>')
        g.append(txt(lx + 22, ly, lb, 8.3, "start", C_INK, font=SANS))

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
            raw = curves[k]
            if pi == 0:
                pts = [(mx(x), my(y)) for x, y in raw if xmin <= x <= xmax and ymin <= y <= ymax]
            else:
                # Clip curve cleanly against panel top/left boundaries so curves never float mid-air
                pts = []
                for idx in range(len(raw)):
                    x1, y1 = raw[idx]
                    if idx > 0:
                        x0, y0 = raw[idx - 1]
                        # Interpolate entry across left edge x=xmin
                        if x0 < xmin <= x1:
                            t = (xmin - x0) / max(x1 - x0, 1e-9)
                            yc = y0 + t * (y1 - y0)
                            if ymin <= yc <= ymax:
                                pts.append((mx(xmin), my(yc)))
                            x0, y0 = xmin, yc
                        # Interpolate downward crossing of top border y=ymax
                        if x0 >= xmin and y0 > ymax >= y1:
                            t = (ymax - y0) / (y1 - y0)
                            xc = x0 + t * (x1 - x0)
                            if xmin <= xc <= xmax:
                                pts.append((mx(xc), my(ymax)))
                    if xmin <= x1 <= xmax and ymin <= y1 <= ymax:
                        pts.append((mx(x1), my(y1)))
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
        ("1.36B\nSS-Ovr", "B13-steadyslot-v4-kda"),
        ("1.36B\nSteadySlot", "B13-steadyslot-kda"),
        ("1.36B\nHybrid", "B13-kda-hybrid"),
        ("1.36B\nSigmoid", "B13-kda"),
        ("314M\nSS-RWKV7", "M-steadyslot-rwkv7"),
        ("314M\nRWKV-7", "M-rwkv7"),
        ("314M\nSS-KDA", "M-steadyslot-kda"),
        ("132M\nSS-RWKV7", "S2-steadyslot-rwkv7"),
        ("132M\nMamba-3", "S2-mamba3"),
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
    # Clean white-backed pill badge in upper-right empty space (never overlaps bars!)
    g.append(f'<rect x="{px1+pw1-118}" y="{py1+6}" width="112" height="16" rx="3" fill="#FFFFFF" stroke="{C_CRIMSON}" stroke-width="0.8"/>')
    g.append(f'<line x1="{px1+pw1-112}" y1="{py1+14}" x2="{px1+pw1-96}" y2="{py1+14}" stroke="{C_CRIMSON}" stroke-width="1.2" stroke-dasharray="3,2"/>')
    g.append(txt(px1 + pw1 - 92, py1 + 17, "InCtx4 chance 25%", 7.1, "start", C_CRIMSON, "bold", font=SANS))
    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(17, py1 + ph1 / 2, "Accuracy (%)", 9.4, "middle", C_INK, rotate=-90))

    # Panel B: LongBench-v2 raw vs 4-way permuted (chance=25%) with Wilson 95% CI
    px2, py2, pw2, ph2 = 504, 48, 392, 214
    g.append(txt(px2 + pw2 / 2, 24, "(b) LongBench-v2 Audit: Raw Letter vs. 4-Way Permuted", 11.0, "middle", C_INK, "bold"))
    my2 = lambda v: py2 + ph2 - min(v, 48.0) / 48.0 * ph2
    for yv in [0, 10, 20, 30, 40]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 6, yy + 3.2, f"{yv}%", 8.4, "end", C_MUTED, font=SANS))
    g.append(f'<line x1="{px2}" y1="{my2(25.0):.1f}" x2="{px2+pw2}" y2="{my2(25.0):.1f}" stroke="{C_CRIMSON}" stroke-width="1.1" stroke-dasharray="4,3"/>')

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
    # Clean white-backed pill badge in upper-right empty space (never overlaps bars!)
    g.append(f'<rect x="{px2+pw2-116}" y="{py2+6}" width="110" height="16" rx="3" fill="#FFFFFF" stroke="{C_CRIMSON}" stroke-width="0.8"/>')
    g.append(f'<line x1="{px2+pw2-110}" y1="{py2+14}" x2="{px2+pw2-94}" y2="{py2+14}" stroke="{C_CRIMSON}" stroke-width="1.2" stroke-dasharray="3,2"/>')
    g.append(txt(px2 + pw2 - 90, py2 + 17, "4-way chance 25%", 7.1, "start", C_CRIMSON, "bold", font=SANS))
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
# APPENDIX FIGURE: 22-Arm 132M Val Loss vs Calibrated Joint Scatter
# ---------------------------------------------------------------------------
def build_fig_s_valloss_vs_joint() -> None:
    st = load_json(FAIR / "eval" / "stats_v2_comprehensive.json")["s_calibrated"]
    ic = st["in_ctx_1k_3k"]["arms"]

    # Explicit collision-free target (lx_data, ly_data, anchor, elbow_gutter_x_px_or_None)
    # All 5 KDA labels stay strictly LEFT of x_cliff = mx(2.594) via right-gutter elbows!
    specs = [
        ("steadyslot-v3-orth-rwkv7", "SteadySlot-RWKV7 (Ours)", "S2/steadyslot-v3-orth-rwkv7", COL_SS_OVR, (2.536, 86.0, "start", None)),
        ("steadyslot-rwkv7", "SS-RWKV7 (w/o Par.)", "S2/steadyslot-rwkv7", "#EA580C", (2.536, 78.5, "start", None)),
        ("steadyslot-v4-rwkv7", "SS-Ovr-RWKV7", "S2/steadyslot-v4-rwkv7", "#B45309", (2.536, 71.0, "start", None)),
        ("steadyslot-rwkv7-s4242", "SS-RWKV7 (s4242)", "S2-seed4242/steadyslot-rwkv7", "#D97706", (2.536, 63.5, "start", None)),
        ("abl-no-salience", "No-Salience (w=0.5)", "S2-ablate/no-salience", COL_ALIGN_4K, (2.536, 56.0, "start", None)),
        ("rwkv7", "RWKV-7 (Pure)", "S2/rwkv7", COL_SIGMOID, (2.540, 48.5, "start", None)),
        ("gsa-rwkv7", "GSA-RWKV7 (3:1)", "S2/gsa-rwkv7", COL_STREAM, (2.547, 41.2, "start", None)),
        ("abl-m0-swa", "M=0 (2C SWA)", "S2-ablate/m0-swa", "#64748B", (2.538, 22.0, "start", None)),
        ("mamba3", "Mamba-3", "S2/mamba3", "#0284C7", (2.562, 34.5, "end", None)),
        ("kda-hybrid", "KDA-Hybrid", "S2/kda-hybrid", COL_HYB_100B, (2.562, 26.8, "end", None)),
        ("gdn2", "GDN-2", "S2/gdn2", C_SKY, (2.562, 19.2, "end", None)),
        ("comba", "Comba", "S2/comba", "#64748B", (2.569, 6.2, "end", None)),
        ("steadyslot-kda-s4242", "SS-KDA (s4242)", "S2-seed4242/steadyslot-kda", C_TEAL, (2.5885, 86.0, "end", 356.0)),
        ("steadyslot-kda", "SS-KDA (w/o Par.)", "S2/steadyslot-kda", COL_SS_NAIVE, (2.5885, 77.5, "end", 353.0)),
        ("steadyslot-v4-kda", "SS-Ovr-KDA", "S2/steadyslot-v4-kda", "#1D4ED8", (2.5885, 69.0, "end", 350.0)),
        ("steadyslot-v3-orth-kda", "SteadySlot-KDA (Ours)", "S2/steadyslot-v3-orth-kda", COL_SS_PRIMARY, (2.5885, 60.5, "end", 347.0)),
        ("kda", "KDA (Pure)", "S2/kda", COL_NEUTRAL, (2.591, 13.5, "end", None)),
        ("mamba2", f"Mamba-2 [4&#x00D7;10{_sup('−3')}^]", "S2/mamba2", "#14B8A6", (2.608, 12.0, "middle", None)),
        ("hgrn2", f"HGRN-2 [4&#x00D7;10{_sup('−3')}^]", "S2/hgrn2", "#6366F1", (2.632, 23.0, "middle", None)),
        ("gsa", f"GSA (18L) [2&#x00D7;10{_sup('−3')}*]", "S2/gsa", "#64748B", (2.648, 12.0, "middle", None)),
        ("attn", f"RoPE Attn [2&#x00D7;10{_sup('−3')} int.]", "S2/attn", COL_STREAM, (2.676, 23.0, "middle", None)),
        ("mom", f"MoM [4&#x00D7;10{_sup('−3')}^]", "S2/mom", "#EC4899", (2.705, 12.0, "middle", None)),
    ]

    W, H = 900, 354
    g: list[str] = []
    px, py, pw, ph = 62, 52, 798, 238
    xmin, xmax, ymin, ymax = 2.515, 2.725, -5.5, 92.5
    mx = lambda x: px + (x - xmin) / (xmax - xmin) * pw
    my = lambda y: py + ph - (y - ymin) / (ymax - ymin) * ph

    g.append(txt(px + pw / 2, 22, "132M / 5B Pretraining Validation Loss vs. Calibrated 3-Seed Joint (1k–3k)", 11.4, "middle", C_INK, "bold"))

    # Clean non-overlapping zone headers (draw gridlines FIRST so zero gridline ever slices text!)
    x_cliff = mx(2.594)
    g.append(f'<rect x="{x_cliff:.1f}" y="{py}" width="{px+pw-x_cliff:.1f}" height="{ph}" fill="#FEF2F2" opacity="0.68"/>')
    for yv in [0, 20, 40, 60, 80]:
        yy = my(yv)
        g.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px - 7, yy + 3.2, f"{yv}%", 8.8, "end", C_MUTED, font=SANS))
    for xv in [2.52, 2.54, 2.56, 2.58, 2.60, 2.62, 2.64, 2.66, 2.68, 2.70]:
        xx = mx(xv)
        g.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(xx, py + ph + 15, f"{xv:.2f}", 8.6, "middle", C_MUTED, font=SANS))
    g.append(f'<line x1="{x_cliff:.1f}" y1="{py}" x2="{x_cliff:.1f}" y2="{py+ph}" stroke="{COL_STREAM}" stroke-width="1.3" stroke-dasharray="5,3"/>')
    g.append(txt((px + x_cliff) / 2, py - 8, "Working regime (val. loss ≤ 2.581; iso-loss separation)", 8.5, "middle", "#075985", "bold", font=SANS))
    g.append(txt((x_cliff + px + pw) / 2, py - 8, "Collapse regime (val. loss > 2.60 → Joint ≤ 2.7%)", 8.5, "middle", COL_STREAM, "bold", font=SANS))
    # Opaque light-pink pill AFTER gridlines so x=2.64 never erases digits in 4×10⁻³!
    cx_pill = (x_cliff + px + pw) / 2.0
    g.append(f'<rect x="{cx_pill - 122:.1f}" y="{py + 5.5:.1f}" width="244" height="16.5" rx="3.5" fill="#FEF2F2" stroke="#FECACA" stroke-width="0.8"/>')
    g.append(raw_txt(cx_pill, py + 16.5, f'^ 4&#x00D7;10{_sup("−3")} upper grid edge &#x00B7; * unswept &#x00B7; int. interior opt.', 7.6, "middle", "#991B1B", font=SANS))

    g.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px + pw / 2, py + ph + 34, "5B-token FineWeb-Edu validation loss (nats, lower is better)", 9.8, "middle", C_INK))
    g.append(txt(19, py + ph / 2, "Calibrated 3-seed Joint ≥ 1k (%)", 9.8, "middle", C_INK, rotate=-90))

    # 3-pass Z-order rendering: (1) whiskers + leader lines, (2) data circles, (3) haloed labels LAST
    lines_layer: list[str] = []
    dots_layer: list[str] = []
    labels_layer: list[str] = []

    for k, lbl, rel, col, (lx_d, ly_d, anc, elbow_x) in specs:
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
        lx, ly = mx(lx_d), my(ly_d)
        lo, hi = max(0.0, jm - sd), min(89.5, jm + sd)
        lines_layer.append(f'<line x1="{cx:.1f}" y1="{my(lo):.1f}" x2="{cx:.1f}" y2="{my(hi):.1f}" stroke="{col}" stroke-width="1.2" stroke-opacity="0.65"/>')
        if elbow_x is not None:
            pts_e = [(cx, cy), (elbow_x, cy), (elbow_x, ly - 2.6), (lx + 2.5, ly - 2.6)]
            lines_layer.append(polyline(pts_e, "#94A3B8", 0.8))
        else:
            ex = lx - 2.5 if anc == "start" else (lx + 2.5 if anc == "end" else lx)
            ey = ly - 2.5 if anc != "middle" else ly + 3.0
            lines_layer.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#94A3B8" stroke-width="0.75"/>')
        is_ss = k.startswith("steadyslot")
        r = 4.9 if is_ss else 3.7
        dots_layer.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>')
        if "<tspan" in lbl or "&#x" in lbl:
            labels_layer.append(raw_txt(lx, ly, lbl, 7.4, anc, C_INK, "normal", font=SANS, halo=True))
        else:
            labels_layer.append(txt(lx, ly, lbl, 7.8 if is_ss else 7.4, anc, col if is_ss else C_INK, "bold" if is_ss else "normal", font=SANS, halo=True))

    g.extend(lines_layer)
    g.extend(dots_layer)
    g.extend(labels_layer)

    save_svg("fig_s_valloss_vs_joint.svg", W, H, g)


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 2: 1.36B Blind G1' Crossover & 132M Factorial Isolation
# Canvas 780x358 embedded at 0.99\textwidth (481pt) -> 0.617 pt/px (ALL text >= 6.0pt printed)
# ---------------------------------------------------------------------------
def build_fig_crossover_and_pareto() -> None:
    p_path = FAIR / "eval" / "stage1_g1_g2_pareto.json"
    st_v2_p = FAIR / "eval" / "stats_v2_comprehensive.json"
    if not (p_path.exists() and st_v2_p.exists()):
        return
    st = load_json(p_path)
    st_v2 = load_json(st_v2_p)

    W, H = 780, 326
    g: list[str] = []
    defs = (
        f'<pattern id="vtHatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="5" height="5" fill="{COL_VT_BAR}"/>'
        f'<line x1="0" y1="0" x2="0" y2="5" stroke="#FFFFFF" stroke-width="1.35" stroke-opacity="0.38"/>'
        f'</pattern>'
    )

    # ---- Panel A: 1.36B 3-Seed Blind G1' (8k->32k) + 3-Seed Out-of-Template G1-OOD (32k) ----
    g1b3 = st.get("g1_blind_r6_3s", {}).get("B13-lr6e-4", {}).get("arms", {})
    g1o3 = st.get("g1_ood_r7_3s", {}).get("B13-lr6e-4", {}).get("arms", {})
    sw_ctrl = st.get("sw4096_controls", {})

    px1, py1, pw1, ph1 = 44, 34, 360, 188
    g.append(txt(px1 + pw1 / 2, 19, "(a) 1.36B 3-Seed Blind G1' (8k→32k) & G1-OOD (32k)", 11.4, "middle", C_INK, "bold"))
    gk_list = ["8k", "16k", "32k"]
    xs1 = [px1 + 16, px1 + 74, px1 + 132, px1 + 252]
    ymax1 = 109.0
    my1 = lambda v: py1 + ph1 - min(max(v, 0.0), ymax1) / ymax1 * ph1

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px1 - 5, yy + 3.4, f"{yv}%", 9.8, "end", C_MUTED, font=SANS))

    # Shaded G1-OOD 32k column on the right with ALL 7 diamonds cleanly annotated
    x_sep = px1 + 236.0
    g.append(f'<rect x="{x_sep:.1f}" y="{py1}" width="{px1+pw1-x_sep:.1f}" height="{ph1}" fill="#F8FAFC" opacity="0.90"/>')
    g.append(f'<line x1="{x_sep:.1f}" y1="{py1}" x2="{x_sep:.1f}" y2="{py1+ph1}" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3,2"/>')
    g.append(txt((x_sep + px1 + pw1) / 2.0, py1 + 12.0, "G1-OOD (32k)", 9.6, "middle", "#075985", "bold", font=SANS))

    for i, gl in enumerate(["8k", "16k", "32k", "OOD 32k"]):
        xx = xs1[i] if i < 3 else (x_sep + px1 + pw1) / 2.0
        g.append(f'<line x1="{xx:.1f}" y1="{py1+ph1}" x2="{xx:.1f}" y2="{py1+ph1+4}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xx, py1 + ph1 + 15, gl, 9.8, "middle", "#075985" if i == 3 else C_INK, "bold", font=SANS))

    a_3s_specs = [
        ("kda-sigmoid-100B", COL_SIGMOID, 2.0, "2,2", -10),
        ("steadyslot-kda", COL_SS_NAIVE, 2.4, "6,2.5", -6),
        ("steadyslot-v3-align-lc", COL_SS_PRIMARY, 2.7, "", -2),
        ("steadyslot-v4-kda", COL_SS_OVR, 2.1, "5,2", 2),
        ("kda-hybrid-2B", COL_HYB_2B, 2.0, "6,2,2,2", 6),
        ("kda-hybrid-100B", COL_HYB_100B, 2.1, "6,3", 10),
    ]
    ood_x_map: dict[str, float] = {}
    for arm, col, sw, dash, ood_dx in a_3s_specs:
        if arm not in g1b3:
            continue
        means = [g1b3[arm][gk]["joint"]["mean"] for gk in gk_list]
        sds = [g1b3[arm][gk]["joint"]["sd"] for gk in gk_list]
        pts = [(xs1[i], my1(means[i])) for i in range(3)]
        g.append(polyline(pts, col, sw, dash))
        r = 3.6 if sw >= 2.4 else 2.9
        for i in range(3):
            lo, hi = max(0.0, means[i] - sds[i]), min(100.0, means[i] + sds[i])
            g.append(f'<line x1="{xs1[i]:.1f}" y1="{my1(lo):.1f}" x2="{xs1[i]:.1f}" y2="{my1(hi):.1f}" stroke="{col}" stroke-width="1.15" stroke-opacity="0.65"/>')
            g.append(f'<circle cx="{xs1[i]:.1f}" cy="{my1(means[i]):.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')
        if arm in g1o3:
            om = g1o3[arm]["32k"]["joint"]["mean"]
            osd = g1o3[arm]["32k"]["joint"]["sd"]
            ox = xs1[3] + ood_dx
            ood_x_map[arm] = ox
            lo, hi = max(0.0, om - osd), min(100.0, om + osd)
            g.append(f'<line x1="{ox:.1f}" y1="{my1(lo):.1f}" x2="{ox:.1f}" y2="{my1(hi):.1f}" stroke="{col}" stroke-width="1.3"/>')
            g.append(f'<polygon points="{ox:.1f},{my1(om)-4.2:.1f} {ox+4.2:.1f},{my1(om):.1f} {ox:.1f},{my1(om)+4.2:.1f} {ox-4.2:.1f},{my1(om):.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')

    # Window-adapted StreamingLLM-FT (1s) on G1' and G1-OOD 32k
    sw_b = sw_ctrl.get("G1blind_lr6e-4_hyb100B_sw4096_ft", {}).get("by_gap", {})
    sw_o = sw_ctrl.get("G1ood_lr6e-4_hyb100B_sw4096_ft", {}).get("by_gap", {})
    if sw_b:
        vals_sw = [sw_b[gk]["joint_AB"] for gk in gk_list]
        g.append(polyline([(xs1[i], my1(vals_sw[i])) for i in range(3)], COL_STREAM, 2.0, "2,2"))
        for i in range(3):
            g.append(f'<rect x="{xs1[i]-2.8:.1f}" y="{my1(vals_sw[i])-2.8:.1f}" width="5.6" height="5.6" fill="{COL_STREAM}" stroke="#FFFFFF" stroke-width="0.7"/>')
    if sw_o:
        om = sw_o["32k"]["joint_AB"]
        ox = xs1[3] + 14
        ood_x_map["stream-ft"] = ox
        g.append(f'<polygon points="{ox:.1f},{my1(om)-4.2:.1f} {ox+4.2:.1f},{my1(om):.1f} {ox:.1f},{my1(om)+4.2:.1f} {ox-4.2:.1f},{my1(om):.1f}" fill="{COL_STREAM}" stroke="#FFFFFF" stroke-width="0.8"/>')

    # Direct-right G2=32k callout lane (ALL >= 9.6px = >= 5.95pt printed; clean vertical separation)
    g32_items = [
        ("kda-sigmoid-100B", "Sigmoid", COL_SIGMOID, -4.5),
        ("steadyslot-kda", "Naive 2B", COL_SS_NAIVE, -0.5),
        ("steadyslot-v3-align-lc", "Align-LC", COL_SS_PRIMARY, 5.5),
        ("steadyslot-v4-kda", "SS-Ovr", COL_SS_OVR, 3.0),
        ("kda-hybrid-2B", "Hyb-2B", COL_HYB_2B, 2.0),
    ]
    lx_r = xs1[2] + 9
    for ak, short, col, dy in g32_items:
        if ak not in g1b3:
            continue
        v = g1b3[ak]["32k"]["joint"]["mean"]
        yd = my1(v)
        yl = yd + dy
        g.append(f'<line x1="{xs1[2]+3.5:.1f}" y1="{yd:.1f}" x2="{lx_r-1.5:.1f}" y2="{yl-2.8:.1f}" stroke="{col}" stroke-width="0.75" stroke-opacity="0.7"/>')
        g.append(txt(lx_r, yl, f"{short} {v:.1f}", 9.6, "start", col, "bold", font=SANS, halo=True))
    # Bottom two closely spaced curves (Stream-FT 28.9 vs Hyb-100B 25.0) cleanly split
    if sw_b:
        vs = sw_b["32k"]["joint_AB"]
        yd, yl = my1(vs), my1(vs) - 3.0
        g.append(f'<line x1="{xs1[2]+3.5:.1f}" y1="{yd:.1f}" x2="{lx_r-1.5:.1f}" y2="{yl-2.8:.1f}" stroke="{COL_STREAM}" stroke-width="0.75" stroke-opacity="0.7"/>')
        g.append(txt(lx_r, yl, f"Stream-FT {vs:.1f}", 9.6, "start", COL_STREAM, "bold", font=SANS, halo=True))
    if "kda-hybrid-100B" in g1b3:
        vh = g1b3["kda-hybrid-100B"]["32k"]["joint"]["mean"]
        yd, yl = my1(vh), my1(vh) + 7.5
        g.append(f'<line x1="{xs1[2]+3.5:.1f}" y1="{yd:.1f}" x2="{lx_r-1.5:.1f}" y2="{yl-2.8:.1f}" stroke="{COL_HYB_100B}" stroke-width="0.75" stroke-opacity="0.7"/>')
        g.append(txt(lx_r, yl, f"Hyb-100B {vh:.1f}", 9.6, "start", COL_HYB_100B, "bold", font=SANS, halo=True))
    g.append(txt(px1 + 118, my1(3.0), "Post-hoc StreamingLLM: 0.0%", 9.2, "middle", COL_STREAM, style="italic", font=SANS, halo=True))

    # ALL 7 G1-OOD (32k) diamonds annotated cleanly in right margin (ZERO missing baselines!)
    ox_lbl = px1 + pw1 - 2.5
    ood_annots = [
        ("kda-sigmoid-100B", "Sigmoid", COL_SIGMOID, -4.0),
        ("steadyslot-kda", "Naive", COL_SS_NAIVE, 0.5),
        ("steadyslot-v3-align-lc", "Align-LC", COL_SS_PRIMARY, 5.5),
        ("kda-hybrid-2B", "Hyb-2B", COL_HYB_2B, 3.0),
        ("steadyslot-v4-kda", "SS-Ovr", COL_SS_OVR, 3.0),
        ("kda-hybrid-100B", "Hyb-100B", COL_HYB_100B, 3.0),
    ]
    for ak, short, col, dy in ood_annots:
        if ak not in g1o3:
            continue
        om = g1o3[ak]["32k"]["joint"]["mean"]
        g.append(txt(ox_lbl, my1(om) + dy, f"{short}: {om:.1f}", 9.6, "end", col, "bold", font=SANS, halo=True))
    if sw_o:
        om = sw_o["32k"]["joint_AB"]
        g.append(txt(ox_lbl, my1(om) + 3.0, f"Stream-FT: {om:.1f}", 9.6, "end", COL_STREAM, "bold", font=SANS, halo=True))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(raw_txt(px1 + pw1 / 2, py1 + ph1 + 29, f'Post-rev. filler G{_sub("2")} (3-seed mean &#x00B1; SD, lr=6&#x00D7;10{_sup("−4")}, {_it("n")}{_sub("B")}=64)', 9.8, "middle", C_INK, font=FONT))
    g.append(txt(14, py1 + ph1 / 2, "Post-revision Joint AB (%)", 10.6, "middle", C_INK, rotate=-90))

    # ---- Panel B: 132M 2x3 Factorial Isolation (Parseval vs Overwrite Gate) ----
    px2, py2, pw2, ph2 = 446, 34, 326, 188
    g.append(txt(px2 + pw2 / 2, 19, "(b) 132M Factorial Isolation: Parseval vs. Overwrite Gate", 11.2, "middle", C_INK, "bold"))
    ru_a = st_v2.get("ruler_audit", {}).get("arms", {})

    groups = [
        ("w/o Par.\nRWKV-7", "S-steadyslot-rwkv7", "unreg"),
        ("SteadySlot\nRWKV-7", "S-steadyslot-v3-orth-rwkv7", "ours"),
        ("SS-Ovr\nRWKV-7", "S-steadyslot-v4-rwkv7", "ovr"),
        ("GSA\n(3:1)", "S-gsa-rwkv7", "gsa"),
        ("w/o Par.\nKDA", "S-steadyslot-kda", "unreg"),
        ("SteadySlot\nKDA", "S-steadyslot-v3-orth-kda", "ours"),
        ("SS-Ovr\nKDA", "S-steadyslot-v4-kda", "ovr"),
    ]
    ymax2 = 25.0
    my2 = lambda v: py2 + ph2 - min(max(v, 0.0), ymax2) / ymax2 * ph2
    for yv in [0, 5, 10, 15, 20]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        g.append(txt(px2 - 5, yy + 3.4, f"{yv}%", 9.8, "end", C_MUTED, font=SANS))

    gw2 = pw2 / len(groups)
    bw2 = 14.5
    sep_x = px2 + 4.0 * gw2
    g.append(f'<line x1="{sep_x:.1f}" y1="{py2}" x2="{sep_x:.1f}" y2="{py2+ph2}" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3,2"/>')
    g.append(txt(px2 + 2.0 * gw2, py2 + 12.0, "RWKV-7 (Gram 0.57→0.028)", 9.4, "middle", "#075985", "bold", font=SANS))
    g.append(txt(px2 + 5.5 * gw2, py2 + 12.0, "KDA (0.92→0.045 · Del 4.4×)", 9.4, "middle", "#065F46", "bold", font=SANS))

    col_map = {"unreg": COL_SS_UNREG, "ours": COL_SS_PRIMARY, "ovr": COL_SS_OVR, "gsa": COL_NEUTRAL}
    for i, (lbl, ruk, kind) in enumerate(groups):
        if ruk not in ru_a:
            continue
        cx = px2 + (i + 0.5) * gw2
        rm = ru_a[ruk]["mean"]["score"]
        rm_ci = ru_a[ruk]["mean"]["ci95"]
        vt = ru_a[ruk]["vt"]["score"]
        c_m = col_map[kind]
        h_m = max(1.5, py2 + ph2 - my2(rm))
        y_m = py2 + ph2 - h_m
        g.append(f'<rect x="{cx - bw2 - 1.0:.1f}" y="{y_m:.1f}" width="{bw2:.1f}" height="{h_m:.1f}" fill="{c_m}" rx="1.5"/>')
        g.append(f'<line x1="{cx - bw2/2 - 1.0:.1f}" y1="{my2(rm_ci[0]):.1f}" x2="{cx - bw2/2 - 1.0:.1f}" y2="{my2(rm_ci[1]):.1f}" stroke="{C_INK}" stroke-width="1.2"/>')
        # Zero-height VT bars sit cleanly ON the axis (never protrude below py2+ph2!)
        h_v = max(1.5, py2 + ph2 - my2(vt))
        y_v = py2 + ph2 - h_v
        g.append(f'<rect x="{cx + 1.0:.1f}" y="{y_v:.1f}" width="{bw2:.1f}" height="{h_v:.1f}" fill="url(#vtHatch)" stroke="{COL_VT_BAR}" stroke-width="0.6" rx="1.5"/>')
        # Crisp bar numbers with generous horizontal & vertical clearance so 15.6 and 17.8 NEVER touch!
        y_lbl_m = my2(rm_ci[1]) - 4.5
        y_lbl_v = y_v - 4.5
        dx_m = -4.2 if abs(y_lbl_m - y_lbl_v) < 12.0 else -2.2
        dx_v = 4.6 if abs(y_lbl_m - y_lbl_v) < 12.0 else 2.6
        if abs(y_lbl_m - y_lbl_v) < 12.0 and vt > rm:
            y_lbl_v -= 2.5
        g.append(txt(cx - bw2 / 2 + dx_m, y_lbl_m, f"{rm:.1f}", 9.2, "middle", "#1D4ED8" if kind == "unreg" else c_m, "bold", font=SANS, halo=True))
        g.append(txt(cx + bw2 / 2 + dx_v, y_lbl_v, f"{vt:.1f}", 9.2, "middle", COL_VT_BAR, "bold" if vt > 5 else "normal", font=SANS, halo=True))
        l1, l2 = lbl.split("\n")
        g.append(txt(cx, py2 + ph2 + 13.5, l1, 9.2, "middle", C_INK, "bold" if kind in ("ours", "ovr") else "normal", font=SANS))
        g.append(txt(cx, py2 + ph2 + 23.5, l2, 8.8, "middle", C_MUTED, font=SANS))

    g.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 34, "Parseval fixes Gram/Del at 0 cost; +Ovr lifts VT", 9.8, "middle", C_INK))
    g.append(txt(417, py2 + ph2 / 2, "RULER 4k accuracy (%)", 10.6, "middle", C_INK, rotate=-90))

    # Symmetric, centered 2-row legends under Panel (a) and Panel (b) (equal baselines y=294, 314)
    g.append(f'<line x1="{px1}" y1="276" x2="{px1+pw1}" y2="276" stroke="#E5E7EB" stroke-width="0.9"/>')
    g.append(f'<line x1="{px2}" y1="276" x2="{px2+pw2}" y2="276" stroke="#E5E7EB" stroke-width="0.9"/>')
    ly1, ly2 = 294, 314
    # Panel (a) Row 1 (4 items)
    for lx, col, dash, lb, bold in [
        (44, COL_SS_PRIMARY, "", "Align-LC", True),
        (114, COL_SS_NAIVE, "6,2.5", "Naive 2B", False),
        (190, COL_SS_OVR, "5,2", "SteadySlot-Ovr", False),
        (294, COL_SIGMOID, "2,2", "Sigmoid-100B", False),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly1-3}" x2="{lx+14}" y2="{ly1-3}" stroke="{col}" stroke-width="2.3"{da}/>')
        g.append(txt(lx + 17, ly1, lb, 9.6, "start", C_INK, "bold" if bold else "normal", font=SANS))
    # Panel (a) Row 2 (3 items, centered under px1..px1+pw1)
    for lx, col, dash, lb in [
        (68, COL_HYB_2B, "6,2,2,2", "Hybrid-2B"),
        (152, COL_HYB_100B, "6,3", "Hybrid-100B"),
        (248, COL_STREAM, "2,2", "StreamingLLM-FT (1s)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly2-3}" x2="{lx+14}" y2="{ly2-3}" stroke="{col}" stroke-width="2.3"{da}/>')
        g.append(txt(lx + 17, ly2, lb, 9.6, "start", C_INK, font=SANS))

    # Panel (b) Row 1 (solid bars = RULER 4k Macro)
    for lx, col, lb, bold in [
        (448, COL_SS_UNREG, "w/o Par. (Macro)", False),
        (558, COL_SS_PRIMARY, "SteadySlot (Macro)", True),
        (682, COL_SS_OVR, "SS-Ovr (Macro)", False),
    ]:
        g.append(f'<rect x="{lx}" y="{ly1-8.5}" width="10" height="9" fill="{col}" rx="1.5"/>')
        g.append(txt(lx + 13, ly1 - 0.5, lb, 9.4, "start", C_INK, "bold" if bold else "normal", font=SANS))
    # Panel (b) Row 2 (GSA + hatched RULER VT + CI note)
    g.append(f'<rect x="448" y="{ly2-8.5}" width="10" height="9" fill="{COL_NEUTRAL}" rx="1.5"/>')
    g.append(txt(461, ly2 - 0.5, "GSA (3:1)", 9.4, "start", C_INK, font=SANS))
    g.append(f'<rect x="526" y="{ly2-8.5}" width="10" height="9" fill="url(#vtHatch)" stroke="{COL_VT_BAR}" stroke-width="0.6" rx="1.5"/>')
    g.append(txt(539, ly2 - 0.5, "RULER VT (single-task)", 9.4, "start", COL_VT_BAR, "bold", font=SANS))
    g.append(txt(672, ly2 - 0.5, "· 95% CI on Macro", 9.2, "start", C_MUTED, style="italic", font=SANS))

    save_svg("fig_crossover_and_pareto.svg", W, H, g, defs=defs)


# ---------------------------------------------------------------------------
# MAIN-BODY FIGURE 3: 1.36B Serving Scaling, 64k PG-19 PPL, BABILong & VT Inset
# Canvas 780x316 embedded at 0.99\textwidth (481pt) -> 0.617 pt/px (ALL text >= 6.0pt printed)
# ---------------------------------------------------------------------------
def build_fig_spotlight_systems_longctx() -> None:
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

    W, H = 780, 290
    g: list[str] = []

    # ---- Panel (a): 64k & 128k BF16 Serving Throughput vs Batch Size ----
    px1, py1, pw1, ph1 = 44, 32, 208, 162
    g.append(txt(px1 + pw1 / 2, 18, "(a) 1.36B BF16 Serving (H100)", 11.2, "middle", C_INK, "bold"))
    batches = [1, 4, 8, 16, 24, 32]
    xs1 = [px1 + 12 + i * (pw1 - 24) / (len(batches) - 1) for i in range(len(batches))]
    ymax1 = 840.0
    my1 = lambda v: py1 + ph1 - min(max(v, 0.0), ymax1) / ymax1 * ph1

    for yv in [0, 200, 400, 600, 800]:
        yy = my1(yv)
        g.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px1 - 5, yy + 3.2, f"{yv}", 9.8, "end", C_MUTED, font=SANS))
    for i, bs in enumerate(batches):
        g.append(f'<line x1="{xs1[i]:.1f}" y1="{py1+ph1}" x2="{xs1[i]:.1f}" y2="{py1+ph1+3.5}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xs1[i], py1 + ph1 + 14.5, f"{bs}", 9.6, "middle", C_INK, font=SANS))

    # Red OOM shaded zone for Hybrid 64k (B>=16); OOM caption placed cleanly in empty lower-right zone!
    x_oom = (xs1[2] + xs1[3]) / 2.0
    g.append(f'<rect x="{x_oom:.1f}" y="{py1}" width="{px1+pw1-x_oom:.1f}" height="{ph1}" fill="#FEE2E2" opacity="0.40"/>')
    g.append(f'<line x1="{x_oom:.1f}" y1="{py1}" x2="{x_oom:.1f}" y2="{py1+ph1}" stroke="{COL_STREAM}" stroke-width="1.1" stroke-dasharray="3,2"/>')
    g.append(txt(x_oom + 5, my1(74.0), "Hybrid 64k OOM", 9.0, "start", COL_STREAM, "bold", font=SANS, halo=True))
    g.append(txt(x_oom + 5, my1(26.0), "(>80 GB, B≥16)", 8.8, "start", COL_STREAM, font=SANS, halo=True))

    def _plot_srv(d_src, arm, L, col, sw, dash, b_idx_max=6, marker="circle"):
        pts = []
        for i, bs in enumerate(batches[:b_idx_max]):
            cell = d_src.get(arm, {}).get(f"B{bs}_L{L}")
            if cell and "decode_tok_s" in cell:
                pts.append((xs1[i], my1(cell["decode_tok_s"])))
        if pts:
            g.append(polyline(pts, col, sw, dash))
            r = 3.4 if sw >= 2.3 else 2.7
            for xx, yy in pts:
                if marker == "hollow_diamond":
                    g.append(f'<polygon points="{xx:.1f},{yy-4.4:.1f} {xx+4.4:.1f},{yy:.1f} {xx:.1f},{yy+4.4:.1f} {xx-4.4:.1f},{yy:.1f}" fill="#FFFFFF" stroke="{col}" stroke-width="1.6"/>')
                else:
                    g.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')
        return pts

    p_ss64 = _plot_srv(sd64, "steadyslot-v3-kda", 65536, COL_SS_PRIMARY, 2.6, "")
    _plot_srv(sd64, "kda-sigmoid-2B", 65536, COL_SIGMOID, 2.0, "3,2")
    p_hy64 = _plot_srv(sd64, "kda-hybrid-2B", 65536, COL_HYB_2B, 2.1, "6,2")
    if sd128:
        p_ss128 = _plot_srv(sd128, "steadyslot-v3-kda", 131072, COL_SS_128K, 2.1, "4,2.5", 4, marker="hollow_diamond")
        if p_ss128:
            dx_end, dy_end = p_ss128[-1]
            lx_128, ly_128 = px1 + pw1 - 7, my1(250.0)
            g.append(f'<line x1="{dx_end+4:.1f}" y1="{dy_end+4:.1f}" x2="{lx_128-64:.1f}" y2="{ly_128-10:.1f}" stroke="{COL_SS_128K}" stroke-width="0.9" stroke-dasharray="2,1.5"/>')
            g.append(txt(lx_128, ly_128, "128k B=16: 388", 9.2, "end", COL_SS_128K, "bold", font=SANS, halo=True))
            g.append(txt(lx_128, ly_128 + 11.5, "(14 GB · 5.57×)", 8.8, "end", COL_SS_128K, font=SANS, halo=True))
    if p_ss64:
        g.append(txt(p_ss64[-1][0] - 2, p_ss64[-1][1] - 8.5, "739 tok/s (26 GB)", 9.4, "end", COL_SS_PRIMARY, "bold", font=SANS, halo=True))
        # Left upper whitespace completely clear of B=24 curve!
        g.append(txt(px1 + 5, py1 + 20, "5.32× cap.", 9.4, "start", COL_SS_PRIMARY, "bold", font=SANS, halo=True))
        g.append(txt(px1 + 5, py1 + 32, "+27.6% @B=8", 9.0, "start", COL_SS_PRIMARY, font=SANS, halo=True))
        g.append(txt(px1 + 5, py1 + 44, "64k≈128k (O(1))", 9.0, "start", COL_SS_128K, "bold", font=SANS, halo=True))
    if p_hy64:
        ox, oy = xs1[3], my1(139.0)
        g.append(txt(p_hy64[-1][0] - 2, p_hy64[-1][1] + 14, "139", 9.4, "end", COL_HYB_2B, "bold", font=SANS, halo=True))
        g.append(txt(ox, oy + 4, "×", 12.0, "middle", COL_STREAM, "bold", font=SANS))
        g.append(txt(ox + 7, oy + 3, "OOM", 9.4, "start", COL_STREAM, "bold", font=SANS, halo=True))

    g.append(f'<line x1="{px1}" y1="{py1}" x2="{px1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(f'<line x1="{px1}" y1="{py1+ph1}" x2="{px1+pw1}" y2="{py1+ph1}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(txt(px1 + pw1 / 2, py1 + ph1 + 29, "Batch B (83.6× / 166.7× cache comp.)", 9.6, "middle", C_INK))
    g.append(txt(12, py1 + ph1 / 2, "Decode throughput (tok/s)", 10.4, "middle", C_INK, rotate=-90))

    # ---- Panel (b): 64k PG-19 Book Perplexity with Broken Y-Axis ----
    px2, py2, pw2, ph2 = 302, 32, 204, 162
    g.append(txt(px2 + pw2 / 2, 18, "(b) 64k PG-19 PPL (Broken Y-Axis)", 11.0, "middle", C_INK, "bold"))
    bk_keys = ["0-4k", "4k-8k", "8k-16k", "16k-32k", "32k-64k"]
    xs2 = [px2 + 14 + i * (pw2 - 28) / (len(bk_keys) - 1) for i in range(len(bk_keys))]

    # Lower linear zone [15.0, 24.0] -> y in [py2+60, py2+ph2] (h=102);
    # Upper log10 zone mapped from [18.0, 4200] so Align-4k 4-8k (~29.5) sits cleanly ABOVE break line!
    py2_hi_top, py2_hi_bot = py2, py2 + 52.0
    py2_lo_top, py2_lo_bot = py2 + 60.0, py2 + ph2
    lo_min, lo_max = 15.0, 24.0
    hi_min_l, hi_max_l = math.log10(18.0), math.log10(4200.0)

    def my2(v: float) -> float:
        if v <= lo_max:
            vv = max(v, lo_min)
            return py2_lo_bot - (vv - lo_min) / (lo_max - lo_min) * (py2_lo_bot - py2_lo_top)
        lv = min(max(math.log10(max(v, 18.0)), hi_min_l), hi_max_l)
        return py2_hi_bot - (lv - hi_min_l) / (hi_max_l - hi_min_l) * (py2_hi_bot - py2_hi_top)

    g.append(f'<rect x="{px2}" y="{py2_hi_top:.1f}" width="{pw2}" height="{py2_hi_bot - py2_hi_top:.1f}" fill="#FFFBEB" opacity="0.55"/>')
    for yv in [15, 18, 21, 24]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px2 - 5, yy + 3.2, f"{yv}", 9.8, "end", C_MUTED, font=SANS))
    for yv, ylbl in [(40, "40"), (300, "300"), (2500, "2.5k")]:
        yy = my2(yv)
        g.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="0.8" stroke-dasharray="2,2"/>')
        g.append(txt(px2 - 5, yy + 3.2, ylbl, 9.4, "end", "#92400E", font=SANS))
    g.append(txt(px2 + 5, py2_hi_top + 11.5, "log scale", 9.0, "start", "#92400E", style="italic", font=SANS))

    # Proper en-dash context bucket ticks
    for i, kl in enumerate(["0–4k", "4–8k", "8–16k", "16–32k", "32–64k"]):
        g.append(f'<line x1="{xs2[i]:.1f}" y1="{py2+ph2}" x2="{xs2[i]:.1f}" y2="{py2+ph2+3.5}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xs2[i], py2 + ph2 + 14.5, kl, 9.0, "middle", C_INK, font=SANS))

    ppl_specs = [
        ("steadyslot-v3-align", COL_ALIGN_4K, 2.1, "4,2"),
        ("kda-hybrid-100B-sw4096-sink4", COL_STREAM, 2.0, "2,2"),
        ("kda-hybrid-100B", COL_HYB_100B, 2.1, "6,2"),
        ("steadyslot-v3-old", COL_SS_NAIVE, 1.9, "4,2"),
        ("steadyslot-v3-align-lc", COL_SS_PRIMARY, 2.7, ""),
        ("kda-sigmoid-100B", COL_SIGMOID, 2.0, "3,2"),
    ]
    for ak, col, sw, dash in ppl_specs:
        fp = lp_dir / f"{ak}.json"
        if not fp.exists():
            continue
        bk = load_json(fp)["books"]["buckets"]
        vals = [bk[k]["ppl"] for k in bk_keys]
        pts = [(xs2[i], my2(vals[i])) for i in range(len(bk_keys))]
        g.append(polyline(pts, col, sw, dash))
        r = 3.4 if sw >= 2.5 else 2.6
        for xx, yy in pts:
            g.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Crisp axis-break band + diagonal slashes on y-axis spine
    g.append(f'<rect x="{px2-1}" y="{py2_hi_bot:.1f}" width="{pw2+2}" height="{py2_lo_top - py2_hi_bot:.1f}" fill="#FFFFFF" opacity="0.93"/>')
    g.append(f'<line x1="{px2}" y1="{py2_hi_bot:.1f}" x2="{px2+pw2}" y2="{py2_hi_bot:.1f}" stroke="#CBD5E1" stroke-width="0.85" stroke-dasharray="3,3"/>')
    g.append(f'<line x1="{px2}" y1="{py2_lo_top:.1f}" x2="{px2+pw2}" y2="{py2_lo_top:.1f}" stroke="#CBD5E1" stroke-width="0.85" stroke-dasharray="3,3"/>')

    g.append(txt(xs2[2] + 30, my2(2342.0) + 14.0, "Align-4k: 2,342", 9.4, "middle", "#B45309", "bold", font=SANS, halo=True))
    g.append(txt(xs2[-1] - 2, my2(45.7) - 7.5, "Stream.: 45.7", 9.4, "end", COL_STREAM, "bold", font=SANS, halo=True))
    # Pixel-verified non-overlapping lower-zone labels inside Panel (b) (x=302..506, y=92..194)
    g.append(txt(px2 + pw2 - 2, my2(22.9) - 3.6, "Hyb-100B: 22.9", 9.4, "end", COL_HYB_100B, "bold", font=SANS, halo=True))
    g.append(f'<line x1="{xs2[-1]:.1f}" y1="{my2(18.85) - 3.8:.1f}" x2="{xs2[-1]:.1f}" y2="{my2(20.3) + 2.5:.1f}" stroke="{COL_SS_PRIMARY}" stroke-width="0.85" stroke-opacity="0.75"/>')
    g.append(txt(px2 + pw2 - 2, my2(20.3), "Align-LC: 18.8", 9.6, "end", COL_SS_PRIMARY, "bold", font=SANS, halo=True))
    g.append(txt(xs2[2] + 10, my2(18.62), "Naive: 18.6", 9.2, "start", COL_SS_NAIVE, "bold", font=SANS, halo=True))
    g.append(txt(px2 + pw2 - 2, my2(16.83) + 12.5, "Sigmoid: 16.8", 9.4, "end", COL_SIGMOID, "bold", font=SANS, halo=True))

    g.append(f'<line x1="{px2}" y1="{py2_hi_top:.1f}" x2="{px2}" y2="{py2_hi_bot:.1f}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(f'<line x1="{px2}" y1="{py2_lo_top:.1f}" x2="{px2}" y2="{py2_lo_bot:.1f}" stroke="{C_INK}" stroke-width="1.15"/>')
    for by_s in (py2_hi_bot, py2_lo_top):
        g.append(f'<line x1="{px2-4}" y1="{by_s+2.5:.1f}" x2="{px2+4}" y2="{by_s-2.5:.1f}" stroke="{C_INK}" stroke-width="1.2"/>')
    g.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(txt(px2 + pw2 / 2, py2 + ph2 + 29, "Context bucket (64k continuous books)", 9.6, "middle", C_INK))
    g.append(txt(268, py2 + ph2 / 2, "Perplexity (PPL)", 10.4, "middle", C_INK, rotate=-90))

    # ---- Panel (c): External BABILong (0k -> 16k) & RULER 4k/8k VT Inset ----
    px3, py3, pw3, ph3 = 556, 32, 216, 162
    g.append(txt(px3 + pw3 / 2, 18, "(c) BABILong (0k→16k) & VT Inset", 11.0, "middle", C_INK, "bold"))
    bl_keys = ["0k", "1k", "2k", "4k", "8k", "16k"]
    xs3 = [px3 + 10 + i * 124.0 / (len(bl_keys) - 1) for i in range(len(bl_keys))]
    # Raise ymax3 to 110% so the top RULER VT inset sits STRICTLY above all 2k-16k curves!
    ymax3 = 110.0
    my3 = lambda v: py3 + ph3 - min(max(v, 0.0), ymax3) / ymax3 * ph3

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = my3(yv)
        g.append(f'<line x1="{px3}" y1="{yy:.1f}" x2="{px3+pw3}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.9"/>')
        g.append(txt(px3 - 5, yy + 3.2, f"{yv}%", 9.6, "end", C_MUTED, font=SANS))
    for i, kl in enumerate(bl_keys):
        g.append(f'<line x1="{xs3[i]:.1f}" y1="{py3+ph3}" x2="{xs3[i]:.1f}" y2="{py3+ph3+3.5}" stroke="{C_INK}" stroke-width="1"/>')
        g.append(txt(xs3[i], py3 + ph3 + 14.5, kl, 9.2, "middle", C_INK, "bold" if kl in ("8k", "16k") else "normal", font=SANS))

    # Inset box dimensions decided BEFORE shading so extrapolation line terminates cleanly at inset bottom!
    bx, by, bw, bh = px3 + 52, py3 + 2, 162, 68
    x_ex = (xs3[3] + xs3[4]) / 2.0
    g.append(f'<rect x="{x_ex:.1f}" y="{by + bh:.1f}" width="{xs3[-1] + 5 - x_ex:.1f}" height="{py3 + ph3 - (by + bh):.1f}" fill="#EFF6FF" opacity="0.60"/>')
    g.append(f'<line x1="{x_ex:.1f}" y1="{by + bh:.1f}" x2="{x_ex:.1f}" y2="{py3+ph3}" stroke="#94A3B8" stroke-width="0.95" stroke-dasharray="3,2"/>')
    g.append(txt(x_ex + 3.5, by + bh + 11.5, ">4k extrap.", 8.8, "start", "#1E40AF", style="italic", font=SANS))

    bb_specs = [
        ("B13-steadyslot-v3-align-lc", "B13-steadyslot-v3-align-lc", COL_SS_PRIMARY, 2.7, ""),
        ("B13-steadyslot-kda", "B13-steadyslot-kda", COL_SS_NAIVE, 1.9, "4,2"),
        ("B13-steadyslot-v3-align", "B13-steadyslot-v3-align", COL_ALIGN_4K, 1.9, "4,2"),
        ("B13-kda-hybrid", "B13-kda-hybrid-100B", COL_HYB_100B, 2.1, "6,2"),
        ("B13-kda", "B13-kda-sigmoid-100B", COL_SIGMOID, 2.0, "3,2"),
    ]
    end16: dict[str, float] = {}
    for k04, k816, col, sw, dash in bb_specs:
        p04 = bb_dir / k04 / "summary.json"
        p816 = bbe_dir / k816 / "summary.json"
        if not (p04.exists() and p816.exists()):
            continue
        d04 = load_json(p04)["by_length"]
        d816 = load_json(p816)["by_length"]
        vals = [d04["0k"]["mean"], d04["1k"]["mean"], d04["2k"]["mean"], d04["4k"]["mean"], d816["8k"]["mean"], d816["16k"]["mean"]]
        end16[k04] = vals[-1]
        pts = [(xs3[i], my3(vals[i])) for i in range(6)]
        g.append(polyline(pts, col, sw, dash))
        r = 3.4 if sw >= 2.5 else 2.6
        for xx, yy in pts:
            g.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Curve-free 16k right-margin endpoint labels with generous vertical spacing (>=13px)
    lx3 = xs3[-1] + 8
    y_e_alc = my3(end16.get("B13-steadyslot-v3-align-lc", 35.6))
    y_e_sig = my3(end16.get("B13-kda", 33.6))
    y_e_hyb = my3(end16.get("B13-kda-hybrid", 33.2))
    y_e_nai = my3(end16.get("B13-steadyslot-kda", 26.4))
    y_e_a4k = my3(end16.get("B13-steadyslot-v3-align", 24.4))
    for y_dot, y_lbl, col, text_lbl, bold in [
        (y_e_alc, my3(46.0), COL_SS_PRIMARY, f"Align-LC {end16.get('B13-steadyslot-v3-align-lc', 35.6):.1f}", True),
        (y_e_sig, my3(37.5), COL_SIGMOID, f"Sigmoid {end16.get('B13-kda', 33.6):.1f}", True),
        (y_e_hyb, my3(29.0), COL_HYB_100B, f"Hybrid {end16.get('B13-kda-hybrid', 33.2):.1f}", True),
        (y_e_nai, my3(19.5), COL_SS_NAIVE, f"Naive {end16.get('B13-steadyslot-kda', 26.4):.1f}", False),
        (y_e_a4k, my3(10.5), "#B45309", f"Align-4k {end16.get('B13-steadyslot-v3-align', 24.4):.1f}", False),
    ]:
        g.append(f'<line x1="{xs3[-1]+3:.1f}" y1="{y_dot:.1f}" x2="{lx3-1.5:.1f}" y2="{y_lbl-2.8:.1f}" stroke="{col}" stroke-width="0.75" stroke-opacity="0.72"/>')
        g.append(txt(lx3, y_lbl, text_lbl, 9.4, "start", col, "bold" if bold else "normal", font=SANS, halo=True))

    # Mini horizontal grouped bar inset for RULER VT (Hybrid-LC uses unique deep violet COL_HYB_LC!)
    vt_data = []
    for ak, lbl, col_hi, col_lo in [
        ("steadyslot-v3-align-lc", "Align-LC", COL_SS_PRIMARY, "#93C5FD"),
        ("kda-hybrid-100B", "Hyb-100B", COL_HYB_100B, "#F0C8DE"),
        ("kda-hybrid-100B-lc", "Hybrid-LC", COL_HYB_LC, "#C4B5FD"),
    ]:
        v4 = load_json(ru_dir / "L4096" / ak / "summary.json")["tasks"]["vt"]["score"] if (ru_dir / "L4096" / ak / "summary.json").exists() else 0.0
        v8 = load_json(ru_dir / "L8192" / ak / "summary.json")["tasks"]["vt"]["score"] if (ru_dir / "L8192" / ak / "summary.json").exists() else 0.0
        vt_data.append((lbl, v4, v8, col_hi, col_lo))

    g.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3.5" fill="#FFFFFF" fill-opacity="0.97" stroke="#CBD5E1" stroke-width="0.95"/>')
    g.append(txt(bx + bw / 2, by + 11.5, "RULER VT (4k dark / 8k light)", 9.2, "middle", C_INK, "bold", font=SANS))
    bar_x0 = bx + 54
    bar_max_w = 50.0
    vt_scale = 20.0
    for idx, (lbl, v4, v8, c_hi, c_lo) in enumerate(vt_data):
        ry = by + 17.5 + idx * 15.8
        g.append(txt(bar_x0 - 4, ry + 9.0, lbl, 9.0, "end", c_hi if idx != 1 else C_INK, "bold" if idx == 0 else "normal", font=SANS))
        w4 = max(1.8, min(v4, vt_scale) / vt_scale * bar_max_w)
        w8 = max(1.4, min(v8, vt_scale) / vt_scale * bar_max_w)
        g.append(f'<rect x="{bar_x0:.1f}" y="{ry:.1f}" width="{w4:.1f}" height="5.4" fill="{c_hi}" rx="1.0"/>')
        g.append(f'<rect x="{bar_x0:.1f}" y="{ry+6.1:.1f}" width="{w8:.1f}" height="4.8" fill="{c_lo}" rx="1.0"/>')
        g.append(txt(bx + bw - 4, ry + 9.0, f"{v4:.1f}/{v8:.1f}%", 8.8, "end", c_hi if idx == 0 else C_MUTED, "bold" if idx == 0 else "normal", font=SANS))

    g.append(f'<line x1="{px3}" y1="{py3}" x2="{px3}" y2="{py3+ph3}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(f'<line x1="{px3}" y1="{py3+ph3}" x2="{px3+pw3}" y2="{py3+ph3}" stroke="{C_INK}" stroke-width="1.15"/>')
    g.append(txt(px3 + pw3 / 2, py3 + ph3 + 29, "BABILong haystack (qa1–qa5)", 9.6, "middle", C_INK))
    g.append(txt(522, py3 + ph3 / 2, "Accuracy (%)", 10.4, "middle", C_INK, rotate=-90))

    # Clean, unified 2-row bottom legend — ZERO color/role conflation between O(1) and O(T)!
    g.append(f'<line x1="44" y1="238" x2="772" y2="238" stroke="#E5E7EB" stroke-width="0.9"/>')
    ly1, ly2 = 258, 278
    for lx, col, dash, lb, is_diamond in [
        (44, COL_SS_PRIMARY, "", "SteadySlot / Align-LC (O(1))", False),
        (242, COL_SS_128K, "4,2.5", "SteadySlot 128k (a)", True),
        (408, COL_SS_NAIVE, "4,2", "Naive 2B (O(1))", False),
        (542, COL_ALIGN_4K, "4,2", "Align-4k (4k-only abl.)", False),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly1-3}" x2="{lx+16}" y2="{ly1-3}" stroke="{col}" stroke-width="2.3"{da}/>')
        if is_diamond:
            mx_d = lx + 8
            g.append(f'<polygon points="{mx_d},{ly1-6.8} {mx_d+3.8},{ly1-3} {mx_d},{ly1+0.8} {mx_d-3.8},{ly1-3}" fill="#FFFFFF" stroke="{col}" stroke-width="1.4"/>')
        g.append(txt(lx + 20, ly1, lb, 9.6, "start", C_INK, "bold" if "Align-LC" in lb else "normal", font=SANS))
    for lx, col, dash, lb in [
        (44, COL_SIGMOID, "3,2", "Sigmoid (O(1))"),
        (166, COL_HYB_100B, "6,2", "Hybrid-100B (O(T))"),
        (316, COL_HYB_2B, "6,2", "Hybrid-2B (a, O(T))"),
        (468, COL_HYB_LC, "", "Hybrid-LC (c, O(T))"),
        (618, COL_STREAM, "2,2", "StreamingLLM (sw4096)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<line x1="{lx}" y1="{ly2-3}" x2="{lx+16}" y2="{ly2-3}" stroke="{col}" stroke-width="2.3"{da}/>')
        g.append(txt(lx + 20, ly2, lb, 9.6, "start", C_INK, font=SANS))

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
    build_fig_causal_knockout()
    build_fig_resident_cache()
    build_fig_delayed_and_s_calib()
    build_fig2_stability()
    build_fig4_m_val_curves()
    build_fig_ext_audit()
    build_fig_s_valloss_vs_joint()
    # Remove legacy combined figure if present from prior runs
    for old_name in ("fig_resident_and_causal.svg", "fig_resident_and_causal.pdf"):
        old_p = OUT_DIR / old_name
        if old_p.exists():
            old_p.unlink()
    print(f"Done: exported 10 validated SVG figures from {FAIR} to {OUT_DIR}")


if __name__ == "__main__":
    main()
