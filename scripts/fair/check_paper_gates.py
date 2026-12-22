#!/usr/bin/env python3
"""Automated ICML 2027 submission gate verifier for paper/icml2027/main.pdf.

Checks every hard formatting, statistical, citation, and double-blind gate:
  1. Main body strictly <= 8.0 pages (Impact Statement begins on or before page 9,
     and Section 8 Conclusion ends on or before page 8).
  2. Zero undefined references (`??` or LaTeX warnings), zero undefined citations.
  3. 100% BibTeX closure (0 uncited entries, 0 missing entries).
  4. Zero p-values > 1.0 and zero NaN across all generated `.tex` tables.
  5. Zero non-ASCII characters and zero double-blind / infrastructure leaks in `.tex`.
  6. Zero Overfull hbox/vbox > 10pt in `main.log` (when present).

Usage:
    python3 scripts/fair/check_paper_gates.py [--paper-dir paper/icml2027]
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", type=Path, default=ROOT / "paper" / "icml2027")
    ap.add_argument("--max-main-pages", type=int, default=8)
    args = ap.parse_args()

    pdir = args.paper_dir
    tex_path = pdir / "main.tex"
    bib_path = pdir / "references.bib"
    pdf_path = pdir / "main.pdf"
    log_path = pdir / "main.log"
    tab_dir = pdir / "tables"

    failures: list[str] = []

    # 1. BibTeX closure
    bib_txt = bib_path.read_text(encoding="utf-8")
    tex_txt = tex_path.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited_keys = {
        k.strip()
        for m in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", tex_txt)
        for k in m.group(1).split(",")
    }
    uncited = sorted(bib_keys - cited_keys)
    missing = sorted(cited_keys - bib_keys)
    print(f"[Gate 1] BibTeX closure: {len(cited_keys)}/{len(bib_keys)} cited (uncited={len(uncited)}, missing={len(missing)})")
    if uncited:
        failures.append(f"Uncited BibTeX keys: {uncited}")
    if missing:
        failures.append(f"Missing BibTeX keys: {missing}")

    # 2. ASCII & double-blind hygiene across main.tex + all tables (patterns split to avoid self-matching)
    leak_terms = [
        "liuzhong" + "lie",
        "byte" + "dance",
        "fdbd:[0-9a-f:]+",
        "/mnt/" + "bn/",
        "junt" + "ing",
        "ZL-" + "Liu",
        "lark" + "office",
    ]
    leak_re = re.compile("|".join(leak_terms), re.IGNORECASE)
    all_tex = [tex_path] + sorted(tab_dir.glob("*.tex"))
    non_ascii_hits = []
    leak_hits = []
    p_gt_1_hits = []
    nan_hits = []
    for fp in all_tex:
        txt = fp.read_text(encoding="utf-8")
        for i, ln in enumerate(txt.splitlines(), 1):
            for ch in ln:
                if ord(ch) > 127:
                    non_ascii_hits.append(f"{fp.name}:{i}:{repr(ch)}")
                    break
        for m in leak_re.finditer(txt):
            leak_hits.append(f"{fp.name}:{m.group(0)}")
        if fp.parent == tab_dir:
            for m in re.finditer(r"p\s*(?:_\{[^}]*\})?\s*(?:\{\s*=\s*\}|=)\s*([0-9]+\.[0-9]+)", txt):
                if float(m.group(1)) > 1.0 + 1e-9:
                    p_gt_1_hits.append(f"{fp.name}:{m.group(0)}")
            if re.search(r"\bnan\b", txt, re.IGNORECASE):
                nan_hits.append(fp.name)
    print(f"[Gate 2] Hygiene ({len(all_tex)} tex files): non_ascii={len(non_ascii_hits)}, leaks={len(leak_hits)}, p>1={len(p_gt_1_hits)}, nan={len(nan_hits)}")
    if non_ascii_hits:
        failures.append(f"Non-ASCII: {non_ascii_hits[:5]}")
    if leak_hits:
        failures.append(f"Double-blind leaks: {leak_hits[:5]}")
    if p_gt_1_hits:
        failures.append(f"p > 1.0 in tables: {p_gt_1_hits}")
    if nan_hits:
        failures.append(f"NaN in tables: {nan_hits}")

    # 3. LaTeX log check (if present)
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        undef_refs = re.findall(r"LaTeX Warning: Reference `([^']+)' .* undefined", log_txt)
        undef_cites = re.findall(r"Citation `([^']+)' .* undefined", log_txt)
        ov_h = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt", log_txt) if float(x) > 10.0]
        ov_v = [float(x) for x in re.findall(r"Overfull \\vbox \(([0-9.]+)pt", log_txt) if float(x) > 10.0]
        print(f"[Gate 3] LaTeX log: undef_refs={len(undef_refs)}, undef_cites={len(undef_cites)}, overfull_h>10pt={len(ov_h)}, overfull_v>10pt={len(ov_v)}")
        if undef_refs:
            failures.append(f"Undefined refs: {undef_refs[:10]}")
        if undef_cites:
            failures.append(f"Undefined cites: {undef_cites[:10]}")
        if ov_h or ov_v:
            failures.append(f"Overfull boxes >10pt: h={ov_h}, v={ov_v}")
    else:
        print("[Gate 3] main.log not present (skipping log check)")

    # 4. PDF page-limit & `??` verification
    if not pdf_path.exists():
        failures.append(f"Missing PDF: {pdf_path}")
    else:
        try:
            logging.getLogger("pypdf").setLevel(logging.ERROR)
            from pypdf import PdfReader
        except ImportError:
            sys.path.insert(0, "/tmp/icml_tools/pydeps")
            logging.getLogger("pypdf").setLevel(logging.ERROR)
            from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        qq_pages = []
        concl_page = None
        impact_page = None
        refs_page = None
        for idx, page in enumerate(reader.pages, 1):
            t = page.extract_text() or ""
            if "??" in t:
                qq_pages.append(idx)
            if "Conclusion." in t or "Limitations and Conclusion" in t:
                concl_page = idx
            if "Impact Statement" in t and impact_page is None:
                impact_page = idx
            if "References" in t and refs_page is None and idx >= 7:
                refs_page = idx
        # Main body strictly <= 8 pages means Impact Statement starts on page <= 9 AND
        # the body of Conclusion ends on page <= 8 (so no main-body text on page 9 before Impact Statement).
        main_ok = True
        if impact_page is None:
            main_ok = False
            failures.append("Could not locate Impact Statement in main.pdf")
        elif impact_page > args.max_main_pages + 1:
            main_ok = False
            failures.append(f"Impact Statement starts on page {impact_page} (> {args.max_main_pages + 1})")
        elif impact_page == args.max_main_pages + 1:
            # Verify Impact Statement is right at the top of page 9 (no main body lines before it)
            p9_txt = reader.pages[args.max_main_pages].extract_text() or ""
            pos = p9_txt.find("Impact Statement")
            # Strip running header / line numbers (<= 160 chars)
            pre = re.sub(r"[\s0-9]+", "", p9_txt[:pos])
            pre = pre.replace("SteadySlot:CompetitiveSlotMemory", "").replace("TitleSuppressedDuetoExcessiveSize", "")
            if len(pre) > 20:
                main_ok = False
                failures.append(f"Main-body text spills onto page {impact_page} before Impact Statement: {pre[:80]!r}")
        print(
            f"[Gate 4] PDF ({total_pages}p): concl_page={concl_page}, impact_page={impact_page}, "
            f"refs_page={refs_page}, qq_pages={qq_pages}, main_body_<=_{args.max_main_pages}p={main_ok}"
        )
        if qq_pages:
            failures.append(f"Unresolved '??' on PDF pages: {qq_pages}")

    if failures:
        print("\nGATE CHECK FAILED:")
        for f in failures:
            print("  FAIL:", f)
        raise SystemExit(1)
    print("\nALL ICML 2027 PAPER GATES PASSED!")


if __name__ == "__main__":
    main()
