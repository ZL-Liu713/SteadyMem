#!/usr/bin/env python3
"""Prepare and freeze deterministic local evaluation slices for 2025-2026 public benchmarks.

Benchmarks (zero retraining, zero leakage, exact official data & metrics):
  1. MemoryAgentBench Conflict_Resolution (Hu et al., ICLR 2026; ai-hyz/MemoryAgentBench):
     factconsolidation_sh_6k (100 Qs) + factconsolidation_mh_6k (100 Qs) = 200 Qs (~7.9k ctx tok).
  2. NoLiMa (Modarressi et al., ICML 2025; amodaresi/NoLiMa):
     Official needle_set.json (10 templates, 32 one-hop pairs) x 5 depths (0.1..0.9) x 5 lengths
     (base=256, 1024, 2048, 4096, 8192) using official rand_book_1..3.txt newline-boundary placement.
  3. LongBench-v2 (Bai et al., ACL 2025; zai-org/LongBench-v2):
     All 180 'short' 4-way MCQ items across 6 real-world domains, middle-truncated at 16,384 ctx tokens
     following official THUDM/LongBench pred.py protocol.
  4. OpenAI MRCR (OpenAI, 2025; openai/mrcr):
     All 211 items with tokenized prompt <= 8,192 tokens across 2/4/8 needles, with exact candidate
     needle extraction for both official generative SequenceMatcher and n_needles-way ordinal retrieval.

Run once on CPU (CUDA_VISIBLE_DEVICES=''):
    CUDA_VISIBLE_DEVICES='' .venv/bin/python -u scripts/fair/prepare_bench_2025_2026.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "fair" / "data" / "bench2026"
NOLIMA_DIR = OUT_DIR / "nolima"
TOK_PATH = ROOT / "models" / "KDA-Sigmoid-1.3B-100B"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def prepare_memoryagentbench(tok) -> dict:
    print("=== Preparing MemoryAgentBench Conflict_Resolution ===", flush=True)
    ds = load_dataset("ai-hyz/MemoryAgentBench", split="Conflict_Resolution")
    rows = []
    by_src = Counter()
    for row in ds:
        src = row["metadata"].get("source", "")
        if src not in ("factconsolidation_sh_6k", "factconsolidation_mh_6k"):
            continue
        ctx = row["context"]
        ctx_tok = len(tok.encode(ctx, add_special_tokens=False))
        qa_ids = row["metadata"].get("qa_pair_ids") or [f"{src}_no{i}" for i in range(len(row["questions"]))]
        # Parse numbered facts to check whether gold answer appears and locate earlier conflicting facts
        fact_lines = []
        for line in ctx.splitlines():
            m = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
            if m:
                fact_lines.append((int(m.group(1)), m.group(2).strip()))

        for qi, (q, ans_list, qid) in enumerate(zip(row["questions"], row["answers"], qa_ids)):
            # Detect exact (stale -> updated) conflict pairs on single-hop facts
            q_words = set(re.findall(r"[a-z0-9]{3,}", q.lower())) - {
                "what", "which", "where", "when", "who", "the", "was", "were",
                "are", "does", "did", "for", "with", "from", "that", "this", "name", "current",
            }
            conflict_pair = None
            if "_sh_" in src:
                for ans in ans_list:
                    suf = " " + ans.strip() + "."
                    cands = []
                    for fi, ft in fact_lines:
                        if ft.lower().endswith(suf.lower()):
                            stem = ft[:-len(suf)].strip()
                            s_words = set(re.findall(r"[a-z0-9]{3,}", stem.lower()))
                            if len(q_words & s_words) >= 1:
                                cands.append((fi, ft, stem))
                    if not cands:
                        continue
                    last_i, _, stem = cands[-1]
                    earlier = []
                    for fi, ft in fact_lines:
                        if fi < last_i and ft.startswith(stem + " ") and ft.endswith("."):
                            old_v = ft[len(stem) + 1:-1].strip()
                            if old_v.lower() != ans.strip().lower():
                                earlier.append((fi, old_v))
                    if earlier:
                        conflict_pair = {
                            "stem": stem,
                            "stale_idx": earlier[-1][0],
                            "stale_answer": earlier[-1][1],
                            "updated_idx": last_i,
                            "updated_answer": ans.strip(),
                        }
                        break

            rows.append({
                "id": qid,
                "source": src,
                "hop": "single_hop" if "_sh_" in src else "multi_hop",
                "context": ctx,
                "context_tokens": ctx_tok,
                "question": q.strip(),
                "answers": list(ans_list),
                "conflict_pair": conflict_pair,
            })
            by_src[src] += 1

    out_path = OUT_DIR / "memoryagentbench_cr.jsonl"
    digest = write_jsonl(out_path, rows)
    print(f"  Saved {len(rows)} rows to {out_path} ({dict(by_src)})", flush=True)
    return {"file": out_path.name, "n": len(rows), "by_source": dict(by_src), "sha256": digest}


class SimpleBookHaystack:
    """Exact newline-boundary needle placement matching adobe-research/NoLiMa data/book_haystack.py."""

    def __init__(self, text: str, tok):
        self.tok = tok
        self.ids = tok.encode(text, add_special_tokens=False)
        # Identify token indices whose decoded piece contains a newline
        self.nl_pos = [0]
        for i, tid in enumerate(self.ids):
            piece = tok.decode([tid], skip_special_tokens=False)
            if "\n" in piece:
                self.nl_pos.append(i)
        self.nl_pos = np.array(self.nl_pos, dtype=np.int64)

    def place(self, needle: str, context_length: int, depth: float, shift: int = 0) -> str:
        delta = (self.nl_pos - shift) / (context_length + 1) - depth
        delta = np.where(delta < 0, np.inf, delta)
        closest = int(np.argmin(delta))
        start = int(self.nl_pos[closest] - int(np.round(context_length * depth)))
        if start < 0:
            start = 0
        end = start + context_length
        if end > len(self.ids):
            end = len(self.ids)
            start = max(0, end - context_length)
        split_idx = int(self.nl_pos[closest]) + 1
        split_idx = max(start, min(end, split_idx))
        pre = self.tok.decode(self.ids[start:split_idx], skip_special_tokens=True)
        nl = pre.rfind("\n")
        if nl > 0:
            pre = pre[:nl]
        post = self.tok.decode(self.ids[split_idx:end], skip_special_tokens=True)
        return pre + " " + needle + "\n" + post


def prepare_nolima(tok) -> dict:
    print("=== Preparing NoLiMa (ICML 2025) ===", flush=True)
    needle_path = NOLIMA_DIR / "needlesets" / "needle_set.json"
    needle_set = json.loads(needle_path.read_text(encoding="utf-8"))
    books = []
    for bi in (1, 2, 3):
        p = NOLIMA_DIR / "haystack" / f"rand_book_{bi}.txt"
        books.append((p.stem, SimpleBookHaystack(p.read_text(encoding="utf-8"), tok)))

    lengths = [256, 1024, 2048, 4096, 8192]
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    rng = random.Random(20261210)
    rows = []
    by_len = Counter()

    # Build canonical 1-hop test list from official needle_set.json
    base_tests = []
    for cfg in needle_set:
        exp_id = cfg["id"]
        q_tmpl = cfg["questions"]["onehop"]
        chars = list(cfg["character_set"])
        for tid, tdata in cfg["tests"].items():
            args = tdata["input_args"]
            needle_t = cfg["needle"]
            q_text = q_tmpl
            for idx, arg in enumerate(args):
                ph = "{" + str(idx + 1) + "}"
                needle_t = needle_t.replace(ph, arg)
                q_text = q_text.replace(ph, arg)
            base_tests.append({
                "exp_id": exp_id,
                "test_id": tid,
                "reasoning_type": cfg.get("reasoning_type", ""),
                "needle_template": needle_t,
                "question": q_text,
                "character_set": chars,
            })

    for L in lengths:
        for t_idx, bt in enumerate(base_tests):
            book_name, bh = books[t_idx % len(books)]
            for d_idx, depth in enumerate(depths):
                char = rng.choice(bt["character_set"])
                needle = bt["needle_template"].replace("{CHAR}", char)
                # Slight deterministic shift per test so haystack passages vary across items
                shift = (t_idx * 509 + d_idx * 173) % 4000
                haystack = bh.place(needle, context_length=L, depth=depth, shift=shift)
                rows.append({
                    "id": f"nolima_{L}_{bt['exp_id']}_{bt['test_id']}_d{int(depth*100)}",
                    "context_length": L,
                    "depth": depth,
                    "book": book_name,
                    "exp_id": bt["exp_id"],
                    "test_id": bt["test_id"],
                    "reasoning_type": bt["reasoning_type"],
                    "needle": needle,
                    "haystack": haystack,
                    "question": bt["question"],
                    "gold_char": char,
                    "character_set": bt["character_set"],
                })
                by_len[L] += 1

    out_path = OUT_DIR / "nolima.jsonl"
    digest = write_jsonl(out_path, rows)
    print(f"  Saved {len(rows)} rows to {out_path} ({dict(by_len)})", flush=True)
    return {"file": out_path.name, "n": len(rows), "n_base_tests": len(base_tests), "by_length": dict(by_len), "sha256": digest}


def prepare_longbench_v2(tok, max_ctx_tokens: int = 16000) -> dict:
    print("=== Preparing LongBench-v2 short (ACL 2025) ===", flush=True)
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    rows = []
    by_domain = Counter()
    n_untrunc = 0
    for r in ds:
        if r["length"] != "short":
            continue
        ids = tok.encode(r["context"].strip(), add_special_tokens=False)
        orig_len = len(ids)
        truncated = orig_len > max_ctx_tokens
        if truncated:
            half = max_ctx_tokens // 2
            ids = ids[:half] + ids[-half:]
            ctx_text = tok.decode(ids, skip_special_tokens=True)
        else:
            n_untrunc += 1
            ctx_text = r["context"].strip()
        rows.append({
            "id": r["_id"],
            "domain": r["domain"],
            "sub_domain": r["sub_domain"],
            "difficulty": r["difficulty"],
            "length": r["length"],
            "orig_tokens": orig_len,
            "ctx_tokens": len(ids),
            "truncated": truncated,
            "context": ctx_text,
            "question": r["question"].strip(),
            "choice_A": r["choice_A"].strip(),
            "choice_B": r["choice_B"].strip(),
            "choice_C": r["choice_C"].strip(),
            "choice_D": r["choice_D"].strip(),
            "answer": r["answer"].strip(),
        })
        by_domain[r["domain"]] += 1

    out_path = OUT_DIR / "longbench_v2.jsonl"
    digest = write_jsonl(out_path, rows)
    print(f"  Saved {len(rows)} rows (untruncated={n_untrunc}) to {out_path} ({dict(by_domain)})", flush=True)
    return {
        "file": out_path.name,
        "n": len(rows),
        "max_ctx_tokens": max_ctx_tokens,
        "n_untruncated": n_untrunc,
        "by_domain": dict(by_domain),
        "sha256": digest,
    }


def prepare_mrcr(tok, max_prompt_tokens: int = 8192) -> dict:
    print("=== Preparing OpenAI MRCR (<= 8192 tok) ===", flush=True)
    ds = load_dataset("openai/mrcr", split="train")
    rows = []
    by_needles = Counter()
    exact_cand_hits = 0

    for idx, r in enumerate(ds):
        if r["n_chars"] > 40000:
            continue
        msgs = json.loads(r["prompt"])
        prompt_text = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in msgs)
        ptok = len(tok.encode(prompt_text, add_special_tokens=False))
        if ptok > max_prompt_tokens:
            continue

        prefix = r["random_string_to_prepend"]
        gold_body = r["answer"].removeprefix(prefix)

        # Locate exact gold assistant message directly (100% robust to msgs[0] offset)
        gold_mi = next(
            (mi for mi, m in enumerate(msgs) if m["role"] == "assistant" and m["content"].strip() == gold_body.strip()),
            -1,
        )
        assert gold_mi >= 1, f"Gold assistant message not found for mrcr idx={idx}"
        target_user = msgs[gold_mi - 1]["content"].strip().lower()
        cands = []
        gold_cand_idx = -1
        for mi in range(1, len(msgs) - 1):
            if msgs[mi]["role"] == "assistant" and msgs[mi - 1]["role"] == "user":
                if msgs[mi - 1]["content"].strip().lower() == target_user:
                    if mi == gold_mi:
                        gold_cand_idx = len(cands)
                    cands.append(msgs[mi]["content"])

        if len(cands) == int(r["n_needles"]) and gold_cand_idx >= 0:
            exact_cand_hits += 1

        rows.append({
            "id": f"mrcr_{idx}_n{r['n_needles']}",
            "n_needles": int(r["n_needles"]),
            "n_chars": int(r["n_chars"]),
            "prompt_tokens": ptok,
            "prompt_text": prompt_text,
            "random_string_to_prepend": prefix,
            "answer": r["answer"],
            "answer_body": gold_body,
            "candidates": cands,
            "gold_cand_idx": gold_cand_idx,
            "exact_n_needles_match": (len(cands) == int(r["n_needles"]) and gold_cand_idx >= 0),
        })
        by_needles[int(r["n_needles"])] += 1

    out_path = OUT_DIR / "mrcr.jsonl"
    digest = write_jsonl(out_path, rows)
    print(f"  Saved {len(rows)} rows (exact_cand_match={exact_cand_hits}/{len(rows)}) to {out_path} ({dict(by_needles)})", flush=True)
    return {
        "file": out_path.name,
        "n": len(rows),
        "max_prompt_tokens": max_prompt_tokens,
        "exact_cand_match": exact_cand_hits,
        "by_needles": dict(by_needles),
        "sha256": digest,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH))
    manifest = {
        "tokenizer": str(TOK_PATH.relative_to(ROOT)),
        "benchmarks": {
            "memoryagentbench_cr": prepare_memoryagentbench(tok),
            "nolima": prepare_nolima(tok),
            "longbench_v2": prepare_longbench_v2(tok, max_ctx_tokens=16000),
            "mrcr": prepare_mrcr(tok, max_prompt_tokens=8192),
        },
    }
    mpath = OUT_DIR / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== DONE! Manifest written to", mpath, "===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
