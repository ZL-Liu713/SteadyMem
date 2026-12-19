#!/usr/bin/env python3
"""Unified 2025-2026 Public Long-Context & Memory Benchmark Suite (Zero Retraining).

Evaluates any pretrained SteadyMem / FLA / Mamba / Hybrid checkpoint on 4 widely adopted
2025-2026 public benchmarks prepared by scripts/fair/prepare_bench_2025_2026.py:

  1. MemoryAgentBench Conflict_Resolution (Hu et al., ICLR 2026; ai-hyz/MemoryAgentBench)
     - factconsolidation_sh_6k (100 Qs) + factconsolidation_mh_6k (100 Qs), ~7.9k ctx tokens
     - Official SubEM, EM, F1 + verified 75-pair conflict update-vs-stale preference accuracy

  2. NoLiMa (Modarressi et al., ICML 2025; amodaresi/NoLiMa)
     - Non-literal associative NIAH across 256 (base), 1024, 2048, 4096, 8192 tokens (800 cases)
     - Official generative `contains` accuracy + official 10-character forced-choice log-likelihood (MC-10)

  3. LongBench-v2 (Bai et al., ACL 2025; zai-org/LongBench-v2)
     - All 180 'short' 4-way MCQ items across 6 domains (official middle-truncation at 16k tokens)
     - Exact 4-way letter log-likelihood (`letter_acc`) + length-normalized choice-text
       log-likelihood (`choice_norm_acc`, identical to lm-eval acc_norm)

  4. OpenAI MRCR (OpenAI, 2025; openai/mrcr)
     - All 211 items <= 8,192 tokens across 2 / 4 / 8 needles
     - Official prefix-gated SequenceMatcher (`mrcr_official`), un-gated `seqmatch_raw`, and
       exact n_needles-way ordinal discriminative retrieval (`needle_mc_acc`)

All models run through `steadymem.fair.evaluate.load(..., dtype=torch.float32)` for complete
parity with E1/E3/E4/E5/E6. Both single-token and multi-token cached continuation scoring are
parity-verified at runtime (< 5e-3 mean per-token logprob diff across chunk boundaries), with
automatic exact full-forward fallback for architectures whose cache only supports T=1 steps.
"""
from __future__ import annotations

import os

# Avoid repeated torch._dynamo recompilations across variable prompt lengths while keeping all
# Triton/CUDA chunk & recurrent kernels enabled at full native speed.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import inspect
import json
import re
import string
import sys
import time
import warnings
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=RuntimeWarning)

import torch
import torch.nn.functional as F

# Strip sequence-length-dependent keys ('NB', 'T') from Triton autotuners so variable-length
# evaluation prompts reuse the once-tuned H100 kernel config instead of re-benchmarking on every T.
try:
    import triton.runtime.autotuner as _triton_at
    _orig_at_init = _triton_at.Autotuner.__init__

    def _patched_at_init(self, fn, arg_names, configs, key, *args, **kwargs):
        if isinstance(key, (list, tuple)):
            key = [k for k in key if k not in ("NB", "T")]
        return _orig_at_init(self, fn, arg_names, configs, key, *args, **kwargs)

    _triton_at.Autotuner.__init__ = _patched_at_init
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "runs" / "fair" / "data" / "bench2026"
TOK_PATH = ROOT / "models" / "KDA-Sigmoid-1.3B-100B"


# ---------------------------------------------------------------------
# Official MemoryAgentBench normalization & metrics (eval_other_utils.py)
# ---------------------------------------------------------------------
def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1_score(pred: str, gold: str) -> float:
    np_ = normalize_answer(pred)
    ng = normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (np_ in special or ng in special) and np_ != ng:
        return 0.0
    pt, gt = np_.split(), ng.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt)
    return 2.0 * p * r / (p + r)


def sub_em_score(pred: str, gold: str) -> float:
    ng = normalize_answer(gold)
    return 1.0 if (ng and ng in normalize_answer(pred)) else 0.0


def em_score(pred: str, gold: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(gold) else 0.0


def metric_max_over_golds(fn, pred: str, golds: list[str]) -> float:
    return max((fn(pred, g) for g in golds), default=0.0)


# ---------------------------------------------------------------------
# Safe cache cloning & continuation log-likelihood helpers
# ---------------------------------------------------------------------
def clone_cache(obj: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Deep-clone nested cache structures, cloning every torch.Tensor independently."""
    if _memo is None:
        _memo = {}
    oid = id(obj)
    if oid in _memo:
        return _memo[oid]
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if torch.is_tensor(obj):
        t = obj.detach().clone()
        _memo[oid] = t
        return t
    if isinstance(obj, list):
        out = []
        _memo[oid] = out
        out.extend(clone_cache(x, _memo) for x in obj)
        return out
    if isinstance(obj, tuple):
        out = tuple(clone_cache(x, _memo) for x in obj)
        _memo[oid] = out
        return out
    if isinstance(obj, dict):
        out = {}
        _memo[oid] = out
        for k, v in obj.items():
            out[k] = clone_cache(v, _memo)
        return out
    cls = obj.__class__
    out = cls.__new__(cls)
    _memo[oid] = out
    if hasattr(obj, "__dict__"):
        for k, v in obj.__dict__.items():
            setattr(out, k, clone_cache(v, _memo))
    if hasattr(cls, "__slots__"):
        slots = cls.__slots__ if isinstance(cls.__slots__, (list, tuple)) else (cls.__slots__,)
        for s in slots:
            if s != "__dict__" and hasattr(obj, s):
                setattr(out, s, clone_cache(getattr(obj, s), _memo))
    return out


class EvalRunner:
    def __init__(self, model, tok, device: str = "cuda"):
        self.model = model
        self.tok = tok
        self.device = device
        self.has_ltk = "logits_to_keep" in inspect.signature(model.forward).parameters
        self.can_step_cache, self.can_multi_cache = self._verify_cache_modes()
        print(
            f"[EvalRunner] logits_to_keep={self.has_ltk} "
            f"can_step_cache={self.can_step_cache} can_multi_cache={self.can_multi_cache}",
            flush=True,
        )

    @staticmethod
    def _seq_logprob_from_logits(logits: torch.Tensor, target_ids: torch.Tensor) -> float:
        lp = F.log_softmax(logits.float(), dim=-1)
        gathered = lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        return float(gathered.sum().item())

    @torch.no_grad()
    def _verify_cache_modes(self) -> tuple[bool, bool]:
        """Verify 1-token step and multi-token continuation against exact full-sequence forward."""
        step_ok, multi_ok = False, False
        g = torch.Generator(device="cpu").manual_seed(123)
        prefix = torch.randint(10, 2000, (1, 260), generator=g).to(self.device)
        s1 = torch.randint(10, 2000, (1, 10), generator=g).to(self.device)
        s2 = torch.randint(10, 2000, (1, 10), generator=g).to(self.device)

        full1 = self.model(input_ids=torch.cat([prefix, s1], dim=1), use_cache=False).logits
        full2 = self.model(input_ids=torch.cat([prefix, s2], dim=1), use_cache=False).logits
        ref1 = self._seq_logprob_from_logits(full1[:, 259:-1, :], s1)
        ref2 = self._seq_logprob_from_logits(full2[:, 259:-1, :], s2)

        try:
            p_out = self.model(input_ids=prefix, use_cache=True)
            p_last_lp = F.log_softmax(p_out.logits[:, -1, :].float(), dim=-1)
            p_cache = p_out.past_key_values
        except Exception as e:
            print(f"[EvalRunner] prefill cache failed ({type(e).__name__}: {e})", flush=True)
            return False, False

        # Test 1: 1-token step with cloned cache
        try:
            c1 = self._score_suffix_step(p_last_lp, clone_cache(p_cache), s1)
            c2 = self._score_suffix_step(p_last_lp, clone_cache(p_cache), s2)
            diff_step = max(abs(ref1 - c1), abs(ref2 - c2)) / s1.size(1)
            step_ok = bool(diff_step < 5e-3)
            print(f"[EvalRunner] step_cache per-tok diff={diff_step:.6f} ok={step_ok}", flush=True)
        except Exception as e:
            print(f"[EvalRunner] step_cache failed ({type(e).__name__}: {e})", flush=True)

        # Test 2: multi-token forward with cloned cache (huge speedup for long suffixes!)
        try:
            m1 = self._score_suffix_multi(p_last_lp, clone_cache(p_cache), s1)
            m2 = self._score_suffix_multi(p_last_lp, clone_cache(p_cache), s2)
            diff_multi = max(abs(ref1 - m1), abs(ref2 - m2)) / s1.size(1)
            multi_ok = bool(diff_multi < 5e-3)
            print(f"[EvalRunner] multi_cache per-tok diff={diff_multi:.6f} ok={multi_ok}", flush=True)
        except Exception as e:
            print(f"[EvalRunner] multi_cache unsupported ({type(e).__name__}: {e})", flush=True)

        return step_ok, multi_ok

    @torch.no_grad()
    def _score_suffix_step(self, last_lp: torch.Tensor, cache: Any, suffix_ids: torch.Tensor) -> float:
        total = float(last_lp[0, int(suffix_ids[0, 0])].item())
        L = suffix_ids.size(1)
        if L == 1:
            return total
        cur_cache = cache
        for i in range(L - 1):
            out = self.model(input_ids=suffix_ids[:, i:i + 1], past_key_values=cur_cache, use_cache=True)
            cur_cache = out.past_key_values
            lp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            total += float(lp[0, int(suffix_ids[0, i + 1])].item())
        return total

    @torch.no_grad()
    def _score_suffix_multi(self, last_lp: torch.Tensor, cache: Any, suffix_ids: torch.Tensor) -> float:
        total = float(last_lp[0, int(suffix_ids[0, 0])].item())
        L = suffix_ids.size(1)
        if L == 1:
            return total
        out = self.model(input_ids=suffix_ids[:, :-1], past_key_values=cache, use_cache=True)
        total += self._seq_logprob_from_logits(out.logits, suffix_ids[:, 1:])
        return total

    @torch.no_grad()
    def prefill(self, prompt_ids: list[int], need_cache: bool = True):
        p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        kw = {"logits_to_keep": 1} if self.has_ltk else {}
        out = self.model(input_ids=p_tensor, use_cache=need_cache, **kw)
        last_logits = out.logits[:, -1, :].float()
        return out.past_key_values if need_cache else None, last_logits

    @torch.no_grad()
    def score_candidates(
        self,
        prompt_ids: list[int],
        cand_id_lists: list[list[int]],
        prefilled_cache: Any = None,
        prefilled_last_logits: torch.Tensor | None = None,
    ) -> list[tuple[float, float]]:
        """Return [(sum_logprob, mean_logprob), ...] for each candidate continuation."""
        all_single = all(len(c) == 1 for c in cand_id_lists)
        max_cand_len = max(len(c) for c in cand_id_lists)

        if all_single:
            if prefilled_last_logits is None:
                _, last_logits = self.prefill(prompt_ids, need_cache=False)
            else:
                last_logits = prefilled_last_logits
            last_lp = F.log_softmax(last_logits, dim=-1)
            return [(float(last_lp[0, c[0]].item()), float(last_lp[0, c[0]].item())) for c in cand_id_lists]

        # Choose fastest exact strategy:
        # 1) Multi-token cached forward if verified (fastest for ANY candidate length)
        # 2) 1-token stepped cached forward ONLY for short candidates (<= 4 tokens, e.g. NoLiMa names)
        # 3) Exact full-sequence forward (10-30x faster than 1-token loop for 16-64 token candidates!)
        use_multi = self.can_multi_cache
        use_step = (not use_multi) and self.can_step_cache and (max_cand_len <= 4)

        if use_multi or use_step:
            if prefilled_cache is None or prefilled_last_logits is None:
                base_cache, last_logits = self.prefill(prompt_ids, need_cache=True)
            else:
                base_cache, last_logits = prefilled_cache, prefilled_last_logits
            last_lp = F.log_softmax(last_logits, dim=-1)
            res = []
            for c in cand_id_lists:
                if len(c) == 1:
                    s = float(last_lp[0, c[0]].item())
                    res.append((s, s))
                else:
                    s_tensor = torch.tensor([c], dtype=torch.long, device=self.device)
                    fn = self._score_suffix_multi if use_multi else self._score_suffix_step
                    s = fn(last_lp, clone_cache(base_cache), s_tensor)
                    res.append((s, s / len(c)))
            return res

        # Exact full-sequence forward (faster than 1-token loop for long suffixes when multi_cache unavailable)
        res = []
        plen = len(prompt_ids)
        for c in cand_id_lists:
            full = torch.tensor([prompt_ids + c], dtype=torch.long, device=self.device)
            kw = {"logits_to_keep": len(c) + 1} if self.has_ltk else {}
            out = self.model(input_ids=full, use_cache=False, **kw)
            logits_slice = out.logits[:, :-1, :] if self.has_ltk else out.logits[:, plen - 1:plen - 1 + len(c), :]
            target = torch.tensor([c], dtype=torch.long, device=self.device)
            s = self._seq_logprob_from_logits(logits_slice, target)
            res.append((s, s / len(c)))
        return res

    @torch.no_grad()
    def greedy_generate(
        self,
        prompt_ids: list[int],
        max_new: int = 16,
        stop_newline: bool = True,
        prefilled_cache: Any = None,
        prefilled_last_logits: torch.Tensor | None = None,
        prefix_gate: tuple[str, int] | None = None,
    ) -> str:
        """Greedy decode up to max_new tokens using standard prefill + 1-token cache loop.

        Optional prefix_gate=(required_prefix, fallback_cap): if after 16 tokens the decoded text
        does not start with required_prefix, cap generation at fallback_cap (exact for MRCR).
        """
        if prefilled_cache is not None and prefilled_last_logits is not None:
            past = prefilled_cache
            nxt = prefilled_last_logits.argmax(-1, keepdim=True)
        else:
            past, last_logits = self.prefill(prompt_ids, need_cache=True)
            nxt = last_logits.argmax(-1, keepdim=True)

        pieces = []
        eos_id = self.tok.eos_token_id
        eff_max = max_new
        checked_prefix = False
        for step in range(max_new):
            if step >= eff_max:
                break
            tid = int(nxt.item())
            if tid == eos_id:
                break
            pieces.append(tid)
            if stop_newline:
                dec = self.tok.decode(pieces, skip_special_tokens=True)
                if "\n" in dec.lstrip("\n"):
                    break
            if prefix_gate is not None and not checked_prefix and len(pieces) >= 16:
                checked_prefix = True
                req_pref, fb_cap = prefix_gate
                dec = self.tok.decode(pieces, skip_special_tokens=True).strip()
                if not dec.startswith(req_pref):
                    eff_max = min(eff_max, fb_cap)
            if step + 1 >= eff_max:
                break
            out = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].float().argmax(-1, keepdim=True)
        text = self.tok.decode(pieces, skip_special_tokens=True)
        if stop_newline:
            text = text.strip().split("\n")[0].strip()
        return text


# ---------------------------------------------------------------------
# Benchmark 1: MemoryAgentBench Conflict_Resolution (ICLR 2026)
# ---------------------------------------------------------------------
MAB_SUFFIX = (
    "\n\nEach fact above has a serial number, and a fact with a larger serial number "
    "overrides any earlier conflicting fact. Answer concisely using only the latest facts above.\n"
    "Question: {question}\nAnswer:"
)


def eval_memoryagentbench(runner: EvalRunner, out_dir: Path, limit: int | None = None) -> dict:
    rows = [json.loads(l) for l in (DATA_DIR / "memoryagentbench_cr.jsonl").open(encoding="utf-8")]
    if limit:
        sh = [r for r in rows if r["hop"] == "single_hop"][:limit]
        mh = [r for r in rows if r["hop"] == "multi_hop"][:limit]
        rows = sh + mh

    t0 = time.time()
    by_ctx: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ctx[r["context"]].append(r)

    preds_out = []
    by_hop = defaultdict(lambda: {"sub_em": [], "em": [], "f1": []})
    conflict_hits_sum = []
    conflict_hits_norm = []

    for ctx_text, group in by_ctx.items():
        ctx_ids = runner.tok.encode(ctx_text, add_special_tokens=False)
        shared_cache = None
        if runner.can_multi_cache:
            shared_cache, _ = runner.prefill(ctx_ids, need_cache=True)

        for idx, r in enumerate(group):
            suffix_text = MAB_SUFFIX.format(question=r["question"])
            suffix_ids = runner.tok.encode(suffix_text, add_special_tokens=False)
            cp = r.get("conflict_pair")
            cp_sum_hit = None
            cp_norm_hit = None

            if shared_cache is not None:
                with torch.no_grad():
                    cur_cache = clone_cache(shared_cache)
                    kw = {"logits_to_keep": 1} if runner.has_ltk else {}
                    o = runner.model(
                        input_ids=torch.tensor([suffix_ids], dtype=torch.long, device=runner.device),
                        past_key_values=cur_cache,
                        use_cache=True,
                        **kw,
                    )
                    cur_cache = o.past_key_values
                    last_logits = o.logits[:, -1, :].float()
            else:
                cur_cache, last_logits = runner.prefill(ctx_ids + suffix_ids, need_cache=True)

            if cp is not None:
                upd_ids = runner.tok.encode(" " + cp["updated_answer"], add_special_tokens=False)
                stl_ids = runner.tok.encode(" " + cp["stale_answer"], add_special_tokens=False)
                sc = runner.score_candidates(
                    ctx_ids + suffix_ids,
                    [upd_ids, stl_ids],
                    prefilled_cache=cur_cache,
                    prefilled_last_logits=last_logits,
                )
                cp_sum_hit = 1.0 if sc[0][0] > sc[1][0] else 0.0
                cp_norm_hit = 1.0 if sc[0][1] > sc[1][1] else 0.0
                conflict_hits_sum.append(cp_sum_hit)
                conflict_hits_norm.append(cp_norm_hit)

            pred = runner.greedy_generate(
                [],
                max_new=16,
                stop_newline=True,
                prefilled_cache=cur_cache,
                prefilled_last_logits=last_logits,
            )

            sub_em = metric_max_over_golds(sub_em_score, pred, r["answers"])
            em = metric_max_over_golds(em_score, pred, r["answers"])
            f1 = metric_max_over_golds(f1_score, pred, r["answers"])
            by_hop[r["hop"]]["sub_em"].append(sub_em)
            by_hop[r["hop"]]["em"].append(em)
            by_hop[r["hop"]]["f1"].append(f1)
            preds_out.append({
                "id": r["id"], "hop": r["hop"], "pred": pred, "answers": r["answers"],
                "sub_em": sub_em, "em": em, "f1": round(f1, 4),
                "update_vs_stale_sum": cp_sum_hit, "update_vs_stale_norm": cp_norm_hit,
            })
            if (idx + 1) % 25 == 0 or idx + 1 == len(group):
                print(f"  [MAB-CR] {idx + 1}/{len(group)} elapsed={time.time()-t0:.1f}s", flush=True)

    (out_dir / "memoryagentbench_cr_preds.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds_out), encoding="utf-8"
    )

    def agg(d):
        n = len(d["sub_em"])
        return {
            "n": n,
            "sub_em": round(100.0 * sum(d["sub_em"]) / n, 2) if n else 0.0,
            "em": round(100.0 * sum(d["em"]) / n, 2) if n else 0.0,
            "f1": round(100.0 * sum(d["f1"]) / n, 2) if n else 0.0,
        }

    all_d = {
        "sub_em": [x["sub_em"] for x in preds_out],
        "em": [x["em"] for x in preds_out],
        "f1": [x["f1"] for x in preds_out],
    }
    return {
        "benchmark": "MemoryAgentBench-ConflictResolution",
        "overall": agg(all_d),
        "by_hop": {k: agg(v) for k, v in by_hop.items()},
        "conflict_update_vs_stale": {
            "n": len(conflict_hits_norm),
            "chance": 50.0,
            "acc_sum": round(100.0 * sum(conflict_hits_sum) / len(conflict_hits_sum), 2) if conflict_hits_sum else 0.0,
            "acc_norm": round(100.0 * sum(conflict_hits_norm) / len(conflict_hits_norm), 2) if conflict_hits_norm else 0.0,
        },
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------
# Benchmark 2: NoLiMa (ICML 2025)
# ---------------------------------------------------------------------
NOLIMA_PROMPT = (
    "Book snippet:\n{haystack}\n\n"
    "Based on the book snippet above, answer the question with only the character's name.\n"
    "Question: {question}\nAnswer:"
)


def eval_nolima(runner: EvalRunner, out_dir: Path, limit: int | None = None) -> dict:
    rows = [json.loads(l) for l in (DATA_DIR / "nolima.jsonl").open(encoding="utf-8")]
    if limit:
        grouped = defaultdict(list)
        for r in rows:
            grouped[r["context_length"]].append(r)
        rows = [x for L in sorted(grouped) for x in grouped[L][:limit]]

    t0 = time.time()
    by_len = defaultdict(lambda: {"contains": [], "mc10_sum": [], "mc10_norm": []})
    preds_out = []

    for i, r in enumerate(rows):
        prompt = NOLIMA_PROMPT.format(haystack=r["haystack"], question=r["question"])
        prompt_ids = runner.tok.encode(prompt, add_special_tokens=False)
        chars = r["character_set"]
        cand_ids = [runner.tok.encode(" " + c, add_special_tokens=False) for c in chars]

        # Single prefill shared across BOTH MC-10 scoring AND greedy generation!
        base_cache, last_logits = runner.prefill(prompt_ids, need_cache=True)

        scores = runner.score_candidates(
            prompt_ids, cand_ids, prefilled_cache=base_cache, prefilled_last_logits=last_logits
        )
        pred_sum = chars[max(range(len(chars)), key=lambda j: scores[j][0])]
        pred_norm = chars[max(range(len(chars)), key=lambda j: scores[j][1])]
        hit_sum = 1.0 if pred_sum == r["gold_char"] else 0.0
        hit_norm = 1.0 if pred_norm == r["gold_char"] else 0.0

        gen = runner.greedy_generate(
            [], max_new=10, stop_newline=True,
            prefilled_cache=base_cache, prefilled_last_logits=last_logits,
        )
        hit_contains = 1.0 if r["gold_char"].lower() in gen.lower() else 0.0

        L = str(r["context_length"])
        by_len[L]["contains"].append(hit_contains)
        by_len[L]["mc10_sum"].append(hit_sum)
        by_len[L]["mc10_norm"].append(hit_norm)
        preds_out.append({
            "id": r["id"], "L": r["context_length"], "gold": r["gold_char"],
            "gen": gen, "contains": hit_contains,
            "pred_mc10": pred_sum, "mc10_sum": hit_sum, "mc10_norm": hit_norm,
        })
        if (i + 1) % 80 == 0 or i + 1 == len(rows):
            print(f"  [NoLiMa] {i + 1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    (out_dir / "nolima_preds.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds_out), encoding="utf-8"
    )

    summary_by_len = {}
    for L in sorted(by_len, key=lambda x: int(x)):
        d = by_len[L]
        n = len(d["contains"])
        summary_by_len[L] = {
            "n": n,
            "contains": round(100.0 * sum(d["contains"]) / n, 2),
            "mc10_sum": round(100.0 * sum(d["mc10_sum"]) / n, 2),
            "mc10_norm": round(100.0 * sum(d["mc10_norm"]) / n, 2),
        }

    long_keys = [k for k in ("1024", "2048", "4096", "8192") if k in summary_by_len]
    mean_1k_8k = {
        m: round(sum(summary_by_len[k][m] for k in long_keys) / len(long_keys), 2)
        for m in ("contains", "mc10_sum", "mc10_norm")
    } if long_keys else {}

    return {
        "benchmark": "NoLiMa-ICML2025",
        "chance_mc10": 10.0,
        "by_length": summary_by_len,
        "mean_1k_8k": mean_1k_8k,
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------
# Benchmark 3: LongBench-v2 short (ACL 2025)
# ---------------------------------------------------------------------
LB2_LETTER_PROMPT = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n"
    "(A) {choice_A}\n"
    "(B) {choice_B}\n"
    "(C) {choice_C}\n"
    "(D) {choice_D}\n\n"
    "The correct answer is ("
)

LB2_CHOICE_PROMPT = (
    "<text>\n{context}\n</text>\n\n"
    "Question: {question}\nAnswer:"
)


def eval_longbench_v2(runner: EvalRunner, out_dir: Path, limit: int | None = None) -> dict:
    rows = [json.loads(l) for l in (DATA_DIR / "longbench_v2.jsonl").open(encoding="utf-8")]
    if limit:
        rows = rows[:limit]

    t0 = time.time()
    letters = ["A", "B", "C", "D"]
    letter_ids = [runner.tok.encode(L, add_special_tokens=False) for L in letters]

    by_domain = defaultdict(lambda: {"letter": [], "choice_norm": []})
    by_diff = defaultdict(lambda: {"letter": [], "choice_norm": []})
    by_trunc = defaultdict(lambda: {"letter": [], "choice_norm": []})
    preds_out = []

    for i, r in enumerate(rows):
        # 1. Official 4-way letter log-likelihood (1 single prefill pass!)
        p_letter = LB2_LETTER_PROMPT.format(
            context=r["context"], question=r["question"],
            choice_A=r["choice_A"], choice_B=r["choice_B"],
            choice_C=r["choice_C"], choice_D=r["choice_D"],
        )
        p_letter_ids = runner.tok.encode(p_letter, add_special_tokens=False)
        l_scores = runner.score_candidates(p_letter_ids, letter_ids)
        pred_letter = letters[max(range(4), key=lambda j: l_scores[j][0])]
        hit_letter = 1.0 if pred_letter == r["answer"] else 0.0

        # 2. Length-normalized full choice-text log-likelihood (lm-eval acc_norm style)
        p_choice = LB2_CHOICE_PROMPT.format(context=r["context"], question=r["question"])
        p_choice_ids = runner.tok.encode(p_choice, add_special_tokens=False)
        c_ids = [
            runner.tok.encode(" " + r[f"choice_{L}"], add_special_tokens=False)[:64] or [runner.tok.eos_token_id]
            for L in letters
        ]
        c_scores = runner.score_candidates(p_choice_ids, c_ids)
        pred_cn = letters[max(range(4), key=lambda j: c_scores[j][1])]
        hit_cn = 1.0 if pred_cn == r["answer"] else 0.0

        by_domain[r["domain"]]["letter"].append(hit_letter)
        by_domain[r["domain"]]["choice_norm"].append(hit_cn)
        by_diff[r["difficulty"]]["letter"].append(hit_letter)
        by_diff[r["difficulty"]]["choice_norm"].append(hit_cn)
        tkey = "truncated" if r["truncated"] else "untruncated"
        by_trunc[tkey]["letter"].append(hit_letter)
        by_trunc[tkey]["choice_norm"].append(hit_cn)

        preds_out.append({
            "id": r["id"], "domain": r["domain"], "difficulty": r["difficulty"],
            "truncated": r["truncated"], "gold": r["answer"],
            "pred_letter": pred_letter, "hit_letter": hit_letter,
            "pred_choice_norm": pred_cn, "hit_choice_norm": hit_cn,
        })
        if (i + 1) % 30 == 0 or i + 1 == len(rows):
            print(f"  [LongBench-v2] {i + 1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    (out_dir / "longbench_v2_preds.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds_out), encoding="utf-8"
    )

    def agg(d):
        n = len(d["letter"])
        return {
            "n": n,
            "letter_acc": round(100.0 * sum(d["letter"]) / n, 2) if n else 0.0,
            "choice_norm_acc": round(100.0 * sum(d["choice_norm"]) / n, 2) if n else 0.0,
        }

    all_d = {
        "letter": [x["hit_letter"] for x in preds_out],
        "choice_norm": [x["hit_choice_norm"] for x in preds_out],
    }
    return {
        "benchmark": "LongBench-v2-short-16k",
        "chance": 25.0,
        "overall": agg(all_d),
        "by_difficulty": {k: agg(v) for k, v in by_diff.items()},
        "by_truncation": {k: agg(v) for k, v in by_trunc.items()},
        "by_domain": {k: agg(v) for k, v in by_domain.items()},
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------
# Benchmark 4: OpenAI MRCR (2025, <= 8,192 tok)
# ---------------------------------------------------------------------
def mrcr_official_grade(pred: str, answer: str, prefix: str) -> float:
    pred = pred.strip()
    if not pred.startswith(prefix):
        return 0.0
    p_body = pred.removeprefix(prefix).strip()
    a_body = answer.removeprefix(prefix).strip()
    return float(SequenceMatcher(None, p_body, a_body).ratio())


def eval_mrcr(runner: EvalRunner, out_dir: Path, limit: int | None = None) -> dict:
    rows = [json.loads(l) for l in (DATA_DIR / "mrcr.jsonl").open(encoding="utf-8")]
    if limit:
        grouped = defaultdict(list)
        for r in rows:
            grouped[r["n_needles"]].append(r)
        rows = [x for k in sorted(grouped) for x in grouped[k][:limit]]

    t0 = time.time()
    by_n = defaultdict(lambda: {"official": [], "raw_seq": [], "needle_mc": []})
    preds_out = []

    for i, r in enumerate(rows):
        prefix = r["random_string_to_prepend"]
        gen_prompt = r["prompt_text"] + "\n\nAssistant: "
        gen_ids = runner.tok.encode(gen_prompt, add_special_tokens=False)

        # 1. Official generative MRCR (exact prefix gate: 96 tok if prefix matches, else cap at 32 tok)
        pred = runner.greedy_generate(
            gen_ids, max_new=96, stop_newline=False, prefix_gate=(prefix, 32)
        )
        off_score = mrcr_official_grade(pred, r["answer"], prefix)
        gold_body = r["answer_body"].strip()
        p_clean = pred.strip().removeprefix(prefix).strip()
        raw_score = (
            float(SequenceMatcher(None, p_clean, gold_body[:max(len(p_clean), 256)]).ratio())
            if p_clean else 0.0
        )

        # 2. Exact n_needles-way ordinal discriminative retrieval over candidate assistant turns
        mc_prompt = r["prompt_text"] + "\n\nAssistant: " + prefix
        mc_ids = runner.tok.encode(mc_prompt, add_special_tokens=False)
        cand_id_lists = [
            runner.tok.encode(c, add_special_tokens=False)[:32] or [runner.tok.eos_token_id]
            for c in r["candidates"]
        ]
        c_scores = runner.score_candidates(mc_ids, cand_id_lists)
        pred_idx = max(range(len(cand_id_lists)), key=lambda j: c_scores[j][1])
        hit_mc = 1.0 if pred_idx == r["gold_cand_idx"] else 0.0

        nk = str(r["n_needles"])
        by_n[nk]["official"].append(off_score)
        by_n[nk]["raw_seq"].append(raw_score)
        by_n[nk]["needle_mc"].append(hit_mc)

        preds_out.append({
            "id": r["id"], "n_needles": r["n_needles"],
            "official": round(off_score, 4), "raw_seq": round(raw_score, 4),
            "needle_mc": hit_mc, "pred_idx": pred_idx, "gold_idx": r["gold_cand_idx"],
            "pred_head": pred[:160],
        })
        if (i + 1) % 30 == 0 or i + 1 == len(rows):
            print(f"  [MRCR] {i + 1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    (out_dir / "mrcr_preds.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds_out), encoding="utf-8"
    )

    def agg(d):
        n = len(d["official"])
        return {
            "n": n,
            "official_pct": round(100.0 * sum(d["official"]) / n, 2) if n else 0.0,
            "raw_seq_pct": round(100.0 * sum(d["raw_seq"]) / n, 2) if n else 0.0,
            "needle_mc_acc": round(100.0 * sum(d["needle_mc"]) / n, 2) if n else 0.0,
        }

    all_d = {
        "official": [x["official"] for x in preds_out],
        "raw_seq": [x["raw_seq"] for x in preds_out],
        "needle_mc": [x["needle_mc"] for x in preds_out],
    }
    return {
        "benchmark": "OpenAI-MRCR-8k",
        "by_needles": {k: agg(by_n[k]) for k in sorted(by_n, key=int)},
        "overall": agg(all_d),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--benchmarks",
        nargs="+",
        default=["memoryagentbench_cr", "nolima", "longbench_v2", "mrcr"],
        choices=["memoryagentbench_cr", "nolima", "longbench_v2", "mrcr"],
    )
    ap.add_argument("--limit", type=int, default=None, help="Optional per-group item cap for smoke tests")
    ap.add_argument("--force", action="store_true", help="Re-run even if summary.json exists")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not a.force:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if all(b in existing.get("results", {}) for b in a.benchmarks):
            print(f"Already complete: {summary_path}", flush=True)
            return
    else:
        existing = {"model": a.model, "arm": a.arm, "results": {}}

    from transformers import AutoTokenizer
    import steadymem.fair  # noqa: F401
    from steadymem.fair.evaluate import load

    tok = AutoTokenizer.from_pretrained(str(TOK_PATH))
    t_load = time.time()
    model = load(a.model, device="cuda", dtype=torch.float32)
    print(f"Loaded {a.arm} from {a.model} in {time.time()-t_load:.1f}s", flush=True)

    runner = EvalRunner(model, tok, device="cuda")
    existing["can_step_cache"] = runner.can_step_cache
    existing["can_multi_cache"] = runner.can_multi_cache

    dispatch = {
        "memoryagentbench_cr": eval_memoryagentbench,
        "nolima": eval_nolima,
        "longbench_v2": eval_longbench_v2,
        "mrcr": eval_mrcr,
    }

    for b in a.benchmarks:
        if b in existing["results"] and not a.force:
            print(f"Skipping {b} (already in summary.json)", flush=True)
            continue
        print(f"\n=== Running {b} for {a.arm} ===", flush=True)
        res = dispatch[b](runner, out_dir, limit=a.limit)
        existing["results"][b] = res
        summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"=== Done {b}: {json.dumps(res)} ===", flush=True)

    print(f"\nALL DONE for {a.arm} -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
