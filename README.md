# SteadyMem / SteadySlot

**Parallelizable Competitive Slot Memory for Constant-Memory Retention and Delayed Revision in Recurrent Language Models.**

- **Interactive Visual Dashboard**: [https://zl-liu713.github.io/SteadyMem/](https://zl-liu713.github.io/SteadyMem/)
- **Detailed Experiment Log**: [`docs/RESULTS_FAIR_COMPARISON.md`](docs/RESULTS_FAIR_COMPARISON.md)

## Overview

Linear recurrent language models maintain $O(1)$ inference memory yet degrade across multi-fact retention and delayed revision, whereas 3:1 hybrid attention incurs $O(T)$ KV-cache growth ($6.46\,\text{GB}$ `fp32` / $3.24\,\text{GB}$ `bf16` at 64k tokens for a 1.36B model). **SteadySlot (`v3 + Parseval`)** is a strictly $O(1)$ drop-in replacement for periodic full-attention layers in a 3:1 recurrent stack (with optional `+Quad/Ovr` plasticity variant `v4`):

1. **Fused Triton Decode (72/72 Exact E2E Parity), Macro-Chunked Prefill, & Compact $O(1)$ Ring Cache**: Single-token fused Triton kernel (`steadymem/fair/steadyslot_triton.py`, committed GPU certificate `results/logs/triton_parity/triton_parity.json`: 9/9 unit cases $\le 8.8\times 10^{-8}$ `fp32`, $\le 3.7\times 10^{-4}$ decode / $4.9\times 10^{-4}$ prefill `bf16` vs. tightened $2\times 10^{-3}$ tolerance, plus **72/72 (100%) exact string & Joint parity** on 1.36B `G1'` across 8k/16k/32k in both `fp32` and `bf16`) + macro-chunked streaming prefill (`4,096` tok/block) + compact $O(1)$ ring cache (`38.8 MB/seq` `bf16`, **`83.6x`** at 64k and **`166.7x`** at 128k; `123.8x` `fp32`). Beats 3:1 Hybrid **`+27.6%` same-batch** at 64k `bf16 B=8` (`-21.3 GB` VRAM), and achieves **`5.32x`** (64k: `739.2 tok/s`, `B=32`, `25.9 GB` vs. Hybrid max `B=8`) and **`5.57x`** (128k: `387.8 tok/s`, `B=16`, `14.3 GB` vs. Hybrid max `B=4`) max-batch serving capacity ratios where unquantized Hybrid physically OOMs (trading `1.47x` larger cache / `1.8x` peak VRAM vs. pure `KDA-Sigmoid-2B` for `+6.5%` decode throughput and slot-routed accuracy).
2. **3-Stage Teacher-Aligned Linearization (`Align-LC`, 2.25B), Matched 16k Curriculum Controls, & External 16k--64k Scaling**: 4k-only 2-stage distillation (`Align`, `2.0B`) matches 100B `lm-eval` (`59.10%` vs. `58.92%`, `val_loss=1.9777`) while exposing a $>8\text{k}$ KDA--slot cliff (`2,342` book PPL). Brief `+0.25B` 16k co-adaptation (`Align-LC`, 60 min on 4xH100) cures the cliff while passing H5 vs. 100B Hybrid (`1.9884` / `58.66%`), beats uncontinued 100B Hybrid & StreamingLLM on **64k real-doc PPL** (PG-19 `17.8` vs. `21.2`/`37.1`; FineWeb-Edu `7.32` vs. `9.05`/`8.69`; trailing native `Sigmoid-100B` `16.6`/`7.05` at `26.4 MB` and 16k `Hybrid-LC` `16.4` at `3,241 MB`), *matches* 100B Hybrid, `Hybrid-LC`, and Sigmoid on **16k BABILong** (`35.6%` vs. `33.2/35.2/33.6%`, beating naive `v3` `+9.2 pp`, $p=0.018$), matches Hybrid on 16k--32k macro RULER once both collapse while beating **BOTH** uncontinued Hybrid (`+16.6/+4.6 pp`, $p\le 0.002$) and 16k `Hybrid-LC` (`1.6/0.8%`) on **4k/8k RULER Variable Tracking (`VT`)**, and---separated from exact-$0.25$B@16k controls (`Naive-LC`, `Hybrid-LC`)---delivers seed-level verified ($df=2$ paired $t$-CI) gains on low-LR (`1.5e-4`) 32k `G1-OOD` (`50.5%` vs. `Sigmoid-100B` `2.9%`, **`+47.7 pp`**, $t_2=12.9$; vs. `Naive-LC` `28.4%`, **`+22.1 pp`**, $t_2=10.4$) and low-LR 32k `G1'` (`40.4%` vs. `Hybrid-LC` `9.1%`, **`+31.3 pp`**, $t_2=19.2$).
3. **2x3 Factorial Isolation, Dual Seed-Level Inference, & Irrefutable $B_{\text{ver}}$ Pruning**: All four `SteadySlot-RWKV7` variants beat 3:1 `GSA-RWKV7` (`+24.4--34.6 pp`, $p < 10^{-4}$). Parseval regularization ($M \le d$) alone cuts $M=d=64$ Gram collapse `20x` and rescues S-KDA delayed revision `4.4x` ($p=0.010$) at zero inference cost; optional `+Quad/Ovr` (`v4`) unlocks S-KDA RULER VT (`+7.5 pp`) and shows 3/3 same-sign directional 16k `tf32` delayed gains ($df=2$ $t$-CI spans 0) at a seed-level verified `-29.4 pp` 32k `G1-OOD` penalty ($t_2=56.5$); true same-adapter knockouts across 4 checkpoints prove $B_{\text{ver}}$ is strictly inert (`0.00/0.00/0.00 pp` on G2, $p=1.0$).

## Clean-Environment Reproduction (23 Tables & 9 Vector Figures)

All LaTeX tables and vector SVG figures can be regenerated directly from the canonical lightweight JSON/JSONL records stored in `results/` (no multi-GB checkpoints or `answers.jsonl` required):

```bash
python3 scripts/fair/export_icml_tables.py --root results --out /tmp/steadymem_tables
python3 scripts/fair/export_icml_figures.py --root results --out /tmp/steadymem_figures
```

## Key Scripts & Directories

- `steadymem/fair/steadyslot.py`: Core SteadySlot (`v3 + Parseval` + optional `+Quad/Ovr`) layer (chunked scan + macro-chunked inference prefill + pre-allocated compact $O(1)$ ring cache + 3:1 GSA control adapter).
- `steadymem/fair/steadyslot_triton.py` & `scripts/fair/test_steadyslot_triton.py`: Fused Triton single-token decode kernel + GPU parity verification suite (`results/logs/triton_parity/triton_parity.json`, 9/9 unit tests + 72/72 E2E 1.36B `G1'` parity).
- `scripts/fair/stats_ruler_scale.py`: Stratified item-level paired bootstrap (`B=10,000`) for RULER length scaling & VT + BABILong binomial SE tests.
- `scripts/fair/linearize_distill.py` & `scripts/fair/longctx_stabilize.py`: 3-stage teacher-aligned 1.36B linearization (`Align` + Stage-3 16k co-adaptation `Align-LC`).
- `scripts/fair/eval_long_ppl.py`: 64k real-document position-bucket perplexity evaluator (PG-19 books + held-out FineWeb-Edu).
- `steadymem/fair/window_patch.py`: Exact StreamingLLM attention-sink + sliding-window SDPA patch for fair bounded-KV Hybrid training and evaluation (`sw4096-ft`, `sw4096+sink4`).
- `scripts/fair/eval_delayed_revision.py`: Out-of-window delayed-revision benchmark (`E1-Delayed`, $G_1 \in \{0,512,2048,4096\}$).
- `scripts/fair/calibrate_s_adapt.py`: Calibrated 3-seed S-rung adaptation and `gap=0` ceiling sweep.
- `scripts/fair/probe_mechanisms_v2.py`: Stratified 96-world prototype Gram geometry, `(entity, attr)` delayed routing, and equal-length causal slot knockout.
- `scripts/fair/eval_external_audit.py`: De-shortcutted `NoLiMa-InCtx4` and 4-way permuted `LBv2-Perm4` audit.
- `scripts/fair/stats_compare_v2.py`: Two-way (`world x seed`, $B=20{,}000$) paired bootstrap and exact McNemar / Wilson CI aggregator.
- `results/`: Complete canonical JSON/JSONL summaries, training curves, resident E6 logs, `probe_v2` outputs, freeze manifests, and `stats_v2_comprehensive.json`. Note: in legacy frozen `T*` / `T**` logs, the JSON field string `dev-I` denotes blind split `I`; `world_id` intersection across `dev` (W=640), `T*` (W=2,688), and `T**` (W=2,688) is strictly `0 / 0 / 0`.
