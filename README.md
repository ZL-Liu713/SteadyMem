# SteadyMem / SteadySlot

**Parallelizable Competitive Slot Memory for Constant-Memory Retention and Delayed Revision in Recurrent Language Models.**

- **Interactive Visual Dashboard**: [https://zl-liu713.github.io/SteadyMem/](https://zl-liu713.github.io/SteadyMem/)
- **Detailed Experiment Log**: [`docs/RESULTS_FAIR_COMPARISON.md`](docs/RESULTS_FAIR_COMPARISON.md)

## Overview

Linear recurrent language models maintain $O(1)$ inference memory yet degrade across multi-fact retention and delayed revision, whereas 3:1 hybrid attention incurs $O(T)$ KV-cache growth ($6.46\,\text{GB}$ at 64k tokens for a 1.36B model). **SteadySlot (v3 & v4)** is a strictly $O(1)$ drop-in replacement for periodic full-attention layers in a 3:1 recurrent stack:

1. **Prototype-routed competitive write** decouples slot assignment from dynamic recurrent slot keys, making chunk-to-chunk slot evolution a fixed-input non-expansive diagonal affine recurrence ($\rho \le 1$), with row-normalized Parseval prototype regularization in v4 ($28$--$39\times$ tighter Gram orthogonality at $M=d=64$).
2. **Singularity-free decoupled salience & overwrite amplifier** via $\phi(x) = -\mathrm{expm1}(-x)/x$ and v4's $w_i = \sigma(W_w x_i + b_w)^2 (1 + \kappa_h \sigma(W_e x_i + b_e))$ preserves slots across 32k filler spans ($a_c \to 1$, $3.9\times$ lower $w_{\text{fill}}$) while nearly doubling revision overwrite strength.
3. **5-step Hillis--Steele parallel prefix scan** (carrying a strictly bounded $O(1)$ version stamp `slot_t` in v4 for timeless-preserving freshness tie-breaking) achieves $<10^{-5}$ fp32 parity against streaming single-token decode, with compact detached cache persistence verified for physical $O(1)$ storage across chunk remainders (`124--156x` smaller than 3:1 hybrid at 64k).
4. **Unified timeless + local softmax readout** attends jointly over $M=64$ persistent timeless slots and a bounded $[\text{prev}\mid\text{cur}]$ ($2C=256$) local window with learned per-head log-distance bias.

## Clean-Environment Reproduction (Tables & Figures)

All LaTeX tables and vector SVG figures can be regenerated directly from the canonical lightweight JSON/JSONL records stored in `results/` (no multi-GB checkpoints or `answers.jsonl` required):

```bash
python3 scripts/fair/export_icml_tables.py --root results --out /tmp/steadymem_tables
python3 scripts/fair/export_icml_figures.py --root results --out /tmp/steadymem_figures
```

## Key Scripts & Directories

- `steadymem/fair/steadyslot.py`: Core SteadySlot v3 layer (chunked scan + streaming decode + physically compact cache persistence + 3:1 GSA control adapter).
- `scripts/fair/eval_delayed_revision.py`: Out-of-window delayed-revision benchmark (`E1-Delayed`, $G_1 \in \{0,512,2048,4096\}$).
- `scripts/fair/calibrate_s_adapt.py`: Calibrated 3-seed S-rung adaptation and `gap=0` ceiling sweep.
- `scripts/fair/probe_mechanisms_v2.py`: Stratified 96-world prototype Gram geometry, `(entity, attr)` delayed routing, and equal-length causal slot knockout.
- `scripts/fair/eval_external_audit.py`: De-shortcutted `NoLiMa-InCtx4` and 4-way permuted `LBv2-Perm4` audit.
- `scripts/fair/stats_compare_v2.py`: Two-way (`world x seed`, $B=20{,}000$) paired bootstrap and exact McNemar / Wilson CI aggregator.
- `results/`: Complete canonical JSON/JSONL summaries, training curves, resident E6 logs, `probe_v2` outputs, freeze manifests, and `stats_v2_comprehensive.json`. Note: in legacy frozen `T*` / `T**` logs, the JSON field string `dev-I` denotes blind split `I`; `world_id` intersection across `dev` (W=640), `T*` (W=2,688), and `T**` (W=2,688) is strictly `0 / 0 / 0`.
