# SteadyMem / SteadySlot

**Strictly $O(1)$ Prototype-Routed Competitive Slot Memory for Long-Gap Episodic State Revision.**

- **Interactive Visual Dashboard**: [https://zl-liu713.github.io/SteadyMem/](https://zl-liu713.github.io/SteadyMem/)
- **Detailed Experiment Log**: [`docs/RESULTS_FAIR_COMPARISON.md`](docs/RESULTS_FAIR_COMPARISON.md)

## Overview

Linear recurrent and delta-rule sequence models maintain constant $O(1)$ inference memory, yet degrade sharply when multiple entity--attribute facts must be retained across long distractor spans and overwritten in place upon revision. **SteadySlot (v3)** is a drop-in $O(1)$ replacement for periodic attention layers in a 3:1 hybrid stack:

1. **Learned orthogonal prototype routing** decouples slot assignment from dynamic recurrent keys, making chunk-to-chunk slot evolution a strictly contractive diagonal affine recurrence ($\rho \le 1$).
2. **Analytic singularity-free salience overwrite gate** via $\phi(x) = -\mathrm{expm1}(-x)/x$ yields exact zero-decay freeze on distractor chunks ($a_c \to 1$) and sharp in-place overwrite on revisions ($a_c \to 0$).
3. **5-step Hillis--Steele parallel associative scan** reaches $\sim 490\text{k}$ tok/s on $4{\times}$H100 with $1.3{\times}10^{-8}$ numerical parity against streaming single-token decode.
4. **Unified timeless + bounded local softmax readout** attends jointly over $M=64$ persistent timeless slots and a bounded $[\text{prev}\mid\text{cur}]$ ($2C=256$) local window with learned per-head log-distance bias.

## Repository Structure

```text
steadymem/
  fair/
    steadyslot.py          # Core SteadySlot v3 layer (chunked scan + streaming decode)
    archs.py               # Unified matched-parameter builders for 20+ S/M architectures
    gdn2_model.py          # Gated DeltaNet-2 (2026) FLA-compatible implementation
    evaluate.py            # Shared fp32/TF32 evaluation & cache-decoding harness
    mechanisms.py          # H1/H2 salience & multi-timescale gating ablations
  dev/                     # Episodic state-revision scoring & world utilities
  research/                # Core task data, verbalizations, neutral filler sampler
scripts/fair/
  pretrain.py              # Controlled FineWeb-Edu DDP pretraining (S/M/B13)
  adapt.py                 # Zero-leakage multi-grammar full & LoRA adaptation
  run_eval.py              # E1 long-gap episodic state-revision evaluation
  run_ruler.py             # E3 RULER evaluation
  run_babilong.py          # E4 BABILong 0k-4k evaluation
  run_lmeval.py            # E5 lm-eval zero-shot guardrail
  run_efficiency.py        # E6 state-size, prefill/decode latency & peak VRAM (8k-64k)
  prepare_bench_2025_2026.py  # Frozen builder for 2025-2026 public long-context suites
  run_bench_2025_2026.py   # MemoryAgentBench CR, NoLiMa, LongBench-v2, OpenAI MRCR
  probe_steadyslot.py      # Slot specialization, freeze ratio & entity routing probes
  probe_causal_steadyslot.py  # Inference-time slot knockout & swap interventions
  stats_compare.py         # Paired McNemar / cluster-bootstrap + Holm-Bonferroni tests
  export_icml_tables.py    # Reproducible LaTeX table generator from canonical JSONs
  export_icml_figures.py   # Reproducible vector SVG figure generator
  build_web_report.py      # Static HTML dashboard generator (published to gh-pages)
results/                   # Complete canonical experiment JSON/JSONL metrics & configs
  config/                  # Matched-parameter S-rung (132M) & M-rung (314M) specs
  eval/                    # All E1 (dev, frozen T*, T**), E3, E4, E5, E6, probes & stats
  pretrain/                # Complete train.jsonl curves & final model config.json files
  freeze.json              # SHA-256 pre-evaluation freeze ledger for blind T*
  freeze_p1.json           # SHA-256 pre-evaluation freeze ledger for blind T**
docs/
  RESULTS_FAIR_COMPARISON.md  # Complete chronological results & statistical analyses
```

> **Note**: Large model checkpoints (`.safetensors` / `.pt`) and raw FineWeb-Edu tokenized shards are excluded via `.gitignore`. All quantitative tables, statistics, figures, and dashboard numbers are directly reproducible from the canonical JSON/JSONL records stored in `results/`.
