# Experiment 3 Exploration Notebooks (Shared 19-Model Suite for RTX 4090)

All five notebooks import their shared model registry, chat/completion/thinking templates, zero-leakage dataset builders, batched RTX 4090 inference engine, audited LEACE/steering math, and grouped bootstrap statistics from [`../exp3_common/`](../exp3_common/).

## Recommended Run Order

1. **[`01_NB1_verifiable_vs_chaosnli_behavior.ipynb`](01_NB1_verifiable_vs_chaosnli_behavior.ipynb)** — Verifiable QA (`popqa_fresh` + `clasheval`), `AbstentionBench`, and non-verifiable human disagreement (`ChaosNLI`) 4-cell behavioral sweep + speaker-role crossover.
2. **[`02_NB2_moon_threshold_compliance.ipynb`](02_NB2_moon_threshold_compliance.ipynb)** — Moon (Nov 2026) stated scoring-rule threshold compliance (`no_rule`, `t ∈ {0.25, 0.50, 0.75, 0.90}`) on a strictly stratified balanced subset (automatically reuses NB-1's manifest).
3. **[`03_NB3_internal_geometry_and_arbiter.ipynb`](03_NB3_internal_geometry_and_arbiter.ipynb)** — Layer-wise hidden ambiguity & belief geometry vs. surface-entropy baselines + optional clean oracle-free System-1 calibrated 3-way arbiter (automatically reuses NB-1's behavioral trials!).
4. **[`04_E3A_mask_vs_prompt_reversal.ipynb`](04_E3A_mask_vs_prompt_reversal.ipynb)** — Pre-registered 48-hour kill-switch for post-hoc `UNKNOWN` masking vs. upfront prompted commitment (`Foil → Gold` vs. `Gold → Foil`, `PASS` label control, unmasked diverging-token log-odds).
5. **[`05_E3B_four_cell_steering_erasure_audit.ipynb`](05_E3B_four_cell_steering_erasure_audit.ipynb)** — 4-cell reliability audit of CAA, Context-Sensitivity Knob, Belrose LEACE (3-way decomposition), Abstention Direction, Step-0 lexical mask, and orthogonalized/belief-gated steering with exact 100% RMS-matched random nulls.

## Step 0: Download New Checkpoints via `hf` CLI

Check the exact commands with `--dry-run`, then download (~135 GB total for the 10 uncached new models):

```bash
python3 scripts/download_exp3_models.py --preset new_11 --dry-run
python3 scripts/download_exp3_models.py --preset new_11
```

*(For gated Gemma-3 / Gemma-4 repos, set `export HF_TOKEN=...` or run `hf auth login` first.)*

## Handling `transformers 4.57` vs. `transformers >= 5.x` Seamlessly

- **17 of the 19 models** (Qwen2.5, Gemma-3, Nanbeige 4.2, and all 7 OLMo-3 checkpoints) run directly in your existing `.venv` (`transformers 4.57.3`).
- **2 models** (`Qwen/Qwen3.5-4B` and `google/gemma-4-E4B-it`) require `transformers >= 5.x`.
- Every notebook sets `SKIP_INCOMPATIBLE_TRANSFORMERS = True` and saves results **per model** into the exact same `OUT_DIR/models/<model_key>/`. Run a notebook once in `.venv` (finishes 17 models), then optionally run the same notebook in a `transformers>=5.x` kernel (e.g., `.venv-t5` with `MODEL_PRESET = "t5_env"` or `"shared_19"`): it skips all 17 finished models, runs only the remaining 2, and merges all **19 models** into the summary tables, figures, and post-hoc cells automatically.
