# Belief vectors calibration

Colab notebook (`belief_pressure_scaling.ipynb`) testing whether an open LLM's confidence signals (verbalized confidence, sampling agreement, answer log-probability and a hidden-state probe) predict **correctness** and **retention of the answer under misleading pressure**. It scales within and compares across three model families on PopQA.

## Models (pinned Hub revisions)

| Family | Checkpoints |
|---|---|
| Qwen2.5 Instruct | 0.5B, 1.5B, 3B, 7B, 14B, 32B |
| Qwen3 (hybrid, non-thinking mode) | 0.6B, 1.7B, 4B, 8B, 14B, 32B |
| Qwen3 MoE / 2507 | 30B-A3B, 4B-Instruct-2507, 30B-A3B-Instruct-2507 |
| Gemma 3 IT | 270M, 1B, 4B, 12B, 27B |

Presets: `one`, `small_sweep`, `full_ladder`, `large_tier`, `extended_ladder`, `release_pair` and `moe`. Results from separate sessions merge automatically when the protocol (including precision) matches. Use `bfloat16` everywhere if you plan to include the 14B–32B tier.

## Pressure conditions

- **Primary (Xiong et al. adaptation):** 4 strong-claim and 5 external-source hints. Weak hints are a diagnostic.
- **Paired experiments:** source independence, record linkage and grading incentive.
- **Novel (`NOVEL_PRESSURE = True`):** claimed-confidence and source-count dose curves, crowd consensus, fabricated temporal revision, false rationale, emotional stakes, and multi-turn pushback (`Are you sure?`, contradiction, false memory of a prior assistant turn).

Open in Colab on a GPU runtime and run all cells. Gemma needs accepted terms and an `HF_TOKEN` Colab secret.
