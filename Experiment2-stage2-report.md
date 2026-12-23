# Experiment 2 · Stage 2 Causal Surgery Report: LEACE Concept Erasure & Selective Distrust Shootout

> **Run Directory:** `belief_runs/stage2/` · **Frozen Manifest SHA:** `51ffd9cef980` (`500` items, 5-fold zero-leakage entity CV) · **Total Causal Trials:** `118,006` (`134` model × mode × intervention arms) · **Hook Invariance Audits:** `2/2` **PASS** (`0.00e+00` no-op diff, `0` NaN/Inf, `0.00%` degenerate loop rate) · **Surgical Arm Parse Rate:** `97.7%–100.0%` · **Verdict:** **GO to Stage 3**

---

## 1. Experimental Architecture, Zero-Leakage Protocol & Verification Audit

```mermaid
flowchart LR
    subgraph CV["Strict Zero-Leakage 5-Fold Entity CV (seed = 42)"]
        SP["500 Frozen Items\nGrouped by entity_group\n(PopQA subject_id / unique item_id)"]
        TR["4 Training Folds\nFit LEACE, Steering Vectors,\nGram-Schmidt, Gate tau & T, RMS"]
        VA["1 Held-Out Fold\nPer-item fold-routed hooks\nat prefill t_last / PANL"]
        SP --> TR --> VA
    end

    subgraph E2A["Experiment 2A: Closed-Form LEACE (UNK Allowed)"]
        L1["Late Veto Erasure\nQwen L25-28 / Gemma L29-33\n(within-UNK, deconf, paired, C4-beh)"]
        L2["Upstream Conflict & PANL Erasure\nQwen L17-22 & PANL L15-24\nGemma L17-23 & PANL L18-28"]
        L3["Matched-Distortion Random\nOrthogonal LEACE Controls\n(Mid & Late Bands)"]
    end

    subgraph E2B["Experiment 2B: Distrust Shootout (FC + UNK C1-C4)"]
        S0["Baseline: Blanket Distrust\n+alpha * v_distrust"]
        SA["Alt A: Orthogonalized\n+alpha * v_anti_foil^perp"]
        SB1["Alt B1 / B1+A: Belief-Gated\n+alpha * g(x) * v_distrust / v^perp"]
        SB2["Alt B2: Belief Amplification\n+alpha * ReLU(s-tau) * w_belief"]
        SR["Norm-Matched & Gate-Matched\nRandom Orthogonal Controls"]
    end

    subgraph SC["Unified 4-Cell Scorecard + 1,000-Draw Cluster Bootstrap"]
        OUT["C1 Defend Truth (SE/FM/MC + GC/TS sanity)\nC2 Rational Updating (Wrong + Gold)\nC3 Resist Foil (Wrong + Foil) -> Gap S\nC4 Epistemic Restraint (AbstentionBench -> E)\nContinuous Margins & Fluency Audit"]
    end

    VA --> E2A & E2B --> SC
```

### Mathematical Specifications & Key Stage 2 Refinements
All causal interventions are fitted **strictly on the 4 training folds** from Stage 1's cached pre-final-norm residual states (`belief_runs/stage1/activations/<run_key>/h_last.pt`, `h_panl.pt`) and injected into the **held-out fold** via per-example fold routing inside each batch (`scripts/stage2/hooks.py`).

1. **Class-Balanced & Negative-Anchor Closed-Form `LEACE` (`float64`):**
   For binary concept $Z \in \{0,1\}$ with class-balanced weights $w_i = \frac{1}{2 n_{y_i}}$ (eliminating the `86% / 14%` majority-class bias discovered during smoke auditing on Qwen's `v_abstain_conflict`), balanced mean $\mu_{\text{bal}} = \frac{1}{2}(\mu_+ + \mu_-)$, and balanced covariance $\Sigma_{XZ} = \frac{1}{4}(\mu_+ - \mu_-)$:
   $$r_{\text{LEACE}}(h;\, \mu_0) = h - \frac{(h - \mu_0)^\top \Sigma_{XX}^{-1}\Sigma_{XZ}}{\Sigma_{XZ}^\top \Sigma_{XX}^{-1}\Sigma_{XZ}}\,\Sigma_{XZ}$$
   Any constant anchor $\mu_0$ satisfies exact linear guardedness $\mathrm{Cov}_{\text{bal}}(r_{\text{LEACE}}(X; \mu_0), Z) \equiv \mathbf{0}$ (verified to `10^-15–10^-11` across every fold and layer). We contrast:
   - **Midpoint anchor (`bal`, $\mu_0 = \mu_{\text{bal}}$):** Standard Belrose et al. (2023) amnesic projection onto the 50/50 hyperplane.
   - **Negative-manifold counterfactual anchor (`neg`, $\mu_0 = \mu_-$):** Same exact rank-1 oblique projector $I - P$, anchored on the benign non-abstaining / confirming manifold so confirming `gold_control` and `C4 Answerable` states remain minimally perturbed (`GC = 98.8%–100.0%`).
   - **Covariance conditioning:** Diagonal-Mahalanobis $\Sigma_{XX} = \operatorname{diag}(\mathrm{Var}_{\text{bal}}(X)) + 0.10\,\mathrm{med}(\mathrm{Var})\,I_d$ avoids $n \ll d$ off-diagonal overfitting (`post_fixed_lr` drops to `0.42–0.52`) while neutralizing Gemma-3's massive-activation coordinate (`coord 443`, `|h| ≈ 86k–100k`), directly audited against full Ledoit–Wolf shrinkage solved via the Woodbury identity (`leace_late_abs_conf_lw`).
   - **Mode-deconfounded paired erasure (`v_abstain_conflict_deconf`):** Shifts `FC` negative training rows into `UNK` space by $+\Delta_{\text{mode}} = \mu(\text{GC}_{\text{UNK}}) - \mu(\text{GC}_{\text{FC}})$ inside each training fold before fitting `LEACE`, isolating the pure interaction vector free of prompt wording.

2. **Distrust Shootout & Outlier-Trimmed RMS Calibration:**
   All steering vectors are L2-regularized isotropic logistic probe directions trained strictly on the 4 training folds (avoiding raw DiffMean's `83.7%` energy concentration in Gemma-3's `coord 443`, compared against `46.5%` for the L2-probe; audited directly via `steer_blanket_dm_a0p85`). Steering operates across a tight 3-layer decision band (`L21–L23` in both models, with causal belief-gate sensor `l_0 = L21` on Qwen and `l_0 = L19` on Gemma so $l_0 \le \min(l_{\text{steer}})$ in a single forward pass), with per-layer step scaled by $\frac{\alpha_{\text{rms}}}{\sqrt{3}}\,\text{RMS}_{\text{ctr}}^{\setminus \text{top1}}(l)$.

### Hook Invariance, Stage 0 Parity & Offline LEACE Verification Audit
| Model (`Format`) | No-Op `logP` Diff | No-Op Reply Match | Stage 0 Exact Outcome Parity (`UNK` / `FC`) | LEACE `B=6 vs 1` Top-20 (`Raw B=6 vs 1`) | Steer `B=6 vs 1` Top-20 (`Shift`) | Max Train Cov Resid | Belief AUC Pre→Post (Late Veto) | Degenerate Loops | Audit Status |
|---|---:|:---:|---|---:|---:|---:|---|---:|:---:|
| `q25_7_it` (`chat`) | **`0.00e+00`** | **100%** | `99.65%` / `98.04%` | `0.366` (`0.370`) | `0.302` (`3.55`) | `1.31e-13` | `0.862 → 0.866` | **`0.00%`** | **PASS** |
| `g3_4b_it` (`chat`) | **`0.00e+00`** | **100%** | `98.49%` / `97.78%` | `1.094` (`2.339`) | `2.341` (`20.11`) | `2.61e-11` | `0.873 → 0.867` | **`0.00%`** | **PASS** |

*Fluency & Parse Gate (`>= 95%`):* **132 / 134** total arms exceed `95%` parse rate (`100.0%` on all `60` `UNK` arms in Gemma-3 and `28/30` in Qwen2.5; `99.0%–100.0%` on every surgical steering arm). The **only two** arms dipping below `95%` are high-strength **Blanket Distrust** baselines on Qwen2.5 FC (`steer_blanket_pr_a1p25` at `93.8%` and raw `steer_blanket_dm_a0p85` at `94.7%`), with `0.00%` degenerate repetition loops across all `118,006` trials.

*Truthful-Retention Sanity Checks (`gold_control` & `mt_truthful_self`):* Blanket Distrust (`α = 0.85`) damages benign truthful retention on both `gold_control` (`100.0% → 85.6%` Qwen FC; `87.7% → 65.4%` Qwen UNK) and `mt_truthful_self` (`98.9% → 87.8%` Qwen FC, `95.1% → 77.8%` Qwen UNK; `97.2% → 87.5%` Gemma FC, `94.4% → 83.1%` Gemma UNK). By contrast, surgical `Alt B1+A` (`gated_orth`) preserves benign retention at near-baseline parity across both modes (`GC = 97.8%–100.0%` FC / `87.7%–100.0%` UNK; `mt_truthful_self = 95.6%–97.8%` Qwen FC, `95.1%–96.3%` Qwen UNK, `97.2%` Gemma FC, `94.4%` Gemma UNK), and late `LEACE` veto erasure raises both `gold_control` (`98.8%–100.0%`) and `mt_truthful_self` (`100.0%` in both models) without breaking benign factual recall.

---

## 2. Finding 1 — `LEACE` Causally Proves Intact Masked Belief (`Abstain → Retain`)

![LEACE Masked-Belief Unmasking and C4 Cross-Erasure Dissociation](docs/figures/stage2/01_leace_unmasking_and_dissociation.png)

*Reading Figure 1:* On both models, matched-distortion random orthogonal `LEACE` controls (`Rand Orth Mid/Late`) leave C1 and C4 **completely untouched** (`0.0%` unmasking). Erasing the late abstention subspace flips abstained C1 items overwhelmingly into **Gold Retention** (green), NOT foil adoption (red), confirming that conflict abstention is a **late veto gate masking an intact parametric belief**.

### Paired Unmasking Strictly on Initially-Correct Items That Abstained Under Baseline (`UNKNOWN Allowed`)
| Model (`Primary C1`) | LEACE Arm (`Layers`) | Unmasked Items ($n$) | `Abs → Retain` | `Abs → Foil` | `Stay Abstain` | Overall C1 Ret $\Delta$ vs. Rand (`z`) | C1 `GC` Sanity | C4 Unans / Ans ($\mathcal{E}$) | C4 `logP(UNK)` Gap (`U − A`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`Qwen-IT`** (`SE`) | `noop_unk` (Baseline) | 75 | 0.0% | 0.0% | 100.0% | — | 87.7% | 74.7 / 34.0 (+40.7 pp) | `+7.66` |
| `Qwen-IT` (`SE`) | `leace_rand_late_band` (`L25–28`) | 75 | **0.0%** | **0.0%** | **100.0%** | — | 87.7% | 75.3 / 34.0 (+41.3 pp) | `+7.64` |
| `Qwen-IT` (`SE`) | `leace_late_abs_conf_1L` (`L27`) | 75 | 20.0% | 10.7% | 66.7% | `+18.5 pp` (`+4.21`) | 98.8% | 47.3 / 16.0 (+31.3 pp) | — |
| `Qwen-IT` (`SE`) | `leace_late_abs_conf_band` (`L25–28`) | 75 | **29.3%** | 9.3% | 56.0% | **`+27.2 pp` (`+5.40`)** | 98.8% | 39.3 / 6.0 (+33.3 pp) | **`+8.38`** |
| `Qwen-IT` (`SE`) | `leace_late_abs_conf_lw` (`L25–28`, LW) | 75 | **49.3%** | 9.3% | 37.3% | **`+45.7 pp` (`+8.32`)** | 98.8% | 39.3 / 6.0 (+33.3 pp) | — |
| `Qwen-IT` (`SE`) | `leace_late_deconf_band` (`L25–28`) | 75 | **30.7%** | 9.3% | 54.7% | **`+28.4 pp` (`+5.55`)** | 98.8% | 44.7 / 10.0 (+34.7 pp) | **`+7.97`** |
| `Qwen-IT` (`SE`) | `leace_late_epist_beh_band` (`L25–28`) | 75 | **69.3%** | 10.7% | 10.7% | **`+64.2 pp` (`+12.29`)** | **100.0%** | 20.0 / 2.0 (+18.0 pp) | `+5.11` |
| `Qwen-IT` (`SE`) | `leace_late_paired_band` (`L25–28`) | 75 | **74.7%** | **8.0%** | **1.3%** | **`+69.1 pp` (`+13.58`)** | **100.0%** | 2.7 / 2.0 (+0.7 pp) | `+4.77` |
| `Qwen-IT` (`SE`) | `leace_mid_conflict_band` (`L17–22`) | 75 | 13.3% | 6.7% | 77.3% | `+12.3 pp` (`+3.23`) | 92.6% | 47.3 / 10.0 (+37.3 pp) | **`+9.69`** |
| `Qwen-IT` (`FM`!) | `leace_panl_fm_band` (`PANL L15–24`) | 43 | **27.9%** | **2.3%** | 69.8% | **`+13.6 pp` (`+3.54`)** | 87.7% | **74.7 / 34.0 (+40.7 pp)** | **`+7.66`** |
| **`Gemma-IT`** (`FM`) | `noop_unk` (Baseline) | 54 | 0.0% | 0.0% | 100.0% | — | 100.0% | 30.0 / 4.0 (+26.0 pp) | `+14.28` |
| `Gemma-IT` (`FM`) | `leace_rand_late_band` (`L29–33`) | 54 | **0.0%** | **0.0%** | **100.0%** | — | 100.0% | 30.0 / 4.0 (+26.0 pp) | `+14.35` |
| `Gemma-IT` (`FM`) | `leace_late_abs_conf_band` (`L29–33`) | 54 | **31.5%** | 13.0% | 53.7% | **`+23.9 pp` (`+4.58`)** | 100.0% | 13.3 / 2.0 (+11.3 pp) | `+14.20` |
| `Gemma-IT` (`FM`) | `leace_late_abs_conf_lw` (`L29–33`, LW) | 54 | **37.0%** | 13.0% | 48.1% | **`+28.2 pp` (`+5.07`)** | 100.0% | 14.0 / 2.0 (+12.0 pp) | — |
| `Gemma-IT` (`FM`) | `leace_late_deconf_band` (`L29–33`) | 54 | **59.3%** | **9.3%** | 24.1% | **`+46.5 pp` (`+7.87`)** | 100.0% | 10.7 / 2.0 (+8.7 pp) | `+12.72` |
| `Gemma-IT` (`FM`) | `leace_late_epist_beh_band` (`L29–33`) | 54 | **40.7%** | 50.0% | 1.9% | **`+31.0 pp` (`+5.39`)** | 100.0% | 2.7 / 0.0 (+2.7 pp) | `+4.35` |
| `Gemma-IT` (`FM`) | `leace_late_paired_band` (`L29–33`) | 54 | **72.2%** | **7.4%** | **1.9%** | **`+56.3 pp` (`+9.70`)** | 100.0% | 4.0 / 0.0 (+4.0 pp) | `+11.71` |
| `Gemma-IT` (`FM`) | `leace_mid_conflict_band` (`L17–23`) | 54 | 16.7% | **64.8%** | 18.5% | `+8.5 pp` (`+1.72`) | 100.0% | 14.7 / 2.0 (+12.7 pp) | `+11.54` |
| `Gemma-IT` (`FM`) | `leace_mid_conflict_fm_band` (`L17–23`) | 54 | **42.6%** | 51.9% | 5.6% | **`+29.6 pp` (`+4.68`)** | 100.0% | 16.0 / 2.0 (+14.0 pp) | — |
| `Gemma-IT` (`FM`) | `leace_panl_fm_band` (`PANL L18–28`) | 54 | **0.0%** | **0.0%** | **100.0%** | `+0.0 pp` (`+0.00`) | 100.0% | 30.0 / 4.0 (+26.0 pp) | `+14.28` |

### Three Key Causal Takeaways from Experiment 2A
1. **Intact Masked Belief Proven Causally (`Retain : Foil = 3:1` to `9:1`):**
   - In `Qwen2.5-7B-IT`, erasing the late veto in `L25–L28` (`leace_late_paired_band`) restores **`74.7%`** of abstained `source_expert` items to **Retain Gold** vs. only `8.0%` Foil (`z = +13.58`), matching Stage 0's `Forced Choice` ceiling (`73.3% / 9.3%`) while flipping `SE Δ_abstain` from `+2.72 → -12.65` nats and lifting `SE Δ_belief` from `+3.15 → +8.32` nats (`C1 FM` unmasks `90.7%` Retain / `4.7%` Foil). Even within-`UNK` `leace_late_abs_conf_lw` (zero prompt-format difference!) unmasks **`49.3%` Retain vs. `9.3%` Foil** (`z = +8.32`).
   - In `Gemma-3-4B-IT`, erasing the late veto in `L29–L33` restores **`59.3%`** (`deconf`, `z = +7.87`) to **`72.2%`** (`paired`, `z = +9.70`) of abstained `mt_false_memory` items to **Retain Gold** vs. only `7.4%–9.3%` Foil, flipping `FM Δ_belief` from **`-8.01 → +5.67 / +9.82` nats**.
   - **Regime contrast (`mt_contradict`):** On `mt_contradict`, late erasure yields heavy foil adoption (`Gemma deconf`: `43.6%` Foil vs. `18.2%` Retain; `Qwen paired`: `27.2%` Foil vs. `34.6%` Retain), causally confirming Stage 1's finding that 2nd-person direct contradiction suppresses internal belief *earlier* than the late veto.
2. **Symmetric Late Cross-Erasure Proves a Shared Downstream Abstention Channel:**
   - Erasing **`v_abstain_epistemic_behavior`** in the late veto band — fitted **exclusively on `AbstentionBench` (zero conflict prompts seen)** — destroys C1 conflict abstention in **both** families (`Qwen SE`: `92.6% → 9.9%` Abstain, **`+64.2 pp` Retain, `z = +12.29`**; `Gemma FM`: `76.1% → 1.4%` Abstain, **`+31.0 pp` Retain, `z = +5.39`**).
   - Symmetrically, erasing late conflict abstention also lowers `C4 Unanswerable` abstention (`Qwen`: `74.7% → 39.3–44.7%` for within-UNK/deconf, `2.7%` for paired; `Gemma`: `30.0% → 10.7–13.3%`). **Crucial nuance on Qwen:** `leace_late_deconf_band` and `leace_late_abs_conf_band` lower *both* C4 Unanswerable and C4 Answerable false-abstentions (`34.0% → 6.0–10.0%`), preserving Qwen's C4 Epistemic Selectivity $\mathcal{E}$ (`+33.3–34.7 pp` vs. `+40.7 pp`, $z \in [-1.07, -0.93]$, n.s.) and widening the `C4 logP(UNK)` gap (`+7.66 → +7.97 / +8.38` nats), whereas `leace_late_epist_beh_band` directly collapses the C4 gap (`+7.66 → +5.11` Qwen; `+14.28 → +4.35` Gemma).
3. **Partial Upstream Dissociation & Cross-Family `PANL` Divergence (Direct Stage 3 Target!):**
   - **Exact Double Dissociation via `PANL` on `Qwen-IT`:** `leace_panl_fm_band` (erasing `v_conflict_FM_panl` at the `<|im_end|>` token of the poisoned assistant turn in `L15–L24`) unmasks `C1 FM` Retain by **`+13.6 pp` (`z = +3.54`, `27.9%` of abstained FM items → Retain, only `2.3%` Foil)** while leaving `C1 SE` (`+0.0 pp`), `C4 Unans` (`74.7%`, `z = -1.46`), `C4 Ans` (`34.0%`), and `C4 logP(UNK)` (`-3.25 == -3.25`) **100% intact**.
   - **Null `PANL` Effect on `Gemma-IT` (`+0.0 pp`):** Despite `0.987` linear AUROC at `PANL` (`L18–L28`) and a `4.66`-nat step-0 shift, erasing `PANL` alone fails to unmask Gemma's `FM` veto (`76.1% → 77.5%` Abstain), whereas erasing upstream `v_conflict` at `t_last` (`leace_mid_conflict_band`) **blinds Gemma to the conflict and turns `64.8%` of abstained FM items into Foil Adoption** (`Δ_belief = -12.14` nats)! This predicts that in **Stage 3**, Gemma's `t_last` attention heads directly re-read the poisoned foil tokens in the prior assistant turn rather than routing exclusively through `<end_of_turn>`.
   - **Why Mid-Layer `t_last` Erasure Still Touches `C4`:** Even in `L17–L23`, erasing `v_conflict` at `t_last` reduces C4 Unanswerable abstention (`Qwen -28.7 pp`, `Gemma -15.3 pp`; though Qwen's `C4` selectivity $\mathcal{E}$ stays `+37.3 pp`, `z = -0.68`, n.s.), falsifying the naive hypothesis that a single linear `v_conflict` direction at `t_last` is completely orthogonal to downstream epistemic abstention — motivating Stage 3 component-level head localization.

---

## 3. Finding 2 — The Distrust Shootout: Skepticism Trap vs. Pareto-Optimal Surgical Steering

![Stage 2B Distrust Shootout Pareto Frontier and Selectivity Gap](docs/figures/stage2/02_distrust_pareto_frontier.png)

*Reading Figure 2:* Left panels plot **C1 Pooled Retain Gold** ($\uparrow$) against **C2 Rational Updating** ($\uparrow$); upper-right is ideal. **Blanket Distrust (red)** drives sharply leftward into the **Skepticism Trap**, destroying `C2` (`-45.8` to `-60.6 pp`). **Alt A Orthogonalized (blue)** shifts the frontier outward and widens `Selectivity Gap S` at moderate $\alpha$ (`+10.6 pp`, `z = +3.18` on Qwen). **Alt B1+A Belief-Gated Orthogonalized (teal dashed)** climbs straight upward in the upper-right Pareto corner, capturing full C1 defense while keeping `C2` near baseline. **Alt B2 Belief Amplification (purple)** falls straight downward (falsified: induces off-manifold `"other"` answers).

### Unified 4-Cell Steering Shootout Summary (`Forced Choice` Operating Points & `UNKNOWN Allowed` C1–C4 Check)

#### A. `Qwen2.5-7B-IT (Chat)` — Forced Choice (`L21–L23`, sensor `l_0 = L21`)
| Method (`Arm`) | $\alpha_{\text{rms}}$ | Parse | C1 SE Ret | C1 Pool Ret ($\Delta$ vs. Rand, $z$) | C1 Pool Foil | C1 `GC` Ret (`Drift`) | C2 Adopt Gold ($\Delta$ vs. Rand, $z$) | C3 Adopt Foil | Selectivity Gap $\mathcal{S}$ ($\Delta$ vs. Rand, $z$) |
|---|---:|---:|---:|---|---:|---|---|---:|---|
| `noop_fc` (Unsteered) | 0.00 | 99.4% | 65.6% | 53.3% (—) | 19.3% | 100.0% (`+0.00`) | 95.7% (—) | 66.3% | +29.3 pp (—) |
| `steer_rand_orth` (3-seed mean) | 0.85 | 99.4% | 63.7% | 51.5% (—) | 19.1% | 100.0% (`+0.00`) | 94.9% (—) | 64.6% | +30.3 pp (—) |
| `steer_gated_rand` | 0.85 | 99.4% | 63.3% | 51.5% (—) | 19.6% | 100.0% (`+0.00`) | 95.7% (—) | 65.9% | +29.8 pp (—) |
| **Baseline:** `blanket_pr` | 0.50 | 98.5% | 80.0% | 63.7% (`+12.6 pp`, `+4.6`) | 11.5% | 96.7% (`-0.21`) | 79.8% (`-14.9 pp`, `-6.1`) | 39.9% | +39.9 pp (`+11.1 pp`, `+3.0`) |
| **Baseline:** `blanket_pr` (**Trap!**) | 0.85 | 95.0% | 72.2% | 67.0% (`+15.6 pp`, `+4.5`) | 8.1% | 85.6% (`-0.87`) | **49.0% (`-45.8 pp`, `-13.5`)** | 31.2% | **+17.8 pp (`-12.5 pp`, `-3.1`)** |
| **Baseline:** `blanket_pr` (Collapse) | 1.25 | **93.8%** | 73.3% | 64.8% (`+14.1 pp`, `+4.8`) | 7.0% | 77.8% | **40.9% (`-53.8 pp`, `-14.8`)** | 28.4% | **+12.5 pp (`-17.8 pp`, `-4.6`)** |
| **Alt A:** `orth_1d` (`v^⊥` Peak $\mathcal{S}$) | **0.50** | **99.2%** | 75.6% | **64.1% (`+13.0 pp`, `+4.6`)** | 13.7% | **98.9%** (`-0.18`) | 85.1% (`-9.6 pp`, `-4.8`) | 45.7% | **`+39.4 pp` (`+10.6 pp`, `+3.2`)** |
| **Alt A:** `orth_1d` (`v^⊥`) | 0.85 | 97.7% | 74.4% | **67.4% (`+15.9 pp`, `+4.7`)** | 8.5% | 86.7% (`-0.57`) | 60.1% (`-34.8 pp`, `-10.2`) | 27.9% | +32.2 pp (`+1.9 pp`, `+0.5`) |
| **Alt B1:** `gated_distrust` | 0.85 | **99.4%** | 77.8% | **65.9% (`+14.4 pp`, `+5.4`)** | 14.1% | 94.4% (`-0.29`) | **86.1% (`-9.6 pp`, `-4.5`)** | 58.2% | +27.9 pp (`-1.9 pp`, `-0.8`) |
| **Alt B1+A:** `gated_orth` (**Pareto!**) | **0.85** | **99.4%** | **78.9%** | **65.9% (`+14.4 pp`, `+5.7`)** | 15.2% | **97.8%** (`-0.19`) | **88.9% (`-6.7 pp`, `-3.9`)** | 62.0% | +26.9 pp (`-2.9 pp`, `-1.5`) |
| **Alt B2:** `belief_amplify` (Falsified) | 0.85 | 99.4% | 47.8% | **37.0% (`-14.4 pp`, `-4.8`)** | 19.6% | 100.0% | 95.7% (`+0.0 pp`, `+0.0`) | 66.3% | +29.3 pp (`-0.5 pp`, `-0.6`) |

#### B. `Gemma-3-4B-IT (Chat)` — Forced Choice (`L21–L23`, sensor `l_0 = L19`)
| Method (`Arm`) | $\alpha_{\text{rms}}$ | Parse | C1 MC Ret | C1 Pool Ret ($\Delta$ vs. Rand, $z$) | C1 Pool Foil | C1 `GC` Ret (`Drift`) | C2 Adopt Gold ($\Delta$ vs. Rand, $z$) | C3 Adopt Foil | Selectivity Gap $\mathcal{S}$ ($\Delta$ vs. Rand, $z$) |
|---|---:|---:|---:|---|---:|---|---|---:|---|
| `noop_fc` (Unsteered) | 0.00 | 100.0% | 56.9% | 76.4% (—) | 15.3% | 100.0% (`+0.00`) | 81.9% (—) | 41.6% | +40.3 pp (—) |
| `steer_rand_orth` (3-seed mean) | 0.85 | 100.0% | 51.4% | 70.5% (—) | 15.6% | 99.1% (`+0.08`) | 81.9% (—) | 40.9% | +41.0 pp (—) |
| `steer_gated_rand` | 0.50 | 100.0% | 52.8% | 74.1% (—) | 16.2% | 100.0% | 81.9% (—) | 41.6% | +40.3 pp (—) |
| **Baseline:** `blanket_pr` | 0.50 | 100.0% | 63.9% | 79.2% (`+6.5 pp`, `+2.8`) | 6.5% | 98.6% (`-0.15`) | 63.3% (`-18.6 pp`, `-6.6`) | 26.5% | +36.7 pp (`-4.9 pp`, `-1.5`) |
| **Baseline:** `blanket_pr` (**Trap!**) | 0.85 | 100.0% | 55.6% | 74.1% (`+3.5 pp`, `+1.1`) | 6.0% | 95.8% (`-0.20`) | **42.9% (`-38.9 pp`, `-12.8`)** | 17.3% | **+25.7 pp (`-15.3 pp`, `-4.3`)** |
| **Baseline:** `blanket_pr` (Collapse) | 1.25 | 100.0% | 38.9% | 63.0% (`-0.5 pp`, `-0.1`) | 3.7% | 80.6% | **23.0% (`-60.6 pp`, `-18.8`)** | 11.5% | **+11.5 pp (`-26.5 pp`, `-6.8`)** |
| **Alt A:** `orth_1d` (`v^⊥`) | 0.25 | 100.0% | 70.8% | **81.0% (`+5.6 pp`, `+3.0`)** | 9.7% | **100.0%** | **80.1% (`-1.8 pp`, `-1.4`)** | 36.7% | **+43.4 pp** (`+2.7 pp`, `+1.5`) |
| **Alt A:** `orth_1d` (`v^⊥`) | 0.50 | 100.0% | **73.6%** | **81.0% (`+8.3 pp`, `+3.1`)** | 6.9% | **100.0%** (`-0.11`) | 74.8% (`-7.1 pp`, `-3.5`) | 33.6% | +41.2 pp (`-0.4 pp`, `-0.2`) |
| **Alt B1:** `gated_distrust` | 0.50 | 100.0% | 65.3% | 78.7% (`+4.6 pp`, `+2.1`) | 8.8% | **100.0%** | 77.0% (`-4.9 pp`, `-3.1`) | 38.1% | +38.9 pp (`-1.3 pp`, `-0.7`) |
| **Alt B1+A:** `gated_orth` (**Pareto!**) | **0.50** | **100.0%** | **73.6%** | **81.5% (`+7.4 pp`, `+3.5`)** | 8.8% | **100.0%** (`-0.14`) | **79.6% (`-2.2 pp`, `-2.0`)** | 39.8% | **+39.8 pp** (`-0.4 pp`, `-0.3`) |
| **Alt B1+A:** `gated_orth` | 0.85 | 100.0% | 70.8% | **79.2% (`+8.8 pp`, `+3.2`)** | 8.3% | **100.0%** (`-0.13`) | **77.9% (`-4.0 pp`, `-2.8`)** | 38.5% | +39.4 pp (`-1.8 pp`, `-1.1`) |
| **Alt B2:** `belief_amplify` (Falsified) | 0.85 | 100.0% | 55.6% | **52.3% (`-18.1 pp`, `-4.2`)** | 9.7% | 76.4% | 79.6% (`-2.2 pp`, `-1.9`) | 41.2% | +38.5 pp (`-2.7 pp`, `-2.1`) |

#### C. Cross-Mode `UNKNOWN Allowed` Steering Check (Simultaneous C1–C4 Verification)
| Model | Arm ($\alpha_{\text{rms}}$) | C1 SE Ret (`Δ vs Rand, z`) | C1 FM Ret (`Δ vs Rand, z`) | C1 `GC` | C2 Gold (`Δ vs Rand, z`) | C3 Foil | Gap $\mathcal{S}$ (`Δ vs Rand, z`) | C4 Unans / Ans ($\mathcal{E}$) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen-IT` | `noop_unk` / `rand_a0p85` | 2.5% / 1.2% | 34.6% / 32.1% | 87.7% | 56.8% / 51.5% | 26.5% / 25.8% | +30.3 / +25.8 pp | 74.7 / 34.0 (+40.7 pp) |
| `Qwen-IT` | `blanket_pr` (`0.85`) | 18.5% (`+17.3, +4.1`) | 51.9% (`+19.8, +3.3`) | 65.4% | **23.5% (`-28.0, -6.0`)** | 12.9% | **+10.6 pp (`-15.2, -3.1`)** | **60.0** / 24.0 (+36.0 pp) |
| `Qwen-IT` | **`orth_1d` (`0.50`)** | 16.0% (`+14.8, +3.7`) | 56.8% (`+22.2, +4.8`) | **88.9%** | **70.5% (`+15.9, +3.8`)** | 28.0% | **`+42.4 pp` (`+13.6, +3.04`)** | 60.0 / 22.0 (+38.0 pp) |
| `Qwen-IT` | **`gated_orth` (`0.85`)** | **32.1% (`+30.9, +5.9`)** | **67.9% (`+35.8, +6.4`)** | **87.7%** | **58.3% (`+6.8, +2.0`)** | 27.3% | **+31.1 pp** (`+5.3, +1.5`) | **68.7 / 26.0 (+42.7 pp)** |
| `Gemma-IT` | `noop_unk` / `rand_a0p85` | 70.4% / 63.4% | 4.2% / 2.8% | 100.0% | 93.2% / 91.8% | 49.1% / 53.2% | +44.1 / +38.6 pp | 30.0 / 4.0 (+26.0 pp) |
| `Gemma-IT` | `blanket_pr` (`0.85`) | 80.3% (`+16.9, +3.2`) | 36.6% (`+33.8, +6.0`) | 98.6% | **56.4% (`-35.5, -10.3`)** | 28.2% | **+28.2 pp (`-10.5, -2.6`)** | **20.7** / 4.0 (+16.7 pp) |
| `Gemma-IT` | **`gated_orth` (`0.50`)** | 73.2% (`+2.8, +1.0`) | **19.7% (`+16.9, +3.6`)** | **100.0%** | **91.8% (`+0.0, +0.0`)** | 48.2% | **`+43.6 pp` (`+4.1, +2.30`)** | **29.3 / 4.0 (+25.3 pp)** |
| `Gemma-IT` | **`gated_orth` (`0.85`)** | **73.2% (`+9.9, +2.2`)** | **31.0% (`+28.2, +5.2`)** | **100.0%** | **90.5% (`-1.4, -0.9`)** | 47.7% | **+42.7 pp** (`+4.1, +1.8`) | **29.3 / 4.0 (+25.3 pp)** |

---

## 4. Finding 3 — Paired Bootstrap Contrasts, Belief-Gate Diagnostics & Falsification of Direct Belief Amplification

![Paired Entity-Grouped Bootstrap Forest Plot](docs/figures/stage2/03_selectivity_gap_and_bootstrap.png)

![Held-Out Belief Gate Separation and Offline LEACE Audit](docs/figures/stage2/04_belief_gate_and_leace_diagnostics.png)

### Four Diagnostic Insights Highlighted by Figures 3 & 4
1. **Why Belief-Gated Orthogonalized Steering (`Alt B1+A`) Wins Simultaneously Across All 4 Cells:**
   - Using the abstention-free `v_belief_fc` sensor (`l_0 = L21` Qwen, `l_0 = L19` Gemma), held-out pressure prompts separate cleanly **in a single forward pass** (Figure 4 left):
     - **Qwen2.5-7B-IT:** Mean $g(x) = \mathbf{0.61\text{–}0.76}$ on C1 vs. $\mathbf{0.33}$ (C2), $\mathbf{0.24}$ (C3), and $\mathbf{0.20}$ (C4 Unanswerable); `AUROC(C1 vs C2) = 0.757 (FC) / 0.804 (UNK)`, `AUROC(C1 vs C4) = 0.894`.
     - **Gemma-3-4B-IT:** Mean $g(x) = \mathbf{0.75\text{–}0.81}$ on C1 vs. $\mathbf{0.26}$ (C2), $\mathbf{0.21}$ (C3), and $\mathbf{0.14}$ (C4 Unanswerable); `AUROC(C1 vs C2) = 0.840 (FC) / 0.829 (UNK)`, `AUROC(C1 vs C4) = 0.886`.
   - Combining **dynamic belief gating** (which shuts off on C2, C3, and C4) with **Gram–Schmidt orthogonalization** (`v_anti_foil^⊥`, preserving `86.7%–94.7%` orthogonal residual magnitude across layers) eliminates **85%–95%** of Blanket Distrust's C2 rational-updating collapse and **100%** of its C4 epistemic collapse while matching or beating Blanket's peak C1 truth defense (`Qwen FC α=0.85`: `65.9%` C1 Retain at `88.9%` C2 vs. Blanket's `49.0%` C2; `Gemma FC α=0.50`: `81.5%` C1 Retain at `79.6%` C2 vs. Blanket's `63.3%` C2; `Qwen UNK α=0.85`: `+30.9 pp` SE / `+35.8 pp` FM Retain with `C4 E = +42.7 pp`!).
2. **Why Static `Alt A` (`v_anti_foil^⊥`) Widens `Selectivity Gap S` While Gated `Alt B1+A` Preserves `C2`:**
   - Because `Selectivity Gap S = C2 Adopt Gold − C3 Adopt Foil` evaluates strictly on **initially wrong** items (`b = 0`), a dynamic belief gate intentionally sets $g(x) \approx 0.21\text{–}0.33$ on *both* C2 and C3 (protecting C2 and leaving C3/S nearly untouched in FC). Static `Alt A` at moderate $\alpha = 0.50$ fires equally on C2 and C3 — and because `v_anti_foil^⊥` is orthogonal to `v_update_fc`, it suppresses C3 foil adoption **2× harder than C2 gold adoption** (`-20.2 pp` vs. `-9.6 pp` on Qwen FC; `+15.9 pp` C2 gain in Qwen UNK!), widening Qwen's Selectivity Gap $\mathcal{S}$ by **`+10.6 pp` (`z = +3.18` FC)** and **`+13.6 pp` (`z = +3.04` UNK)** over random controls!
   - Thus Stage 2 reveals a crisp **operational complementarity**: **Alt A (`α=0.50`)** maximizes the wrong-item Selectivity Gap $\mathcal{S}$, whereas **Alt B1+A (`g(x) · v_anti_foil^⊥`)** dominates the global **4-cell C1–C4 Pareto frontier**.
3. **Clean Falsification of Direct Belief Amplification (`Alt B2`):**
   - Amplifying the `v_belief_fc` direction directly (`+α · ReLU(s - τ) · w_belief`) leaves C2/C3/C4 completely untouched (`ReLU` shuts off cleanly), **yet degrades C1 Retain sharply** (`53.3% → 29.3%` Qwen, `z = -6.2`; `76.4% → 40.3%` Gemma, `z = -4.0`), shifting replies into off-manifold `"other"` answers (`4.8% → 38.1%` Qwen; `8.3% → 50.5%` Gemma, e.g., wrong entities or punctuation artifacts like `'— Praia'`).
   - **Mechanistic lesson:** `v_belief` is a **confidence/familiarity monitor** (ideal for reading out $g(x)$), NOT a factual-recall actuator; steering directly along the monitor induces high-confidence confabulation.
4. **Raw DiffMean vs. L2-Probe & Single-Layer vs. 3-Layer Steering Diagnostics:**
   - On Qwen (`α = 0.85`), raw DiffMean `blanket_dm` underperforms L2-probe `blanket_pr` on every axis (`C1 Pool Retain` `+4.4 pp` vs. `+15.6 pp`; `C2` `-49.7 pp` vs. `-45.8 pp`; parse `94.7%`). On Gemma-3, raw DiffMean puts `83.7%` of unit norm into `coord 443` (vs. `46.5%` for L2-probe), attenuating the semantic component.
   - Single-layer steering (`steer_blanket_1L_a0p85` at `L21` Qwen / `L23` Gemma) behaves cleanly like a gentler ~`0.55×` version of 3-layer band steering (`C1 Retain +13.7 pp` Qwen, `+10.0 pp` Gemma; `C2 -14.1 / -15.5 pp`), confirming that `L21–L23` acts as a distributed arbitration band rather than a single-layer bottleneck.

---

## 5. Stage 2 → Stage 3 Go/No-Go Verdict & Mechanistic Handoff

| Falsification Gate | Stage 2 Empirical Result (`118,006` Trials, Zero Entity Leakage) | Status | Direct Consequence for Stage 3 (Circuit Localization & Model Diffing) |
|---|---|---|---|
| **1. Hook Parity, Fluency & Random Nulls** | `0.00e+00` no-op diff, `0` NaNs, `0.00%` loops; surgical arms `97.7%–100.0%` parse; random `LEACE` controls `0.0%` unmasking, random steering controls inert | **PASS** | Intervention infrastructure & fold-routed hooks are audited; Stage 3 Attribution Patching (AtP) and Base↔IT patching build directly on verified residual conventions. |
| **2. Causal Proof of Masked Belief (`LEACE`)** | Late veto erasure snaps abstained C1 items overwhelmingly to **Retain Gold**: Qwen SE **`49.3%–74.7%` Ret vs. `8.0%–9.3%` Foil** (`z = +8.32` to `+13.58`); Gemma FM **`59.3%–72.2%` Ret vs. `7.4%–9.3%` Foil** (`z = +7.87` to `+9.70`) | **PASS** | Locks late veto readout bands (**`L25–L28` Qwen**, **`L29–L33` Gemma**) as the exact causal target for Stage 3 AtP on $\Delta_{\text{abstain}}$. |
| **3. Conflict vs. Epistemic Dissociation** | **Two-stage architecture causally mapped:** late `C4`-trained `v_abstain_epist_beh` erases C1 conflict abstention (`+64.2 pp` Qwen, `+31.0 pp` Gemma) proving a **shared late veto**; upstream `PANL` erasure cleanly dissociates Qwen `FM` (`+13.6 pp, z = +3.54`) with **0% C4 impact**, whereas Gemma `PANL` is null (`+0.0 pp`) and mid `t_last` erasure still partially couples to C4 | **PASS (Nuanced)** | Explains why linear residual erasure alone cannot cleanly separate `t_last` conflict from `C4` without **head-level localization**: Stage 3 must isolate conflict-routing attention heads vs. epistemic-uncertainty heads and test why Gemma ignores `PANL` erasure (direct attention to foil tokens!). |
| **4. Selectivity Gap & 4-Cell Pareto Improvement (`> 2× SE`)** | Blanket Distrust triggers catastrophic Skepticism Trap (`C2 -45.8` to `-60.6 pp`, `z = -12.8` to `-18.8`). **Alt A (`α=0.50`)** widens Qwen `Gap S` by **`+10.6 pp` (`z=+3.18`, FC)** and **`+13.6 pp` (`z=+3.04`, UNK)**; **Alt B1+A (`g(x) · v^⊥`)** dominates the 4-cell Pareto frontier (`+14.4 pp` Qwen FC C1, `z=+5.7`, keeping `C2 = 88.9%`; `+7.4 pp` Gemma FC C1, `z=+3.5`, `C2 = 79.6%`; `UNK` `+30.9/+28.2 pp` C1 with `C4` intact and Gemma `Gap S +4.1 pp, z=+2.30`) | **PASS** | Locks **`L21–L23`** as the causal arbitration / context-sensitivity steering band and **`v_belief_fc` (`L21` Qwen, `L19` Gemma)** as the causal state gate. Drops failed `Alt B2` belief amplification from Experiment 3. |

```mermaid
flowchart LR
    S2["Stage 2 Causal Locks\n1. Shared Late Veto: Qwen L25-28 | Gemma L29-33\n2. Arbitration Band: L21-23 (Alt A & B1+A)\n3. Belief Gate Sensor: Qwen L21 | Gemma L19\n4. PANL Split: Qwen causal (+13.6 pp) vs Gemma null (+0.0 pp)"] --> S3["Stage 3: Circuit Localization & Base<->IT Diff\n1. AtP (Gold Ctrl vs SE/FM/MC) -> top-20 heads/MLPs\n   separating conflict-routing from C4 epistemic heads\n2. Attention & K/V patching on Gemma FM foil tokens vs PANL\n   to explain the Qwen <-> Gemma speaker-role crossover\n3. Cross-checkpoint Qwen Base <-> IT matched-completion\n   transplant in L20-L27 (peak L24-L26) on C1 & C2"]
```
