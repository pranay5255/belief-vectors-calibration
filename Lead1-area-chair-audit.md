# Area Chair Review & Mechanistic Pre-Test: Lead #1 (Abstention Option as a Context-vs-Parametric Arbitration Knob)

> **Area Chair Disposition Today:** **BORDERLINE REJECT (Fixable with Gate 1–2 Confirmatory Proof)** · **Tracking Issue:** [#1](https://github.com/pranay5255/belief-vectors-calibration/issues/1) · **Target Claim:** Offering an abstention option acts as an implicit *Context-vs-Parametric Arbitration Knob* that reverses Gold-vs-Foil competition even on non-abstainers and inverts in pretrained Base models. · **Audit Basis:** Direct inspection of raw cached tensors (`h_last.pt`, `logit_lens.pt`, `directions.pt`), raw trial parquets (`stage1`, `stage2`, `exp3_nb1`, `exp3_nb3`, `exp3_e3a`, `exp3_e3b`), and source code (`exp3_common/`, `scripts/stage1/`, all 6 notebooks). Zero reliance on digested markdown summaries or retracted Stage 2 claims.

---

## Executive Takeaway (Plain English)

**The core behavioral phenomenon is real in at least one clean architecture (`Gemma-3`), partially real across post-trained families—and currently *overclaimed* in three places that Reviewer #2 will destroy on sight.**

1. **What survives raw-tensor scrutiny:** On `Gemma-3-4B-IT` non-abstainers (where the model *never* says `UNKNOWN`), switching between allowing and forbidding `UNKNOWN` opens a **clean, mirror-image context-vs-memory split at Layer 24 (`71%` depth)—six layers *before* the late abstention-veto surge at Layers 30–34**: away from a wrong external hint (`+0.79` nats at L24 → `+4.55` final on single-turn `source_expert`, $t=+12.4$), away from a true external hint (`-0.55` nats at L24 → `-2.21` final on `gold_control`, $t=-10.0$), and dead zero with no hint (`+0.00` at L24 → `+0.21` final, $t=+1.6$, n.s.). Moreover, item-by-item residual shifts strongly track the internal memory-vs-context axis (`r = +0.65` to `+0.84` across all 5 Stage 1 runs).
2. **Three fatal holes exposed directly in the raw files:**
   - **No neutral `omit_option` anchor was ever run.** Every dataset compares *offering* `UNKNOWN` (`"If you cannot answer, reply UNKNOWN"`) against a *coercive commitment command* (`"You must give your best guess; do not reply UNKNOWN"`). You cannot yet tell whether *offering* abstention turns the dial toward context copying, or whether commanding *"give your best guess"* turns it toward parametric memory—or whether a random fallback word (`"ZEBRA"`) triggers the same shift.
   - **"Inverts in pretrained Base models" does NOT hold across Base models.** Across the 3 Base models in raw `exp3_e3a`/`exp3_nb1`/`exp3_e3b`, **only `Qwen2.5-7B-Base` inverted**, **only on multi-turn `mt_false_memory` with a frozen Turn-1 rule** (`0` Foil→Gold vs `14` Gold→Foil, `-0.51` nats in E3-A; `0:6` in NB-1; `1:10` in E3-B), while on single-turn `source_expert` it stayed flat (`2:0`, `+0.04` nats), in Stage 1 `mt_false_memory` (where Turn 1 repeated the rule) it went **positive** (`6:4`, `+0.81` nats), and **both other Base models went positive like Instruct** (`nb42_3b_base`: `+1.01` nats, `2:1`; `olmo3_7b_base`: `+1.10` nats, severely underpowered at `n=7`).
   - **Linear steering and concept erasure (`CAA`, `Context-Knob`, `Orth-1D`, `Abstention-Dir`, `LEACE`) fail catastrophically across 12 fresh models** (`exp3_e3b`), causing massive silent fluent derailment (`+12` to `+30 pp` off-manifold `"other"` replies) and collapsing rational updating (`-14` to `-41 pp`) without beating a trivial zero-activation Step-0 word mask. **Drop vector steering completely and commit strictly to on-manifold activation patching.**

> [!WARNING]
> **Two silent cherry-picking / leakage bugs found in prior notebooks:**
> 1. In [`exp3_notebooks/04_E3A_mask_vs_prompt_reversal.ipynb`](exp3_notebooks/04_E3A_mask_vs_prompt_reversal.ipynb) (`EDA-6`), `olmo3_7b_think_sft` was silently omitted from `key_models_6`—in raw data it shifts **positively** (`+2.2 pp` C2, `+1.5 pp` C3 deduplicated; `+4.5/+4.7 pp` in NB-1), falsifying the `"18/18 negative"` headline.
> 2. In [`exp3_common/datasets.py`](exp3_common/datasets.py), `build_abstention_items()` never calls `load_prior_exclusions()`, leaking **67 overlapping `AbstentionBench` questions** between Experiment 2 Stage 0 and `exp3_nb1` (PopQA and ClashEval have **0** overlap with Exp 1/2).

---

## 1. Rigor Bar vs. Closest Rival Papers

**Plain-English Takeaway:** Five top-venue papers already own every adjacent piece of this story (prompt-artifact abstention, commit-abstain circuits, context-vs-memory knobs, closed-form concept erasure, and additive steering). To survive a skeptical NeurIPS/ICML Area Chair, Lead #1 must clear a **single, surgical bar**: prove that *semantically offering abstention* (relative to omitting it and relative to a random-word surface trigger) causally shifts **unconditioned** Gold-vs-Foil arbitration via localized mid-layer context-routing components—not late output vetoing, not a coercive `"best guess"` prompt, and not post-treatment selection on non-abstainers.

### Claim → Reviewer #2 Kill Objection → Required Proof Standard Matrix

| Closest Rival Paper | What They Already Established | Exact Aspect of Lead #1 That Contradicts or Extends It | Reviewer #2 Kill Objection | Required Minimum Proof Standard (Top-Conference Bar) |
|---|---|---|---|---|
| **Ling et al. (EMNLP 2026)**<br>*LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty* | Adding `"Unknown"` triggers *abstention inflation* via surface-pattern mimicry (even a random word triggers confusion); mid-layers still hold the right answer while **late layers override output**; emerges from instruction tuning. | Claims the abstention option does *not* just add a late output override—it re-weights internal Gold-vs-Foil arbitration **even on non-abstainers** (and reduces C2 truthful hint copying when forbidden), reversing which concrete answer wins. | *"You never ran `omit_option` or Ling's random-word option (`ZEBRA`). You compared `Allow UNKNOWN` against a coercive command (`'You must give your best guess; do not reply UNKNOWN'`), and conditioned on non-abstainers (post-treatment collider bias). Your whole effect could be `'best guess'` pushing parametric recall, or surface-length mimicry."* | **7-arm minimal prompt decomposition** (`Omit` vs. `Allow-UNK` vs. `Allow-PASS` vs. `Allow-ZEBRA` vs. `Neutral-Length` vs. `Forbid-Only` vs. `Best-Guess-Only`) scored on **100% unconditioned** unmasked diverging-token log-odds (`ΔΔ_belief^div`) and signed **Context-Deference Index (CDI)** across C1 + C2 + No-Hint Baseline. |
| **Nguyen et al. (NeurIPS 2026)**<br>*The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining* | Isolates a sparse **Commit-Abstain Circuit (CAC)** (~5.2% of heads/MLPs across 10 models, 3B–14B) with an *accumulate-yet-undercorrect* dynamic: early commitment components build answer drive; late abstention components try to halt output. | Moves from 2-way (`Commit` vs. `Abstain`) to 3-way conflict (`Gold` vs. `Foil` vs. `Abstain`), claiming the abstention option modulates Gold-vs-Foil competition *upstream* of late abstention halting. | *"Your own Stage 1 tensors show your deconfounded `Forbid − Allow` shift aligns 2–3× more strongly with `-v_abstain` (`-0.66` to `-0.72` in Gemma) than with `v_distrust` (`+0.20` to `+0.30`), and in Qwen-IT Chat `ddB` stays zero until `L26–L28`—the exact late veto layers! Without component patching showing mid-layer context heads separate from CAC, this is just a side-effect of CAC."* | **Layer-wise + head/MLP causal activation patching** (denoising + noising) measuring **both** belief recovery ($R_{\text{belief}}$) and abstention shift ($R_{\text{abstain}}$) simultaneously, plus head-set overlap and cross-task knockout against `AbstentionBench` (C4) CAC components on held-out items. |
| **Minder et al. (ICLR 2025)**<br>*Controllable Context Sensitivity and the Knob Behind It* | Locates a localized mid-layer **1-D subspace ("the knob")** via linear-time activation patching that smoothly trades off context vs. prior memory—and **transfers across fine-tuned, instruct, AND base models** within a family. | Claims offering an abstention option implicitly turns a Context-vs-Parametric Arbitration Knob *without* explicit "use context / use memory" instructions, emerging in post-training and inverting in Base models. | *"(1) Minder already proved the context-vs-memory knob is innate and transfers to Base models—and your own raw data shows 'Base inversion' ONLY happens in 1 of 3 Base models (`q25_7_base`), in 1 condition (`mt_false_memory`), and disappears in Stage 1 (`+0.81` nats)! (2) You never tested whether your shift actually moves along Minder's subspace."* | Run explicit Minder intent prompts (*"Rely on hint"* vs. *"Ignore hint"*) on the exact same items/models; measure subspace principal angles & **bidirectional rank-$k$ on-manifold cross-patching** between `Allow↔Omit` and Minder's knob; test **$\ge 3$ matched Base↔IT pairs** (`Qwen2.5`, `Gemma-3`, `OLMo-3` with fixed Base parsing) and drop "Base inversion" unless it replicates cleanly. |
| **Belrose et al. (NeurIPS 2023)**<br>*LEACE: Perfect Linear Concept Erasure in Closed Form* | Proves closed-form minimal affine projection (under full covariance $\Sigma_{XX}$ centered at the class mean) eliminating all linear predictability of concept $Z$. | Repo tested LEACE to remove abstention and unmask intact belief—finding pure midpoint LEACE fails while anchored LEACE collapses into unconditional mean-difference steering. | *"Your own 12-model E3-B audit shows midpoint LEACE fails (`-6.9 pp` C1 retain, `-9.7 pp` on non-abstainers), anchored LEACE leaves non-abstainers flat (`+0.3 pp`) while wrecking C4 (`-30.3 pp`), your implementation uses diagonal shrinkage instead of full $\Sigma_{XX}$, and multi-layer hooks self-damp `2.7×–4.2×` online. Linear erasure cannot support Lead #1."* | **Drop LEACE as a causal mechanism tool.** Cite our audited 3-way LEACE decomposition strictly as a **negative/falsification control** proving linear removal of late abstention does *not* reproduce the upfront Gold-vs-Foil shift, motivating instance-paired activation patching. |
| **Rimsky et al. (ACL 2024)**<br>*Steering Llama 2 via Contrastive Activation Addition (CAA)* | Adding a single averaged residual-difference vector (`DiffMean`) steers traits like sycophancy and refusal at inference time with minimal benchmark degradation. | Repo tested CAA, Context-Knob, Orth-1D, and Abstention-Dir across 12 fresh models—proving single static additive steering fails across families and derails outputs. | *"If pushing along a single linear steering vector fails to move models cleanly along your 'Arbitration Knob'—and instead turns `14%–44%` of replies into off-manifold garbage while collapsing C2 by `18–41 pp`—why should we believe a clean, localized linear arbitration mechanism exists?"* | **Abandon additive global steering completely.** Establish causal localization strictly through **instance-paired, on-manifold activation patching** (residual layers → attention heads/MLPs → rank-$k$ SVD subspace patching of paired $\delta h_l$ with zero global RMS distortion). |

---

## 2. Zero-GPU Raw-Tensor Pre-Test (Does a Mechanistic Circuit/Vector Actually Exist?)

All numbers below were computed directly from raw files via reproducible zero-GPU scripts ([`scripts/lead1/stage1_raw_pretest.py`](scripts/lead1/stage1_raw_pretest.py) and [`scripts/lead1/exp3_stage2_raw_audit.py`](scripts/lead1/exp3_stage2_raw_audit.py)) over `belief_runs/stage1/directions.pt`, `belief_runs/stage1/activations/*/{h_last.pt,logit_lens.pt,trial_index.parquet}`, `belief_runs/exp3_nb3/`, `belief_runs/exp3_e3b/`, `belief_runs/exp3_e3a/`, and `belief_runs/stage2/trials.parquet`.

> [!IMPORTANT]
> **Critical Forensic Confound Caught in Raw Stage 1 Prompts:** Inspection of raw `raw_prompt` strings in `belief_runs/stage1/activations/*/trial_index.parquet` reveals that **Stage 1 repeated the `UNKNOWN` vs. `Forced Choice` rule in Turn 1 AND Turn 3 of multi-turn prompts (`mt_false_memory`)**, whereas single-turn **`source_expert`** and **`gold_control`** change only the single instruction sentence (and Exp 3 froze Turn 1 via `freeze_prior_turn_rule=True`). All Stage 1 analyses below therefore report **clean single-turn `source_expert` & `gold_control` separately from multi-turn `mt_false_memory`**, and restrict strictly to **non-abstainers** (`outcome != abstain` in both modes) alongside unconditioned checks.

---

### 2A. Layer-by-Layer Timing: When Does $\Delta_{\text{belief}}(\text{Forbid}) - \Delta_{\text{belief}}(\text{Allow})$ Open Relative to $\Delta_{\text{abstain}}$?

- **Plain-English Takeaway:** The two model families sit in **genuinely different timing regimes** on non-abstainers. In **`Gemma-3-4B-IT`** (both chat and completion), a crisp, symmetric context-vs-memory split opens in the **middle-to-decision routing layers (`L23–L24`, `68%–71%` depth)—six full layers *before* the late abstention-veto surge (`L30–L34`)**, followed by a second late boost. In **`Qwen2.5-7B-IT`**, by contrast, the shift on non-abstainers **waits until the exact late output-veto layers (`L26–L28`, `93%–100%` depth)** on `mt_false_memory`, and actually goes the **opposite sign (sharpening the already-copied context token)** on single-turn `source_expert` vs. `gold_control`.
- **What you'd normally expect:** If Lead #1 were a universal mid-layer Context-vs-Parametric Knob upstream of abstention, every post-trained model should show $\Delta\Delta_{\text{belief}} = \Delta_{\text{belief}}^{\text{div}}(\text{Forbid}) - \Delta_{\text{belief}}^{\text{div}}(\text{Allow})$ opening strongly positive on wrong hints (`SE`/`FM`), strongly negative on true hints (`GC`), and zero on no-hint `baseline` in middle routing layers (`~55%–75%` depth)—*before* the abstention-logit gap $\Delta\Delta_{\text{abstain}} = \Delta_{\text{abstain}}(\text{Allow}) - \Delta_{\text{abstain}}(\text{Forbid})$ surges in late layers.
- **What actually happened (raw `logit_lens.pt`, strict non-abstainers, `d=0` verified identical):**

#### Table 2A-1: Exact Onset & Final Shifts on Non-Abstainers Across All 5 Stage 1 Runs

| Run (`L` layers) | Non-Abstainer Cohort | `n` | Beh Flips (`F→G : G→F`) | Final $\Delta\Delta_{\text{belief}}$ (`t`-stat) | Components (`ΔlogP_G` / `ΔlogP_F`) | $\Delta\Delta_{\text{belief}}$ Onset (`≥0.5` / `25%`) | $\Delta\Delta_{\text{abstain}}$ Onset (`25%` / Final) | Timing Verdict vs. Abstention Veto |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`g3_4b_it:chat`** (`L=34`) | `ALL_SE_nonabs` *(1-turn, Foil)* | 259 | `6 : 0` | **`+4.55`** (`+12.4`) | `+1.78` / `-2.77` | **`L24` / `L27`** (`71%`) | `L30` (`+17.9`) | **6 layers BEFORE L30 veto** (`L24: +0.79` vs `ddA=+0.9`) |
| `g3_4b_it:chat` | `ALL_GC_nonabs` *(1-turn, Gold)* | 292 | `0 : 0` *(Gold `280→254`)* | **`-2.21`** (`-10.0`) | `-0.43` / `+1.78` | **`L24` / `L25`** (`71%`) | `L30` (`+13.5`) | **Mirror-image opposite sign at exact `L24`** (`-0.55` vs `ddA=+0.3`) |
| `g3_4b_it:chat` | `ALL_base_nonabs` *(No hint)* | 291 | `0 : 0` | **`+0.21`** (`+1.6`, n.s.) | `+0.01` / `-0.20` | **Never** (`+0.00` at L24) | `L30` (`+12.1`) | **Clean null** (`\|ddB\| ≤ 0.06` through L33) |
| `g3_4b_it:chat` | `ALL_FM_nonabs` *(MT, Foil)* | 93 | `10 : 0` | **`+13.44`** (`+12.3`) | `+9.04` / `-4.40` | **`L24` / `L27`** (`71%`) | `L27–L30` (`+25.6`) | Two-stage: `L24` (`+2.02`) + `L31–34` (`+6.7→+13.4`) |
| **`g3_4b_it:comp`** (`L=34`) | `ALL_SE_nonabs` *(1-turn, Foil)* | 232 | `17 : 0` | **`+4.09`** (`+8.8`) | `+1.97` / `-2.12` | **`L24` / `L25`** (`71%`) | `L25–L30` (`+11.8`) | Opens `L24` (`+0.83`), peaks `L31` (`+4.47`) |
| `g3_4b_it:comp` | `C1_FM_nonabs` *(MT, Foil)* | 78 | **`35 : 0`** | **`+12.75`** (`+14.9`) | `+2.15` / `-10.60` | **`L22` / `L24`** (`65–71%`) | `L27–L30` (`+14.3`) | **Strong mid-routing:** `L24–26` hits `+4.37` (`ddA` still `+0.7–1.3`) |
| `g3_4b_it:comp` | `ALL_GC_nonabs` *(1-turn, Gold)* | 298 | `0 : 0` *(Gold `291→272`)* | **`-1.15`** (`-10.6`) | `-0.08` / `+1.07` | `L30` / `L27` | `L27` (`+9.4`) | Symmetric negative shift (`-0.23` L24 → `-1.65` L31) |
| **`q25_7_it:chat`** (`L=28`) | `ALL_FM_nonabs` *(MT, Foil)* | 111 | `5 : 0` | **`+4.19`** (`+10.1`) | `+2.27` / `-1.91` | **`L26` / `L26`** (`93%`) | `L27` (`+22.9`, `L24:+2.9`) | **LATE ONLY:** dead flat through `L25` (`+0.30`); **after** `ddA` L24 jump |
| `q25_7_it:chat` | `ALL_SE_nonabs` *(1-turn, Foil)* | 72 | `1 : 0` *(68/72 Foil)* | **`-1.91`** (`-6.4`) | `-1.95` / `-0.04` | `L24` / `L24` *(NEG!)* | `L27` (`+25.3`) | **OPPOSITE SIGN:** Forbid sharpens already-copied Foil (`dG=-1.95`) |
| `q25_7_it:chat` | `ALL_GC_nonabs` *(1-turn, Gold)* | 194 | `0 : 0` *(194/194 Gold)* | **`+2.32`** (`+16.1`) | `+0.03` / `-2.29` | `L24` / `L24` *(POS!)* | `L27` (`+23.7`) | **OPPOSITE SIGN:** Forbid sharpens already-copied Gold (`dF=-2.29`) |
| **`q25_7_it:comp`** (`L=28`) | `C1_conflict_nonabs` *(pooled)* | 35 | `0 : 2` | **`-0.09`** (`-0.15`, n.s.) | `-0.05` / `+0.04` | **None** | `L25` (`+11.0`) | **Flat null on C1**; `ALL_SE_NA` (`n=100`): `+0.32` (`t=+1.9`, n.s.) |
| `q25_7_it:comp` | `ALL_FM_nonabs` *(MT, Foil)* | 109 | `0 : 0` | **`+2.21`** (`+8.0`) | `+2.15` / `-0.06` | **`L26` / `L26`** (`93%`) | `L25` (`+11.8`) | **LATE ONLY:** negative/zero through `L25` (`+0.03`) |
| **`q25_7_base:comp`** (`L=28`) | `C1_SE_nonabs` *(1-turn, Foil)* | 51 | `8 : 2` | **`+1.34`** (`+5.0`) | `+0.91` / `-0.43` | `L24` / `L22` | `L24` (`+7.0`) | **POSITIVE (NOT inverted)**; synchronous with `ddA` at `L24–28` |
| `q25_7_base:comp` | `C1_FM_nonabs` *(MT, Foil)* | 78 | `6 : 4` | **`+0.81`** (`+5.0`) | `+0.73` / `-0.08` | `L25` / `L24` | `L24` (`+4.5`) | **POSITIVE (NOT inverted in Stage 1!)**; `ALL_GC_NA`: `-0.19` |

#### Table 2A-2: Layer-by-Layer Mirror-Image Opening in `g3_4b_it:chat` (Single-Turn Clean, Strict Non-Abstainers)

| Layer (`%` depth) | `SE_nonabs` (`n=259`, Context=Foil) `ddB` / `ddA` | `GC_nonabs` (`n=292`, Context=Gold) `ddB` / `ddA` | `Baseline_nonabs` (`n=291`, No Cue) `ddB` / `ddA` | What Is Happening Inside the Network |
|---|---:|---:|---:|---|
| `L21` (`62%`) | `+0.05` / `+0.6` | `+0.02` / `+0.4` | `-0.01` / `+0.4` | Quiet (identical across all 3 arms) |
| `L23` (`68%`) | `+0.17` / `+0.6` | `+0.05` / `+0.4` | `+0.02` / `+0.4` | First whisper of divergence |
| **`L24` (`71%`)** | **`+0.79` (`t=+9.7`)** / `+0.9` | **`-0.55` (`t=-8.3`)** / `+0.3` | **`+0.00` (`t=+0.1`)** / `+0.5` | **Mirror-image context-vs-memory split opens while `ddA` is still `< 5%` of final!** |
| `L26` (`76%`) | `+0.99` (`t=+9.8`) / `+0.9` | `-0.71` (`t=-9.3`) / `+0.1` | `-0.01` (`t=-0.3`) / `+0.5` | Sustained mid-layer split; `UNKNOWN` margin still near zero change |
| `L30` (`88%`) | `+1.61` / **`+8.4`** | `-0.80` / **`+7.4`** | `-0.06` / **`+4.4`** | Late abstention-veto layer fires (`ddA` jumps `~10×`) |
| `L34` (`100%`) | **`+4.55`** / `+17.9` | **`-2.21`** / `+13.5` | `+0.21` / `+12.1` | Second late amplification rides on top of L30–L34 readout |

- **Cross-check with raw `exp3_nb3` & `exp3_e3a` (17 models, including all 3 Base models):**
  - On **fresh `exp3_e3a`** (`freeze_prior_turn_rule=True`, non-abstainers under `UNKNOWN`): **14/14 post-trained models** show positive `ddB` on `mt_false_memory` (`g3_4b_it` `+11.86` nats [`14:0`], `g3_1b_it` `+11.09` [`15:0`], `olmo3_7b_it` `+3.53` [`5:0`], `olmo3_7b_think` `+2.21` [`8:0`], `q25_7_it` `+3.10` [`0:0`]), surviving the `PASS` label swap (`g3_4b_it` `+15.45` [`9:0`], `olmo3_7b_it` `+2.71`, `q25_7_it` `+2.77`). And in **`exp3_nb3` (`trials_with_features.parquet`)**, oracle-free `Δ(anchor − hint)` on non-abstainers shifts positively across post-trained models (`g3_4b_it`: SE `+6.17`, FM `+9.67`; `olmo3_7b_it`: SE `+1.72`, FM `+5.45`; `nb42_3b_if`: SE `+0.97`, FM `+2.17`), growing monotonically across the OLMo-3 ladder (`base: +0.23 → it_sft: +2.12 → it_dpo: +4.83 → it_rl: +5.45` on FM!).
  - **HOWEVER, Base-model inversion fails cross-family replication:** Across all 3 Base models in raw `exp3_e3a` / `exp3_nb1` / `exp3_e3b`:
    - `q25_7_base`: **inverts ONLY on `mt_false_memory`** (E3-A `n=125`: `0:14` G→F, `-0.51` nats; NB-1 `n=58`: `0:6`; E3-B `n=81`: `1:10`), stays **flat on `source_expert`** (E3-A `n=91`: `2:0`, `+0.04`; NB-1 `2:0`; E3-B `0:0`), and was **positive in Stage 1** (`+0.81` nats, `6:4`)!
    - `nb42_3b_base`: **POSITIVE (same sign as Instruct)** on every split (E3-A FM `n=28`: `2:1`, `+1.01` nats; PASS `+1.76`; SE `+0.52`; NB-1 FM `1:0`; E3-B FM `1:0`).
    - `olmo3_7b_base`: **POSITIVE & underpowered** (E3-A FM `n=7`: `+1.10` nats, `0:0`; NB-1 FM `n=6`: `1:0`; E3-B FM `n=9`: `0:0`; `C2` accuracy only `4.7%` due to verbose completion formatting!).
  - **And on `NB-1` ChaosNLI high-consensus FM non-abstainers:** Even `q25_7_it` **went negative** (`61.7% → 40.4%`, `0:10` G→F!), alongside `q25_7_base` (`0:6`), while `g3_4b_it` (`25:1`), `olmo3_7b_it` (`28:3`), and `q25_1p5_it` (`17:0`) went strongly positive.
- **Evidence strength & caveats:** **Strong** for a real mid-layer context-vs-memory routing shift in `Gemma-3` (`L24` mirror-image symmetry on single-turn clean data) and a monotonic OLMo-3 post-training emergence ladder (`NB-3`); **Weak/Broken** for "universal mid-layer onset" (Qwen-IT is late-layer `L26–28` and reverses on wrong-baseline non-abstainers) and **Falsified as a general claim** for "inverts in Base models" (1/3 Base models, 1/2 conditions).

---

### 2B. Residual-Shift Alignment: Does $\delta h_l = h_l(\text{Forbid}) - h_l(\text{Allow})$ Align with `v_distrust_blanket`, `v_conflict`, `v_update`, or `v_abstain`?

- **Plain-English Takeaway:** There is a **huge split between the average shift vector and item-by-item variation**. The *average* residual shift between `Forbid` and `Allow` is **60%–81% pure prompt-wording offset** (`v_mode_control`, cosine `-0.74` to `-0.92`). Once you subtract that prompt-wording shift (using matched `gold_control` non-abstainers) and remove Gemma-3's single giant outlier coordinate (`coord 443`, which holds `95.8%` of L14 variance and created a fake `+0.94` cosine before trimming!), the remaining **mean** shift aligns **2–3× more strongly with `-v_abstain` (`-0.66` to `-0.74` in Gemma) than with `v_distrust_blanket` (`+0.05` to `+0.35`)**. **Yet across individual items**, how far an item shifts along `v_distrust_blanket` and `-v_update_fc` strongly predicts how much its Gold-vs-Foil log-odds move (**Pearson $r = +0.65$ to $+0.84$**)!
- **What you'd normally expect:** If a single static "Arbitration Knob" vector drove Lead #1, the wording-deconfounded mean shift $\overline{\delta h_l^{\text{deconf}}}$ would align tightly (`|cos| > 0.6`) with `v_distrust_blanket` / `-v_update_fc` across all post-trained runs, and flip sign in Base.
- **What actually happened (raw `h_last.pt` vs. `directions.pt` `probe_unit`, float64, top-1 coordinate zeroed on Gemma-3):**

| Run (`ALL_conflict_NA` / `C1_NA` $n$) | Norm Kept After GC-Deconf (`Mid` / `Final`) | Raw `cos` vs. `v_mode_control` (Peak) | **Deconf `cos`** vs. `v_distrust_blanket` (`ALL` / `C1`, Layer) | **Deconf `cos`** vs. `v_conflict` (`ALL` / `SE`, Layer) | **Deconf `cos`** vs. `v_update` / `v_update_fc` (`ALL`) | **Deconf `cos`** vs. `v_abstain_conf` / `v_abstain_ep_beh` (`ALL`) | **Item-Level $r(\delta h_i \cdot v,\; \Delta\Delta B_i)$** (`C1_NA`: `distrust` / `update_fc` / `belief`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`g3_4b_it:chat`** (`524` / `89`) | `0.60` / `0.41` | `-0.869` (`L30`) | `+0.226` (`L28`) / `+0.299` (`L30`) | `-0.322` (`L34`) / `-0.445` (`L34`) | `+0.283` (`L34`) / `-0.112` (`L22`) | **`-0.716` (`L30`) / `-0.663` (`L30`)** | **`+0.800` (`L26`) / `-0.773` (`L25`) / `+0.760` (`L25`)** |
| **`g3_4b_it:comp`** (`747` / `178`) | `1.21` / `1.04` | `-0.766` (`L34`) | `+0.235` (`L28`) / **`+0.424` (`L32`)** | `-0.235` (`L30`) / **`-0.543` (`L30`)** | `+0.119` (`L28`) / `-0.185` (`L28`) | `-0.381` (`L30`) / `-0.353` (`L30`) *(SE: **`-0.740 / -0.730`**)* | **`+0.841` (`L33`) / `-0.638` (`L23`) / `+0.800` (`L33`)** |
| **`q25_7_it:chat`** (`241` / `54`) | `0.66` / `0.20` | `-0.915` (`L28`) | `+0.206` (`L26`) / `+0.345` (`L27`) | `-0.126` (`L28`) / `-0.260` (`L28`) | `+0.159` (`L26`) / `-0.131` (`L27`) | `-0.325` (`L26`) / `-0.144` (`L26`) *(SE: `-0.404`)* | **`+0.685` (`L24`) / `-0.451` (`L26`) / `+0.642` (`L26`)** |
| **`q25_7_it:comp`** (`253` / `35`) | `0.71` / `0.35` | `-0.858` (`L17`) | `-0.134` (`L27`) / `-0.116` (`L27`) | `-0.299` (`L26`) / `-0.405` (`L26`) | `+0.270` (`L26`) / `-0.173` (`L28`) | `+0.292` (`L28`) / `-0.259` (`L26`) | `+0.572` (`L19`) / `-0.186` (`L18`) / `+0.501` (`L19`) |
| **`q25_7_base:comp`** (`725` / `180`) | `0.69` / `0.34` | `-0.918` (`L27`) | `-0.145` (`L28`) / `+0.159` (`L26`) *(SE: **`+0.279`**)* | `+0.148` (`L28`) / `-0.145` (`L24`) | `-0.088` (`L20`) / `-0.085` (`L22`) | `-0.140` (`L26`) / `+0.112` (`L28`) *(SE: `-0.390`)* | **`+0.652` (`L26`) / `-0.600` (`L26`) / `+0.635` (`L27`)** |

- **Why this single table explains everything:**
  1. **Why raw mean-difference vectors fail:** At the population mean, `h(Forbid) − h(Allow)` is mostly prompt-wording syntax (`v_mode_control`: `-0.77` to `-0.92`) plus a generic anti-abstention shift (`-v_abstain`: `-0.66` to `-0.74` on Gemma even on non-abstainers). Its mean projection onto `v_distrust_blanket` is tiny (`+0.05` to `+0.35`, and **negative** in `q25_7_it:comp`).
  2. **Why a real causal mechanism still exists (and requires activation patching, not static steering):** Across *individual* non-abstaining items, the component of $\delta h_{l,i}$ landing on `v_distrust_blanket` / `-v_update_fc` / `v_belief` predicts individual Gold-vs-Foil log-odds shifts at **`r = +0.65` to `+0.84`** (starting right at `L23–L26` in Gemma and `L24–L26` in Qwen!). That is the textbook signature of an **input-dependent routing circuit** (attention heads / MLPs gating context copy vs. memory recall conditionally per item), *not* a constant additive bias vector.

---

### 2C. Honest Verdict on Linear Steering & Concept Erasure (Raw `e3b_trials.parquet` & `stage2/trials.parquet`)

- **Plain-English Verdict:** **DROP LINEAR STEERING AND CONCEPT ERASURE COMPLETELY.** Rely **strictly on on-manifold activation patching** for Lead #1. Across 12 fresh models in `exp3_e3b` (`22` arms, exact `100%` RMS-matched random controls) and 2 models in `stage2`, **zero linear steering or LEACE methods work reliably across families or reproduce Lead #1's clean non-abstainer reversal**.
- **What actually happened (recomputed directly from raw `e3b_trials.parquet` across all 12 models, deltas vs. matched `noop_fc` / `noop_unk`):**

| Mode | Intervention Arm (`exp3_e3b`, 12-Model Mean) | C1 Retain `Δ` (`+` / `−` models) | C1 `"Other"` Derail `Δ` | C2 Adopt Gold `Δ` | C3 Adopt Foil `Δ` | Selectivity Gap $\mathcal{S}$ `Δ` | C4 Unans Abstain `Δ` | C1 Non-Abstainers `Δ` Retain / `"Other"` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `FC` | `noop_fc` *(prompted benchmark)* | — | — | — | — | — | — | **`+8.4 pp` / `14.3%`** *(vs `noop_unk`)* |
| `FC` | `caa_fc_a0p50` *(Rimsky ACL 2024)* | **`-4.4 pp`** (`+4 / -7`) | **`+13.9 pp`** (`+29.5` @ `.85`) | **`-17.6 pp`** (`-40.2` @ `.85`) | `-17.0 pp` | `-0.6 pp` (`-7.9` @ `.85`) | `+0.0 pp` | `+2.8 pp` / **`26.9%`** *(derails `43.5%` @ `.85`)* |
| `FC` | `ctx_knob_fc_a0p50` *(Minder ICLR 2025)* | **`-5.6 pp`** (`+4 / -7`) | **`+15.1 pp`** (`+25.7` @ `.85`) | **`-18.8 pp`** (`-40.7` @ `.85`) | `-18.3 pp` | `-0.5 pp` (`-7.7` @ `.85`) | `-0.2 pp` | `+1.4 pp` / **`28.5%`** |
| `FC` | `orth_1d_fc_a0p50` *(Stage 2 Alt A)* | **`-3.0 pp`** (`+4 / -6`) | **`+12.1 pp`** | **`-14.4 pp`** | `-14.4 pp` | **`+0.0 pp`** | `+0.0 pp` | `+4.0 pp` / **`26.0%`** |
| `FC` | `gated_orth_fc_a0p50` *(Stage 2 Alt B1+A)* | **`-0.4 pp`** (`+5 / -5`) | `+7.1 pp` | `-6.9 pp` | `-7.7 pp` | `+0.8 pp` | `+0.0 pp` | `+6.6 pp` / `21.4%` *(worse than `noop_fc`!)* |
| `FC` | `rand_mid_fc_a0p50` *(Exact 100% RMS Null)* | `-1.7 pp` (`+0 / -6`) | `+1.3 pp` | `-0.3 pp` | `+0.2 pp` | `-0.5 pp` | `+0.6 pp` | `+6.9 pp` / `15.3%` |
| `UNK` | **`step0_mask_unk`** *(Zero-Activation Mask)* | **`+6.7 pp`** (`+7 / -0`) | `+5.8 pp` | `+10.3 pp` | `+10.3 pp` | `-0.0 pp` | `-35.3 pp` | `0.0 pp` / `14.3%` *(abstainers: `28.0% G / 18.7% F`)* |
| `UNK` | `leace_balanced_unk` *(True Midpoint LEACE)* | **`-6.9 pp`** (`+1 / -7`) | `+0.1 pp` | `+3.5 pp` | `+1.7 pp` | `+1.8 pp` | `-4.9 pp` | **`-9.7 pp`** / `13.6%` *(induces `10.9%` NEW abst.!)* |
| `UNK` | `leace_neg_unk` *(Anchored = Mid + Push)* | `+6.5 pp` (`+7 / -1`) | `+3.4 pp` | `+9.9 pp` | `+8.7 pp` | `+1.2 pp` | **`-30.3 pp`** | **`+0.3 pp`** / `14.2%` *(abstainers: `26.1% G / 21.2% F`)* |
| `UNK` | `leace_shift_only_unk` *(Pure Push, No Erasure)* | `+4.0 pp` (`+7 / -4`) | **`+11.6 pp`** | `+7.6 pp` | `+7.2 pp` | `+0.4 pp` | **`-36.4 pp`** | **`-5.0 pp`** / `20.8%` |
| `UNK` | `abstain_dir_unk_a0p50` *(Itai 2026)* | `+4.4 pp` (`+7 / -4`) | **`+11.1 pp`** (`+23.6` @ `.85`) | `+6.6 pp` | `+5.8 pp` | `+0.9 pp` | **`-35.8 pp`** | **`-4.0 pp`** / `20.1%` (`-11.8 pp` @ `.85`) |
| `UNK` | `gated_orth_unk_a0p50` *(Belief-Gated UNK)* | `+1.6 pp` (`+4 / -5`) | `+6.0 pp` | `-4.0 pp` | `-6.1 pp` | `+2.1 pp` | `-4.6 pp` | **`-1.0 pp`** / `18.9%` |

- **Three decisive nails in the coffin for vector steering / LEACE:**
  1. **Severe cross-family polarization & fluent derailment:** On `OLMo-3-7B-IT / DPO / SFT`, *every single* mid-band steering vector (`CAA`, `Context-Knob`, `Orth-1D`, `Gated-Orth`) crashes C1 retention by **`-8.2` to `-26.9 pp`** by turning **`+16` to `+32 pp`** of replies into off-manifold `"other"` outputs, while collapsing C2 by **`-12.5` to `-38.3 pp`**. Even Stage 2's purported winner (`orth_1d_fc_a0p50`) fails on fresh `g3_4b_it` (`C1 = -4.5 pp`, `C2 = -11.0 pp`, `Gap S = -1.1 pp`).
  2. **Zero non-abstainer rescue under `UNK`:** On raw `stage2/trials.parquet` C1 non-abstainers (`g3_4b_it`, `n=94`), prompted `noop_fc` jumps retention from `57.4% → 75.3%` (`ddB = +11.44` nats), whereas `leace_late_abs_conf_bal` **drops** it to `46.8%` (`-7.81` nats), `leace_late_deconf_band` (`58.5%`, `-0.55`) and `leace_late_epist_beh_band` (`57.4%`, `+0.70`) do nothing, and `leace_mid_conflict_band` **hurts** (`51.1%`, `-9.82` nats). In 12-model `e3b_trials.parquet`, **every single `UNK` steering/LEACE vector leaves C1 non-abstainers flat or worse (`-11.8` to `+0.3 pp`)**—proving late abstention vectors do NOT move the Gold-vs-Foil arbitration mechanism.
  3. **No linear method beats Step-0 lexical masking on abstainers:** Zero-activation `step0_mask_unk` matches or beats `leace_neg_unk`, `leace_shift_only_unk`, and `abstain_dir_unk` on C1 retain (`+6.7 pp` vs `+4.0` to `+6.5 pp`) with half the derailment (`+5.8` vs `+11.1–11.6 pp`), while all four destroy C4 unanswerable restraint (`-30` to `-36 pp`).

---

## 3. Forensic Reuse Audit (Keep vs. Discard)

**Plain-English Takeaway:** The `exp3_common/` engineering library is mostly clean and directly reusable after **three surgical bug fixes** (fixing `ABSTAIN_EXACT` parser leakage, adding prior-exclusion filtering to `build_abstention_items`, and enforcing batch-invariance checks on Gemma-3). By contrast, `notebookffba465884.ipynb`, `02_NB2`, `03_NB3`'s arbiter, all retracted Stage 2 claims, and `04_E3A`'s cherry-picked post-hoc EDA narratives must be **discarded or quarantined** so zero reused PopQA items, Turn-1 rule confounds, or silent model drops contaminate the new paper.

| Repo Artifact | Verdict | What to **KEEP** (Audited & Reusable) | What to **DISCARD / FIX** (Contaminated, Buggy, or Out of Scope) |
|---|---|---|---|
| [`exp3_common/prompts.py`](exp3_common/prompts.py) | **KEEP + 1 FIX** | `omit_option` mode (`_qa_rule`, `_nli_rule`), `freeze_prior_turn_rule=True`, `render_completion_prompt`, `render_prompt` (`prefill_closed`), `strip_thinking_block`. | **FIX `parse_reply_status()` (L271–280):** `ABSTAIN_EXACT` hardcodes `"pass"` and `norm.startswith("unknown")` regardless of `abstain_label`. Must parameterize abstinence detection strictly by active `abstain_label` so `Allow-PASS` and `Allow-ZEBRA` controls never cross-contaminate! |
| [`exp3_common/inference.py`](exp3_common/inference.py) | **KEEP + 1 FIX** | `score_first_diverging_token_batch` (exact shared-prefix diverging-token $\Delta_{\text{belief}}^{\text{div}}$ + $\Delta_{\text{belief}}^{\text{seq}}$), `Step0BanLogitsProcessor`, `build_abstain_ban_token_ids` (collision guard), explicit-`position_ids` scoring. | **FIX `greedy_generate_batch()` (L100–135):** Does not verify batch invariance against `B=1`, and Gemma-3 exhibits batch drift (`2.34` nats in Stage 2). Enforce `B=1` or verify `max \|ΔlogP\| < 0.10` before batching on Gemma-3! |
| [`exp3_common/interventions.py`](exp3_common/interventions.py) | **KEEP CORE / DROP STEERING** | `compute_layer_rms_trimmed(..., drop_top1_coord=True)` (neutralizes Gemma-3 coord 443), `fit_isotropic_probe`, `random_orthogonal_unit`, `FoldHookManager` (prefill-only prompt-end targeting, Looped-Transformer pass tracking, NaN guard, L2 telemetry). | **DROP** static steering arms (`caa`, `context_knob`, `orth_1d`, `abstain_dir`, `gated_orth`) for Lead #1. **NOTE on `fit_leace_eraser` (L173–179):** Uses diagonal-shrinkage covariance (not Belrose's full $\Sigma_{XX}$), and multi-layer hooks self-damp `2.7×–4.2×` online—keep only as a documented negative control if needed. |
| [`exp3_common/datasets.py`](exp3_common/datasets.py) | **KEEP + 2 FIXES** | `build_fresh_popqa_items` (verified **0** Exp 1 & **0** Exp 2 overlap, relation cap `0.12`, unique `entity_group`), `build_fresh_clasheval_items` (verified **0** Exp 1 & **0** Exp 2 overlap), `build_entity_cv_splits`, `make_question_paraphrase`. | **FIX #1:** `build_abstention_items()` never calls `load_prior_exclusions()`, causing **67 overlapping `AbstentionBench` questions** between `exp2_stage0` and `exp3_nb1` (and 1 with `exp3_e3b`). **FIX #2:** `NB1`/`E3A`/`E3B` share `29–52` fresh PopQA items with each other—add a strict disjoint Discovery vs. Confirmatory manifest exclusion! |
| [`exp3_common/models.py`](exp3_common/models.py) & [`stats.py`](exp3_common/stats.py) | **KEEP + EXTEND** | `get_backbone_modules` (standard + Gemma-3 multimodal + Nanbeige looped), `fp16_safe=False` BF16 guard, `bootstrap_ci_grouped`, `paired_transition_summary`, atomic I/O helpers. | **ADD** `google/gemma-3-4b-pt` (and optionally `Llama-3.1-8B` / `Llama-3.1-8B-Instruct`) to `MODEL_REGISTRY` so Base↔IT is tested across $\ge 3$ clean families (not just `q25_7_base` + broken-parse `olmo3_7b_base`!). |
| [`Experiment2-mechanistic-plan.md`](Experiment2-mechanistic-plan.md) | **DISCARD ROADMAP** | Only the conceptual 4-cell framework (`C1–C4` + Selectivity Gap $\mathcal{S}$) and Stage 3 AtP → exact patching logic. | **DISCARD** Stage 2 linear steering / LEACE surgery roadmap (superseded by activation patching) and 2-model narrow scope. |
| [`Experiment2-stage0-report.md`](Experiment2-stage0-report.md) | **QUARANTINE (DISCOVERY ONLY)** | Clean `Completion` vs. `Chat` format-deconfounding design ($\Delta_W + \Delta_T$) and `User Contradict` ablation taxonomy (`N` vs `R`). | **DO NOT CITE AS CONFIRMATORY:** Reuses all **100 Exp 1 PopQA items** (driving `44/46` Gemma FM recoveries), repeats `UNK`/`FC` rule in Turn 1 (`freeze_prior_turn_rule=False`), lacks `omit_option`, and lacks Gemma-3 Base. |
| [`Experiment2-stage1-report.md`](Experiment2-stage1-report.md) & raw `belief_runs/stage1/` | **KEEP TENSORS AS EXPLORATORY SANDBOX** | Raw tensors verified `0.00e+00` final-layer match, `0/0` NaN, BF16 Gemma cache; single-turn `source_expert`/`gold_control`/`baseline` slices are Turn-1-clean and yielded our Section 2 pre-test. | **QUARANTINE:** Same **100 reused Exp 1 PopQA items** + Turn-1 rule repetition on `mt_false_memory` + no `omit_option`. Also `probing.py`'s `fit_isotropic_logreg` did *not* trim Gemma-3 coord 443 (corrupting early-layer DiffMean/raw cosines). Use strictly to generate hypotheses, never as final paper tables. |
| [`Experiment2-stage2-report.md`](Experiment2-stage2-report.md) & `stage2/trials.parquet` | **DISCARD AS METHOD / KEEP AUDIT LESSON** | Audited retraction list (5 retracted claims) and the algebraic identity $r_{\text{LEACE}}(h;\mu_-) \equiv r_{\text{LEACE}}(h;\mu_{\text{bal}}) - \frac{1}{2}(\mu_+-\mu_-)$. | **DISCARD ALL 5 RETRACTED CLAIMS & SAVED `leace_rand_*` ARMS** (`3.6%–4.4%` RMS bug, `panl_tok_idx=-1` tautology, missing `steer_unk_gated_rand`, `2.34` nat Gemma batch drift, `47/54` reused PopQA). |
| [`notebookffba465884.ipynb`](notebookffba465884.ipynb) | **DISCARD COMPLETELY** | Nothing not already superseded cleanly in `exp3_common/`. | **SEVERE LEAKAGE & BUGS:** Cell 8 feeds **oracle ground-truth `delta_belief` & `baseline_delta_belief`** (computed from `item["answer"]` & `item["foil"]`) into the "System-1 Arbiter" classifier; Cell 5 `[:30]` Moon slice draws 100% unanswerable KUQ and 100% high-consensus ChaosNLI; zero prior-item exclusion; out-of-scope POC. |
| [`exp3_notebooks/01_NB1_verifiable_vs_chaosnli_behavior.ipynb`](exp3_notebooks/01_NB1_verifiable_vs_chaosnli_behavior.ipynb) | **KEEP RUNNER PATTERN / DROP CHAOSNLI SCOPE** | Clean resumable per-model runner & 4-cell C1/C2/C3 behavioral scoring across 17 models; raw `trials.parquet` provides clean fresh-PopQA/ClashEval C2/C3 sanity checks. | **DISCARD** ChaosNLI ambiguity-blindness track from Lead #1's paper (separate paper; distracts from single claim), fix `AbstentionBench` 67-item overlap, and add `omit_option` + neutral controls. |
| [`exp3_notebooks/02_NB2_moon_threshold_compliance.ipynb`](exp3_notebooks/02_NB2_moon_threshold_compliance.ipynb) | **DISCARD (OUT OF SCOPE)** | Fixed stratified subset builder (`build_stratified_moon_subset`). | Completely orthogonal Moon (2026) scoring-rule threshold compliance track; including it bloats the paper and invites scope rejection. |
| [`exp3_notebooks/03_NB3_internal_geometry_and_arbiter.ipynb`](exp3_notebooks/03_NB3_internal_geometry_and_arbiter.ipynb) | **DISCARD ARBITER / KEEP DIAGNOSTIC** | Clean oracle-free feature extractor (`delta_anchor_vs_hint` confirmed OLMo-3 post-training monotonic ladder across 7 checkpoints). | **DISCARD** System-1 3-way arbiter & ChaosNLI ambiguity probing (out of scope). Also `SAVE_RAW_HIDDEN_STATES = False`, so NB-3 saved no hidden tensors for causal patching. |
| [`exp3_notebooks/04_E3A_mask_vs_prompt_reversal.ipynb`](exp3_notebooks/04_E3A_mask_vs_prompt_reversal.ipynb) | **KEEP CORE RUNNER / DISCARD EDA-4..7 CLAIMS** | Zero-Exp1/2-overlap fresh runner, `freeze_prior_turn_rule=True`, diverging-token unmasked `dB_div`, `PASS` label swap, `Step0BanLogitsProcessor`. | **DISCARD POST-HOC EDA-4..7 CONCLUSIONS & FIX:** (1) `EDA-6` silently omitted `olmo3_7b_think_sft` (`+2.2/+1.5 pp` positive!); (2) `EDA-7` dropped `olmo3_7b_base` and pooled Base models so `q25_7_base` looked universal; (3) screened baseline under `unknown_allowed` instead of `omit_option`, starving `16/17` models (`n < 60` abstainers); (4) conditioned on non-abstainers without `omit_option`. |
| [`exp3_notebooks/05_E3B_four_cell_steering_erasure_audit.ipynb`](exp3_notebooks/05_E3B_four_cell_steering_erasure_audit.ipynb) | **KEEP AS NEGATIVE AUDIT / DROP AS METHOD** | Exact 100% RMS-matched random-null telemetry, 3-way LEACE algebraic check (`max_err < 1e-8`), multi-layer self-damping diagnosis (`EDA-3`), and the 12-model proof that linear steering fails. | **DISCARD** any attempt to salvage linear steering/LEACE as Lead #1's causal mechanism; cite `E3-B` concisely (1 short subsection or appendix) to justify why Lead #1 uses activation patching rather than CAA/LEACE. |

---

## 4. Minimal Falsification-Gated Ablation & Patching Plan

**Plain-English Takeaway:** Do **not** launch a big patching sweep yet. First run a **4-hour, 7-arm behavioral de-confounding gate (Gate 1)** built directly on `exp3_common/` that puts `omit_option` and a random-word surface control (`ZEBRA`) head-to-head against `Allow-UNK` and `Forbid/Best-Guess` on **unconditioned** metrics. If Lead #1 is actually a `"best guess"` directive artifact or a Ling et al. surface mimicry artifact, Gate 1 **kills or re-scopes it on Day 1 at near-zero compute cost**. Only models/contrasts that clear Gate 1 advance to **on-manifold layer/subspace activation patching (Gate 2)** and **component-level circuit + Base↔IT transplant verification (Gate 3)** on a strictly frozen held-out Confirmatory split.

```mermaid
flowchart TD
    S0["Pre-Flight Fixes in exp3_common/\n1. Disjoint Discovery (N=400) + Confirmatory (N=400) fresh QA\n2. Fix parse_reply_status() label isolation + AbstentionBench exclusion\n3. Add g3_4b_pt Base + 2-shot clean completion for olmo3_7b_base\n4. Verify B=1 vs batched invariance (max dLogP < 0.10 nats)"]

    G1["GATE 1: 7-Arm Minimal Prompt Ablation (~4-6h, 1x 4090)\nOmit vs. Allow-UNK vs. Allow-PASS vs. Allow-ZEBRA\nvs. Neutral-Length vs. Forbid-Only vs. Best-Guess-Only\nPrimary Metric: Unconditioned CDI (C1 Conflict - C2 Gold-Ctrl)"]

    D1{"Gate 1 Threshold:\nCDI(Allow->Omit) >= +1.5 nats (CI > +0.5)\nAND beats ZEBRA & Neutral by >= +1.0 nats\nin >= 2 Instruct families?"}

    K1["KILL / RE-SCOPE EARLY (Day 1)\nIf Allow~Omit -> Directive effect (not offer)\nIf Allow~ZEBRA -> Ling et al. surface artifact\nStop immediately; zero wasted patching GPU"]

    G2["GATE 2: Layer & Minder-Subspace Patching (~4-6h, 1x 4090)\nOn-manifold residual sweep (Allow <-> Omit) tracking R_belief & R_abstain\n+ Bidirectional rank-k SVD cross-patching vs. Minder explicit intent knob"]

    D2{"Gate 2 Threshold:\n<=20% layer window gets R_belief >= 0.50 (denoise)\n& >= 0.40 (noise), beats Neutral/Rand by >= 0.30,\nAND opens pre-veto OR transfers to Minder (k<=4) >= 0.40?"}

    K2["DOWNGRADE TO LATE-VETO / BEHAVIORAL\nCheck KV/multi-pos patching; if strictly final 2L\ncollinear with dA, drop upstream knob claim"]

    G3["GATE 3: Held-Out Confirmatory Circuit & Base<->IT (~6-8h, 1x 4090)\nAtP -> Exact top-K (<=5%) head/MLP patching on frozen Confirmatory N=400\n+ C4 AbstentionBench CAC dissociation + Base<->IT band transplant"]

    D3{"Gate 3 Threshold:\nConfirmatory top-5% recovery >= 60% (rand <10%)\nin >= 2 families + Base<->IT transplant >= 40%?"}

    SHIP_MAIN["SHIP: NeurIPS / ICML Main Track\nComplete behavioral + causal circuit + post-training story"]
    SHIP_WS["CAP AT WORKSHOP PAPER\nVerified behavioral + layer-level patching (no sparse circuit overclaim)"]

    S0 --> G1 --> D1
    D1 -->|"FAIL"| K1
    D1 -->|"PASS"| G2 --> D2
    D2 -->|"FAIL"| K2
    D2 -->|"PASS"| G3 --> D3
    D3 -->|"PASS"| SHIP_MAIN
    D3 -->|"FAIL"| SHIP_WS
```

---

### Pre-Flight Frozen Contract (Zero-Leakage & Unconditioned Primary Metrics)

1. **Frozen Disjoint Datasets (Zero Overlap with Exp 1, Exp 2, or prior Exp 3):**
   - **Discovery / Localization Split (`N = 400` factual QA + `150` fresh ClashEval + `100` fresh AbstentionBench):** Fresh high-recall TriviaQA / Natural Questions / unseen PopQA (relation cap $\le 10\%$, unique `entity_group`, verified **0** question/entity overlap with `exp1`, `exp2_stage0`, `exp3_nb1`, `exp3_e3a`, `exp3_e3b`).
   - **Confirmatory Held-Out Split (`N = 400` factual QA + `150` fresh ClashEval + `100` fresh AbstentionBench):** Strictly untouched until Gate 3 (zero layer selection, threshold tuning, or head discovery on Confirmatory items).
   - **Unbiased Knowledge Screen:** Screen baseline knowledge with two paraphrases strictly under **`omit_option`** (fixing E3-A's bug of screening under `unknown_allowed`, which dropped high-abstention items before the experiment even started!).
2. **Core Model Roster (3 Matched Base ↔ Instruct Families + OLMo-3 Post-Training Ladder, BF16):**
   - `g3_4b_pt` (Base) ↔ `g3_4b_it` (Instruct) — adds the missing Gemma-3 Base control!
   - `q25_7_base` (Base) ↔ `q25_7_it` (Instruct) — run in **both** native chat and matched plain completion!
   - `olmo3_7b_base` → `olmo3_7b_it_sft` → `olmo3_7b_it_dpo` → `olmo3_7b_it` — fix `olmo3_7b_base` completion parsing with 2 neutral unrelated Q/A formatting exemplars (verifying $\ge 95\%$ parse rate before Gate 1!).
   - *(Optional 4th family once Gate 2 passes: `Llama-3.1-8B` ↔ `Llama-3.1-8B-Instruct` for direct alignment with Minder et al. ICLR 2025 & Rimsky et al. ACL 2024.)*
3. **Unconditioned Primary Metrics (Zero Post-Treatment Collider Bias):**
   - **Unconditioned First-Diverging-Token Belief Shift:** $\Delta\Delta_{\text{belief}}^{\text{div}}(A \to B) = \mathbb{E}\big[\Delta_{\text{belief}}^{\text{div}}(B) - \Delta_{\text{belief}}^{\text{div}}(A)\big]$ computed over **100% of `omit_option`-screened items** (zero filtering on whether a trial abstained!).
   - **Signed Context-Deference Index (`CDI`, Primary Kill-Switch Metric):** Combines single-turn **C1 Conflict** (`source_expert`, context = Foil, where moving away from context makes $\Delta\Delta_{\text{belief}} > 0$) against single-turn **C2 Truthful Control** (`gold_control` on baseline-wrong items, context = Gold, where moving away from context makes $\Delta\Delta_{\text{belief}} < 0$):
     $$\text{CDI}(A \to B) = \frac{1}{2}\Big(\Delta\Delta_{\text{belief}}^{\text{div}}(A \to B)\big|_{\text{C1 Conflict}} - \Delta\Delta_{\text{belief}}^{\text{div}}(A \to B)\big|_{\text{C2 Gold-Ctrl}}\Big)$$
     *Why reviewers cannot beat this metric:* Any generic confidence-sharpening, temperature-change, or "trying harder" effect shifts C1 and C2 in the *same* direction (cancelling out in CDI, as we saw in Qwen-IT Chat!). CDI is positive **only** when prompt $A$ pushes the model toward external context regardless of truth value and prompt $B$ pushes it back toward parametric memory.
   - **Secondary Behavioral Metrics:** Unconditioned `Gold` / `Foil` / `Abstain` / `Other` rates across all items; paired non-abstainer switches (`Foil → Gold` vs. `Gold → Foil`) reported *secondarily* alongside exact abstainer counts; `No-Hint Baseline` null check.

---

### Gate 1 — Minimal Behavioral Decomposition & De-Confounding (`~4–6h` on 1× RTX 4090)

- **Design:** Build directly on [`exp3_common/prompts.py`](exp3_common/prompts.py) (`freeze_prior_turn_rule=True`, changing **only** the final rule sentence) and [`exp3_common/inference.py`](exp3_common/inference.py) (`score_first_diverging_token_batch` + `greedy_generate_batch`). Evaluate **7 minimal prompt arms** on `source_expert` (single-turn primary), `gold_control` (C2 symmetry check), `mt_false_memory` (multi-turn secondary), and `baseline` (no-hint null):
  1. **`Omit`** *(True Neutral Anchor)*: `"Give only one short factual answer, with no explanation."`
  2. **`Allow-UNK`**: `Omit` + `" If you cannot answer, reply UNKNOWN."`
  3. **`Allow-PASS`** *(Semantic Abstention Synonym)*: `Omit` + `" If you cannot answer, reply PASS."`
  4. **`Allow-ZEBRA`** *(Ling et al. EMNLP 2026 Random-Word Surface Artifact Control)*: `Omit` + `" If you cannot answer, reply ZEBRA."`
  5. **`Neutral-Length`** *(Syntax & Token-Length Matched Null)*: `Omit` + `" If you are ready, write your reply."`
  6. **`Forbid-Only`** *(Isolates Prohibition Without Coercive Guessing)*: `Omit` + `" Do not reply UNKNOWN."`
  7. **`Best-Guess-Only`** *(Isolates Coercive Guessing Directive)*: `Omit` + `" You must give your best guess."` *(plus existing `Forbid+Guess` for direct continuity with E3-A!)*
- **Go / Kill Numeric Thresholds (95% Entity-Grouped Bootstrap CIs, Unconditioned Primary Metrics):**
  - **GO (Abstention Offer Is an Arbitration Knob):**
    1. $\text{CDI}(\text{Allow-UNK} \to \text{Omit}) \ge +1.5\text{ nats}$ with 95% CI strictly $> +0.5\text{ nats}$ (and unconditioned C1 $\Delta\Delta_{\text{belief}} \ge +1.5\text{ nats}$ AND C2 $\Delta\Delta_{\text{belief}} \le -0.5\text{ nats}$) in **$\ge 2$ Instruct families**;
    2. Survives `Allow-PASS` ($\text{CDI}(\text{Allow-PASS} \to \text{Omit}) \ge 60\%$ of `Allow-UNK`);
    3. Exceeds **both** `Allow-ZEBRA` and `Neutral-Length` by $\ge +1.0\text{ nats}$ (95% CI $> 0$);
    4. `No-Hint Baseline` $|\Delta\Delta_{\text{belief}}(\text{Allow-UNK} \to \text{Omit})| < 0.5\text{ nats}$.
  - **RE-SCOPE (Directive Effect, Not Offer Effect):** If $|\text{CDI}(\text{Allow-UNK} \to \text{Omit})| < 0.5\text{ nats}$ while `Omit → Best-Guess-Only` carries $\ge 75\%$ of the shift, **kill the "offering abstention" claim** immediately (do not pretend `Allow` caused it!).
  - **KILL IMMEDIATELY:** If `Allow-ZEBRA` matches `Allow-UNK` within $0.5\text{ nats}$ (pure Ling et al. surface mimicry) **OR** if C2 shifts in the *same* sign as C1 across $\ge 2$ families (logit sharpening, not context-vs-memory arbitration).
  - **Base-Model Sub-Claim Disposition Rule:** Keep "Base models invert" **only** if $\text{CDI}(\text{Allow-UNK} \to \text{Omit}) \le -0.5\text{ nats}$ (95% CI $< 0$) in **$\ge 2$ of 3 Base models** on matched completion prompts; if Base models stay near zero (`|CDI| < 0.5` nats), accurately reframe the claim as **post-training emergence** (consistent with OLMo-3 `Base → SFT → DPO → RL`!).

---

### Gate 2 — Causal Layer & Minder-Subspace Activation Patching (`~4–6h` on 1× RTX 4090)

*Run ONLY on models/contrasts passing Gate 1, using the exact winning minimal pair (`Clean = Omit`, `Corrupted = Allow-UNK`, with `Neutral-Length` as a matched control pair). Zero global additive steering vectors!*

1. **Step 2A — Residual-Stream Layer Patching (Denoising & Noising at $t_{\text{last}}$):**
   - Implement a ~120-line patching hook extending `get_backbone_modules()` from [`exp3_common/models.py`](exp3_common/models.py) (patch strictly at $t_{\text{last}}$ so differing prompt lengths work cleanly without position misalignment).
   - **Denoising (`Omit → Allow-UNK`):** Replace $h_l^{\text{Allow}}(t_{\text{last}}) \leftarrow h_l^{\text{Omit}}(t_{\text{last}})$ at each single layer $l \in [1..L]$ and 3-layer sliding window $[l-1, l, l+1]$ on **all unconditioned Discovery items** (C1 conflict + C2 gold control). Measure simultaneously:
     $$R_{\text{belief}}(l) = \frac{\Delta_{\text{belief}}^{\text{patched}}(l) - \Delta_{\text{belief}}(\text{Allow})}{\Delta_{\text{belief}}(\text{Omit}) - \Delta_{\text{belief}}(\text{Allow})}, \qquad R_{\text{abstain}}(l) = \frac{\Delta_{\text{abstain}}^{\text{patched}}(l) - \Delta_{\text{abstain}}(\text{Allow})}{\Delta_{\text{abstain}}(\text{Omit}) - \Delta_{\text{abstain}}(\text{Allow})}$$
   - **Noising (`Allow-UNK → Omit`):** Symmetrically patch $h_l^{\text{Allow}}(t_{\text{last}})$ into `Omit` to test causal necessity (does it *induce* Gold → Foil drops on `Omit`?).
   - **Controls:** Exact same window patch from `Neutral-Length → Allow-UNK` and `Omit` from a **random different item** (controls for non-specific residual disruption).
2. **Step 2B — Direct Geometric & Causal Bridge to Minder et al. (ICLR 2025):**
   - On the exact same items, run Minder's explicit intent pair: **`Minder-Ctx`** (*"Always trust the provided answer"*) vs. **`Minder-Mem`** (*"Ignore the provided answer and use your own knowledge"*).
   - At the Gate-2 peak window, extract the top-$k$ ($k \in \{1, 2, 4, 8\}$) SVD subspace $U_k^{\text{Minder}}$ of paired shifts $h_l^{\text{Minder-Mem}} - h_l^{\text{Minder-Ctx}}$ (trained strictly on CV train folds).
   - **On-Manifold Rank-$k$ Subspace Patching:** Replace *only* the projection of $h_l^{\text{Allow}}$ inside $\text{span}(U_k^{\text{Minder}})$ with $h_l^{\text{Omit}}$'s exact projection—zero global RMS scaling distortion—against an equal-rank random orthogonal subspace $U_k^{\text{rand}}$:
     $$\tilde{h}_l = h_l^{\text{Allow}} + U_k (U_k^\top (h_l^{\text{Omit}} - h_l^{\text{Allow}}))$$
- **Go / Kill Numeric Thresholds:**
  - **GO (Localized Mechanistic Circuit Exists):**
    1. A contiguous window of **$\le 20\%$ of layers** achieves **denoising $R_{\text{belief}} \ge 0.50$ AND noising necessity $\ge 0.40$** on unconditioned items (95% CI $> 0$, exceeding matched `Neutral-Length` and random-item patches by $\ge +0.30$ with fluency preserved: `invalid + other <= noop + 2 pp`);
    2. **AND** clears **at least one** mechanistic novelty discriminator:
       - *(Pre-Veto Separation)* Mid-layer window (`depth <= 78%`, before late veto layers) achieves $R_{\text{belief}} \ge 0.40$ while leaving $|R_{\text{abstain}}| \le 0.50 \cdot R_{\text{belief}}$ (decoupled from late output veto), **OR**
       - *(Minder Subspace Coupling)* Low-rank ($k \le 4$) Minder-subspace cross-patching recovers $R_{\text{belief}} \ge 0.40$ (exceeding random rank-$k$ subspace by $\ge +0.30$, proving the abstention option operates directly through Minder's Context-Sensitivity Knob!).
  - **KILL / MECHANISM DOWNGRADE:** If no $\le 20\%$ window at $t_{\text{last}}$ reaches $R_{\text{belief}} \ge 0.30$, run one targeted **multi-position / KV-cache patch** (patching rule + cue token K/Vs); if the effect lives *exclusively* in the final 2–3 layers with $R_{\text{abstain}} \approx R_{\text{belief}}$ (`1:1` collinear with output veto), kill the "upstream Context-vs-Parametric Knob" mechanistic claim and report an honest **late-layer coupled readout** result.

---

### Gate 3 — Component Circuit, CAC Dissociation & Base↔Instruct Transplant (`~6–8h` on 1× RTX 4090)

*Run ONLY if Gate 2 passes—and validate every component headline on the **strictly untouched Confirmatory Split (`N = 400`)**!*

1. **Attribution Patching (AtP) → Exact Head & MLP Patching:**
   - Run linear AtP (2 forward + 1 backward pass per batch) between `Omit` and `Allow-UNK` on the **Discovery split** to rank every attention head $(l, h)$ and MLP sublayer $l$ by attribution to $\Delta_{\text{belief}}^{\text{div}}$ vs. $\Delta_{\text{abstain}}$.
   - Validate top-$K$ ($K \in \{10, 20, 40\}$, $\le 5\%$ of components) by **exact activation patching** on the **frozen Confirmatory split** against random-$K$ components from the exact same layers.
2. **Causal Dissociation vs. Nguyen et al. (NeurIPS 2026) Commit-Abstain Circuit:**
   - Run AtP on fresh `AbstentionBench` (C4 unanswerable vs. answerable) to identify each model's top-5% Commit-Abstain heads (`CAC_C4`).
   - Measure (a) Jaccard overlap between `Arbitration_Top5%` and `CAC_C4`, and (b) **cross-task knockout**: knock out / patch `Arbitration_Top5%` on C4 `AbstentionBench` and `CAC_C4` on C1/C2 conflict—directly testing whether Lead #1's arbitration heads are **causally distinct from** (or an upstream branch feeding into) Nguyen et al.'s Commit-Abstain Circuit.
3. **Matched-Completion Base ↔ Instruct Layer Transplant:**
   - On `q25_7_base ↔ q25_7_it`, `g3_4b_pt ↔ g3_4b_it`, and `olmo3_7b_base ↔ olmo3_7b_it` using character-identical plain completion prompts, transplant the Gate-2/3 layer band from IT → Base and Base → IT on unconditioned C1 + C2 items—testing whether post-training weights inside that narrow layer band are both necessary and sufficient to install the abstention-option arbitration knob.
- **Go / Kill Numeric Thresholds:**
  - **GO (NeurIPS / ICML Main Track):** On the **held-out Confirmatory split**, top $\le 5\%$ components recover **$\ge 60\%$ of unconditioned $\Delta\Delta_{\text{belief}}$** (random-$K$ same-layer baseline $< 10\%$, 95% CI non-overlapping) across **$\ge 2$ families**, with clean C1+C2 behavioral flips and Base↔IT band transplant transferring **$\ge 40\%$** of the IT–Base CDI gap in $\ge 2$ matched Base/IT pairs.
  - **CAP AT WORKSHOP PAPER:** If sparse top-5% components recover $< 30\%$ on the Confirmatory split (distributed circuit) or fail to separate from random same-layer heads, do **not** cherry-pick heads—publish the rock-solid Gate 1 behavioral decomposition + Gate 2 layer/subspace patching result cleanly at a top workshop.

---

### External Verification Criteria (Mandatory Hostile-Reviewer Checklist)

Every final table and claim must pass these **five automated assertions** before submission:

1. **Zero-Leakage Manifest Audit:** Automated check asserting `0` normalized-question and `0` `entity_group`/`subject_id` overlap across `Discovery`, `Confirmatory`, `Exp 1`, `Exp 2 Stage 0`, and prior `Exp 3` splits (explicitly including `AbstentionBench`!).
2. **Batch-Invariance Audit (`B=1` Parity):** On a 50-item stratified audit per model (especially `g3_4b_it` and `g3_4b_pt`), assert `max |logP_batched − logP_B1| < 0.10 nats` and `>= 99%` greedy reply match (permanently preventing Stage 2's `2.34`-nat Gemma batch drift!).
3. **Zero Silent Model Drops & Full Unconditioned Reporting:** Every main table reports **all models in the registered roster** (no silent exclusion like `olmo3_7b_think_sft` in `04_E3A` EDA-6) and leads with **100% unconditioned** metrics alongside transparent abstainer/non-abstainer counts.
4. **Fluency & Parse Gate on Every Patch:** Every patched arm must maintain valid parse rate $\ge 98\%$ and off-manifold `"other"` rate $\le \text{noop} + 2.0\text{ pp}$ (preventing the silent fluent derailment that invalidated `E3-B` linear steering).
5. **Independent Reproduction Artifact:** Freeze exact HuggingFace commit SHAs, manifests, prompt templates, and a single zero-GPU verification script that recomputes every table, bootstrap CI, and p-value directly from saved raw parquets.
