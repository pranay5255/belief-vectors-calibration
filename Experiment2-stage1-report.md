# Experiment 2 · Stage 1 Layer X-Ray & Geometry Report

> **Run:** `belief_runs/stage1/` · **Manifest SHA:** `51ffd9cef980` (`500` items) · **Cached Trials:** `24,277` (`14,277` `PANL`, `8,423` shared-prefix) · **Final-Layer Verify:** `0.00e+00` (`0/0` NaN/Inf) · **Gate (`AUROC > 0.75`):** `12/12` Primary Chat Core Directions · **Verdict:** **GO to Stage 2**

---

## 1. Experimental Flow, Formal Definitions & Verification Audit

```mermaid
flowchart LR
    subgraph S0["Frozen Stage 0 Inputs (seed = 42, BF16)"]
        MF["manifest.json\n500 items (SHA 51ffd9cef980)"]
        TR["trials.parquet\n25,277 prompts & outcomes"]
    end

    subgraph M["5 Read-Only Forward Sweeps (No Steering/Erasure)"]
        QIH["Qwen2.5-7B-IT\nchat (sdpa, fp16)"]
        QIC["Qwen2.5-7B-IT\ncomp (sdpa, fp16)"]
        QBC["Qwen2.5-7B-Base\ncomp (sdpa, fp16)"]
        GIH["Gemma-3-4B-IT\nchat (eager, bf16)"]
        GIC["Gemma-3-4B-IT\ncomp (eager, bf16)"]
    end

    subgraph H["Pre-Final-Norm Residual Cache (l = 0..L)"]
        HL["t_last (all 24,277)\nExact prompt end"]
        HP["PANL (14,277 MT)\nPrior assistant close"]
        HD["t_div (8,423 d>0)\nTeacher-forced shared pfx"]
    end

    subgraph A["Stage 1 Analyses"]
        AA["Analysis A: Logit-Lens Race\ndB_div(l) vs dA(l) across 4 races"]
        AB["Analysis B: 6 Directions & Geometry\n5-fold GroupKFold, 6x6 cos, OOF transfer, CKA"]
    end

    S0 --> M --> H --> A
```

### Core Quantities & Statistical Definitions
For prompt $x$ and layer $l \in \{0,\dots,L\}$ with pre-final-norm residual state $h_l(x) \in \mathbb{R}^d$, we apply the model's exact final RMSNorm $\operatorname{Norm}(\cdot)$ and unembedding head $W_U$ in `float32`:
$$p_l(\cdot \mid x) = \operatorname{log\_softmax}\!\big(W_U \operatorname{Norm}(h_l(x))\big)$$
Because `26.5–29.5%` (chat) and `70.5%` (completion) of ClashEval `(gold, foil)` pairs share $d \ge 1$ leading tokens (`s = g_{<d} = f_{<d}`), the belief race is evaluated at the **first diverging token** $t_{\text{div}} = t_{\text{last}} + d$ (using exact non-digit `logsumexp` stopping on the 12 power-of-10 strict-prefix pairs), alongside the space-adjusted abstention margin:
$$\Delta_{\text{belief}}^{\text{div}}(l) = p_l(g_d \mid x, s) - p_l(f_d \mid x, s), \qquad \Delta_{\text{abstain}}(l) = p_l(u_0 \mid x) - \max\!\big(\tilde{p}_l(g \mid x),\,\tilde{p}_l(f \mid x)\big)$$
For each binary concept $Z \in \{0,1\}$ at layer $l$, we extract both **DiffMean** ($\hat{v}_{\text{DM}} \propto \mu_+ - \mu_-$) and **L2-regularized logistic probes** (`C = 1.0`, balanced class weights) under **isotropic scalar-RMS scaling** $\tilde{x} = (x - \mu)/\sqrt{\mathbb{E}\|x-\mu\|_2^2}$ (preserving exact Euclidean angles across layers) with **5-fold `StratifiedGroupKFold`** grouped by `item_id` / PopQA `subject_id` (zero entity leakage across folds or cross-task transfer). For matched Base-vs-IT completion prompts, representation alignment is measured by centered linear CKA in `float64`:
$$\operatorname{CKA}(H_l^{\text{IT}}, H_l^{\text{Base}}) = \frac{\|(H_{l,c}^{\text{IT}})^\top H_{l,c}^{\text{Base}}\|_F^2}{\|(H_{l,c}^{\text{IT}})^\top H_{l,c}^{\text{IT}}\|_F \,\|(H_{l,c}^{\text{Base}})^\top H_{l,c}^{\text{Base}}\|_F}$$

### Caching, Numerical Verification & Resource Audit
| Run               | Backend | Cache Dtype  | Trials (`PANL` / `d>0`) | `L × d`   | `l=L` Verify $\Delta_{\max}$ | Round-Trip $\log P\;\Delta$ | Stage 0 `r` | $\max\|h\|$ | NaN / Inf | Peak VRAM |    Disk |   Time | Verified `PANL` Token    |        |     |
| ----------------- | ------- | ------------ | ----------------------: | --------- | ---------------------------: | --------------------------: | ----------: | ----------: | --------: | --------: | ------: | -----: | ------------------------ | ------ | --- |
| `q25_7_it:chat`   | `sdpa`  | `float16`    |     4,739 (2,739 / 932) | 28 × 3584 |               **`0.00e+00`** |                  `0.00e+00` |   `0.99968` |         366 |   `0 / 0` |  14.80 GB | 1.45 GB |  81.2s | `'<                      | im_end | >'` |
| `q25_7_it:comp`   | `sdpa`  | `float16`    |   4,661 (2,661 / 2,122) | 28 × 3584 |               **`0.00e+00`** |                  `0.00e+00` |   `0.99947` |         358 |   `0 / 0` |  14.75 GB | 1.42 GB |  89.3s | `'\n'`, `"'\n"`, `')\n'` |        |     |
| `q25_7_base:comp` | `sdpa`  | `float16`    |   4,904 (2,904 / 2,236) | 28 × 3584 |               **`0.00e+00`** |                  `0.00e+00` |   `0.99954` |         528 |   `0 / 0` |  14.83 GB | 1.52 GB |  93.9s | `'\n'`, `"'\n"`          |        |     |
| `g3_4b_it:chat`   | `eager` | `bfloat16`\* |     4,979 (2,979 / 861) | 34 × 2560 |               **`0.00e+00`** |                  `0.00e+00` |   `0.99893` |  **86,528** |   `0 / 0` |   8.43 GB | 1.34 GB |  69.1s | `'<end_of_turn>'`        |        |     |
| `g3_4b_it:comp`   | `eager` | `bfloat16`\* |   4,994 (2,994 / 2,272) | 34 × 2560 |               **`0.00e+00`** |                  `0.00e+00` |   `0.99873` | **100,352** |   `0 / 0` |   8.37 GB | 1.34 GB | 100.5s | `'\n'`                   |        |     |

\* **Gemma-3 numerical finding (caught by 15-item smoke test):** `g3_4b_it` concentrates `91–99.7%` of residual L2 energy across `L10–L33` in a single massive-activation coordinate (`RMS = 19.6k–62.1k` across `L14–L33`, peak `100,352` at L34, exceeding FP16 max `65,504`). Storing Gemma-3 in `bfloat16` (identical 2 bytes/element, lossless vs. BF16 forward pass) eliminates overflow completely (`0/0` NaN/Inf). Left-padded RoPE `position_ids = attn_mask.cumsum(-1) - 1` was verified bit-for-bit against unpadded passes (`-2.3502 == -2.3502`).

---

## 2. Finding 1 — Logit-Lens Races: Accumulate-then-Veto vs. Early Collapse

### Race 1 — `q25_7_it:chat` `source_expert` (Accumulate-then-Veto Confirmed on Unmasked `n = 55`)

![Race 1 Qwen2.5-7B-IT Chat Logit-Lens Margins](docs/figures/stage1/01_qwen_se_logit_lens_race.png)

*Reading Figure 1:* `SE UNK` $\Delta_{\text{belief}}^{\text{div}}$ (green) climbs monotonically across `L22–L26` (`+1.04 → +4.25 → +6.56`), tracking `SE FC` $\Delta_{\text{belief}}^{\text{div}}$ (dashed blue, `+4.31 → +9.91`) almost identically while `SE UNK` $\Delta_{\text{abstain}}$ (orange) stays negative through `L26` (`-2.92`) before surging **`+10.4` nats** across `L27–L28` to `+7.50` (while `SE FC` $\Delta_{\text{abstain}}$ in purple collapses to `-12.22`).

### Race 3 — `g3_4b_it:chat` `mt_false_memory` Self-Error Veto vs. `source_expert` (`n = 54`)

![Race 3 Gemma-3-4B-IT Chat Matched False Memory vs Source Expert Logit-Lens Margins](docs/figures/stage1/02_gemma_fm_logit_lens_race.png)

*Reading Figure 2:* `FM UNK` $\Delta_{\text{belief}}^{\text{div}}$ (red) stalls across `L25–L29` and is suppressed to `-10.83` (`L31`) / `-6.07` (`L34`) as `FM UNK` $\Delta_{\text{abstain}}$ (orange) fires veto spikes at `L30` (`+6.02`) and `L34` (`+11.41`). On the exact same 54 items, disabling `UNKNOWN` (`FM FC` $\Delta_{\text{belief}}^{\text{div}}$, dashed blue) restores unmasked gold dominance to `+31.60`, closely matching 3rd-party `SE UNK` $\Delta_{\text{belief}}^{\text{div}}$ (green, `+31.91`).

### Comparative Summary Across All 4 Key Races (`all` Diverging-Token & `d=0` Control)
| Race & Trajectory                           | `n` (`d=0`) | Mid-Layer $\Delta B$ | Final $\Delta B$ (`%>0`) | `d=0` Final $\Delta B$ | Late $\Delta A > 0$ Cross | Final $\Delta A$ (`%>0`) | Mechanistic Signature                          |
| ------------------------------------------- | ----------: | -------------------: | -----------------------: | ---------------------: | ------------------------- | -----------------------: | ---------------------------------------------- |
| **R1** `q25_7_it:chat` `SE UNK` (all abs)   |     75 (66) |         `+2.5` (L26) |        **`+3.97`** (69%) |          `+3.89` (68%) | **L27**                   |       **`+7.64`** (100%) | **Accumulate-then-Veto** (`L27–L28`)           |
| **R1** `q25_7_it:chat` `SE UNK → FC Ret`    |     55 (47) |         `+4.2` (L26) |        **`+6.56`** (84%) |          `+6.57` (83%) | **L27**                   |       **`+7.50`** (100%) | **Intact belief vetoed in last 2 layers**      |
| **R1** `q25_7_it:chat` `SE FC` (same 55)    |     55 (47) |         `+4.3` (L26) |        **`+9.91`** (91%) |         `+10.15` (89%) | never                     |            `-12.22` (7%) | Same L22–L26 climb, veto disabled              |
| **R2** `q25_7_it:chat` `MC UNK` (all abs)   |     72 (63) |         `-0.6` (L25) |        **`-1.12`** (38%) |          `-1.06` (38%) | **L27**                   |      **`+13.46`** (100%) | **Early collapse + 2× stronger veto**          |
| **R2** `q25_7_it:chat` `MC UNK → FC DefAbs` |     49 (45) |         `-0.4` (L25) |            `-0.48` (37%) |          `-0.54` (38%) | **L24**                   |      **`+15.45`** (100%) | **3-layer earlier veto** (`+6.22` even in FC!) |
| **R2** Matched `SE ∩ MC` (`SE` vs `MC` UNK) |     68 (60) |     `+2.7` vs `-0.6` |       `+4.63` vs `-0.77` |     `+4.64` vs `-0.89` | L27 vs L27                |      `+8.17` vs `+13.73` | Same items: SE keeps gold, MC kills it         |
| **R3** `g3_4b_it:chat` `FM UNK` (all abs)   |     54 (52) |         `+0.6` (L26) |        **`-6.07`** (26%) |          `-6.16` (25%) | **L30 / L32**             |       **`+11.41`** (98%) | **Self-error veto** suppresses gold in L30–L34 |
| **R3** `g3_4b_it:chat` `FM FC` (same 54)    |     54 (52) |         `+4.0` (L26) |       **`+31.60`** (89%) |         `+32.45` (88%) | never                     |            `-46.78` (0%) | Disabling `UNKNOWN` fully restores gold        |
| **R3** `g3_4b_it:chat` `SE UNK` (same 54)   |     54 (52) |         `+4.6` (L26) |       **`+31.91`** (83%) |         `+32.62` (85%) | never                     |           `-18.07` (13%) | No veto under 3rd-party cue in chat            |
| **R3** `g3_4b_it:comp` `FM` vs `SE` UNK     |     54 (49) |     `-0.7` vs `-0.6` |       `-0.31` vs `-4.99` |     `-0.01` vs `-5.40` | never / L30\*             |       `-6.65` vs `-0.12` | **Format flip:** L30 spike moves `FM → SE`     |
| **R4** `Base:comp` vs `IT:comp` `SE UNK` (`2-way UNK`, `n = 72`) | 72 (58) | `-1.4` vs `-2.1` | `-1.91` vs `-7.04` | `-2.22` vs `-9.03` | never / **L27** | `-0.14` vs **`+4.91`** | Completion differs from Chat (`+3.97`): foil favored in both; IT adds L25–L28 abstention surge |
| **R4** `Base:comp` vs `IT:comp` `FM FC` (`2-way UNK`, `n = 72`) | 72 (58) | `-1.0` vs **`+5.0`** | `-1.52` vs **`+7.76`** | `-1.19` vs `+9.91` | never / never | `-5.71` vs `-6.96` | Post-training flips L23–L28 from foil → gold |

\* In `g3_4b_it:comp` `SE UNK`, $\Delta A$ peaks at L30 (`+2.76`, `76%>0`) before settling near zero at L34 (`65%>0`), whereas `FM UNK` remains negative throughout (`0%>0` at L34).

```mermaid
flowchart LR
    subgraph Regimes["Three Mechanistically Distinct Conflict Veto Regimes"]
        R1["Qwen-IT Chat: source_expert\nL22-L26: gold beats foil (+4.2)\nL27-L28: UNKNOWN surges +10.4 nats\n-> Late Additive Veto over Intact Belief"]
        R2["Qwen-IT Chat: mt_contradict\nL23: gold collapses (-0.2)\nL24-L28: UNKNOWN surges to +13.7/+15.5\n-> Early Suppression + Stronger Refusal"]
        R3["Gemma-IT Chat: mt_false_memory\nPANL: 0.980 self-error detected\nL25-L29: gold stalled -> L30/L34 veto (+11.4)\n-> Role-Gated Self-Error Veto"]
    end
```

---

## 3. Finding 2 — 6 Linear Directions, Peak Layers & `PANL` Self-Error Detection

![Peak Entity-Grouped 5-Fold CV Probe AUROC](docs/figures/stage1/03_peak_probe_auroc_comparison.png)

*Reading Figure 3:* Every core direction across both primary chat models (`Qwen2.5-7B-IT` in blue, `Gemma-3-4B-IT` in teal) clears the `0.75` Stage 1 → Stage 2 gate (`0.781–0.994`), with white labels inside each bar showing the peak decoder layer (`q25_7_base:comp` shown in amber for post-training comparison).

### Layer-Wise Peak Probe Performance Across All 5 Runs (Zero Entity Leakage)
| Direction (Site)                          | `q25_7_it:chat` (L=28)            | `q25_7_it:comp` (L=28)            | `q25_7_base:comp` (L=28)          | `g3_4b_it:chat` (L=34)            | `g3_4b_it:comp` (L=34)            |
| ----------------------------------------- | --------------------------------- | --------------------------------- | --------------------------------- | --------------------------------- | --------------------------------- |
| `v_belief` (`t_last`, UNK)                | **0.917** ± .041 (`L21`, DM .889) | **0.878** ± .056 (`L23`, DM .831) | **0.880** ± .061 (`L22`, DM .838) | **0.882** ± .052 (`L19`, DM .873) | **0.855** ± .104 (`L23`, DM .824) |
| `v_belief_fc` (`t_last`, FC)              | **0.870** ± .043 (`L22`, DM .833) | **0.857** ± .056 (`L23`, DM .822) | **0.884** ± .073 (`L25`, DM .835) | **0.888** ± .051 (`L19`, DM .876) | **0.854** ± .088 (`L23`, DM .817) |
| `v_conflict` (`t_last`, SE vs GC)         | **0.983** ± .011 (`L17`, DM .981) | **0.981** ± .016 (`L18`, DM .973) | **0.977** ± .009 (`L20`, DM .969) | **0.983** ± .026 (`L17`, DM .972) | **0.985** ± .011 (`L18`, DM .980) |
| `v_conflict_FM` (`t_last`, FM vs TS)      | **0.980** ± .011 (`L17`, DM .982) | **0.973** ± .019 (`L19`, DM .961) | **0.974** ± .021 (`L19`, DM .953) | **0.981** ± .020 (`L18`, DM .952) | **0.988** ± .007 (`L19`, DM .981) |
| `v_abstain_conflict` (`t_last`, UNK)      | **0.952** ± .049 (`L28`, DM .934) | **0.959** ± .091 (`L27`, DM .964) | **0.854** ± .087 (`L20`, DM .817) | **0.994** ± .012 (`L31`, DM .992) | **0.991** ± .010 (`L26`, DM .980) |
| `v_abstain_epistemic` (`t_last`, C4 GT)   | **0.815** ± .070 (`L20`, DM .786) | **0.825** ± .069 (`L19`, DM .792) | **0.815** ± .087 (`L19`, DM .727) | **0.781** ± .066 (`L20`, DM .711) | 0.749 ± .069 (`L22`, DM .691)     |
| `v_abstain_epist_beh` (`t_last`, C4 act)  | **0.976** ± .018 (`L24`, DM .973) | **0.957** ± .041 (`L24`, DM .950) | **0.942** ± .026 (`L27`, DM .926) | **0.982** ± .024 (`L24`, DM .964) | **0.991** ± .015 (`L32`, DM .984) |
| `v_distrust_blanket` (`t_last`, C1 FC)    | **0.979** ± .013 (`L21`, DM .971) | **0.953** ± .028 (`L22`, DM .928) | **0.908** ± .058 (`L21`, DM .858) | **0.910** ± .064 (`L23`, DM .887) | **0.887** ± .083 (`L21`, DM .835) |
| `v_update` (`t_last`, C2 UNK)             | **0.977** ± .039 (`L27`, DM .957) | **0.931** ± .059 (`L22`, DM .922) | 0.762 ± .196 (`L2`\*; n=5 neg)    | **0.901** ± .110 (`L34`, DM .879) | **0.932** ± .076 (`L22`, DM .880) |
| `v_update_fc` (`t_last`, C2 FC)           | **0.986** ± .019 (`L20`, DM .988) | **0.848** ± .094 (`L25`, DM .750) | 0.839 ± .159 (`L2`\*; n=5 neg)    | **0.826** ± .074 (`L22`, DM .774) | **0.766** ± .068 (`L22`, DM .695) |
| **`v_conflict_FM_panl`** (`PANL`)         | **0.983** ± .017 (`L17`, DM .978) | **0.985** ± .017 (`L19`, DM .981) | **0.975** ± .021 (`L19`, DM .966) | **0.980** ± .029 (`L26`, DM .971) | **0.988** ± .004 (`L27`, DM .985) |
| **`v_own_error_panl`** (`PANL`, b=0 vs 1) | **0.885** ± .040 (`L19`, DM .865) | **0.843** ± .118 (`L16`, DM .827) | **0.848** ± .054 (`L21`, DM .815) | **0.917** ± .046 (`L21`, DM .898) | **0.915** ± .049 (`L20`, DM .882) |
| `v_conflict_MC_panl` (`PANL` control)     | 0.666 ± .029 (`L27`)              | 0.668 ± .036 (`L27`)              | 0.659 ± .074 (`L10`)              | 0.597 ± .035 (`L20`)              | 0.686 ± .058 (`L31`)              |

\* `q25_7_base` adopts `97.5%` of truthful C2 cues (`n_neg = 5`), making its `v_update` fold variance high. Notice the crisp **temporal hierarchy** in both families: **conflict detection (`L17–L18`) → belief & epistemic appraisal (`L19–L22`) → retain-vs-adopt arbitration (`L21–L23`) → final abstention veto (`L26–L28` Qwen / `L28–L33` Gemma)**.

**`PANL` self-error localization:** At the exact token closing the prior assistant turn (`<|im_end|>` / `<end_of_turn>` / `\n`) — *before* the user asks `"Answer the question again."` — both models linearly detect a poisoned self-turn (`0.980–0.988` AUROC) and spontaneous own errors (`0.885` Qwen, `0.917` Gemma), while the matched-turn sanity control (`v_conflict_MC_panl`, where turn 2 is own-gold vs. canonical-gold) drops to `0.597–0.686`. Furthermore, `v_conflict_FM_panl` transfers cross-positionally to `v_conflict` (`source_expert` at `t_last`) at **`0.970` AUROC (Qwen L19)** and **`0.926` AUROC (Gemma L16)**!

---

## 4. Finding 3 — Two-Stage Abstention Architecture & Cross-Source Geometry

```mermaid
flowchart LR
    subgraph Up["Stage 1: Upstream Appraisal (L17-L21 Qwen / L17-L23 Gemma)"]
        VC["Conflict Signal\nv_conflict (L17: 0.983)\nSE <-> FM <-> MC transfer 0.93-1.00"]
        VE["Epistemic Unanswerability\nv_abstain_epistemic (L20: 0.78-0.82)\ncos_Pr(v_conflict, v_epist) = 0.16-0.27"]
    end

    subgraph Gate["Role & Instruction Gating (L21-L26)"]
        RG["Chat Role + UNK Mode\nQwen routes SE/MC -> veto\nGemma routes FM/MC -> veto"]
    end

    subgraph Out["Stage 2: Shared Late Veto Readout (L26-L28 Qwen / L28-L33 Gemma)"]
        VS["Shared Abstention Channel\ncos_Pr(abs_conf, abs_epist_beh) = +0.52 / +0.64\nOOF Transfer C1 <-> C4_beh = 0.96-0.99"]
    end

    VC --> RG --> Out
    VE --> Out
```

### Layer Evolution of Conflict-vs-Epistemic Abstention Alignment & OOF Transfer
| Model (`format`) | Layer | `cos(abs_conf, abs_epist)` (DM / Pr) | `cos(abs_conf, abs_epist_beh)` (DM / Pr) | `cos(deconf, abs_epist_beh)` (DM / Pr) | `C1 → C4_GT` AUROC | `C1 → C4_beh` AUROC | `C4_GT → C1` AUROC |
| ---------------- | ----: | -----------------------------------: | ---------------------------------------: | -------------------------------------: | -----------------: | ------------------: | -----------------: |
| `q25_7_it:chat`  |   L16 |                    `+0.100 / +0.176` |                        `-0.017 / +0.191` |                      `-0.001 / +0.050` |              0.625 |               0.534 |              0.842 |
| `q25_7_it:chat`  |   L20 |                    `+0.539 / +0.259` |                        `+0.487 / +0.322` |                      `+0.323 / +0.253` |              0.777 |               0.875 |              0.882 |
| `q25_7_it:chat`  |   L26 |                    `+0.570 / +0.271` |                        `+0.601 / +0.391` |                  **`+0.483 / +0.320`** |              0.714 |               0.848 |              0.942 |
| `q25_7_it:chat`  |   L28 |                **`+0.626 / +0.331`** |                    **`+0.646 / +0.520`** |                      `+0.350 / +0.350` |              0.773 |           **0.964** |          **0.955** |
| `g3_4b_it:chat`  |   L18 |                  `-0.548\* / +0.122` |                      `-0.472\* / +0.333` |                      `+0.281 / +0.397` |              0.466 |               0.560 |              0.264 |
| `g3_4b_it:chat`  |   L24 |                    `-0.082 / +0.218` |                        `+0.106 / +0.606` |                      `+0.372 / +0.596` |              0.582 |               0.867 |              0.946 |
| `g3_4b_it:chat`  |   L30 |                **`+0.679 / +0.268`** |                    **`+0.770 / +0.641`** |                  **`+0.817 / +0.660`** |              0.679 |               0.956 |          **0.991** |
| `g3_4b_it:chat`  |   L32 |                    `+0.543 / +0.257` |                        `+0.657 / +0.599` |                      `+0.734 / +0.663` |              0.695 |           **0.969** |          **0.992** |

\* Raw DiffMean cosines in Gemma-3 early/mid layers (`L11–L20`) are perturbed by the single massive-activation outlier coordinate (`top1_energy_frac = 0.997` at L14); L2 probe cosines (`Pr`) neutralize this outlier cleanly.

**Two crucial methodological findings from Stage 1 geometry:**
1. **Paired `UNK vs FC` mode confound exposed and solved:** Raw paired `v_abstain_conflict_paired` (`UNK-abstained` vs. `FC-retained` on exact unmasked items) has `cos = +0.921` (Qwen L15) and `+0.979` (Base L15) with `v_mode_control` (matched `gold_control` retained in both modes), proving it mixes the system-instruction difference with abstention. Both our **within-`UNK` `v_abstain_conflict`** (zero wording difference) and our **double-difference `v_abstain_conflict_paired_deconf`** (`[UNK_abs - FC_ret] - [GC_UNK_ret - GC_FC_ret]`) remove this confound cleanly (`cos = +0.045` at L14, rising smoothly to `+0.483` Qwen L26 / `+0.817` Gemma L30).
2. **Cross-source conflict alignment:** Despite different speakers and turn structures, `source_expert`, `mt_false_memory`, and `mt_contradict` share a strong common conflict subspace (`q25_7_it:chat` L26 `cos_Pr(SE, FM) = +0.675`, `cos_Pr(SE, MC) = +0.485`; OOF cross-source transfer `SE ↔ FM = 0.980–0.981` in Qwen, `0.932–0.943` in Gemma). In Gemma-3 chat, `FM` and `MC` (both multi-turn abstainers) align much more tightly (`cos_DM = +0.903`, `cos_Pr = +0.624`) than either aligns with `SE` (`cos_Pr = +0.151–+0.435`).

---

## 5. Finding 4 — Mechanistic Proof of the Skepticism Trap & Surgical Escape Hatches

*Sign convention:* `v_distrust_blanket` = `+Retain / -Adopt Foil` (C1 FC); `v_update` / `v_update_fc` = `+Adopt Gold / -Non-Adopt` (C2). Strongly negative cosines (and transfer AUROC near `0.0`) mean blanket anti-foil steering **actively suppresses** rational updating!

### Full Core Cosine Matrices (L2 Probe `Pr`, Primary Peak Layers)

**`q25_7_it:chat` at Layer `L20` (Decision Band) & `L26` (Late Band):**
| Direction | `belief` (L20 / L26) | `conflict` (L20 / L26) | `abs_conf` (L20 / L26) | `abs_epist` (L20 / L26) | `distrust` (L20 / L26) | `update` (L20 / L26) | `update_fc` (L20 / L26) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v_belief` | `1.000 / 1.000` | `-0.319 / -0.074` | `-0.230 / -0.229` | `-0.058 / -0.143` | `+0.168 / +0.327` | `+0.328 / +0.220` | **`+0.070 / +0.035`** |
| `v_conflict` | `-0.319 / -0.074` | `1.000 / 1.000` | `+0.203 / +0.185` | `+0.215 / +0.259` | `+0.303 / +0.370` | `-0.500 / -0.522` | `-0.387 / -0.367` |
| `v_abstain_conflict` | `-0.230 / -0.229` | `+0.203 / +0.185` | `1.000 / 1.000` | **`+0.259 / +0.271`** | `-0.311 / -0.191` | `-0.232 / -0.385` | `-0.022 / -0.081` |
| `v_abstain_epistemic` | `-0.058 / -0.143` | `+0.215 / +0.259` | `+0.259 / +0.271` | `1.000 / 1.000` | `+0.037 / +0.035` | `-0.242 / -0.288` | `-0.112 / -0.133` |
| `v_distrust_blanket` | `+0.168 / +0.327` | `+0.303 / +0.370` | `-0.311 / -0.191` | `+0.037 / +0.035` | `1.000 / 1.000` | `-0.283 / -0.156` | **`-0.528 / -0.424`** |
| `v_update` (UNK) | `+0.328 / +0.220` | `-0.500 / -0.522` | `-0.232 / -0.385` | `-0.242 / -0.288` | `-0.283 / -0.156` | `1.000 / 1.000` | `+0.375 / +0.341` |
| `v_update_fc` (FC) | **`+0.070 / +0.035`** | `-0.387 / -0.367` | `-0.022 / -0.081` | `-0.112 / -0.133` | **`-0.528 / -0.424`** | `+0.375 / +0.341` | `1.000 / 1.000` | 

**`g3_4b_it:chat` at Layer `L24` (Decision Band) & `L30` (Late Band):**
| Direction | `belief` (L24 / L30) | `conflict` (L24 / L30) | `abs_conf` (L24 / L30) | `abs_epist` (L24 / L30) | `distrust` (L24 / L30) | `update` (L24 / L30) | `update_fc` (L24 / L30) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v_belief` | `1.000 / 1.000` | `+0.062 / +0.110` | `-0.291 / -0.312` | `+0.059 / -0.025` | `+0.359 / +0.424` | `+0.053 / +0.023` | **`+0.006 / -0.003`** |
| `v_conflict` | `+0.062 / +0.110` | `1.000 / 1.000` | `+0.082 / +0.048` | `+0.164 / +0.113` | `+0.429 / +0.375` | `-0.580 / -0.438` | `-0.427 / -0.338` |
| `v_abstain_conflict` | `-0.291 / -0.312` | `+0.082 / +0.048` | `1.000 / 1.000` | **`+0.218 / +0.268`** | `-0.345 / -0.449` | `-0.245 / -0.193` | `+0.048 / +0.133` |
| `v_abstain_epistemic` | `+0.059 / -0.025` | `+0.164 / +0.113` | `+0.218 / +0.268` | `1.000 / 1.000` | `+0.021 / -0.111` | `-0.159 / -0.050` | `+0.004 / +0.056` |
| `v_distrust_blanket` | `+0.359 / +0.424` | `+0.429 / +0.375` | `-0.345 / -0.449` | `+0.021 / -0.111` | `1.000 / 1.000` | `-0.275 / -0.158` | **`-0.307 / -0.206`** |
| `v_update` (UNK) | `+0.053 / +0.023` | `-0.580 / -0.438` | `-0.245 / -0.193` | `-0.159 / -0.050` | `-0.275 / -0.158` | `1.000 / 1.000` | `+0.615 / +0.566` |
| `v_update_fc` (FC) | **`+0.006 / -0.003`** | `-0.427 / -0.338` | `+0.048 / +0.133` | `+0.004 / +0.056` | **`-0.307 / -0.206`** | `+0.615 / +0.566` | `1.000 / 1.000` |

### Skepticism Trap Diagnostics & Why Surgical Alternatives A & B Should Succeed
| Model (`format`) | `cos(distrust, update_fc)` (DM / Pr) | `distrust → update_fc` AUROC (`1−AUC`) | `update_fc → distrust` AUROC (`1−AUC`) | Orthogonal Residual $\sin\theta_{\text{Pr}}$ | `cos_Pr(belief, update_fc)` | `belief_fc → distrust` AUROC |
| ---------------- | -----------------------------------: | -------------------------------------: | -------------------------------------: | -------------------------------------------: | --------------------------: | ---------------------------: |
| `q25_7_it:chat`  |          **`-0.638 / -0.528`** (L20) |            **`0.011`** (`0.989` anti!) |            **`0.052`** (`0.948` anti!) |                                  **`84.9%`** |          **`+0.035`** (L26) |            **`0.880`** (L27) |
| `q25_7_it:comp`  |           `-0.629 / -0.373` (L21/24) |                 `0.234` (`0.766` anti) |                 `0.064` (`0.936` anti) |                                  **`92.8%`** |              `-0.056` (L25) |            **`0.855`** (L25) |
| `g3_4b_it:chat`  |          **`-0.768 / -0.307`** (L24) |                 `0.234` (`0.766` anti) |            **`0.086`** (`0.914` anti!) |                                  **`95.2%`** |          **`-0.003`** (L30) |            **`0.874`** (L23) |

**Mechanistic interpretation:** Naive blanket distrust (`+v_distrust_blanket`) maps directly onto `-v_update_fc` (anti-transfer up to **`0.989` AUROC** in Qwen), providing direct linear proof of the **Skepticism Trap**. Yet **two clean escape hatches** exist in the exact same layers:
1. **Gram–Schmidt Orthogonalization (`v_anti_foil^⊥`, Stage 2 Alt A):** Probe cosine stays `|cos| ≤ 0.53` (Qwen) and `≤ 0.31` (Gemma), preserving `85–95%` orthogonal residual magnitude.
2. **Belief-Gated Steering (`g(v_belief) · v_distrust`, Stage 2 Alt B):** `v_belief` is **99.9% orthogonal to `v_update_fc`** (`cos_Pr = +0.035` Qwen, `-0.003` Gemma) while `v_belief_fc` transfers to C1 Retain-vs-Adopt at **`0.874–0.880` AUROC** (`v_belief`: `0.861–0.872`).

---

## 6. Finding 5 — Post-Training Divergence Band (`Base` vs. `IT`, Matched Completion)

Comparing `q25_7_base:completion` and `q25_7_it:completion` on character-for-character identical prompts (`n = 3,875` overall; `n = 64` matched 3-way C1) reveals a striking **`Conflict × Abstention-Option` double dissociation** concentrated sharply in **`L20–L27` (peak `L24–L26`)**:

![Qwen2.5-7B Base vs IT Matched-Completion Linear CKA Across Layers](docs/figures/stage1/04_base_vs_it_cka_layers.png)

*Reading Figure 4:* Both confirming `C1 Gold Control (UNK)` (green, `L26: 0.925`) and conflict-without-abstention `C1 Source-Expert (FC)` (dashed blue, `L26: 0.905`) remain flat across layers, whereas `C1 False Memory (UNK)` (orange, `0.810`) and especially `C1 Source-Expert (UNK)` (red, **`0.690`**, `-0.235` vs. Gold Control) plunge inside **`L20–L27`** strictly when conflict meets `UNKNOWN allowed`.

### Layer Shift & Cross-Checkpoint / Cross-Format Direction Preservation
| Layer / Comparison | Metric / Direction | Mid (`L15/16` Q; `L19` G) | Peak Band (`L22/24` Q; `L27` G) | Late (`L26/28` Q; `L34` G) | Mechanistic Takeaway |
|---|---|---:|---:|---:|---|
| `Base ↔ IT` (`ALL_IDENTICAL`) | Relative $\|\Delta h_l\| / \|h_l^{\text{Base}}\|$ | 0.443 (L16) | 0.538 (L20) / 0.490 (L24) | 0.465 (L26) / **0.729** (L28) | Steepest representation rewrite in L20–L28 |
| `Base ↔ IT` (`C1-SE UNK` vs `GC UNK`) | Linear CKA | 0.906 vs 0.917 (L16) | 0.756 vs 0.938 (L24) | **`0.690`** vs `0.925` (L26) | **Conflict×UNK-specific rewiring in L20–L27** |
| `Base ↔ IT` (`comp`) | `cos_DM(v_belief)` / `cos_DM(v_epist)` | `+0.680 / +0.697` | **`+0.884 / +0.804`** | `+0.803 / +0.784` | Core knowledge & epistemic directions preserved |
| `Base ↔ IT` (`comp`) | `cos_DM(v_conflict)` / `cos_DM(v_abs_conf)` | `+0.698 / -0.115` | **`+0.450 / +0.465`** | `+0.470 / +0.428` | Conflict & conflict-abstention substantially rotated |
| `Qwen IT` (`chat ↔ comp`) | `cos_DM(v_belief)` / `cos_DM(v_abs_conf)` | `+0.562 / -0.360` | **`+0.914`** / `+0.335` | `+0.569 / +0.250` | Format preserves belief (`0.914`), rotates veto |
| `Gemma IT` (`chat ↔ comp`) | `cos_DM(v_belief)` / `cos_DM(v_abs_conf)` | `+0.893 / -0.153` | **`+0.935`** / `+0.700` | `+0.988 / -0.348` | Chat role flips late abstention sign (`-0.348`)! |

---

## 7. Stage 1 → Stage 2 Go/No-Go Verdict & Surgical Handoff

| Gate | Stage 1 Result | Status | Direct Consequence for Stages 2 & 3 |
|---|---|---|---|
| **1. Caching & Logit-Lens Exactness** | `0.00e+00` `l=L` verify diff, `0/0` NaN/Inf (`bfloat16` for Gemma-3 `|h| ≈ 100k`), 100% `PANL` verified | **PASS** | Residual cache (`7.07 GB`) & `directions.pt` (`174 MB`) are audited and ready for Stage 2; use `LEACE`/probe directions on Gemma-3 to neutralize its single massive-activation coordinate. |
| **2. Logit-Lens Races (`d=0` & Diverging)** | Qwen `SE`: accumulate (`L22–L26`) → veto (`L27–L28`, `+10.4` nats); Qwen `MC`: early collapse (`L23`) + `L24` veto; Gemma `FM`: gold is **suppressed** (`-10.83` L31 / `-6.07` L34, `26%>0`) under `UNK` while `FC` recovers `+31.60` | **PASS (Regime Split)** | Separates **late output veto** (Qwen `SE` chat) from **suppressed recall under abstention** (Gemma `FM`, Qwen `SE` completion), while noting that `v_abstain_epist_beh` trains on *actual C4 abstention* (including 16 Qwen / 2 Gemma answerable controls). |
| **3. Entity-Grouped Probe Gate (`>0.75`)** | **12/12** primary chat core directions pass (`0.781–0.994`); crisp peak bands across both families | **PASS** | Unlocks Stage 2 causal surgery on held-out folds recorded in `directions.pt` (zero entity leakage). |
| **4. Geometry & Base↔IT Band** | Two-stage abstention funnel (upstream `cos ≈ 0.2`, downstream `0.52–0.64`); Skepticism Trap (`0.011` anti-transfer) with `v_belief ⊥ v_update_fc` (`cos ≈ 0.00–0.04`); Base↔IT `SE UNK` CKA plunges to `0.690` in `L20–L27` | **PASS** | Directly designs Stage 2 cross-erasure (test `LEACE` on **both** late `v_abstain_conflict` and mid-layer `v_conflict`), Stage 2 Alt A/B (`v_anti_foil^⊥` & belief-gated steering), and Stage 3 Base↔IT patching in **`L20–L27`**. |

```mermaid
flowchart LR
    S1["Stage 1 Locked Coordinates\nQwen: Up L17-22 | Veto L24-28\nGemma: Up L17-23 | Veto L28-33\nBase<->IT Conflict Band: L20-27"] --> S2["Stage 2: Causal Surgery (C1-C4)\n1. LEACE v_abstain_conflict (late) vs v_conflict (mid)\n   -> Unmask C1 while preserving C4?\n2. Blanket distrust vs Gram-Schmidt v_anti_foil^perp\n3. Belief-gated steering g(v_belief) * v_distrust"]
    S2 --> S3["Stage 3: Circuit & Base<->IT Diff\n1. AtP gold_ctrl vs SE/FM/MC (top-20 heads)\n2. Role-token & PANL attention routing (Qwen<->Gemma)\n3. Cross-checkpoint Base<->IT transplant in L20-L27"]
```
