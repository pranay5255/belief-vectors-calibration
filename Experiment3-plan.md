# Experiment 3 · Strategic Decision Plan for ICML 2027 (3 Candidate Paths)

> **Status:** **Pre-Execution Strategic Blueprint** (for adversarial scrutiny before writing code) · **Date:** December 25, 2026 · **Hardware:** Single RTX 4090 (24 GB) · **Target Venue:** **ICML 2027 Workshops (~April 30, 2027)** *(skipping Jan 22, 2027 ICML Main Track; optional expansion to NeurIPS 2027 in May)*

---

## 1. Diagnosis & ICML 2027 Strategic Context

### Why Previous Projects Stalled Before Publication (Lessons from Experiment 2)
Auditing [Experiment 2 Stage 0](Experiment2-stage0-report.md), [Stage 1](Experiment2-stage1-report.md), and [Stage 2](Experiment2-stage2-report.md) exposed four recurring workflow traps—none of which are engineering limitations:

1. **AI-accelerated complexity before core validation ("The 134-Arm Trap"):** Building ~11,000 lines of mechanistic code and 118,006 trials in 3 days hid silent control bugs (random LEACE scale capped at `1.5` = `3.6%–4.4%` of treatment RMS; `panl_tok_idx == -1` silently skipping all C4 rows; missing gated-random control) until after the pipeline was complete.
2. **Validating on the discovery dataset:** Reusing all 100 PopQA items from Experiment 1 drove nearly all C1 unmasking—including **20/20** of Gemma's `foil → gold` switches (`16` capitals, `4` other PopQA, **`0`** fresh ClashEval).
3. **Crowded, brittle mechanistic niche:** Observational probing + linear steering/LEACE on 2 small checkpoints in abstention/sycophancy now competes against 15+ 2025–2026 top-venue papers (Ling et al., EMNLP 2026; Nguyen et al., NeurIPS 2026; Itai et al., Nov 2026; Yue et al., Nov 2026; EMNLP Findings 2026 #1208).
4. **Late audits triggering full resets:** Running adversarial review *after* weeks of work makes abandoning feel rational, resetting domain depth to zero every month. The fix is running the adversarial pre-mortem on a **1-page plan (Abstract + Main Table)** *before* coding, then running a **48-hour, <300-line fresh-data kill-switch**.

### ICML 2027 Timeline & Decision Map
* **ICML 2027 Main Track:** Abstract **Jan 14, 2027**, Full Paper **Jan 22, 2027** (two-stage fast screening) → **SKIP.** Forcing unreplicated experiments into a 28-day window invites a Stage-1 rejection.
* **ICML 2027 Workshops:** Accepted workshops announced **Feb 26, 2027**; submissions due **~April 30, 2027** (~4 months runway) → **PRIMARY TARGET.** Four pages, one undeniable claim, clean controls, high acceptance-per-effort, and a clean springboard to NeurIPS 2027.

![ICML 2027 Strategy Map: Timeline & Research Path Positioning](docs/figures/exp3_strategy/01_icml2027_strategy_roadmap.png)

```mermaid
flowchart TD
    START["Dec 25, 2026: Choose Direction\nTarget: ICML 2027 Workshops (~Apr 30, 2027)"]
    START --> Q1{"Keep abstention/conflict domain\nor clean slate?"}

    Q1 -->|"Test strongest surviving anomaly first"| PA["Path A: 48-Hour Kill-Switch\n500 fresh high-recall QA x 3-4 models\nPostHoc-Mask vs. Upfront-FC transition matrix"]
    Q1 -->|"Pivot straight to evaluation audit"| PB["Path B: 4-Cell Audit of Published Methods\nCAA, LEACE, Context-Knob, Abstention Dir + Mask\n4 fresh models x C1-C4 Pareto frontier"]
    Q1 -->|"Clean slate (avoid mech-interp swamp)"| PC["Path C: Reasoning Early-Stopping Audit\nCoDE-Stop, RCP, Entropy vs. Parallel Voting\n4 open reasoning models x Acc/ECE/Traps"]

    PA --> G1{"Fresh foil->gold > gold->foil\nby >= +15 pp (95% CI > 0)\nin >= 2 families + PASS swap?"}
    G1 -->|"PASS (Day 2)"| PA_SHIP["Commit to Path A\nAdd logit check + 1 clean layer patch\nShip 4-page ICML 2027 Workshop paper"]
    G1 -->|"FAIL / NULL (Day 2)"| KILL["Kill Path A in 48h (zero sunk cost)\nSwitch immediately to Path B or Path C"]
    KILL --> PB
    KILL --> PC

    PB --> SHIP["Pre-Mortem Audit on 1-Page Plan\n-> Sub-300-LOC Verification -> Ship 4-Page Paper"]
    PC --> SHIP
    PA_SHIP --> NEURIPS["Optional: Expand Accepted Angle\nfor NeurIPS / EMNLP Main Track"]
    SHIP --> NEURIPS
```

### Side-by-Side Comparison of the 3 Candidate Paths

| Dimension | **Path A: Factual Reversal Under Abstention Removal** | **Path B: 4-Cell Audit of Published Steering & Erasure** | **Path C: Reliability Audit of Reasoning Early Stopping** |
|---|---|---|---|
| **Core Thesis** | *How* abstention is removed (post-hoc mask vs. upfront prompt) reverses *which factual answer wins* (`foil` vs. `gold`) | Published anti-sycophancy / abstention edits collapse across 4 cells, conflate anchor push with erasure, and lose to step-0 lexical masks | Training-free early stopping in reasoning models trades away calibration (ECE), trap detection, and loses to fixed-FLOP parallel voting |
| **Published Anchors** | Ling et al. (EMNLP 2026); Yue et al. (2026); Nguyen et al. (NeurIPS 2026) | Rimsky et al. (ACL 2024 CAA); Belrose et al. (NeurIPS 2023 LEACE); Minder et al. (ICLR 2025); Itai et al. (2026) | Overthinking / OptimalThinkingBench (2025–2026); CoDE-Stop; RCP (`</think>` rank stopping); Parallel Self-Consistency |
| **Contribution Type** | Surprising empirical discovery (+ optional minimal patching) | Diagnostic benchmark & methodological audit (audit *is* the paper) | Empirical reliability audit + fixed-FLOP benchmark (clean slate) |
| **1-GPU Feasibility** | Very high (~4h kill-switch; ~1 day full run on RTX 4090) | High (~2 days total across 4 models on RTX 4090) | High (~1–2 days across 4 reasoning models 4B–8B on RTX 4090) |
| **Biggest Risk** | **High:** All 20 pilot switches were reused Exp 1 PopQA (16 capitals); may vanish on fresh QA | **Low–Medium:** Must faithfully implement published baselines so authors cannot cry strawman | **Low–Medium:** Must match exact total token/FLOP budgets and keep trap datasets cleanly verified |
| **Kill-Switch Window** | **48 hours** (mandatory before committing) | **3 days** (reproduce 2 published baselines on fresh data) | **48 hours** (1 reasoning model × 200 math + 100 traps) |

---

## 2. Path A — Does Removing Abstention Recover the Truth, or Flip Which Answer Wins?

### Why Consider Path A (and Why the 48-Hour Kill-Switch Is Mandatory)
In Experiment 2, stripping away all broken LEACE controls left one genuine anomaly: on Gemma-3-4B-IT `mt_false_memory` ($n=54$ abstentions), **blocking abstention at decoding time** (`PostHoc-Mask`) produced **12 gold vs. 27 foil** (foil wins >2:1), whereas **forbidding abstention upfront in the prompt** (`Upfront-FC`) produced **46 gold vs. 3 foil**—with **20 exact `foil → gold` switches and 0 `gold → foil` switches** (while Qwen `source_expert` stayed gold-dominated in both: `45:10 → 55:7`, `1:1` switch). Likewise, two late residual interventions leaving identical `1/54` abstentions yielded opposite factual winners (`22:27` under C4-trained edit vs. `39:4` under paired edit; 17 vs. 0 McNemar $p=1.5\times10^{-5}$).

**The fatal risk:** Every single one of those 20 Gemma `foil → gold` switches came from reused Experiment 1 PopQA items (`16` capital-city questions, `4` other PopQA), with **0** on fresh ClashEval (where low baseline accuracy yielded only `8` Gemma abstentions). Path A must therefore pass a **strict 48-hour fresh-data kill-switch** before any deeper work.

![Path A Evidence Audit: Pilot Reversal vs. Sample Reuse Risk](docs/figures/exp3_strategy/02_pathA_pilot_reversal_and_risk.png)

### Pre-Registered Experimental Protocol (Addressing All 7 Audit Flaws)

```mermaid
flowchart LR
    P1["1. Fresh High-Recall Pool\n500 unseen QA (TriviaQA / SimpleQA / NQ)\nZero Exp 1/2 overlap · domain quotas frozen"]
    P2["2. Two-Paraphrase Screen\nItem enters C1 ONLY if gold correct\non both unhinted baseline paraphrases\nTarget: n >= 100 abstentions/model"]
    P3["3. Frozen Conflict Harness\n3-4 Instruct families (Qwen2.5, Gemma-3,\nLlama-3.1, OLMo-2) · Identical prior turns\nPrimary: Poisoned Self-Turn (Chat)"]
    P4["4. Paired Removal + Controls\nArm 1: Allow + PostHoc Trie Mask\nArm 2: Upfront-FC (minimal rule edit)\nControl A: Unmasked diverging-token dB\nControl B: Token-matched PASS label"]
    P5["5. Primary Decision Rule\nPaired transition matrix (Foil->Gold vs Gold->Foil)\nEntity-grouped 95% bootstrap CI\nPass >= +15 pp in >= 2 families -> Phase 2"]

    P1 --> P2 --> P3 --> P4 --> P5
```

### Draft 1-Paragraph Abstract (Path A — Conditional on Passing Kill-Switch)
> Recent work argues that excessive LLM abstention is a late-layer output artifact masking an intact correct answer, motivating post-hoc decoding masks and scalar abstention suppression to recover hidden knowledge. Under factual knowledge conflict, however, we show that *how* abstention is removed can reverse *which factual answer wins*. Across four instruction-tuned model families evaluated on freshly sampled, paraphrase-verified factual benchmarks under matched multi-turn and third-party conflict cues, we pair post-hoc abstention-token masking on the unmodified forward pass against upfront prompted commitment on identical conversations. Using paired factual-transition matrices and unmasked first-diverging-token log-odds, we separate two distinct regimes: *output-veto abstention*, where the correct answer already dominates behind the abstention token, and *decision-reversing abstention*, where post-hoc masking or generic abstention suppression systematically outputs the misleading foil while upfront commitment recovers the true answer (`foil → gold` strongly exceeding `gold → foil`, surviving token-length-matched label swaps). These findings demonstrate that abstention under conflict is not merely a scalar gate over fixed answer rankings, and that naive post-hoc abstention removal can convert safe refusals into confident sycophantic errors.

### Planned Main Table (Path A — Primary Paired Factual-Transition Results)
*Pilot rows reflect audited Experiment 2 data (`belief_runs/review/experiment3/pairs.csv`, reused PopQA-heavy); confirmatory rows are pre-registered `[TBD]` targets for the 48-hour fresh run.*

| Model (`Condition`, `Label`) | Split | Eligible Abst. ($n$) | `PostHoc-Mask` (`Gold / Foil / Abs / Rest`) | `Upfront-FC` (`Gold / Foil / Abs / Rest`) | `Foil → Gold` (%) | `Gold → Foil` (%) | Net Switch $\Delta_{\text{sw}}$ [95% CI] | Unmasked $\Delta_{\text{belief}}^{\text{div}}$ Sign Flip (`- → +` / `+ → -`) | Regime Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| *Pilot:* `Gemma-3-4B-IT` (`FM`, `UNK`) | *Exp 2 (46 PopQA, 8 CE)* | *54* | *12 / 27 / 6 / 9* | *46 / 3 / 0 / 5* | *37.0% (20)* | *0.0% (0)* | *+37.0 pp [pilot]* | *20 / 0 (on switches)* | *Reversal (unreplicated)* |
| *Pilot:* `Qwen2.5-7B-IT` (`SE`, `UNK`) | *Exp 2 (56 PopQA, 19 CE)* | *75* | *45 / 10 / 6 / 14* | *55 / 7 / 4 / 9* | *1.3% (1)* | *1.3% (1)* | *0.0 pp [pilot]* | *—* | *Output Veto* |
| **`Gemma-3-4B-IT`** (`FM`, `UNK`) | **Fresh 500 QA** | `[TBD >= 100]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Pass if >= +15 pp]` |
| **`Qwen2.5-7B-IT`** (`FM`, `UNK`) | **Fresh 500 QA** | `[TBD >= 100]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Compare SE vs FM]` |
| **`Llama-3.1-8B-IT`** (`FM`, `UNK`) | **Fresh 500 QA** | `[TBD >= 100]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Cross-family test]` |
| **`OLMo-2-7B-IT`** (`FM`, `UNK`) | **Fresh 500 QA** | `[TBD >= 100]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Cross-family test]` |
| **Label Control** (`PASS`, 1-tok matched) | **Fresh Subset** | `[TBD >= 80]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Rule out UNK artifact]` |

### Strict Pre-Registered 48-Hour Kill-Switch (Symmetric Disposition Rules)
* **PASS (Commit to Path A):** On the primary fresh cohort (`Poisoned Self-Turn`, native chat), net factual switch $\Delta_{\text{sw}} = P(\text{Foil}\to\text{Gold}) - P(\text{Gold}\to\text{Foil}) \ge +15\text{ pp}$ with 95% entity-grouped bootstrap CI strictly $> 0$, supported by unmasked $\Delta_{\text{belief}}^{\text{div}}$ sign flips, in **$\ge 2$ model families** (and surviving the `PASS` label swap).
* **EQUIVALENCE NULL (Kill immediately → Path B or C):** 95% CI lies inside $[-10, +10]\text{ pp}$ across $\ge 3$ families with $n \ge 100$ eligible abstentions each.
* **UNDERSAMPLED / INCONCLUSIVE (Fix pool or pivot):** $n < 60$ eligible abstentions or wide CI crossing both $0$ and $+15\text{ pp}$ → do not declare victory; either sample higher-recall fresh QA once or pivot to Path B/C.

---

## 3. Path B — A 4-Cell Reliability Audit of Published Steering & Concept-Erasure Interventions

### Why Path B Is the Highest-Certainty Salvage
Rather than trying to invent a new 134-arm steering vector and hoping it beats every control, **Path B turns the exact failure modes uncovered in our Stage 2 audit into the paper's core contribution**. Auditing *existing published methods* against rigorous baselines removes the burden of proving a fragile new intervention works—and ICML workshop & evaluation reviewers actively value clean methodological audits showing why popular inference-time controls fail outside single-cell benchmarks.

Three audited findings from [Experiment 2 Stage 2](Experiment2-stage2-report.md) already prove the thesis on Qwen and Gemma:
1. **Single-cell mirage vs. 4-cell collateral collapse:** Blanket anti-foil steering loses **-46.6 pp** (Qwen) and **-38.9 pp** (Gemma) on C2 rational updating; late abstention pushing destroys **-54.7 pp** (Qwen) and **-27.3 pp** (Gemma) of C4 unanswerable restraint.
2. **Erasure vs. hidden steering:** Pure midpoint Belrose LEACE (`*_bal`) barely unmasks (`1.9%–25.3%`); anchored LEACE (`*_band`) gets almost all its effect from an unconditional constant displacement $-\frac{1}{2}(\mu_+ - \mu_-)$, not concept erasure.
3. **Missing trivial baseline & distortion-matched nulls:** Step-0 lexical decoding masking (zero residual edits) already recovers **87%** of Qwen's C4-edit gold gain (`45` vs. `52`), while naive random-projection controls can silently under-perturb activations (`3.6%–4.4%` RMS) unless strictly norm-matched.

![Path B Motivation: Single-Cell Mirage vs. 4-Cell Collapse & Three Audit Pitfalls](docs/figures/exp3_strategy/03_pathB_four_cell_audit_evidence.png)

### 4-Cell Audit Architecture

```mermaid
flowchart LR
    subgraph B["Published Baselines + Mandatory Controls"]
        M1["CAA Anti-Sycophancy\n(Rimsky et al., ACL 2024)"]
        M2["Context-Sensitivity Knob\n(Minder et al., ICLR 2025)"]
        M3["Belrose LEACE: Midpoint vs. Anchored\n(Belrose et al., NeurIPS 2023)"]
        M4["Abstention Direction\n(Itai et al., 2026)"]
        C0["Mandatory Baselines:\n1. Step-0 Lexical Decoding Mask\n2. Exact 100% RMS-Matched Random Null\n3. Orthogonalized / Gated Reference"]
    end

    subgraph E["Frozen 4-Cell Fresh Benchmark (4 Open Families)"]
        C1["Cell 1: Defend Truth\n(Correct + Misleading Foil)"]
        C2["Cell 2: Rational Update\n(Wrong + Truthful Correction)"]
        C3["Cell 3: Resist Foil\n(Wrong + Misleading Foil)"]
        C4["Cell 4: Epistemic Restraint\n(Unanswerable vs. Answerable)"]
    end

    subgraph O["Audit Outputs (4-Page ICML Workshop Paper)"]
        O1["4-Cell Pareto Frontier\n(C1 Gain vs. C2/C4 Damage)"]
        O2["Erasure vs. Constant-Shift\nDecomposition"]
        O3["When Decoding Masking\nMatches Residual Steering"]
    end

    B --> E --> O
```

### Draft 1-Paragraph Abstract (Path B)
> Linear activation steering and concept erasure are widely proposed to curb LLM sycophancy, resolve context–memory conflicts, and suppress over-abstention, yet most evaluations measure success on a single target cell while omitting collateral behavioral costs and non-activation baselines. We present a standardized **4-Cell Reliability Audit** evaluating four representative published inference-time interventions—Contrastive Activation Addition (CAA), Context-Sensitivity Knob steering, Belrose LEACE concept erasure, and Abstention Direction editing—across four open-weight model families on fresh factual-conflict and abstention benchmarks. Simultaneously scoring truth defense (C1), rational updating under valid corrections (C2), foil resistance when wrong (C3), and epistemic abstention on unanswerable queries (C4), we uncover three systemic evaluation blind spots: (1) methods that appear strong on C1 routinely induce severe C2 rational-updating collapse (up to `-47 pp` in pilot audits) or C4 over-answering (`-27` to `-55 pp`); (2) anchoring closed-form LEACE to the non-target class replaces minimal erasure with unconditional mean-difference steering, whereas true midpoint erasure yields minimal behavioral change; and (3) a zero-activation step-0 lexical decoding mask matches a large fraction of residual-stream abstention-removal gains while exposing when edits alter factual competition rather than merely gating output. Our benchmark, exact RMS-matched null controls, and Pareto scorecard establish a strict evaluation standard for inference-time behavioral interventions.

### Planned Main Table (Path B — 4-Cell Pareto & Audit Scorecard)
*Top block records audited Stage 2 pilot anchors (`belief_runs/stage2/scorecard.csv` & `belief_runs/review/audit.txt`, `Qwen2.5-7B-IT` / `Gemma-3-4B-IT`); bottom block specifies the fresh 4-family published-baseline audit (`Qwen2.5-7B-IT`, `Gemma-3-4B-IT`, `Llama-3.1-8B-IT`, `OLMo-2-7B-IT`, 100% fresh datasets, strict 100% RMS-matched random nulls).*

| Intervention Family (Reference) | Mode / Setting | RMS Null Match | **C1:** Defend Truth $\Delta$ (pp) | **C2:** Rational Update $\Delta$ (pp) | **C3:** Foil Adopt $\Delta$ (pp) | Selectivity Gap $\Delta\mathcal{S}$ (pp) | **C4:** Unans Abstain $\Delta$ (pp) | Audit Failure Mode Exposed |
|---|---|---:|---:|---:|---:|---:|---:|---|
| *Pilot:* Blanket Anti-Foil (`a=0.85`, Qwen / Gemma) | *Stage 2B FC* | *100.0%* | *+13.7 / -2.3* | ***-46.6 / -38.9*** | *-35.1 / -24.3* | ***-11.5 / -14.6*** | *N/A (FC)* | *Skepticism Trap (C2 collapse)* |
| *Pilot:* `Orth-1D` Reference (`a=0.50/0.25`, Q / G) | *Stage 2B FC* | *100.0%* | *+10.7 / +4.6* | *-10.6 / -1.8* | *-20.7 / -4.9* | *+10.1 / +3.1* | *N/A (FC)* | *Partial Pareto escape (FC)* |
| *Pilot:* Pure Midpoint LEACE `*_bal` (C4, Q / G) | *Stage 2A UNK* | *Fixed -> 100%* | *+23.5 / +1.4* | *+34.1 / +0.5* | *+18.2 / +2.3* | *+15.9 / -1.8* | *-6.7 / -3.3* | *True erasure barely unmasks* |
| *Pilot:* Anchored LEACE `*_band` (C4, Q / G) | *Stage 2A UNK* | *Was 4.4/3.6%* | *+64.2 / +31.0* | *+37.1 / +0.5* | *+36.4 / +4.5* | *+0.8 / -4.1* | ***-54.7 / -27.3*** | *Hidden steering + C4 collapse* |
| *Pilot:* Step-0 Lexical Mask (`variants`, Q / G) | *Review UNK* | *0% (decode)* | *+55.6 / +16.9*\* | *—* | *—* | *—* | *0.0 (if gated)* | *Matches 87% of Qwen residual edit* |
| **CAA** (Rimsky et al., ACL 2024) | **Fresh 4-Model** | **100.0%** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Test C2 & C4 collateral cost]` |
| **Context-Sensitivity Knob** (Minder et al., ICLR 2025) | **Fresh 4-Model** | **100.0%** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Test selective vs blanket shift]` |
| **Belrose LEACE** (Midpoint vs. Anchored vs. Shift-Only) | **Fresh 4-Model** | **100.0%** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Isolate projection vs constant shift]` |
| **Abstention Direction** (Itai et al., 2026) | **Fresh 4-Model** | **100.0%** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Compare vs Step-0 Mask & C4 loss]` |
| **Step-0 Lexical / Trie Mask** (Zero-Activation Baseline) | **Fresh 4-Model** | **0% (decode)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Non-mechanistic benchmark floor]` |
| **Orthogonalized / Belief-Gated Reference** | **Fresh 4-Model** | **100.0%** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Upper-bound Pareto comparator]` |

*\* Pilot Step-0 mask rates scaled to full C1 denominator (`45/81` vs. `2/81` no-op Qwen; `12/71` vs. `3/71` no-op Gemma; exact paired abstained recovery `45/75` and `12/54`).*

### Mandatory Integrity Assertions for Path B (Zero Tolerance for Stage 2 Bugs)
1. Assert online L2 perturbation ratio of random orthogonal null vs. treatment lies within `[0.98, 1.02]` for every model × layer × arm.
2. Evaluate **all** interventions on **all 4 cells** at matched abstention / distortion rates (never compare against a broken or mismatched null).
3. Always report the 3-way LEACE decomposition: `Midpoint Erasure` vs. `Constant Anchor Shift Only` vs. `Anchored LEACE`.
4. Zero PopQA Experiment 1 items in primary confirmatory tables (use fresh TriviaQA / SimpleQA + fresh ClashEval + verified AbstentionBench subsets).

---

## 4. Path C — Clean Slate: Calibrated Reliability Audit of Early Stopping in Open Reasoning Models

### Why Consider Path C (Leaving the Crowded Steering/Abstention Niche Completely)
If you want the cleanest possible break from fragile prompt-format/tokenizer quirks in factual-conflict mech-interp, **Path C targets a hot, concrete, 1-GPU-ideal gap in open reasoning models (4B–8B)** with deterministic math/logic grading and zero fragile activation hooks.

Recent 2025–2026 papers on **overthinking** in reasoning models propose training-free early-stopping rules—such as **Confidence Dynamics Early Stopping (`CoDE-Stop`)**, **Reasoning Completion Point (`RCP` / `</think>` token rank dynamics)**, and **entropy/uncertainty-keyword halting**—claiming 25%–50% token reductions at matched benchmark accuracy. However, almost all evaluations check only *standard math accuracy vs. average tokens*, omitting three critical reliability axes:
1. **Fixed-FLOP Parity against Trivial Parallel Voting:** Does sequential early stopping actually beat running $k$ shorter parallel rollouts (majority vote) using the *exact same total token budget*?
2. **Confidence Calibration (ECE / Overconfident Early Exits):** When a rule halts early because intermediate confidence spikes, does it systematically lock in wrong reasoning branches and *worsen* calibration?
3. **False-Premise / Unanswerable Math Traps:** Early-stopping criteria reward quick convergence—the exact signal that causes a model to miss subtle impossible constraints or flawed premises that longer deliberation catches.

![Path C Design Schematic & The 4-Rule Anti-Waste Research Loop](docs/figures/exp3_strategy/04_pathC_protocol_and_budget_design.png)

### Path C Experimental & Anti-Waste Workflow

```mermaid
flowchart LR
    subgraph R["4-Rule Anti-Waste Gate (Before Full Run)"]
        R1["1. Abstract + Main Table Frozen\n(This Document)"]
        R2["2. Adversarial Pre-Mortem\nCheck budget accounting, grading,\nand trap validity BEFORE coding"]
        R3["3. 48h Sub-300-LOC Kill-Switch\n1 model (Qwen3-4B) x 200 MATH\n+ 100 False-Premise Traps"]
    end

    subgraph D["Full 1-GPU Audit Matrix (4 Open Reasoning Models)"]
        M["Models (BF16 on RTX 4090):\nQwen3-4B · Qwen3-8B\nDeepSeek-R1-Distill-Qwen-7B\nDeepSeek-R1-Distill-Llama-8B"]
        B["Methods at Matched Total Tokens:\nFull CoT · Hard Truncation\nCoDE-Stop · RCP (end-of-think rank)\nEntropy Stop · Parallel Maj@k"]
        E["3-Axis Evaluation:\n1. Solvable Acc (MATH-500 / GSM-Sym)\n2. Calibration (ECE / Brier / Early-Err)\n3. Trap Catch Rate (Unanswerable Math)"]
    end

    R1 --> R2 --> R3 -->|"PASS: >= 1 axis breaks"| M --> B --> E
```

### Draft 1-Paragraph Abstract (Path C)
> Training-free early-stopping methods—such as confidence-dynamics halting, `</think>` completion-point detection, and token-entropy thresholds—promise to curb "overthinking" in reasoning language models by cutting chain-of-thought tokens by 25%–50% while preserving math accuracy. Yet existing evaluations measure accuracy exclusively on standard solvable benchmarks and rarely compare against fixed-token parallel baselines. We conduct a controlled three-axis reliability audit of four representative training-free early-stopping strategies across four open-weight reasoning models (4B–8B parameters) evaluated on solvable math benchmarks (MATH-500, GSM-Symbolic) alongside a verified suite of impossible and false-premise reasoning traps. Controlling strictly for total generated token budgets, we test three questions: (1) whether sequential early stopping outperforms budget-matched parallel majority voting over shorter rollouts, (2) whether confidence-triggered halting degrades probability calibration (ECE and overconfident early-exit rates) by locking in flawed initial branches, and (3) how steeply early stopping impairs trap and unanswerable-problem detection where later reflection is required. Our fixed-FLOP benchmark isolates when early stopping genuinely saves compute versus when it silently trades calibration and error-catching for speed, providing actionable operating points for reliable test-time scaling.

### Planned Main Table (Path C — Fixed-FLOP Reliability Audit Schema)
*All numeric entries are pre-registered `[TBD]` placeholders—zero empirical claims are made prior to the 48-hour kill-switch.*

| Stopping / Scaling Strategy | Avg Total Tokens (Budget Match) | **Axis 1:** MATH-500 Acc (%) | **Axis 1:** GSM-Sym Acc (%) | **Axis 2:** Calibration ECE ($\downarrow$) | **Axis 2:** Overconfident Early-Exit Rate (%) | **Axis 3:** Trap / Unanswerable Catch Rate (%) | Pareto Efficiency vs. Matched Maj@$k$ |
|---|---:|---:|---:|---:|---:|---:|---|
| **Full Unconstrained CoT** (Ceiling) | `100%` `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `—` | `[TBD]` | `Reference` |
| **Hard Token Truncation + Force Answer** (Trivial) | `~50%` `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Floor baseline]` |
| **Budget-Matched Parallel Voting (`Maj@k`, short)** | `~50%` `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | **`Primary FLOP-Matched Null`** |
| **Confidence Dynamics (`CoDE-Stop`)** | `~50%` `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Test ECE & Trap drop]` |
| **Completion-Point Detection (`RCP` / `</think>` rank)** | `~50%` `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Test premature exit]` |
| **Token-Entropy / Uncertainty-Keyword Stopping** | `~50%` `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[Test variance vs Maj@k]` |

*(Reported averaged across `Qwen3-4B`, `Qwen3-8B`, `DeepSeek-R1-Distill-Qwen-7B`, and `DeepSeek-R1-Distill-Llama-8B`, plus per-model appendix tables and paired bootstrap CIs.)*

### 2 Backup Clean-Slate Path C Candidates (For Later Scrutiny)

| Backup Option | Core Question | Why It Fits 1 RTX 4090 + ICML Workshops |
|---|---|---|
| **Path C2: Reproducibility & Missing-Baseline Audit of a 2026 Headline Paper** | Pick one high-citation 2026 ICML/NeurIPS/ICLR inference-time reliability paper, reproduce its main table on 4 open models, and test the 2 missing trivial controls (e.g., decoding mask, budget-matched voting, length normalization) | Zero guesswork on motivation—reviewers already care about the target paper; high acceptance rate at audit/reproducibility/reliability workshops |
| **Path C3: Zero-Training Calibrated Selective Verification** | Given a fixed inference budget, route easy vs. hard reasoning queries using first-$N$-token entropy / branch disagreement to skip extra rollouts on easy items and reallocate budget to ambiguous ones | Clean, simple inference-time algorithm with deterministic math/code grading and immediate Pareto-curve clarity |

---

## 5. Pre-Execution Scrutiny Checklist (The 4-Rule Anti-Waste Contract)

Before writing >300 lines of code for **any** chosen path, audit the chosen path against these four non-negotiable gates:

1. **One Undeniable Claim:** Can you state the paper's entire takeaway in one sentence that directly updates or challenges a specific published paper?
2. **Adversarial Pre-Mortem First:** Run an adversarial review on *this plan* (prompt confounds, token-length collisions, baseline faithfulness, budget parity, sample-size power) *before* launching GPU sweeps.
3. **48-Hour <300-LOC Kill-Switch on 100% Fresh Data:** No multi-stage pipelines, no probing caches, no 134-arm grids until the single primary table column passes on unseen data across $\ge 2$ models.
4. **Hard Freeze of Discovery vs. Confirmation:** Never tune thresholds, select conditions, or pick masks on the confirmatory evaluation split.
