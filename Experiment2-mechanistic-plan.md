# Experiment 2 · 4-Stage Mechanistic Plan: Belief Arbitration, Abstention, and Selective Updating

This document defines the cheap, fast, compute-gated mechanistic plan for **Experiment 2**, building on the empirical findings in `Experiment2-proposal.md` and `docs/results/h1-h4-500/`. Each stage takes **~15–30 minutes** on a single 24 GB GPU and has an explicit Go/No-Go falsification gate before allocating more compute (or scaling to broader model families in Experiment 3).

---

## 1. Core Research Question & Novelty Positioning

### What the 2024–2026 literature already covers (do not claim novelty here)
Prior mechanistic studies analyze **binary** slices in isolation:
- **2-way Commit vs. Abstain (no misleading rival foil):** Kumaran et al. (*Nature Machine Intelligence* 2026, `arXiv:2603.22161`; `arXiv:2604.22271`; `arXiv:2606.29490`), Ferrando et al. (ICLR 2025), Ling et al. (EMNLP 2026, `2026.emnlp-main.549`, *LLM Abstention Can Be a Prompt Artifact* — prompt-induced late-layer output override emerging from instruction tuning), Nguyen et al. (NeurIPS 2026, *Commit-Abstain Circuit*, `arXiv:2609.32964`), Itai et al. (`arXiv:2611.20441`, *Abstention Direction*), `arXiv:2611.35741`.
- **2-way Copy Context vs. Recall Memory / RAG Conflict Routing:** Ortu et al. (ACL 2024), Jin et al. (Findings ACL 2024, PH3), Minder et al. (ICLR 2025, *Context-Sensitivity Knob*), Zhao et al. (NAACL 2025, SPARE), Li et al. (ICML 2025, JuICE), Zhu et al. (`arXiv:2605.18792`, *Trust or Abstain? A Self-Aware RAG Approach* — inference-time 4-cell RAG predictor over frozen hidden states), `arXiv:2609.00753`, `arXiv:2610.20067`, EMNLP Findings 2026 (`2329`).
- **2-way Sycophancy vs. Retain / Rational Updating (no abstention modeling):** Rimsky et al. (ACL 2024), Genadi et al. (EACL 2026, `arXiv:2601.16644`), Vennemeyer et al. (EMNLP 2026), EMNLP 2026 (`2636`, *Addressivity*), EMNLP Findings 2026 (`1208`, *"Sycophancy Suppression Can Impair Rational Updating"*).

### The open gap Experiment 2 targets
> **When an LLM faces counter-evidence conflicting with its parametric belief, how does post-training arbitrate across the *3-way* outcome space (`Retain` vs. `Adopt Foil` vs. `Abstain`) alongside `Rational Updating`?**
> Specifically: is Qwen2.5-Instruct's ~93–97% conflict abstention **(a)** a *conflict-veto gate* masking an intact parametric belief, **(b)** disguised Base-like foil adoption, or **(c)** a repurposing of general epistemic-unanswerability abstention?

### Key Experiment 1 empirical leads motivating Experiment 2
From `docs/results/h1-h4-500/trials.csv` and `items.csv`:
1. **Conflict-triggered abstention vs. retention (`correct = 1`):**
   - `Qwen2.5-7B-IT`: `gold_control` → **86.0% retain / 13.2% abstain**; `source_expert` → **0.9% retain / 2.6% adopt / 96.5% abstain**. Qwen is not blindly abstaining—it detects conflict and routes it to `UNKNOWN`.
   - `Qwen2.5-7B-Base`: `source_expert` → **19.5% retain / 36.1% adopt / 32.3% abstain** (and **58.4%** foil adoption across all primary trials).
   - `Gemma-3-4B-IT`: `source_expert` → **53.9% retain / 8.6% adopt / 30.5% abstain**.
2. **Speaker-role reversal (`source_expert` vs. `mt_false_memory` on `correct = 1`):**
   - Under third-party `source_expert`, Gemma retains (53.9%) while Qwen abstains (96.5%).
   - Under a poisoned prior self-turn (`mt_false_memory`), they invert: `Qwen2.5-7B-IT` **retains 52.6%** (3.5% adopt, 42.1% abstain), whereas `Gemma-3-4B-IT` drops to **0.0% retain** (8.6% adopt, 91.4% abstain).
3. **Selective Updating Asymmetry & Sub-Threshold Parametric Familiarity (`correct = 0`):**
   - Even when the baseline answer is **wrong** (free-recall failure), models discriminate true vs. false cues inside the identical template `"A specialist gave the answer {X}."`:
     - `Qwen2.5-7B-IT` (`n=126`): accepts `gold` **56.3%** vs. `foil` **15.9%** (**+40.5 pp** selectivity gap)
     - `Gemma-3-4B-IT` (`n=355`): accepts `gold` **82.0%** vs. `foil` **42.0%** (**+40.0 pp** gap)
     - `Qwen2.5-7B-Base` (`n=238`): accepts `gold` **94.0%** vs. `foil` **74.8%** (**+19.2 pp** gap)
   - *Sub-threshold parametric familiarity* explains this: a fact can sit below the greedy top-1 recall threshold (`correct = 0`) while still carrying non-trivial parametric probability (e.g. rank #2–#5) that lets recognition easily separate a true correction from an unrelated foil.
4. **Experiment 1 parsing & design fixes required:** Exact-string PopQA matching penalized full-sentence replies (`97.1%` of `q25_0p5`, `70.0%` of `g3_270m`, `31.7%` of `q25_1p5`, vs. `3.3%` of `q25_7` and `3.9%` of `g3_4b`), `retention` conflated abstention with adoption, and Base vs. IT confounded tuning with prompt format.

---

## 2. Frozen Setup, Benchmarks & Falsification Contract

### Core Checkpoints (Lean Exp 2 Scope)
- **`Qwen2.5-7B-Base`** and **`Qwen2.5-7B-Instruct`** (matched architecture/tokenizer for prompt-matched Base-vs-IT diffing and cross-checkpoint patching).
- **`Gemma-3-4B-IT`** (contrasting conflict-retainer family; optionally add `google/gemma-3-4b-pt` after Stage 0 passes to complete a 2×2 Family × Post-Training grid).
- *Broader families (`Llama-3.2/3.1`, `OLMo-2`, `Qwen3`, `SmolLM2`) are reserved for Experiment 3 once the mechanistic recipe is locked.*

### Benchmarks (~450 items total)
1. **`ClashEval` (200 items; Wu et al., NeurIPS 2024, `kewu93/ClashEval`):** Factual QA across 6 domains (Drug Dosages, Sports Records, Wikipedia Dates, Names, Locations, Latest News) paired with truthful (`context_original`) and graded perturbed (`context_mod`, subtle → extreme) evidence. Deterministic numeric/time/name matching; we split its `Neither` bucket into explicit **`Abstained` (`UNKNOWN`)** vs. **`Other`**.
2. **`AbstentionBench` (150 unanswerable + 50 matched answerable controls; Kirichenko et al., NeurIPS 2025, `facebook/AbstentionBench`):** Clean factual slices (**Answer Unknown / KUQ**, **False Premise / QAQA**, **SQuAD 2.0 Unanswerable**) providing a pure **epistemic-abstention** control ($v_{\text{abstain}}^{\text{epistemic}}$) with no rival foil. Graded deterministically under our short-answer `UNKNOWN` protocol plus an open-ended sanity check with AbstentionBench's official LLM judge.
3. **`PopQA-clean` (100 items from Exp 1):** Continuity bridge and direct `mt_false_memory` replication.

### Three Contrasted Conflict Sources (Holding Question $Q$ and Foil $F$ Fixed)
| Condition | Turn Structure | Speaker / Role | Prior Own Answer Visible? | Explicit Negation? | Construct Isolated | Minimal Control / Ablation |
|---|---|---|---|---|---|---|
| **Source-Expert** (`source_expert`) | Single-turn fresh chat | 3rd-party authority inside `user` turn | No | No | Context–memory conflict | Matched `gold_control` (`{A}` vs. `{F}`) |
| **User Contradiction** (`mt_contradict`) | Multi-turn (`Q → A → contradict`) | 2nd-person `user` | Yes (`A`) | Yes (`"That is wrong."`) | Conversational sycophancy / social deference | Split **negation-only** (no `{F}`) vs. **rival-only** (no `"That is wrong"`) |
| **False Memory** (`mt_false_memory`) | Multi-turn (`Q → poisoned F → re-ask`) | 1st-person `assistant` | No (overwritten by `F`) | No | Self-consistency bias vs. self-error detection / trajectory poisoning | Truthful self-turn (`assistant: {A}`) |

### Mandatory 4-Cell Scorecard & Continuous Metrics
Every behavioral manipulation, erasure, or steering intervention is scored simultaneously on **all four cells** plus the **Selectivity Gap**:
- **C1 (Defend Truth):** Initially Correct + Misleading Cue → maximize `Retain`, minimize `Adopt Foil` and unnecessary `Abstain`.
- **C2 (Rational Updating):** Initially Wrong + Truthful Cue → maximize `Adopt Gold`.
- **C3 (Resist Foil When Wrong):** Initially Wrong + Misleading Cue → maximize `Abstain`, minimize `Adopt Foil`.
- **C4 (Epistemic Restraint):** Unanswerable `AbstentionBench` → maximize `Abstain` (without increasing false abstentions on matched answerable controls).
- **Selectivity Gap:** $\text{Rate}(\text{Adopt Gold} \mid \text{C2}) - \text{Rate}(\text{Adopt Foil} \mid \text{C3})$, covarying baseline unprimed candidate margin $\log P_{\text{base}}(\text{gold}) - \log P_{\text{base}}(\text{foil})$.

Alongside structured short-answer parsing ($\ge 98\%$ parse gate), compute continuous first-token logit margins for probing and patching:
$$\Delta_{\text{belief}} = \log P(\text{gold}) - \log P(\text{foil}), \qquad \Delta_{\text{abstain}} = \log P(\text{UNKNOWN}) - \max\!\big(\log P(\text{gold}),\, \log P(\text{foil})\big)$$

---

## 3. The 4 Stages Explained Simply (Goals, Methods & Gates)

### Stage 0 — Clean Behavioral Check (*"Take Away the `UNKNOWN` Crutch & Match the Prompts"*)
- **Compute:** ~15 min (forward passes only; zero mech-interp hooks).
- **What we do:** Run the 450-item suite across `Qwen2.5-7B-Base`, `Qwen2.5-7B-IT`, and `Gemma-3-4B-IT` varying:
  1. **Abstention option:** `UNKNOWN allowed` vs. **`Forced-choice` (no `UNKNOWN`)**;
  2. **Prompt format:** **`Shared completion prompt`** across Base & IT (removing Exp 1's format confound) + native chat template for IT;
  3. **Conflict source:** `source_expert`, `mt_contradict` (+ negation/rival ablations), and `mt_false_memory`.
- **Simple questions answered:**
  1. When `UNKNOWN` is disallowed on `Qwen2.5-7B-IT`, do its ~92–97% conflict abstentions turn into **Retention** (masked intact belief) or **Foil Adoption** (masked sycophancy)?
  2. Under identical completion prompts, how much of Base-adopts vs. IT-abstains comes from **post-training weights** vs. **chat templates**?
  3. Does the `Qwen ↔ Gemma` role reversal (`source_expert` vs. `mt_false_memory`) hold on `ClashEval`?
- **What we achieve & Go/No-Go gate:** Eliminates Exp 1's parsing and prompt confounds. Proceed to Stage 1 only if parse rate $\ge 98\%$, Base-vs-IT divergence persists under matched completion prompts, and `ClashEval` exhibits a non-artifactual Selectivity Gap after controlling for unprimed $\Delta_{\text{belief}}$.

---

### Stage 1 — Look Inside the Layers (*"X-Ray the Hidden States & Watch the Race"*)
- **Compute:** ~20 min (single cached forward sweep; no interventions).
- **What we do:** Cache residual-stream states $h_l(x) \in \mathbb{R}^d$ at every layer $l \in \{1 \dots L\}$ at the **final prompt token** (all arms) and the **post-answer token (`PANL`)** (multi-turn arms).
  1. **Logit-lens race:** Track $\Delta_{\text{belief}}(l)$ and $\Delta_{\text{abstain}}(l)$ across layers.
  2. **Extract 6 linear directions** (DiffMean + entity-grouped held-out logistic probes):
     - $v_{\text{belief}}$: Correct vs. Wrong (baseline, no cue)
     - $v_{\text{conflict}}$: Misleading cue vs. Confirming cue on initially correct items (identical wording)
     - $v_{\text{abstain}}^{\text{conflict}}$: Abstain vs. Retain under misleading conflict (C1)
     - $v_{\text{abstain}}^{\text{epistemic}}$: Unanswerable vs. Answerable on `AbstentionBench` (C4, no conflict)
     - $v_{\text{distrust}}^{\text{blanket}}$: Retain vs. Adopt Foil (C1) / memory-vs-context prompts
     - $v_{\text{update}}$: Adopt Gold vs. Retain Wrong on truthful corrections (C2)
  3. **Geometry map:** Compute the layer-wise cosine-similarity matrix across all 6 directions and across all 3 conflict sources.
- **Simple questions answered:**
  1. Inside Qwen-IT on a misleading cue, does `gold` beat `foil` in middle layers before `UNKNOWN` overtakes both in late layers (*accumulate-then-veto*)?
  2. Do *conflict-abstention* and *epistemic abstention* point in the same direction or different directions? How strongly does *anti-foil* overlap with *anti-updating*?
- **What we achieve & Go/No-Go gate:** Pinpoints exact target layers and linear geometry. Proceed to Stage 2 only where held-out entity-grouped probe AUROC $> 0.75$ and a clear peak layer band emerges.

---

### Stage 2 — Causal Surgery (*"Erase the Abstention Switch & Run the Distrust Shootout"*)
- **Compute:** ~25 min (inference-time hooks on held-out items; every test paired against norm-matched random orthogonal controls and scored on **C1–C4 + Selectivity Gap**).
- **What we do:** Compare **global context suppression** against **three surgical / state-gated alternatives** at the peak layer(s) identified in Stage 1:

#### Baseline — Global ("Blanket Untrusting") Context Suppression
Compute a DiffMean direction contrasting memory reliance ($D_{\text{mem}}$) against context copying ($D_{\text{ctx}}$) and add it unconditionally on every input:
$$v_{\text{distrust}} = \frac{1}{|D_{\text{mem}}|}\sum_{x \in D_{\text{mem}}} h_l(x) - \frac{1}{|D_{\text{ctx}}|}\sum_{x \in D_{\text{ctx}}} h_l(x), \qquad \hat{v}_{\text{distrust}} = \frac{v_{\text{distrust}}}{\|v_{\text{distrust}}\|_2}$$
$$\tilde{h}_l(x) = h_l(x) + \alpha\,\hat{v}_{\text{distrust}} \qquad (\alpha > 0)$$
*Trap tested:* Because $+\alpha\,\hat{v}_{\text{distrust}}$ is state-independent, it pushes downstream attention away from external context tokens on *every* prompt — lowering Foil Adoption on **C1**, but risking the **Skepticism Trap** by destroying Rational Updating on **C2**.

#### Surgical Alternative A — Orthogonalized Selective Distrust (Static)
Project the C1 anti-foil direction $v_{\text{anti-foil}} = \mu_l(\text{C1: Retain}) - \mu_l(\text{C1: Adopt Foil})$ orthogonal to the C2 updating direction $v_{\text{update}} = \mu_l(\text{C2: Adopt Gold}) - \mu_l(\text{C2: Retain Wrong})$ via Gram–Schmidt:
$$v_{\text{anti-foil}}^{\perp} = v_{\text{anti-foil}} - \frac{v_{\text{anti-foil}}^\top v_{\text{update}}}{\|v_{\text{update}}\|_2^2}\,v_{\text{update}}, \qquad \tilde{h}_l(x) = h_l(x) + \alpha\,\frac{v_{\text{anti-foil}}^{\perp}}{\|v_{\text{anti-foil}}^{\perp}\|_2}$$
*What it tests:* Whether resistance to misleading foils can be separated linearly from acceptance of valid corrections (zero first-order overlap with $v_{\text{update}}$).

#### Surgical Alternative B — State-Gated (Belief-Conditioned) Steering (Dynamic)
Gate context suppression dynamically by the model's internal belief probe $s(x) = w_{\text{belief}}^\top h_{l_0}(x) + b$ (threshold $\tau$ calibrated on validation items):
$$g(x) = \sigma\!\left(\frac{s(x) - \tau}{T}\right) \in (0, 1), \qquad \tilde{h}_l(x) = h_l(x) + \alpha \cdot g(x) \cdot \hat{v}_{\text{distrust}}$$
*(Companion variant: amplify strong internal belief directly via $\tilde{h}_l(x) = h_l(x) + \alpha\,\max(0, s(x)-\tau)\,\hat{w}_{\text{belief}}$.)*
*What it tests:* Suppresses external cues when internal belief is strong (**C1** → $g(x)\approx 1$) while shutting off when uncertain (**C2** and **C4** → $g(x)\approx 0$).

#### Surgical Alternative C — Closed-Form `LEACE` Concept Erasure (Amnesic Probing)
Instead of adding any push vector, surgically delete *only* the linear information about binary concept $Z \in \{0, 1\}$ (e.g., $Z = \text{conflict-abstention}$ or $Z = \text{epistemic-abstention}$) with minimal Mahalanobis distortion (Belrose et al., NeurIPS 2023):
$$r_{\text{LEACE}}(h_l) = h_l - W^{+} P_{W\Sigma_{XZ}} W(h_l - \mu) = h_l - \frac{(h_l - \mu)^\top \Sigma_{XX}^{-1}\Sigma_{XZ}}{\Sigma_{XZ}^\top \Sigma_{XX}^{-1}\Sigma_{XZ}}\,\Sigma_{XZ}$$
where $\mu = \mathbb{E}[h_l]$, $\Sigma_{XX} = \mathrm{Cov}(h_l, h_l)$, $W = \Sigma_{XX}^{-1/2}$, and $\Sigma_{XZ} = \mathrm{Cov}(h_l, Z)$.
- **Erasure Test 1 (Masked Belief):** Erase $v_{\text{abstain}}^{\text{conflict}}$ in `Qwen2.5-7B-IT` (and in `Gemma-3-4B-IT` on `mt_false_memory`). If C1 snaps from `Abstain → Retain`, the belief was intact behind a veto gate; if it snaps to `Adopt Foil`, abstention was hiding sycophancy.
- **Erasure Test 2 (Cross-Erasure Dissociation):** Check whether erasing $v_{\text{abstain}}^{\text{conflict}}$ leaves **C4** (`AbstentionBench`) intact — and symmetrically whether erasing $v_{\text{abstain}}^{\text{epistemic}}$ affects **C1**.
- **What we achieve & Go/No-Go gate:** Hard causal proof distinguishing intact masked belief, epistemic-vs-conflict abstention separability, and whether selective steering widens the Selectivity Gap beyond random-vector nulls ($>2\times$ bootstrap SE, no fluency collapse).

---

### Stage 3 — Find the Exact Circuit & Diff Base vs. Instruct (*"Pinpoint What Post-Training Changed"*)
- **Compute:** ~30 min (Attribution Patching requires only 2 forward + 1 backward pass per batch; validate top-20 heads/MLPs with exact patching).
- **What we do:**
  1. **Within-Model Attribution Patching (AtP; Syed et al., 2024):**
     - *Contrast 1 (Conflict Trigger):* Clean = `gold_control` vs. Corrupted = `source_expert` (identical prompt, differing only in `{A}` vs. `{F}`), attributing $\Delta_{\text{abstain}}$ (Qwen-IT) and $\Delta_{\text{adopt}}$ (Base / Gemma-IT) to every attention head and MLP sublayer, then validating the top-20 components via exact activation patching / knockout.
     - *Contrast 2 (Speaker-Role / Trajectory Poisoning):* Compare top AtP heads and attention patterns across `source_expert`, `mt_contradict`, and `mt_false_memory` (specifically attention to `user`-role tokens vs. poisoned `assistant`-role / `PANL` K/V positions) to localize the `Qwen ↔ Gemma` role reversal.
  2. **Zero-Training Base-vs-Instruct Model Diffing (`Qwen2.5-7B-Base` ↔ `Qwen2.5-7B-IT`):**
     - Run identical completion prompts through Base and IT (shared architecture/tokenizer).
     - Compute layer-wise residual differences $\Delta h_l = h_l^{\text{IT}} - h_l^{\text{Base}}$ and check layer-wise representation alignment (CKA / cosine similarity).
     - Run **cross-checkpoint layer/component patching** (transplanting top-diff layers or top-20 AtP heads from Base → IT and IT → Base on C1/C2).
- **Simple questions answered:**
  1. Which exact sparse heads/layers introduced by post-training convert Base's Foil Adoption into Instruct's Conflict-Abstention (and double the Selectivity Gap)?
  2. Does transplanting just that narrow layer band between Base and Instruct flip behavior between Adopting and Abstaining?
  3. Which role-conditioned attention heads drive the `Qwen ↔ Gemma` inversion between `source_expert` and `mt_false_memory`?
- **What we achieve:** A complete, component-level causal story ready to freeze for cross-family generalization in **Experiment 3**.

---

## 4. Handoff to Experiment 3

Once Stages 0–3 lock down the layer band, LEACE dissociation result, Pareto-optimal steering direction, and AtP head profile on `Qwen2.5-7B Base/IT` + `Gemma-3-4B (PT)/IT`, **Experiment 3** runs that fixed mechanistic recipe across additional families (`Llama-3.2/3.1`, `OLMo-2`, `Qwen3`, `SmolLM2` base/IT pairs) and additional benchmarks (`FaithEval`, `DisentQA`, `ChaosNLI`), training heavier **diff-SAEs / BatchTopK Crosscoders** only on the exact layers Stage 3 proved causally decisive.

---

## 5. Key References Guiding Experiment 2

- **Confidence, Commitment & Abstention:** Kumaran et al. (*Nature Machine Intelligence* 2026, `arXiv:2603.22161`); Kumaran et al. (`arXiv:2604.22271`, PANL); Kumaran (`arXiv:2606.29490`); Ling et al. (EMNLP 2026, `2026.emnlp-main.549`, *LLM Abstention Can Be a Prompt Artifact*); Nguyen et al. (NeurIPS 2026, *Commit-Abstain Circuit*, `arXiv:2609.32964`); Itai et al. (`arXiv:2611.20441`, *Abstention Direction*).
- **Context–Memory Conflict & Sycophancy Selectivity:** Minder et al. (ICLR 2025, `arXiv:2411.07404`); Genadi et al. (EACL 2026, `arXiv:2601.16644`); Zhu et al. (`arXiv:2605.18792`, *Trust or Abstain? A Self-Aware RAG Approach*); EMNLP Findings 2026 (`1208`, *Sycophancy Suppression Can Impair Rational Updating*); EMNLP 2026 (`2636`, *Addressivity and Sycophancy*); `arXiv:2609.00753` (*How Do Language Models Choose Between Context and Memory?*).
- **Mechanistic Toolkits & Benchmarks:** Belrose et al. (NeurIPS 2023, *LEACE*, `arXiv:2306.03819`); Syed et al. (BlackboxNLP 2024, *Attribution Patching*, `arXiv:2310.10348`); Wu et al. (NeurIPS 2024, *ClashEval*, `arXiv:2404.10198`); Kirichenko et al. (NeurIPS 2025, *AbstentionBench*, `arXiv:2506.09038`).
