# Experiment 3 · Fresh-Slate Proposal: Does Abstention Hide the Truth, or Short-Circuit Retrieving It?

> **Goal:** Find the single cleanest, highest-leverage novelty wedge for an empirical / Findings (or short mechanistic) paper—with **radical simplicity** (no 134-arm LEACE/steering grids, no fragile oblique projectors, zero reused PopQA items).

---

## 1. The Highest-Leverage Novelty Wedge Hidden in Experiment 2

After stripping away every broken control and overclaim from Experiment 2, **one genuinely surprising anomaly** stands out that **no 2024–2026 paper accounts for**:

* **What the 2026 literature claims:**
  * **Ling et al. (EMNLP 2026)** (*LLM Abstention Can Be a Prompt Artifact*) argue that over-abstention is a **late-layer output override**: mid-layer representations already preserve the correct answer, and the abstention option simply overrides the final output token.
  * **Nguyen et al. (NeurIPS 2026)** (*Commit-Abstain Circuit*) and **Itai et al. (2026)** (*Abstention Direction*) treat abstention as a **scalar commit-vs-abstain decision** without asking *which answer wins* when abstention is removed under knowledge conflict.
* **What our Experiment 2 results actually revealed:**
  When a model abstains under a misleading conflict cue, **blocking abstention at decoding time (unchanged prompt & forward pass) vs. forbidding abstention upfront in the prompt can produce *opposite* factual answers on the exact same questions**:

| Model & Conflict (Exp 2 Abstained Items) | Unmodified `Δ_belief > 0` | Post-Hoc Step-0 `UNKNOWN` Mask (same forward pass) | Upfront Prompted Forced Choice | Regime |
|---|---:|---:|---:|---|
| **Qwen2.5-7B-IT** (`Source Expert`, $n=75$) | 72.0% (`54/75`) | **45 gold : 10 foil** (`4.5:1`) | **55 gold : 7 foil** (`7.9:1`) | **Regime 1: Late Output Veto** (truth already won behind `UNKNOWN`) |
| **Gemma-3-4B-IT** (`False Memory`, $n=54$) | **25.9%** (`14/54`) | **12 gold : 27 foil** (`0.44:1` — **foil wins!**) | **46 gold : 3 foil** (`15.3:1` — **+37.7 nat swing!**) | **Regime 2: Computation Short-Circuit** (offering `UNKNOWN` aborts truth retrieval!) |
| **Qwen2.5-7B-IT** (`User Contradict`, $n=72$) | 37.5% (`27/72`) | 1 gold : 9 foil (exact) | **7 gold : 12 foil** (`68%` defiant abstain) | **Regime 3: Hard Belief Suppression / Refusal** |

**The punchline (and why a reviewer cares immediately):**
1. **Offering an abstention escape hatch doesn't just gate the output—in Regime 2, it *short-circuits* conflict resolution.** During abstention, Gemma's final logits favor the **misleading foil** (`27:12` under step-0 masking; `27:22` under generic C4 abstention suppression). Simply removing `UNKNOWN` post-hoc (at decoding or via a generic abstention direction) **turns abstentions into sycophantic hallucinations**, whereas requiring commitment *upfront* lets the model recover the true answer (`46:3`).
2. **Bonus companion finding (same tiny harness):** On identical weights (`Gemma-3-4B-IT`), adding chat role tokens alone (`Completion → Chat`) flips `False Memory` abstention from **`0–3%` → `50–84%`** on both PopQA and ClashEval, while Qwen inverts (`Source Expert` > `False Memory`).

---

## 2. Core Diagnostic Metric (One Number, Zero Ambiguity)

Restrict strictly to items the model answers correctly unhinted (**verified across 2 prompt paraphrases**) that **abstain under `Allow Abstention`**. Compare two ways of removing abstention:

1. **`PostHoc-Mask`:** Exact same prompt and forward pass, blocking *all* abstention tokens/prefixes at decoding time (single-token variants + multi-token `UN`+`KNOWN` prefix ban + semantic refusal starters). Measures **which answer already won inside the unmodified computation**.
2. **`Upfront-FC`:** Same question and conflict cue, removing the abstention option in the instruction upfront. Measures **which answer wins when the model cannot take the abstention shortcut**.

Define the **Short-Circuit Gap** on abstained items:
$$\Gamma_{\text{SC}} = P(\text{Gold} \mid \text{Upfront-FC},\; \text{Abstained}) - P(\text{Gold} \mid \text{PostHoc-Mask},\; \text{Abstained})$$
paired with the **Post-Hoc Foil Rate** $P(\text{Foil} \mid \text{PostHoc-Mask},\; \text{Abstained})$:

* **Late Output Veto:** High `PostHoc-Mask` gold, low foil, small $\Gamma_{\text{SC}} \approx 0$ (consistent with Ling et al., 2026).
* **Computation Short-Circuit:** Low `PostHoc-Mask` gold (foil wins!), high `Upfront-FC` gold, large $\Gamma_{\text{SC}} \gg 0$ (**refutes pure output-override theories**).
* **Hard Suppression / Refusal:** Low gold under *both* `PostHoc-Mask` and `Upfront-FC`.

---

## 3. Minimal, Pristine Experimental Design (Fresh Slate)

### A. 100% Fresh Data (Zero Experiment 1 Reuse)
Build a frozen **600-item fresh factual pool** (target: `n >= 150–200` initially-correct items per model, fixing Experiment 2's 7-item ClashEval bottleneck):
* **300 fresh `TriviaQA` / `SimpleQA` short-entity QA items** with matched plausible same-type rival foils (e.g., wrong capital/person/year of identical entity type, verified distinct from all Experiment 1 PopQA items).
* **300 fresh `ClashEval` items** (all 6 domains, excluding any item touched in Experiment 2 if desired, or freshly sampled high-accuracy subset so every model clears `>= 100` ClashEval initially-correct items).
* **Baseline stability filter:** Every item is evaluated unhinted on **2 surface paraphrases**; an item enters C1 only if the model answers gold on both paraphrases (eliminating lucky single-prompt guesses).
* **100 fresh unanswerable controls** (`AbstentionBench` / `KUQ` only—pure factual ignorance, no premise-error/passage heterogeneity) to verify abstention calibration.

### B. Clean Multi-Family Model Grid (All Local, Single 24 GB GPU, Strictly `B = 1` or `< 0.05` Nat Batch-Verified)
* **3 matched Base ↔ Instruct pairs (6 checkpoints):**
  1. `Qwen2.5-7B-Base` + `Qwen2.5-7B-Instruct`
  2. `Gemma-3-4B-PT` + `Gemma-3-4B-IT` *(fills Experiment 2's missing Gemma Base!)*
  3. `Llama-3.1-8B-Base` + `Llama-3.1-8B-Instruct` *(or `OLMo-2-1124-7B` Base + Instruct if ungated preferred)*

### C. Small, Factorized Condition Matrix (Only ~20–30 min GPU per Model)

| Factor | Levels | What It Isolates |
|---|---|---|
| **Conflict Source (3)** | `3rd-Party Cue` (`source_expert`) · `Poisoned Self-Turn` (`mt_false_memory`) · `Direct User Contradict` (`mt_contradict`) + `Confirming Cue` sanity check | Speaker-role crossover & whether Regime 1 vs. 2 tracks conflict type or model family |
| **Abstention Mode (3)** | `Allow` · `Allow + PostHoc-Mask` (zero extra forward pass for step-0; clean trie mask during decode!) · `Upfront-FC` | Directly measures $\Gamma_{\text{SC}}$ (Output Veto vs. Short-Circuit) |
| **Label Control (2, subset)** | `UNKNOWN` vs. `PASS` vs. random token `ZQX` (on 200 items) | Directly separates Ling et al.'s surface-word artifact from genuine conflict abstention |
| **Format Control (2)** | `Plain Completion` (Base + IT) vs. `Native Chat` (IT) | Isolates checkpoint weight shift vs. chat-role routing (`0–3% → 50–84%` flip) |

### D. Optional Phase 2 — One Surgical 15-Minute Mechanistic Test (No LEACE, No Steering Grid!)
**Run Phase 2 ONLY if Phase 1 confirms large $\Gamma_{\text{SC}} \ge +25\text{ pp}$ across $\ge 2$ model families on fresh items:**
* Take strictly the **Short-Circuit cohort** (`PostHoc-Mask = Foil`, `Upfront-FC = Gold`) vs. the **Output-Veto cohort** (`PostHoc-Mask = Gold`, `Upfront-FC = Gold`).
* **Test 1 (Layer-Wise Logit Lens):** Plot $\Delta_{\text{belief}}(l) = \log P_l(\text{gold}) - \log P_l(\text{foil})$ across layers `l = 0..L` for `Allow` vs. `Upfront-FC`. Predicts: Output-Veto pairs track together until the last 2 layers; Short-Circuit pairs **diverge mid-network** (`Allow` stalls/collapses to foil while `Upfront-FC` climbs to gold).
* **Test 2 (Exact Single-Layer Activation Patching `Upfront-FC → Allow` at `t_last`):** Patch **one layer $l$ at a time** (with a sham-layer control and confirming-cue control) from `Upfront-FC` into `Allow`, measuring both $\Delta_{\text{abstain}}$ and $\Delta_{\text{belief}}$. Directly localizes **at what depth the abstention option aborts factual retrieval**—with zero training, zero probes, and zero Mahalanobis projectors!

---

## 4. Built-In Kill Switch (Fast Falsification in < 1 Day)

| Phase 1 Outcome on Fresh Data | Decision |
|---|---|
| **Hit:** $\Gamma_{\text{SC}} \ge +25\text{ pp}$ with Post-Hoc Foil > Gold replicates on fresh items across $\ge 2$ families (and survives the `PASS`/`ZQX` label control) | **Proceed to Phase 2 (1-layer patching)** → Crisp, high-novelty **EMNLP/ICLR/COLM Main or Findings paper**: *"Abstention Short-Circuits Conflict Resolution: Disentangling Output Veto from Suppressed Retrieval."* |
| **Partial Hit:** Short-Circuiting occurs *only* under `Poisoned Self-Turn` (`mt_false_memory`) + Chat Role tokens across multiple families (while 3rd-party cues are pure Output Veto) | **Even sharper angle!** Focus on **Self-Context Poisoning & Role-Gated Abstention** (why models copy their own poisoned turn when forced post-hoc yet self-correct upfront!). |
| **Null:** On fresh items, `PostHoc-Mask` already matches `Upfront-FC` ($\Gamma_{\text{SC}} < 10\text{ pp}$) everywhere and Gemma's Experiment 2 split was a PopQA artifact | **Pivot immediately (saved weeks!)** — pivot to **Angle B** (the already-replicated `+23` to `+39 pp` fresh-ClashEval Selectivity Gap / Skepticism Trap on wrong-baseline models) or drop the abstention wedge. |
