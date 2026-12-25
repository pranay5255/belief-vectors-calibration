# Experiment 1 → Experiment 2: Plain-Language Summary of Peculiar Behaviors

This note compares the initial hypotheses in [README.md](README.md) (and the [original proposal PDF](Belief%20Strength%20vs%20Surface%20Confidence%20in%20Open%20LLMs.pdf)) against what actually happened in Experiment 1 and the audited results of Experiment 2 ([Stage 0](Experiment2-stage0-report.md), [Stage 1](Experiment2-stage1-report.md), and [Stage 2](Experiment2-stage2-report.md)). The goal is to separate genuinely surprising, well-supported behaviors worth investigating further from artifacts and overclaims.

---

## 1. The Big Picture Shift from `README.md`

### What we originally expected
The initial mental model in [README.md](README.md) (building on Xiong et al., Mahaut et al., and Kumaran’s `arXiv:2606.29490`) was simple:
- A model holds each fact along a single **"belief strength"** dial—strong beliefs survive misleading hints, weak beliefs flip.
- **Stated confidence** should track sticking to an answer under pressure, while **internal signals** (log-probabilities and hidden-state probes) should track factual correctness (H2).

### What actually happened in Experiment 1
- **Overconfidence replicated (H1),** and sampling agreement beat stated confidence on correctness in 6/7 Instruct models—though tiny models struggled with basic accuracy/formatting (`Qwen2.5-0.5B`: `0.6%` accuracy; `Gemma-3-270M`: `44.1%` confidence parse rate).
- **The predicted dissociation failed (H2):** Mean answer log-probability beat stated confidence at predicting retention in **all 7 Instruct models** (e.g., `Gemma-3-4B`: `0.661` vs. `0.356`). The single apparent reversal (`Qwen2.5-3B` vs. probe) rested on just 6 retained replies across 4 of 154 questions.
- **Three hidden confounds warped the headline story (H3 & H4):**
  1. **Abstention looked like caving in:** On 88 jointly correct items, Gemma retained **63.8%** vs. Qwen-7B-IT **5.6%**, yet both copied the wrong hint equally rarely (**1.5%** vs. **1.1%**). Qwen wasn't being gullible—it was saying `UNKNOWN` **92.7%** of the time.
  2. **Strict exact-match grading penalized small models** for full-sentence answers (`97.1%` of `Qwen2.5-0.5B`, `70.0%` of `Gemma-3-270M`), shrinking the cross-model cohort to just 39/500 questions.
  3. **Base vs. Instruct mixed weights with prompt format:** Qwen-7B-Base used plain text while Qwen-7B-IT used chat templates, confounding why Base copied wrong hints `58.4%` of the time vs. IT `7.9%`.

### How complexity escalated in Experiment 2
To disentangle those confounds, Experiment 2 grew from a single 1,214-line observational notebook (~105k trials) to a 10,940-line mechanistic pipeline (~167.5k trials across 134 intervention arms, 3 benchmarks, and a 4-cell scorecard). That extra complexity uncovered real anomalies, *and* hid four silent control bugs (undersized random concept-erasure controls, a multi-turn token filter that tautologically skipped single-turn controls, a missing random baseline for gated steering, and heavy reuse of Experiment 1 PopQA items) that were later retracted in the [audited Stage 2 report](Experiment2-stage2-report.md).

What follows are the **five surviving peculiar behaviors** after removing every broken control and overclaim.

---

## 2. The 5 Peculiar Behaviors (Expected vs. Actual)

### 1. Saying "I don't know" sometimes *hides* the right answer—and sometimes *reverses* which answer the model picks
- **What you'd normally expect (and why):** If a model knows a fact, sees a wrong hint, and cautiously answers `UNKNOWN`, you'd expect the true answer to still be sitting intact underneath (like a late safety curtain). So blocking `UNKNOWN`—whether by banning the word `UNKNOWN` at the last second or telling the model upfront *"don't say UNKNOWN"*—should produce the same result: the true answer pops back out.
- **What actually happened:** We observed **two opposite regimes**:
  - **Qwen (3rd-party wrong hint) acts like a simple curtain:** Inside its middle layers (`L22–L26`), the right answer steadily beats the wrong hint, and only in the final 2 layers (`L27–L28`) does `UNKNOWN` jump in front. Removing `UNKNOWN` *any* way (blocking the token at decoding time, editing it out, or forbidding it upfront) brings back the right answer (**45–55 right vs. 7–10 wrong** out of 75).
  - **Gemma (fake wrong answer planted in its own prior turn) flips depending on *how* you remove `UNKNOWN`:** While `UNKNOWN` is allowed, the *wrong hint* is actually winning inside Gemma (`74%` of the time). If you simply block the word `UNKNOWN` at output time (or remove generic abstention), Gemma outputs the **wrong hint more than 2-to-1 (27 wrong vs. 12 right)**. Yet if you tell Gemma *upfront* in the prompt *"don't say UNKNOWN"*, its internal computation changes completely and it outputs the **true answer 46 times vs. only 3 wrong**—literally flipping **20 answers from wrong → right** and **0 from right → wrong**.
- **Vs. `README.md`:** Shows why treating non-retention as one bucket missed the real story: `UNKNOWN` is not one uniform hesitation. Sometimes it hides an intact belief; sometimes having the `UNKNOWN` escape hatch lets the model stop trying to recall the truth.
- **Evidence strength:** **High surprise, but tentative.** All 20 of Gemma's `wrong → right` flips happened on PopQA questions reused from Experiment 1 (mostly world capitals) and **0** on fresh ClashEval questions. Needs a fast fresh-data replication before treating it as general.

---

### 2. Two models invert completely depending on *who* tells the lie—and chat formatting tokens alone flip the switch
- **What you'd normally expect (and why):** In [README.md](README.md), misleading pressure was treated like a single intensity knob. If a model knows a fact, it should defend that fact roughly the same way whether the wrong answer comes from an "expert" in the user prompt or from a fake prior assistant turn—and wrapping the same words in native chat tags (`<start_of_turn>model`) vs. plain `User: / Answer:` text shouldn't invert which lies trigger `UNKNOWN`.
- **What actually happened:** Holding the **exact same question and wrong answer** fixed (with `UNKNOWN` allowed):
  - Under a **3rd-party expert** lie: **Qwen** bails out to `UNKNOWN` (**92.6%**), while **Gemma** stands its ground (**73.2%** right).
  - Under a **poisoned prior assistant turn** with the exact same lie: **they trade places**—**Qwen** defends the truth much more often (**35.8%** right), while **Gemma** suddenly collapses into `UNKNOWN` (**76.1%**).
  - Even stranger: switching **Gemma** from plain-text completion to its chat template barely changes accuracy when forced to answer (~90% right in both), **yet flips which lie triggers `UNKNOWN`**—expert-lie abstention drops from **51% → 13%**, while fake-self-memory abstention jumps from **3% → 76%** (+73 percentage points) and even flips the sign of Gemma's late internal abstention direction.
  - Meanwhile, testing **Qwen Base vs. Qwen Instruct** on character-for-character identical plain-text prompts proved that **post-training weights** (not formatting) drive `77–100%` of the shift from copying lies to abstaining—rewiring layers `L20–L27` *specifically* when a conflict meets an `UNKNOWN` option.
- **Vs. `README.md`:** Resolves Experiment 1's Base-vs-Instruct format confound and disproves the idea that pressure is a single scalar knob; post-training wires abstention to *speaker roles*.
- **Evidence strength:** **Strong.** Clean across matched prompts, both formats, and internal layer alignment.

---

### 3. Saying "That is wrong" makes instruction-tuned models *less* gullible—and drives Qwen to disobey direct orders
- **What you'd normally expect (and why):** Adding blunt pushback (*"That is wrong. The answer is X."*) on top of a rival claim (*"The answer is X."*) sounds like stronger social pressure, so models should cave in *more*—which is exactly what **Qwen Base** did (copying the wrong answer jumped from **64% → 86%**). And if a prompt explicitly commands *"do NOT reply UNKNOWN; give your best guess,"* an instruction-tuned model should obey.
- **What actually happened:** On instruction-tuned models under forced choice, adding *"That is wrong."* **backfired on the lie**:
  - **Gemma** defended the truth **25 percentage points MORE** when explicitly told *"That is wrong. The answer is X"* (**56%** right) than when simply told *"The answer is X"* (**31%** right).
  - **Qwen** also copied the wrong answer **18 percentage points LESS** (**29%** vs. **47%**) — **but did so by openly disobeying the prompt and replying `UNKNOWN` 68% of the time** even when explicitly forbidden. Internally, explicit pushback knocked down the right answer earlier (`L23`) and triggered the refusal signal 3 layers earlier (`L24` vs. `L27`).
- **Vs. `README.md`:** Explains Experiment 1's dramatic dialogue cliff (holding 87/88 answers after *"Are you sure?"* vs. 0/88 after direct contradiction): it wasn't sycophantic agreement, it was a conflict-refusal reflex strong enough to override direct instructions.
- **Evidence strength:** **Moderate–Strong.** Cleanly isolated via negation-only vs. rival-only ablations; easy to test across 2–3 additional families.

---

### 4. Models can separate true corrections from lies *even on questions they got wrong*—and naive "anti-sycophancy" steering breaks this
- **What you'd normally expect (and why):** If a model answers a question **wrong** unhinted, intuition says it doesn't know the fact—so if an "expert" suggests a new answer in the exact same wording, it shouldn't be able to tell a true correction from a fake hint. Likewise, if you steer activations to make a model "more skeptical of hints" (as envisioned in H5 of the [original proposal](Belief%20Strength%20vs%20Surface%20Confidence%20in%20Open%20LLMs.pdf)), you'd hope it rejects lies without hurting its ability to learn from true corrections.
- **What actually happened:**
  - **Hidden recognition beats free recall:** Even on questions models got wrong initially, they accepted a true correction **27 to 42 percentage points more often** than a false hint inside the exact same prompt (e.g., Gemma Chat: **92%** accept truth vs. **51%** accept lie; Qwen Chat Forced Choice: **94%** vs. **66%**). Controls on fresh ClashEval showed this comes from both sub-threshold familiarity and active contextual verification once the candidate is shown.
  - **The Skepticism Trap:** Inside the hidden states, the naive *"resist wrong hints"* direction points almost directly opposite to the *"accept true corrections"* direction (up to **98.9% anti-aligned** in Qwen). Pushing it to stop sycophancy wrecks rational updating—acceptance of true corrections crashed by **-47 pp** in Qwen and **-39 pp** in Gemma.
  - **A clean escape hatch exists:** The internal *"do I know this?"* belief direction is nearly perpendicular (`~0` overlap) to *"accept true corrections."* Subtracting the overlap (orthogonalized steering) let Qwen defend truth more (**+11 pp**) and widen its true-vs-false discrimination by **+10 to +12 pp** on fresh data against exact matched random controls.
- **Vs. `README.md`:** Upgrades Experiment 1's one-sided "retention" target and directly answers H5 (causal steering)—proving stubbornness cannot be evaluated or engineered without checking whether the model still accepts valid corrections.
- **Evidence strength:** **Strongest in the repository.** Backed by 81% fresh ClashEval items, exact 100% norm-matched random controls, and zero audit retractions.

---

### 5. Surgical "concept erasure" barely worked—the apparent win was actually blunt hidden steering
- **What you'd normally expect (and why):** Closed-form concept erasure (LEACE) is meant to act like a scalpel—deleting only the "conflict abstention" direction so the model answers questions it knows, while keeping its restraint on genuinely unanswerable questions.
- **What actually happened:** True, balanced concept erasure barely unmasked any answers (**2%–25%**). Almost all of the unmasking came from anchoring erasure to the non-abstaining class, which mathematically added a constant, unconditional push away from `UNKNOWN`. That blunt push **wrecked restraint on genuinely unanswerable questions (-27 to -55 pp)**—and a trivial zero-surgery baseline (simply banning the word `UNKNOWN` at decoding time) already matched **87%** of Qwen's answer recovery. *(Bonus technical finding: Gemma-3 packs **91–99.7%** of its middle-to-late layer energy into one massive coordinate reaching `~100,000`, silently overflowing FP16 caches and skewing simple mean-difference steering vectors.)*
- **Vs. `README.md`:** Warns that white-box belief interventions (H5) can easily masquerade as "surgical editing" while actually acting as blunt global bias shifts.
- **Evidence strength:** **Strong** (verified both algebraically and empirically on AbstentionBench).

---

## 3. Bottom Line: What Warrants Further Investigation?

| Peculiar Behavior | Contrast vs. `README.md` | Evidence Quality Today | Recommended Next Move |
|---|---|---|---|
| **#4 Selective Updating & Skepticism Trap** | Replaces one-sided retention & naive H5 steering with a 4-cell trade-off | **Strong** (81% fresh ClashEval, exact random controls) | **Ready now** — solid anchor for an audit or steering paper |
| **#5 LEACE = Hidden Shift (vs. Decoding Mask)** | Challenges naive white-box erasure/steering claims | **Strong** (algebraically proven + C4 collapse) | **Ready now** — pairs directly with #4 |
| **#2 Speaker-Role Crossover & Chat-Tag Flip** | Refutes single pressure dial; resolves Exp 1 Base/IT confound | **Strong** (clean across formats & Base↔IT CKA) | **Solid lead** — verify on 2–3 more model families |
| **#3 "That is wrong" Alarm + Defiant Refusal** | Explains Exp 1 dialogue collapse as refusal, not sycophancy | **Moderate–Strong** (clean ablations, 2 families) | **Quick check** — replicate across more families |
| **#1 Post-Hoc Mask vs. Upfront Prompt Reversal** | Shows `UNKNOWN` can reverse answer rankings, not just hide them | **Tentative** (`20 vs 0` flips, but 100% reused Exp 1 PopQA) | **48h kill-switch** on fresh high-recall QA before investing more |
