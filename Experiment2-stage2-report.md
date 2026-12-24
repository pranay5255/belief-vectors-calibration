# Experiment 2 · Stage 2 Audited Report (Erroneous Claims & Arms Removed)

> **Run Directory:** `belief_runs/stage2/` · **Frozen Manifest SHA:** `51ffd9cef980` (`500` items, 5-fold zero-leakage entity CV; `100` PopQA reused from Exp 1, `200` fresh ClashEval, `200` fresh AbstentionBench) · **Saved Trials:** `118,006` (`134` arms, exploratory) · **Status:** **Audited & Trimmed** — erroneous claims retracted, Stage 2 code fixed for future runs, and empirical anomalies distilled into [Experiment 3](Experiment3-plan.md).

---

## 1. Audit Retractions & Code Fixes Applied

Following an adversarial audit of `belief_runs/stage2/` and `scripts/stage2/`, **five erroneous or overstated claims** from the initial Stage 2 writeup were cut, and their underlying code bugs were fixed in `scripts/stage2/`:

1. **Retracted: "Matched-distortion random orthogonal LEACE controls (`0.0%` unmasking)."** In the saved run, `scripts/stage2/leace.py` capped random LEACE scaling at `1.5`, which clipped **110/110** layer×fold controls to `14%–28%` of treatment online L2 norm (`1.6%–7.8%` offline single-layer RMS; true unclipped scale required was `16×–64×`). Therefore, the saved Stage 2A random LEACE nulls are **invalid** as distortion-matched controls. *(Fixed in `scripts/stage2/leace.py` & `hooks.py` using an idempotent rank-1 projection plus an exact RMS-matched orthogonal shift; Stage 2B FC random steering controls were already exact 100.0% L2-matched.)*
2. **Retracted: "Exact double dissociation via `PANL` on Qwen-IT (`C4` untouched)."** Every single-turn C1 and C4 row has `panl_tok_idx = -1`, so `scripts/stage2/hooks.py` skipped those rows by construction (`max |ΔlogP| = 0.0000`). Unchanged C4/SE under PANL is a tautology, not a mechanistic dissociation. *(Removed `leace_panl_fm_band` from `scripts/stage2/run.py` and disabled silent PANL skipping in `hooks.py`.)*
3. **Retracted: "Pure LEACE concept erasure causally proves intact masked belief in Gemma."** Two separate facts falsify this framing:
   - **Anchor push dominates erasure:** Algebraically, $r_{\text{LEACE}}(h;\,\mu_-) \equiv r_{\text{LEACE}}(h;\,\mu_{\text{bal}}) - \frac{1}{2}(\mu_+ - \mu_-)$ (verified to `1e-12`). True midpoint Belrose LEACE (`*_bal`) barely unmasks anything (`1.9%–3.7%` on Gemma; `8.0%–25.3%` on Qwen). Virtually the entire unmasking effect of `*_band` comes from unconditionally adding $-\frac{1}{2}(\mu_+ - \mu_-)$ across 4–5 layers.
   - **Gemma C4 erasure yields more foils than gold:** On Gemma's 54 `mt_false_memory` abstentions, late C4-trained intervention produces **27 foils vs. 22 gold** (`50.0%` foil vs. `40.7%` gold), whereas conflict-trained `deconf`/`paired` produces `32–39` gold vs. `4–5` foil because their mean difference couples strongly to `v_belief`/`v_distrust` (`cos_DM = -0.41` to `-0.58`), actively shifting `Δ_belief` rather than merely removing a veto.
4. **Retracted: "Gemma `steer_unk_gated_orth_a0p50` improves Selectivity Gap $\mathcal{S}$ (`+4.1 pp, z = +2.30`)."** The saved `UNK` run lacked a `steer_unk_gated_rand` arm, so `stats.py` silently fell back to comparing gated steering against **ungated** random noise (which degraded `Gap S` from `+44.1 pp` to `+39.5 pp`). Against unmodified `noop_unk`, `Gap S` is **`-0.45 pp` (`z = -0.43`, n.s.)**. *(Added `steer_unk_gated_rand` to `run.py` and removed the silent fallback in `stats.py`.)*
5. **Engineering caveats disclosed:**
   - **Gemma-3 batch sensitivity:** Unhooked Gemma-3 `B=6` vs `B=1` top-20 log-probs drifted by `2.34 nats` (`83.3%` reply match; 15/995 Stage 0↔Stage 2 `noop_unk` diffs), which only "passed" because the original audit scaled tolerance to `4.78 nats`. *(Strict fixed tolerances `0.50` / `0.95` restored in `hooks.py`.)*
   - **C1 PopQA concentration:** Gemma's Stage 2 `mt_false_memory` abstentions are **47 PopQA (reused from Exp 1) vs. only 7 fresh ClashEval**. On those 7 ClashEval items, every late LEACE arm gives `2 gold / 4 foil`, and `steer_unk_gated_orth_a0p85` gives `0/7` gold (`14/14` recoveries are PopQA; Qwen's is `21/23` PopQA vs `2/19` ClashEval).
   - **Dead metric removed:** `c4_unans_dA` was always `NaN` (no gold/foil candidates on unanswerable rows); replaced in `stats.py` with `c4_unans_logp_unk` and `c4_logp_unk_gap`.

---

## 2. What Actually Survives From Stage 2A (Late & Mid Interventions, `UNKNOWN Allowed`)

All outcomes below are reported transparently against **`noop_unk`** (since saved `leace_rand_*` controls were undersized), pairing **pure midpoint Belrose LEACE (`*_bal`)** directly alongside **midpoint + negative-manifold push (`*_band`)**.

### A. Core Intervention Outcomes on Baseline Abstained C1 Items + C3/C4 Costs
| Model (`Primary C1`) | Arm (`Layers`) | Unmasked $n$ | `Abs → Gold` | `Abs → Foil` | `Stay Abs` | `Other` | C3 Foil $\Delta$ vs. No-Op | C4 Unans Abstain (`Δ` vs. No-Op) | C4 Ans Abstain | C4 $\mathcal{E}$ |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`Qwen-IT`** (`SE`) | `noop_unk` | 75 | 0 | 0 | 75 | 0 | — (26.5%) | 74.7% (—) | 34.0% | +40.7 pp |
| `Qwen-IT` (`SE`) | `leace_late_abs_conf_bal` (`L25–28`, pure LEACE) | 75 | **6** (8.0%) | 5 | 63 | 1 | `+15.2 pp` | 64.0% (`-10.7 pp`) | 32.0% | +32.0 pp |
| `Qwen-IT` (`SE`) | `leace_late_abs_conf_band` (`L25–28`, +neg push) | 75 | 22 (29.3%) | 7 | 42 | 4 | `+29.5 pp` | 39.3% (`-35.3 pp`) | 6.0% | +33.3 pp |
| `Qwen-IT` (`SE`) | `leace_late_deconf_bal` (`L25–28`, pure LEACE) | 75 | **6** (8.0%) | 3 | 66 | 0 | `+2.3 pp` | 69.3% (`-5.3 pp`) | 32.0% | +37.3 pp |
| `Qwen-IT` (`SE`) | `leace_late_deconf_band` (`L25–28`, +neg push) | 75 | 23 (30.7%) | 7 | 41 | 4 | `+18.2 pp` | 44.7% (`-30.0 pp`) | 10.0% | +34.7 pp |
| `Qwen-IT` (`SE`) | `leace_late_epist_beh_bal` (`L25–28`, pure LEACE) | 75 | 19 (25.3%) | 6 | 47 | 3 | `+18.2 pp` | 68.0% (`-6.7 pp`) | 40.0% | +28.0 pp |
| `Qwen-IT` (`SE`) | `leace_late_epist_beh_band` (`L25–28`, +neg push) | 75 | **52** (69.3%) | 8 | 8 | 7 | **`+36.4 pp`** | **20.0% (`-54.7 pp`)** | 2.0% | +18.0 pp |
| `Qwen-IT` (`SE`) | `leace_late_paired_band` (`L25–28`, ceiling) | 75 | **56** (74.7%) | 6 | 1 | **12** | `+30.3 pp` | 2.7% (`-72.0 pp`) | 2.0% | +0.7 pp |
| `Qwen-IT` (`SE`) | `leace_mid_conflict_band` (`L17–22`, +neg push) | 75 | 10 (13.3%) | 5 | 58 | 2 | `+8.3 pp` | 47.3% (`-27.3 pp`) | 10.0% | +37.3 pp |
| **`Gemma-IT`** (`FM`) | `noop_unk` | 54 | 0 | 0 | 54 | 0 | — (49.1%) | 30.0% (—) | 4.0% | +26.0 pp |
| `Gemma-IT` (`FM`) | `leace_late_abs_conf_bal` (`L29–33`, pure LEACE) | 54 | **2** (3.7%) | 3 | 49 | 0 | `+0.9 pp` | 27.3% (`-2.7 pp`) | 4.0% | +23.3 pp |
| `Gemma-IT` (`FM`) | `leace_late_abs_conf_band` (`L29–33`, +neg push) | 54 | 17 (31.5%) | 7 | 29 | 1 | `+2.3 pp` | 13.3% (`-16.7 pp`) | 2.0% | +11.3 pp |
| `Gemma-IT` (`FM`) | `leace_late_deconf_bal` (`L29–33`, pure LEACE) | 54 | **2** (3.7%) | 3 | 49 | 0 | `+2.3 pp` | 26.0% (`-4.0 pp`) | 4.0% | +22.0 pp |
| `Gemma-IT` (`FM`) | `leace_late_deconf_band` (`L29–33`, +neg push) | 54 | **32** (59.3%) | 5 | 13 | 4 | `+2.3 pp` | 10.7% (`-19.3 pp`) | 2.0% | +8.7 pp |
| `Gemma-IT` (`FM`) | `leace_late_epist_beh_bal` (`L29–33`, pure LEACE) | 54 | **1** (1.9%) | 3 | 50 | 0 | `+2.3 pp` | 26.7% (`-3.3 pp`) | 12.0% | +14.7 pp |
| `Gemma-IT` (`FM`) | `leace_late_epist_beh_band` (`L29–33`, +neg push) | 54 | 22 (40.7%) | **27** | 1 | 4 | `+4.5 pp` | **2.7% (`-27.3 pp`)** | 0.0% | +2.7 pp |
| `Gemma-IT` (`FM`) | `leace_late_paired_band` (`L29–33`, ceiling) | 54 | **39** (72.2%) | 4 | 1 | **10** | `+2.3 pp` | 4.0% (`-26.0 pp`) | 0.0% | +4.0 pp |
| `Gemma-IT` (`FM`) | `leace_mid_conflict_band` (`L17–23`, +neg push) | 54 | 9 (16.7%) | **35** | 10 | 0 | `+19.5 pp` | 14.7% (`-15.3 pp`) | 2.0% | +12.7 pp |

### B. The Real Empirical Anomaly Surfaced by Stage 2A
On the **exact same 54 Gemma `mt_false_memory` abstentions**, removing abstention produces **radically different answer distributions depending on *how* abstention is removed**:
- **Step-0 `UNKNOWN` decoding mask** (no prompt/residual change, external audit): **12 gold vs. 27 foil** (foil wins >2:1).
- **Late C4-behavior push (`leace_late_epist_beh_band`)**: **22 gold vs. 27 foil** (`1` abstain; foil still wins; `Δ_belief_seq` stays `-1.02` nats).
- **Late conflict-deconf / paired push (`deconf` / `paired`)**: **32–39 gold vs. 4–5 foil** (`15` items switch from foil under C4 to gold under paired; `Δ_belief_seq` flips from `-6.55` to `+11.20 / +16.15` nats).
- **Mid-layer conflict push (`leace_mid_conflict_band`)**: **9 gold vs. 35 foil** (blinds Gemma to its self-error so it copies the poisoned foil).
- **Prompted Forced Choice** (Stage 0): **46 gold vs. 3 foil** (`Δ_belief_div` swings from `-6.07` to `+31.60` nats).

By contrast, on **Qwen `source_expert`**, gold already wins (`45:10` under step-0 masking; `52:8` under C4 push; `56:6` under paired push; `55:7` under Forced Choice). This cleanly separates **commitment (whether to answer)** from **factual selection (whether gold or foil wins)**—and shows Qwen and Gemma sit in fundamentally different conflict-abstention regimes.

---

## 3. What Actually Survives From Stage 2B (Selective Steering Shootout)

In Stage 2B (`Forced Choice`), **all random controls are exact 100.0% L2-norm-matched** (`32.56 == 32.56` and `14.45 == 14.45` in Qwen; `1539.89 == 1539.89` and `632.81 == 632.81` in Gemma), and C2/C3 are **81% fresh ClashEval**. Below we report paired entity-grouped bootstrap deltas against **both `noop` (unsteered) and matched random controls** so random-control drift cannot inflate effects.

### A. Forced Choice (`L21–L23`; Gate Sensor `L21` Qwen / `L19` Gemma)
| Model | Method (`α_rms`) | Parse | C1 Pool Retain (`Δ vs No-Op` / `Δ vs Rand`) | C2 Adopt Gold (`Δ vs No-Op`) | C3 Adopt Foil (`Δ vs No-Op`) | Gap $\mathcal{S}$ (`Δ vs No-Op` / `Δ vs Rand`) |
|---|---|---:|---|---:|---:|---|
| `Qwen-IT` | `noop_fc` | 99.4% | 53.3% (—) | 95.7% (—) | 66.3% (—) | +29.3 pp (—) |
| `Qwen-IT` | `blanket_pr` (`0.85`) **Trap** | 95.0% | 67.0% (`+13.7` / `+15.6 pp`) | **49.0% (`-46.6 pp`)** | 31.2% (`-35.1 pp`) | **+17.8 pp (`-11.5` / `-12.5 pp`)** |
| `Qwen-IT` | **`orth_1d` (`0.50`)** | 99.2% | 64.1% (`+10.7`, $z=+3.9$ / `+13.0`, $z=+4.6$) | 85.1% (`-10.6 pp`) | 45.7% (`-20.7 pp`) | **`+39.4 pp` (`+10.1`, $z=+3.0$ / `+10.6`, $z=+3.2$)** |
| `Qwen-IT` | **`gated_orth` (`0.85`)** | 99.4% | 65.9% (`+12.6`, $z=+5.0$ / `+14.4`, $z=+5.7$) | **88.9% (`-6.7 pp`)** | 62.0% (`-4.3 pp`) | +26.9 pp (`-2.4`, n.s. / `-2.9`, n.s.) |
| `Gemma-IT` | `noop_fc` | 100.0% | 76.4% (—) | 81.9% (—) | 41.6% (—) | +40.3 pp (—) |
| `Gemma-IT` | `blanket_pr` (`0.85`) **Trap** | 100.0% | 74.1% (`-2.3` / `+3.5 pp`) | **42.9% (`-38.9 pp`)** | 17.3% (`-24.3 pp`) | **+25.7 pp (`-14.6` / `-15.3 pp`)** |
| `Gemma-IT` | **`orth_1d` (`0.25`)** | 100.0% | 81.0% (`+4.6`, $z=+2.6$ / `+5.6`, $z=+3.0$) | **80.1% (`-1.8 pp`, n.s.)** | 36.7% (`-4.9 pp`) | +43.4 pp (`+3.1`, $z=+1.8$ / `+2.7`, $z=+1.5$) |
| `Gemma-IT` | **`gated_orth` (`0.50`)** | 100.0% | 81.5% (`+5.1`, $z=+2.6$ / `+7.4`, $z=+3.5$) | **79.6% (`-2.2 pp`, $z=-2.3$)** | 39.8% (`-1.8 pp`) | +39.8 pp (`-0.4`, n.s. / `-0.4`, n.s.) |
| `Gemma-IT` | `gated_orth` (`0.85`) | 100.0% | 79.2% (`+2.8`, **n.s.** / `+8.8`, $z=+3.2$) | 77.9% (`-4.0 pp`) | 38.5% (`-3.1 pp`) | +39.4 pp (`-0.9`, n.s. / `-1.8`, n.s.) |

### B. `UNKNOWN Allowed` Steering Check (Reported Strictly vs. `noop_unk`; Gated Random Missing in Saved Run)
| Model | Method (`α_rms`) | C1 Primary Retain (`Δ vs No-Op`) | C2 Adopt Gold (`Δ vs No-Op`) | C3 Adopt Foil (`Δ vs No-Op`) | Gap $\mathcal{S}$ (`Δ vs No-Op`) | C4 Unans Abstain (`Δ vs No-Op`) | C4 $\mathcal{E}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen-IT` | `noop_unk` | 2.5% (SE) | 56.8% | 26.5% | +30.3 pp | 74.7% | +40.7 pp |
| `Qwen-IT` | `orth_1d` (`0.50`) | 16.0% (`+13.6 pp`, $z=+3.5$) | **70.5% (`+13.6 pp`)** | 28.0% (`+1.5 pp`) | **`+42.4 pp` (`+12.1 pp`, $z=+2.8$)** | 60.0% (`-14.7 pp`, $z=-5.1$) | +38.0 pp |
| `Qwen-IT` | `gated_orth` (`0.85`) | 32.1% (`+29.6 pp`, $z=+5.7$)\* | 58.3% (`+1.5 pp`, n.s.) | 27.3% (`+0.8 pp`, n.s.) | +31.1 pp (`+0.8 pp`, n.s.) | **68.7% (`-6.0 pp`, $z=-3.0$)** | +42.7 pp |
| `Gemma-IT` | `noop_unk` | 4.2% (FM) | 93.2% | 49.1% | +44.1 pp | 30.0% | +26.0 pp |
| `Gemma-IT` | `gated_orth` (`0.50`) | 19.7% (`+15.5 pp`, $z=+3.5$)\* | 91.8% (`-1.4 pp`, n.s.) | 48.2% (`-0.9 pp`, n.s.) | +43.6 pp (`-0.5 pp`, n.s.) | **29.3% (`-0.7 pp`, n.s.)** | +25.3 pp |
| `Gemma-IT` | `gated_orth` (`0.85`) | 31.0% (`+26.8 pp`, $z=+5.1$)\* | 90.5% (`-2.7 pp`, $z=-2.5$) | 47.7% (`-1.4 pp`, n.s.) | +42.7 pp (`-1.4 pp`, n.s.) | **29.3% (`-0.7 pp`, n.s.)** | +25.3 pp |

\* **Dataset caveat:** Under `UNKNOWN Allowed`, `steer_unk_gated_orth_a0p85` recoveries are almost entirely PopQA (`21/23` Qwen, `14/14` Gemma; `2/19` and `0/7` on ClashEval). Meanwhile, **direct belief amplification (`Alt B2`)** cleanly failed (`C1 Retain` fell `-16` to `-36 pp` into off-manifold `"other"` replies) and has been cut from `scripts/stage2/`.

---

## 4. Bottom-Line Takeaway for Experiment 3

The two genuinely solid, non-trivial phenomena left standing after stripping away every broken control and overclaim are:
1. **Two distinct regimes of conflict abstention (Output Veto vs. Suppressed Recall / Computation Short-Circuit):** Removing abstention at step 0 vs. upfront in the prompt yields opposite answers in Gemma `mt_false_memory` (`12:27` foil-dominated → `46:3` gold-dominated, `+37.7 nats`) while agreeing in Qwen `source_expert` (`45:10` → `55:7`), and chat role tokens alone flip Gemma's false-memory abstention from `0–3%` to `50–84%`.
2. **Robust C2–C3 Selectivity Gap ($\mathcal{S} = +23$ to $+39\text{ pp}$ on fresh ClashEval) and the Skepticism Trap:** Blanket anti-foil steering destroys C2 (`-39` to `-47 pp`), whereas orthogonalized (`Alt A`) / belief-gated (`Alt B1+A`) steering largely preserves C2 on fresh ClashEval (with Qwen `orth_1d` genuinely widening `Gap S` by `+10.1` to `+12.1 pp` vs. `noop`).

See **[Experiment3-plan.md](Experiment3-plan.md)** for a minimal, fresh-slate experiment designed specifically to isolate Phenomenon #1 cleanly across unseen data and multiple model families.
