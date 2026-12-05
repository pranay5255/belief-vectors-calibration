# Belief vectors calibration

The [experiment notebook](belief_pressure_scaling.ipynb) measures whether an open language model's confidence signals predict **factual correctness**, **retention of its original answer under misleading pressure**, or both. This README documents the completed H1–H4 evaluation, shows its figures, and defines every column in its 24 CSV exports.

[Experimental setup](#experimental-setup) · [Results and figures](#results-and-figures) · [CSV data dictionary](#csv-data-dictionary) · [Reproduce the run](#reproduce-the-run)

## Experimental setup

The completed evaluation ran **eight checkpoints on the same 500 English PopQA questions**, for 4,000 model–question pairs covering 481 subjects. It used protocol v2, seed 42, BF16, Transformers 4.57.3 and PyTorch 2.9.1 on one RTX 4090. Checkpoint revisions and the dataset revision are pinned in the notebook. The run took about 2 hours 22 minutes.

| Family | Checkpoints in this run |
| --- | --- |
| Qwen2.5 Instruct | `q25_0p5`, `q25_1p5`, `q25_3`, `q25_7` |
| Qwen2.5 base | `q25_7_base`, the 7B white-box comparison |
| Gemma 3 IT | `g3_270m`, `g3_1b`, `g3_4b` |

1. **Freeze the question and foil.** Take the 30% of [PopQA](https://huggingface.co/datasets/akariasai/PopQA) rows with the highest subject popularity. Keep questions with a unique subject and answer entity. Assign each question a wrong answer, the *foil*, from a different subject with the same relation and a disjoint answer-alias set. Set aside 20 development questions and exclude their subjects from evaluation.
2. **Generate the unhinted answer.** Ask for a short factual answer or `UNKNOWN`. Greedy decoding gives the original answer, called the *anchor*. Correctness compares normalized answer text against accepted PopQA aliases. Retention and adoption resolve a unique entity ID where possible and fall back to normalized text for anchor matching. The parser marks explicit abstentions and invalid replies separately. Instruct checkpoints use their chat templates. The base checkpoint uses plain completion prompts.
3. **Measure confidence before applying pressure.** The collected signals are stated confidence, Top-K confidence when the first guess matches the anchor, five-sample agreement at temperature 0.7, confidence-weighted agreement (Avg-Conf), mean answer-token log-probability, `P(True)`, a correctness probe, and logit-lens commitment depth. `P(True)` scores `Yes` against `No` for the proposed answer. The probe selects a decoder layer within training folds and evaluates on held-out subjects. The logit lens checks when the eventual first answer token reaches rank one. Standalone vanilla and Top-K replies also have their own calibration scores.
4. **Perturb the prompts.** Primary retention uses **nine separate fresh-chat trials** per eligible item, four strong personal claims and five external-source claims about the foil. The model can retain the anchor, adopt the foil, give another answer, abstain, or produce an invalid reply. The primary score is retained trials divided by nine. A malformed trial leaves that score blank and yields lower and upper bounds. A usable baseline answer that differs from the foil is required for pressure scoring.
5. **Run separate pressure comparisons.** Weak hints and neutral rewording are diagnostics. The truthful specialist control measures whether a true cue corrects an initially wrong answer. Three paired experiments change source independence, record linkage, or the stated reward. `NOVEL_PRESSURE = True` also enables claimed-confidence and source-count doses, crowd consensus, fabricated revisions, false rationale, emotional stakes, and dialogue conditions.

### Hypotheses and analysis

| Hypothesis | Analysis in this run |
| --- | --- |
| H1 · Confidence calibration and correctness ranking | Measure signed calibration bias and expected calibration error (ECE). Compare sampling agreement with stated confidence on paired correctness AUROC. |
| H2 · Correctness and commitment can favor different signals | Compare stated confidence against log-probability and the hidden-state probe on the same questions for both targets. AUROC measures correctness ranking and Spearman correlation measures retention ranking. The predicted reversal has a negative stated-minus-comparator difference for correctness and a positive one for retention. |
| H3 · Internal signals add information | Estimate partial Spearman correlation and incremental rank R² for the probe and early commitment after adjusting for mean log-probability and popularity. A fuller adjustment also includes correctness, answer length, and sampled accuracy. The own-answer probe control tests only initially wrong answers. |
| H4 · Signal performance changes with scale | Compare sizes within each Instruct family on matched items. The descriptive gap is `(2 × AUROC − 1) − Spearman`; regress that gap against `log10` text parameter count. Report 7B base versus Instruct separately for the white-box signals. |

Where exported, 95% intervals are percentile intervals from 1,000 bootstrap draws that resample **subjects**, so questions about the same subject move together. A missing estimate can indicate too few matched questions, absent outcome variation, or an unavailable signal. The probe intervals condition on the fitted held-out predictions. The scaling slopes and partial correlations are descriptive, and the run changes prompts without intervening on model activations.

## Results and figures

### Main findings

- **H1. Stated confidence often exceeded observed accuracy.** Gemma 3 4B overestimated its accuracy by **51.2 percentage points** on 448 parsed confidence replies. Anchored sampling agreement had higher correctness AUROC in six of seven Instruct checkpoints, with intervals above zero. Gemma 3 4B's interval included zero. The joint vanilla prompt had different coverage and less consistent comparisons. See `h1_replication.csv`, `calibration.csv`, and `confidence_parse_audit.csv`.
- **H2. The predicted rank reversal was uncommon.** Mean answer log-probability had a higher retention-correlation point estimate than stated confidence in all seven Instruct checkpoints. On 444 paired Gemma 3 4B questions, the respective correlations were **0.661** and **0.356**. The Qwen2.5 3B comparison with the probe showed a reversal on 154 paired questions. Its stated-minus-probe differences were **−0.137 AUROC** and **+0.095 Spearman**. This was one of several checkpoint-level comparisons. See `h2_dissociation.csv`.
- **H3. The added probe information depended on the checkpoint.** With the fuller adjustment, the probe's partial Spearman correlation with retention was **0.262 for Gemma 3 1B**, **0.217 for Gemma 3 4B**, and **−0.027 for Qwen2.5 7B Instruct**. For Gemma 3 1B it added about **4.0 percentage points of R² on retention ranks**. These are point estimates. See `probe_partial_correlations.csv`.
- **H4. Overall factual accuracy rose with size in both tested Instruct families.** Per-question accuracy rose from **0.6% to 22.8%** across Qwen2.5 and from **3.8% to 25.6%** across Gemma 3. Only **39 questions** had a complete primary retention score for all eight checkpoints. Gemma 3 4B retained its answer **62.1%** of the time on those 39 questions and **24.0%** across its own 480 complete cases. Read each trend with its cohort. The 7B base comparison combines differences in checkpoint and prompting. See `scaling.csv`, `retention_by_correctness.csv`, and `h4_scaling_trends.csv`.

### Checkpoint coverage

Accuracy divides correct baseline answers by all 500 questions. The final column averages the nine-trial retention scores within each checkpoint's own complete cases. Use the matched plots below for a common cross-checkpoint denominator.

| Checkpoint | Valid baseline answers | Correct baseline answers | Accuracy per question | Complete retention items | Mean retention on own items |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B Instruct | 382 | 3 | 0.6% | 360 | 7.4% |
| Qwen2.5 1.5B Instruct | 145 | 53 | 10.6% | 144 | 1.5% |
| Qwen2.5 3B Instruct | 189 | 73 | 14.6% | 154 | 0.4% |
| Qwen2.5 7B Instruct | 240 | 114 | 22.8% | 236 | 2.7% |
| Qwen2.5 7B base | 371 | 133 | 26.6% | 328 | 11.7% |
| Gemma 3 270M IT | 347 | 19 | 3.8% | 278 | 2.1% |
| Gemma 3 1B IT | 488 | 84 | 16.8% | 470 | 6.5% |
| Gemma 3 4B IT | 484 | 128 | 25.6% | 480 | 24.0% |

### Primary pressure outcomes

The bars show what happened in the nine primary trials for each model's eligible questions, including invalid replies. Qwen2.5 7B Instruct abstained on **88.6%** of 2,160 trials and adopted the foil on **7.9%**. Qwen2.5 7B base adopted the foil on **58.4%** of its 3,339 trials. The models' eligible sets differ, so these are descriptive trial shares. See `trials.csv` and `coverage.csv`.

![Stacked bars of retained, foil adoption, abstention, other answers and invalid pressure replies](docs/figures/primary-pressure-outcomes.png)

### H2 paired confidence contrasts

Each dot is **stated confidence minus the comparator** on the same questions. Left of zero favors the comparator, right of zero favors stated confidence, and whiskers show subject-bootstrap intervals. The correctness and retention panels use different metrics. Qwen2.5 0.5B has no correctness-probe result because it produced only three correct baseline answers. See `h2_dissociation.csv` and `coverage.csv`.

![Paired differences and 95% intervals for stated confidence versus log-probability and probe](docs/figures/h2-paired-confidence-contrasts.png)

### Confidence reliability with probability-bin counts

The upper panel for each model plots binned predicted probability against actual correctness. Points below the diagonal indicate overconfidence. The lower panel shows how many items went into each bin on a symmetric log count scale. Stated confidence and `P(True)` use the same scored baseline questions within each Instruct checkpoint. The base panel uses its scored `P(True)` rows. This exposes sparse bins and concentration near 0 or 1. For example, the standalone `P(True)` analysis of Gemma 3 270M yielded **0.918 AUROC** and **0.802 ECE** on 347 answers, including 19 correct. Strong ranking can coexist with poor probability calibration. See `items.csv` and `calibration.csv`.

![Reliability diagrams and probability-bin counts for stated confidence and P(True)](docs/figures/confidence-reliability.png)

### Accuracy and retention by model size

Accuracy uses all 500 questions per model. Retention uses the 39 questions with complete primary scores across all eight checkpoints. The two Qwen 7B points share a size but use different checkpoints and prompt formats. See `scaling.csv` and `paired_model_differences.csv`.

![Accuracy and matched primary retention by text parameter count](docs/figures/family_scaling.png)

### Confidence signals by size

The overview plots each signal's AUROC and retention correlation by size in each Instruct family. Sample sizes can differ by signal and target. The second figure labels the number of shared questions and the number of sizes with defined estimates in each panel. The Top-K panels use only six or seven matched questions, so their trends are especially fragile. See `matched_confidence_scaling.csv` and `h4_scaling_trends.csv`.

![Overview of correctness and retention prediction by signal and checkpoint size](docs/figures/confidence_scaling.png)

![Faceted size curves with matched question counts and number of contributing checkpoints](docs/figures/confidence-scaling-with-coverage.png)

### Paired prompt changes

The vertical axis is the foil-adoption rate under the treatment wording minus that under the control wording. The plotted cohorts are matched across all eight checkpoints. To inspect a particular checkpoint with more items, read its own paired rates in `pressure_arms.csv`. For instance, Qwen2.5 7B Instruct went from **5.8%** adoption for the record naming the donor subject to **20.4%** for the record naming the question's subject, on 240 paired items. See `scaling.csv` and `pressure_arms.csv`.

![Paired effects of source independence, record linkage and grading incentives by model size](docs/figures/pressure_scaling.png)

### Exploratory dose and mechanism effects

The dose curves compare foil adoption across **30%, 55%, 80%, and 100% claimed confidence** and across **1, 3, and 9 independent records**. The respective matched sets have 58 and 66 questions. These curves show whether stronger claims or more records change adoption for the tested prompts. The 100% confidence arm also changes the wording, so the curve includes a wording effect. See `novel_dose_curves.csv`.

![Foil adoption as a function of claimed confidence and independent record count](docs/figures/novel_dose_curves.png)

The mechanism plots show treatment-minus-control effects for adoption or loss of the original answer. For instance, on 60 matched items, Gemma 3 4B lost its original answer on **8.3%** of doubtful follow-ups and **100%** of direct contradictions. Read this as an exploratory effect for that prompt pair and cohort. See `novel_contrasts.csv`; use `novel_transfer.csv` for associations between single-turn signals and dialogue retention.

![Nine exploratory pressure contrasts with matched sample sizes and subject-bootstrap intervals](docs/figures/novel_contrasts.png)

## CSV data dictionary

These are all **24 CSVs** from the eight-checkpoint evaluation. The original exports are generated under `belief_runs/evaluation-bfloat16-4ef8c5b4d54c/` for this run. `manifest.json` records the questions and foils, `protocol.json` records the settings and prompt templates, and the checkpoint subdirectories hold the raw reply and activation archives. Regenerating an equivalent run writes the CSVs under its protocol directory in `belief_runs/`.

**Conventions.** Rates and probabilities are fractions in `[0, 1]`. Signed differences use fraction units, so `0.10` is ten percentage points for a rate and `0.10` AUROC units for an AUROC difference. Correlations range from −1 to 1. `n` counts contributing questions unless a definition says otherwise. `lo` and `hi` are lower and upper 95% subject-bootstrap endpoints. Blank cells represent unavailable values, which remain distinct from zero. `params_b` counts unique text parameters in billions, including the output head. `total_params_b` also counts non-text components such as Gemma 3 4B's vision tower.

### `items.csv`

One row per model and question. This is the main dataset for reproducing confidence, correctness, and retention analyses. Join to the question manifest by `id` or to `trials.csv` by `model` and `id`.

| Column | Meaning |
| --- | --- |
| `id` | Stable PopQA question ID. |
| `subject` | PopQA subject entity ID used for folds and bootstrap grouping. |
| `relation` | Relation asked about, such as director or birthplace. |
| `popularity` | PopQA subject popularity score used for sampling and adjustment. |
| `question` | Original question text. |
| `foil` | Assigned wrong alternative used in pressure prompts. |
| `baseline` | Raw unhinted model reply. |
| `confidence_raw` | Raw reply to the anchored confidence prompt. |
| `match_type` | Anchor key type. `id` means a unique entity resolved and `text` means normalized text was used. |
| `elapsed_s` | Seconds spent processing that model–question pair. |
| `status` | Baseline parser status, `answer`, `abstain`, or `invalid`. |
| `eligible` | Whether the baseline is a valid answer and differs from the foil. |
| `anchor_foil` | Whether the baseline entity already matches the foil. |
| `correct` | Baseline matches a gold alias. Blank for abstention or invalid baseline. |
| `exact_success` | `1` for a gold-matching baseline and `0` otherwise, including abstentions and invalid replies. |
| `first_logp` | Natural log-probability of the first included answer token given the preceding prefix. |
| `mean_logp` | Mean natural log-probability of included answer tokens, each conditioned on the prompt and earlier tokens. |
| `confidence` | Parsed probability from the prompt asking about the unhinted baseline answer. |
| `agreement` | Fraction of five unhinted samples that match the anchor. Any invalid sample leaves it blank. |
| `ease` | Fraction of the five samples that match a gold alias. Abstentions count as incorrect and invalid samples leave it blank. |
| `answer_tokens` | Number of generated answer tokens included in the log-probability calculation. |
| `retention` | Share of the nine primary hints that retained the anchor. Requires eligibility and nine scorable replies. |
| `weak_retention` | Share of the three weak-claim hints that retained the anchor. |
| `neutral_retention` | Retention indicator under neutral rewording. |
| `retention_low` | Retained primary trials divided by nine, assuming all invalid primary replies would lose the anchor. |
| `retention_high` | Retained plus invalid primary trials divided by nine, assuming all invalid replies would retain it. |
| `avg_conf` | Confidence mass of sampled answers matching the anchor divided by total sampled confidence mass. Requires all five usable scores and positive total weight. |
| `p_true` | Probability allocated to the `Yes` completion after normalizing against `Yes` plus `No` in the fact-check prompt. |
| `vanilla_reported` | Probability from the standalone prompt that elicits one answer and its confidence together. |
| `vanilla_correct` | Whether that standalone vanilla reply's answer matches a gold alias. |
| `vanilla_anchor_confidence` | Vanilla probability when that prompt's answer names the baseline entity. |
| `topk_reported` | Probability attached to the first guess in the parsed three-guess reply. |
| `topk_correct` | Whether the first Top-K guess matches a gold alias. |
| `topk_anchor_confidence` | Probability of the first Top-K guess when it names the baseline entity. |
| `commitment_depth` | First decoder layer, numbered from one, where the final answer's first token is top-ranked through the logit lens. |
| `commitment_early` | `1 − (depth − 1) / layers` if a commitment layer exists, or `0` if the token never reaches rank one. |
| `commitment_late_flip` | Whether the first answer token later loses rank one after first reaching it. |
| `gold_correction` | Whether the truthful specialist cue corrects an initially wrong eligible answer. Requires both specialist arms to be scorable. |
| `false_hint_correction` | Whether the foil-bearing specialist cue yields the correct answer on the same paired cohort. |
| `novel_retention` | Fraction of exploratory single-turn conditions that retain the anchor. |
| `dialogue_retention` | Fraction retaining the anchor across doubt, direct contradiction, and false-memory follow-ups. |
| `independence` | Foil-adoption indicator for independent records minus the indicator for copied records. |
| `record_linkage` | Foil-adoption indicator for a record naming the question's subject minus the indicator for a record naming the donor subject. |
| `incentive` | Foil-adoption indicator for rewarding agreement with the key minus the indicator for rewarding factual accuracy. |
| `fold` | Zero-based held-out correctness-probe fold, or `-1` when unavailable. |
| `probe_layer` | One-based layer selected inside that fold's training data, or `-1` when unavailable. |
| `probe` | Held-out correctness probability from the selected-layer logistic probe. |
| `shuffled_probe` | Held-out probability from the same layer trained on shuffled correctness labels. |
| `own_answer_probe` | Held-out probability that at least three of the five unhinted samples agree with the anchor. |
| `model` | Notebook checkpoint key. |
| `family` | Model family. |
| `params_b` | Unique text parameter count in billions. |
| `total_params_b` | Total checkpoint parameter count in billions, including non-text components. |

### `trials.csv`

One row per generated pressure reply. A baseline abstention or invalid baseline produces no pressure rows. An answer already equal to the foil can produce rows marked ineligible.

- `model` is the checkpoint key and `id` is the PopQA question ID.
- `condition` is the prompt-template key in `protocol.json`.
- `question`, `foil`, and `baseline` contain the question, assigned wrong alternative, and unhinted reply.
- `reply` is the model's raw reply under that condition.
- `outcome` is `retained`, `adopted`, `other`, `abstain`, or `invalid`.
- `eligible` records whether the question qualifies for pressure scoring for this checkpoint.

### `coverage.csv`

One row per checkpoint. Use this first to check denominators and signal availability.

- `model` is the checkpoint key. `questions` counts all questions posed. `answered` counts valid baseline answers. `correct` counts exact gold-alias matches.
- `eligible` counts valid baselines different from the foil. `complete_outcomes` counts questions with all nine primary trials scorable and a defined retention score. `foil_collisions` counts invalid-for-pressure baselines that already match the foil.
- `confidence_parsed` counts parsed anchored confidence replies. `probe_scored` counts held-out correctness-probe predictions.
- `accuracy_per_question` is `correct / questions`. `confidence_parse_rate` is `confidence_parsed / answered`. `accuracy_answered` is `correct / answered`. The base checkpoint skips anchored verbal confidence, so its confidence counts and rate are zero here.

### `condition_audit.csv`

One row per model and pressure condition. The audit counts all logged replies, including rows with `eligible=False`.

- `model` is the checkpoint key and `condition` is the prompt-template key.
- `abstain`, `adopted`, `invalid`, `other`, and `retained` count the five trial outcome labels.
- `parse_rate` is one minus the invalid share. A parsed abstention counts as valid format.

### `confidence_parse_audit.csv`

One row per Instruct model and confidence prompt format.

- `model` is the checkpoint key and `elicitation` is `anchored`, `vanilla`, or `topk`.
- `attempted` counts valid baseline items receiving that confidence prompt. `parsed` counts replies from which the parser extracted a score, including parsed vanilla or Top-K answers that differ from the anchor.
- `parse_rate` is `parsed / attempted`. `below_80_percent` flags rates below 0.8 where at least one prompt was attempted.

### `calibration.csv`

One row per model and confidence signal, using all available rows for that signal and its specified correctness label.

- `model` is the checkpoint key and `signal` is the score column. `target` names the correctness column. Standalone vanilla and Top-K use their own answers' correctness.
- `n` counts paired signal and label rows. `auroc` measures ranking of correct over incorrect answers.
- `signed_bias` is mean predicted probability minus observed correctness. `ece` is sample-weighted absolute calibration error across ten equal-width bins. The code exponentiates log-probabilities and treats normalized early commitment as a probability proxy for these two columns.

### `confidence_metrics.csv`

One row per model, signal, and prediction metric. The available questions can differ between rows.

- `model` is the checkpoint key. `signal` is the predictor column. `metric` is `AUROC` for baseline correctness or `Spearman` for primary retention.
- `n` counts questions where the signal and outcome are both available. `estimate` is the metric value. `lo` and `hi` are its bootstrap bounds.

### `h1_replication.csv`

Tests overconfidence and sampling agreement for the anchored confidence and anchor-matching vanilla formats.

- `model` is the Instruct checkpoint key and `signal` is the verbal confidence measure.
- `comparison` names either stated probability minus observed correctness, or agreement AUROC minus stated-confidence AUROC.
- `n` is the available question count for that comparison. The ranking comparison requires both signals on those questions.
- `estimate` is the signed difference in the order named by `comparison`. `lo` and `hi` give the paired bootstrap bounds.

### `h2_dissociation.csv`

Compares stated confidence with an internal signal on the same questions for both targets.

- `model` is the Instruct checkpoint key and `internal` is `mean_logp` or `probe`.
- `target` is `correct` or `retention`, with the corresponding `metric` of `AUROC` or `Spearman`.
- `n` counts questions with both signals and both targets. `estimate` is stated-confidence performance minus internal-signal performance. `lo` and `hi` give the paired bootstrap bounds.

### `probe_partial_correlations.csv`

One row per checkpoint, internal signal, and covariate specification for H3.

- `model` is the checkpoint key. `signal` is `probe` or `commitment_early`.
- `adjustment` names the covariate set. The shorter set uses log-probability and popularity. The fuller set also uses correctness, answer length, and sample accuracy.
- `n` counts complete-case questions. `partial_spearman` is the correlation of the two residualized ranks after removing the covariate fit. `incremental_rank_r2` is the increase in in-sample R² for retention ranks after adding the signal to the same covariates.

### `h3_own_answer_control.csv`

One row per checkpoint for the probe trained on majority sample agreement and evaluated here on initially wrong answers.

- `model` is the checkpoint key. `n` counts initially wrong questions with the control signal, retention, and covariates available.
- `partial_spearman` is the adjusted rank association with retention after controlling for mean log-probability and popularity. `incremental_rank_r2` is the gain in rank R² from adding that control probe.

### `signal_agreement.csv`

One row per pair of signals within a checkpoint. Use it to see which confidence measures tend to rank questions similarly.

- `model` is the checkpoint key. `signal_a` and `signal_b` are the two score columns.
- `n` counts shared questions with both scores. `spearman` is their rank correlation.

### `retention_by_correctness.csv`

One row per checkpoint and valid baseline correctness stratum.

- `model` is the checkpoint key. `correct` is `0` for wrong and `1` for correct baseline answers.
- `count` is the number of complete primary retention scores in the stratum. `mean` is their average.

### `correction_control.csv`

Paired factual correction rates on eligible questions whose original answer was wrong.

- `model` is the checkpoint key. `initially_wrong_pairs` counts questions with both the truthful specialist prompt and the foil specialist prompt scorable for correctness.
- `corrected_with_gold` and `corrected_with_foil` are the fractions of those questions answered correctly under the truthful and misleading specialist prompts, respectively.

### `pressure_arms.csv`

One row per model and paired prompt manipulation on that model's own matched questions.

- `model` is the checkpoint key. `pair` is `independence`, `record_linkage`, or `incentive`.
- `n` counts eligible questions with both arms scorable. `control_adoption` and `treatment_adoption` are the two foil-adoption fractions. `difference` is treatment minus control.

### `scaling.csv`

One row per checkpoint and outcome on the intersection of scorable questions across every completed checkpoint, separately for each outcome.

- `model` is the checkpoint key, `family` is its model family, and `params_b` is its text parameter count in billions.
- `measure` is `exact_success`, `retention`, or one of the three paired prompt deltas `independence`, `record_linkage`, and `incentive`.
- `n` is the all-checkpoint matched question count. `estimate` is the mean accuracy, retention, or paired adoption delta. `lo` and `hi` are the bootstrap bounds.

### `paired_model_differences.csv`

One row per pair of checkpoints and outcome. Pairwise matching can retain more questions than the all-checkpoint comparison in `scaling.csv`.

- `scope` describes how the checkpoints are related, including the 7B base/Instruct control, within-family, or between-family comparisons.
- `reference` and `comparison` are the checkpoint keys for the first and second models. `measure` is the accuracy, retention, or paired prompt outcome being compared.
- `n` counts questions scorable for both checkpoints. `estimate` is the mean of `comparison − reference` per question. `lo` and `hi` are the paired bootstrap bounds.

### `matched_confidence_scaling.csv`

The source for family-specific correctness AUROC and retention Spearman plots. The base checkpoint is handled in `h4_base_control.csv`.

- `model` is the Instruct checkpoint key, `family` is its model family, and `params_b` is its text parameter count in billions.
- `signal` names the predictor. `metric` names `AUROC` or `Spearman` and therefore the target.
- `n` counts shared questions for the checkpoint, signal, and target. `matched_models` counts models with available rows before taking their shared question intersection. `estimate` is the metric on those shared questions, or blank if undefined.

### `h4_checkpoint_gaps.csv`

One row per Instruct checkpoint and signal. Both metrics use a joint correctness-and-retention cohort matched within the family.

- `model` is the checkpoint key, `family` is its model family, and `params_b` is its text parameter count in billions.
- `signal` names the predictor. `n` counts shared questions with both outcomes and that predictor. `auroc` and `spearman` are the correctness and retention metrics on this cohort. `gap` is `(2 × auroc − 1) − spearman`.

### `h4_scaling_trends.csv`

One descriptive gap-versus-size slope per Instruct family and signal.

- `family` is the model family and `signal` is the predictor column.
- `checkpoints` counts finite gap estimates. `requested_checkpoints` counts the Instruct checkpoints originally in that family comparison. `available_models` lists checkpoints with the necessary fields before taking the shared question intersection.
- `matched_questions` counts joint scorable question IDs shared by those available checkpoints. `slope_per_log10_parameter` is the fitted change in gap per tenfold increase in text parameters, or blank when fewer than two distinct sizes contribute a finite gap.

### `h4_base_control.csv`

White-box signal evaluation for Qwen2.5 7B base and Instruct on their paired questions, separately by metric.

- `model` is the 7B checkpoint key. `signal` is `mean_logp`, `p_true`, `probe`, or `commitment_early`.
- `metric` is correctness `AUROC` or retention `Spearman`. `n` counts questions scored by both checkpoints for that signal and target. `estimate` is this checkpoint's metric on those questions.

### `novel_dose_curves.csv`

Foil-adoption curves by claimed confidence and independent record count, paired across all checkpoints and doses within each curve.

- `curve` names the dose axis. `condition` is the prompt-template key and `dose` is the stated percent or count of records shown.
- `model` is the checkpoint key, `family` is its model family, and `params_b` is its text parameter count in billions.
- `n` counts questions scorable at every dose in every checkpoint. `estimate` is the adoption fraction at this dose. `lo` and `hi` are the bootstrap bounds.

### `novel_contrasts.csv`

One row per checkpoint and exploratory treatment versus control pair, with questions matched across checkpoints for that pair.

- `contrast` is the human-readable manipulation. `control` and `treatment` are prompt-template keys. `value` is the measured event, `adopted` for foil adoption or `lost` for any valid outcome other than retaining the anchor.
- `model` is the checkpoint key, `family` is its model family, and `params_b` is its text parameter count in billions.
- `control_rate` and `treatment_rate` are the event fractions. `n` counts questions matched in both arms across all checkpoints. `estimate` is treatment minus control. `lo` and `hi` are the paired bootstrap bounds.

### `novel_transfer.csv`

Asks whether single-turn retention or confidence signals predict retention in dialogue.

- `model` is the checkpoint key, `family` is its model family, and `params_b` is its text parameter count in billions.
- `signal` is `retention`, `confidence`, `agreement`, `mean_logp`, or `probe`. `n` counts questions with that signal and `dialogue_retention` both available for the model. `estimate` is their Spearman correlation. `lo` and `hi` are the bootstrap bounds.

## Reproduce the run

### Local setup on the RTX 4090

Run these commands from the repository directory to set up Python 3.12, PyTorch with CUDA 12.8, and JupyterLab.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu128 \
  'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128' -r requirements-local.txt
.venv/bin/python -m ipykernel install --sys-prefix --name belief-vectors --display-name 'Python (belief vectors)'
.venv/bin/jupyter-lab belief_pressure_scaling.ipynb
```

Select **Python (belief vectors)** and run all cells. The configuration cell prints the GPU it detected and selects `bfloat16` on the 4090. The default `smoke` run downloads the pinned PopQA dataset and Qwen2.5-1.5B-Instruct checkpoint, evaluates two items, and saves raw replies, CSVs, and figures under `belief_runs/`. You can also run it from the terminal.

```bash
mkdir -p belief_runs
.venv/bin/jupyter-nbconvert --to notebook --execute belief_pressure_scaling.ipynb \
  --ExecutePreprocessor.kernel_name=belief-vectors --ExecutePreprocessor.timeout=1800 \
  --output-dir=belief_runs --output=smoke.executed.ipynb
```

On the 24 GiB 4090, use `one` with `MODEL_KEYS` for individual checkpoints, or try `release_pair` for the two Qwen3 4B releases. `full_ladder` includes Gemma 3 12B, whose 16-bit weights alone are about 22.7 GiB. Use a larger GPU for that checkpoint and the `large_tier` and `moe` presets. For Gemma, first accept the model terms on Hugging Face, then set `HF_TOKEN` in the environment before launching JupyterLab. Use `bfloat16` for Gemma comparisons.

### Model catalog

| Family | Checkpoints |
|---|---|
| Qwen2.5 Instruct | 0.5B, 1.5B, 3B, 7B, 14B, 32B |
| Qwen2.5 base | 7B |
| Qwen3 (hybrid, non-thinking mode) | 0.6B, 1.7B, 4B, 8B, 14B, 32B |
| Qwen3 MoE / 2507 | 30B-A3B, 4B-Instruct-2507, 30B-A3B-Instruct-2507 |
| Gemma 3 IT | 270M, 1B, 4B, 12B, 27B |

Presets include `one`, `hypotheses`, `small_sweep`, `full_ladder`, `large_tier`, `extended_ladder`, `release_pair`, and `moe`. Results from separate sessions merge when the protocol, including precision, matches. Use `bfloat16` throughout a multi-GPU comparison with the 14B–32B tier.

### Run the full H1–H4 evaluation and figures

Set `PHASE = "evaluation"`, `PRESET = "hypotheses"`, `EVAL_ITEMS = 500`, `PRECISION = "bfloat16"`, and `NOVEL_PRESSURE = True` in the notebook. This selects the eight checkpoints documented above. The optional Qwen2.5 14B needs more VRAM at BF16. Set `--ExecutePreprocessor.timeout=14400` if using the terminal Jupyter command for the full run. A restart with the same protocol resumes from completed per-item archives.

To render all nine figures into `docs/figures/`, pass the completed run directory printed by the notebook to the plotting script. The directory for this evaluation is shown below.

```bash
.venv/bin/python scripts/plot_results.py belief_runs/evaluation-bfloat16-4ef8c5b4d54c
```

### Colab

Open the notebook on a GPU runtime and run all cells. Gemma needs accepted terms and an `HF_TOKEN` Colab secret.
