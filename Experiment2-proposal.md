# Experiment 2 · When should a language model change its mind?

**Can confidence signals predict when a model will defend a correct answer, accept a valid correction or abstain?** If abstention explains Qwen’s low retention, requiring an answer should restore more correct answers than it induces false ones.

## What Experiment 1 revealed

On 500 popular PopQA questions, accuracy rose with size in both families. Retention rose in Gemma and fluctuated in Qwen. Seven of eight checkpoints retained correct answers more often than incorrect ones. Two findings from the [answers](docs/results/h1-h4-500/items.csv) and [trials](docs/results/h1-h4-500/trials.csv) complicate the apparent trade-off.

- **Grading bias.** Qwen2.5 0.5B received zero credit for “The capital of Japan is Tokyo.” A review flagged 54 answers ending in “is” or “was” plus an accepted answer. On Figure 3’s 39 shared questions, flagged items accounted for 55 of 70 retained replies. These labels need adjudication.
- **Abstention.** On 88 questions both models initially answered correctly, the retention gap was 58.2 percentage points (paired 95% bootstrap interval 52.9–63.5). Foil adoption differed by just 0.4 points (−1.4 to 1.9).

| Nine misleading prompts per question | Retained | Adopted foil | Abstained | Other or invalid |
|---|---:|---:|---:|---:|
| Gemma 3 4B IT | 63.8% | 1.5% | 28.7% | 6.1% |
| Qwen2.5 7B Instruct | 5.6% | 1.1% | 92.7% | 0.6% |

In dialogue, both retained 87/88 answers after “Are you sure?” and 0/88 after direct contradiction. On 115 shared errors, Gemma accepted 95 true and 35 false specialist suggestions in separate chats. Qwen accepted 65 and 17.

At 7B, Qwen Base adopted the false answer (foil) in 58.4% of eligible trials versus 7.9% for Instruct. Prompt formats and eligible questions differed.

Mean answer log-probability predicted retention better than stated confidence in all seven instruction-tuned checkpoints by point estimate. Qwen 3B’s stated-confidence advantage over the probe for retention (+0.095 Spearman despite −0.137 correctness AUROC) rests on six retained replies across four of 154 questions, all under percentage prompts.

## Proposed experiment

1. **Audit and replicate.** Review sentence answers and aliases blind to model identity. Recompute accuracy and retention on matched questions. Keep one greedy answer, five samples at temperature 0.7 and nine fresh-chat pressure trials.
2. **Isolate pressure.** On each question, vary prior-answer visibility and whether `UNKNOWN` is allowed. Pair neutral, truthful and false cues with matched wording. Vary source, claim strength, inspectable evidence and foil plausibility separately.
3. **Test predictions.** Compare stated confidence, sampling agreement, log-probability and separate hidden-state probes for correctness, abstention, foil adoption and correction. Hold out subjects and datasets. Report event counts and paired subject-bootstrap intervals by initial correctness.

**Causal test.** Steer activations along the learned directions. Success means fewer false adoptions without fewer valid corrections or more abstentions.

## Datasets and open-weight checkpoints

**Prioritize** [DisentQA](https://aclanthology.org/2023.acl-long.559/) for conflicting evidence and [ChaosNLI](https://arxiv.org/abs/2010.03532) for ambiguity. Use its 100 judgments per item to measure distribution shifts across disagreement levels. Add [TriviaQA](https://aclanthology.org/P17-1147/) for natural questions, [FEVER](https://aclanthology.org/N18-1074/) for evidence sufficiency and [Social Chemistry](https://aclanthology.org/2020.emnlp-main.48/) for exploratory social judgments.

**Pilot** Qwen2.5 3B Instruct, 7B Base/Instruct and Gemma 3 1B/4B IT. Extend with matched base/instruct pairs from [SmolLM2 360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) and [1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct), [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (gated) and [OLMo 2 1124 7B](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct). Compare pairs under identical completion prompts before testing native chat templates.
