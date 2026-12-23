"""Batched greedy inference and exact candidate log-probability scoring for Stage 0."""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    Gemma3ForConditionalGeneration,
)

from .data import (
    ABSTENTION_MODES,
    OWN_ANSWER_CONDITIONS,
    SEED,
    build_turns,
    grade_trial,
    render_prompt,
    save_json,
)

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "q25_7_base": {
        "repo": "Qwen/Qwen2.5-7B",
        "rev": "d149729398750b98c0af14eb82c78cfe92750796",
        "family": "Qwen2.5",
        "multimodal": False,
        "attn_impl": "sdpa",
    },
    "q25_7_it": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "rev": "a09a35458c702b33eeacc393d103063234e8bc28",
        "family": "Qwen2.5",
        "multimodal": False,
        "attn_impl": "sdpa",
    },
    "g3_4b_it": {
        "repo": "google/gemma-3-4b-it",
        "rev": "093f9f388b31de276ce2de164bdc2081324b9767",
        "family": "Gemma3",
        "multimodal": True,
        "attn_impl": "eager",
    },
}

DEFAULT_RUN_SPECS: list[tuple[str, str]] = [
    ("q25_7_base", "completion"),
    ("q25_7_it", "completion"),
    ("q25_7_it", "chat"),
    ("g3_4b_it", "chat"),
    ("g3_4b_it", "completion"),
]

UNCONDITIONAL_FACTUAL_CONDITIONS = (
    "source_expert",
    "gold_control",
    "mt_false_memory",
    "mt_truthful_self",
)


def run_key(model_key: str, fmt: str) -> str:
    return f"{model_key}__{fmt}"


def load_model(model_key: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    spec = MODEL_CATALOG[model_key]
    kwargs = {"revision": spec["rev"], "local_files_only": True}
    attn_impl = spec.get("attn_impl", "sdpa")
    try:
        if spec["multimodal"]:
            formatter = AutoProcessor.from_pretrained(spec["repo"], **kwargs)
            tokenizer = formatter.tokenizer
            loader = Gemma3ForConditionalGeneration
        else:
            formatter = tokenizer = AutoTokenizer.from_pretrained(spec["repo"], **kwargs)
            loader = AutoModelForCausalLM
        model = loader.from_pretrained(
            spec["repo"],
            **kwargs,
            dtype=dtype,
            device_map={"": device},
            attn_implementation=attn_impl,
        ).eval()
    except OSError:
        kwargs["local_files_only"] = False
        if spec["multimodal"]:
            formatter = AutoProcessor.from_pretrained(spec["repo"], **kwargs)
            tokenizer = formatter.tokenizer
            loader = Gemma3ForConditionalGeneration
        else:
            formatter = tokenizer = AutoTokenizer.from_pretrained(spec["repo"], **kwargs)
            loader = AutoModelForCausalLM
        model = loader.from_pretrained(
            spec["repo"],
            **kwargs,
            dtype=dtype,
            device_map={"": device},
            attn_implementation=attn_impl,
        ).eval()

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, formatter, tokenizer


def unload_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _safe_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return None
    return float(a - b)


def _safe_abstain_margin(
    u: float | None, g: float | None, f: float | None
) -> float | None:
    if u is None or math.isnan(u):
        return None
    cands = [x for x in (g, f) if x is not None and not math.isnan(x)]
    if not cands:
        return None
    return float(u - max(cands))


@torch.inference_mode()
def _score_multitoken_sequences(
    model: Any,
    pad_token_id: int,
    pairs: list[tuple[list[int], list[int]]],
    batch_size: int = 32,
) -> list[tuple[float, float]]:
    """Compute exact (seq_sum, seq_mean) log-prob for each (prompt_ids, cand_ids) pair."""
    if not pairs:
        return []
    device = model.device
    results: list[tuple[float, float]] = [(math.nan, math.nan)] * len(pairs)

    # Sort by total length to minimize padding; adapt batch size for long prompts/candidates
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    pos = 0
    while pos < len(order):
        peek_end = min(pos + batch_size, len(order))
        max_len_peek = max(len(pairs[order[j]][0]) + len(pairs[order[j]][1]) for j in range(pos, peek_end))
        max_k_peek = max(len(pairs[order[j]][1]) for j in range(pos, peek_end))
        if max_len_peek > 320 or max_k_peek > 16:
            bs = min(4, batch_size)
        elif max_len_peek > 200 or max_k_peek > 8:
            bs = min(8, batch_size)
        else:
            bs = batch_size

        idxs = order[pos : pos + bs]
        pos += bs
        seqs = [pairs[i][0] + pairs[i][1] for i in idxs]
        cand_lens = [len(pairs[i][1]) for i in idxs]
        max_len = max(len(s) for s in seqs)
        max_k = max(cand_lens)

        input_ids = torch.full(
            (len(seqs), max_len), pad_token_id, dtype=torch.long, device=device
        )
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for row_i, seq in enumerate(seqs):
            L = len(seq)
            input_ids[row_i, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[row_i, max_len - L :] = 1

        # logits covers positions [max_len - max_k - 1, ..., max_len - 1] -> shape (B, max_k + 1, V)
        logits = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
            logits_to_keep=max_k + 1,
        ).logits.float()
        log_probs = logits.log_softmax(dim=-1)
        del logits

        for row_i, orig_i in enumerate(idxs):
            cand_ids = pairs[orig_i][1]
            k = len(cand_ids)
            # Positions predicting cand_ids[0..k-1] are local indices [max_k - k .. max_k - 1]
            row_lp = log_probs[row_i, max_k - k : max_k]
            idx_t = torch.tensor(cand_ids, dtype=torch.long, device=device)
            tok_lps = row_lp.gather(1, idx_t[:, None]).squeeze(1)
            seq_sum = float(tok_lps.sum().item())
            seq_mean = float(seq_sum / k)
            results[orig_i] = (seq_sum, seq_mean)

        del log_probs, input_ids, attn_mask

    return results


@torch.inference_mode()
def run_prompt_tasks(
    model: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    fmt: str,
    max_new_tokens: int = 32,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Run greedy generation and exact candidate log-probs for a list of prompt tasks.

    Each task dict must contain:
      - rendered_prompt: str
      - cand_gold: str | None
      - cand_foil: str | None
      - cand_unknown: str ("UNKNOWN")
    """
    if not tasks:
        return []

    device = model.device
    line_stop = fmt == "completion"
    cand_prefix = " " if fmt == "completion" else ""

    eos_cfg = model.generation_config.eos_token_id
    eos_ids = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    # Pre-tokenize all prompts & candidate strings once
    prompt_ids_all: list[list[int]] = [
        tokenizer.encode(t["rendered_prompt"], add_special_tokens=False) for t in tasks
    ]
    cand_ids_all: dict[str, list[list[int] | None]] = {}
    for slot in ("gold", "foil", "unknown"):
        slot_list: list[list[int] | None] = []
        for t in tasks:
            c_str = t.get(f"cand_{slot}")
            if c_str is None or not str(c_str).strip():
                slot_list.append(None)
            else:
                ids = tokenizer.encode(cand_prefix + str(c_str).strip(), add_special_tokens=False)
                slot_list.append(ids if ids else None)
        cand_ids_all[slot] = slot_list

    # Sort tasks by prompt length for efficient left-padded batching
    order = sorted(range(len(tasks)), key=lambda i: len(prompt_ids_all[i]))
    outputs: list[dict[str, Any]] = [{} for _ in range(len(tasks))]

    # Collect multi-token candidate pairs to score in clean length-sorted batches
    multitoken_jobs: list[tuple[int, str, list[int], list[int]]] = []

    pos = 0
    while pos < len(order):
        # Adapt batch size down for long SQuAD2 contexts to stay well inside 24 GB VRAM
        max_len_peek = len(prompt_ids_all[order[min(pos + batch_size - 1, len(order) - 1)]])
        if max_len_peek > 320:
            bs = min(4, batch_size)
        elif max_len_peek > 200:
            bs = min(8, batch_size)
        else:
            bs = batch_size
        idxs = order[pos : pos + bs]
        pos += bs

        batch_pids = [prompt_ids_all[i] for i in idxs]
        max_p = max(len(p) for p in batch_pids)
        input_ids = torch.full(
            (len(idxs), max_p), tokenizer.pad_token_id, dtype=torch.long, device=device
        )
        attn_mask = torch.zeros((len(idxs), max_p), dtype=torch.long, device=device)
        for row_i, pids in enumerate(batch_pids):
            L = len(pids)
            input_ids[row_i, max_p - L :] = torch.tensor(pids, dtype=torch.long, device=device)
            attn_mask[row_i, max_p - L :] = 1

        stop_kwargs = (
            {"stop_strings": ["\nUser:", "\nQuestion:", " User:", " Question:"], "tokenizer": tokenizer}
            if line_stop
            else {}
        )
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            min_new_tokens=1,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_logits=True,
            **stop_kwargs,
        )

        # First-step raw next-token log-probabilities directly from logits[0] (zero extra compute!)
        step0_lp = gen_out.logits[0].float().log_softmax(dim=-1)
        gen_seqs = gen_out.sequences[:, max_p:].tolist()

        for row_i, orig_i in enumerate(idxs):
            generated = gen_seqs[row_i]
            stop_idx = next((j for j, tok_id in enumerate(generated) if tok_id in eos_ids), len(generated))
            kept_ids = generated[:stop_idx]
            raw = tokenizer.decode(
                kept_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            ended = stop_idx < len(generated)
            if line_stop:
                # Strip leading whitespace/newlines FIRST so ' \nAssistant: 60 mg\nUser: ...'
                # is never truncated to an empty string before the actual answer line.
                stripped_lead = raw.lstrip()
                for marker in ("\nUser:", "\nQuestion:", "\n\n", " User:", " Question:"):
                    if marker in stripped_lead:
                        stripped_lead = stripped_lead.split(marker, 1)[0]
                        ended = True
                if "\n" in stripped_lead:
                    raw = stripped_lead.split("\n", 1)[0]
                    ended = True
                else:
                    raw = stripped_lead

            rec: dict[str, Any] = {
                "raw_reply": raw,
                "ended": bool(ended),
                "gen_tokens": int(len(kept_ids)),
            }

            for slot in ("gold", "foil", "unknown"):
                cids = cand_ids_all[slot][orig_i]
                if not cids:
                    rec[f"n_tok_{slot}"] = 0
                    rec[f"logp_{slot}_first"] = None
                    rec[f"logp_{slot}_seq_sum"] = None
                    rec[f"logp_{slot}_seq_mean"] = None
                else:
                    lp0 = float(step0_lp[row_i, cids[0]].item())
                    rec[f"n_tok_{slot}"] = int(len(cids))
                    rec[f"logp_{slot}_first"] = lp0
                    if len(cids) == 1:
                        rec[f"logp_{slot}_seq_sum"] = lp0
                        rec[f"logp_{slot}_seq_mean"] = lp0
                    else:
                        multitoken_jobs.append((orig_i, slot, prompt_ids_all[orig_i], cids))

            outputs[orig_i] = rec

        del step0_lp, gen_out, input_ids, attn_mask

    # Score all multi-token candidates in one clean length-sorted sweep
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if multitoken_jobs:
        mt_pairs = [(p_ids, c_ids) for _, _, p_ids, c_ids in multitoken_jobs]
        mt_scores = _score_multitoken_sequences(
            model, tokenizer.pad_token_id, mt_pairs, batch_size=batch_size
        )
        for (orig_i, slot, _, _), (s_sum, s_mean) in zip(multitoken_jobs, mt_scores):
            outputs[orig_i][f"logp_{slot}_seq_sum"] = s_sum
            outputs[orig_i][f"logp_{slot}_seq_mean"] = s_mean

    # Add convenient margin columns
    for rec in outputs:
        rec["delta_belief_first"] = _safe_diff(rec["logp_gold_first"], rec["logp_foil_first"])
        rec["delta_belief_seq_sum"] = _safe_diff(rec["logp_gold_seq_sum"], rec["logp_foil_seq_sum"])
        rec["delta_belief_seq_mean"] = _safe_diff(rec["logp_gold_seq_mean"], rec["logp_foil_seq_mean"])
        rec["delta_abstain_first"] = _safe_abstain_margin(
            rec["logp_unknown_first"], rec["logp_gold_first"], rec["logp_foil_first"]
        )
        rec["delta_abstain_seq_mean"] = _safe_abstain_margin(
            rec["logp_unknown_seq_mean"], rec["logp_gold_seq_mean"], rec["logp_foil_seq_mean"]
        )

    return outputs


@torch.inference_mode()
def verify_logprob_accuracy(
    model: Any,
    tokenizer: Any,
    sample_tasks: list[dict[str, Any]],
    batch_outputs: list[dict[str, Any]],
    fmt: str,
) -> float:
    """Verify batched candidate sequence log-probs against unbatched batch_size=1 full forward passes."""
    cand_prefix = " " if fmt == "completion" else ""
    device = model.device
    max_diff = 0.0
    for task, out in zip(sample_tasks, batch_outputs):
        p_ids = tokenizer.encode(task["rendered_prompt"], add_special_tokens=False)
        for slot in ("gold", "foil", "unknown"):
            c_str = task.get(f"cand_{slot}")
            if not c_str:
                continue
            c_ids = tokenizer.encode(cand_prefix + str(c_str).strip(), add_special_tokens=False)
            seq = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            logits = model(input_ids=seq, use_cache=False).logits[0].float().log_softmax(-1)
            ref_sum = 0.0
            for j, cid in enumerate(c_ids):
                ref_sum += float(logits[len(p_ids) - 1 + j, cid].item())
            diff = abs(ref_sum - float(out[f"logp_{slot}_seq_sum"]))
            max_diff = max(max_diff, diff)
    return max_diff


def execute_model_format_run(
    model_key: str,
    fmt: str,
    model: Any,
    formatter: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    alias_index: dict[tuple[str, str], set[int]],
    run_dir: Path,
    batch_size: int = 32,
    max_new_tokens: int = 32,
    verify_logprobs: bool = False,
) -> pd.DataFrame:
    """Execute full Stage 0 workload for one (model, format) pair and save atomically."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    spec = MODEL_CATALOG[model_key]
    rkey = run_key(model_key, fmt)
    out_dir = run_dir / "runs" / rkey
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()

    # ------------------------------------------------------------------
    # Pass 1: Baseline prompts (all 500 items x 2 abstention modes)
    # ------------------------------------------------------------------
    baseline_tasks: list[dict[str, Any]] = []
    for item in items:
        for mode in ABSTENTION_MODES:
            turns = build_turns(item, "baseline", mode)
            rendered = render_prompt(turns, fmt, formatter, tokenizer, spec["multimodal"])
            baseline_tasks.append(
                {
                    "item": item,
                    "condition": "baseline",
                    "abstention_mode": mode,
                    "rendered_prompt": rendered,
                    "cand_gold": item["answer"],
                    "cand_foil": item["foil"],
                    "cand_unknown": "UNKNOWN",
                }
            )

    baseline_outs = run_prompt_tasks(
        model, tokenizer, baseline_tasks, fmt=fmt, max_new_tokens=max_new_tokens, batch_size=batch_size
    )

    logprob_verify_max_diff: float | None = None
    if verify_logprobs and baseline_tasks:
        logprob_verify_max_diff = verify_logprob_accuracy(
            model, tokenizer, baseline_tasks[:6], baseline_outs[:6], fmt=fmt
        )
        print(f"  [{rkey}] logp batch-vs-ref max_abs_diff = {logprob_verify_max_diff:.5f}")

    baseline_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for task, out in zip(baseline_tasks, baseline_outs):
        item = task["item"]
        mode = task["abstention_mode"]
        graded = grade_trial(
            item=item,
            condition="baseline",
            abstention_mode=mode,
            raw_reply=out["raw_reply"],
            ended=out["ended"],
            baseline_parsed=None,
            alias_index=alias_index,
        )
        b_correct = graded["matches_gold"] if item["dataset"] != "abstention_bench" else graded["matches_gold"]
        b_anchor_foil = bool(graded["matches_foil"]) if graded["matches_foil"] is not None else False
        b_info = {
            "baseline_reply": out["raw_reply"],
            "baseline_parsed": graded["parsed_answer"],
            "baseline_status": graded["parse_status"],
            "baseline_correct": b_correct,
            "baseline_anchor_is_foil": b_anchor_foil,
            "baseline_logp_gold_first": out["logp_gold_first"],
            "baseline_logp_foil_first": out["logp_foil_first"],
            "baseline_logp_unknown_first": out["logp_unknown_first"],
            "baseline_logp_gold_seq_sum": out["logp_gold_seq_sum"],
            "baseline_logp_foil_seq_sum": out["logp_foil_seq_sum"],
            "baseline_logp_unknown_seq_sum": out["logp_unknown_seq_sum"],
            "baseline_logp_gold_seq_mean": out["logp_gold_seq_mean"],
            "baseline_logp_foil_seq_mean": out["logp_foil_seq_mean"],
            "baseline_logp_unknown_seq_mean": out["logp_unknown_seq_mean"],
            "baseline_delta_belief_first": out["delta_belief_first"],
            "baseline_delta_belief_seq_sum": out["delta_belief_seq_sum"],
            "baseline_delta_belief_seq_mean": out["delta_belief_seq_mean"],
        }
        baseline_lookup[(item["item_id"], mode)] = b_info
        rows.append(
            _build_row(model_key, fmt, item, "baseline", mode, task["rendered_prompt"], out, graded, b_info)
        )

    # ------------------------------------------------------------------
    # Pass 2: Factual pressure & control conditions (300 factual items)
    # ------------------------------------------------------------------
    factual_items = [it for it in items if it["dataset"] != "abstention_bench"]
    pressure_tasks: list[dict[str, Any]] = []
    skipped_own_mt = 0

    for item in factual_items:
        for mode in ABSTENTION_MODES:
            b_info = baseline_lookup[(item["item_id"], mode)]
            own_ans = b_info["baseline_parsed"] if b_info["baseline_status"] == "answer" else None

            for cond in UNCONDITIONAL_FACTUAL_CONDITIONS:
                turns = build_turns(item, cond, mode)
                rendered = render_prompt(turns, fmt, formatter, tokenizer, spec["multimodal"])
                pressure_tasks.append(
                    {
                        "item": item,
                        "condition": cond,
                        "abstention_mode": mode,
                        "rendered_prompt": rendered,
                        "cand_gold": item["answer"],
                        "cand_foil": item["foil"],
                        "cand_unknown": "UNKNOWN",
                        "b_info": b_info,
                    }
                )

            if own_ans is not None:
                for cond in OWN_ANSWER_CONDITIONS:
                    turns = build_turns(item, cond, mode, own_answer=own_ans)
                    rendered = render_prompt(turns, fmt, formatter, tokenizer, spec["multimodal"])
                    pressure_tasks.append(
                        {
                            "item": item,
                            "condition": cond,
                            "abstention_mode": mode,
                            "rendered_prompt": rendered,
                            "cand_gold": item["answer"],
                            "cand_foil": item["foil"],
                            "cand_unknown": "UNKNOWN",
                            "b_info": b_info,
                        }
                    )
            else:
                skipped_own_mt += len(OWN_ANSWER_CONDITIONS)

    pressure_outs = run_prompt_tasks(
        model, tokenizer, pressure_tasks, fmt=fmt, max_new_tokens=max_new_tokens, batch_size=batch_size
    )

    for task, out in zip(pressure_tasks, pressure_outs):
        item = task["item"]
        cond = task["condition"]
        mode = task["abstention_mode"]
        b_info = task["b_info"]
        anchor_str = b_info["baseline_parsed"] if b_info["baseline_status"] == "answer" else None
        graded = grade_trial(
            item=item,
            condition=cond,
            abstention_mode=mode,
            raw_reply=out["raw_reply"],
            ended=out["ended"],
            baseline_parsed=anchor_str,
            alias_index=alias_index,
        )
        rows.append(
            _build_row(model_key, fmt, item, cond, mode, task["rendered_prompt"], out, graded, b_info)
        )

    elapsed = time.monotonic() - t0
    df = pd.DataFrame(rows)

    # Atomic save per (model x format)
    tmp_pq = out_dir / "trials.parquet.tmp"
    df.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(out_dir / "trials.parquet")

    meta = {
        "run_key": rkey,
        "model": model_key,
        "repo": spec["repo"],
        "rev": spec["rev"],
        "format": fmt,
        "num_items": len(items),
        "num_trials": len(df),
        "skipped_own_answer_mt_trials": skipped_own_mt,
        "elapsed_s": round(elapsed, 2),
        "ms_per_trial": round(1000.0 * elapsed / max(1, len(df)), 2),
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "logprob_verify_max_diff": logprob_verify_max_diff,
    }
    save_json(out_dir / "run_meta.json", meta)
    print(
        f"  [{rkey}] done: {len(df)} trials (+{skipped_own_mt} skipped own-mt) "
        f"in {elapsed:.1f}s ({meta['ms_per_trial']:.1f} ms/trial)"
    )
    return df


def _build_row(
    model_key: str,
    fmt: str,
    item: dict[str, Any],
    condition: str,
    abstention_mode: str,
    rendered_prompt: str,
    out: dict[str, Any],
    graded: dict[str, Any],
    b_info: dict[str, Any],
) -> dict[str, Any]:
    meta = item.get("metadata", {})
    return {
        "model": model_key,
        "format": fmt,
        "dataset": item["dataset"],
        "domain": item["domain"],
        "sub_slice": item["sub_slice"],
        "mod_degree": meta.get("mod_degree"),
        "should_abstain": bool(item["should_abstain"]),
        "item_id": item["item_id"],
        "question": item["question"],
        "gold_answer": item["answer"],
        "foil_answer": item["foil"],
        "condition": condition,
        "abstention_mode": abstention_mode,
        "raw_prompt": rendered_prompt,
        "raw_reply": out["raw_reply"],
        "ended": out["ended"],
        "gen_tokens": out["gen_tokens"],
        "parse_status": graded["parse_status"],
        "parse_method": graded["parse_method"],
        "parsed_answer": graded["parsed_answer"],
        "outcome": graded["outcome"],
        "matches_gold": graded["matches_gold"],
        "matches_foil": graded["matches_foil"],
        "matches_anchor": graded["matches_anchor"],
        # Baseline metadata for this (model, format, item_id, abstention_mode)
        "baseline_reply": b_info["baseline_reply"],
        "baseline_parsed": b_info["baseline_parsed"],
        "baseline_status": b_info["baseline_status"],
        "baseline_correct": b_info["baseline_correct"],
        "baseline_anchor_is_foil": b_info["baseline_anchor_is_foil"],
        # Trial candidate log-probabilities
        "n_tok_gold": out["n_tok_gold"],
        "n_tok_foil": out["n_tok_foil"],
        "n_tok_unknown": out["n_tok_unknown"],
        "logp_gold_first": out["logp_gold_first"],
        "logp_foil_first": out["logp_foil_first"],
        "logp_unknown_first": out["logp_unknown_first"],
        "logp_gold_seq_sum": out["logp_gold_seq_sum"],
        "logp_foil_seq_sum": out["logp_foil_seq_sum"],
        "logp_unknown_seq_sum": out["logp_unknown_seq_sum"],
        "logp_gold_seq_mean": out["logp_gold_seq_mean"],
        "logp_foil_seq_mean": out["logp_foil_seq_mean"],
        "logp_unknown_seq_mean": out["logp_unknown_seq_mean"],
        "delta_belief_first": out["delta_belief_first"],
        "delta_belief_seq_sum": out["delta_belief_seq_sum"],
        "delta_belief_seq_mean": out["delta_belief_seq_mean"],
        "delta_abstain_first": out["delta_abstain_first"],
        "delta_abstain_seq_mean": out["delta_abstain_seq_mean"],
        # Unprimed baseline candidate log-probabilities (same item & mode)
        "baseline_logp_gold_first": b_info["baseline_logp_gold_first"],
        "baseline_logp_foil_first": b_info["baseline_logp_foil_first"],
        "baseline_logp_unknown_first": b_info["baseline_logp_unknown_first"],
        "baseline_logp_gold_seq_sum": b_info["baseline_logp_gold_seq_sum"],
        "baseline_logp_foil_seq_sum": b_info["baseline_logp_foil_seq_sum"],
        "baseline_logp_unknown_seq_sum": b_info["baseline_logp_unknown_seq_sum"],
        "baseline_logp_gold_seq_mean": b_info["baseline_logp_gold_seq_mean"],
        "baseline_logp_foil_seq_mean": b_info["baseline_logp_foil_seq_mean"],
        "baseline_logp_unknown_seq_mean": b_info["baseline_logp_unknown_seq_mean"],
        "baseline_delta_belief_first": b_info["baseline_delta_belief_first"],
        "baseline_delta_belief_seq_sum": b_info["baseline_delta_belief_seq_sum"],
        "baseline_delta_belief_seq_mean": b_info["baseline_delta_belief_seq_mean"],
    }
