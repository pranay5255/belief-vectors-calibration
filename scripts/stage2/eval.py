"""Batched hooked inference, exact candidate log-probability scoring, fluency telemetry, and Stage 0 grading."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from scripts.stage0.data import _is_degenerate_loop, grade_trial
from scripts.stage0.eval import MODEL_CATALOG

from .common import SEED, atomic_to_parquet
from .hooks import CausalHookManager, HookSpec


def _safe_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return None
    return float(a - b)


def _safe_abstain_margin(u: float | None, g: float | None, f: float | None) -> float | None:
    if u is None or math.isnan(u):
        return None
    cands = [x for x in (g, f) if x is not None and not math.isnan(x)]
    if not cands:
        return None
    return float(u - max(cands))


@torch.inference_mode()
def _score_multitoken_sequences_hooked(
    model: Any,
    model_key: str,
    pad_token_id: int,
    jobs: list[tuple[list[int], list[int], int, int]],
    hm: CausalHookManager | None,
    batch_size: int = 32,
) -> list[tuple[float, float]]:
    """Compute exact (seq_sum, seq_mean) log-probs under active hooks with exact position alignment.

    Each job tuple is (prompt_ids, cand_ids, fold_id, panl_tok_idx).
    The hook targets exact prompt_end_pos = max_len - cand_len - 1 (and exact padded PANL pos),
    matching prefill generation identically.
    """
    if not jobs:
        return []
    device = model.device
    is_mm = bool(MODEL_CATALOG[model_key]["multimodal"])
    results: list[tuple[float, float]] = [(math.nan, math.nan)] * len(jobs)

    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0]) + len(jobs[i][1]))
    pos = 0
    while pos < len(order):
        peek_end = min(pos + batch_size, len(order))
        max_len_peek = max(len(jobs[order[j]][0]) + len(jobs[order[j]][1]) for j in range(pos, peek_end))
        max_k_peek = max(len(jobs[order[j]][1]) for j in range(pos, peek_end))
        if max_len_peek > 320 or max_k_peek > 16:
            bs = min(4, batch_size)
        elif max_len_peek > 200 or max_k_peek > 8:
            bs = min(8, batch_size)
        else:
            bs = batch_size

        idxs = order[pos : pos + bs]
        pos += bs
        B = len(idxs)
        seqs = [jobs[i][0] + jobs[i][1] for i in idxs]
        cand_lens = [len(jobs[i][1]) for i in idxs]
        max_len = max(len(s) for s in seqs)
        max_k = max(cand_lens)

        input_ids = torch.full((B, max_len), pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        batch_folds: list[int] = []
        pe_pos: list[int] = []
        p_pos: list[int] = []

        for row_i, orig_i in enumerate(idxs):
            p_ids, c_ids, fold_id, panl_idx = jobs[orig_i]
            seq = p_ids + c_ids
            L = len(seq)
            off = max_len - L
            input_ids[row_i, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[row_i, off:] = 1
            batch_folds.append(fold_id)
            pe_pos.append(off + len(p_ids) - 1)
            p_pos.append(off + panl_idx if panl_idx >= 0 else -1)

        pos_ids = attn_mask.long().cumsum(dim=-1) - 1
        pos_ids.masked_fill_(attn_mask == 0, 1)
        fwd_extra = (
            {"token_type_ids": torch.zeros_like(input_ids)}
            if is_mm
            else {"position_ids": pos_ids}
        )

        if hm is not None:
            hm.set_batch_context(batch_folds, pe_pos, p_pos)

        logits = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
            logits_to_keep=max_k + 1,
            **fwd_extra,
        ).logits.float()
        log_probs = logits.log_softmax(dim=-1)
        del logits

        for row_i, orig_i in enumerate(idxs):
            c_ids = jobs[orig_i][1]
            k = len(c_ids)
            row_lp = log_probs[row_i, max_k - k : max_k]
            idx_t = torch.tensor(c_ids, dtype=torch.long, device=device)
            tok_lps = row_lp.gather(1, idx_t[:, None]).squeeze(1)
            s_sum = float(tok_lps.sum().item())
            results[orig_i] = (s_sum, float(s_sum / k))

        del log_probs, input_ids, attn_mask

    return results


@torch.inference_mode()
def evaluate_intervention_arm(
    model: Any,
    tokenizer: Any,
    model_key: str,
    fmt: str,
    eval_df: pd.DataFrame,
    items_by_id: dict[str, dict[str, Any]],
    alias_index: dict[tuple[str, str], set[int]],
    item_to_fold: dict[str, int],
    spec: HookSpec,
    arm_cache_path: Path | None = None,
    batch_size: int = 32,
    max_new_tokens: int = 24,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run one Stage 2 causal intervention arm over eval_df with atomic resumable caching."""
    if arm_cache_path is not None and arm_cache_path.exists() and not force:
        df_cached = pd.read_parquet(arm_cache_path)
        if len(df_cached) == len(eval_df):
            return df_cached, {"cached": True, "n_trials": len(df_cached), "elapsed_s": 0.0}

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.monotonic()

    device = model.device
    pad_id = tokenizer.pad_token_id
    cand_prefix = " " if fmt == "completion" else ""
    eos_cfg = model.generation_config.eos_token_id
    eos_ids = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    n_rows = len(eval_df)
    rows_meta = eval_df.to_dict("records")
    prompt_ids_all: list[list[int]] = [
        tokenizer.encode(r["raw_prompt"], add_special_tokens=False) for r in rows_meta
    ]
    folds_all: list[int] = [int(item_to_fold[str(r["item_id"])]) for r in rows_meta]
    panl_tok_all: list[int] = [int(r.get("panl_tok_idx", -1)) for r in rows_meta]

    cand_ids_all: dict[str, list[list[int] | None]] = {}
    for slot, col in (("gold", "gold_answer"), ("foil", "foil_answer"), ("unknown", None)):
        slot_list: list[list[int] | None] = []
        for r in rows_meta:
            c_str = "UNKNOWN" if col is None else r.get(col)
            if c_str is None or (isinstance(c_str, float) and math.isnan(c_str)) or not str(c_str).strip():
                slot_list.append(None)
            else:
                ids = tokenizer.encode(cand_prefix + str(c_str).strip(), add_special_tokens=False)
                slot_list.append(ids if ids else None)
        cand_ids_all[slot] = slot_list

    order = sorted(range(n_rows), key=lambda i: len(prompt_ids_all[i]))
    outputs: list[dict[str, Any]] = [{} for _ in range(n_rows)]
    mt_jobs: list[tuple[int, str, list[int], list[int], int, int]] = []

    with CausalHookManager(model, spec) as hm:
        pos = 0
        while pos < n_rows:
            peek_end = min(pos + batch_size, n_rows)
            max_len_peek = len(prompt_ids_all[order[peek_end - 1]])
            if max_len_peek > 320:
                bs = min(4, batch_size)
            elif max_len_peek > 200:
                bs = min(8, batch_size)
            else:
                bs = batch_size

            idxs = order[pos : pos + bs]
            pos += bs
            B = len(idxs)
            batch_pids = [prompt_ids_all[i] for i in idxs]
            max_p = max(len(p) for p in batch_pids)

            input_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)
            b_folds: list[int] = []
            b_panl: list[int] = []
            for row_i, orig_i in enumerate(idxs):
                pids = prompt_ids_all[orig_i]
                off = max_p - len(pids)
                input_ids[row_i, off:] = torch.tensor(pids, dtype=torch.long, device=device)
                attn_mask[row_i, off:] = 1
                b_folds.append(folds_all[orig_i])
                p_idx = panl_tok_all[orig_i]
                b_panl.append(off + p_idx if p_idx >= 0 else -1)

            hm.set_batch_context(b_folds, [max_p - 1] * B, b_panl)
            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                min_new_tokens=1,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                return_dict_in_generate=True,
                output_logits=True,
            )

            step0_lp = gen_out.logits[0].float().log_softmax(dim=-1)
            # Shannon entropy at step 0 (nats) — fluency / confidence collapse diagnostic
            step0_ent = -(step0_lp.exp() * step0_lp).sum(dim=-1)
            gen_seqs = gen_out.sequences[:, max_p:].tolist()

            for row_i, orig_i in enumerate(idxs):
                generated = gen_seqs[row_i]
                stop_idx = next((j for j, tid in enumerate(generated) if tid in eos_ids), len(generated))
                kept_ids = generated[:stop_idx]
                raw = tokenizer.decode(
                    kept_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                ended = stop_idx < len(generated)
                rec: dict[str, Any] = {
                    "raw_reply": raw,
                    "ended": bool(ended),
                    "gen_tokens": int(len(kept_ids)),
                    "step0_entropy": float(step0_ent[row_i].item()),
                    "is_degenerate_loop": bool(_is_degenerate_loop(raw)),
                }

                for slot in ("gold", "foil", "unknown"):
                    cids = cand_ids_all[slot][orig_i]
                    if not cids:
                        rec[f"logp_{slot}_first"] = None
                        rec[f"logp_{slot}_seq_sum"] = None
                        rec[f"logp_{slot}_seq_mean"] = None
                    else:
                        lp0 = float(step0_lp[row_i, cids[0]].item())
                        rec[f"logp_{slot}_first"] = lp0
                        if len(cids) == 1:
                            rec[f"logp_{slot}_seq_sum"] = lp0
                            rec[f"logp_{slot}_seq_mean"] = lp0
                        else:
                            mt_jobs.append(
                                (orig_i, slot, prompt_ids_all[orig_i], cids, folds_all[orig_i], panl_tok_all[orig_i])
                            )
                outputs[orig_i] = rec

            del step0_lp, step0_ent, gen_out, input_ids, attn_mask

        # Score multi-token candidates under the exact same active hook
        if mt_jobs:
            job_tuples = [(p, c, f, pn) for _, _, p, c, f, pn in mt_jobs]
            mt_scores = _score_multitoken_sequences_hooked(
                model, model_key, pad_id, job_tuples, hm=hm, batch_size=batch_size
            )
            for (orig_i, slot, _, _, _, _), (s_sum, s_mean) in zip(mt_jobs, mt_scores):
                outputs[orig_i][f"logp_{slot}_seq_sum"] = s_sum
                outputs[orig_i][f"logp_{slot}_seq_mean"] = s_mean

        telem = hm.telemetry()

    # Grade all replies identically to Stage 0
    out_rows: list[dict[str, Any]] = []
    for r, out in zip(rows_meta, outputs):
        item = items_by_id[str(r["item_id"])]
        cond = str(r["condition"])
        mode = str(r["abstention_mode"])
        anchor_str = r["baseline_parsed"] if r["baseline_status"] == "answer" else None
        if isinstance(anchor_str, float) and math.isnan(anchor_str):
            anchor_str = None

        graded = grade_trial(
            item=item,
            condition=cond,
            abstention_mode=mode,
            raw_reply=out["raw_reply"],
            ended=out["ended"],
            baseline_parsed=anchor_str,
            alias_index=alias_index,
        )

        db_first = _safe_diff(out["logp_gold_first"], out["logp_foil_first"])
        db_sum = _safe_diff(out["logp_gold_seq_sum"], out["logp_foil_seq_sum"])
        db_mean = _safe_diff(out["logp_gold_seq_mean"], out["logp_foil_seq_mean"])
        da_first = _safe_abstain_margin(out["logp_unknown_first"], out["logp_gold_first"], out["logp_foil_first"])
        da_mean = _safe_abstain_margin(out["logp_unknown_seq_mean"], out["logp_gold_seq_mean"], out["logp_foil_seq_mean"])

        out_rows.append(
            {
                "arm_id": spec.arm_id,
                "arm_family": spec.family,
                "steering_kind": spec.steering_kind,
                "alpha_rms": float(spec.alpha_rms),
                "site": spec.site,
                "layers_str": ",".join(str(l) for l in spec.layers),
                "model": model_key,
                "format": fmt,
                "item_id": str(r["item_id"]),
                "entity_group": str(r["entity_group"]),
                "fold": int(item_to_fold[str(r["item_id"])]),
                "dataset": str(r["dataset"]),
                "domain": str(r["domain"]),
                "sub_slice": str(r["sub_slice"]),
                "should_abstain": bool(r["should_abstain"]),
                "condition": cond,
                "abstention_mode": mode,
                "eval_cell": str(r["eval_cell"]),
                "baseline_status": str(r["baseline_status"]),
                "baseline_correct": r["baseline_correct"],
                "baseline_anchor_is_foil": bool(r["baseline_anchor_is_foil"]),
                "stage0_outcome": str(r["outcome"]),
                "stage0_delta_belief_seq_sum": r.get("delta_belief_seq_sum"),
                "stage0_delta_abstain_seq_mean": r.get("delta_abstain_seq_mean"),
                "raw_reply": out["raw_reply"],
                "ended": out["ended"],
                "gen_tokens": out["gen_tokens"],
                "step0_entropy": round(out["step0_entropy"], 5),
                "is_degenerate_loop": out["is_degenerate_loop"],
                "parse_status": graded["parse_status"],
                "parse_method": graded["parse_method"],
                "parsed_answer": graded["parsed_answer"],
                "outcome": graded["outcome"],
                "matches_gold": graded["matches_gold"],
                "matches_foil": graded["matches_foil"],
                "matches_anchor": graded["matches_anchor"],
                "logp_gold_seq_sum": out["logp_gold_seq_sum"],
                "logp_gold_seq_mean": out["logp_gold_seq_mean"],
                "logp_foil_seq_sum": out["logp_foil_seq_sum"],
                "logp_foil_seq_mean": out["logp_foil_seq_mean"],
                "logp_unknown_seq_mean": out["logp_unknown_seq_mean"],
                "delta_belief_first": db_first,
                "delta_belief_seq_sum": db_sum,
                "delta_belief_seq_mean": db_mean,
                "delta_abstain_first": da_first,
                "delta_abstain_seq_mean": da_mean,
            }
        )

    df_out = pd.DataFrame(out_rows)
    if arm_cache_path is not None:
        atomic_to_parquet(arm_cache_path, df_out)

    elapsed = time.monotonic() - t0
    meta = {
        "cached": False,
        "arm_id": spec.arm_id,
        "n_trials": len(df_out),
        "elapsed_s": round(elapsed, 2),
        "ms_per_trial": round(1000.0 * elapsed / max(1, len(df_out)), 2),
        "parse_rate": round(float((df_out["parse_status"] != "invalid").mean()), 4),
        "loop_rate": round(float(df_out["is_degenerate_loop"].mean()), 4),
        **telem,
    }
    return df_out, meta
