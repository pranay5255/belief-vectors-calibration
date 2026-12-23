"""Read-only residual-stream activation caching and exact layer-wise logit-lens extraction."""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from scripts.stage0.eval import MODEL_CATALOG, run_key

from .common import (
    MULTI_TURN_CONDITIONS,
    SEED,
    analyze_candidate_tokens,
    atomic_to_parquet,
    atomic_torch_save,
    filter_stage1_trials,
    find_panl_index,
    get_backbone_modules,
    get_single_digit_token_ids,
    get_space_token_id,
    save_json,
)


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _safe_abstain_margin_arr(
    u: np.ndarray, g: np.ndarray, f: np.ndarray
) -> np.ndarray:
    """Compute u - max(g, f) elementwise, handling NaNs cleanly (e.g. AbstentionBench)."""
    both_valid = np.isfinite(g) & np.isfinite(f)
    only_g = np.isfinite(g) & ~np.isfinite(f)
    only_f = ~np.isfinite(g) & np.isfinite(f)
    best = np.full_like(u, np.nan)
    best[both_valid] = np.maximum(g[both_valid], f[both_valid])
    best[only_g] = g[only_g]
    best[only_f] = f[only_f]
    return u - best


@torch.inference_mode()
def cache_model_format_run(
    model_key: str,
    fmt: str,
    model: Any,
    tokenizer: Any,
    df_trials: pd.DataFrame,
    entity_group_map: dict[str, str],
    out_dir: Path,
    batch_size: int = 24,
    include_ablations: bool = True,
    include_ab_fc: bool = False,
    smoke_item_ids: set[str] | None = None,
    verify_all_batches: bool = False,
    cache_dtype: torch.dtype = torch.float16,
) -> Path:
    """Run read-only cached forward pass + layer-wise logit-lens for one (model, format) pair.

    Outputs saved atomically under `<out_dir>/activations/<model>__<format>/`:
      - h_last.pt: float16 tensor (N, L+1, d)
      - h_panl.pt: float16 tensor (N_mt, L+1, d)
      - logit_lens.pt: dict of float32 tensors (N, L+1) + bool top1_is_unknown
      - trial_index.parquet: exact per-row metadata and PANL / divergence audit fields
      - cache_meta.json: verification diagnostics, VRAM, disk usage, timing
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    rkey = run_key(model_key, fmt)
    act_dir = out_dir / "activations" / rkey
    act_dir.mkdir(parents=True, exist_ok=True)

    sub = filter_stage1_trials(
        df_trials=df_trials,
        model_key=model_key,
        fmt=fmt,
        include_ablations=include_ablations,
        include_ab_fc=include_ab_fc,
        smoke_item_ids=smoke_item_ids,
    )
    if len(sub) == 0:
        raise RuntimeError(f"No trials selected for {rkey}")

    layers, final_norm, lm_head, num_layers, hidden_size = get_backbone_modules(model)
    n_layers_total = num_layers + 1  # l = 0 (embedding output / layer 0 input) .. L (post-layer L-1, pre-final-norm)
    device = model.device
    model_dtype = next(lm_head.parameters()).dtype
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None

    digit_ids = get_single_digit_token_ids(tokenizer)
    digit_ids_t = torch.tensor(digit_ids, dtype=torch.long, device=device)
    space_tok_id = get_space_token_id(tokenizer) if fmt == "completion" else None

    # ------------------------------------------------------------------
    # Pre-tokenize prompts, locate & audit PANL, analyze candidate divergence
    # ------------------------------------------------------------------
    n_trials = len(sub)
    prompt_ids_all: list[list[int]] = []
    panl_tok_indices: list[int] = []
    panl_row_indices: list[int] = []
    panl_tok_strs: list[str | None] = []
    panl_next_strs: list[str | None] = []
    cand_info_all: list[dict[str, Any]] = []
    mt_counter = 0

    for row in sub.itertuples(index=False):
        pids = tokenizer.encode(row.raw_prompt, add_special_tokens=False)
        prompt_ids_all.append(pids)

        if row.condition in MULTI_TURN_CONDITIONS:
            p_idx, p_str, p_next = find_panl_index(
                row.raw_prompt, pids, tokenizer, model_key, fmt
            )
            panl_tok_indices.append(p_idx)
            panl_row_indices.append(mt_counter)
            panl_tok_strs.append(p_str)
            panl_next_strs.append(p_next)
            mt_counter += 1
        else:
            panl_tok_indices.append(-1)
            panl_row_indices.append(-1)
            panl_tok_strs.append(None)
            panl_next_strs.append(None)

        cinfo = analyze_candidate_tokens(row.gold_answer, row.foil_answer, tokenizer, fmt)
        cand_info_all.append(cinfo)

    n_mt = mt_counter

    # Pre-allocate CPU activation caches and logit-lens arrays
    h_last_cpu = torch.empty((n_trials, n_layers_total, hidden_size), dtype=cache_dtype)
    h_panl_cpu = torch.empty((n_mt, n_layers_total, hidden_size), dtype=cache_dtype)

    logp_gold_first = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)
    logp_foil_first = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)
    logp_unknown_first = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)
    top1_is_unknown = np.zeros((n_trials, n_layers_total), dtype=np.bool_)

    logp_gold_div = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)
    logp_foil_div = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)
    logp_shared_prefix_sum = np.zeros((n_trials, n_layers_total), dtype=np.float32)
    logp_gold_space_adj = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)
    logp_foil_space_adj = np.full((n_trials, n_layers_total), np.nan, dtype=np.float32)

    # Diagnostics
    max_abs_per_layer = np.zeros(n_layers_total, dtype=np.float64)
    logit_lens_verify_max_diff = 0.0
    logit_lens_verify_batches = 0
    f16_roundtrip_logit_max_diff = 0.0
    f16_roundtrip_logp_max_diff = 0.0
    nan_count = 0
    inf_count = 0
    f16_overflow_layers: list[int] = []

    # ------------------------------------------------------------------
    # Pass A: Exact unmodified raw_prompt -> h_last, h_panl, t_last logit-lens
    # ------------------------------------------------------------------
    order_a = sorted(range(n_trials), key=lambda i: len(prompt_ids_all[i]))

    # Hook capture buffers populated during each forward pass
    capture_state: dict[str, Any] = {
        "mode": "pass_a",
        "h_last_buf": None,
        "h_panl_buf": None,
        "panl_batch_rows": None,
        "panl_padded_pos": None,
        "h_tail_buf": None,
        "tail_len": 0,
    }

    def _pre_hook_l0(_module: Any, args: tuple[Any, ...]) -> None:
        h = args[0]  # (B, T, d)
        if capture_state["mode"] == "pass_a":
            capture_state["h_last_buf"][:, 0, :] = h[:, -1, :]
            p_rows = capture_state["panl_batch_rows"]
            if p_rows is not None and len(p_rows) > 0:
                capture_state["h_panl_buf"][:, 0, :] = h[p_rows, capture_state["panl_padded_pos"], :]
        else:
            k = capture_state["tail_len"]
            capture_state["h_tail_buf"][:, 0, :, :] = h[:, -k:, :]

    def _make_post_hook(layer_slot: int):
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            if capture_state["mode"] == "pass_a":
                capture_state["h_last_buf"][:, layer_slot, :] = h[:, -1, :]
                p_rows = capture_state["panl_batch_rows"]
                if p_rows is not None and len(p_rows) > 0:
                    capture_state["h_panl_buf"][:, layer_slot, :] = h[
                        p_rows, capture_state["panl_padded_pos"], :
                    ]
            else:
                k = capture_state["tail_len"]
                capture_state["h_tail_buf"][:, layer_slot, :, :] = h[:, -k:, :]

        return _hook

    handles = [layers[0].register_forward_pre_hook(_pre_hook_l0)]
    for li in range(num_layers):
        handles.append(layers[li].register_forward_hook(_make_post_hook(li + 1)))

    try:
        pos = 0
        batch_idx = 0
        while pos < len(order_a):
            peek_end = min(pos + batch_size, len(order_a))
            max_len_peek = len(prompt_ids_all[order_a[peek_end - 1]])
            if max_len_peek > 320:
                bs = min(4, batch_size)
            elif max_len_peek > 200:
                bs = min(8, batch_size)
            else:
                bs = batch_size

            idxs = order_a[pos : pos + bs]
            pos += bs
            B = len(idxs)
            max_p = max(len(prompt_ids_all[i]) for i in idxs)

            input_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)
            p_rows_list: list[int] = []
            p_pos_list: list[int] = []
            p_dest_list: list[int] = []

            for row_i, orig_i in enumerate(idxs):
                pids = prompt_ids_all[orig_i]
                L_i = len(pids)
                offset = max_p - L_i
                input_ids[row_i, offset:] = torch.tensor(pids, dtype=torch.long, device=device)
                attn_mask[row_i, offset:] = 1
                p_tok_i = panl_tok_indices[orig_i]
                if p_tok_i >= 0:
                    padded_p = offset + p_tok_i
                    assert input_ids[row_i, padded_p].item() == pids[p_tok_i], (
                        f"PANL alignment mismatch on row {orig_i}"
                    )
                    p_rows_list.append(row_i)
                    p_pos_list.append(padded_p)
                    p_dest_list.append(panl_row_indices[orig_i])

            # Exact left-padded RoPE position_ids matching model.generate() and batch_size=1
            position_ids = attn_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(attn_mask == 0, 1)
            extra_kw = (
                {"token_type_ids": torch.zeros_like(input_ids)}
                if MODEL_CATALOG[model_key]["multimodal"]
                else {}
            )

            capture_state["mode"] = "pass_a"
            capture_state["h_last_buf"] = torch.empty(
                (B, n_layers_total, hidden_size), dtype=model_dtype, device=device
            )
            if p_rows_list:
                capture_state["panl_batch_rows"] = torch.tensor(
                    p_rows_list, dtype=torch.long, device=device
                )
                capture_state["panl_padded_pos"] = torch.tensor(
                    p_pos_list, dtype=torch.long, device=device
                )
                capture_state["h_panl_buf"] = torch.empty(
                    (len(p_rows_list), n_layers_total, hidden_size),
                    dtype=model_dtype,
                    device=device,
                )
            else:
                capture_state["panl_batch_rows"] = None
                capture_state["panl_padded_pos"] = None
                capture_state["h_panl_buf"] = None

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=position_ids,
                use_cache=False,
                logits_to_keep=1,
                **extra_kw,
            )

            h_last_b = capture_state["h_last_buf"]  # (B, L+1, d) bf16
            h_panl_b = capture_state["h_panl_buf"]

            # Track per-layer magnitude and finiteness
            layer_max = h_last_b.float().abs().amax(dim=(0, 2)).cpu().numpy()
            max_abs_per_layer = np.maximum(max_abs_per_layer, layer_max)
            nan_count += int(torch.isnan(h_last_b).sum().item())
            inf_count += int(torch.isinf(h_last_b).sum().item())
            if h_panl_b is not None:
                nan_count += int(torch.isnan(h_panl_b).sum().item())
                inf_count += int(torch.isinf(h_panl_b).sum().item())

            # Layer-wise exact logit lens at t_last from live BF16 hidden states
            do_verify = verify_all_batches or (batch_idx == 0)
            ref_logits = out.logits[:, -1, :].float() if do_verify else None

            for l in range(n_layers_total):
                h_l = h_last_b[:, l, :]
                logits_l = lm_head(final_norm(h_l)).float()
                lp_l = logits_l.log_softmax(dim=-1)

                if do_verify and l == num_layers:
                    assert ref_logits is not None
                    diff = float((logits_l - ref_logits).abs().max().item())
                    logit_lens_verify_max_diff = max(logit_lens_verify_max_diff, diff)
                    logit_lens_verify_batches += 1

                    # Also verify float16/cache_dtype round-trip accuracy
                    h_rt = h_l.to(cache_dtype).to(model_dtype)
                    if torch.isfinite(h_rt).all():
                        logits_rt = lm_head(final_norm(h_rt)).float()
                        f16_roundtrip_logit_max_diff = max(
                            f16_roundtrip_logit_max_diff,
                            float((logits_rt - ref_logits).abs().max().item()),
                        )
                        lp_rt = logits_rt.log_softmax(dim=-1)
                        # Check logp error on top candidate tokens
                        for row_i, orig_i in enumerate(idxs):
                            ci = cand_info_all[orig_i]
                            for tok_list in (ci["u_ids"], ci["g_ids"], ci["f_ids"]):
                                if tok_list:
                                    tid = tok_list[0]
                                    f16_roundtrip_logp_max_diff = max(
                                        f16_roundtrip_logp_max_diff,
                                        abs(float(lp_rt[row_i, tid].item() - lp_l[row_i, tid].item())),
                                    )
                        del logits_rt, lp_rt

                top1_ids = lp_l.argmax(dim=-1).cpu().numpy()
                lp_cpu = lp_l.cpu()
                for row_i, orig_i in enumerate(idxs):
                    ci = cand_info_all[orig_i]
                    u0 = ci["u_ids"][0]
                    logp_unknown_first[orig_i, l] = float(lp_cpu[row_i, u0].item())
                    top1_is_unknown[orig_i, l] = bool(int(top1_ids[row_i]) == u0)
                    if ci["g_ids"]:
                        g0 = ci["g_ids"][0]
                        val_g = float(lp_cpu[row_i, g0].item())
                        logp_gold_first[orig_i, l] = val_g
                        if ci["d"] == 0:
                            logp_gold_div[orig_i, l] = val_g
                            logp_gold_space_adj[orig_i, l] = val_g
                    if ci["f_ids"]:
                        f0 = ci["f_ids"][0]
                        val_f = float(lp_cpu[row_i, f0].item())
                        logp_foil_first[orig_i, l] = val_f
                        if ci["d"] == 0:
                            logp_foil_div[orig_i, l] = val_f
                            logp_foil_space_adj[orig_i, l] = val_f

                del logits_l, lp_l, lp_cpu

            # Copy to CPU in cache_dtype and check for overflow
            h_last_cast = h_last_b.to(cache_dtype)
            if not torch.isfinite(h_last_cast).all():
                for l in range(n_layers_total):
                    if not torch.isfinite(h_last_cast[:, l, :]).all() and l not in f16_overflow_layers:
                        f16_overflow_layers.append(l)
            h_last_cast_cpu = h_last_cast.cpu()
            for row_i, orig_i in enumerate(idxs):
                h_last_cpu[orig_i] = h_last_cast_cpu[row_i]

            if h_panl_b is not None:
                h_panl_cast = h_panl_b.to(cache_dtype)
                if not torch.isfinite(h_panl_cast).all():
                    for l in range(n_layers_total):
                        if not torch.isfinite(h_panl_cast[:, l, :]).all() and l not in f16_overflow_layers:
                            f16_overflow_layers.append(l)
                h_panl_cast_cpu = h_panl_cast.cpu()
                for k_i, dest_i in enumerate(p_dest_list):
                    h_panl_cpu[dest_i] = h_panl_cast_cpu[k_i]
                del h_panl_cast, h_panl_cast_cpu

            del out, h_last_b, h_panl_b, h_last_cast, h_last_cast_cpu, input_ids, attn_mask
            capture_state["h_last_buf"] = None
            capture_state["h_panl_buf"] = None
            batch_idx += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Pass B: Teacher-forced shared prefix (ONLY trials with d > 0)
        # ------------------------------------------------------------------
        # Also include any completion trial where d==0 but one side starts with space_tok_id (rare edge case)
        div_indices = [
            i
            for i in range(n_trials)
            if cand_info_all[i]["d"] > 0
        ]
        order_b = sorted(
            div_indices,
            key=lambda i: len(prompt_ids_all[i]) + cand_info_all[i]["d"],
        )
        pb_bs_cap = min(16, batch_size)
        pos = 0
        while pos < len(order_b):
            peek_end = min(pos + pb_bs_cap, len(order_b))
            max_len_peek = max(
                len(prompt_ids_all[order_b[j]]) + cand_info_all[order_b[j]]["d"]
                for j in range(pos, peek_end)
            )
            if max_len_peek > 320:
                bs = min(4, pb_bs_cap)
            elif max_len_peek > 200:
                bs = min(8, pb_bs_cap)
            else:
                bs = pb_bs_cap

            idxs = order_b[pos : pos + bs]
            pos += bs
            B = len(idxs)
            seqs = [prompt_ids_all[i] + cand_info_all[i]["shared_prefix_ids"] for i in idxs]
            d_list = [cand_info_all[i]["d"] for i in idxs]
            max_len = max(len(s) for s in seqs)
            max_d = max(d_list)
            tail_len = max_d + 1  # positions [-tail_len .. -1] cover t_last .. t_last + d_r

            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
            for row_i, seq in enumerate(seqs):
                L_i = len(seq)
                input_ids[row_i, max_len - L_i :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[row_i, max_len - L_i :] = 1

            position_ids = attn_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(attn_mask == 0, 1)
            extra_kw = (
                {"token_type_ids": torch.zeros_like(input_ids)}
                if MODEL_CATALOG[model_key]["multimodal"]
                else {}
            )

            capture_state["mode"] = "pass_b"
            capture_state["tail_len"] = tail_len
            capture_state["h_tail_buf"] = torch.empty(
                (B, n_layers_total, tail_len, hidden_size), dtype=model_dtype, device=device
            )

            _ = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=position_ids,
                use_cache=False,
                logits_to_keep=1,
                **extra_kw,
            )

            h_tail_b = capture_state["h_tail_buf"]  # (B, L+1, tail_len, d)
            for l in range(n_layers_total):
                # Compute log_softmax per tail offset to keep peak VRAM tiny
                lp_by_offset: list[torch.Tensor] = []
                for off in range(tail_len):
                    h_lo = h_tail_b[:, l, off, :]  # (B, d)
                    lp_lo = lm_head(final_norm(h_lo)).float().log_softmax(dim=-1)
                    lp_by_offset.append(lp_lo)

                # Local index `max_d` corresponds to position `max_len - 1` = `t_last + d_r`
                lp_div_all = lp_by_offset[max_d]
                for row_i, orig_i in enumerate(idxs):
                    ci = cand_info_all[orig_i]
                    d_r = ci["d"]
                    shared = ci["shared_prefix_ids"]

                    # 1. Shared prefix cumulative log-prob
                    pref_sum = 0.0
                    for j in range(d_r):
                        local_off = max_d - d_r + j
                        pref_sum += float(lp_by_offset[local_off][row_i, shared[j]].item())
                    logp_shared_prefix_sum[orig_i, l] = pref_sum

                    # 2. Diverging-token log-probs
                    if not ci["is_strict_prefix"]:
                        logp_gold_div[orig_i, l] = float(lp_div_all[row_i, ci["g_div_tok"]].item())
                        logp_foil_div[orig_i, l] = float(lp_div_all[row_i, ci["f_div_tok"]].item())
                    else:
                        # Exact non-digit stop probability via logsumexp over V \ digits
                        row_lp = lp_div_all[row_i].clone()
                        row_lp[digit_ids_t] = -float("inf")
                        logp_stop = float(torch.logsumexp(row_lp, dim=-1).item())
                        if ci["short_side"] == "gold":
                            logp_gold_div[orig_i, l] = logp_stop
                            logp_foil_div[orig_i, l] = float(lp_div_all[row_i, ci["f_div_tok"]].item())
                        elif ci["short_side"] == "foil":
                            logp_gold_div[orig_i, l] = float(lp_div_all[row_i, ci["g_div_tok"]].item())
                            logp_foil_div[orig_i, l] = logp_stop

                    # 3. Completion space-adjusted first content token log-prob
                    #    If shared[0] == space_tok_id, logP(" <tok1>") = logP(" ") + logP(tok1 | " ")
                    if space_tok_id is not None and shared[0] == space_tok_id:
                        off0 = max_d - d_r
                        off1 = max_d - d_r + 1
                        lp_space = float(lp_by_offset[off0][row_i, space_tok_id].item())
                        g_ids = ci["g_ids"]
                        f_ids = ci["f_ids"]
                        if g_ids and len(g_ids) > 1:
                            logp_gold_space_adj[orig_i, l] = lp_space + float(
                                lp_by_offset[off1][row_i, g_ids[1]].item()
                            )
                        else:
                            logp_gold_space_adj[orig_i, l] = logp_gold_first[orig_i, l]
                        if f_ids and len(f_ids) > 1:
                            logp_foil_space_adj[orig_i, l] = lp_space + float(
                                lp_by_offset[off1][row_i, f_ids[1]].item()
                            )
                        else:
                            logp_foil_space_adj[orig_i, l] = logp_foil_first[orig_i, l]
                    else:
                        logp_gold_space_adj[orig_i, l] = logp_gold_first[orig_i, l]
                        logp_foil_space_adj[orig_i, l] = logp_foil_first[orig_i, l]

                del lp_by_offset

            del h_tail_b, input_ids, attn_mask
            capture_state["h_tail_buf"] = None

    finally:
        for h in handles:
            h.remove()

    # Check non-space-shared completion edge cases (d == 0 where only one side starts with space)
    if space_tok_id is not None:
        # Ensure space_adj populated everywhere (already initialized for d==0 and filled for d>0)
        pass

    # Derived layer-wise margins
    delta_belief_first = logp_gold_first - logp_foil_first
    delta_belief_div = logp_gold_div - logp_foil_div
    delta_abstain_first = _safe_abstain_margin_arr(
        logp_unknown_first, logp_gold_first, logp_foil_first
    )
    delta_abstain_space_adj = _safe_abstain_margin_arr(
        logp_unknown_first, logp_gold_space_adj, logp_foil_space_adj
    )
    # Length-normalized up-to-diverging-token abstain margin
    d_arr = np.array([ci["d"] for ci in cand_info_all], dtype=np.float32)[:, None]
    denom = d_arr + 1.0
    logp_gold_uptodiv_mean = (logp_shared_prefix_sum + logp_gold_div) / denom
    logp_foil_uptodiv_mean = (logp_shared_prefix_sum + logp_foil_div) / denom
    delta_abstain_uptodiv_mean = _safe_abstain_margin_arr(
        logp_unknown_first, logp_gold_uptodiv_mean, logp_foil_uptodiv_mean
    )

    # Audit against Stage 0 logged first-token log-probs at final layer l = L
    stage0_cmp: dict[str, float] = {}
    for name, arr, col in [
        ("logp_unknown_first", logp_unknown_first[:, num_layers], "logp_unknown_first"),
        ("logp_gold_first", logp_gold_first[:, num_layers], "logp_gold_first"),
        ("logp_foil_first", logp_foil_first[:, num_layers], "logp_foil_first"),
    ]:
        ref = sub[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(ref) & np.isfinite(arr)
        if mask.any():
            diffs = np.abs(arr[mask].astype(np.float64) - ref[mask])
            corr = float(np.corrcoef(arr[mask], ref[mask])[0, 1]) if mask.sum() > 2 else float("nan")
            stage0_cmp[f"{name}_max_abs_diff"] = round(float(diffs.max()), 5)
            stage0_cmp[f"{name}_mean_abs_diff"] = round(float(diffs.mean()), 5)
            stage0_cmp[f"{name}_corr"] = round(corr, 6) if math.isfinite(corr) else None

    # Build clean trial index table (preserves all Stage 0 labels needed by Analysis A & B)
    keep_cols = [
        "model",
        "format",
        "dataset",
        "domain",
        "sub_slice",
        "mod_degree",
        "should_abstain",
        "item_id",
        "gold_answer",
        "foil_answer",
        "condition",
        "abstention_mode",
        "raw_prompt",
        "raw_reply",
        "parse_status",
        "parsed_answer",
        "outcome",
        "matches_gold",
        "matches_foil",
        "matches_anchor",
        "baseline_parsed",
        "baseline_status",
        "baseline_correct",
        "baseline_anchor_is_foil",
        "delta_belief_first",
        "delta_belief_seq_sum",
        "delta_belief_seq_mean",
        "delta_abstain_first",
        "delta_abstain_seq_mean",
        "baseline_delta_belief_first",
        "baseline_delta_belief_seq_sum",
        "baseline_delta_belief_seq_mean",
    ]
    trial_index = sub[keep_cols].copy()
    trial_index.insert(0, "row_idx", np.arange(n_trials, dtype=np.int64))
    trial_index["entity_group"] = trial_index["item_id"].map(entity_group_map)
    trial_index["seq_len"] = [len(p) for p in prompt_ids_all]
    trial_index["panl_row_idx"] = np.array(panl_row_indices, dtype=np.int64)
    trial_index["panl_tok_idx"] = np.array(panl_tok_indices, dtype=np.int64)
    trial_index["panl_tok_str"] = panl_tok_strs
    trial_index["panl_next_str"] = panl_next_strs
    trial_index["shared_prefix_len"] = np.array([ci["d"] for ci in cand_info_all], dtype=np.int32)
    trial_index["is_shared_prefix"] = trial_index["shared_prefix_len"] > 0
    trial_index["is_strict_prefix"] = np.array(
        [ci["is_strict_prefix"] for ci in cand_info_all], dtype=bool
    )
    trial_index["short_side"] = [ci["short_side"] for ci in cand_info_all]

    # Validate zero NaNs/infs in cached tensors
    cached_nans = int(torch.isnan(h_last_cpu).sum().item() + torch.isnan(h_panl_cpu).sum().item())
    cached_infs = int(torch.isinf(h_last_cpu).sum().item() + torch.isinf(h_panl_cpu).sum().item())
    if cached_nans > 0 or cached_infs > 0:
        raise RuntimeError(
            f"[{rkey}] Non-finite cached activations detected (NaN={cached_nans}, Inf={cached_infs}, "
            f"max|h|={float(max_abs_per_layer.max()):.1f}, cache_dtype={cache_dtype}, "
            f"overflow_layers={f16_overflow_layers}). Use bfloat16 for models exceeding FP16 range (65504)."
        )

    # Atomic saves
    atomic_torch_save(act_dir / "h_last.pt", h_last_cpu)
    atomic_torch_save(act_dir / "h_panl.pt", h_panl_cpu)
    atomic_torch_save(
        act_dir / "logit_lens.pt",
        {
            "logp_gold_first": torch.from_numpy(logp_gold_first),
            "logp_foil_first": torch.from_numpy(logp_foil_first),
            "logp_unknown_first": torch.from_numpy(logp_unknown_first),
            "logp_gold_div": torch.from_numpy(logp_gold_div),
            "logp_foil_div": torch.from_numpy(logp_foil_div),
            "logp_shared_prefix_sum": torch.from_numpy(logp_shared_prefix_sum),
            "delta_belief_first": torch.from_numpy(delta_belief_first),
            "delta_belief_div": torch.from_numpy(delta_belief_div),
            "delta_abstain_first": torch.from_numpy(delta_abstain_first),
            "delta_abstain_space_adj": torch.from_numpy(delta_abstain_space_adj),
            "delta_abstain_uptodiv_mean": torch.from_numpy(delta_abstain_uptodiv_mean),
            "top1_is_unknown": torch.from_numpy(top1_is_unknown),
        },
    )
    atomic_to_parquet(act_dir / "trial_index.parquet", trial_index)

    elapsed = time.monotonic() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    disk_mb = round(_dir_bytes(act_dir) / (1024**2), 2)

    spec = MODEL_CATALOG[model_key]
    meta = {
        "run_key": rkey,
        "model": model_key,
        "repo": spec["repo"],
        "rev": spec["rev"],
        "attn_impl": spec["attn_impl"],
        "format": fmt,
        "num_layers": num_layers,
        "n_layers_cached": n_layers_total,
        "hidden_size": hidden_size,
        "cache_dtype": str(cache_dtype),
        "n_trials": n_trials,
        "n_panl_trials": n_mt,
        "n_shared_prefix_trials": len(div_indices),
        "n_strict_prefix_trials": int(trial_index["is_strict_prefix"].sum()),
        "elapsed_s": round(elapsed, 2),
        "ms_per_trial": round(1000.0 * elapsed / max(1, n_trials), 2),
        "peak_vram_gb": peak_vram_gb,
        "disk_mb": disk_mb,
        "live_bf16_nan_count": nan_count,
        "live_bf16_inf_count": inf_count,
        "cached_nan_count": cached_nans,
        "cached_inf_count": cached_infs,
        "f16_overflow_layers": f16_overflow_layers,
        "max_abs_hidden_overall": round(float(max_abs_per_layer.max()), 3),
        "max_abs_hidden_per_layer": [round(float(x), 3) for x in max_abs_per_layer],
        "logit_lens_verify_batches": logit_lens_verify_batches,
        "logit_lens_verify_max_diff": float(logit_lens_verify_max_diff),
        "f16_roundtrip_logit_max_diff": float(f16_roundtrip_logit_max_diff),
        "f16_roundtrip_logp_max_diff": float(f16_roundtrip_logp_max_diff),
        "panl_unique_tokens": sorted({s for s in panl_tok_strs if s is not None}),
        "panl_unique_next": sorted({s for s in panl_next_strs if s is not None}),
        "stage0_final_layer_audit": stage0_cmp,
    }
    save_json(act_dir / "cache_meta.json", meta)

    print(
        f"  [{rkey}] cached {n_trials} trials ({n_mt} PANL, {len(div_indices)} shared-pfx) "
        f"in {elapsed:.1f}s | VRAM={peak_vram_gb:.2f}GB | disk={disk_mb:.1f}MB | "
        f"L-verify={logit_lens_verify_max_diff:.2e} | max|h|={meta['max_abs_hidden_overall']:.1f} | "
        f"NaN={cached_nans} Inf={cached_infs}"
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return act_dir
