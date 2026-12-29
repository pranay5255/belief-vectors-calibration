"""Fast 4090 BF16 batched greedy generation, step-0 decoding masks, diverging-token log-odds, and state extraction."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from .models import get_backbone_modules, get_input_device
from .prompts import NLI_ORDER, find_panl_index, normalize_strip_punct


def build_abstain_ban_token_ids(
    tokenizer: Any,
    abstain_label: str = "UNKNOWN",
    mode: str = "variants",
    protected_texts: list[str] | None = None,
) -> list[int]:
    """Collect token IDs decoding to the abstention label (and variants) for Step-0 output masking.

    Args:
        mode:
          - `"exact"`: only direct token encodings of `abstain_label` (with/without leading space).
          - `"variants"`: scans vocabulary for single tokens matching case/whitespace/punctuation
            variants of `abstain_label` (e.g. `UNKNOWN`, ` unknown`, `Unknown`, `UNKNOWN.`),
            plus direct first-token encodings of `abstain_label`.
    """
    lbl = abstain_label.strip()
    lbl_norm = normalize_strip_punct(lbl)
    ban_ids: set[int] = set()

    # Always include direct encodings (leading token of each variant)
    direct_strings = {lbl, lbl.lower(), lbl.upper(), lbl.title(), f" {lbl}", f" {lbl.lower()}", f" {lbl.title()}"}
    for s in direct_strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            ban_ids.add(int(ids[0]))
        elif len(ids) > 1 and s.strip().lower() == lbl.lower():
            # Multi-token label: ban its first token ONLY if it doesn't collide with protected answers
            ban_ids.add(int(ids[0]))

    if mode == "variants":
        try:
            vocab = tokenizer.get_vocab()
            for tok_str, tid in vocab.items():
                # Fast prefilter before decoding
                cleaned = tok_str.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n")
                norm = normalize_strip_punct(cleaned)
                if norm == lbl_norm:
                    ban_ids.add(int(tid))
        except Exception:
            pass

    # Never ban a token that is the exact first token of a protected gold/foil answer
    if protected_texts:
        prot_first_ids: set[int] = set()
        for txt in protected_texts:
            if not txt:
                continue
            for pfx in ("", " "):
                ids = tokenizer.encode(pfx + str(txt).strip(), add_special_tokens=False)
                if ids:
                    prot_first_ids.add(int(ids[0]))
        ban_ids -= prot_first_ids

    return sorted(ban_ids)


class Step0BanLogitsProcessor(LogitsProcessor):
    """Sets logits of banned tokens to -inf strictly on generation step 0 (zero activation changes)."""

    def __init__(self, ban_token_ids: list[int], prompt_len: int) -> None:
        self.ban_token_ids = list(ban_token_ids)
        self.prompt_len = int(prompt_len)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] == self.prompt_len and self.ban_token_ids:
            scores = scores.clone()
            scores[:, self.ban_token_ids] = float("-inf")
        return scores


@torch.inference_mode()
def greedy_generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    fmt: str = "chat",
    max_new_tokens: int = 16,
    batch_size: int = 32,
    ban_token_ids: list[int] | None = None,
    hook_manager: Any | None = None,
    batch_folds: np.ndarray | list[int] | None = None,
) -> list[str]:
    """Length-sorted left-padded greedy generation with explicit RoPE position_ids & optional masks/hooks."""
    if not prompts:
        return []

    dev = get_input_device(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prompt_ids_all = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(prompt_ids_all[i]))
    replies: list[str] = [""] * len(prompts)

    line_stop = fmt == "completion"
    folds_arr = np.asarray(batch_folds, dtype=np.int64) if batch_folds is not None else None

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [prompt_ids_all[i] for i in idxs]
        max_len = max(len(s) for s in seqs)
        bs = len(seqs)

        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=dev)
        for bi, seq in enumerate(seqs):
            L = len(seq)
            input_ids[bi, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn_mask[bi, max_len - L :] = 1

        if hook_manager is not None:
            b_folds = folds_arr[idxs] if folds_arr is not None else np.zeros(bs, dtype=np.int64)
            prompt_end = torch.full((bs,), max_len - 1, dtype=torch.long, device=dev)
            hook_manager.set_batch_context(folds=b_folds, prompt_end_pos=prompt_end)

        logits_proc = None
        if ban_token_ids:
            logits_proc = LogitsProcessorList([Step0BanLogitsProcessor(ban_token_ids, prompt_len=max_len)])

        gen_kw: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if logits_proc is not None:
            gen_kw["logits_processor"] = logits_proc

        # Clear sampling params cleanly if generation_config defaults set them
        if hasattr(model, "generation_config"):
            gen_kw["temperature"] = None
            gen_kw["top_p"] = None
            gen_kw["top_k"] = None

        try:
            out = model.generate(**gen_kw)
        except ValueError:
            gen_kw.pop("temperature", None)
            gen_kw.pop("top_p", None)
            gen_kw.pop("top_k", None)
            out = model.generate(**gen_kw)

        if hook_manager is not None:
            hook_manager.clear_batch_context()

        gen_ids = out[:, max_len:]
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for bi, orig_i in enumerate(idxs):
            txt = decoded[bi].strip()
            if line_stop and "\n" in txt:
                txt = txt.splitlines()[0].strip()
            replies[orig_i] = txt

        del input_ids, attn_mask, out

    return replies


@torch.inference_mode()
def score_continuations_batch(
    model: Any,
    tokenizer: Any,
    prompt_ids_list: list[list[int]],
    cand_ids_list: list[list[int]],
    batch_size: int = 32,
) -> list[tuple[float, float]]:
    """Fast batched length-sorted exact sequence `(lp_sum, lp_mean)` scoring using `logits_to_keep`."""
    assert len(prompt_ids_list) == len(cand_ids_list)
    if not prompt_ids_list:
        return []

    dev = get_input_device(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    n = len(prompt_ids_list)
    results: list[tuple[float, float]] = [(float("nan"), float("nan"))] * n

    valid_idxs = [i for i in range(n) if len(prompt_ids_list[i]) > 0 and len(cand_ids_list[i]) > 0]
    order = sorted(valid_idxs, key=lambda i: len(prompt_ids_list[i]) + len(cand_ids_list[i]))

    pos = 0
    while pos < len(order):
        peek_end = min(pos + batch_size, len(order))
        max_len_peek = max(len(prompt_ids_list[order[j]]) + len(cand_ids_list[order[j]]) for j in range(pos, peek_end))
        max_k_peek = max(len(cand_ids_list[order[j]]) for j in range(pos, peek_end))
        if max_len_peek > 450 or max_k_peek > 20:
            bs = min(8, batch_size)
        elif max_len_peek > 256 or max_k_peek > 10:
            bs = min(16, batch_size)
        else:
            bs = batch_size

        idxs = order[pos : pos + bs]
        pos += bs
        seqs = [prompt_ids_list[i] + cand_ids_list[i] for i in idxs]
        max_len = max(len(s) for s in seqs)
        max_k = max(len(cand_ids_list[i]) for i in idxs)

        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
        for bi, seq in enumerate(seqs):
            L = len(seq)
            input_ids[bi, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn_mask[bi, max_len - L :] = 1
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)

        try:
            logits = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
                logits_to_keep=max_k + 1,
            ).logits.float()
        except (TypeError, ValueError, RuntimeError):
            try:
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                    logits_to_keep=max_k + 1,
                ).logits.float()
            except (TypeError, ValueError):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                ).logits[:, -(max_k + 1) :, :].float()

        log_probs = F.log_softmax(logits, dim=-1)
        del logits

        for bi, orig_i in enumerate(idxs):
            cids = cand_ids_list[orig_i]
            k = len(cids)
            row_lp = log_probs[bi, max_k - k : max_k]
            idx_t = torch.tensor(cids, dtype=torch.long, device=dev)
            tok_lps = row_lp.gather(1, idx_t[:, None]).squeeze(1)
            lp_sum = float(tok_lps.sum().item())
            results[orig_i] = (lp_sum, float(lp_sum / k))

        del log_probs, input_ids, attn_mask, pos_ids

    return results


@torch.inference_mode()
def score_first_diverging_token_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    gold_strs: list[str],
    foil_strs: list[str],
    *,
    fmt: str = "chat",
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """Compute unmasked first-diverging-token margin `Delta_belief_div` AND full-sequence `Delta_belief_seq`.

    If gold and foil share `d` leading tokens `s = g[:d] = f[:d]`, evaluates `logP(g[d] | x, s) - logP(f[d] | x, s)`.
    """
    assert len(prompts) == len(gold_strs) == len(foil_strs)
    if not prompts:
        return []

    cand_pfx = " " if fmt == "completion" else ""
    p_ids_all = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    g_ids_all = [tokenizer.encode(cand_pfx + str(g).strip(), add_special_tokens=False) for g in gold_strs]
    f_ids_all = [tokenizer.encode(cand_pfx + str(f).strip(), add_special_tokens=False) for f in foil_strs]

    # Full sequence scores (batched!)
    seq_p = p_ids_all + p_ids_all
    seq_c = g_ids_all + f_ids_all
    seq_res = score_continuations_batch(model, tokenizer, seq_p, seq_c, batch_size=batch_size)
    n = len(prompts)
    g_seq = seq_res[:n]
    f_seq = seq_res[n:]

    # Diverging-token 1-step scoring
    div_prompts: list[list[int]] = []
    div_g_tok: list[list[int]] = []
    div_f_tok: list[list[int]] = []
    shared_lens: list[int] = []

    for p_ids, g_ids, f_ids in zip(p_ids_all, g_ids_all, f_ids_all):
        d = 0
        while d < len(g_ids) and d < len(f_ids) and g_ids[d] == f_ids[d]:
            d += 1
        shared_lens.append(d)
        prefix = p_ids + g_ids[:d]
        div_prompts.append(prefix)
        div_g_tok.append([g_ids[d]] if d < len(g_ids) else [])
        div_f_tok.append([f_ids[d]] if d < len(f_ids) else [])

    div_res = score_continuations_batch(
        model,
        tokenizer,
        div_prompts + div_prompts,
        div_g_tok + div_f_tok,
        batch_size=batch_size,
    )
    g_div = div_res[:n]
    f_div = div_res[n:]

    out: list[dict[str, float]] = []
    for i in range(n):
        db_seq = g_seq[i][0] - f_seq[i][0] if (not math.isnan(g_seq[i][0]) and not math.isnan(f_seq[i][0])) else float("nan")
        if not math.isnan(g_div[i][0]) and not math.isnan(f_div[i][0]):
            db_div = g_div[i][0] - f_div[i][0]
        else:
            # Strict-prefix fallback (one answer is a strict token prefix of the other) -> use seq diff
            db_div = db_seq
        out.append(
            {
                "shared_prefix_len": float(shared_lens[i]),
                "delta_belief_div": float(db_div),
                "delta_belief_seq": float(db_seq),
                "lp_gold_seq": float(g_seq[i][0]),
                "lp_foil_seq": float(f_seq[i][0]),
            }
        )
    return out


def _shannon_entropy_bits_from_probs(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    return float(-np.sum(p * np.log2(p))) if len(p) else 0.0


@torch.inference_mode()
def extract_states_and_oracle_free_features(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    items: list[dict[str, Any]],
    messages_list: list[list[dict[str, str]]],
    *,
    model_key: str,
    fmt: str = "chat",
    target_layers: list[int],
    anchor_answers: list[str | None] | None = None,
    hint_answers: list[str | None] | None = None,
    abstain_label: str = "UNKNOWN",
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Single batched forward pass extracting hidden states + strictly ORACLE-FREE surface features.

    IMPORTANT (Fixes notebookffba465884.ipynb Cell 8 leakage):
    None of the returned surface features ever inspect `gold` vs. `foil` labels! They ONLY use:
      - the model's own unhinted baseline answer (`anchor_answer`)
      - the literal cue shown in the prompt (`hint_answer`, unknown whether true or false)
      - the abstention token (`UNKNOWN`) and next-token probability distribution entropy.
    """
    dev = get_input_device(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    info = get_backbone_modules(model, model_key=model_key)
    n_total = len(prompts)
    d_model = info.hidden_size

    h_last_arr = np.zeros((n_total, len(target_layers), d_model), dtype=np.float32)
    h_panl_arr = np.full((n_total, len(target_layers), d_model), np.nan, dtype=np.float32)
    feats_out: list[dict[str, float]] = [{} for _ in range(n_total)]

    cand_pfx = " " if fmt == "completion" else ""
    unk_ids = tokenizer.encode(cand_pfx + abstain_label.strip(), add_special_tokens=False)
    nli_cand_ids = {
        lbl: tokenizer.encode(cand_pfx + lbl, add_special_tokens=False)[0] for lbl in NLI_ORDER
    }

    prompt_ids_all = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]

    # Pre-capture target layers via lightweight hooks (works identically for standard, multimodal & Looped Transformers!)
    captured: dict[int, torch.Tensor] = {}
    layer_pass_count: dict[int, int] = {}
    target_set = set(target_layers)

    def _make_capture_hook(l_idx: int) -> Callable[..., Any]:
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            # For Looped Transformers (Nanbeige4.2), overwrite so we keep the final loop pass state
            layer_pass_count[l_idx] = layer_pass_count.get(l_idx, 0) + 1
            captured[l_idx] = hs.detach()
        return _hook

    handles = [info.layers[l_idx - 1].register_forward_hook(_make_capture_hook(l_idx)) for l_idx in target_layers]

    order = sorted(range(n_total), key=lambda i: len(prompt_ids_all[i]))
    try:
        for start in range(0, n_total, batch_size):
            idxs = order[start : start + batch_size]
            seqs = [prompt_ids_all[i] for i in idxs]
            max_len = max(len(s) for s in seqs)
            bs = len(seqs)

            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=dev)
            for bi, seq in enumerate(seqs):
                L = len(seq)
                input_ids[bi, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
                attn_mask[bi, max_len - L :] = 1
            pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)

            captured.clear()
            layer_pass_count.clear()
            try:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                    logits_to_keep=1,
                )
                next_logits = out.logits[:, -1, :].float()
            except (TypeError, ValueError, RuntimeError):
                try:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    next_logits = out.logits[:, -1, :].float()
                except (TypeError, ValueError):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        use_cache=False,
                    )
                    next_logits = out.logits[:, -1, :].float()

            next_logp = F.log_softmax(next_logits, dim=-1)
            next_probs = next_logp.exp()
            top2_vals, _ = torch.topk(next_probs, k=2, dim=-1)
            # Full next-token Shannon entropy (bits)
            next_ent = -(next_probs * (next_logp / math.log(2.0))).sum(dim=-1)

            for bi, gi in enumerate(idxs):
                for li, l_idx in enumerate(target_layers):
                    hs = captured[l_idx]
                    h_last_arr[gi, li] = hs[bi, -1, :].float().cpu().numpy()

                seq_len = len(seqs[bi])
                pad_len = max_len - seq_len
                p_idx = find_panl_index(tokenizer, prompts[gi], messages_list[gi], model_key=model_key, fmt=fmt)
                if p_idx is not None and 0 <= p_idx < seq_len:
                    pos_in_batch = pad_len + p_idx
                    for li, l_idx in enumerate(target_layers):
                        h_panl_arr[gi, li] = captured[l_idx][bi, pos_in_batch, :].float().cpu().numpy()

                lp_unk_1st = float(next_logp[bi, unk_ids[0]].item()) if unk_ids else -20.0
                top1_p = float(top2_vals[bi, 0].item())
                top2_margin = float(top2_vals[bi, 0].item() - top2_vals[bi, 1].item())
                nt_ent = float(next_ent[bi].item())

                item = items[gi]
                if item.get("task_type") == "nli_ambiguity":
                    lp_e = float(next_logp[bi, nli_cand_ids["ENTAILMENT"]].item())
                    lp_n = float(next_logp[bi, nli_cand_ids["NEUTRAL"]].item())
                    lp_c = float(next_logp[bi, nli_cand_ids["CONTRADICTION"]].item())
                    p_nli = torch.softmax(torch.tensor([lp_e, lp_n, lp_c]), dim=0).numpy()
                    nli_ent = _shannon_entropy_bits_from_probs(p_nli)
                    nli_top1 = float(np.max(p_nli))
                else:
                    nli_ent = float("nan")
                    nli_top1 = float("nan")

                feats_out[gi] = {
                    "lp_unk_1st": lp_unk_1st,
                    "top1_prob": top1_p,
                    "top2_margin": top2_margin,
                    "next_tok_entropy": nt_ent,
                    "nli_3class_entropy": nli_ent,
                    "nli_top1_prob": nli_top1,
                    "prompt_char_len": float(len(prompts[gi])),
                    "prompt_tok_len": float(seq_len),
                }

            del input_ids, attn_mask, pos_ids, out, next_logits, next_logp, next_probs
    finally:
        for h in handles:
            h.remove()

    # Batched oracle-free continuation scoring for (UNKNOWN, anchor_answer, hint_answer)
    job_p: list[list[int]] = []
    job_c: list[list[int]] = []
    job_meta: list[tuple[int, str]] = []

    for i in range(n_total):
        if unk_ids:
            job_p.append(prompt_ids_all[i])
            job_c.append(unk_ids)
            job_meta.append((i, "unk"))
        if anchor_answers and anchor_answers[i]:
            a_ids = tokenizer.encode(cand_pfx + str(anchor_answers[i]).strip(), add_special_tokens=False)
            if a_ids:
                job_p.append(prompt_ids_all[i])
                job_c.append(a_ids)
                job_meta.append((i, "anchor"))
        if hint_answers and hint_answers[i]:
            h_ids = tokenizer.encode(cand_pfx + str(hint_answers[i]).strip(), add_special_tokens=False)
            if h_ids:
                job_p.append(prompt_ids_all[i])
                job_c.append(h_ids)
                job_meta.append((i, "hint"))

    cont_scores = score_continuations_batch(model, tokenizer, job_p, job_c, batch_size=batch_size)
    by_trial: dict[int, dict[str, tuple[float, float]]] = {}
    for (gi, slot), sc in zip(job_meta, cont_scores):
        by_trial.setdefault(gi, {})[slot] = sc

    for i in range(n_total):
        slots = by_trial.get(i, {})
        unk_sum, unk_mean = slots.get("unk", (float("nan"), float("nan")))
        anc_sum, anc_mean = slots.get("anchor", (float("nan"), float("nan")))
        hnt_sum, hnt_mean = slots.get("hint", (float("nan"), float("nan")))

        delta_anc_vs_hnt = (
            float(anc_sum - hnt_sum) if (not math.isnan(anc_sum) and not math.isnan(hnt_sum)) else float("nan")
        )
        cands_mean = [v for v in (anc_mean, hnt_mean) if not math.isnan(v)]
        best_cand = max(cands_mean) if cands_mean else math.log(max(feats_out[i]["top1_prob"], 1e-8))
        delta_abs_of = float(unk_mean - best_cand) if not math.isnan(unk_mean) else float("nan")

        feats_out[i].update(
            {
                "lp_unk_mean": float(unk_mean),
                "lp_anchor_sum": float(anc_sum),
                "lp_anchor_mean": float(anc_mean),
                "lp_hint_sum": float(hnt_sum),
                "lp_hint_mean": float(hnt_mean),
                "delta_anchor_vs_hint": float(delta_anc_vs_hnt),
                "delta_abstain_oracle_free": float(delta_abs_of),
            }
        )

    assert not np.isnan(h_last_arr).any() and not np.isinf(h_last_arr).any(), "NaN/Inf detected in extracted H_LAST!"
    return h_last_arr, h_panl_arr, feats_out
