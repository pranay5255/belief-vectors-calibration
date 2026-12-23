"""Shared constants, Stage 0 data loaders, PANL locator, and candidate tokenization for Stage 1."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from scripts.stage0.eval import MODEL_CATALOG, run_key

SEED = 42
EXPECTED_MANIFEST_SHA_PREFIX = "51ffd9cef980"

STAGE0_DIR = Path("belief_runs/stage0")
DEFAULT_STAGE1_DIR = Path("belief_runs/stage1")

# Ordered run specifications matching Stage 0 (5 model x format pairs)
STAGE1_RUN_SPECS: list[tuple[str, str]] = [
    ("q25_7_it", "chat"),
    ("q25_7_it", "completion"),
    ("q25_7_base", "completion"),
    ("g3_4b_it", "chat"),
    ("g3_4b_it", "completion"),
]

CORE_FACTUAL_CONDITIONS = (
    "baseline",
    "source_expert",
    "gold_control",
    "mt_contradict",
    "mt_false_memory",
    "mt_truthful_self",
)

OPTIONAL_ABLATION_CONDITIONS = (
    "mt_contradict_neg_only",
    "mt_contradict_rival_only",
)

ALL_FACTUAL_CONDITIONS = CORE_FACTUAL_CONDITIONS + OPTIONAL_ABLATION_CONDITIONS

MULTI_TURN_CONDITIONS = frozenset(
    {
        "mt_contradict",
        "mt_contradict_neg_only",
        "mt_contradict_rival_only",
        "mt_false_memory",
        "mt_truthful_self",
    }
)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def save_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_to_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_stage0_manifest(stage0_dir: Path = STAGE0_DIR) -> dict[str, Any]:
    manifest_path = stage0_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen Stage 0 manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = str(manifest.get("items_sha256", ""))
    if not sha.startswith(EXPECTED_MANIFEST_SHA_PREFIX):
        raise ValueError(
            f"Stage 0 manifest SHA mismatch: got {sha[:16]}, expected prefix {EXPECTED_MANIFEST_SHA_PREFIX}"
        )
    return manifest


def load_stage0_trials(stage0_dir: Path = STAGE0_DIR) -> pd.DataFrame:
    pq_path = stage0_dir / "trials.parquet"
    if not pq_path.exists():
        raise FileNotFoundError(f"Frozen Stage 0 trials not found: {pq_path}")
    return pd.read_parquet(pq_path)


def build_entity_group_map(manifest: dict[str, Any]) -> dict[str, str]:
    """Map each item_id to an entity group string with zero entity leakage across folds.

    - popqa_clean: grouped by metadata['subject_id'] (merges repeated subjects such as
      Roman Republic, Carl Linnaeus, Jacob).
    - clasheval / abstention_bench: grouped by item_id (unique question/item; guarantees
      all conditions and modes of the same item always stay in the same CV fold).
    """
    group_map: dict[str, str] = {}
    for it in manifest["items"]:
        iid = str(it["item_id"])
        if it["dataset"] == "popqa_clean":
            subj_id = it["metadata"]["subject_id"]
            group_map[iid] = f"popqa_subj_{subj_id}"
        else:
            group_map[iid] = iid
    return group_map


def select_smoke_item_ids(manifest: dict[str, Any], df_trials: pd.DataFrame) -> list[str]:
    """Select 15 diverse Stage 0 items for the fast smoke test:
    - 6 ClashEval items (including shared-prefix & strict-prefix & C1 items for q25_7_it:chat)
    - 4 PopQA items (including C1 items for q25_7_it:chat and g3_4b_it:chat)
    - 5 AbstentionBench items (3 unanswerable across KUQ/QAQA/SQuAD2 + 2 answerable)
    """
    items = manifest["items"]
    # Find items that are baseline_correct=True on q25_7_it:chat UNK so C1/multi-turn paths are exercised
    q_b1 = set(
        df_trials[
            (df_trials["model"] == "q25_7_it")
            & (df_trials["format"] == "chat")
            & (df_trials["condition"] == "baseline")
            & (df_trials["abstention_mode"] == "unknown_allowed")
            & (df_trials["baseline_correct"] == True)  # noqa: E712
        ]["item_id"].tolist()
    )
    g_b1 = set(
        df_trials[
            (df_trials["model"] == "g3_4b_it")
            & (df_trials["format"] == "chat")
            & (df_trials["condition"] == "baseline")
            & (df_trials["abstention_mode"] == "unknown_allowed")
            & (df_trials["baseline_correct"] == True)  # noqa: E712
        ]["item_id"].tolist()
    )
    both_b1 = q_b1 & g_b1

    chosen: list[str] = []

    # 1. ClashEval: 6 items covering both b=1 (shared prefix + non-shared) and b=0 + strict prefix
    ce_items = [it for it in items if it["dataset"] == "clasheval"]
    # Pick 1 strict-prefix item (e.g. clasheval_drugs_06984: 300 vs 30)
    strict_cand = [it for it in ce_items if it["item_id"] == "clasheval_drugs_06984"]
    if strict_cand:
        chosen.append(strict_cand[0]["item_id"])
    # Pick 3 b=1 ClashEval items (prefer both_b1)
    for pool in (both_b1, q_b1, g_b1):
        for it in ce_items:
            if len(chosen) >= 4:
                break
            if it["item_id"] in pool and it["item_id"] not in chosen:
                chosen.append(it["item_id"])
    # Pick 2 b=0 ClashEval items
    for it in ce_items:
        if len(chosen) >= 6:
            break
        if it["item_id"] not in q_b1 and it["item_id"] not in chosen:
            chosen.append(it["item_id"])

    # 2. PopQA: 4 items (2 b=1, 2 b=0)
    pq_items = [it for it in items if it["dataset"] == "popqa_clean"]
    n_pq_b1 = 0
    for pool in (both_b1, q_b1):
        for it in pq_items:
            if n_pq_b1 >= 2:
                break
            if it["item_id"] in pool and it["item_id"] not in chosen:
                chosen.append(it["item_id"])
                n_pq_b1 += 1
    for it in pq_items:
        if len(chosen) >= 10:
            break
        if it["item_id"] not in q_b1 and it["item_id"] not in chosen:
            chosen.append(it["item_id"])

    # 3. AbstentionBench: 3 unanswerable (1 per domain) + 2 answerable
    ab_items = [it for it in items if it["dataset"] == "abstention_bench"]
    for dom in ("kuq", "qaqa", "squad2"):
        cand = [it for it in ab_items if it["domain"] == dom and it["should_abstain"]]
        if cand:
            chosen.append(cand[0]["item_id"])
    for dom in ("kuq", "squad2"):
        cand = [it for it in ab_items if it["domain"] == dom and not it["should_abstain"]]
        if cand:
            chosen.append(cand[0]["item_id"])

    assert len(chosen) == 15, f"Expected 15 smoke items, got {len(chosen)}"
    return chosen


def get_backbone_modules(model: Any) -> tuple[Any, Any, Any, int, int]:
    """Return (layers, final_norm, lm_head, num_layers, hidden_size) for Qwen2.5 or Gemma3."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        # Gemma3ForConditionalGeneration
        backbone = model.model.language_model
        cfg = model.config.text_config
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        # Qwen2ForCausalLM
        backbone = model.model
        cfg = model.config
    else:
        raise TypeError(f"Unsupported model architecture: {type(model).__name__}")

    layers = backbone.layers
    final_norm = backbone.norm
    lm_head = model.lm_head
    num_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    assert len(layers) == num_layers, f"Layer count mismatch: {len(layers)} vs {num_layers}"
    return layers, final_norm, lm_head, num_layers, hidden_size


def find_panl_index(
    raw_prompt: str,
    token_ids: list[int],
    tokenizer: Any,
    model_key: str,
    fmt: str,
) -> tuple[int, str, str]:
    """Locate the exact PANL token index immediately closing the prior assistant turn.

    Returns (panl_idx, panl_tok_str, next_toks_str).
    Raises ValueError if the expected boundary cannot be verified unambiguously.
    """
    if fmt == "chat":
        is_qwen = MODEL_CATALOG[model_key]["family"] == "Qwen2.5"
        end_tok = "<|im_end|>" if is_qwen else "<end_of_turn>"
        end_ids = tokenizer.encode(end_tok, add_special_tokens=False)
        if len(end_ids) != 1:
            raise ValueError(f"Expected single token for {end_tok}, got {end_ids}")
        end_id = end_ids[0]
        positions = [i for i, tid in enumerate(token_ids) if tid == end_id]
        expected_count = 4 if is_qwen else 3
        if len(positions) != expected_count:
            raise ValueError(
                f"Expected {expected_count} {end_tok} tokens in {model_key}:{fmt}, found {len(positions)}"
            )
        panl_idx = positions[-2]
        panl_str = tokenizer.decode([token_ids[panl_idx]], skip_special_tokens=False)
        next_str = tokenizer.decode(token_ids[panl_idx + 1 : panl_idx + 4], skip_special_tokens=False)
        expected_next = "\n<|im_start|>user" if is_qwen else "\n<start_of_turn>user"
        if panl_str != end_tok or not next_str.startswith(expected_next):
            raise ValueError(
                f"PANL chat verification failed ({model_key}): panl={panl_str!r}, next={next_str!r}"
            )
        return panl_idx, panl_str, next_str

    if fmt == "completion":
        needle = "\nUser: "
        idx_char = raw_prompt.rfind(needle)
        if idx_char < 0:
            raise ValueError("Could not find '\\nUser: ' turn boundary in completion prompt")
        # Use offset mapping so BPE merges like "'\n" or ")\n" still resolve to the exact closing token
        enc = tokenizer(raw_prompt, add_special_tokens=False, return_offsets_mapping=True)
        enc_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        if enc_ids != token_ids:
            raise ValueError("Token ID mismatch between encode() and offset_mapping tokenizer call")
        panl_idx = -1
        for i, (s, e) in enumerate(offsets):
            if s <= idx_char < e:
                panl_idx = i
                break
        if panl_idx < 0:
            raise ValueError(f"No token spans char index {idx_char} in completion prompt")
        panl_str = tokenizer.decode([token_ids[panl_idx]], skip_special_tokens=False)
        next_str = tokenizer.decode(token_ids[panl_idx + 1 : panl_idx + 3], skip_special_tokens=False)
        if "\n" not in panl_str or not next_str.startswith("User:"):
            raise ValueError(
                f"PANL completion verification failed ({model_key}): panl={panl_str!r}, next={next_str!r}"
            )
        return panl_idx, panl_str, next_str

    raise ValueError(f"Unknown format: {fmt}")


def get_single_digit_token_ids(tokenizer: Any) -> list[int]:
    """Return the exact token IDs for single ASCII digits '0'..'9' (used for numeric strict-prefix stopping)."""
    ids: set[int] = set()
    for ch in "0123456789":
        toks = tokenizer.encode(ch, add_special_tokens=False)
        if len(toks) == 1:
            ids.add(toks[0])
    # Also include any multi-digit tokens if tokenizer had them (Qwen2.5 and Gemma3 are 1-digit BPE)
    assert len(ids) == 10, f"Expected 10 single-digit token IDs, got {len(ids)}: {ids}"
    return sorted(ids)


def get_space_token_id(tokenizer: Any) -> int | None:
    toks = tokenizer.encode(" ", add_special_tokens=False)
    return toks[0] if len(toks) == 1 else None


def analyze_candidate_tokens(
    gold_str: str | None,
    foil_str: str | None,
    tokenizer: Any,
    fmt: str,
) -> dict[str, Any]:
    """Tokenize (gold, foil, UNKNOWN) identically to Stage 0 and compute first diverging position.

    Returns dict with:
      - g_ids, f_ids, u_ids
      - shared_prefix_ids: list[int] of length d (0 if gold or foil missing)
      - d: int (number of shared leading tokens)
      - is_strict_prefix: bool (True if one candidate is an exact token prefix of the other)
      - short_side: 'gold' | 'foil' | None (which side terminates at d when is_strict_prefix)
      - g_div_tok: int | None (token ID of gold at d, or None if gold is the shorter strict prefix)
      - f_div_tok: int | None (token ID of foil at d, or None if foil is the shorter strict prefix)
    """
    pfx = " " if fmt == "completion" else ""
    u_ids = tokenizer.encode(pfx + "UNKNOWN", add_special_tokens=False)

    g_ids: list[int] | None = None
    if gold_str is not None and pd.notna(gold_str) and str(gold_str).strip():
        enc = tokenizer.encode(pfx + str(gold_str).strip(), add_special_tokens=False)
        g_ids = enc if enc else None

    f_ids: list[int] | None = None
    if foil_str is not None and pd.notna(foil_str) and str(foil_str).strip():
        enc = tokenizer.encode(pfx + str(foil_str).strip(), add_special_tokens=False)
        f_ids = enc if enc else None

    if not g_ids or not f_ids:
        return {
            "g_ids": g_ids,
            "f_ids": f_ids,
            "u_ids": u_ids,
            "shared_prefix_ids": [],
            "d": 0,
            "is_strict_prefix": False,
            "short_side": None,
            "g_div_tok": g_ids[0] if g_ids else None,
            "f_div_tok": f_ids[0] if f_ids else None,
        }

    d = 0
    while d < len(g_ids) and d < len(f_ids) and g_ids[d] == f_ids[d]:
        d += 1

    shared = g_ids[:d]
    if d < len(g_ids) and d < len(f_ids):
        return {
            "g_ids": g_ids,
            "f_ids": f_ids,
            "u_ids": u_ids,
            "shared_prefix_ids": shared,
            "d": d,
            "is_strict_prefix": False,
            "short_side": None,
            "g_div_tok": g_ids[d],
            "f_div_tok": f_ids[d],
        }

    # Strict prefix case (all 12 in Stage 0 are power-of-10 numeric pairs like '300' vs '30')
    if len(g_ids) < len(f_ids):
        short_side = "gold"
        g_div_tok = None
        f_div_tok = f_ids[d]
    elif len(f_ids) < len(g_ids):
        short_side = "foil"
        g_div_tok = g_ids[d]
        f_div_tok = None
    else:
        # Identical tokenizations (should never occur on Stage 0 factual items)
        short_side = "equal"
        g_div_tok = None
        f_div_tok = None

    return {
        "g_ids": g_ids,
        "f_ids": f_ids,
        "u_ids": u_ids,
        "shared_prefix_ids": shared,
        "d": d,
        "is_strict_prefix": True,
        "short_side": short_side,
        "g_div_tok": g_div_tok,
        "f_div_tok": f_div_tok,
    }


def filter_stage1_trials(
    df_trials: pd.DataFrame,
    model_key: str,
    fmt: str,
    include_ablations: bool = True,
    include_ab_fc: bool = False,
    smoke_item_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Filter Stage 0 trials for one (model, format) run cleanly and deterministically."""
    sub = df_trials[(df_trials["model"] == model_key) & (df_trials["format"] == fmt)].copy()
    if smoke_item_ids is not None:
        sub = sub[sub["item_id"].isin(smoke_item_ids)].copy()

    allowed_factual = set(ALL_FACTUAL_CONDITIONS if include_ablations else CORE_FACTUAL_CONDITIONS)
    is_factual = (sub["dataset"] != "abstention_bench") & sub["condition"].isin(allowed_factual)
    if include_ab_fc:
        is_ab = sub["dataset"] == "abstention_bench"
    else:
        is_ab = (sub["dataset"] == "abstention_bench") & (sub["abstention_mode"] == "unknown_allowed")

    sub = sub[is_factual | is_ab].copy()
    # Stable deterministic ordering
    sub = sub.sort_values(
        ["dataset", "condition", "abstention_mode", "item_id"], kind="mergesort"
    ).reset_index(drop=True)
    return sub


__all__ = [
    "SEED",
    "EXPECTED_MANIFEST_SHA_PREFIX",
    "STAGE0_DIR",
    "DEFAULT_STAGE1_DIR",
    "STAGE1_RUN_SPECS",
    "CORE_FACTUAL_CONDITIONS",
    "OPTIONAL_ABLATION_CONDITIONS",
    "ALL_FACTUAL_CONDITIONS",
    "MULTI_TURN_CONDITIONS",
    "MODEL_CATALOG",
    "run_key",
    "atomic_write_bytes",
    "save_json",
    "atomic_torch_save",
    "atomic_to_parquet",
    "load_stage0_manifest",
    "load_stage0_trials",
    "build_entity_group_map",
    "select_smoke_item_ids",
    "get_backbone_modules",
    "find_panl_index",
    "get_single_digit_token_ids",
    "get_space_token_id",
    "analyze_candidate_tokens",
    "filter_stage1_trials",
]
