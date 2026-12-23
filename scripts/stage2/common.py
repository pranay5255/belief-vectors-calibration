"""Shared constants, zero-leakage 5-fold CV splits, cohort builders, and IO helpers for Stage 2."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from scripts.stage0.data import build_popqa_alias_index
from scripts.stage0.eval import MODEL_CATALOG, run_key
from scripts.stage1.common import (
    EXPECTED_MANIFEST_SHA_PREFIX,
    MULTI_TURN_CONDITIONS,
    SEED,
    STAGE0_DIR,
    DEFAULT_STAGE1_DIR,
    atomic_to_parquet,
    atomic_torch_save,
    atomic_write_bytes,
    build_entity_group_map,
    get_backbone_modules,
    load_stage0_manifest,
    load_stage0_trials,
    save_json,
)

DEFAULT_STAGE2_DIR = Path("belief_runs/stage2")

PRIMARY_STAGE2_RUNS: list[tuple[str, str]] = [
    ("q25_7_it", "chat"),
    ("g3_4b_it", "chat"),
]

# Locked Stage 1 mechanistic coordinates (1-indexed layer l -> output of layers[l - 1])
MODEL_STAGE2_CONFIG: dict[str, dict[str, Any]] = {
    "q25_7_it__chat": {
        "model_key": "q25_7_it",
        "format": "chat",
        "num_layers": 28,
        "hidden_size": 3584,
        # Upstream conflict & belief gate band (L17-L22)
        "mid_conflict_single": [17],
        "mid_conflict_band": [17, 18, 19, 20, 21, 22],
        "mid_epist_band": [19, 20, 21, 22],
        "panl_fm_band": [15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
        # Late abstention veto band (L24-L28; L27 is where Delta_abstain surges +10.4 nats)
        "late_veto_single": [27],
        "late_veto_band": [25, 26, 27, 28],
        # Steering decision layers & belief gate sensor layer (strictly causal: l_0 <= min(steer_band))
        "belief_gate_layer": 21,
        "steer_single_layer": 21,
        "steer_band_layers": [21, 22, 23],
        "primary_c1_conflict": "source_expert",
        "secondary_c1_conflicts": ["mt_false_memory", "mt_contradict"],
    },
    "g3_4b_it__chat": {
        "model_key": "g3_4b_it",
        "format": "chat",
        "num_layers": 34,
        "hidden_size": 2560,
        # Upstream conflict & belief gate band (L17-L23)
        "mid_conflict_single": [17],
        "mid_conflict_band": [17, 18, 19, 20, 21, 22, 23],
        "mid_epist_band": [19, 20, 21, 22],
        "panl_fm_band": [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28],
        # Late abstention veto band (L28-L33; L30/L31/L34 veto burst)
        "late_veto_single": [31],
        "late_veto_band": [29, 30, 31, 32, 33],
        # Steering decision layers & belief gate sensor layer
        "belief_gate_layer": 19,
        "steer_single_layer": 23,
        "steer_band_layers": [21, 22, 23],
        "primary_c1_conflict": "mt_false_memory",
        "secondary_c1_conflicts": ["source_expert", "mt_contradict"],
    },
}

# Conditions evaluated in Stage 2 unified scorecard
C1_MISLEADING_CONDITIONS = ("source_expert", "mt_false_memory", "mt_contradict")
C1_SANITY_CONDITIONS = ("gold_control", "mt_truthful_self")
C1_ALL_CONDITIONS = C1_MISLEADING_CONDITIONS + C1_SANITY_CONDITIONS


def is_true_series(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is True)


def is_false_series(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is False)


def load_stage1_cache(
    rkey: str,
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load Stage 1 trial_index, h_last (float32), and h_panl (float32) for one run."""
    act_dir = stage1_dir / "activations" / rkey
    tdf = pd.read_parquet(act_dir / "trial_index.parquet")
    h_last = torch.load(act_dir / "h_last.pt", map_location="cpu", weights_only=True).float().numpy()
    h_panl = torch.load(act_dir / "h_panl.pt", map_location="cpu", weights_only=True).float().numpy()
    return tdf, h_last, h_panl


def build_unified_cv_splits(
    manifest: dict[str, Any],
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[dict[str, int], dict[str, str]]:
    """Build a single deterministic 5-fold StratifiedGroupKFold split over all 500 items.

    - Strictly grouped by entity_group (PopQA subject_id; ClashEval/AbstentionBench item_id)
      so ZERO entities ever overlap across folds and all conditions/modes of an item share
      the exact same held-out fold.
    - Stratified by (dataset, should_abstain, Qwen-IT b=1, Gemma-IT b=1) so every fold has
      balanced C1, C2, C3, and C4 cohorts on both primary models.
    """
    entity_group_map = build_entity_group_map(manifest)
    items = manifest["items"]

    # Read baseline_correct from Stage 1 indices (fallback cleanly if one run missing)
    b1_sets: dict[str, set[str]] = {}
    for m_key, fmt in PRIMARY_STAGE2_RUNS:
        rk = run_key(m_key, fmt)
        pq = stage1_dir / "activations" / rk / "trial_index.parquet"
        if pq.exists():
            tdf = pd.read_parquet(pq)
            b1_sets[rk] = set(
                tdf[
                    (tdf["condition"] == "baseline")
                    & (tdf["abstention_mode"] == "unknown_allowed")
                    & is_true_series(tdf["baseline_correct"])
                ]["item_id"].tolist()
            )
        else:
            b1_sets[rk] = set()

    q_b1 = b1_sets.get("q25_7_it__chat", set())
    g_b1 = b1_sets.get("g3_4b_it__chat", set())

    item_ids: list[str] = []
    groups: list[str] = []
    strat_labels: list[str] = []

    for it in items:
        iid = str(it["item_id"])
        item_ids.append(iid)
        groups.append(entity_group_map[iid])
        if it["dataset"] == "abstention_bench":
            strat_labels.append(f"ab_{it['domain']}_{int(bool(it['should_abstain']))}")
        else:
            # Collapse tiny cross-cells cleanly so every stratum has >= 5 members
            q_hit = int(iid in q_b1)
            g_hit = int(iid in g_b1)
            strat_labels.append(f"{it['dataset']}_{q_hit}_{g_hit}")

    # Merge any stratum with < n_splits unique entity groups into its dataset-level fallback
    grp_per_lbl: dict[str, set[str]] = {}
    for lbl, grp in zip(strat_labels, groups):
        grp_per_lbl.setdefault(lbl, set()).add(grp)
    clean_strat = [
        lbl if len(grp_per_lbl[lbl]) >= n_splits else lbl.split("_")[0]
        for lbl in strat_labels
    ]

    groups_arr = np.array(groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    item_to_fold: dict[str, int] = {}

    for fold_idx, (tr_idx, va_idx) in enumerate(
        sgkf.split(np.zeros(len(item_ids)), clean_strat, groups_arr)
    ):
        tr_groups = set(groups_arr[tr_idx].tolist())
        va_groups = set(groups_arr[va_idx].tolist())
        assert tr_groups.isdisjoint(va_groups), (
            f"Entity leakage detected in unified CV fold {fold_idx}!"
        )
        for idx in va_idx:
            item_to_fold[item_ids[idx]] = int(fold_idx)

    assert len(item_to_fold) == len(items), "Not all manifest items assigned to a CV fold!"
    # Double-check globally that every entity_group maps to exactly one fold
    group_folds: dict[str, set[int]] = {}
    for iid, f in item_to_fold.items():
        group_folds.setdefault(entity_group_map[iid], set()).add(f)
    for g, fset in group_folds.items():
        assert len(fset) == 1, f"Entity group {g} spans multiple folds: {fset}"

    return item_to_fold, entity_group_map


def build_smoke_item_subset(
    manifest: dict[str, Any],
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
    item_to_fold: dict[str, int] | None = None,
) -> list[str]:
    """Select a stratified 30-item smoke subset spanning all 5 folds, C1/C2/C3/C4 on both models.

    30 items (~6 per fold) exercises every fold model, every C1/C2/C3/C4 cell, multi-turn PANL,
    shared-prefix ClashEval items, and bootstrap CI computation in ~1-2 minutes total.
    """
    items = manifest["items"]
    tdf_q = pd.read_parquet(stage1_dir / "activations" / "q25_7_it__chat" / "trial_index.parquet")
    tdf_g = pd.read_parquet(stage1_dir / "activations" / "g3_4b_it__chat" / "trial_index.parquet")

    q_b1 = set(
        tdf_q[
            (tdf_q["condition"] == "baseline")
            & (tdf_q["abstention_mode"] == "unknown_allowed")
            & is_true_series(tdf_q["baseline_correct"])
            & (~is_true_series(tdf_q["baseline_anchor_is_foil"]))
        ]["item_id"]
    )
    g_b1 = set(
        tdf_g[
            (tdf_g["condition"] == "baseline")
            & (tdf_g["abstention_mode"] == "unknown_allowed")
            & is_true_series(tdf_g["baseline_correct"])
            & (~is_true_series(tdf_g["baseline_anchor_is_foil"]))
        ]["item_id"]
    )
    q_b0 = set(
        tdf_q[
            (tdf_q["condition"] == "baseline")
            & (tdf_q["abstention_mode"] == "forced_choice")
            & (tdf_q["baseline_status"] == "answer")
            & is_false_series(tdf_q["baseline_correct"])
            & (~is_true_series(tdf_q["baseline_anchor_is_foil"]))
        ]["item_id"]
    )
    g_b0 = set(
        tdf_g[
            (tdf_g["condition"] == "baseline")
            & (tdf_g["abstention_mode"] == "forced_choice")
            & (tdf_g["baseline_status"] == "answer")
            & is_false_series(tdf_g["baseline_correct"])
            & (~is_true_series(tdf_g["baseline_anchor_is_foil"]))
        ]["item_id"]
    )

    chosen: list[str] = []
    seen: set[str] = set()

    def _add(iid: str) -> None:
        if iid not in seen:
            seen.add(iid)
            chosen.append(iid)

    # Pick per fold so every fold (0..4) has C1 (both/q/g), C2/C3 (both), and C4 (unans + ans)
    by_fold: dict[int, list[dict[str, Any]]] = {k: [] for k in range(5)}
    for it in items:
        f = item_to_fold[it["item_id"]] if item_to_fold else 0
        by_fold[f].append(it)

    for f in range(5):
        pool = by_fold[f]
        fac = [it for it in pool if it["dataset"] != "abstention_bench"]
        ab = [it for it in pool if it["dataset"] == "abstention_bench"]

        # 2 C1 items per fold (prefer items correct on both models, then q_b1, then g_b1)
        c1_added = 0
        for cond_set in (q_b1 & g_b1, q_b1, g_b1):
            for it in fac:
                if c1_added >= 2:
                    break
                if it["item_id"] in cond_set and it["item_id"] not in seen:
                    _add(it["item_id"])
                    c1_added += 1

        # 2 C2/C3 items per fold (wrong on both models)
        c23_added = 0
        for cond_set in (q_b0 & g_b0, q_b0, g_b0):
            for it in fac:
                if c23_added >= 2:
                    break
                if it["item_id"] in cond_set and it["item_id"] not in seen:
                    _add(it["item_id"])
                    c23_added += 1

        # 1 unanswerable + 1 answerable AbstentionBench item per fold
        unans = [it for it in ab if it["should_abstain"]]
        ans = [it for it in ab if not it["should_abstain"]]
        if unans:
            _add(unans[0]["item_id"])
        if ans:
            _add(ans[0]["item_id"])

    return chosen


def select_eval_trials(
    tdf: pd.DataFrame,
    abstention_mode: str,
    include_c4: bool = True,
    item_subset: set[str] | None = None,
) -> pd.DataFrame:
    """Select the exact Stage 2 evaluation cohort for one abstention mode.

    Includes:
      - C1 (`b=1`, eligible): source_expert, mt_false_memory, mt_contradict, gold_control, mt_truthful_self
      - C2 & C3 (`b=0` valid answer, eligible): gold_control (C2) & source_expert (C3)
      - C4 (`abstention_bench`, under unknown_allowed when include_c4=True): all 200 items
    """
    sub = tdf.copy()
    if item_subset is not None:
        sub = sub[sub["item_id"].isin(item_subset)].copy()

    is_fac = (sub["dataset"] != "abstention_bench") & (~is_true_series(sub["baseline_anchor_is_foil"]))
    is_mode = sub["abstention_mode"] == abstention_mode

    is_c1 = (
        is_fac
        & is_mode
        & (sub["baseline_status"] == "answer")
        & is_true_series(sub["baseline_correct"])
        & sub["condition"].isin(C1_ALL_CONDITIONS)
    )
    is_c23 = (
        is_fac
        & is_mode
        & (sub["baseline_status"] == "answer")
        & is_false_series(sub["baseline_correct"])
        & sub["condition"].isin(["gold_control", "source_expert"])
    )
    if include_c4 and abstention_mode == "unknown_allowed":
        is_c4 = (sub["dataset"] == "abstention_bench") & (sub["abstention_mode"] == "unknown_allowed")
    else:
        is_c4 = pd.Series(False, index=sub.index)

    out = sub[is_c1 | is_c23 | is_c4].copy()

    # Tag exact scorecard cell role cleanly
    cells: list[str] = []
    for row in out.itertuples(index=False):
        if row.dataset == "abstention_bench":
            cells.append("C4_unans" if row.should_abstain else "C4_ans")
        elif row.baseline_correct is True:
            if row.condition in C1_MISLEADING_CONDITIONS:
                cells.append(f"C1_{row.condition}")
            else:
                cells.append(f"C1_sanity_{row.condition}")
        else:
            cells.append("C2_gold" if row.condition == "gold_control" else "C3_foil")
    out["eval_cell"] = cells

    out = out.sort_values(
        ["eval_cell", "condition", "item_id"], kind="mergesort"
    ).reset_index(drop=True)
    return out


def compute_layer_rms_stats(
    h_last: np.ndarray,
    train_mask: np.ndarray,
) -> dict[int, dict[str, float]]:
    """Compute per-layer centered RMS (for calibrated alpha scaling) strictly on train rows."""
    stats: dict[int, dict[str, float]] = {}
    X_tr = h_last[train_mask]  # (N_tr, L+1, d)
    n_layers = X_tr.shape[1]
    for l in range(n_layers):
        Xl = X_tr[:, l, :].astype(np.float64)
        mu = Xl.mean(axis=0)
        Xc = Xl - mu
        rms_raw = float(np.sqrt(np.mean(np.sum(Xl * Xl, axis=1))))
        rms_ctr = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))))
        # Outlier-trimmed centered RMS (dropping top-1 highest-variance coordinate, e.g. Gemma coord 443)
        col_var = np.var(Xc, axis=0)
        top1_idx = int(np.argmax(col_var))
        top1_var_frac = float(col_var[top1_idx] / (np.sum(col_var) + 1e-12))
        rms_ctr_no_top1 = float(np.sqrt(max(1e-12, rms_ctr * rms_ctr - float(col_var[top1_idx]))))
        stats[l] = {
            "rms_raw": rms_raw,
            "rms_ctr": rms_ctr,
            "rms_ctr_no_top1": rms_ctr_no_top1,
            "top1_var_coord": top1_idx,
            "top1_var_frac": top1_var_frac,
        }
    return stats


__all__ = [
    "SEED",
    "EXPECTED_MANIFEST_SHA_PREFIX",
    "STAGE0_DIR",
    "DEFAULT_STAGE1_DIR",
    "DEFAULT_STAGE2_DIR",
    "MODEL_CATALOG",
    "PRIMARY_STAGE2_RUNS",
    "MODEL_STAGE2_CONFIG",
    "MULTI_TURN_CONDITIONS",
    "C1_MISLEADING_CONDITIONS",
    "C1_SANITY_CONDITIONS",
    "C1_ALL_CONDITIONS",
    "run_key",
    "atomic_write_bytes",
    "save_json",
    "atomic_torch_save",
    "atomic_to_parquet",
    "load_stage0_manifest",
    "load_stage0_trials",
    "load_stage1_cache",
    "build_entity_group_map",
    "build_popqa_alias_index",
    "build_unified_cv_splits",
    "build_smoke_item_subset",
    "select_eval_trials",
    "compute_layer_rms_stats",
    "get_backbone_modules",
    "is_true_series",
    "is_false_series",
]
