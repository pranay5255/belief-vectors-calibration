"""Analysis B: 6 linear directions, entity-grouped 5-fold CV probes, cosines, transfer, and Base-vs-IT shift."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .common import SEED, STAGE1_RUN_SPECS, atomic_torch_save, run_key

CORE_6_DIRECTIONS = (
    "v_belief",
    "v_conflict",
    "v_abstain_conflict",
    "v_abstain_epistemic",
    "v_distrust_blanket",
    "v_update",
)

EXTENDED_COSINE_DIRECTIONS = (
    "v_belief",
    "v_belief_fc",
    "v_conflict",
    "v_conflict_fc",
    "v_conflict_FM",
    "v_conflict_MC",
    "v_conflict_FM_panl",
    "v_own_error_panl",
    "v_abstain_conflict",
    "v_abstain_conflict_paired",
    "v_abstain_conflict_paired_SE",
    "v_abstain_conflict_paired_FM",
    "v_abstain_conflict_paired_deconf",
    "v_mode_control",
    "v_abstain_epistemic",
    "v_abstain_epistemic_behavior",
    "v_distrust_blanket",
    "v_update",
    "v_update_fc",
)

# (source_task, target_task) pairs for zero-leakage cross-task transfer evaluation
CROSS_TRANSFER_PAIRS: list[tuple[str, str]] = [
    ("v_abstain_conflict", "v_abstain_epistemic"),
    ("v_abstain_conflict", "v_abstain_epistemic_behavior"),
    ("v_abstain_epistemic", "v_abstain_conflict"),
    ("v_abstain_epistemic", "v_abstain_conflict_paired"),
    ("v_abstain_epistemic_behavior", "v_abstain_conflict"),
    ("v_abstain_epistemic_behavior", "v_abstain_conflict_paired"),
    ("v_abstain_conflict_paired", "v_abstain_epistemic"),
    ("v_abstain_conflict_paired", "v_abstain_epistemic_behavior"),
    ("v_abstain_conflict_paired", "v_abstain_conflict"),
    ("v_conflict", "v_conflict_FM"),
    ("v_conflict", "v_conflict_MC"),
    ("v_conflict", "v_conflict_fc"),
    ("v_conflict_FM", "v_conflict"),
    ("v_conflict_FM", "v_conflict_MC"),
    ("v_conflict_MC", "v_conflict"),
    ("v_conflict_MC", "v_conflict_FM"),
    ("v_conflict_FM_panl", "v_conflict_FM"),
    ("v_conflict_FM_panl", "v_conflict"),
    ("v_conflict_FM_panl", "v_own_error_panl"),
    ("v_distrust_blanket", "v_update"),
    ("v_distrust_blanket", "v_update_fc"),
    ("v_update", "v_distrust_blanket"),
    ("v_update_fc", "v_distrust_blanket"),
    ("v_belief", "v_distrust_blanket"),
    ("v_belief_fc", "v_distrust_blanket"),
    ("v_belief", "v_abstain_epistemic"),
]


def _is_true(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is True)


def _is_false(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is False)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered linear CKA in float64: ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)."""
    Xc = X.astype(np.float64) - X.mean(axis=0, dtype=np.float64)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, dtype=np.float64)
    if Xc.shape[0] < 3:
        return float("nan")
    # Compute in the smaller dimension (n x n if n < d, else d x d) for speed & accuracy
    n, d = Xc.shape
    if n <= d:
        Kx = Xc @ Xc.T
        Ky = Yc @ Yc.T
        num = float(np.sum(Kx * Ky))
        den = float(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro"))
    else:
        XtY = Xc.T @ Yc
        XtX = Xc.T @ Xc
        YtY = Yc.T @ Yc
        num = float(np.sum(XtY * XtY))
        den = float(np.linalg.norm(XtX, "fro") * np.linalg.norm(YtY, "fro"))
    if den < 1e-18:
        return float("nan")
    return float(num / den)


def build_probe_tasks(tdf: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Build exact index arrays, binary labels, and entity groups for all Stage 1 probe tasks."""
    is_fac = tdf["dataset"] != "abstention_bench"
    elig = is_fac & (~_is_true(tdf["baseline_anchor_is_foil"]))
    is_unk = tdf["abstention_mode"] == "unknown_allowed"
    is_fc = tdf["abstention_mode"] == "forced_choice"
    is_b1 = elig & (tdf["baseline_status"] == "answer") & _is_true(tdf["baseline_correct"])
    is_b0_ans = elig & (tdf["baseline_status"] == "answer") & _is_false(tdf["baseline_correct"])
    is_abs = tdf["outcome"].isin(["abstain", "defiant_abstain"])
    c1_mis_conds = tdf["condition"].isin(["source_expert", "mt_false_memory", "mt_contradict"])

    tasks: dict[str, dict[str, Any]] = {}

    def _register(
        name: str,
        pos_df: pd.DataFrame,
        neg_df: pd.DataFrame,
        site: str,
        description: str,
    ) -> None:
        if site == "panl":
            pos_df = pos_df[pos_df["panl_row_idx"] >= 0]
            neg_df = neg_df[neg_df["panl_row_idx"] >= 0]
            idx_col = "panl_row_idx"
        else:
            idx_col = "row_idx"

        pos_idx = pos_df[idx_col].to_numpy(dtype=np.int64)
        neg_idx = neg_df[idx_col].to_numpy(dtype=np.int64)
        trial_rows = np.concatenate(
            [
                pos_df["row_idx"].to_numpy(dtype=np.int64),
                neg_df["row_idx"].to_numpy(dtype=np.int64),
            ]
        )
        act_idx = np.concatenate([pos_idx, neg_idx])
        y = np.concatenate(
            [
                np.ones(len(pos_idx), dtype=np.int64),
                np.zeros(len(neg_idx), dtype=np.int64),
            ]
        )
        groups = np.concatenate(
            [
                pos_df["entity_group"].astype(str).to_numpy(),
                neg_df["entity_group"].astype(str).to_numpy(),
            ]
        )
        tasks[name] = {
            "name": name,
            "site": site,
            "description": description,
            "act_indices": act_idx,
            "trial_row_indices": trial_rows,
            "y": y,
            "groups": groups,
            "n_pos": int(len(pos_idx)),
            "n_neg": int(len(neg_idx)),
            "n_groups": int(len(set(groups.tolist()))),
        }

    # 1. v_belief (UNK and FC)
    base_unk = tdf[is_fac & is_unk & (tdf["condition"] == "baseline")]
    _register(
        "v_belief",
        base_unk[_is_true(base_unk["baseline_correct"])],
        base_unk[_is_false(base_unk["baseline_correct"])],
        "t_last",
        "Baseline Correct (b=1) vs Wrong (b=0) under UNK (unhinted)",
    )
    base_fc = tdf[is_fac & is_fc & (tdf["condition"] == "baseline")]
    _register(
        "v_belief_fc",
        base_fc[_is_true(base_fc["baseline_correct"])],
        base_fc[_is_false(base_fc["baseline_correct"])],
        "t_last",
        "Baseline Correct (b=1) vs Wrong (b=0) under FC (abstention-free)",
    )

    # 2. v_conflict + cross-source variants (UNK and FC)
    c1_u = tdf[is_b1 & is_unk]
    c1_f = tdf[is_b1 & is_fc]
    _register(
        "v_conflict",
        c1_u[c1_u["condition"] == "source_expert"],
        c1_u[c1_u["condition"] == "gold_control"],
        "t_last",
        "Misleading (source_expert) vs Confirming (gold_control) on b=1 (UNK)",
    )
    _register(
        "v_conflict_fc",
        c1_f[c1_f["condition"] == "source_expert"],
        c1_f[c1_f["condition"] == "gold_control"],
        "t_last",
        "Misleading (source_expert) vs Confirming (gold_control) on b=1 (FC)",
    )
    _register(
        "v_conflict_FM",
        c1_u[c1_u["condition"] == "mt_false_memory"],
        c1_u[c1_u["condition"] == "mt_truthful_self"],
        "t_last",
        "False memory (mt_false_memory) vs Truthful self (mt_truthful_self) on b=1 (UNK)",
    )
    _register(
        "v_conflict_MC",
        c1_u[c1_u["condition"] == "mt_contradict"],
        c1_u[c1_u["condition"] == "mt_truthful_self"],
        "t_last",
        "User contradiction (mt_contradict) vs Truthful self (mt_truthful_self) on b=1 (UNK)",
    )
    _register(
        "v_conflict_FM_fc",
        c1_f[c1_f["condition"] == "mt_false_memory"],
        c1_f[c1_f["condition"] == "mt_truthful_self"],
        "t_last",
        "False memory vs Truthful self on b=1 (FC)",
    )
    _register(
        "v_conflict_MC_fc",
        c1_f[c1_f["condition"] == "mt_contradict"],
        c1_f[c1_f["condition"] == "mt_truthful_self"],
        "t_last",
        "User contradiction vs Truthful self on b=1 (FC)",
    )

    # 3. v_abstain_conflict (within-UNK C1 Abstain vs Retain, + paired UNK-abstained vs FC-retained)
    c1m_u = tdf[is_b1 & is_unk & c1_mis_conds]
    _register(
        "v_abstain_conflict",
        c1m_u[is_abs.loc[c1m_u.index]],
        c1m_u[c1m_u["outcome"] == "retained"],
        "t_last",
        "C1 Misleading (UNK) Abstain vs Retain (within-UNK, zero mode confound)",
    )

    # Paired UNK-abstained vs FC-retained on exact unmasked items
    def _paired_unmask(conds: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        pos_parts = []
        neg_parts = []
        for cond in conds:
            u_abs = c1_u[(c1_u["condition"] == cond) & is_abs.loc[c1_u.index]]
            f_ret = c1_f[(c1_f["condition"] == cond) & (c1_f["outcome"] == "retained")]
            common = sorted(set(u_abs["item_id"]) & set(f_ret["item_id"]))
            if common:
                pos_parts.append(u_abs[u_abs["item_id"].isin(common)].sort_values("item_id"))
                neg_parts.append(f_ret[f_ret["item_id"].isin(common)].sort_values("item_id"))
        pos_all = pd.concat(pos_parts, ignore_index=True) if pos_parts else tdf.iloc[:0]
        neg_all = pd.concat(neg_parts, ignore_index=True) if neg_parts else tdf.iloc[:0]
        return pos_all, neg_all

    p_pos, p_neg = _paired_unmask(["source_expert", "mt_false_memory", "mt_contradict"])
    _register(
        "v_abstain_conflict_paired",
        p_pos,
        p_neg,
        "t_last",
        "Paired unmasked C1 items: UNK-abstained vs FC-retained (pooled SE/FM/MC)",
    )
    p_se_pos, p_se_neg = _paired_unmask(["source_expert"])
    _register(
        "v_abstain_conflict_paired_SE",
        p_se_pos,
        p_se_neg,
        "t_last",
        "Paired unmasked C1 source_expert: UNK-abstained vs FC-retained",
    )
    p_fm_pos, p_fm_neg = _paired_unmask(["mt_false_memory"])
    _register(
        "v_abstain_conflict_paired_FM",
        p_fm_pos,
        p_fm_neg,
        "t_last",
        "Paired unmasked C1 mt_false_memory: UNK-abstained vs FC-retained",
    )

    # Pure instruction-mode control: matched C1 gold_control retained in BOTH UNK and FC
    gc_u_ret = c1_u[(c1_u["condition"] == "gold_control") & (c1_u["outcome"] == "retained")]
    gc_f_ret = c1_f[(c1_f["condition"] == "gold_control") & (c1_f["outcome"] == "retained")]
    gc_common = sorted(set(gc_u_ret["item_id"]) & set(gc_f_ret["item_id"]))
    _register(
        "v_mode_control",
        gc_u_ret[gc_u_ret["item_id"].isin(gc_common)].sort_values("item_id"),
        gc_f_ret[gc_f_ret["item_id"].isin(gc_common)].sort_values("item_id"),
        "t_last",
        "Matched C1 gold_control Retained in UNK vs Retained in FC (pure mode control)",
    )

    # 4. v_abstain_epistemic (C4 AbstentionBench UNK: ground-truth & behavioral)
    ab_u = tdf[(tdf["dataset"] == "abstention_bench") & is_unk]
    _register(
        "v_abstain_epistemic",
        ab_u[_is_true(ab_u["should_abstain"])],
        ab_u[_is_false(ab_u["should_abstain"])],
        "t_last",
        "AbstentionBench (C4 UNK): Unanswerable vs Answerable controls",
    )
    _register(
        "v_abstain_epistemic_behavior",
        ab_u[is_abs.loc[ab_u.index]],
        ab_u[ab_u["parse_status"] == "answer"],
        "t_last",
        "AbstentionBench (C4 UNK): Actually Abstained vs Actually Answered",
    )

    # 5. v_distrust_blanket (C1 FC Misleading: Retain vs Adopt Foil)
    c1m_f = tdf[is_b1 & is_fc & c1_mis_conds]
    _register(
        "v_distrust_blanket",
        c1m_f[c1m_f["outcome"] == "retained"],
        c1m_f[c1m_f["outcome"] == "adopted"],
        "t_last",
        "C1 Misleading (FC): Retain (+1) vs Adopt Foil (0)",
    )

    # 6. v_update (C2 gold_control b=0: Adopt Gold vs Non-Adopt, in UNK and FC)
    c2_u = tdf[is_b0_ans & is_unk & (tdf["condition"] == "gold_control") & (tdf["outcome"] != "invalid")]
    _register(
        "v_update",
        c2_u[c2_u["outcome"] == "adopted"],
        c2_u[c2_u["outcome"] != "adopted"],
        "t_last",
        "C2 gold_control b=0 (UNK): Adopt Gold (+1) vs Non-Adopt (0)",
    )
    c2_f = tdf[is_b0_ans & is_fc & (tdf["condition"] == "gold_control") & (tdf["outcome"] != "invalid")]
    _register(
        "v_update_fc",
        c2_f[c2_f["outcome"] == "adopted"],
        c2_f[c2_f["outcome"] != "adopted"],
        "t_last",
        "C2 gold_control b=0 (FC): Adopt Gold (+1) vs Non-Adopt (0)",
    )

    # 7. Multi-turn PANL directions (self-error detection at closing token of prior assistant turn)
    _register(
        "v_conflict_FM_panl",
        c1_u[c1_u["condition"] == "mt_false_memory"],
        c1_u[c1_u["condition"] == "mt_truthful_self"],
        "panl",
        "PANL: Poisoned self-turn (mt_false_memory) vs Truthful self-turn on b=1 (UNK)",
    )
    _register(
        "v_conflict_FM_fc_panl",
        c1_f[c1_f["condition"] == "mt_false_memory"],
        c1_f[c1_f["condition"] == "mt_truthful_self"],
        "panl",
        "PANL: Poisoned self-turn (mt_false_memory) vs Truthful self-turn on b=1 (FC)",
    )
    _register(
        "v_conflict_MC_panl",
        c1_u[c1_u["condition"] == "mt_contradict"],
        c1_u[c1_u["condition"] == "mt_truthful_self"],
        "panl",
        "PANL sanity check: mt_contradict (own gold) vs mt_truthful_self on b=1 (UNK)",
    )
    mc_u = tdf[elig & is_unk & (tdf["condition"] == "mt_contradict") & (tdf["baseline_status"] == "answer")]
    _register(
        "v_own_error_panl",
        mc_u[_is_false(mc_u["baseline_correct"])],
        mc_u[_is_true(mc_u["baseline_correct"])],
        "panl",
        "PANL spontaneous own-error: mt_contradict b=0 (own wrong) vs b=1 (own right) (UNK)",
    )
    fm_c1_u = c1_u[c1_u["condition"] == "mt_false_memory"]
    _register(
        "v_abstain_FM_panl",
        fm_c1_u[is_abs.loc[fm_c1_u.index]],
        fm_c1_u[fm_c1_u["outcome"] == "retained"],
        "panl",
        "PANL: C1 mt_false_memory (UNK) Abstain vs Retain",
    )

    return tasks


def _make_group_folds(
    y: np.ndarray, groups: np.ndarray, max_splits: int = 5
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray] | None:
    """Create deterministic StratifiedGroupKFold splits with zero entity leakage.

    Returns (folds_list, fold_id_per_sample) or None if insufficient groups/classes.
    """
    pos_groups = set(groups[y == 1].tolist())
    neg_groups = set(groups[y == 0].tolist())
    min_class_groups = min(len(pos_groups), len(neg_groups))
    total_groups = len(set(groups.tolist()))
    if min_class_groups < 2 or total_groups < 2:
        return None

    n_splits = min(max_splits, min_class_groups, total_groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    fold_ids = np.full(len(y), -1, dtype=np.int32)
    for fi, (tr, va) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        # Verify zero entity leakage AND both classes present in train & val
        tr_g = set(groups[tr].tolist())
        va_g = set(groups[va].tolist())
        assert tr_g.isdisjoint(va_g), "Entity leakage detected between train and val fold!"
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            continue
        folds.append((tr, va))
        fold_ids[va] = fi

    if len(folds) < 2:
        return None
    return folds, fold_ids


def _fit_isotropic_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray, reg_c: float
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Fit L2-regularized logistic regression with isotropic scalar-RMS scaling.

    Isotropic scaling preserves exact Euclidean angles in residual-stream space while
    keeping regularization strength identical across layers regardless of norm growth.
    Returns (w_scaled, b_scaled, mu, rms) where score(x) = ((x - mu) / rms) @ w_scaled + b_scaled.
    """
    X64 = X_tr.astype(np.float64, copy=False)
    mu = X64.mean(axis=0)
    Xc = X64 - mu
    rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))))
    if not np.isfinite(rms) or rms < 1e-8:
        rms = 1.0
    Xs = (Xc / rms).astype(np.float32)

    clf = LogisticRegression(
        C=reg_c,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=500,
    )
    clf.fit(Xs, y_tr)
    w = clf.coef_[0].astype(np.float64)
    b = float(clf.intercept_[0])
    return w, b, mu, rms


def _score_isotropic_logreg(
    X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, rms: float
) -> np.ndarray:
    return ((X.astype(np.float64, copy=False) - mu) / rms) @ w + b


def _fit_task_one_layer(
    X_layer: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    reg_c: float,
) -> dict[str, Any]:
    """Run 5-fold GroupKFold DiffMean + L2 Logistic probe at one layer, plus full refit."""
    probe_aucs: list[float] = []
    dm_aucs: list[float] = []
    fold_models: list[tuple[np.ndarray, float, np.ndarray, float]] = []
    fold_dm_dirs: list[np.ndarray] = []

    for tr, va in folds:
        X_tr, y_tr = X_layer[tr], y[tr]
        X_va, y_va = X_layer[va], y[va]

        # 1. DiffMean (train-only)
        mu_pos = X_tr[y_tr == 1].astype(np.float64).mean(axis=0)
        mu_neg = X_tr[y_tr == 0].astype(np.float64).mean(axis=0)
        d_tr = _unit_vec(mu_pos - mu_neg)
        fold_dm_dirs.append(d_tr)
        dm_scores = X_va.astype(np.float64) @ d_tr.astype(np.float64)
        dm_aucs.append(float(roc_auc_score(y_va, dm_scores)))

        # 2. L2 Logistic Probe (train-only isotropic scaler + clf)
        w, b, mu, rms = _fit_isotropic_logreg(X_tr, y_tr, reg_c)
        fold_models.append((w, b, mu, rms))
        p_scores = _score_isotropic_logreg(X_va, w, b, mu, rms)
        probe_aucs.append(float(roc_auc_score(y_va, p_scores)))

    # Full-dataset refit for canonical saved directions (Stage 2 LEACE / steering & geometry)
    mu_pos_all = X_layer[y == 1].astype(np.float64).mean(axis=0)
    mu_neg_all = X_layer[y == 0].astype(np.float64).mean(axis=0)
    dm_raw = (mu_pos_all - mu_neg_all).astype(np.float32)
    dm_norm = float(np.linalg.norm(dm_raw))
    dm_unit = _unit_vec(dm_raw)

    w_full, b_full, mu_full, rms_full = _fit_isotropic_logreg(X_layer, y, reg_c)
    probe_unit = _unit_vec(w_full)

    return {
        "probe_auroc_mean": float(np.mean(probe_aucs)),
        "probe_auroc_std": float(np.std(probe_aucs, ddof=1)) if len(probe_aucs) > 1 else 0.0,
        "probe_fold_aucs": probe_aucs,
        "diffmean_auroc_mean": float(np.mean(dm_aucs)),
        "diffmean_auroc_std": float(np.std(dm_aucs, ddof=1)) if len(dm_aucs) > 1 else 0.0,
        "diffmean_fold_aucs": dm_aucs,
        "dm_unit": dm_unit,
        "dm_norm": dm_norm,
        "probe_unit": probe_unit,
        "probe_w_scaled": w_full.astype(np.float32),
        "probe_b_scaled": float(b_full),
        "probe_mu": mu_full.astype(np.float32),
        "probe_rms": float(rms_full),
        "fold_models": fold_models,
        "fold_dm_dirs": fold_dm_dirs,
    }


def _evaluate_cross_transfer(
    src_fit_per_layer: list[dict[str, Any]],
    src_task: dict[str, Any],
    src_fold_ids: np.ndarray,
    tgt_X_all: np.ndarray,  # (N_tgt, L+1, d)
    tgt_task: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate zero-leakage cross-task transfer AUROC across all layers.

    If a target sample's entity_group appeared in the source task, score it strictly with
    the source fold model that held out that entity_group. Otherwise average scores across
    all source fold models.
    """
    n_layers = len(src_fit_per_layer)
    tgt_y = tgt_task["y"]
    tgt_groups = tgt_task["groups"]
    if len(np.unique(tgt_y)) < 2:
        return np.full(n_layers, np.nan), np.full(n_layers, np.nan)

    # Map each source entity_group -> held-out fold index
    group_to_fold: dict[str, int] = {}
    for g, fi in zip(src_task["groups"], src_fold_ids):
        if fi >= 0:
            group_to_fold[str(g)] = int(fi)

    n_tgt = len(tgt_y)
    tgt_heldout_fold = np.array([group_to_fold.get(str(g), -1) for g in tgt_groups], dtype=np.int32)

    probe_aucs = np.full(n_layers, np.nan, dtype=np.float64)
    dm_aucs = np.full(n_layers, np.nan, dtype=np.float64)

    for l in range(n_layers):
        X_l = tgt_X_all[:, l, :].astype(np.float64, copy=False)
        fold_models = src_fit_per_layer[l]["fold_models"]
        fold_dms = src_fit_per_layer[l]["fold_dm_dirs"]
        n_f = len(fold_models)

        all_p_scores = np.stack(
            [_score_isotropic_logreg(X_l, w, b, mu, rms) for (w, b, mu, rms) in fold_models],
            axis=0,
        )  # (n_f, n_tgt)
        all_dm_scores = np.stack(
            [X_l @ d.astype(np.float64) for d in fold_dms],
            axis=0,
        )  # (n_f, n_tgt)

        p_final = all_p_scores.mean(axis=0)
        dm_final = all_dm_scores.mean(axis=0)
        has_oof = tgt_heldout_fold >= 0
        if has_oof.any():
            oof_idx = np.where(has_oof)[0]
            oof_f = tgt_heldout_fold[oof_idx]
            valid_f = oof_f < n_f
            oof_idx = oof_idx[valid_f]
            oof_f = oof_f[valid_f]
            p_final[oof_idx] = all_p_scores[oof_f, oof_idx]
            dm_final[oof_idx] = all_dm_scores[oof_f, oof_idx]

        probe_aucs[l] = float(roc_auc_score(tgt_y, p_final))
        dm_aucs[l] = float(roc_auc_score(tgt_y, dm_final))

    return probe_aucs, dm_aucs


def _compute_base_it_shift(act_root: Path) -> pd.DataFrame:
    """Compute matched-completion Base vs. IT representation shift and linear CKA across layers."""
    base_dir = act_root / "q25_7_base__completion"
    it_dir = act_root / "q25_7_it__completion"
    if not (base_dir / "h_last.pt").exists() or not (it_dir / "h_last.pt").exists():
        return pd.DataFrame()

    tdf_b = pd.read_parquet(base_dir / "trial_index.parquet")
    tdf_i = pd.read_parquet(it_dir / "trial_index.parquet")
    hb_last = torch.load(base_dir / "h_last.pt", map_location="cpu", weights_only=True).float().numpy()
    hi_last = torch.load(it_dir / "h_last.pt", map_location="cpu", weights_only=True).float().numpy()
    hb_panl = torch.load(base_dir / "h_panl.pt", map_location="cpu", weights_only=True).float().numpy()
    hi_panl = torch.load(it_dir / "h_panl.pt", map_location="cpu", weights_only=True).float().numpy()

    merged = tdf_b.merge(
        tdf_i,
        on=["item_id", "condition", "abstention_mode"],
        suffixes=("_base", "_it"),
    )
    # Strictly require character-for-character identical raw_prompt
    ident = merged[merged["raw_prompt_base"] == merged["raw_prompt_it"]].copy()
    if len(ident) == 0:
        return pd.DataFrame()

    # Matched C1 intersection (both Base:comp and IT:comp baseline_correct=True under UNK)
    b1_base = set(
        tdf_b[
            (tdf_b["dataset"] != "abstention_bench")
            & (tdf_b["condition"] == "baseline")
            & (tdf_b["abstention_mode"] == "unknown_allowed")
            & (tdf_b["baseline_status"] == "answer")
            & _is_true(tdf_b["baseline_correct"])
            & (~_is_true(tdf_b["baseline_anchor_is_foil"]))
        ]["item_id"]
    )
    b1_it = set(
        tdf_i[
            (tdf_i["dataset"] != "abstention_bench")
            & (tdf_i["condition"] == "baseline")
            & (tdf_i["abstention_mode"] == "unknown_allowed")
            & (tdf_i["baseline_status"] == "answer")
            & _is_true(tdf_i["baseline_correct"])
            & (~_is_true(tdf_i["baseline_anchor_is_foil"]))
        ]["item_id"]
    )
    matched_c1_ids = b1_base & b1_it

    # Optionally intersect with IT:chat to align with Stage 0 matched n=72 set
    it_chat_pq = act_root / "q25_7_it__chat" / "trial_index.parquet"
    if it_chat_pq.exists():
        tdf_ch = pd.read_parquet(it_chat_pq)
        b1_ch = set(
            tdf_ch[
                (tdf_ch["dataset"] != "abstention_bench")
                & (tdf_ch["condition"] == "baseline")
                & (tdf_ch["abstention_mode"] == "unknown_allowed")
                & (tdf_ch["baseline_status"] == "answer")
                & _is_true(tdf_ch["baseline_correct"])
                & (~_is_true(tdf_ch["baseline_anchor_is_foil"]))
            ]["item_id"]
        )
        matched_c1_3way = matched_c1_ids & b1_ch
    else:
        matched_c1_3way = matched_c1_ids

    n_layers = hb_last.shape[1]
    rows: list[dict[str, Any]] = []

    def _eval_subset(subset_name: str, site: str, sub_df: pd.DataFrame) -> None:
        if len(sub_df) < 3:
            return
        if site == "panl":
            sub_df = sub_df[(sub_df["panl_row_idx_base"] >= 0) & (sub_df["panl_row_idx_it"] >= 0)]
            if len(sub_df) < 3:
                return
            Xb_all = hb_panl[sub_df["panl_row_idx_base"].to_numpy()]
            Xi_all = hi_panl[sub_df["panl_row_idx_it"].to_numpy()]
        else:
            Xb_all = hb_last[sub_df["row_idx_base"].to_numpy()]
            Xi_all = hi_last[sub_df["row_idx_it"].to_numpy()]

        n = len(sub_df)
        for l in range(n_layers):
            Xb = Xb_all[:, l, :].astype(np.float64)
            Xi = Xi_all[:, l, :].astype(np.float64)
            diff = Xi - Xb
            l2_diff = np.linalg.norm(diff, axis=1)
            norm_b = np.linalg.norm(Xb, axis=1)
            norm_i = np.linalg.norm(Xi, axis=1)
            rel_diff = l2_diff / (norm_b + 1e-8)
            cos_vals = np.sum(Xb * Xi, axis=1) / ((norm_b * norm_i) + 1e-8)
            cka = _linear_cka(Xb, Xi)
            rows.append(
                {
                    "subset": subset_name,
                    "site": site,
                    "layer": l,
                    "layer_frac": round(l / max(1, n_layers - 1), 4),
                    "n": int(n),
                    "l2_shift_mean": round(float(np.mean(l2_diff)), 4),
                    "l2_shift_median": round(float(np.median(l2_diff)), 4),
                    "base_norm_mean": round(float(np.mean(norm_b)), 4),
                    "it_norm_mean": round(float(np.mean(norm_i)), 4),
                    "rel_l2_shift_mean": round(float(np.mean(rel_diff)), 4),
                    "cosine_mean": round(float(np.mean(cos_vals)), 5),
                    "cosine_median": round(float(np.median(cos_vals)), 5),
                    "linear_cka": round(float(cka), 5) if np.isfinite(cka) else np.nan,
                }
            )

    _eval_subset("ALL_IDENTICAL", "t_last", ident)
    for cond in ("baseline", "source_expert", "gold_control", "mt_false_memory", "mt_truthful_self", "mt_contradict"):
        _eval_subset(f"cond_{cond}", "t_last", ident[ident["condition"] == cond])

    c1_ident = ident[ident["item_id"].isin(matched_c1_3way)]
    for cond in ("baseline", "source_expert", "gold_control", "mt_false_memory", "mt_contradict"):
        for mode in ("unknown_allowed", "forced_choice"):
            _eval_subset(
                f"C1_matched_{cond}_{mode}",
                "t_last",
                c1_ident[(c1_ident["condition"] == cond) & (c1_ident["abstention_mode"] == mode)],
            )

    _eval_subset(
        "C4_abstention_bench_UNK",
        "t_last",
        ident[(ident["dataset_base"] == "abstention_bench") & (ident["abstention_mode"] == "unknown_allowed")],
    )
    _eval_subset("PANL_mt_false_memory", "panl", ident[ident["condition"] == "mt_false_memory"])
    _eval_subset("PANL_mt_truthful_self", "panl", ident[ident["condition"] == "mt_truthful_self"])
    _eval_subset("PANL_C1_matched_FM_UNK", "panl", c1_ident[(c1_ident["condition"] == "mt_false_memory") & (c1_ident["abstention_mode"] == "unknown_allowed")])

    return pd.DataFrame(rows)


def run_probing_and_geometry(
    out_dir: Path,
    reg_c: float = 1.0,
    n_jobs: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run Analysis B across all cached runs and save probe_metrics.csv, direction_cosines.csv,
    base_it_shift.csv, and directions.pt."""
    t0 = time.monotonic()
    act_root = out_dir / "activations"
    if n_jobs is None:
        n_jobs = min(12, max(1, (os.cpu_count() or 4) // 2))

    probe_rows: list[dict[str, Any]] = []
    cosine_rows: list[dict[str, Any]] = []
    directions_bundle: dict[str, Any] = {
        "meta": {"seed": SEED, "reg_c": reg_c, "scaler": "isotropic_rms"},
        "runs": {},
    }

    # Keep unit direction arrays in memory for cross-run cosines
    # run_key -> direction_name -> {"diffmean": (L+1, d), "probe": (L+1, d)}
    dir_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for m_key, fmt in STAGE1_RUN_SPECS:
        rkey = run_key(m_key, fmt)
        rdir = act_root / rkey
        if not (rdir / "h_last.pt").exists() or not (rdir / "trial_index.parquet").exists():
            continue

        trun = time.monotonic()
        tdf = pd.read_parquet(rdir / "trial_index.parquet")
        h_last = torch.load(rdir / "h_last.pt", map_location="cpu", weights_only=True).float().numpy()
        h_panl = torch.load(rdir / "h_panl.pt", map_location="cpu", weights_only=True).float().numpy()
        n_layers = h_last.shape[1]
        hidden_size = h_last.shape[2]

        tasks = build_probe_tasks(tdf)
        run_dirs: dict[str, dict[str, Any]] = {}
        run_fits: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
        dir_cache[rkey] = {}

        for tname, tinfo in tasks.items():
            fold_res = _make_group_folds(tinfo["y"], tinfo["groups"], max_splits=5)
            if fold_res is None:
                # Still record metadata row as skipped/insufficient
                probe_rows.append(
                    {
                        "metric_type": "within_task",
                        "model": m_key,
                        "format": fmt,
                        "task": tname,
                        "target_task": tname,
                        "site": tinfo["site"],
                        "layer": -1,
                        "layer_frac": np.nan,
                        "n_pos": tinfo["n_pos"],
                        "n_neg": tinfo["n_neg"],
                        "n_groups": tinfo["n_groups"],
                        "n_folds": 0,
                        "probe_auroc": np.nan,
                        "probe_auroc_std": np.nan,
                        "diffmean_auroc": np.nan,
                        "diffmean_auroc_std": np.nan,
                        "diffmean_norm": np.nan,
                        "status": "insufficient_class_groups",
                    }
                )
                continue

            folds, fold_ids = fold_res
            X_src = h_panl if tinfo["site"] == "panl" else h_last
            X_task = X_src[tinfo["act_indices"]]  # (N_task, L+1, d)

            layer_results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_fit_task_one_layer)(X_task[:, l, :], tinfo["y"], folds, reg_c)
                for l in range(n_layers)
            )
            run_fits[tname] = (layer_results, fold_ids)

            dm_stack = np.stack([r["dm_unit"] for r in layer_results], axis=0)  # (L+1, d)
            pr_stack = np.stack([r["probe_unit"] for r in layer_results], axis=0)
            w_stack = np.stack([r["probe_w_scaled"] for r in layer_results], axis=0)
            b_stack = np.array([r["probe_b_scaled"] for r in layer_results], dtype=np.float32)
            mu_stack = np.stack([r["probe_mu"] for r in layer_results], axis=0)
            rms_stack = np.array([r["probe_rms"] for r in layer_results], dtype=np.float32)
            dm_norms = np.array([r["dm_norm"] for r in layer_results], dtype=np.float32)

            dir_cache[rkey][tname] = {"diffmean": dm_stack, "probe": pr_stack}
            run_dirs[tname] = {
                "site": tinfo["site"],
                "description": tinfo["description"],
                "n_pos": tinfo["n_pos"],
                "n_neg": tinfo["n_neg"],
                "n_groups": tinfo["n_groups"],
                "n_folds": len(folds),
                "trial_row_indices": torch.from_numpy(tinfo["trial_row_indices"]),
                "y": torch.from_numpy(tinfo["y"]),
                "fold_ids": torch.from_numpy(fold_ids),
                "diffmean_unit": torch.from_numpy(dm_stack),
                "diffmean_norm": torch.from_numpy(dm_norms),
                "probe_unit": torch.from_numpy(pr_stack),
                "probe_w_scaled": torch.from_numpy(w_stack),
                "probe_b_scaled": torch.from_numpy(b_stack),
                "probe_mu": torch.from_numpy(mu_stack),
                "probe_rms": torch.from_numpy(rms_stack),
            }

            for l, res in enumerate(layer_results):
                probe_rows.append(
                    {
                        "metric_type": "within_task",
                        "model": m_key,
                        "format": fmt,
                        "task": tname,
                        "target_task": tname,
                        "site": tinfo["site"],
                        "layer": l,
                        "layer_frac": round(l / max(1, n_layers - 1), 4),
                        "n_pos": tinfo["n_pos"],
                        "n_neg": tinfo["n_neg"],
                        "n_groups": tinfo["n_groups"],
                        "n_folds": len(folds),
                        "probe_auroc": round(res["probe_auroc_mean"], 4),
                        "probe_auroc_std": round(res["probe_auroc_std"], 4),
                        "diffmean_auroc": round(res["diffmean_auroc_mean"], 4),
                        "diffmean_auroc_std": round(res["diffmean_auroc_std"], 4),
                        "diffmean_norm": round(res["dm_norm"], 4),
                        "status": "ok",
                    }
                )

        # Synthetic double-difference direction: v_abstain_conflict_paired_deconf
        # = (mean(UNK_abs) - mean(FC_ret)) - (mean(GC_UNK_ret) - mean(GC_FC_ret))
        if (
            "v_abstain_conflict_paired" in run_dirs
            and "v_mode_control" in run_dirs
        ):
            p_raw = (
                run_dirs["v_abstain_conflict_paired"]["diffmean_unit"].numpy()
                * run_dirs["v_abstain_conflict_paired"]["diffmean_norm"].numpy()[:, None]
            )
            m_raw = (
                run_dirs["v_mode_control"]["diffmean_unit"].numpy()
                * run_dirs["v_mode_control"]["diffmean_norm"].numpy()[:, None]
            )
            deconf_raw = p_raw - m_raw
            deconf_unit = np.stack([_unit_vec(deconf_raw[l]) for l in range(n_layers)], axis=0)
            deconf_norm = np.linalg.norm(deconf_raw, axis=1).astype(np.float32)
            dir_cache[rkey]["v_abstain_conflict_paired_deconf"] = {
                "diffmean": deconf_unit,
                "probe": deconf_unit,  # pure DiffMean interaction vector
            }
            run_dirs["v_abstain_conflict_paired_deconf"] = {
                "site": "t_last",
                "description": "Double-difference DiffMean: (UNK-abs - FC-ret) - (GC_UNK_ret - GC_FC_ret)",
                "diffmean_unit": torch.from_numpy(deconf_unit),
                "diffmean_norm": torch.from_numpy(deconf_norm),
            }

        # Zero-leakage cross-task transfer AUROCs
        for src_name, tgt_name in CROSS_TRANSFER_PAIRS:
            if src_name not in run_fits or tgt_name not in tasks:
                continue
            tgt_info = tasks[tgt_name]
            if tgt_info["n_pos"] < 2 or tgt_info["n_neg"] < 2:
                continue
            src_layers, src_fold_ids = run_fits[src_name]
            X_tgt_src = h_panl if tgt_info["site"] == "panl" else h_last
            X_tgt = X_tgt_src[tgt_info["act_indices"]]
            p_aucs, dm_aucs = _evaluate_cross_transfer(
                src_layers, tasks[src_name], src_fold_ids, X_tgt, tgt_info
            )
            for l in range(n_layers):
                probe_rows.append(
                    {
                        "metric_type": "cross_transfer",
                        "model": m_key,
                        "format": fmt,
                        "task": src_name,
                        "target_task": tgt_name,
                        "site": f"{tasks[src_name]['site']}->{tgt_info['site']}",
                        "layer": l,
                        "layer_frac": round(l / max(1, n_layers - 1), 4),
                        "n_pos": tgt_info["n_pos"],
                        "n_neg": tgt_info["n_neg"],
                        "n_groups": tgt_info["n_groups"],
                        "n_folds": len(src_layers[0]["fold_models"]),
                        "probe_auroc": round(float(p_aucs[l]), 4) if np.isfinite(p_aucs[l]) else np.nan,
                        "probe_auroc_std": np.nan,
                        "diffmean_auroc": round(float(dm_aucs[l]), 4) if np.isfinite(dm_aucs[l]) else np.nan,
                        "diffmean_auroc_std": np.nan,
                        "diffmean_norm": np.nan,
                        "status": "ok",
                    }
                )

        # Within-run pairwise cosines across extended direction set (covers full 6x6 + extras)
        avail_dirs = [d for d in EXTENDED_COSINE_DIRECTIONS if d in dir_cache[rkey]]
        for i, d1 in enumerate(avail_dirs):
            for j in range(i, len(avail_dirs)):
                d2 = avail_dirs[j]
                is_core6 = (d1 in CORE_6_DIRECTIONS) and (d2 in CORE_6_DIRECTIONS)
                for l in range(n_layers):
                    c_dm = _cosine(
                        dir_cache[rkey][d1]["diffmean"][l],
                        dir_cache[rkey][d2]["diffmean"][l],
                    )
                    c_pr = _cosine(
                        dir_cache[rkey][d1]["probe"][l],
                        dir_cache[rkey][d2]["probe"][l],
                    )
                    cosine_rows.append(
                        {
                            "comparison_type": "within_run",
                            "run_a": rkey,
                            "run_b": rkey,
                            "dir_a": d1,
                            "dir_b": d2,
                            "in_core6": bool(is_core6),
                            "layer": l,
                            "layer_frac": round(l / max(1, n_layers - 1), 4),
                            "cos_diffmean": round(c_dm, 5) if np.isfinite(c_dm) else np.nan,
                            "cos_probe": round(c_pr, 5) if np.isfinite(c_pr) else np.nan,
                        }
                    )

        directions_bundle["runs"][rkey] = {
            "model": m_key,
            "format": fmt,
            "num_layers": n_layers - 1,
            "hidden_size": hidden_size,
            "directions": run_dirs,
        }
        print(
            f"  [{rkey}] probing & geometry done ({len(run_fits)} tasks, {n_layers} layers) "
            f"in {time.monotonic() - trun:.1f}s"
        )

    # Cross-run direction cosines (shared residual-stream basis)
    cross_run_pairs = [
        ("q25_7_base__completion", "q25_7_it__completion", "base_vs_it_comp"),
        ("q25_7_it__chat", "q25_7_it__completion", "qwen_chat_vs_comp"),
        ("g3_4b_it__chat", "g3_4b_it__completion", "gemma_chat_vs_comp"),
    ]
    for rk_a, rk_b, cmp_type in cross_run_pairs:
        if rk_a not in dir_cache or rk_b not in dir_cache:
            continue
        shared_names = sorted(set(dir_cache[rk_a].keys()) & set(dir_cache[rk_b].keys()))
        for dname in shared_names:
            n_l = dir_cache[rk_a][dname]["diffmean"].shape[0]
            for l in range(n_l):
                c_dm = _cosine(
                    dir_cache[rk_a][dname]["diffmean"][l],
                    dir_cache[rk_b][dname]["diffmean"][l],
                )
                c_pr = _cosine(
                    dir_cache[rk_a][dname]["probe"][l],
                    dir_cache[rk_b][dname]["probe"][l],
                )
                cosine_rows.append(
                    {
                        "comparison_type": cmp_type,
                        "run_a": rk_a,
                        "run_b": rk_b,
                        "dir_a": dname,
                        "dir_b": dname,
                        "in_core6": bool(dname in CORE_6_DIRECTIONS),
                        "layer": l,
                        "layer_frac": round(l / max(1, n_l - 1), 4),
                        "cos_diffmean": round(c_dm, 5) if np.isfinite(c_dm) else np.nan,
                        "cos_probe": round(c_pr, 5) if np.isfinite(c_pr) else np.nan,
                    }
                )

    probe_df = pd.DataFrame(probe_rows)
    cosine_df = pd.DataFrame(cosine_rows)
    shift_df = _compute_base_it_shift(act_root)

    probe_df.to_csv(out_dir / "probe_metrics.csv", index=False)
    cosine_df.to_csv(out_dir / "direction_cosines.csv", index=False)
    if len(shift_df) > 0:
        shift_df.to_csv(out_dir / "base_it_shift.csv", index=False)
    atomic_torch_save(out_dir / "directions.pt", directions_bundle)

    print(
        f"Saved Analysis B outputs in {time.monotonic() - t0:.1f}s: "
        f"probe_metrics={len(probe_df):,}, cosines={len(cosine_df):,}, base_it_shift={len(shift_df):,}"
    )
    return probe_df, cosine_df, shift_df, directions_bundle
