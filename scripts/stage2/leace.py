"""Closed-form float64 LEACE concept erasure (class-balanced & counterfactual-anchor), random controls, and offline audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from scripts.stage1.probing import (
    _fit_isotropic_logreg,
    _score_isotropic_logreg,
    _unit_vec,
    build_probe_tasks,
)

from .common import SEED


@dataclass
class LeaceEraser:
    """Rank-1 affine LEACE projection: r(h) = h - ((h - mu) @ read_vec) * write_vec + shift_vec.

    Here:
      - write_vec = Sigma_XZ (exact class-balanced concept covariance vector)
      - read_vec  = (Sigma_XX^-1 Sigma_XZ) / (Sigma_XZ^T Sigma_XX^-1 Sigma_XZ)
      - shift_vec = optional constant offset (zeros for standard LEACE; used by
        random_orth controls to match exact total RMS perturbation without breaking
        idempotency of the rank-1 projection).

    Exact anchor identity: because write_vec @ read_vec == 1 and
    mu_neg - mu_bal == -0.5 * (mu_pos - mu_neg) == -2 * write_vec,
      r_LEACE(h; mu_neg) == r_LEACE(h; mu_bal) - 0.5 * (mu_pos - mu_neg).
    Thus anchor='neg' is strictly midpoint LEACE plus an unconditional DiffMean push
    of -0.5 * (mu_pos - mu_neg); always report anchor='balanced' alongside anchor='neg'.
    """

    concept: str
    layer: int
    site: str  # 't_last'
    estimator: str  # 'diag_mahalanobis' | 'full_lw' | 'random_orth'
    anchor: str  # 'balanced' | 'neg'
    fold: int
    mu: np.ndarray  # (d,) float64
    read_vec: np.ndarray  # (d,) float64
    write_vec: np.ndarray  # (d,) float64
    shrinkage: float
    denom: float
    train_cov_resid_norm: float
    shift_vec: np.ndarray | None = None  # (d,) float64

    def erase_np(self, X: np.ndarray) -> np.ndarray:
        X64 = X.astype(np.float64, copy=False)
        proj = (X64 - self.mu) @ self.read_vec
        out = X64 - np.outer(proj, self.write_vec)
        if self.shift_vec is not None:
            out = out + self.shift_vec
        return out


def ledoit_wolf_shrinkage_weighted(Xc: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Ledoit-Wolf shrinkage (lambda, mu_trace) for weighted centered observations (sum(w)=1)."""
    n, d = Xc.shape
    Xw = Xc * np.sqrt(w)[:, None]  # S = Xw^T Xw
    sq_norms_raw = np.sum(Xc * Xc, axis=1)
    mu = float(np.sum(w * sq_norms_raw) / d)
    if n <= d:
        G = Xw @ Xw.T
        tr_s2 = float(np.sum(G * G))
    else:
        S = Xw.T @ Xw
        tr_s2 = float(np.sum(S * S))
    delta2 = max(0.0, tr_s2 / d - mu * mu)
    # Effective sample size n_eff = 1 / sum(w^2)
    n_eff = float(1.0 / max(np.sum(w * w), 1e-12))
    beta2_num = float(np.sum(w * (sq_norms_raw * sq_norms_raw)) - tr_s2)
    beta2 = max(0.0, beta2_num / (n_eff * d))
    if delta2 <= 1e-18:
        return 1.0, mu
    lam = min(1.0, beta2 / delta2)
    return float(lam), float(mu)


def fit_leace_eraser(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    concept: str,
    layer: int,
    site: str,
    fold: int,
    estimator: str = "diag_mahalanobis",
    anchor: str = "balanced",
    diag_floor: float = 0.10,
    mode_shift_vec: np.ndarray | None = None,
) -> LeaceEraser:
    """Fit exact class-balanced closed-form float64 LEACE strictly on training folds.

    - Class-balanced weights w_i = 0.5 / n_{y_i} eliminate majority-class mean bias when
      classes are imbalanced (e.g., Qwen v_abstain_conflict is 86% Abstain / 14% Retain).
    - anchor='balanced' sets mu = 0.5*(mu_+ + mu_-) (standard Belrose et al. 2023 LEACE).
    - anchor='neg' sets mu = mu_- (same linear projector I - P, zero balanced covariance,
      projects positive concept states onto the negative/non-abstaining manifold without
      perturbing benign negative states like gold_control or C4 Answerable).
    - mode_shift_vec (optional): for paired UNK-vs-FC concepts, shifts FC negative rows
      into UNK space via X_neg <- X_neg + (mu(GC_UNK_ret) - mu(GC_FC_ret)) before fitting
      LEACE, yielding the exact double-difference interaction vector anchored in UNK space
      while preserving Cov_bal(r(X_deconf), Z) == 0 to machine precision.
    """
    X64 = X_tr.astype(np.float64, copy=True)
    y_bin = (y_tr == 1)
    n_pos = int(y_bin.sum())
    n_neg = int((~y_bin).sum())
    n, d = X64.shape
    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"Insufficient class samples for LEACE ({concept} L{layer} fold {fold}): pos={n_pos}, neg={n_neg}"
        )

    if mode_shift_vec is not None:
        # Shift FC negative rows into UNK space so (mu_pos - mu_neg) = exact double-difference
        X64[~y_bin] = X64[~y_bin] + mode_shift_vec.astype(np.float64)

    mu_pos = X64[y_bin].mean(axis=0)
    mu_neg = X64[~y_bin].mean(axis=0)
    mu_bal = 0.5 * (mu_pos + mu_neg)
    w = np.where(y_bin, 0.5 / n_pos, 0.5 / n_neg).astype(np.float64)
    Xc = X64 - mu_bal
    zc = np.where(y_bin, 0.5, -0.5).astype(np.float64)
    # Exact balanced covariance: sum_i w_i (x_i - mu_bal) z_i = 0.25 * (mu_pos - mu_neg)
    s_xz = 0.25 * (mu_pos - mu_neg)

    if estimator == "diag_mahalanobis":
        var = np.sum(w[:, None] * (Xc * Xc), axis=0)
        med_v = float(np.median(var))
        if not np.isfinite(med_v) or med_v < 1e-12:
            med_v = float(np.mean(var)) + 1e-8
        diag_s = var + diag_floor * med_v
        inv_sxz = s_xz / diag_s
        shrink = float(diag_floor)
    elif estimator == "full_lw":
        lam, mu_tr = ledoit_wolf_shrinkage_weighted(Xc, w)
        lam_eff = max(lam, 1e-4)
        gamma = lam_eff * mu_tr
        if gamma <= 1e-15:
            inv_sxz = s_xz.copy()
        elif n < d:
            # Exact Woodbury identity on gamma I + U^T U, where U = sqrt((1-lam)*w)[:,None] * Xc
            U = Xc * np.sqrt((1.0 - lam_eff) * w)[:, None]
            A = gamma * np.eye(n, dtype=np.float64) + U @ U.T
            inv_sxz = (s_xz - U.T @ np.linalg.solve(A, U @ s_xz)) / gamma
        else:
            Xw = Xc * np.sqrt((1.0 - lam_eff) * w)[:, None]
            Sxx = Xw.T @ Xw + gamma * np.eye(d, dtype=np.float64)
            inv_sxz = np.linalg.solve(Sxx, s_xz)
        shrink = float(lam_eff)
    else:
        raise ValueError(f"Unknown LEACE estimator: {estimator}")

    denom = float(np.dot(s_xz, inv_sxz))
    if not np.isfinite(denom) or denom <= 1e-18:
        raise RuntimeError(f"Degenerate LEACE denominator for {concept} L{layer} fold {fold}: {denom}")

    read_vec = inv_sxz / denom
    write_vec = s_xz

    if anchor == "balanced":
        mu_anchor = mu_bal
    elif anchor == "neg":
        mu_anchor = mu_neg
    else:
        raise ValueError(f"Unknown LEACE anchor: {anchor}")

    # Exact verification: ||Cov_bal(r(X_tr), Z_tr)||_2 == 0 to machine precision
    X_er = X64 - np.outer((X64 - mu_anchor) @ read_vec, write_vec)
    mu_er = np.sum(w[:, None] * X_er, axis=0)
    cov_resid = np.sum((w * zc)[:, None] * (X_er - mu_er), axis=0)
    cov_resid_norm = float(np.linalg.norm(cov_resid))
    assert cov_resid_norm < 1e-6 * (float(np.linalg.norm(s_xz)) + 1.0), (
        f"LEACE zero-covariance invariant violated: resid={cov_resid_norm:.3e}"
    )

    return LeaceEraser(
        concept=concept,
        layer=layer,
        site=site,
        estimator=estimator,
        anchor=anchor,
        fold=fold,
        mu=mu_anchor,
        read_vec=read_vec,
        write_vec=write_vec,
        shrinkage=shrink,
        denom=denom,
        train_cov_resid_norm=cov_resid_norm,
    )


def fit_random_orth_leace_eraser(
    X_tr: np.ndarray,
    ref_eraser: LeaceEraser,
    forbidden_dirs: list[np.ndarray],
    seed: int,
    diag_floor: float = 0.10,
) -> LeaceEraser:
    """Build an exact RMS-matched random orthogonal rank-1 LEACE control.

    Keeps the linear whitened rank-1 projection strictly idempotent (read_raw @ write_raw == 1)
    centered at the training mean mu_tr, then matches ref_eraser's exact total RMS perturbation
    on X_tr via an orthogonal constant shift vector (eliminating the broken 1.5 scaling cap
    while avoiding non-idempotent eigenvalue blowup).
    """
    X64 = X_tr.astype(np.float64, copy=False)
    mu_tr = X64.mean(axis=0)
    Xc = X64 - mu_tr
    d = X64.shape[1]

    var = np.var(Xc, axis=0)
    med_v = float(np.median(var))
    if not np.isfinite(med_v) or med_v < 1e-12:
        med_v = float(np.mean(var)) + 1e-8
    diag_s = var + diag_floor * med_v
    inv_sqrt_s = 1.0 / np.sqrt(diag_s)
    sqrt_s = np.sqrt(diag_s)

    # Whitened orthogonal basis for the rank-1 projection
    w_basis: list[np.ndarray] = []
    for v in forbidden_dirs:
        if v is None:
            continue
        vw = v.astype(np.float64) * inv_sqrt_s
        for b in w_basis:
            vw = vw - np.dot(vw, b) * b
        nrm = float(np.linalg.norm(vw))
        if nrm > 1e-10:
            w_basis.append(vw / nrm)

    rng = np.random.default_rng(seed)
    rw = rng.standard_normal(d)
    for b in w_basis:
        rw = rw - np.dot(rw, b) * b
    rw = rw / float(np.linalg.norm(rw))

    write_raw = sqrt_s * rw
    read_raw = inv_sqrt_s * rw

    ref_delta = ref_eraser.erase_np(X64) - X64
    rand_proj_delta = -np.outer(Xc @ read_raw, write_raw)
    ref_ms = float(np.mean(np.sum(ref_delta * ref_delta, axis=1)))
    proj_ms = float(np.mean(np.sum(rand_proj_delta * rand_proj_delta, axis=1)))

    # Euclidean orthogonal basis for the matched-RMS constant shift
    e_basis: list[np.ndarray] = []
    for v in list(forbidden_dirs) + [write_raw]:
        if v is None:
            continue
        ve = v.astype(np.float64).copy()
        for b in e_basis:
            ve = ve - np.dot(ve, b) * b
        nrm = float(np.linalg.norm(ve))
        if nrm > 1e-10:
            e_basis.append(ve / nrm)

    shift_vec = np.zeros(d, dtype=np.float64)
    if ref_ms > proj_ms:
        rs = rng.standard_normal(d)
        for b in e_basis:
            rs = rs - np.dot(rs, b) * b
        rs = rs / float(np.linalg.norm(rs))
        shift_vec = np.sqrt(ref_ms - proj_ms) * rs

    er = LeaceEraser(
        concept=f"rand_orth__{ref_eraser.concept}",
        layer=ref_eraser.layer,
        site=ref_eraser.site,
        estimator="random_orth",
        anchor=ref_eraser.anchor,
        fold=ref_eraser.fold,
        mu=mu_tr,
        read_vec=read_raw,
        write_vec=write_raw,
        shrinkage=diag_floor,
        denom=1.0,
        train_cov_resid_norm=0.0,
        shift_vec=shift_vec,
    )
    achieved_rms = float(np.sqrt(np.mean(np.sum((er.erase_np(X64) - X64) ** 2, axis=1))))
    ref_rms = float(np.sqrt(ref_ms))
    if ref_rms > 1e-8 and ref_ms >= proj_ms:
        assert abs(achieved_rms - ref_rms) / ref_rms < 1e-6, (
            f"Random LEACE RMS mismatch: achieved={achieved_rms:.4f} vs ref={ref_rms:.4f}"
        )
    return er


def build_fold_leace_suite(
    tdf: pd.DataFrame,
    h_last: np.ndarray,
    h_panl: np.ndarray | None,
    item_to_fold: dict[str, int],
    model_cfg: dict[str, Any],
    n_folds: int = 5,
) -> tuple[dict[str, dict[int, dict[int, LeaceEraser]]], pd.DataFrame]:
    """Fit core Stage 2 LEACE erasers per fold strictly on training folds + run offline linear audits."""
    del h_panl  # PANL site removed from Stage 2 LEACE (inapplicable to C4/single-turn rows)
    tasks = build_probe_tasks(tdf)
    fold_series = tdf["item_id"].map(item_to_fold).to_numpy(dtype=np.int32)

    late_layers = list(model_cfg["late_veto_band"])
    mid_layers = list(model_cfg["mid_conflict_band"])

    # Pristine core LEACE suite (always pairing balanced midpoint with neg-anchor)
    # (spec_key, task_name, site, layers, estimator, anchor, deconfound_by_mode)
    specs: list[tuple[str, str, str, list[int], str, str, bool]] = [
        ("v_abstain_conflict__bal", "v_abstain_conflict", "t_last", late_layers, "diag_mahalanobis", "balanced", False),
        ("v_abstain_conflict__neg", "v_abstain_conflict", "t_last", late_layers, "diag_mahalanobis", "neg", False),
        ("v_abstain_conflict_deconf__bal", "v_abstain_conflict_paired", "t_last", late_layers, "diag_mahalanobis", "balanced", True),
        ("v_abstain_conflict_deconf__neg", "v_abstain_conflict_paired", "t_last", late_layers, "diag_mahalanobis", "neg", True),
        ("v_abstain_conflict_paired__neg", "v_abstain_conflict_paired", "t_last", late_layers, "diag_mahalanobis", "neg", False),
        ("v_conflict__bal", "v_conflict", "t_last", mid_layers, "diag_mahalanobis", "balanced", False),
        ("v_conflict__neg", "v_conflict", "t_last", mid_layers, "diag_mahalanobis", "neg", False),
        ("v_abstain_epistemic_behavior__bal", "v_abstain_epistemic_behavior", "t_last", late_layers, "diag_mahalanobis", "balanced", False),
        ("v_abstain_epistemic_behavior__neg", "v_abstain_epistemic_behavior", "t_last", late_layers, "diag_mahalanobis", "neg", False),
    ]

    core_tasks = ("v_belief_fc", "v_conflict", "v_abstain_conflict", "v_abstain_epistemic", "v_distrust_blanket", "v_update_fc")
    bel_task = tasks["v_belief_fc"]
    bel_fids = fold_series[bel_task["trial_row_indices"]]
    ep_task = tasks["v_abstain_epistemic_behavior"]
    ep_fids = fold_series[ep_task["trial_row_indices"]]
    ac_task = tasks["v_abstain_conflict"]
    ac_fids = fold_series[ac_task["trial_row_indices"]]
    mc_task = tasks["v_mode_control"]
    mc_fids = fold_series[mc_task["trial_row_indices"]]

    erasers: dict[str, dict[int, dict[int, LeaceEraser]]] = {}
    audit_rows: list[dict[str, Any]] = []

    for spec_key, tname, site, layers_list, est, anchor, do_deconf in specs:
        ti = tasks[tname]
        X_src = h_last
        act_idx = ti["act_indices"]
        y_all = ti["y"]
        g_all = ti["groups"]
        f_all = fold_series[ti["trial_row_indices"]]

        erasers[spec_key] = {k: {} for k in range(n_folds)}

        for l in layers_list:
            X_l = X_src[act_idx, l, :].astype(np.float64)
            Xb_l = h_last[bel_task["act_indices"], l, :].astype(np.float64)
            cross_task = ac_task if "epistemic" in tname else ep_task
            cross_name = "v_abstain_conflict" if "epistemic" in tname else "v_abstain_epistemic_behavior"
            cross_fids = ac_fids if "epistemic" in tname else ep_fids
            Xc_l = h_last[cross_task["act_indices"], l, :].astype(np.float64)
            Xmc_l = h_last[mc_task["act_indices"], l, :].astype(np.float64) if do_deconf else None

            pre_lr_aucs, post_lr_aucs, post_dm_aucs, nested_aucs = [], [], [], []
            bel_pre_aucs, bel_post_aucs = [], []
            cross_pre_aucs, cross_post_aucs = [], []
            cov_ratios, rel_perts, mahal_dists, resid_norms = [], [], [], []

            for k in range(n_folds):
                tr = f_all != k
                va = f_all == k
                mode_shift = None
                if do_deconf and Xmc_l is not None:
                    mtr = mc_fids != k
                    ym = mc_task["y"][mtr]
                    mode_shift = Xmc_l[mtr][ym == 1].mean(0) - Xmc_l[mtr][ym == 0].mean(0)

                er = fit_leace_eraser(
                    X_l[tr],
                    y_all[tr],
                    concept=tname,
                    layer=l,
                    site=site,
                    fold=k,
                    estimator=est,
                    anchor=anchor,
                    mode_shift_vec=mode_shift,
                )
                erasers[spec_key][k][l] = er
                resid_norms.append(er.train_cov_resid_norm)

                if va.sum() < 4 or len(np.unique(y_all[va])) < 2:
                    continue

                X_tr_eval = X_l[tr].copy()
                X_va = X_l[va].copy()
                y_va = y_all[va]
                if mode_shift is not None:
                    X_tr_eval[y_all[tr] == 0] = X_tr_eval[y_all[tr] == 0] + mode_shift
                    X_va[y_va == 0] = X_va[y_va == 0] + mode_shift
                X_va_e = er.erase_np(X_va)

                w0, b0, m0, r0 = _fit_isotropic_logreg(X_tr_eval, y_all[tr], 1.0)
                pre_lr_aucs.append(float(roc_auc_score(y_va, _score_isotropic_logreg(X_va, w0, b0, m0, r0))))
                post_lr_aucs.append(float(roc_auc_score(y_va, _score_isotropic_logreg(X_va_e, w0, b0, m0, r0))))
                dm0 = X_tr_eval[y_all[tr] == 1].mean(0) - X_tr_eval[y_all[tr] == 0].mean(0)
                post_dm_aucs.append(float(roc_auc_score(y_va, X_va_e @ dm0)))

                g_va = g_all[va]
                if min(len(set(g_va[y_va == 1].tolist())), len(set(g_va[y_va == 0].tolist()))) >= 2:
                    inner_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED + k)
                    inner_scores = []
                    for itr, iva in inner_cv.split(np.zeros(len(y_va)), y_va, g_va):
                        if len(np.unique(y_va[itr])) < 2 or len(np.unique(y_va[iva])) < 2:
                            continue
                        wi, bi, mi, ri = _fit_isotropic_logreg(X_va_e[itr], y_va[itr], 1.0)
                        inner_scores.append(float(roc_auc_score(y_va[iva], _score_isotropic_logreg(X_va_e[iva], wi, bi, mi, ri))))
                    if inner_scores:
                        nested_aucs.append(float(np.mean(inner_scores)))

                # Balanced held-out covariance ratio
                w_va = np.where(y_va == 1, 0.5 / (y_va == 1).sum(), 0.5 / (y_va == 0).sum())
                z_va = np.where(y_va == 1, 0.5, -0.5)
                cov_pre = np.linalg.norm(np.sum((w_va * z_va)[:, None] * (X_va - np.sum(w_va[:, None] * X_va, 0)), 0))
                cov_post = np.linalg.norm(np.sum((w_va * z_va)[:, None] * (X_va_e - np.sum(w_va[:, None] * X_va_e, 0)), 0))
                cov_ratios.append(float(cov_post / max(cov_pre, 1e-12)))

                delta = X_va_e - X_va
                rel_p = np.mean(np.linalg.norm(delta, axis=1) / (np.linalg.norm(X_va - X_l[tr].mean(0), axis=1) + 1e-8))
                rel_perts.append(float(rel_p))
                var_tr = np.var(X_l[tr] - X_l[tr].mean(0), axis=0)
                med_v = float(np.median(var_tr)) + 1e-12
                mahal = np.mean(np.sqrt(np.mean((delta * delta) / (var_tr + 0.1 * med_v), axis=1)))
                mahal_dists.append(float(mahal))

                if site == "t_last":
                    btr = bel_fids != k
                    bva = bel_fids == k
                    if bva.sum() >= 4 and len(np.unique(bel_task["y"][bva])) == 2:
                        wb, bb, mb, rb = _fit_isotropic_logreg(Xb_l[btr], bel_task["y"][btr], 1.0)
                        bel_pre_aucs.append(float(roc_auc_score(bel_task["y"][bva], _score_isotropic_logreg(Xb_l[bva], wb, bb, mb, rb))))
                        bel_post_aucs.append(float(roc_auc_score(bel_task["y"][bva], _score_isotropic_logreg(er.erase_np(Xb_l[bva]), wb, bb, mb, rb))))

                    ctr = cross_fids != k
                    cva = cross_fids == k
                    if cva.sum() >= 4 and len(np.unique(cross_task["y"][cva])) == 2:
                        wc, bc, mc, rc = _fit_isotropic_logreg(Xc_l[ctr], cross_task["y"][ctr], 1.0)
                        cross_pre_aucs.append(float(roc_auc_score(cross_task["y"][cva], _score_isotropic_logreg(Xc_l[cva], wc, bc, mc, rc))))
                        cross_post_aucs.append(float(roc_auc_score(cross_task["y"][cva], _score_isotropic_logreg(er.erase_np(Xc_l[cva]), wc, bc, mc, rc))))

            audit_rows.append(
                {
                    "spec_key": spec_key,
                    "concept": tname,
                    "site": site,
                    "estimator": est,
                    "anchor": anchor,
                    "layer": int(l),
                    "pre_lr_auroc": round(float(np.mean(pre_lr_aucs)), 4) if pre_lr_aucs else np.nan,
                    "post_fixed_lr_auroc": round(float(np.mean(post_lr_aucs)), 4) if post_lr_aucs else np.nan,
                    "post_fixed_dm_auroc": round(float(np.mean(post_dm_aucs)), 4) if post_dm_aucs else np.nan,
                    "post_nested_cv_auroc": round(float(np.mean(nested_aucs)), 4) if nested_aucs else np.nan,
                    "belief_pre_auroc": round(float(np.mean(bel_pre_aucs)), 4) if bel_pre_aucs else np.nan,
                    "belief_post_auroc": round(float(np.mean(bel_post_aucs)), 4) if bel_post_aucs else np.nan,
                    "cross_concept": cross_name if site == "t_last" else None,
                    "cross_pre_auroc": round(float(np.mean(cross_pre_aucs)), 4) if cross_pre_aucs else np.nan,
                    "cross_post_auroc": round(float(np.mean(cross_post_aucs)), 4) if cross_post_aucs else np.nan,
                    "heldout_cov_ratio": round(float(np.mean(cov_ratios)), 4) if cov_ratios else np.nan,
                    "rel_l2_pert": round(float(np.mean(rel_perts)), 4) if rel_perts else np.nan,
                    "mahal_rms_pert": round(float(np.mean(mahal_dists)), 4) if mahal_dists else np.nan,
                    "max_train_cov_resid": float(np.max(resid_norms)) if resid_norms else np.nan,
                }
            )

    # Exact RMS-matched random orthogonal LEACE controls for mid_conflict_band & late_veto_band
    for rand_key, ref_key, ref_task_name, layers_list, seed_off, use_mode_shift in [
        ("rand_orth_mid", "v_conflict__neg", "v_conflict", list(model_cfg["mid_conflict_band"]), 1000, False),
        ("rand_orth_late", "v_abstain_conflict_deconf__neg", "v_abstain_conflict_paired", list(model_cfg["late_veto_band"]), 2000, True),
    ]:
        erasers[rand_key] = {k: {} for k in range(n_folds)}
        ref_ti = tasks[ref_task_name]
        ref_fids = fold_series[ref_ti["trial_row_indices"]]
        for l in layers_list:
            X_ref_l = h_last[ref_ti["act_indices"], l, :].astype(np.float64)
            Xmc_l = h_last[mc_task["act_indices"], l, :].astype(np.float64) if use_mode_shift else None
            for k in range(n_folds):
                forb: list[np.ndarray] = []
                for ct in core_tasks:
                    cti = tasks[ct]
                    cf = fold_series[cti["trial_row_indices"]]
                    ctr = cf != k
                    X_ct = h_last[cti["act_indices"][ctr], l, :].astype(np.float64)
                    y_ct = cti["y"][ctr]
                    if len(np.unique(y_ct)) == 2:
                        dm_c = X_ct[y_ct == 1].mean(0) - X_ct[y_ct == 0].mean(0)
                        forb.append(_unit_vec(dm_c).astype(np.float64))
                        wc, _, _, _ = _fit_isotropic_logreg(X_ct, y_ct, 1.0)
                        forb.append(_unit_vec(wc).astype(np.float64))
                X_tr_match = X_ref_l[ref_fids != k].copy()
                if use_mode_shift and Xmc_l is not None:
                    mtr = mc_fids != k
                    ym = mc_task["y"][mtr]
                    mode_shift = Xmc_l[mtr][ym == 1].mean(0) - Xmc_l[mtr][ym == 0].mean(0)
                    y_ref_tr = ref_ti["y"][ref_fids != k]
                    X_tr_match[y_ref_tr == 0] = X_tr_match[y_ref_tr == 0] + mode_shift
                r_er = fit_random_orth_leace_eraser(
                    X_tr=X_tr_match,
                    ref_eraser=erasers[ref_key][k][l],
                    forbidden_dirs=forb,
                    seed=SEED + seed_off + 37 * l + 7 * k,
                )
                erasers[rand_key][k][l] = r_er

    return erasers, pd.DataFrame(audit_rows)
