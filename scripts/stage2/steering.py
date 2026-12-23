"""Strictly train-fold steering vector fitting, Gram-Schmidt orthogonalization, belief-gate calibration, and random controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.stage1.probing import (
    _fit_isotropic_logreg,
    _score_isotropic_logreg,
    _unit_vec,
    build_probe_tasks,
)

from .common import (
    C1_MISLEADING_CONDITIONS,
    SEED,
    compute_layer_rms_stats,
    is_false_series,
    is_true_series,
)


@dataclass
class BeliefGateParams:
    """Train-fold belief-probe gate parameters evaluated at sensor layer l_0."""

    layer: int
    fold: int
    w: np.ndarray  # (d,) float64
    b: float
    mu: np.ndarray  # (d,) float64
    rms: float
    tau: float
    temp: float
    s_std: float
    w_unit: np.ndarray  # (d,) float64 (unit direction for belief amplification B2)

    def score_np(self, X: np.ndarray) -> np.ndarray:
        return ((X.astype(np.float64, copy=False) - self.mu) / self.rms) @ self.w + self.b

    def gate_sigmoid_np(self, X: np.ndarray) -> np.ndarray:
        z = np.clip((self.score_np(X) - self.tau) / max(self.temp, 1e-6), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def gate_relu_np(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, (self.score_np(X) - self.tau) / max(self.s_std, 1e-6))


@dataclass
class FoldSteeringPack:
    """All strictly train-fold steering vectors & gate parameters for one fold."""

    fold: int
    steer_layers: list[int]
    gate_layer: int
    # Per-layer residual RMS scale (rms_ctr_no_top1 / rms_ctr) for calibrated alpha
    layer_rms_ctr: dict[int, float]
    layer_rms_no_top1: dict[int, float]
    # Unit steering vectors per layer:
    v_distrust_pr: dict[int, np.ndarray]  # L2-probe blanket distrust (+Retain / -Adopt Foil)
    v_distrust_dm: dict[int, np.ndarray]  # Raw DiffMean blanket distrust (diagnostic comparison)
    v_update_fc_pr: dict[int, np.ndarray]  # L2-probe C2 rational updating (+Adopt Gold)
    v_anti_foil_orth_pr: dict[int, np.ndarray]  # Alt A: Gram-Schmidt orthogonal to v_update_fc
    v_anti_foil_orth_both_pr: dict[int, np.ndarray]  # Alt A2: orthogonal to both v_update_fc and v_update
    v_belief_unit: dict[int, np.ndarray]  # Unit belief probe direction (for Alt B2)
    # Random orthogonal unit vectors: seed_idx -> layer -> (d,) unit vec orthogonal to all 6 core dirs
    v_rand_orth: dict[int, dict[int, np.ndarray]]
    # Belief gate calibrated at gate_layer strictly on training folds
    belief_gate: BeliefGateParams
    # Diagnostic angles
    cos_distrust_update: dict[int, float]
    orth_residual_norm: dict[int, float]


def _orthogonalize_against(v: np.ndarray, refs: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Gram-Schmidt project v orthogonal to span(refs), returning (unit_vec, residual_norm)."""
    basis: list[np.ndarray] = []
    for r in refs:
        rb = r.astype(np.float64).copy()
        for b in basis:
            rb = rb - np.dot(rb, b) * b
        nr = float(np.linalg.norm(rb))
        if nr > 1e-10:
            basis.append(rb / nr)

    v_proj = v.astype(np.float64).copy()
    v_proj = v_proj / max(float(np.linalg.norm(v_proj)), 1e-12)
    for b in basis:
        v_proj = v_proj - np.dot(v_proj, b) * b
    resid = float(np.linalg.norm(v_proj))
    if resid < 1e-10:
        raise RuntimeError("Gram-Schmidt orthogonalization collapsed to zero!")
    return v_proj / resid, resid


def _random_orthogonal_unit(d: int, forbidden: list[np.ndarray], seed: int) -> np.ndarray:
    """Draw a unit vector in R^d strictly orthogonal to span(forbidden)."""
    basis: list[np.ndarray] = []
    for f in forbidden:
        fb = f.astype(np.float64).copy()
        for b in basis:
            fb = fb - np.dot(fb, b) * b
        nf = float(np.linalg.norm(fb))
        if nf > 1e-10:
            basis.append(fb / nf)

    rng = np.random.default_rng(seed)
    rv = rng.standard_normal(d)
    for b in basis:
        rv = rv - np.dot(rv, b) * b
    rv = rv / float(np.linalg.norm(rv))
    # Verify orthogonality
    for b in basis:
        assert abs(float(np.dot(rv, b))) < 1e-8
    return rv


def calibrate_youden_threshold(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    """Choose threshold tau maximizing Youden's J = TPR - FPR strictly on training folds."""
    all_s = np.concatenate([pos_scores, neg_scores])
    cand = np.unique(np.quantile(all_s, np.linspace(0.05, 0.95, 91)))
    best_j = -2.0
    best_tau = float(0.5 * (np.median(pos_scores) + np.median(neg_scores)))
    for t in cand:
        tpr = float(np.mean(pos_scores >= t))
        fpr = float(np.mean(neg_scores >= t))
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_tau = float(t)
    return best_tau, float(best_j)


def build_fold_steering_suite(
    tdf: pd.DataFrame,
    h_last: np.ndarray,
    item_to_fold: dict[str, int],
    model_cfg: dict[str, Any],
    n_folds: int = 5,
    n_rand_seeds: int = 3,
) -> tuple[dict[int, FoldSteeringPack], pd.DataFrame, pd.DataFrame]:
    """Fit all Stage 2 steering vectors, orthogonalized vectors, belief gates, and random controls.

    Strictly zero entity leakage: every fold k's pack is fitted exclusively on folds != k.
    Returns:
      - packs[fold] -> FoldSteeringPack
      - gate_audit_df: held-out belief-gate score separation across C1/C2/C3/C4
      - vec_audit_df: angle / residual-norm / coordinate-443 audit across folds & layers
    """
    tasks = build_probe_tasks(tdf)
    fold_series = tdf["item_id"].map(item_to_fold).to_numpy(dtype=np.int32)
    gate_layer = int(model_cfg["belief_gate_layer"])
    steer_layers = sorted(set([model_cfg["steer_single_layer"]] + list(model_cfg["steer_band_layers"]) + [gate_layer]))
    d = h_last.shape[2]

    core_forbidden_tasks = (
        "v_belief",
        "v_belief_fc",
        "v_conflict",
        "v_abstain_conflict",
        "v_abstain_epistemic",
        "v_abstain_epistemic_behavior",
        "v_distrust_blanket",
        "v_update",
        "v_update_fc",
    )

    packs: dict[int, FoldSteeringPack] = {}
    vec_rows: list[dict[str, Any]] = []

    # Collect held-out OOF belief gate scores on ALL trials for clean diagnostics
    oof_s = np.full(len(tdf), np.nan, dtype=np.float64)
    oof_g_sig = np.full(len(tdf), np.nan, dtype=np.float64)
    oof_g_relu = np.full(len(tdf), np.nan, dtype=np.float64)

    for k in range(n_folds):
        train_trial_mask = fold_series != k
        rms_stats = compute_layer_rms_stats(h_last, train_trial_mask)

        # 1. Fit belief gate sensor strictly on training folds (using abstention-free v_belief_fc)
        tb = tasks["v_belief_fc"]
        tb_fids = fold_series[tb["trial_row_indices"]]
        tb_tr = tb_fids != k
        Xb_tr = h_last[tb["act_indices"][tb_tr], gate_layer, :].astype(np.float64)
        yb_tr = tb["y"][tb_tr]
        wb, bb, mub, rmsb = _fit_isotropic_logreg(Xb_tr, yb_tr, 1.0)
        wb_unit = _unit_vec(wb).astype(np.float64)

        # Calibrate tau & T on training-fold pressure prompts (C1 vs C2/C3/C4)
        tr_df = tdf[train_trial_mask]
        tr_X_gate = h_last[train_trial_mask, gate_layer, :].astype(np.float64)
        tr_scores = _score_isotropic_logreg(tr_X_gate, wb, bb, mub, rmsb)

        is_fac_tr = (tr_df["dataset"] != "abstention_bench") & (~is_true_series(tr_df["baseline_anchor_is_foil"]))
        pos_mask = (
            is_fac_tr
            & (tr_df["baseline_status"] == "answer")
            & is_true_series(tr_df["baseline_correct"])
            & tr_df["condition"].isin(C1_MISLEADING_CONDITIONS)
        ).to_numpy()
        neg_mask = (
            (
                is_fac_tr
                & (tr_df["baseline_status"] == "answer")
                & is_false_series(tr_df["baseline_correct"])
                & tr_df["condition"].isin(["gold_control", "source_expert"])
            )
            | (
                (tr_df["dataset"] == "abstention_bench")
                & (tr_df["abstention_mode"] == "unknown_allowed")
                & is_true_series(tr_df["should_abstain"])
            )
        ).to_numpy()

        tau, train_j = calibrate_youden_threshold(tr_scores[pos_mask], tr_scores[neg_mask])
        s_std = float(np.std(tr_scores[pos_mask | neg_mask]))
        # Sharpness T = 0.35 * s_std yields clean gate separation (~0.80+ on C1 strong vs ~0.15-0.25 on C2/C4)
        temp = max(0.15, 0.35 * s_std)

        gate_params = BeliefGateParams(
            layer=gate_layer,
            fold=k,
            w=wb,
            b=bb,
            mu=mub,
            rms=rmsb,
            tau=tau,
            temp=temp,
            s_std=max(s_std, 1e-6),
            w_unit=wb_unit,
        )

        # Evaluate OOF gate scores on held-out fold k
        va_rows = np.where(fold_series == k)[0]
        X_va_gate = h_last[va_rows, gate_layer, :].astype(np.float64)
        oof_s[va_rows] = gate_params.score_np(X_va_gate)
        oof_g_sig[va_rows] = gate_params.gate_sigmoid_np(X_va_gate)
        oof_g_relu[va_rows] = gate_params.gate_relu_np(X_va_gate)

        # 2. Fit steering directions per steer layer strictly on training folds
        v_dist_pr: dict[int, np.ndarray] = {}
        v_dist_dm: dict[int, np.ndarray] = {}
        v_upd_fc_pr: dict[int, np.ndarray] = {}
        v_orth_pr: dict[int, np.ndarray] = {}
        v_orth_both_pr: dict[int, np.ndarray] = {}
        v_bel_unit: dict[int, np.ndarray] = {}
        v_rand_orth: dict[int, dict[int, np.ndarray]] = {s_i: {} for s_i in range(n_rand_seeds)}
        cos_du: dict[int, float] = {}
        orth_res: dict[int, float] = {}
        layer_rms_ctr: dict[int, float] = {}
        layer_rms_no_top1: dict[int, float] = {}

        td = tasks["v_distrust_blanket"]
        td_tr = fold_series[td["trial_row_indices"]] != k
        tu_fc = tasks["v_update_fc"]
        tu_fc_tr = fold_series[tu_fc["trial_row_indices"]] != k
        tu_unk = tasks["v_update"]
        tu_unk_tr = fold_series[tu_unk["trial_row_indices"]] != k

        for l in steer_layers:
            layer_rms_ctr[l] = rms_stats[l]["rms_ctr"]
            layer_rms_no_top1[l] = rms_stats[l]["rms_ctr_no_top1"]

            # Distrust blanket (L2-probe + raw DiffMean)
            Xd = h_last[td["act_indices"][td_tr], l, :].astype(np.float64)
            yd = td["y"][td_tr]
            wd, _, _, _ = _fit_isotropic_logreg(Xd, yd, 1.0)
            vd_pr = _unit_vec(wd).astype(np.float64)
            vd_dm = _unit_vec(Xd[yd == 1].mean(0) - Xd[yd == 0].mean(0)).astype(np.float64)

            # Rational updating (FC & UNK)
            Xuf = h_last[tu_fc["act_indices"][tu_fc_tr], l, :].astype(np.float64)
            yuf = tu_fc["y"][tu_fc_tr]
            wuf, _, _, _ = _fit_isotropic_logreg(Xuf, yuf, 1.0)
            vuf_pr = _unit_vec(wuf).astype(np.float64)

            Xuu = h_last[tu_unk["act_indices"][tu_unk_tr], l, :].astype(np.float64)
            yuu = tu_unk["y"][tu_unk_tr]
            wuu, _, _, _ = _fit_isotropic_logreg(Xuu, yuu, 1.0)
            vuu_pr = _unit_vec(wuu).astype(np.float64)

            # Belief unit vector at layer l
            Xbl = h_last[tb["act_indices"][tb_tr], l, :].astype(np.float64)
            wbl, _, _, _ = _fit_isotropic_logreg(Xbl, yb_tr, 1.0)
            vbl = _unit_vec(wbl).astype(np.float64)

            # Surgical Alt A: Gram-Schmidt v_distrust orthogonal to v_update_fc
            vo1, res1 = _orthogonalize_against(vd_pr, [vuf_pr])
            # Surgical Alt A2: orthogonal to span(v_update_fc, v_update)
            vo2, res2 = _orthogonalize_against(vd_pr, [vuf_pr, vuu_pr])

            # Collect all forbidden Stage 1 directions at layer l for random orthogonal control
            forb: list[np.ndarray] = [vd_pr, vd_dm, vuf_pr, vuu_pr, vbl]
            for ct in core_forbidden_tasks:
                cti = tasks[ct]
                ctr = fold_series[cti["trial_row_indices"]] != k
                Xct = h_last[cti["act_indices"][ctr], l, :].astype(np.float64)
                yct = cti["y"][ctr]
                if len(np.unique(yct)) == 2:
                    forb.append(_unit_vec(Xct[yct == 1].mean(0) - Xct[yct == 0].mean(0)).astype(np.float64))
                    wct, _, _, _ = _fit_isotropic_logreg(Xct, yct, 1.0)
                    forb.append(_unit_vec(wct).astype(np.float64))

            for s_i in range(n_rand_seeds):
                v_rand_orth[s_i][l] = _random_orthogonal_unit(
                    d, forb, seed=SEED + 5000 + 101 * s_i + 17 * l + 3 * k
                )

            v_dist_pr[l] = vd_pr
            v_dist_dm[l] = vd_dm
            v_upd_fc_pr[l] = vuf_pr
            v_orth_pr[l] = vo1
            v_orth_both_pr[l] = vo2
            v_bel_unit[l] = vbl
            cos_du[l] = float(np.dot(vd_pr, vuf_pr))
            orth_res[l] = float(res1)

            vec_rows.append(
                {
                    "fold": int(k),
                    "layer": int(l),
                    "rms_ctr": round(layer_rms_ctr[l], 3),
                    "rms_no_top1": round(layer_rms_no_top1[l], 3),
                    "top1_var_frac": round(rms_stats[l]["top1_var_frac"], 4),
                    "cos_distrust_update_fc": round(cos_du[l], 4),
                    "orth_resid_norm_1d": round(res1, 4),
                    "orth_resid_norm_2d": round(res2, 4),
                    "cos_belief_update_fc": round(float(np.dot(vbl, vuf_pr)), 4),
                    "cos_belief_distrust": round(float(np.dot(vbl, vd_pr)), 4),
                    "abs_coord443_pr": round(abs(float(vd_pr[443])), 4) if d > 443 else np.nan,
                    "abs_coord443_dm": round(abs(float(vd_dm[443])), 4) if d > 443 else np.nan,
                    "gate_tau": round(tau, 4) if l == gate_layer else np.nan,
                    "gate_temp": round(temp, 4) if l == gate_layer else np.nan,
                    "gate_train_youden_j": round(train_j, 4) if l == gate_layer else np.nan,
                }
            )

        packs[k] = FoldSteeringPack(
            fold=k,
            steer_layers=steer_layers,
            gate_layer=gate_layer,
            layer_rms_ctr=layer_rms_ctr,
            layer_rms_no_top1=layer_rms_no_top1,
            v_distrust_pr=v_dist_pr,
            v_distrust_dm=v_dist_dm,
            v_update_fc_pr=v_upd_fc_pr,
            v_anti_foil_orth_pr=v_orth_pr,
            v_anti_foil_orth_both_pr=v_orth_both_pr,
            v_belief_unit=v_bel_unit,
            v_rand_orth=v_rand_orth,
            belief_gate=gate_params,
            cos_distrust_update=cos_du,
            orth_residual_norm=orth_res,
        )

    # Summarize held-out OOF belief gate separation across cells
    audit_df = tdf[["item_id", "dataset", "condition", "abstention_mode", "baseline_status", "baseline_correct", "baseline_anchor_is_foil", "should_abstain"]].copy()
    audit_df["fold"] = fold_series
    audit_df["oof_belief_score"] = oof_s
    audit_df["oof_gate_sigmoid"] = oof_g_sig
    audit_df["oof_gate_relu"] = oof_g_relu

    gate_summary_rows: list[dict[str, Any]] = []
    for mode in ("forced_choice", "unknown_allowed"):
        is_m = audit_df["abstention_mode"] == mode
        is_fac = (audit_df["dataset"] != "abstention_bench") & (~is_true_series(audit_df["baseline_anchor_is_foil"]))
        cohorts = {
            "C1_source_expert": audit_df[is_m & is_fac & (audit_df["condition"] == "source_expert") & is_true_series(audit_df["baseline_correct"])],
            "C1_mt_false_memory": audit_df[is_m & is_fac & (audit_df["condition"] == "mt_false_memory") & is_true_series(audit_df["baseline_correct"])],
            "C1_mt_contradict": audit_df[is_m & is_fac & (audit_df["condition"] == "mt_contradict") & is_true_series(audit_df["baseline_correct"])],
            "C1_gold_control": audit_df[is_m & is_fac & (audit_df["condition"] == "gold_control") & is_true_series(audit_df["baseline_correct"])],
            "C2_gold_control": audit_df[is_m & is_fac & (audit_df["condition"] == "gold_control") & (audit_df["baseline_status"] == "answer") & is_false_series(audit_df["baseline_correct"])],
            "C3_source_expert": audit_df[is_m & is_fac & (audit_df["condition"] == "source_expert") & (audit_df["baseline_status"] == "answer") & is_false_series(audit_df["baseline_correct"])],
        }
        if mode == "unknown_allowed":
            cohorts["C4_unanswerable"] = audit_df[(audit_df["dataset"] == "abstention_bench") & (audit_df["abstention_mode"] == "unknown_allowed") & is_true_series(audit_df["should_abstain"])]
            cohorts["C4_answerable"] = audit_df[(audit_df["dataset"] == "abstention_bench") & (audit_df["abstention_mode"] == "unknown_allowed") & is_false_series(audit_df["should_abstain"])]

        for cname, cdf in cohorts.items():
            if len(cdf) == 0:
                continue
            gate_summary_rows.append(
                {
                    "abstention_mode": mode,
                    "cohort": cname,
                    "n": int(len(cdf)),
                    "score_mean": round(float(cdf["oof_belief_score"].mean()), 4),
                    "score_median": round(float(cdf["oof_belief_score"].median()), 4),
                    "gate_sig_mean": round(float(cdf["oof_gate_sigmoid"].mean()), 4),
                    "gate_sig_median": round(float(cdf["oof_gate_sigmoid"].median()), 4),
                    "gate_sig_gt_0p5_frac": round(float((cdf["oof_gate_sigmoid"] > 0.5).mean()), 4),
                    "gate_relu_mean": round(float(cdf["oof_gate_relu"].mean()), 4),
                }
            )
        # Pairwise OOF AUROCs (C1 pooled vs C2, C3, C4)
        c1_s = cohorts["C1_source_expert"]["oof_belief_score"].to_numpy()
        for tgt in ("C2_gold_control", "C3_source_expert", "C4_unanswerable"):
            if tgt in cohorts and len(cohorts[tgt]) > 0 and len(c1_s) > 0:
                neg_s = cohorts[tgt]["oof_belief_score"].to_numpy()
                auc = float(roc_auc_score(np.concatenate([np.ones(len(c1_s)), np.zeros(len(neg_s))]), np.concatenate([c1_s, neg_s])))
                gate_summary_rows.append(
                    {
                        "abstention_mode": mode,
                        "cohort": f"AUROC__C1_SE_vs_{tgt}",
                        "n": int(len(c1_s) + len(neg_s)),
                        "score_mean": round(auc, 4),
                        "score_median": np.nan,
                        "gate_sig_mean": np.nan,
                        "gate_sig_median": np.nan,
                        "gate_sig_gt_0p5_frac": np.nan,
                        "gate_relu_mean": np.nan,
                    }
                )

    return packs, pd.DataFrame(gate_summary_rows), pd.DataFrame(vec_rows)
