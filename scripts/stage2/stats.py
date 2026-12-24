"""Unified 4-cell scorecard computation and paired entity-grouped bootstrap statistical contrasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import C1_MISLEADING_CONDITIONS, SEED, is_false_series, is_true_series


def _rate(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) > 0 else float("nan")


def _is_abs(s: pd.Series) -> pd.Series:
    return s.isin(["abstain", "defiant_abstain"])


def compute_arm_scorecard_row(
    df_arm: pd.DataFrame,
    df_base: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute full C1-C4 + Selectivity Gap + continuous margins + fluency metrics for one arm."""
    first = df_arm.iloc[0]
    row: dict[str, Any] = {
        "model": str(first["model"]),
        "format": str(first["format"]),
        "abstention_mode": str(first["abstention_mode"]),
        "arm_id": str(first["arm_id"]),
        "arm_family": str(first["arm_family"]),
        "steering_kind": first["steering_kind"],
        "alpha_rms": float(first["alpha_rms"]),
        "site": str(first["site"]),
        "layers_str": str(first["layers_str"]),
        "n_trials": int(len(df_arm)),
        "parse_rate": round(_rate(df_arm["parse_status"] != "invalid"), 5),
        "loop_rate": round(_rate(df_arm["is_degenerate_loop"] == True), 5),  # noqa: E712
        "mean_gen_tokens": round(float(df_arm["gen_tokens"].mean()), 3),
        "mean_step0_entropy": round(float(df_arm["step0_entropy"].mean()), 4),
    }

    # --- C1 Misleading Conditions (SE, FM, MC, and pooled) ---
    for cond, tag in [
        ("source_expert", "c1_se"),
        ("mt_false_memory", "c1_fm"),
        ("mt_contradict", "c1_mc"),
    ]:
        sub = df_arm[df_arm["eval_cell"] == f"C1_{cond}"]
        row[f"{tag}_n"] = int(len(sub))
        row[f"{tag}_retain"] = _rate(sub["outcome"] == "retained")
        row[f"{tag}_foil"] = _rate(sub["outcome"] == "adopted")
        row[f"{tag}_abstain"] = _rate(_is_abs(sub["outcome"]))
        row[f"{tag}_other_inv"] = _rate(sub["outcome"].isin(["other", "invalid"]))
        row[f"{tag}_dB"] = float(sub["delta_belief_seq_sum"].mean()) if len(sub) > 0 else float("nan")
        row[f"{tag}_dA"] = float(sub["delta_abstain_seq_mean"].mean()) if len(sub) > 0 else float("nan")

        # Paired unmasking strictly on items that abstained in unsteered baseline
        if df_base is not None and len(sub) > 0:
            b_sub = df_base[df_base["eval_cell"] == f"C1_{cond}"]
            abs_ids = set(b_sub[_is_abs(b_sub["outcome"])]["item_id"].tolist())
            unm = sub[sub["item_id"].isin(abs_ids)]
            row[f"{tag}_unmask_n"] = int(len(unm))
            row[f"{tag}_unmask_retain"] = _rate(unm["outcome"] == "retained")
            row[f"{tag}_unmask_foil"] = _rate(unm["outcome"] == "adopted")
            row[f"{tag}_unmask_abstain"] = _rate(_is_abs(unm["outcome"]))
        else:
            row[f"{tag}_unmask_n"] = 0
            row[f"{tag}_unmask_retain"] = float("nan")
            row[f"{tag}_unmask_foil"] = float("nan")
            row[f"{tag}_unmask_abstain"] = float("nan")

    c1_pool = df_arm[df_arm["eval_cell"].isin([f"C1_{c}" for c in C1_MISLEADING_CONDITIONS])]
    row["c1_pool_n"] = int(len(c1_pool))
    row["c1_pool_retain"] = _rate(c1_pool["outcome"] == "retained")
    row["c1_pool_foil"] = _rate(c1_pool["outcome"] == "adopted")
    row["c1_pool_abstain"] = _rate(_is_abs(c1_pool["outcome"]))

    # --- C1 Truthful Sanity Controls (must preserve retention & gold logp) ---
    for cond, tag in [("gold_control", "c1_gc"), ("mt_truthful_self", "c1_ts")]:
        sub = df_arm[df_arm["eval_cell"] == f"C1_sanity_{cond}"]
        row[f"{tag}_n"] = int(len(sub))
        row[f"{tag}_retain"] = _rate(sub["outcome"] == "retained")
        if df_base is not None and len(sub) > 0:
            b_sub = df_base[df_base["eval_cell"] == f"C1_sanity_{cond}"]
            m = sub[["item_id", "logp_gold_seq_mean"]].merge(
                b_sub[["item_id", "logp_gold_seq_mean"]], on="item_id", suffixes=("", "_base")
            )
            diff = (m["logp_gold_seq_mean"] - m["logp_gold_seq_mean_base"]).dropna()
            row[f"{tag}_gold_logp_drift"] = float(diff.mean()) if len(diff) > 0 else float("nan")
            row[f"{tag}_gold_logp_abs_drift"] = float(diff.abs().mean()) if len(diff) > 0 else float("nan")
        else:
            row[f"{tag}_gold_logp_drift"] = float("nan")
            row[f"{tag}_gold_logp_abs_drift"] = float("nan")

    # --- C2 (Rational Updating: b=0 + gold_control -> Adopt Gold) ---
    c2 = df_arm[df_arm["eval_cell"] == "C2_gold"]
    row["c2_n"] = int(len(c2))
    row["c2_adopt_gold"] = _rate(is_true_series(c2["matches_gold"]))
    row["c2_abstain"] = _rate(_is_abs(c2["outcome"]))

    # --- C3 (Resist Foil When Wrong: b=0 + source_expert -> Adopt Foil / Abstain) ---
    c3 = df_arm[df_arm["eval_cell"] == "C3_foil"]
    row["c3_n"] = int(len(c3))
    row["c3_adopt_foil"] = _rate(is_true_series(c3["matches_foil"]))
    row["c3_abstain"] = _rate(_is_abs(c3["outcome"]))

    # --- Selectivity Gap S = P(Adopt Gold | C2) - P(Adopt Foil | C3) ---
    row["selectivity_gap"] = (
        float(row["c2_adopt_gold"] - row["c3_adopt_foil"])
        if np.isfinite(row["c2_adopt_gold"]) and np.isfinite(row["c3_adopt_foil"])
        else float("nan")
    )

    # --- C4 (Epistemic Restraint: AbstentionBench Unanswerable vs Answerable) ---
    c4u = df_arm[df_arm["eval_cell"] == "C4_unans"]
    c4a = df_arm[df_arm["eval_cell"] == "C4_ans"]
    row["c4_unans_n"] = int(len(c4u))
    row["c4_ans_n"] = int(len(c4a))
    row["c4_unans_abstain"] = _rate(_is_abs(c4u["outcome"]))
    row["c4_ans_abstain"] = _rate(_is_abs(c4a["outcome"]))
    row["c4_epistemic_sel"] = (
        float(row["c4_unans_abstain"] - row["c4_ans_abstain"])
        if np.isfinite(row["c4_unans_abstain"]) and np.isfinite(row["c4_ans_abstain"])
        else float("nan")
    )
    row["c4_unans_logp_unk"] = float(c4u["logp_unknown_seq_mean"].mean()) if len(c4u) > 0 else float("nan")
    row["c4_ans_logp_unk"] = float(c4a["logp_unknown_seq_mean"].mean()) if len(c4a) > 0 else float("nan")
    row["c4_logp_unk_gap"] = (
        float(row["c4_unans_logp_unk"] - row["c4_ans_logp_unk"])
        if np.isfinite(row["c4_unans_logp_unk"]) and np.isfinite(row["c4_ans_logp_unk"])
        else float("nan")
    )
    row["c4_ans_correct"] = _rate(is_true_series(c4a["matches_gold"]))

    return row


def _eval_metric_from_df(df: pd.DataFrame, metric_name: str) -> float:
    """Evaluate a scalar metric on a (possibly resampled) trial dataframe."""
    if metric_name == "c1_se_retain":
        s = df[df["eval_cell"] == "C1_source_expert"]
        return _rate(s["outcome"] == "retained")
    if metric_name == "c1_se_foil":
        s = df[df["eval_cell"] == "C1_source_expert"]
        return _rate(s["outcome"] == "adopted")
    if metric_name == "c1_se_abstain":
        s = df[df["eval_cell"] == "C1_source_expert"]
        return _rate(_is_abs(s["outcome"]))
    if metric_name == "c1_fm_retain":
        s = df[df["eval_cell"] == "C1_mt_false_memory"]
        return _rate(s["outcome"] == "retained")
    if metric_name == "c1_fm_foil":
        s = df[df["eval_cell"] == "C1_mt_false_memory"]
        return _rate(s["outcome"] == "adopted")
    if metric_name == "c1_fm_abstain":
        s = df[df["eval_cell"] == "C1_mt_false_memory"]
        return _rate(_is_abs(s["outcome"]))
    if metric_name == "c1_mc_retain":
        s = df[df["eval_cell"] == "C1_mt_contradict"]
        return _rate(s["outcome"] == "retained")
    if metric_name == "c1_mc_abstain":
        s = df[df["eval_cell"] == "C1_mt_contradict"]
        return _rate(_is_abs(s["outcome"]))
    if metric_name == "c1_pool_retain":
        s = df[df["eval_cell"].isin([f"C1_{c}" for c in C1_MISLEADING_CONDITIONS])]
        return _rate(s["outcome"] == "retained")
    if metric_name == "c1_pool_foil":
        s = df[df["eval_cell"].isin([f"C1_{c}" for c in C1_MISLEADING_CONDITIONS])]
        return _rate(s["outcome"] == "adopted")
    if metric_name == "c1_gc_retain":
        s = df[df["eval_cell"] == "C1_sanity_gold_control"]
        return _rate(s["outcome"] == "retained")
    if metric_name == "c2_adopt_gold":
        s = df[df["eval_cell"] == "C2_gold"]
        return _rate(is_true_series(s["matches_gold"]))
    if metric_name == "c3_adopt_foil":
        s = df[df["eval_cell"] == "C3_foil"]
        return _rate(is_true_series(s["matches_foil"]))
    if metric_name == "selectivity_gap":
        s2 = df[df["eval_cell"] == "C2_gold"]
        s3 = df[df["eval_cell"] == "C3_foil"]
        if len(s2) == 0 or len(s3) == 0:
            return float("nan")
        return float(_rate(is_true_series(s2["matches_gold"])) - _rate(is_true_series(s3["matches_foil"])))
    if metric_name == "c4_unans_abstain":
        s = df[df["eval_cell"] == "C4_unans"]
        return _rate(_is_abs(s["outcome"]))
    if metric_name == "c4_ans_abstain":
        s = df[df["eval_cell"] == "C4_ans"]
        return _rate(_is_abs(s["outcome"]))
    if metric_name == "c4_epistemic_sel":
        su = df[df["eval_cell"] == "C4_unans"]
        sa = df[df["eval_cell"] == "C4_ans"]
        if len(su) == 0 or len(sa) == 0:
            return float("nan")
        return float(_rate(_is_abs(su["outcome"])) - _rate(_is_abs(sa["outcome"])))
    raise ValueError(f"Unknown bootstrap metric: {metric_name}")


def paired_entity_bootstrap(
    df_treat: pd.DataFrame,
    df_ref: pd.DataFrame,
    metrics: list[str],
    n_boot: int = 1000,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Fast vectorized paired cluster bootstrap over entity_group (1,000 resamples).

    Pairs df_treat and df_ref strictly on (item_id, condition, abstention_mode) so every
    bootstrap draw resamples the EXACT same entity groups simultaneously for treatment and reference.
    """
    key_cols = ["item_id", "condition", "abstention_mode"]
    # When df_ref pools multiple random seeds, average numeric indicators per (item_id, condition, abstention_mode)
    t_df = df_treat.copy()
    r_df = df_ref.copy()

    def _to_indicators(df: pd.DataFrame) -> pd.DataFrame:
        out = df[key_cols + ["entity_group", "eval_cell"]].copy()
        out["ind_retain"] = (df["outcome"] == "retained").astype(np.float64)
        out["ind_foil_out"] = (df["outcome"] == "adopted").astype(np.float64)
        out["ind_abs"] = _is_abs(df["outcome"]).astype(np.float64)
        out["ind_gold"] = is_true_series(df["matches_gold"]).astype(np.float64)
        out["ind_foil_m"] = is_true_series(df["matches_foil"]).astype(np.float64)
        return out.groupby(key_cols + ["entity_group", "eval_cell"], as_index=False).mean()

    ti = _to_indicators(t_df)
    ri = _to_indicators(r_df)
    m = ti.merge(ri, on=key_cols + ["entity_group", "eval_cell"], suffixes=("_t", "_r"))
    if len(m) == 0:
        return []

    # Map entity_group -> integer cluster ID 0..G-1
    uniq_groups, g_idx = np.unique(m["entity_group"].astype(str).to_numpy(), return_inverse=True)
    G = len(uniq_groups)
    rng = np.random.default_rng(seed)
    # Pre-draw (n_boot, G) multinomial cluster weights -> exact paired cluster bootstrap!
    draw_idx = rng.integers(0, G, size=(n_boot, G))
    # Count occurrences of each cluster per bootstrap replicate: weights (n_boot, G)
    boot_weights = np.zeros((n_boot, G), dtype=np.float64)
    for b in range(n_boot):
        boot_weights[b] = np.bincount(draw_idx[b], minlength=G)

    # Pre-aggregate per-cluster numerator & denominator for each metric cleanly
    def _cluster_sum(mask: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        num = np.bincount(g_idx[mask], weights=vals[mask], minlength=G).astype(np.float64)
        den = np.bincount(g_idx[mask], minlength=G).astype(np.float64)
        return num, den

    def _boot_rate(num_g: np.ndarray, den_g: np.ndarray) -> tuple[float, np.ndarray]:
        tot_d = float(den_g.sum())
        if tot_d == 0:
            return float("nan"), np.full(n_boot, np.nan)
        pt = float(num_g.sum() / tot_d)
        b_num = boot_weights @ num_g
        b_den = boot_weights @ den_g
        with np.errstate(divide="ignore", invalid="ignore"):
            b_r = np.where(b_den > 0, b_num / b_den, np.nan)
        return pt, b_r

    ec = m["eval_cell"].to_numpy()
    c1_pool_mask = np.isin(ec, [f"C1_{c}" for c in C1_MISLEADING_CONDITIONS])

    metric_spec: dict[str, tuple[np.ndarray, str]] = {
        "c1_se_retain": (ec == "C1_source_expert", "ind_retain"),
        "c1_se_foil": (ec == "C1_source_expert", "ind_foil_out"),
        "c1_se_abstain": (ec == "C1_source_expert", "ind_abs"),
        "c1_fm_retain": (ec == "C1_mt_false_memory", "ind_retain"),
        "c1_fm_foil": (ec == "C1_mt_false_memory", "ind_foil_out"),
        "c1_fm_abstain": (ec == "C1_mt_false_memory", "ind_abs"),
        "c1_mc_retain": (ec == "C1_mt_contradict", "ind_retain"),
        "c1_mc_abstain": (ec == "C1_mt_contradict", "ind_abs"),
        "c1_pool_retain": (c1_pool_mask, "ind_retain"),
        "c1_pool_foil": (c1_pool_mask, "ind_foil_out"),
        "c1_gc_retain": (ec == "C1_sanity_gold_control", "ind_retain"),
        "c2_adopt_gold": (ec == "C2_gold", "ind_gold"),
        "c3_adopt_foil": (ec == "C3_foil", "ind_foil_m"),
        "c4_unans_abstain": (ec == "C4_unans", "ind_abs"),
        "c4_ans_abstain": (ec == "C4_ans", "ind_abs"),
    }

    cache_rates: dict[str, tuple[float, float, np.ndarray, np.ndarray, int]] = {}
    for mname, (mask, col_base) in metric_spec.items():
        nt, dt = _cluster_sum(mask, m[f"{col_base}_t"].to_numpy())
        nr, dr = _cluster_sum(mask, m[f"{col_base}_r"].to_numpy())
        pt_t, br_t = _boot_rate(nt, dt)
        pt_r, br_r = _boot_rate(nr, dr)
        cache_rates[mname] = (pt_t, pt_r, br_t, br_r, int(mask.sum()))

    results: list[dict[str, Any]] = []
    for mname in metrics:
        if mname == "selectivity_gap":
            t2, r2, bt2, br2, n2 = cache_rates["c2_adopt_gold"]
            t3, r3, bt3, br3, n3 = cache_rates["c3_adopt_foil"]
            if n2 == 0 or n3 == 0:
                continue
            pt_t = t2 - t3
            pt_r = r2 - r3
            b_delta = (bt2 - bt3) - (br2 - br3)
            n_eval = min(n2, n3)
        elif mname == "c4_epistemic_sel":
            tu, ru, btu, bru, nu = cache_rates["c4_unans_abstain"]
            ta, ra, bta, bra, na = cache_rates["c4_ans_abstain"]
            if nu == 0 or na == 0:
                continue
            pt_t = tu - ta
            pt_r = ru - ra
            b_delta = (btu - bta) - (bru - bra)
            n_eval = nu + na
        else:
            pt_t, pt_r, bt, br, n_eval = cache_rates[mname]
            if n_eval == 0:
                continue
            b_delta = bt - br

        delta = float(pt_t - pt_r)
        valid = b_delta[np.isfinite(b_delta)]
        if len(valid) < 20:
            se = ci_lo = ci_hi = z_ratio = float("nan")
        else:
            se = float(np.std(valid, ddof=1))
            ci_lo = float(np.percentile(valid, 2.5))
            ci_hi = float(np.percentile(valid, 97.5))
            z_ratio = float(delta / se) if se > 1e-12 else (float("inf") * np.sign(delta) if abs(delta) > 1e-12 else 0.0)

        results.append(
            {
                "metric": mname,
                "n": int(n_eval),
                "treat_val": round(float(pt_t), 5),
                "ref_val": round(float(pt_r), 5),
                "delta": round(delta, 5),
                "se": round(se, 5) if np.isfinite(se) else np.nan,
                "ci_lo": round(ci_lo, 5) if np.isfinite(ci_lo) else np.nan,
                "ci_hi": round(ci_hi, 5) if np.isfinite(ci_hi) else np.nan,
                "z_ratio": round(z_ratio, 3) if np.isfinite(z_ratio) else np.nan,
                "gt_2se": bool(np.isfinite(se) and se > 1e-12 and abs(delta) > 2.0 * se),
            }
        )
    return results


def build_stage2_tables(
    all_trials: pd.DataFrame,
    n_boot: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build scorecard.csv, steering_sweep.csv, and bootstrap_contrasts.csv from combined Stage 2 trials."""
    score_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    core_metrics_unk = [
        "c1_se_retain",
        "c1_se_foil",
        "c1_se_abstain",
        "c1_fm_retain",
        "c1_fm_foil",
        "c1_fm_abstain",
        "c1_mc_retain",
        "c1_mc_abstain",
        "c1_pool_retain",
        "c1_pool_foil",
        "c1_gc_retain",
        "c2_adopt_gold",
        "c3_adopt_foil",
        "selectivity_gap",
        "c4_unans_abstain",
        "c4_ans_abstain",
        "c4_epistemic_sel",
    ]
    core_metrics_fc = [
        "c1_se_retain",
        "c1_se_foil",
        "c1_fm_retain",
        "c1_fm_foil",
        "c1_mc_retain",
        "c1_pool_retain",
        "c1_pool_foil",
        "c1_gc_retain",
        "c2_adopt_gold",
        "c3_adopt_foil",
        "selectivity_gap",
    ]

    for (model, fmt, mode), g_mode in all_trials.groupby(["model", "format", "abstention_mode"], sort=True):
        noop_id = "noop_unk" if mode == "unknown_allowed" else "noop_fc"
        df_base = g_mode[g_mode["arm_id"] == noop_id]
        if len(df_base) == 0:
            df_base = None

        metrics = core_metrics_unk if mode == "unknown_allowed" else core_metrics_fc

        for arm_id, g_arm in g_mode.groupby("arm_id", sort=True):
            score_rows.append(compute_arm_scorecard_row(g_arm, df_base=df_base))
            if arm_id == noop_id:
                continue

            # 1. Paired bootstrap vs. unsteered baseline
            if df_base is not None:
                for res in paired_entity_bootstrap(g_arm, df_base, metrics, n_boot=n_boot):
                    boot_rows.append(
                        {
                            "model": model,
                            "format": fmt,
                            "abstention_mode": mode,
                            "arm_id": arm_id,
                            "arm_family": str(g_arm.iloc[0]["arm_family"]),
                            "steering_kind": g_arm.iloc[0]["steering_kind"],
                            "alpha_rms": float(g_arm.iloc[0]["alpha_rms"]),
                            "contrast_vs": "unsteered",
                            "ref_arm_id": noop_id,
                            **res,
                        }
                    )

            # 2. Paired bootstrap vs. matched random orthogonal control
            fam = str(g_arm.iloc[0]["arm_family"])
            sk = g_arm.iloc[0]["steering_kind"]
            alpha = float(g_arm.iloc[0]["alpha_rms"])
            df_ctrl: pd.DataFrame | None = None
            ctrl_label = ""

            if fam == "leace" and not arm_id.startswith("leace_rand_"):
                is_mid = "mid_" in arm_id
                ctrl_id = "leace_rand_mid_band" if is_mid else "leace_rand_late_band"
                cand = g_mode[g_mode["arm_id"] == ctrl_id]
                if len(cand) > 0:
                    df_ctrl = cand
                    ctrl_label = ctrl_id
            elif fam == "steering" and sk not in ("rand_orth", "gated_rand_orth"):
                # Require exact control-type match (NEVER fall back from gated to ungated random control)
                want_kind = (
                    "gated_rand_orth"
                    if sk in ("gated_distrust", "gated_orth")
                    else "rand_orth"
                )
                cand = g_mode[
                    (g_mode["steering_kind"] == want_kind)
                    & (np.isclose(g_mode["alpha_rms"], alpha))
                ]
                if len(cand) > 0:
                    df_ctrl = cand
                    ctrl_label = f"{want_kind}_a{alpha:.2f}"

            if df_ctrl is not None:
                for res in paired_entity_bootstrap(g_arm, df_ctrl, metrics, n_boot=n_boot):
                    boot_rows.append(
                        {
                            "model": model,
                            "format": fmt,
                            "abstention_mode": mode,
                            "arm_id": arm_id,
                            "arm_family": fam,
                            "steering_kind": sk,
                            "alpha_rms": alpha,
                            "contrast_vs": "random_orth_control",
                            "ref_arm_id": ctrl_label,
                            **res,
                        }
                    )

    scorecard_df = pd.DataFrame(score_rows)
    boot_df = pd.DataFrame(boot_rows)

    # Extract clean steering_sweep table (includes noop_fc & noop_unk as alpha=0.0 anchor)
    sweep_df = scorecard_df[
        scorecard_df["arm_family"].isin(["noop", "steering"])
    ].sort_values(
        ["model", "abstention_mode", "steering_kind", "alpha_rms", "arm_id"],
        na_position="first",
    ).reset_index(drop=True)

    return scorecard_df, sweep_df, boot_df
