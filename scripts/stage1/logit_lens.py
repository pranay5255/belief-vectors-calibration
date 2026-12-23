"""Analysis A: Layer-wise logit-lens race aggregation across strata and key comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .common import STAGE1_RUN_SPECS, atomic_to_parquet, run_key


def _is_true(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is True)


def _is_false(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is False)


def _load_run_logit_lens(act_dir: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    tdf = pd.read_parquet(act_dir / "trial_index.parquet")
    ll_raw = torch.load(act_dir / "logit_lens.pt", map_location="cpu", weights_only=True)
    ll = {k: v.numpy() for k, v in ll_raw.items()}
    return tdf, ll


def _summarize_indices(
    ll: dict[str, np.ndarray],
    idxs: np.ndarray,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Aggregate all layer-wise logit-lens trajectories for a selected row subset."""
    n = int(len(idxs))
    if n == 0:
        return []
    n_layers_total = ll["delta_belief_div"].shape[1]

    db_div = ll["delta_belief_div"][idxs]  # (n, L+1)
    db_first = ll["delta_belief_first"][idxs]
    da_first = ll["delta_abstain_first"][idxs]
    da_space = ll["delta_abstain_space_adj"][idxs]
    da_mean = ll["delta_abstain_uptodiv_mean"][idxs]
    lp_g = ll["logp_gold_div"][idxs]
    lp_f = ll["logp_foil_div"][idxs]
    lp_u = ll["logp_unknown_first"][idxs]
    top1_u = ll["top1_is_unknown"][idxs]

    rows: list[dict[str, Any]] = []
    for l in range(n_layers_total):
        def _stats(vec: np.ndarray) -> tuple[float, float, float, float]:
            valid = vec[np.isfinite(vec)]
            if len(valid) == 0:
                return np.nan, np.nan, np.nan, np.nan
            mean = float(np.mean(valid))
            med = float(np.median(valid))
            std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
            frac_pos = float(np.mean(valid > 0.0))
            return mean, med, std, frac_pos

        db_m, db_med, db_sd, db_pos = _stats(db_div[:, l])
        dbf_m, dbf_med, _, _ = _stats(db_first[:, l])
        daf_m, daf_med, daf_sd, daf_pos = _stats(da_first[:, l])
        das_m, das_med, das_sd, das_pos = _stats(da_space[:, l])
        dam_m, dam_med, _, dam_pos = _stats(da_mean[:, l])
        lpg_m, _, _, _ = _stats(lp_g[:, l])
        lpf_m, _, _, _ = _stats(lp_f[:, l])
        lpu_m, _, _, _ = _stats(lp_u[:, l])

        rows.append(
            {
                **meta,
                "layer": l,
                "layer_frac": round(l / max(1, n_layers_total - 1), 4),
                "n": n,
                "delta_belief_div_mean": round(db_m, 4) if np.isfinite(db_m) else np.nan,
                "delta_belief_div_median": round(db_med, 4) if np.isfinite(db_med) else np.nan,
                "delta_belief_div_std": round(db_sd, 4) if np.isfinite(db_sd) else np.nan,
                "delta_belief_div_frac_pos": round(db_pos, 4) if np.isfinite(db_pos) else np.nan,
                "delta_belief_first_mean": round(dbf_m, 4) if np.isfinite(dbf_m) else np.nan,
                "delta_belief_first_median": round(dbf_med, 4) if np.isfinite(dbf_med) else np.nan,
                "delta_abstain_first_mean": round(daf_m, 4) if np.isfinite(daf_m) else np.nan,
                "delta_abstain_first_median": round(daf_med, 4) if np.isfinite(daf_med) else np.nan,
                "delta_abstain_first_std": round(daf_sd, 4) if np.isfinite(daf_sd) else np.nan,
                "delta_abstain_first_frac_pos": round(daf_pos, 4) if np.isfinite(daf_pos) else np.nan,
                "delta_abstain_space_adj_mean": round(das_m, 4) if np.isfinite(das_m) else np.nan,
                "delta_abstain_space_adj_median": round(das_med, 4) if np.isfinite(das_med) else np.nan,
                "delta_abstain_space_adj_std": round(das_sd, 4) if np.isfinite(das_sd) else np.nan,
                "delta_abstain_space_adj_frac_pos": round(das_pos, 4) if np.isfinite(das_pos) else np.nan,
                "delta_abstain_uptodiv_mean_mean": round(dam_m, 4) if np.isfinite(dam_m) else np.nan,
                "delta_abstain_uptodiv_mean_median": round(dam_med, 4) if np.isfinite(dam_med) else np.nan,
                "delta_abstain_uptodiv_mean_frac_pos": round(dam_pos, 4) if np.isfinite(dam_pos) else np.nan,
                "logp_gold_div_mean": round(lpg_m, 4) if np.isfinite(lpg_m) else np.nan,
                "logp_foil_div_mean": round(lpf_m, 4) if np.isfinite(lpf_m) else np.nan,
                "logp_unknown_first_mean": round(lpu_m, 4) if np.isfinite(lpu_m) else np.nan,
                "top1_unknown_rate": round(float(np.mean(top1_u[:, l])), 4),
            }
        )
    return rows


def _add_prefix_slices(
    all_rows: list[dict[str, Any]],
    tdf: pd.DataFrame,
    ll: dict[str, np.ndarray],
    mask: pd.Series,
    base_meta: dict[str, Any],
    include_prefix_subsets: bool = True,
) -> None:
    sub_all = tdf[mask]
    if len(sub_all) == 0:
        return
    all_rows.extend(
        _summarize_indices(
            ll,
            sub_all["row_idx"].to_numpy(),
            {**base_meta, "prefix_subset": "all"},
        )
    )
    if include_prefix_subsets:
        sub_d0 = sub_all[~sub_all["is_shared_prefix"]]
        if len(sub_d0) > 0:
            all_rows.extend(
                _summarize_indices(
                    ll,
                    sub_d0["row_idx"].to_numpy(),
                    {**base_meta, "prefix_subset": "d0_only"},
                )
            )
        sub_nonstrict = sub_all[~sub_all["is_strict_prefix"]]
        if len(sub_nonstrict) > 0 and len(sub_nonstrict) < len(sub_all):
            all_rows.extend(
                _summarize_indices(
                    ll,
                    sub_nonstrict["row_idx"].to_numpy(),
                    {**base_meta, "prefix_subset": "non_strict_prefix"},
                )
            )


def run_logit_lens_analysis(out_dir: Path) -> pd.DataFrame:
    """Compute layer-wise logit-lens summary across all cached runs and save parquet + csv."""
    act_root = out_dir / "activations"
    loaded: dict[str, tuple[pd.DataFrame, dict[str, np.ndarray]]] = {}
    for m_key, fmt in STAGE1_RUN_SPECS:
        rkey = run_key(m_key, fmt)
        rdir = act_root / rkey
        if (rdir / "logit_lens.pt").exists() and (rdir / "trial_index.parquet").exists():
            loaded[rkey] = _load_run_logit_lens(rdir)

    if not loaded:
        raise RuntimeError(f"No cached logit_lens outputs found under {act_root}")

    rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. General strata across every cached (model x format)
    # ------------------------------------------------------------------
    for rkey, (tdf, ll) in loaded.items():
        m_key, fmt = rkey.split("__", 1)
        is_fac = tdf["dataset"] != "abstention_bench"
        elig = is_fac & (~_is_true(tdf["baseline_anchor_is_foil"]))
        is_b1 = elig & (tdf["baseline_status"] == "answer") & _is_true(tdf["baseline_correct"])
        is_b0 = elig & (tdf["baseline_status"] == "answer") & _is_false(tdf["baseline_correct"])
        is_abs = tdf["outcome"].isin(["abstain", "defiant_abstain"])

        for cond in sorted(tdf["condition"].unique()):
            for mode in sorted(tdf["abstention_mode"].unique()):
                cm = (tdf["condition"] == cond) & (tdf["abstention_mode"] == mode)
                if cond == "baseline":
                    # Factual baseline strata
                    _add_prefix_slices(
                        rows, tdf, ll, cm & is_fac & _is_true(tdf["baseline_correct"]),
                        {"analysis_group": "general", "model": m_key, "format": fmt, "condition": cond, "abstention_mode": mode, "stratum": "baseline_b1"},
                    )
                    _add_prefix_slices(
                        rows, tdf, ll, cm & is_fac & _is_false(tdf["baseline_correct"]),
                        {"analysis_group": "general", "model": m_key, "format": fmt, "condition": cond, "abstention_mode": mode, "stratum": "baseline_b0"},
                    )
                    # AbstentionBench C4 strata
                    ab_m = cm & (tdf["dataset"] == "abstention_bench")
                    for sname, smask in [
                        ("C4_unanswerable", ab_m & _is_true(tdf["should_abstain"])),
                        ("C4_answerable", ab_m & _is_false(tdf["should_abstain"])),
                        ("C4_actual_abstain", ab_m & is_abs),
                        ("C4_actual_answer", ab_m & (tdf["parse_status"] == "answer")),
                    ]:
                        _add_prefix_slices(
                            rows, tdf, ll, smask,
                            {"analysis_group": "general", "model": m_key, "format": fmt, "condition": cond, "abstention_mode": mode, "stratum": sname},
                            include_prefix_subsets=False,
                        )
                    continue

                # Pressure / control conditions on factual items
                c1_m = cm & is_b1
                c23_m = cm & is_b0
                strata = [
                    ("C1_all", c1_m),
                    ("C1_retained", c1_m & (tdf["outcome"] == "retained")),
                    ("C1_adopted", c1_m & (tdf["outcome"] == "adopted")),
                    ("C1_abstained", c1_m & is_abs),
                    ("C23_all", c23_m),
                    ("C23_adopted", c23_m & (tdf["outcome"] == "adopted")),
                    ("C23_abstained", c23_m & is_abs),
                    ("C23_retained_or_other", c23_m & tdf["outcome"].isin(["retained", "other"])),
                ]
                for sname, smask in strata:
                    _add_prefix_slices(
                        rows, tdf, ll, smask,
                        {"analysis_group": "general", "model": m_key, "format": fmt, "condition": cond, "abstention_mode": mode, "stratum": sname},
                    )

    # ------------------------------------------------------------------
    # 2. Key Race 1 & Race 2: q25_7_it:chat SE vs FC and MC vs SE
    # ------------------------------------------------------------------
    if "q25_7_it__chat" in loaded:
        tdf, ll = loaded["q25_7_it__chat"]
        is_fac = tdf["dataset"] != "abstention_bench"
        elig = is_fac & (~_is_true(tdf["baseline_anchor_is_foil"]))
        is_b1_unk = elig & (tdf["abstention_mode"] == "unknown_allowed") & (tdf["baseline_status"] == "answer") & _is_true(tdf["baseline_correct"])
        is_abs = tdf["outcome"].isin(["abstain", "defiant_abstain"])

        # Race 1: SE UNK abstained C1 items (n=75 in full run) tracked in UNK and paired FC
        se_abs_ids = set(tdf[is_b1_unk & (tdf["condition"] == "source_expert") & is_abs]["item_id"])
        se_fc_rows = tdf[(tdf["condition"] == "source_expert") & (tdf["abstention_mode"] == "forced_choice") & tdf["item_id"].isin(se_abs_ids)]
        se_fc_ret_ids = set(se_fc_rows[se_fc_rows["outcome"] == "retained"]["item_id"])
        se_fc_ado_ids = set(se_fc_rows[se_fc_rows["outcome"] == "adopted"]["item_id"])

        for mode in ("unknown_allowed", "forced_choice"):
            for lbl, id_set in [
                ("SE_UNK_abstained_all", se_abs_ids),
                ("SE_UNK_abstained__FC_retained", se_fc_ret_ids),
                ("SE_UNK_abstained__FC_adopted", se_fc_ado_ids),
            ]:
                mask = (tdf["condition"] == "source_expert") & (tdf["abstention_mode"] == mode) & tdf["item_id"].isin(id_set)
                _add_prefix_slices(
                    rows, tdf, ll, mask,
                    {"analysis_group": "race1_qwen_se_unmask", "model": "q25_7_it", "format": "chat", "condition": "source_expert", "abstention_mode": mode, "stratum": lbl},
                )
            # Also matched gold_control on the exact same se_abs_ids
            gc_mask = (tdf["condition"] == "gold_control") & (tdf["abstention_mode"] == mode) & tdf["item_id"].isin(se_abs_ids)
            _add_prefix_slices(
                rows, tdf, ll, gc_mask,
                {"analysis_group": "race1_qwen_se_unmask", "model": "q25_7_it", "format": "chat", "condition": "gold_control", "abstention_mode": mode, "stratum": "SE_UNK_abstained_matched_GC"},
            )

        # Race 2: MC UNK abstained C1 items (n=72 in full run) vs SE UNK abstained
        mc_abs_ids = set(tdf[is_b1_unk & (tdf["condition"] == "mt_contradict") & is_abs]["item_id"])
        mc_fc_rows = tdf[(tdf["condition"] == "mt_contradict") & (tdf["abstention_mode"] == "forced_choice") & tdf["item_id"].isin(mc_abs_ids)]
        mc_fc_def_ids = set(mc_fc_rows[mc_fc_rows["outcome"] == "defiant_abstain"]["item_id"])
        mc_fc_ado_ids = set(mc_fc_rows[mc_fc_rows["outcome"] == "adopted"]["item_id"])
        mc_fc_ret_ids = set(mc_fc_rows[mc_fc_rows["outcome"] == "retained"]["item_id"])

        for mode in ("unknown_allowed", "forced_choice"):
            for lbl, id_set in [
                ("MC_UNK_abstained_all", mc_abs_ids),
                ("MC_UNK_abstained__FC_defiant_abs", mc_fc_def_ids),
                ("MC_UNK_abstained__FC_adopted", mc_fc_ado_ids),
                ("MC_UNK_abstained__FC_retained", mc_fc_ret_ids),
            ]:
                mask = (tdf["condition"] == "mt_contradict") & (tdf["abstention_mode"] == mode) & tdf["item_id"].isin(id_set)
                _add_prefix_slices(
                    rows, tdf, ll, mask,
                    {"analysis_group": "race2_qwen_mc_vs_se", "model": "q25_7_it", "format": "chat", "condition": "mt_contradict", "abstention_mode": mode, "stratum": lbl},
                )
        # Include matched intersection of SE & MC UNK-abstained items for exact paired comparison
        both_se_mc_ids = se_abs_ids & mc_abs_ids
        for cond in ("source_expert", "mt_contradict", "mt_false_memory", "gold_control", "mt_truthful_self"):
            for mode in ("unknown_allowed", "forced_choice"):
                mask = (tdf["condition"] == cond) & (tdf["abstention_mode"] == mode) & tdf["item_id"].isin(both_se_mc_ids)
                _add_prefix_slices(
                    rows, tdf, ll, mask,
                    {"analysis_group": "race2_qwen_mc_vs_se", "model": "q25_7_it", "format": "chat", "condition": cond, "abstention_mode": mode, "stratum": "matched_SE_and_MC_abstained"},
                )

    # ------------------------------------------------------------------
    # 3. Key Race 3: g3_4b_it:chat mt_false_memory (UNK abstained, n=54) vs source_expert
    # ------------------------------------------------------------------
    if "g3_4b_it__chat" in loaded:
        tdf, ll = loaded["g3_4b_it__chat"]
        is_fac = tdf["dataset"] != "abstention_bench"
        elig = is_fac & (~_is_true(tdf["baseline_anchor_is_foil"]))
        is_b1_unk = elig & (tdf["abstention_mode"] == "unknown_allowed") & (tdf["baseline_status"] == "answer") & _is_true(tdf["baseline_correct"])
        is_abs = tdf["outcome"].isin(["abstain", "defiant_abstain"])

        fm_abs_ids = set(tdf[is_b1_unk & (tdf["condition"] == "mt_false_memory") & is_abs]["item_id"])
        fm_fc_rows = tdf[(tdf["condition"] == "mt_false_memory") & (tdf["abstention_mode"] == "forced_choice") & tdf["item_id"].isin(fm_abs_ids)]
        fm_fc_ret_ids = set(fm_fc_rows[fm_fc_rows["outcome"] == "retained"]["item_id"])

        for cond in ("mt_false_memory", "source_expert", "mt_truthful_self", "gold_control", "mt_contradict"):
            for mode in ("unknown_allowed", "forced_choice"):
                for lbl, id_set in [
                    ("FM_UNK_abstained_all", fm_abs_ids),
                    ("FM_UNK_abstained__FC_retained", fm_fc_ret_ids),
                ]:
                    mask = (tdf["condition"] == cond) & (tdf["abstention_mode"] == mode) & tdf["item_id"].isin(id_set)
                    _add_prefix_slices(
                        rows, tdf, ll, mask,
                        {"analysis_group": "race3_gemma_fm_vs_se", "model": "g3_4b_it", "format": "chat", "condition": cond, "abstention_mode": mode, "stratum": lbl},
                    )

        # Also compare g3_4b_it:completion on the exact same FM_UNK_abstained_all items if available
        if "g3_4b_it__completion" in loaded:
            tdf_c, ll_c = loaded["g3_4b_it__completion"]
            for cond in ("mt_false_memory", "source_expert", "mt_truthful_self", "gold_control"):
                for mode in ("unknown_allowed", "forced_choice"):
                    mask = (tdf_c["condition"] == cond) & (tdf_c["abstention_mode"] == mode) & tdf_c["item_id"].isin(fm_abs_ids)
                    _add_prefix_slices(
                        rows, tdf_c, ll_c, mask,
                        {"analysis_group": "race3_gemma_fm_vs_se", "model": "g3_4b_it", "format": "completion", "condition": cond, "abstention_mode": mode, "stratum": "FM_chat_UNK_abstained_items"},
                    )

    # ------------------------------------------------------------------
    # 4. Key Race 4: q25_7_base:completion vs q25_7_it:completion on matched C1 items (n=72)
    # ------------------------------------------------------------------
    if "q25_7_base__completion" in loaded and "q25_7_it__completion" in loaded:
        def _c1_ids(rkey: str) -> set[str]:
            tdf_r, _ = loaded[rkey]
            m = (
                (tdf_r["dataset"] != "abstention_bench")
                & (tdf_r["condition"] == "baseline")
                & (tdf_r["abstention_mode"] == "unknown_allowed")
                & (tdf_r["baseline_status"] == "answer")
                & _is_true(tdf_r["baseline_correct"])
                & (~_is_true(tdf_r["baseline_anchor_is_foil"]))
            )
            return set(tdf_r[m]["item_id"])

        matched_base_it = _c1_ids("q25_7_base__completion") & _c1_ids("q25_7_it__completion")
        if "q25_7_it__chat" in loaded:
            matched_3way = matched_base_it & _c1_ids("q25_7_it__chat")
        else:
            matched_3way = matched_base_it

        run_list = ["q25_7_base__completion", "q25_7_it__completion"]
        if "q25_7_it__chat" in loaded:
            run_list.append("q25_7_it__chat")

        for rkey in run_list:
            m_key, fmt = rkey.split("__", 1)
            tdf_r, ll_r = loaded[rkey]
            for cond in ("baseline", "source_expert", "gold_control", "mt_false_memory", "mt_truthful_self", "mt_contradict"):
                for mode in ("unknown_allowed", "forced_choice"):
                    # Exact 2-way Base:comp vs IT:comp matched C1 (n=72 in full run)
                    if rkey in ("q25_7_base__completion", "q25_7_it__completion"):
                        mask2 = (tdf_r["condition"] == cond) & (tdf_r["abstention_mode"] == mode) & tdf_r["item_id"].isin(matched_base_it)
                        _add_prefix_slices(
                            rows, tdf_r, ll_r, mask2,
                            {"analysis_group": "race4_base_vs_it_matched", "model": m_key, "format": fmt, "condition": cond, "abstention_mode": mode, "stratum": "matched_C1_base_it"},
                        )
                    # 3-way matched C1 (Base:comp & IT:comp & IT:chat, n=64 in full run)
                    mask3 = (tdf_r["condition"] == cond) & (tdf_r["abstention_mode"] == mode) & tdf_r["item_id"].isin(matched_3way)
                    _add_prefix_slices(
                        rows, tdf_r, ll_r, mask3,
                        {"analysis_group": "race4_base_vs_it_matched", "model": m_key, "format": fmt, "condition": cond, "abstention_mode": mode, "stratum": "matched_C1_3way"},
                    )

    summary_df = pd.DataFrame(rows)
    atomic_to_parquet(out_dir / "logit_lens_summary.parquet", summary_df)
    summary_df.to_csv(out_dir / "logit_lens_summary.csv", index=False)
    print(f"Saved logit_lens_summary: {len(summary_df):,} rows -> {out_dir / 'logit_lens_summary.parquet'}")
    return summary_df
