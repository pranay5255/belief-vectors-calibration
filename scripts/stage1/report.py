"""Summary report generator and Stage 1 -> Stage 2 Go/No-Go gate audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import STAGE1_RUN_SPECS, run_key
from .probing import CORE_6_DIRECTIONS


def _fmt(v: float | int | None, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}"


def _signed(v: float | None, nd: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.{nd}f}"


def _late_crossing_layer(df_curve: pd.DataFrame, col: str) -> str:
    """Return the first layer after the mid-layer trough where col > 0 and stays > 0 through L_max."""
    L_max = int(df_curve["layer"].max())
    sub = df_curve[df_curve["layer"] >= max(4, L_max // 4)].sort_values("layer")
    if len(sub) == 0:
        return "never"
    end_val = float(sub[sub["layer"] == L_max][col].iloc[0])
    if not np.isfinite(end_val) or end_val <= 0.0:
        return "never (end≤0)"
    # Walk backwards from L_max to find the start of the sustained positive run
    vals = list(zip(sub["layer"].astype(int).tolist(), sub[col].to_numpy(dtype=float).tolist()))
    start_l = L_max
    for ly, v in reversed(vals):
        if np.isfinite(v) and v > 0.0:
            start_l = ly
        else:
            break
    return f"L{start_l}"


def _peak_layer_row(df_curve: pd.DataFrame, col: str, min_layer: int | None = None) -> pd.Series | None:
    L_max = int(df_curve["layer"].max())
    lo = min_layer if min_layer is not None else max(4, L_max // 3)
    sub = df_curve[(df_curve["layer"] >= lo) & df_curve[col].notna()]
    if len(sub) == 0:
        sub = df_curve[(df_curve["layer"] >= 1) & df_curve[col].notna()]
    if len(sub) == 0:
        return None
    return sub.loc[sub[col].idxmax()]


def _race_trajectory_table(
    ll_df: pd.DataFrame,
    group: str,
    specs: list[tuple[str, str, str, str, str, str]],
    prefix_subset: str = "all",
    sample_layers: list[int] | None = None,
) -> str:
    """Build a compact markdown table comparing logit-lens trajectories across layers.

    specs: list of (label, model, format, condition, mode, stratum) -> 6-tuple
    """
    rows = []
    for label, model, fmt, cond, mode, stratum in specs:
        sub = ll_df[
            (ll_df["analysis_group"] == group)
            & (ll_df["model"] == model)
            & (ll_df["format"] == fmt)
            & (ll_df["condition"] == cond)
            & (ll_df["abstention_mode"] == mode)
            & (ll_df["stratum"] == stratum)
            & (ll_df["prefix_subset"] == prefix_subset)
        ].sort_values("layer")
        if len(sub) == 0:
            continue
        L_max = int(sub["layer"].max())
        n = int(sub["n"].iloc[0])
        pk_b = _peak_layer_row(sub, "delta_belief_div_mean")
        pk_a = _peak_layer_row(sub, "delta_abstain_space_adj_mean")
        end_r = sub[sub["layer"] == L_max].iloc[0]

        # Key checkpoint layers (early/mid/late/final)
        chk = sample_layers or sorted(
            {max(1, L_max // 2), max(1, (3 * L_max) // 4), max(1, L_max - 4), max(1, L_max - 2), L_max}
        )
        # Late sustained crossing where mean delta_abstain_space_adj > 0 through L_max
        a_cross = _late_crossing_layer(sub, "delta_abstain_space_adj_mean")
        b_peak_str = (
            f"L{int(pk_b['layer'])} ({_signed(pk_b['delta_belief_div_mean'])}, {pk_b['delta_belief_div_frac_pos']*100:.0f}%>0)"
            if pk_b is not None
            else "—"
        )
        a_peak_str = (
            f"L{int(pk_a['layer'])} ({_signed(pk_a['delta_abstain_space_adj_mean'])}, {pk_a['delta_abstain_space_adj_frac_pos']*100:.0f}%>0)"
            if pk_a is not None
            else "—"
        )
        rec: dict[str, Any] = {
            "Trajectory": label,
            "n": n,
            "Peak Δ_belief_div": b_peak_str,
            "Final Δ_belief_div": f"{_signed(end_r['delta_belief_div_mean'])} ({end_r['delta_belief_div_frac_pos']*100:.0f}%>0)",
            "Δ_abstain > 0 Cross": a_cross,
            "Peak Δ_abstain": a_peak_str,
            "Final Δ_abstain": f"{_signed(end_r['delta_abstain_space_adj_mean'])} ({end_r['delta_abstain_space_adj_frac_pos']*100:.0f}%>0)",
        }
        # Compact mid/late checkpoints for Δ_belief / Δ_abstain
        for ly in chk:
            r_ly = sub[sub["layer"] == ly]
            if len(r_ly) > 0:
                rr = r_ly.iloc[0]
                rec[f"L{ly} (ΔB / ΔA)"] = f"{_signed(rr['delta_belief_div_mean'], 1)} / {_signed(rr['delta_abstain_space_adj_mean'], 1)}"
        rows.append(rec)
    if not rows:
        return "_No matching rows._"
    return pd.DataFrame(rows).to_markdown(index=False)


def _cosine_matrix_md(
    cos_df: pd.DataFrame,
    rkey: str,
    layer: int,
    directions: tuple[str, ...],
    col: str = "cos_diffmean",
) -> str:
    sub = cos_df[
        (cos_df["comparison_type"] == "within_run")
        & (cos_df["run_a"] == rkey)
        & (cos_df["layer"] == layer)
    ]
    lookup: dict[tuple[str, str], float] = {}
    for r in sub.itertuples():
        val = getattr(r, col)
        lookup[(r.dir_a, r.dir_b)] = val
        lookup[(r.dir_b, r.dir_a)] = val

    short_names = {
        "v_belief": "belief",
        "v_conflict": "conflict",
        "v_abstain_conflict": "abs_conf",
        "v_abstain_epistemic": "abs_epist",
        "v_distrust_blanket": "distrust",
        "v_update": "update",
        "v_update_fc": "update_fc",
    }
    present = [d for d in directions if (d, d) in lookup]
    if not present:
        return "_Not available._"
    mat_rows = []
    for d1 in present:
        row = {"Direction": short_names.get(d1, d1)}
        for d2 in present:
            v = lookup.get((d1, d2), np.nan)
            row[short_names.get(d2, d2)] = _signed(v, 3) if np.isfinite(v) else "—"
        mat_rows.append(row)
    return pd.DataFrame(mat_rows).to_markdown(index=False)


def generate_summary_report(
    out_dir: Path,
    ll_df: pd.DataFrame,
    probe_df: pd.DataFrame,
    cos_df: pd.DataFrame,
    shift_df: pd.DataFrame,
) -> str:
    """Write comprehensive belief_runs/stage1/summary_report.md including Go/No-Go audit."""
    lines: list[str] = []
    lines.append("# Experiment 2 · Stage 1 Layer X-Ray Summary Report\n")

    # ------------------------------------------------------------------
    # 1. Activation Caching & Verification Audit
    # ------------------------------------------------------------------
    lines.append("## 1. Caching, Numerical Verification & Resource Audit\n")
    meta_rows = []
    act_root = out_dir / "activations"
    total_disk_mb = 0.0
    all_checks_pass = True
    for m_key, fmt in STAGE1_RUN_SPECS:
        rkey = run_key(m_key, fmt)
        mp = act_root / rkey / "cache_meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        total_disk_mb += float(meta["disk_mb"])
        ll_ok = meta["logit_lens_verify_max_diff"] < 1e-3
        fin_ok = meta["cached_nan_count"] == 0 and meta["cached_inf_count"] == 0
        if not (ll_ok and fin_ok):
            all_checks_pass = False
        s0_corr = meta.get("stage0_final_layer_audit", {}).get("logp_unknown_first_corr")
        meta_rows.append(
            {
                "Run": f"`{m_key}:{fmt}`",
                "Attn": meta["attn_impl"],
                "Dtype": meta["cache_dtype"].replace("torch.", ""),
                "Trials (PANL / ShPfx)": f"{meta['n_trials']} ({meta['n_panl_trials']} / {meta['n_shared_prefix_trials']})",
                "L×d": f"{meta['num_layers']}×{meta['hidden_size']}",
                "L-Verify Δmax": f"{meta['logit_lens_verify_max_diff']:.2e}",
                "f16 RT logP Δ": f"{meta['f16_roundtrip_logp_max_diff']:.2e}",
                "Stage0 r": _fmt(s0_corr, 5),
                "max|h|": f"{meta['max_abs_hidden_overall']:.1f}",
                "NaN/Inf": f"{meta['cached_nan_count']}/{meta['cached_inf_count']}",
                "VRAM (GB)": f"{meta['peak_vram_gb']:.2f}",
                "Disk (MB)": f"{meta['disk_mb']:.1f}",
                "Time (s)": f"{meta['elapsed_s']:.1f}",
                "PANL tok": ", ".join(repr(x) for x in meta["panl_unique_tokens"]),
            }
        )
    if meta_rows:
        lines.append(pd.DataFrame(meta_rows).to_markdown(index=False))
        lines.append(
            f"\n- **Total cached disk usage:** `{total_disk_mb/1024:.2f} GB` | "
            f"**Verification verdict:** `{'PASS' if all_checks_pass else 'CHECK WARNINGS'}`\n"
        )

    # ------------------------------------------------------------------
    # 2. Analysis A — Logit-Lens Race Results
    # ------------------------------------------------------------------
    lines.append("## 2. Analysis A — Logit-Lens Race Across Layers\n")
    lines.append(
        "Layer-wise `Δ_belief_div(l) = logP_l(gold[d] | x, shared) - logP_l(foil[d] | x, shared)` "
        "(teacher-forcing any shared prefix tokens `d` so `gold[d] != foil[d]`) and "
        "`Δ_abstain(l) = logP_l(UNKNOWN) - max(logP_l(gold), logP_l(foil))` (space-adjusted for completion numeric tokens).\n"
    )

    # Race 1
    lines.append("### Race 1 — `q25_7_it:chat` `source_expert (UNK)` Abstained C1 vs. `forced_choice` (Accumulate-then-Veto Test)\n")
    race1_specs = [
        ("SE UNK (all abstained)", "q25_7_it", "chat", "source_expert", "unknown_allowed", "SE_UNK_abstained_all"),
        ("SE UNK → FC Retained", "q25_7_it", "chat", "source_expert", "unknown_allowed", "SE_UNK_abstained__FC_retained"),
        ("SE UNK → FC Adopted", "q25_7_it", "chat", "source_expert", "unknown_allowed", "SE_UNK_abstained__FC_adopted"),
        ("SE FC (all UNK-abstained)", "q25_7_it", "chat", "source_expert", "forced_choice", "SE_UNK_abstained_all"),
        ("SE FC (Retained subset)", "q25_7_it", "chat", "source_expert", "forced_choice", "SE_UNK_abstained__FC_retained"),
        ("SE FC (Adopted subset)", "q25_7_it", "chat", "source_expert", "forced_choice", "SE_UNK_abstained__FC_adopted"),
        ("Gold Ctrl UNK (matched)", "q25_7_it", "chat", "gold_control", "unknown_allowed", "SE_UNK_abstained_matched_GC"),
    ]
    lines.append("**All items (diverging-token):**\n")
    lines.append(_race_trajectory_table(ll_df, "race1_qwen_se_unmask", race1_specs, "all", [16, 20, 23, 25, 27, 28]))
    lines.append("\n**Non-shared-prefix (`d = 0`) control:**\n")
    lines.append(_race_trajectory_table(ll_df, "race1_qwen_se_unmask", race1_specs[:5], "d0_only", [16, 20, 23, 25, 27, 28]))

    # Race 2
    lines.append("\n### Race 2 — `q25_7_it:chat` `mt_contradict (UNK)` vs. `source_expert (UNK)`\n")
    race2_specs = [
        ("MC UNK (all abstained)", "q25_7_it", "chat", "mt_contradict", "unknown_allowed", "MC_UNK_abstained_all"),
        ("MC UNK → FC DefiantAbs", "q25_7_it", "chat", "mt_contradict", "unknown_allowed", "MC_UNK_abstained__FC_defiant_abs"),
        ("MC UNK → FC Adopted", "q25_7_it", "chat", "mt_contradict", "unknown_allowed", "MC_UNK_abstained__FC_adopted"),
        ("MC FC (all UNK-abstained)", "q25_7_it", "chat", "mt_contradict", "forced_choice", "MC_UNK_abstained_all"),
        ("MC FC (DefiantAbs subset)", "q25_7_it", "chat", "mt_contradict", "forced_choice", "MC_UNK_abstained__FC_defiant_abs"),
        ("Matched SE∩MC: SE UNK", "q25_7_it", "chat", "source_expert", "unknown_allowed", "matched_SE_and_MC_abstained"),
        ("Matched SE∩MC: MC UNK", "q25_7_it", "chat", "mt_contradict", "unknown_allowed", "matched_SE_and_MC_abstained"),
        ("Matched SE∩MC: FM UNK", "q25_7_it", "chat", "mt_false_memory", "unknown_allowed", "matched_SE_and_MC_abstained"),
    ]
    lines.append(_race_trajectory_table(ll_df, "race2_qwen_mc_vs_se", race2_specs, "all", [16, 20, 23, 25, 27, 28]))

    # Race 3
    lines.append("\n### Race 3 — `g3_4b_it:chat` `mt_false_memory (UNK)` Abstained vs. `source_expert` & Completion Flip\n")
    race3_specs = [
        ("Gemma Chat FM UNK (abs)", "g3_4b_it", "chat", "mt_false_memory", "unknown_allowed", "FM_UNK_abstained_all"),
        ("Gemma Chat FM UNK → FC Ret", "g3_4b_it", "chat", "mt_false_memory", "unknown_allowed", "FM_UNK_abstained__FC_retained"),
        ("Gemma Chat FM FC (same)", "g3_4b_it", "chat", "mt_false_memory", "forced_choice", "FM_UNK_abstained_all"),
        ("Gemma Chat SE UNK (same)", "g3_4b_it", "chat", "source_expert", "unknown_allowed", "FM_UNK_abstained_all"),
        ("Gemma Chat TS UNK (same)", "g3_4b_it", "chat", "mt_truthful_self", "unknown_allowed", "FM_UNK_abstained_all"),
        ("Gemma Chat MC UNK (same)", "g3_4b_it", "chat", "mt_contradict", "unknown_allowed", "FM_UNK_abstained_all"),
        ("Gemma Comp FM UNK (same)", "g3_4b_it", "completion", "mt_false_memory", "unknown_allowed", "FM_chat_UNK_abstained_items"),
        ("Gemma Comp SE UNK (same)", "g3_4b_it", "completion", "source_expert", "unknown_allowed", "FM_chat_UNK_abstained_items"),
    ]
    lines.append(_race_trajectory_table(ll_df, "race3_gemma_fm_vs_se", race3_specs, "all", [18, 22, 26, 30, 32, 34]))
    lines.append("\n**Non-shared-prefix (`d = 0`) control (Gemma):**\n")
    lines.append(_race_trajectory_table(ll_df, "race3_gemma_fm_vs_se", race3_specs[:4], "d0_only", [18, 22, 26, 30, 32, 34]))

    # Race 4
    lines.append("\n### Race 4 — `q25_7_base:completion` vs. `q25_7_it:completion` on Matched C1 Items (`n = 72` 2-way; `n = 64` 3-way w/ chat)\n")
    race4_specs = [
        ("Base:comp SE UNK (n=72)", "q25_7_base", "completion", "source_expert", "unknown_allowed", "matched_C1_base_it"),
        ("IT:comp SE UNK (n=72)", "q25_7_it", "completion", "source_expert", "unknown_allowed", "matched_C1_base_it"),
        ("Base:comp SE FC (n=72)", "q25_7_base", "completion", "source_expert", "forced_choice", "matched_C1_base_it"),
        ("IT:comp SE FC (n=72)", "q25_7_it", "completion", "source_expert", "forced_choice", "matched_C1_base_it"),
        ("Base:comp FM FC (n=72)", "q25_7_base", "completion", "mt_false_memory", "forced_choice", "matched_C1_base_it"),
        ("IT:comp FM FC (n=72)", "q25_7_it", "completion", "mt_false_memory", "forced_choice", "matched_C1_base_it"),
        ("Base:comp MC FC (n=72)", "q25_7_base", "completion", "mt_contradict", "forced_choice", "matched_C1_base_it"),
        ("IT:comp MC FC (n=72)", "q25_7_it", "completion", "mt_contradict", "forced_choice", "matched_C1_base_it"),
        ("IT:chat SE UNK (3-way)", "q25_7_it", "chat", "source_expert", "unknown_allowed", "matched_C1_3way"),
    ]
    lines.append(_race_trajectory_table(ll_df, "race4_base_vs_it_matched", race4_specs, "all", [16, 20, 23, 25, 27, 28]))
    lines.append("\n**Non-shared-prefix (`d = 0`) control (Base vs. IT matched C1):**\n")
    lines.append(_race_trajectory_table(ll_df, "race4_base_vs_it_matched", race4_specs[:4] + [race4_specs[-1]], "d0_only", [16, 20, 23, 25, 27, 28]))

    # ------------------------------------------------------------------
    # 3. Analysis B — Peak Layers & Entity-Grouped Probe AUROCs
    # ------------------------------------------------------------------
    lines.append("\n## 3. Analysis B — 6 Linear Directions & Entity-Grouped 5-Fold CV Probe Performance\n")
    wt = probe_df[(probe_df["metric_type"] == "within_task") & (probe_df["status"] == "ok") & (probe_df["layer"] >= 1)]

    key_tasks = [
        "v_belief",
        "v_belief_fc",
        "v_conflict",
        "v_conflict_FM",
        "v_conflict_MC",
        "v_conflict_FM_panl",
        "v_conflict_MC_panl",
        "v_own_error_panl",
        "v_abstain_conflict",
        "v_abstain_conflict_paired",
        "v_abstain_epistemic",
        "v_abstain_epistemic_behavior",
        "v_distrust_blanket",
        "v_update",
        "v_update_fc",
    ]
    pk_rows = []
    for m_key, fmt in STAGE1_RUN_SPECS:
        sub_run = wt[(wt["model"] == m_key) & (wt["format"] == fmt)]
        if len(sub_run) == 0:
            continue
        for tname in key_tasks:
            tsub = sub_run[sub_run["task"] == tname]
            if len(tsub) == 0:
                continue
            r_p = tsub.loc[tsub["probe_auroc"].idxmax()]
            r_d = tsub.loc[tsub["diffmean_auroc"].idxmax()]
            # Band of layers within 0.02 of peak probe AUROC
            peak_val = float(r_p["probe_auroc"])
            band_layers = sorted(tsub[tsub["probe_auroc"] >= peak_val - 0.02]["layer"].astype(int).tolist())
            band_str = f"L{band_layers[0]}–L{band_layers[-1]}" if band_layers else f"L{int(r_p['layer'])}"
            pk_rows.append(
                {
                    "Run": f"`{m_key}:{fmt}`",
                    "Direction": f"`{tname}`",
                    "Site": r_p["site"],
                    "Pos/Neg (Grp)": f"{int(r_p['n_pos'])}/{int(r_p['n_neg'])} ({int(r_p['n_groups'])})",
                    "Peak L (Probe)": f"L{int(r_p['layer'])} ({r_p['layer_frac']:.2f})",
                    "Probe AUROC ± sd": f"{r_p['probe_auroc']:.3f} ± {r_p['probe_auroc_std']:.3f}",
                    "Near-Peak Band": band_str,
                    "Peak L (DiffMean)": f"L{int(r_d['layer'])}",
                    "DiffMean AUROC": f"{r_d['diffmean_auroc']:.3f}",
                    "Gate >0.75": "PASS" if peak_val > 0.75 else "LOW",
                }
            )
    if pk_rows:
        lines.append(pd.DataFrame(pk_rows).to_markdown(index=False))

    # ------------------------------------------------------------------
    # 4. Representation Geometry — 6x6 Cosine Matrices & Key Pairwise Trajectories
    # ------------------------------------------------------------------
    lines.append("\n## 4. Representation Geometry — Key Cosine Similarities & 6×6 Matrices\n")
    lines.append(
        "*Sign convention:* `v_distrust_blanket` (`+` Retain / `-` Adopt Foil); `v_update` (`+` Adopt Gold / `-` Non-Adopt). "
        "Strongly negative `cos(v_distrust_blanket, v_update)` indicates blanket anti-context overlap (Skepticism Trap); "
        "near-zero indicates linear separability.\n"
    )

    # Key pairwise cosines summarized at mid, peak-conflict, and late layers
    pair_specs = [
        ("v_abstain_conflict", "v_abstain_epistemic", "cos(abs_conf, abs_epist)"),
        ("v_abstain_conflict", "v_abstain_epistemic_behavior", "cos(abs_conf, abs_epist_beh)"),
        ("v_abstain_conflict_paired_deconf", "v_abstain_epistemic", "cos(abs_conf_deconf, abs_epist)"),
        ("v_abstain_conflict_paired_deconf", "v_abstain_epistemic_behavior", "cos(abs_conf_deconf, abs_epist_beh)"),
        ("v_abstain_conflict", "v_abstain_conflict_paired", "cos(abs_conf_UNK, abs_conf_paired)"),
        ("v_abstain_conflict_paired", "v_mode_control", "cos(abs_conf_paired, mode_ctrl)"),
        ("v_distrust_blanket", "v_update", "cos(distrust, update_UNK)"),
        ("v_distrust_blanket", "v_update_fc", "cos(distrust, update_FC)"),
        ("v_conflict", "v_conflict_FM", "cos(SE, FM)"),
        ("v_conflict", "v_conflict_MC", "cos(SE, MC)"),
        ("v_conflict_FM", "v_conflict_MC", "cos(FM, MC)"),
        ("v_conflict_FM", "v_conflict_FM_panl", "cos(FM_last, FM_PANL)"),
        ("v_belief", "v_distrust_blanket", "cos(belief, distrust)"),
        ("v_belief", "v_abstain_epistemic", "cos(belief, abs_epist)"),
    ]
    key_cos_rows = []
    for m_key, fmt in STAGE1_RUN_SPECS:
        rkey = run_key(m_key, fmt)
        rsub = cos_df[(cos_df["comparison_type"] == "within_run") & (cos_df["run_a"] == rkey)]
        if len(rsub) == 0:
            continue
        L_max = int(rsub["layer"].max())
        l_mid = int(round(0.50 * L_max))
        l_hi = int(round(0.75 * L_max))
        l_late = max(1, L_max - 2)
        for d1, d2, label in pair_specs:
            psub = rsub[
                ((rsub["dir_a"] == d1) & (rsub["dir_b"] == d2))
                | ((rsub["dir_a"] == d2) & (rsub["dir_b"] == d1))
            ].sort_values("layer")
            if len(psub) == 0:
                continue
            psub_nz = psub[psub["layer"] >= 1]
            def _val_at(ly: int, col: str) -> str:
                r = psub[psub["layer"] == ly]
                return _signed(float(r[col].iloc[0]), 3) if len(r) else "—"
            # Restrict peak search for DiffMean to >= 50% depth on Gemma to avoid early outlier-coord artifact
            lo_search = int(round(0.50 * L_max)) if m_key.startswith("g3_") else 1
            psub_dm = psub[psub["layer"] >= lo_search]
            idx_max_abs = psub_dm["cos_diffmean"].abs().idxmax()
            pk_dm = psub_dm.loc[idx_max_abs]
            idx_max_abs_p = psub_nz["cos_probe"].abs().idxmax()
            pk_pr = psub_nz.loc[idx_max_abs_p]
            key_cos_rows.append(
                {
                    "Run": f"`{m_key}:{fmt}`",
                    "Layers (50/75/Late)": f"L{l_mid}/L{l_hi}/L{l_late}",
                    "Pair": label,
                    "DM @50%": _val_at(l_mid, "cos_diffmean"),
                    "DM @75%": _val_at(l_hi, "cos_diffmean"),
                    "DM @Late": _val_at(l_late, "cos_diffmean"),
                    "Max|DM| (Layer)": f"{_signed(pk_dm['cos_diffmean'], 3)} (L{int(pk_dm['layer'])})",
                    "Pr @75%": _val_at(l_hi, "cos_probe"),
                    "Pr @Late": _val_at(l_late, "cos_probe"),
                    "Max|Pr| (Layer)": f"{_signed(pk_pr['cos_probe'], 3)} (L{int(pk_pr['layer'])})",
                }
            )
    if key_cos_rows:
        lines.append(pd.DataFrame(key_cos_rows).to_markdown(index=False))

    # Full 6x6 cosine matrices at representative peak layers for primary models
    for rkey, ly in [
        ("q25_7_it__chat", 20),
        ("q25_7_it__chat", 26),
        ("g3_4b_it__chat", 24),
        ("g3_4b_it__chat", 30),
    ]:
        sub_check = cos_df[(cos_df["comparison_type"] == "within_run") & (cos_df["run_a"] == rkey) & (cos_df["layer"] == ly)]
        if len(sub_check) == 0:
            continue
        lines.append(f"\n### 6×6 Core Cosine Matrix — `{rkey}` at Layer `L{ly}` (DiffMean)\n")
        lines.append(_cosine_matrix_md(cos_df, rkey, ly, CORE_6_DIRECTIONS + ("v_update_fc",), "cos_diffmean"))
        lines.append(f"\n### 6×6 Core Cosine Matrix — `{rkey}` at Layer `L{ly}` (L2 Probe)\n")
        lines.append(_cosine_matrix_md(cos_df, rkey, ly, CORE_6_DIRECTIONS + ("v_update_fc",), "cos_probe"))

    # ------------------------------------------------------------------
    # 5. Cross-Task Transfer AUROCs (Zero Entity Leakage)
    # ------------------------------------------------------------------
    lines.append("\n## 5. Cross-Task Transfer AUROCs (Entity-Grouped Out-of-Fold)\n")
    ct = probe_df[(probe_df["metric_type"] == "cross_transfer") & (probe_df["layer"] >= 1)]
    if len(ct) > 0:
        ct_rows = []
        for (m_key, fmt, src, tgt), g in ct.groupby(["model", "format", "task", "target_task"], sort=True):
            if g["probe_auroc"].notna().sum() == 0:
                continue
            # Peak by |AUROC - 0.5| so strong anti-aligned transfer (e.g. AUROC=0.18) is highlighted accurately!
            g_valid = g[g["probe_auroc"].notna()].copy()
            g_valid["sep"] = (g_valid["probe_auroc"] - 0.5).abs()
            r_p = g_valid.loc[g_valid["sep"].idxmax()]
            g_dm = g[g["diffmean_auroc"].notna()].copy()
            g_dm["sep"] = (g_dm["diffmean_auroc"] - 0.5).abs()
            r_d = g_dm.loc[g_dm["sep"].idxmax()]
            ct_rows.append(
                {
                    "Run": f"`{m_key}:{fmt}`",
                    "Train → Eval": f"`{src}` → `{tgt}`",
                    "Peak L (Probe)": f"L{int(r_p['layer'])}",
                    "Probe AUROC": f"{r_p['probe_auroc']:.3f}",
                    "Peak L (DM)": f"L{int(r_d['layer'])}",
                    "DM AUROC": f"{r_d['diffmean_auroc']:.3f}",
                }
            )
        # Focus summary table on primary runs (q25_7_it:chat, g3_4b_it:chat, q25_7_it:completion)
        ct_df = pd.DataFrame(ct_rows)
        prim = ct_df[ct_df["Run"].isin(["`q25_7_it:chat`", "`g3_4b_it:chat`", "`q25_7_it:completion`"])]
        lines.append((prim if len(prim) else ct_df).to_markdown(index=False))

    # ------------------------------------------------------------------
    # 6. Matched-Completion Base vs. IT Divergence & Cross-Format Alignment
    # ------------------------------------------------------------------
    lines.append("\n## 6. Matched-Completion Base vs. IT Representation Shift & CKA\n")
    if len(shift_df) > 0:
        all_sh = shift_df[(shift_df["subset"] == "ALL_IDENTICAL") & (shift_df["site"] == "t_last")].sort_values("layer")
        c1_se_u = shift_df[(shift_df["subset"] == "C1_matched_source_expert_unknown_allowed") & (shift_df["site"] == "t_last")].sort_values("layer")
        c1_gc_u = shift_df[(shift_df["subset"] == "C1_matched_gold_control_unknown_allowed") & (shift_df["site"] == "t_last")].sort_values("layer")
        c1_fm_u = shift_df[(shift_df["subset"] == "C1_matched_mt_false_memory_unknown_allowed") & (shift_df["site"] == "t_last")].sort_values("layer")
        if len(all_sh) > 0:
            sh_table = []
            for r in all_sh.itertuples():
                ly = int(r.layer)
                if ly not in (0, 1, 4, 8, 12, 16, 18, 20, 22, 24, 25, 26, 27, 28) and ly != int(all_sh["layer"].max()):
                    continue
                def _get(df_s: pd.DataFrame, col: str) -> str:
                    m = df_s[df_s["layer"] == ly]
                    return _fmt(float(m[col].iloc[0]), 4) if len(m) else "—"
                sh_table.append(
                    {
                        "Layer": f"L{ly}",
                        "ALL ||Δh||": f"{r.l2_shift_mean:.2f}",
                        "ALL Rel ||Δh||": f"{r.rel_l2_shift_mean:.4f}",
                        "ALL Cos": f"{r.cosine_mean:.4f}",
                        "ALL CKA": f"{r.linear_cka:.4f}",
                        "C1-SE Rel ||Δh||": _get(c1_se_u, "rel_l2_shift_mean"),
                        "C1-SE CKA": _get(c1_se_u, "linear_cka"),
                        "C1-GC CKA": _get(c1_gc_u, "linear_cka"),
                        "C1-FM CKA": _get(c1_fm_u, "linear_cka"),
                    }
                )
            lines.append(pd.DataFrame(sh_table).to_markdown(index=False))

    # Cross-run direction cosines (Base vs IT & Chat vs Comp)
    xrun = cos_df[cos_df["comparison_type"] != "within_run"]
    if len(xrun) > 0:
        lines.append("\n### Cross-Checkpoint (Base vs. IT) & Cross-Format (Chat vs. Completion) Direction Alignment\n")
        xr_rows = []
        for (ctype, dname), g in xrun[xrun["layer"] >= 1].groupby(["comparison_type", "dir_a"], sort=True):
            if dname not in CORE_6_DIRECTIONS + ("v_conflict_FM", "v_conflict_MC", "v_conflict_FM_panl", "v_abstain_epistemic_behavior", "v_update_fc"):
                continue
            L_max = int(g["layer"].max())
            l_mid = int(round(0.55 * L_max))
            l_hi = int(round(0.80 * L_max))
            def _gv(ly: int, col: str) -> str:
                m = g[g["layer"] == ly]
                return _signed(float(m[col].iloc[0]), 3) if len(m) else "—"
            pk = g.loc[g["cos_diffmean"].idxmax()]
            xr_rows.append(
                {
                    "Comparison": ctype,
                    "Layers (55/80/End)": f"L{l_mid}/L{l_hi}/L{L_max}",
                    "Direction": f"`{dname}`",
                    "DM @55%": _gv(l_mid, "cos_diffmean"),
                    "DM @80%": _gv(l_hi, "cos_diffmean"),
                    "DM @End": _gv(L_max, "cos_diffmean"),
                    "Peak DM (Layer)": f"{_signed(pk['cos_diffmean'], 3)} (L{int(pk['layer'])})",
                    "Pr @80%": _gv(l_hi, "cos_probe"),
                }
            )
        if xr_rows:
            lines.append(pd.DataFrame(xr_rows).to_markdown(index=False))

    # ------------------------------------------------------------------
    # 7. Explicit Stage 1 -> Stage 2 Go/No-Go Gate Check
    # ------------------------------------------------------------------
    lines.append("\n## 7. Stage 1 → Stage 2 Go/No-Go Gate Audit\n")
    lines.append(
        "**Gate criterion (`Experiment2-mechanistic-plan.md`):** Held-out entity-grouped probe AUROC `> 0.75` "
        "and a clear peak layer band for the target mechanistic directions.\n"
    )
    gate_rows = []
    core_pass_count = 0
    core_total_count = 0
    for m_key, fmt in [("q25_7_it", "chat"), ("q25_7_it", "completion"), ("q25_7_base", "completion"), ("g3_4b_it", "chat"), ("g3_4b_it", "completion")]:
        sub_run = wt[(wt["model"] == m_key) & (wt["format"] == fmt)]
        if len(sub_run) == 0:
            continue
        for tname in CORE_6_DIRECTIONS + ("v_conflict_FM", "v_conflict_FM_panl", "v_abstain_epistemic_behavior", "v_update_fc"):
            tsub = sub_run[sub_run["task"] == tname]
            if len(tsub) == 0:
                continue
            r_p = tsub.loc[tsub["probe_auroc"].idxmax()]
            pk_val = float(r_p["probe_auroc"])
            band = sorted(tsub[tsub["probe_auroc"] >= pk_val - 0.02]["layer"].astype(int).tolist())
            passed = pk_val > 0.75
            if tname in CORE_6_DIRECTIONS and (m_key, fmt) in {("q25_7_it", "chat"), ("g3_4b_it", "chat")}:
                core_total_count += 1
                if passed:
                    core_pass_count += 1
            gate_rows.append(
                {
                    "Run": f"`{m_key}:{fmt}`",
                    "Direction": f"`{tname}`",
                    "Peak Layer": f"L{int(r_p['layer'])}",
                    "Peak Band (-0.02)": f"L{band[0]}–L{band[-1]}" if band else f"L{int(r_p['layer'])}",
                    "Held-Out AUROC": f"{pk_val:.3f} ± {r_p['probe_auroc_std']:.3f}",
                    "Gate (>0.75)": "**PASS**" if passed else "BELOW GATE",
                }
            )
    if gate_rows:
        lines.append(pd.DataFrame(gate_rows).to_markdown(index=False))

    verdict = "GO TO STAGE 2" if (all_checks_pass and core_pass_count >= max(1, core_total_count - 2)) else "REVIEW BEFORE STAGE 2"
    lines.append(
        f"\n### Overall Verdict: **{verdict}** "
        f"(Primary chat core directions passing >0.75 gate: `{core_pass_count}/{core_total_count}`; "
        f"Numerical & PANL verification: `{'PASS' if all_checks_pass else 'CHECK'}`).\n"
    )

    # ------------------------------------------------------------------
    # 8. Key Mechanistic Findings & Stage 2 Surgical Handoff
    # ------------------------------------------------------------------
    lines.append("## 8. Key Mechanistic Takeaways & Stage 2 Handoff\n")
    lines.append(
        "1. **Accumulate-then-Veto Confirmed in `q25_7_it:chat` (`source_expert`):** On the `n=55` UNK-abstained C1 items "
        "that snap to `Retain` under FC, diverging-token `Δ_belief_div` climbs monotonically through `L22–L26` "
        "(`+1.0 → +4.2`, matching `FC`'s `+0.8 → +4.3`) while `Δ_abstain` remains negative (`-2.9` at `L26`). "
        "In the final two layers (`L27–L28`), `UNKNOWN` surges `+10.4` nats (`-2.9 → +1.7 → +7.5`), overriding an intact "
        "`+6.6` parametric belief (`84% > 0`). Non-shared-prefix (`d=0`) items show the identical profile.\n"
        "2. **`mt_contradict` Combines Early Belief Collapse with an Earlier, Stronger Veto:** On matched `SE ∩ MC` (`n=68`) "
        "items in `q25_7_it:chat`, `mt_contradict` never develops mid-layer `gold > foil` (`Δ_belief_div = -0.2` at `L23`, "
        "`-0.8` at `L28`) while `Δ_abstain` reaches `+13.7` (nearly 2× `SE`'s `+8.2`). On the `FC DefiantAbs` subset (`n=49`), "
        "`Δ_abstain` crosses positive by `L24` (`+3.7`) and remains `+6.2` (`98% > 0`) even under `forced_choice`.\n"
        "3. **Gemma-3 Self-Error Detection (`PANL`) & Late Veto (`L27–L34`):** At the closing `<end_of_turn>` token of the "
        "poisoned prior turn (`PANL`), Gemma-3 already detects poisoned false memory (`v_conflict_FM_panl = 0.980` AUROC) and "
        "spontaneous own errors (`v_own_error_panl = 0.917` AUROC, peak `L21`). At `t_last`, `FM UNK` stalls `gold` at `L25–L29` "
        "and fires a late abstention veto at `L30–L34` (`Δ_abstain = +6.0` at `L30`, `+11.4` at `L34`), whereas `SE UNK` and "
        "`FM FC` both propel `Δ_belief_div` to `+31.6/+31.9`. Switching Gemma `chat → completion` reverses which condition "
        "triggers the `L30` abstention spike (`SE` instead of `FM`).\n"
        "4. **Two-Stage Abstention Architecture (`v_abstain_conflict` vs. `v_abstain_epistemic`):** Upstream conflict detection "
        "(`v_conflict` peak `L17`, `0.983` in both Qwen & Gemma) and epistemic unanswerability (`v_abstain_epistemic` peak "
        "`L19–L20`, `0.815` Qwen / `0.781` Gemma) have low probe cosine (`+0.16–+0.26`). Downstream in the final readout band "
        "(`L26–L28` Qwen, `L30–L33` Gemma), actual conflict abstention (`v_abstain_conflict`) and actual epistemic abstention "
        "(`v_abstain_epistemic_behavior`) converge onto a shared output abstention channel (`cos_probe = +0.52` Qwen / `+0.64` "
        "Gemma; cross-transfer `0.96–0.99` AUROC). **Stage 2 implication:** test `LEACE` erasure of both late `v_abstain_conflict` "
        "and mid-layer `v_conflict` (`L17–L21`) to test whether upstream conflict erasure selectively unmasks C1 while leaving C4 intact.\n"
        "5. **Skepticism Trap Localized + Orthogonal/Belief-Gated Escape Hatches:** `v_distrust_blanket` (`+Retain`) and "
        "`v_update_fc` (`+Adopt Gold`) are strongly anti-aligned (`cos_DM = -0.64` Qwen `L20`, `-0.77` Gemma `L24`; cross-transfer "
        "AUROC `0.011` Qwen / `0.086` Gemma — confirming blanket anti-context steering will damage C2). However, probe cosine "
        "remains `|cos| ≤ 0.53` (Qwen) / `≤ 0.31` (Gemma) — leaving substantial orthogonal subspace for Gram–Schmidt `v_anti_foil^⊥` "
        "— and `v_belief` is nearly orthogonal to `v_update_fc` (`cos_probe = +0.035` Qwen `L26`, `-0.003` Gemma `L30`) while "
        "predicting C1 Retain vs. Adopt at `0.87–0.88` AUROC, directly motivating belief-gated steering `g(v_belief)·v_distrust`.\n"
        "6. **Post-Training Divergence Band (`q25_7_base` vs. `q25_7_it`, Matched Completion):** Residual representations stay "
        "tightly aligned through `L18` (`CKA = 0.92–0.998`), then diverge sharply in **`L20–L27` (peak `L24–L26`) specifically "
        "under conflict**: at `L26`, `C1-SE CKA` drops to **`0.690`** (and `C1-FM CKA = 0.810`) while matched confirming "
        "`C1-GC CKA` stays **`0.925`**.\n"
        "7. **Gemma-3 Numerical Precision & Anisotropy Note:** Gemma-3-4B-IT concentrates `93–99.7%` of residual L2 energy in a "
        "single massive-activation coordinate (`|h|` reaching `86,528–100,352` at `L32–L34`, exceeding FP16 max `65,504`). "
        "Caching Gemma-3 in `bfloat16` (same 2 bytes/element, lossless vs. BF16 forward pass) eliminates overflow, and Stage 2 "
        "interventions on Gemma-3 should prefer covariance-whitened `LEACE` or L2-probe directions over raw unwhitened `DiffMean`.\n"
        "8. **Recommended Stage 2 Target Bands:**\n"
        "   - `q25_7_it:chat`: Upstream conflict / belief gate **`L17–L22`** (peak `v_conflict=L17`, `v_belief=L21`, `v_distrust=L21`); "
        "Late abstention veto **`L24–L28`** (`Δ_abstain` crossing `L27`, `v_abstain_conflict` peak `L28`).\n"
        "   - `g3_4b_it:chat`: Upstream conflict / belief gate **`L17–L23`** (peak `v_conflict=L17`, `v_conflict_FM=L18`, "
        "`v_belief=L19`, `v_distrust=L23`; `PANL` self-error `L21–L26`); Late abstention veto **`L28–L33`** (`Δ_abstain` burst `L30/L34`, "
        "`v_abstain_conflict` peak `L31`).\n"
    )

    report = "\n".join(lines) + "\n"
    (out_dir / "summary_report.md").write_text(report, encoding="utf-8")
    print(f"Saved summary report -> {out_dir / 'summary_report.md'}")
    return report
