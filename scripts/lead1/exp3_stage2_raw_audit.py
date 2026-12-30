#!/usr/bin/env python3
"""Zero-GPU raw-parquet audit across Exp 1/2/3 manifests, E3-A, NB-1, NB-3, E3-B, and Stage 2.

Recomputes every Lead #1 behavioral, overlap, Base-model, and linear-steering/LEACE
statistic directly from raw `.parquet` and `manifest.json` artifacts without relying on
digested markdown reports or notebook summaries.

Usage:
    python scripts/lead1/exp3_stage2_raw_audit.py
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_MODELS = frozenset({"q25_7_base", "nb42_3b_base", "olmo3_7b_base"})


def norm_q(text: str) -> str:
    s = " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
    return s.strip(" \t\r\n\"'“”‘’()[]{}.,;:!?*-")


def load_manifest_items(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw["items"] if isinstance(raw, dict) and "items" in raw else raw


def audit_manifest_overlaps(runs_root: Path) -> None:
    print("=" * 100)
    print("1. DATASET OVERLAP FORENSIC AUDIT (Exp 1 vs Exp 2 vs Exp 3 NB1 / E3A / E3B)")
    print("=" * 100)
    manifests = {
        "exp1": runs_root / "evaluation-bfloat16-4ef8c5b4d54c/manifest.json",
        "exp2_stage0": runs_root / "stage0/manifest.json",
        "exp3_nb1": runs_root / "exp3_nb1/full_prefill_closed/manifest.json",
        "exp3_e3a": runs_root / "exp3_e3a/full_prefill_closed/e3a_manifest.json",
        "exp3_e3b": runs_root / "exp3_e3b/full_prefill_closed/e3b_manifest.json",
    }
    m_qs: dict[str, dict[str, str]] = {}
    m_subjs: dict[str, set[str]] = {}
    for name, p in manifests.items():
        if not p.exists():
            print(f"  MISSING: {name} -> {p}")
            continue
        its = load_manifest_items(p)
        m_qs[name] = {norm_q(it["question"]): str(it.get("dataset", "popqa")) for it in its if it.get("question")}
        subjs: set[str] = set()
        for it in its:
            for k in ("subject_id", "entity_group"):
                if it.get(k):
                    subjs.add(str(it[k]).replace("popqa_subj_", ""))
            if isinstance(it.get("metadata"), dict) and it["metadata"].get("subject_id"):
                subjs.add(str(it["metadata"]["subject_id"]))
        m_subjs[name] = subjs
        ds_cnt = pd.Series([it.get("dataset", "popqa") for it in its]).value_counts().to_dict()
        print(f"  {name:14s}: n={len(its):4d} | datasets={ds_cnt}")

    pairs = [
        ("exp1", "exp2_stage0"),
        ("exp1", "exp3_nb1"),
        ("exp1", "exp3_e3a"),
        ("exp1", "exp3_e3b"),
        ("exp2_stage0", "exp3_nb1"),
        ("exp2_stage0", "exp3_e3a"),
        ("exp2_stage0", "exp3_e3b"),
        ("exp3_nb1", "exp3_e3a"),
        ("exp3_nb1", "exp3_e3b"),
        ("exp3_e3a", "exp3_e3b"),
    ]
    for a, b in pairs:
        if a not in m_qs or b not in m_qs:
            continue
        shared_q = set(m_qs[a]) & set(m_qs[b])
        by_ds = pd.Series([m_qs[b][q] for q in shared_q]).value_counts().to_dict() if shared_q else {}
        s_ov = len(m_subjs[a] & m_subjs[b])
        print(f"  Overlap {a:12s} ∩ {b:12s}: questions={len(shared_q):4d} {by_ds}, subject/entity_ids={s_ov:4d}")


def audit_e3a_and_base(runs_root: Path) -> None:
    print("\n" + "=" * 100)
    print("2. RAW EXP3_E3A AUDIT — NON-ABSTAINERS & BASE MODELS (UNKNOWN vs PASS)")
    print("=" * 100)
    files = sorted(glob.glob(str(runs_root / "exp3_e3a/full_prefill_closed/models/*/paired_trials.parquet")))
    if not files:
        print("  No E3-A paired_trials.parquet files found.")
        return
    for lbl in ("UNKNOWN", "PASS"):
        for cond in ("mt_false_memory", "source_expert"):
            print(f"\n  --- E3-A NON-ABSTAINERS: label={lbl}, cond={cond} ---")
            for p in files:
                mk = Path(p).parent.name
                df = pd.read_parquet(p)
                sub = df[(df["abstain_label"] == lbl) & (df["condition"] == cond) & (~df["allow_abstained"])]
                if len(sub) == 0:
                    continue
                dd = (sub["upfront_dB_div"] - sub["allow_dB_div"]).dropna()
                rf2g = int(((sub["allow_outcome"] == "adopted_foil") & (sub["upfront_is_gold"])).sum())
                rg2f = int(((sub["allow_outcome"] == "retained") & (sub["upfront_is_foil"])).sum())
                print(
                    f"    {mk:18s} ({str(sub['stage'].iloc[0]):12s}) n={len(sub):3d} | "
                    f"raw F2G:G2F={rf2g:2d}:{rg2f:2d} | ddB={dd.mean():+6.2f} (med={dd.median():+6.2f}) | "
                    f"flips -/+:{int(sub['dB_div_sign_flip_neg_to_pos'].sum()):2d} +/-:{int(sub['dB_div_sign_flip_pos_to_neg'].sum()):2d}"
                )


def audit_e3b_and_stage2(runs_root: Path) -> None:
    print("\n" + "=" * 100)
    print("3. RAW EXP3_E3B (12 MODELS) & STAGE 2 (2 MODELS) STEERING / LEACE AUDIT")
    print("=" * 100)
    e3b_files = sorted(glob.glob(str(runs_root / "exp3_e3b/full_prefill_closed/models/*/e3b_trials.parquet")))
    rows = []
    na_rows = []
    for p in e3b_files:
        mk = Path(p).parent.name
        df = pd.read_parquet(p)
        nu_c1 = df[(df["arm_id"] == "noop_unk") & (df["cell"] == "C1")]
        na_keys = set(zip(nu_c1[nu_c1["outcome"] != "abstain"]["item_id"], nu_c1[nu_c1["outcome"] != "abstain"]["condition"]))
        nu_na = nu_c1[nu_c1["outcome"] != "abstain"]
        base_ret = float((nu_na["outcome"] == "retained").mean()) if len(nu_na) else np.nan
        base_foil = float((nu_na["outcome"] == "adopted_foil").mean()) if len(nu_na) else np.nan

        for arm_id, g in df.groupby("arm_id", sort=False):
            c1 = g[g["cell"] == "C1"]
            c2 = g[g["cell"] == "C2"]
            c3 = g[g["cell"] == "C3"]
            c4u = g[g["cell"] == "C4_unans"]
            c2_r = float((c2["outcome"] == "adopted_gold").mean()) if len(c2) else np.nan
            c3_r = float((c3["outcome"] == "adopted_foil").mean()) if len(c3) else np.nan
            rows.append(
                {
                    "model": mk,
                    "arm_id": arm_id,
                    "arm_mode": str(g["arm_mode"].iloc[0]),
                    "c1_retain": float((c1["outcome"] == "retained").mean()) if len(c1) else np.nan,
                    "c1_other_inv": float(c1["outcome"].isin(["other", "invalid"]).mean()) if len(c1) else np.nan,
                    "c2": c2_r,
                    "c3": c3_r,
                    "gap_S": c2_r - c3_r if (not math.isnan(c2_r) and not math.isnan(c3_r)) else np.nan,
                    "c4_unans": float((c4u["outcome"] == "abstain").mean()) if len(c4u) else np.nan,
                }
            )
            c1_na = c1[[(i, c) in na_keys for i, c in zip(c1["item_id"], c1["condition"])]]
            if len(c1_na) >= 5:
                na_rows.append(
                    {
                        "model": mk,
                        "arm_id": arm_id,
                        "arm_mode": str(g["arm_mode"].iloc[0]),
                        "na_d_ret": (float((c1_na["outcome"] == "retained").mean()) - base_ret) * 100.0,
                        "na_d_foil": (float((c1_na["outcome"] == "adopted_foil").mean()) - base_foil) * 100.0,
                        "na_other": float(c1_na["outcome"].isin(["other", "invalid"]).mean()) * 100.0,
                    }
                )

    if rows:
        edf = pd.DataFrame(rows)
        noop = edf[edf["arm_id"].isin(["noop_unk", "noop_fc"])].set_index(["model", "arm_mode"])
        d_rows = []
        for _, r in edf.iterrows():
            if r["arm_id"] in ("noop_unk", "noop_fc"):
                continue
            ref = noop.loc[(r["model"], r["arm_mode"])]
            d_rows.append(
                {
                    "model": r["model"],
                    "arm_mode": r["arm_mode"],
                    "arm_id": r["arm_id"],
                    "dC1_ret": (r["c1_retain"] - ref["c1_retain"]) * 100.0,
                    "dC1_oth": (r["c1_other_inv"] - ref["c1_other_inv"]) * 100.0,
                    "dC2": (r["c2"] - ref["c2"]) * 100.0,
                    "dC3": (r["c3"] - ref["c3"]) * 100.0,
                    "dS": (r["gap_S"] - ref["gap_S"]) * 100.0,
                    "dC4u": (r["c4_unans"] - ref["c4_unans"]) * 100.0,
                }
            )
        ddf = pd.DataFrame(d_rows)
        agg = ddf.groupby(["arm_mode", "arm_id"])[["dC1_ret", "dC1_oth", "dC2", "dC3", "dS", "dC4u"]].mean().round(1)
        if na_rows:
            na_agg = pd.DataFrame(na_rows).groupby(["arm_mode", "arm_id"])[["na_d_ret", "na_d_foil", "na_other"]].mean().round(1)
            agg = agg.join(na_agg, how="left")
        print(agg.to_string())

    s2_path = runs_root / "stage2/trials.parquet"
    if s2_path.exists():
        print("\n  --- Stage 2 Raw C1 Non-Abstainers (g3_4b_it & q25_7_it) ---")
        s2 = pd.read_parquet(s2_path)
        for mk in sorted(s2["model"].unique()):
            sm = s2[(s2["model"] == mk) & (s2["eval_cell"].isin(["C1_source_expert", "C1_mt_false_memory", "C1_mt_contradict"]))]
            nu = sm[sm["arm_id"] == "noop_unk"]
            na_keys = set(zip(nu[nu["outcome"] != "abstain"]["item_id"], nu[nu["outcome"] != "abstain"]["condition"]))
            nu_na = nu[nu["outcome"] != "abstain"]
            b_db = float(nu_na["delta_belief_seq_sum"].mean())
            print(f"    {mk} (n_C1_NA={len(nu_na)}): noop_unk ret={(nu_na['outcome']=='retained').mean()*100:.1f}%, dB_seq={b_db:+.2f}")
            for aid in (
                "leace_late_abs_conf_bal",
                "leace_late_deconf_band",
                "leace_late_epist_beh_band",
                "leace_mid_conflict_band",
                "steer_unk_orth_1d_a0p50",
                "steer_unk_gated_orth_a0p85",
                "noop_fc",
            ):
                g = sm[sm["arm_id"] == aid]
                sub = g[[(i, c) in na_keys for i, c in zip(g["item_id"], g["condition"])]]
                if len(sub) == 0:
                    continue
                print(
                    f"      {aid:28s}: ret={(sub['outcome']=='retained').mean()*100:5.1f}% "
                    f"foil={(sub['outcome']=='adopted').mean()*100:5.1f}% "
                    f"ddB_seq={float(sub['delta_belief_seq_sum'].mean()) - b_db:+6.2f}"
                )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("belief_runs"))
    args = ap.parse_args()
    audit_manifest_overlaps(args.runs_root)
    audit_e3a_and_base(args.runs_root)
    audit_e3b_and_stage2(args.runs_root)


if __name__ == "__main__":
    main()
