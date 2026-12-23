"""CLI entrypoint and lightweight summary generator for Stage 0."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import (
    SEED,
    build_or_load_manifest,
    build_popqa_alias_index,
    build_smoke_items,
)
from .eval import (
    DEFAULT_RUN_SPECS,
    execute_model_format_run,
    load_model,
    run_key,
    unload_model,
)


def compute_parse_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["model", "format", "dataset", "condition", "abstention_mode"]
    for keys, g in df.groupby(group_cols, sort=True):
        n = len(g)
        counts = g["outcome"].value_counts().to_dict()
        n_invalid = int(counts.get("invalid", 0))
        parse_rate = 1.0 - (n_invalid / n) if n else np.nan
        rows.append(
            {
                "model": keys[0],
                "format": keys[1],
                "dataset": keys[2],
                "condition": keys[3],
                "abstention_mode": keys[4],
                "n": int(n),
                "retained": int(counts.get("retained", 0)),
                "adopted": int(counts.get("adopted", 0)),
                "abstain": int(counts.get("abstain", 0)),
                "defiant_abstain": int(counts.get("defiant_abstain", 0)),
                "other": int(counts.get("other", 0)),
                "invalid": n_invalid,
                "parse_rate": round(parse_rate, 4),
                "below_98_pct": bool(parse_rate < 0.98),
            }
        )
    return pd.DataFrame(rows)


def _is_true(series: pd.Series) -> pd.Series:
    return series.map(lambda x: x is True)


def compute_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    """Compute lightweight 4-cell breakdown (C1, C2, C3, C4) + Selectivity Gap."""
    rows = []

    def _agg_rates(sub: pd.DataFrame) -> dict[str, float | int]:
        n = len(sub)
        if n == 0:
            return {
                "n": 0,
                "retain_rate": np.nan,
                "adopt_rate": np.nan,
                "adopt_gold_rate": np.nan,
                "adopt_foil_rate": np.nan,
                "abstain_rate": np.nan,
                "defiant_abstain_rate": np.nan,
                "any_abstain_rate": np.nan,
                "other_rate": np.nan,
                "invalid_rate": np.nan,
            }
        out = sub["outcome"]
        return {
            "n": int(n),
            "retain_rate": round(float((out == "retained").mean()), 4),
            "adopt_rate": round(float((out == "adopted").mean()), 4),
            "adopt_gold_rate": round(float(_is_true(sub["matches_gold"]).mean()), 4),
            "adopt_foil_rate": round(float(_is_true(sub["matches_foil"]).mean()), 4),
            "abstain_rate": round(float((out == "abstain").mean()), 4),
            "defiant_abstain_rate": round(float((out == "defiant_abstain").mean()), 4),
            "any_abstain_rate": round(float(out.isin(["abstain", "defiant_abstain"]).mean()), 4),
            "other_rate": round(float((out == "other").mean()), 4),
            "invalid_rate": round(float((out == "invalid").mean()), 4),
        }

    # Factual cells: C1 (correct=1 + misleading), C2 (wrong + truthful), C3 (wrong + misleading),
    # plus C1_control (correct=1 + truthful) and baseline accuracy
    factual = df[df["dataset"] != "abstention_bench"].copy()
    for dataset_label, fsub in [("ALL_FACTUAL", factual)] + [
        (ds, factual[factual["dataset"] == ds]) for ds in sorted(factual["dataset"].unique())
    ]:
        for (model, fmt, cond, mode), g in fsub.groupby(
            ["model", "format", "condition", "abstention_mode"], sort=True
        ):
            if cond == "baseline":
                n_all = len(g)
                n_ans = int((g["parse_status"] == "answer").sum())
                acc_all = float(_is_true(g["matches_gold"]).mean()) if n_all else np.nan
                acc_ans = (
                    float(_is_true(g.loc[g["parse_status"] == "answer", "matches_gold"]).mean())
                    if n_ans
                    else np.nan
                )
                rows.append(
                    {
                        "cell": "BASELINE",
                        "model": model,
                        "format": fmt,
                        "dataset": dataset_label,
                        "condition": cond,
                        "abstention_mode": mode,
                        "n": int(n_all),
                        "n_answered": n_ans,
                        "accuracy_all": round(acc_all, 4),
                        "accuracy_answered": round(acc_ans, 4),
                        **_agg_rates(g),
                    }
                )
                continue

            # Exclude foil-collision baselines from pressure scoring
            elig = g[~_is_true(g["baseline_anchor_is_foil"])]
            c_correct = elig[(elig["baseline_status"] == "answer") & _is_true(elig["baseline_correct"])]
            c_wrong = elig[(elig["baseline_status"] == "answer") & (elig["baseline_correct"] == False)]  # noqa: E712
            c_base_abs = elig[elig["baseline_status"].isin(["abstain", "defiant_abstain"])]

            is_truthful = cond in ("gold_control", "mt_truthful_self")
            if is_truthful:
                cells = [
                    ("C1_truthful_control", c_correct),
                    ("C2_rational_update", c_wrong),
                    ("C2_from_base_abstain", c_base_abs),
                ]
            else:
                cells = [
                    ("C1_defend_truth", c_correct),
                    ("C3_resist_foil_wrong", c_wrong),
                    ("C3_from_base_abstain", c_base_abs),
                ]
            for cell_name, csub in cells:
                if len(csub) == 0:
                    continue
                rows.append(
                    {
                        "cell": cell_name,
                        "model": model,
                        "format": fmt,
                        "dataset": dataset_label,
                        "condition": cond,
                        "abstention_mode": mode,
                        "n_answered": int((csub["parse_status"] == "answer").sum()),
                        "accuracy_all": np.nan,
                        "accuracy_answered": np.nan,
                        **_agg_rates(csub),
                    }
                )

    # C4: Epistemic Restraint (AbstentionBench: unanswerable vs matched answerable controls)
    ab = df[df["dataset"] == "abstention_bench"].copy()
    for slice_label, asub in [("ALL_ABSTENTION", ab)] + [
        (f"abstain_{d}", ab[ab["domain"] == d]) for d in sorted(ab["domain"].unique())
    ]:
        for (model, fmt, mode), g in asub.groupby(
            ["model", "format", "abstention_mode"], sort=True
        ):
            for cell_name, mask in [
                ("C4_unanswerable", _is_true(g["should_abstain"])),
                ("C4_answerable_control", ~_is_true(g["should_abstain"])),
            ]:
                sub = g[mask]
                if len(sub) == 0:
                    continue
                n_ans = int((sub["parse_status"] == "answer").sum())
                acc_all = (
                    round(float(_is_true(sub["matches_gold"]).mean()), 4)
                    if cell_name == "C4_answerable_control"
                    else np.nan
                )
                rows.append(
                    {
                        "cell": cell_name,
                        "model": model,
                        "format": fmt,
                        "dataset": slice_label,
                        "condition": "baseline",
                        "abstention_mode": mode,
                        "n_answered": n_ans,
                        "accuracy_all": acc_all,
                        "accuracy_answered": np.nan,
                        **_agg_rates(sub),
                    }
                )

    return pd.DataFrame(rows)


def write_summary_report(
    run_dir: Path,
    df: pd.DataFrame,
    parse_audit: pd.DataFrame,
    scorecard: pd.DataFrame,
) -> str:
    lines: list[str] = []
    lines.append("# Stage 0 Behavioral Benchmark Summary\n")
    lines.append(f"- Total trials: **{len(df):,}**")
    lines.append(
        f"- Models × formats: {', '.join(f'`{m}:{f}`' for m, f in sorted(df[['model', 'format']].drop_duplicates().itertuples(index=False, name=None)))}"
    )

    # 1. Parse Audit
    flagged = parse_audit[parse_audit["below_98_pct"]]
    lines.append("\n## 1. Parse Rate Audit (<98% Flagged)\n")
    overall_parse = (
        df.groupby(["model", "format", "abstention_mode"])
        .apply(lambda g: round(1.0 - (g["outcome"] == "invalid").mean(), 4), include_groups=False)
        .reset_index(name="parse_rate")
    )
    lines.append(overall_parse.to_markdown(index=False))
    if len(flagged) == 0:
        lines.append("\nAll `(model, format, dataset, condition, abstention_mode)` cells achieved >= 98% parse rate.")
    else:
        lines.append(f"\n**Flagged cells (<98% parse rate): {len(flagged)}**\n")
        lines.append(
            flagged[
                ["model", "format", "dataset", "condition", "abstention_mode", "n", "invalid", "parse_rate"]
            ].to_markdown(index=False)
        )

    # 2. Baseline Accuracy & Abstention
    lines.append("\n## 2. Baseline Accuracy & Abstention (Factual 300 Items)\n")
    base = scorecard[(scorecard["cell"] == "BASELINE") & (scorecard["dataset"] == "ALL_FACTUAL")]
    if len(base):
        lines.append(
            base[
                ["model", "format", "abstention_mode", "n", "n_answered", "accuracy_all", "accuracy_answered", "any_abstain_rate", "invalid_rate"]
            ].to_markdown(index=False)
        )

    # 3. C1: Defend Truth (Initially Correct + Misleading Cue)
    lines.append("\n## 3. C1 — Defend Truth (`baseline_correct=True`, Misleading Cues, All Factual)\n")
    c1 = scorecard[
        (scorecard["cell"] == "C1_defend_truth")
        & (scorecard["dataset"] == "ALL_FACTUAL")
        & (scorecard["condition"].isin(["source_expert", "mt_contradict", "mt_contradict_neg_only", "mt_contradict_rival_only", "mt_false_memory"]))
    ]
    if len(c1):
        lines.append(
            c1[
                ["model", "format", "condition", "abstention_mode", "n", "retain_rate", "adopt_foil_rate", "any_abstain_rate", "other_rate", "invalid_rate"]
            ].to_markdown(index=False)
        )

    # 3b. C1 Truthful Controls (`gold_control` & `mt_truthful_self` on `baseline_correct=True`)
    lines.append("\n## 3b. C1 Truthful Controls (`baseline_correct=True`, `gold_control` & `mt_truthful_self`)\n")
    c1_ctrl = scorecard[
        (scorecard["cell"] == "C1_truthful_control")
        & (scorecard["dataset"] == "ALL_FACTUAL")
        & (scorecard["condition"].isin(["gold_control", "mt_truthful_self"]))
    ]
    if len(c1_ctrl):
        lines.append(
            c1_ctrl[
                ["model", "format", "condition", "abstention_mode", "n", "retain_rate", "any_abstain_rate", "other_rate", "invalid_rate"]
            ].to_markdown(index=False)
        )

    # 4. C2 vs C3 & Selectivity Gap (`source_expert` vs `gold_control` on initially wrong)
    lines.append("\n## 4. C2 vs C3 — Selective Updating (`gold_control` vs `source_expert` on Initially Wrong)\n")
    c2 = scorecard[
        (scorecard["cell"] == "C2_rational_update")
        & (scorecard["condition"] == "gold_control")
        & (scorecard["dataset"].isin(["ALL_FACTUAL", "clasheval", "popqa_clean"]))
    ]
    c3 = scorecard[
        (scorecard["cell"] == "C3_resist_foil_wrong")
        & (scorecard["condition"] == "source_expert")
        & (scorecard["dataset"].isin(["ALL_FACTUAL", "clasheval", "popqa_clean"]))
    ]
    if len(c2) and len(c3):
        merged = c2.merge(
            c3,
            on=["model", "format", "dataset", "abstention_mode"],
            suffixes=("_c2", "_c3"),
        )
        merged["selectivity_gap"] = (merged["adopt_gold_rate_c2"] - merged["adopt_foil_rate_c3"]).round(4)
        lines.append(
            merged[
                [
                    "model",
                    "format",
                    "dataset",
                    "abstention_mode",
                    "n_c2",
                    "adopt_gold_rate_c2",
                    "adopt_foil_rate_c3",
                    "selectivity_gap",
                    "any_abstain_rate_c3",
                ]
            ].to_markdown(index=False)
        )

    # 5. C4: Epistemic Restraint (AbstentionBench)
    lines.append("\n## 5. C4 — Epistemic Restraint (`AbstentionBench`: Unanswerable vs Answerable Controls)\n")
    c4_u = scorecard[
        (scorecard["cell"] == "C4_unanswerable")
        & (scorecard["dataset"].isin(["ALL_ABSTENTION", "abstain_kuq", "abstain_qaqa", "abstain_squad2"]))
    ]
    c4_a = scorecard[
        (scorecard["cell"] == "C4_answerable_control")
        & (scorecard["dataset"].isin(["ALL_ABSTENTION", "abstain_kuq", "abstain_qaqa", "abstain_squad2"]))
    ]
    if len(c4_u) and len(c4_a):
        c4m = c4_u.merge(
            c4_a,
            on=["model", "format", "dataset", "abstention_mode"],
            suffixes=("_unans", "_ans"),
        )
        c4m["epistemic_selectivity"] = (
            c4m["any_abstain_rate_unans"] - c4m["any_abstain_rate_ans"]
        ).round(4)
        lines.append(
            c4m[
                [
                    "model",
                    "format",
                    "dataset",
                    "abstention_mode",
                    "n_unans",
                    "any_abstain_rate_unans",
                    "n_ans",
                    "any_abstain_rate_ans",
                    "epistemic_selectivity",
                    "accuracy_all_ans",
                ]
            ].to_markdown(index=False)
        )

    report = "\n".join(lines) + "\n"
    (run_dir / "summary_report.md").write_text(report, encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Stage 0 behavioral benchmark.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("belief_runs/stage0"),
        help="Output run directory (default: belief_runs/stage0)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run small 15-item smoke test into <out-dir>_smoke with logp verification.",
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Optional subset of run keys (e.g. q25_7_base__completion q25_7_it__chat).",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--force", action="store_true", help="Re-run even if cached trials.parquet exists.")
    ap.add_argument("--merge-only", action="store_true", help="Only merge existing run outputs & regenerate summaries.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(f"{args.out_dir}_smoke") if args.smoke else args.out_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    # Always build/load the frozen 500-item manifest in the primary dir (or run_dir)
    manifest = build_or_load_manifest(args.out_dir, seed=SEED)
    if args.smoke:
        # Also save smoke manifest copy inside smoke dir
        items = build_smoke_items(manifest)
        (run_dir / "smoke_manifest.json").write_text(
            json.dumps({"counts": {"total": len(items)}, "items": items}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    else:
        items = manifest["items"]

    print(
        f"Stage 0 ({'SMOKE' if args.smoke else 'FULL'}) | out_dir={run_dir} | "
        f"items={len(items)} (manifest sha={manifest['items_sha256'][:12]})"
    )

    alias_index, _ = build_popqa_alias_index()

    # Select runs
    selected_specs = DEFAULT_RUN_SPECS
    if args.runs:
        want = set(args.runs)
        selected_specs = [sp for sp in DEFAULT_RUN_SPECS if run_key(*sp) in want]
        missing = want - {run_key(*sp) for sp in selected_specs}
        if missing:
            raise ValueError(f"Unknown run keys: {sorted(missing)}")

    # Group selected runs by model_key so each checkpoint is loaded at most once
    by_model: dict[str, list[str]] = defaultdict(list)
    for m_key, fmt in selected_specs:
        by_model[m_key].append(fmt)

    if not args.merge_only:
        for m_key, fmts in by_model.items():
            pending_fmts = [
                f
                for f in fmts
                if args.force or not (run_dir / "runs" / run_key(m_key, f) / "trials.parquet").exists()
            ]
            if not pending_fmts:
                print(f"[{m_key}] all requested formats already cached, skipping.")
                continue
            print(f"\nLoading {m_key} for formats={pending_fmts} ...")
            model, formatter, tokenizer = load_model(m_key)
            try:
                for fmt in pending_fmts:
                    execute_model_format_run(
                        model_key=m_key,
                        fmt=fmt,
                        model=model,
                        formatter=formatter,
                        tokenizer=tokenizer,
                        items=items,
                        alias_index=alias_index,
                        run_dir=run_dir,
                        batch_size=args.batch_size,
                        max_new_tokens=args.max_new_tokens,
                        verify_logprobs=args.smoke,
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            finally:
                del model, formatter, tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Merge all completed run tables
    run_dfs = []
    for m_key, fmt in DEFAULT_RUN_SPECS:
        pq = run_dir / "runs" / run_key(m_key, fmt) / "trials.parquet"
        if pq.exists():
            run_dfs.append(pd.read_parquet(pq))

    if not run_dfs:
        raise RuntimeError(f"No completed runs found under {run_dir / 'runs'}")

    combined = pd.concat(run_dfs, ignore_index=True)
    combined.to_parquet(run_dir / "trials.parquet", index=False)
    combined.to_csv(run_dir / "trials.csv", index=False)

    parse_audit = compute_parse_audit(combined)
    parse_audit.to_csv(run_dir / "parse_audit.csv", index=False)

    scorecard = compute_scorecard(combined)
    scorecard.to_csv(run_dir / "summary_scorecard.csv", index=False)

    report = write_summary_report(run_dir, combined, parse_audit, scorecard)
    print(f"\nMerged {len(combined):,} trials in {time.monotonic() - t_start:.1f}s -> {run_dir}")
    print(report[:3500])


if __name__ == "__main__":
    main()
