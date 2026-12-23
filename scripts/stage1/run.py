"""CLI runner for Stage 1: Layer X-Ray (caching, logit-lens race, probing, and geometry)."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from scripts.stage0.eval import load_model, unload_model

from .cache import cache_model_format_run
from .common import (
    DEFAULT_STAGE1_DIR,
    SEED,
    STAGE0_DIR,
    STAGE1_RUN_SPECS,
    build_entity_group_map,
    load_stage0_manifest,
    load_stage0_trials,
    run_key,
    select_smoke_item_ids,
)
from .logit_lens import run_logit_lens_analysis
from .probing import run_probing_and_geometry
from .report import generate_summary_report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Stage 1 Layer X-Ray (activation caching, logit-lens, probing, geometry)."
    )
    ap.add_argument(
        "--stage0-dir",
        type=Path,
        default=STAGE0_DIR,
        help="Frozen Stage 0 directory (default: belief_runs/stage0)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_STAGE1_DIR,
        help="Output Stage 1 directory (default: belief_runs/stage1)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast 15-item smoke test into <out-dir>_smoke with strict verification checks.",
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Optional subset of run keys (e.g. q25_7_it__chat g3_4b_it__chat).",
    )
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument(
        "--core-only",
        action="store_true",
        help="Cache only the 6 core factual conditions + AbstentionBench UNK (skip mt_contradict ablations).",
    )
    ap.add_argument(
        "--include-ab-fc",
        action="store_true",
        help="Also cache AbstentionBench forced_choice trials.",
    )
    ap.add_argument(
        "--cache-dtype",
        choices=("auto", "float16", "bfloat16"),
        default="auto",
        help="Residual activation cache dtype ('auto': float16 for Qwen2.5, bfloat16 for Gemma3 to avoid FP16 >65504 overflow).",
    )
    ap.add_argument("--reg-c", type=float, default=1.0, help="L2 logistic probe C (isotropic RMS scaling).")
    ap.add_argument("--n-jobs", type=int, default=None, help="Parallel worker threads for probing.")
    ap.add_argument("--force", action="store_true", help="Re-cache even if cached files exist.")
    ap.add_argument(
        "--analysis-only",
        action="store_true",
        help="Skip forward-pass caching and run Analysis A, Analysis B, and report on existing caches.",
    )
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="Only run activation caching & logit-lens extraction (skip Analysis A/B aggregation).",
    )
    return ap.parse_args()


def _cache_complete(act_dir: Path) -> bool:
    required = ("h_last.pt", "h_panl.pt", "logit_lens.pt", "trial_index.parquet", "cache_meta.json")
    return all((act_dir / fname).exists() for fname in required)


def main() -> None:
    args = parse_args()
    t_start = time.monotonic()

    out_dir = Path(f"{args.out_dir}_smoke") if args.smoke else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_stage0_manifest(args.stage0_dir)
    df_trials = load_stage0_trials(args.stage0_dir)
    entity_group_map = build_entity_group_map(manifest)

    smoke_ids: set[str] | None = None
    if args.smoke:
        chosen = select_smoke_item_ids(manifest, df_trials)
        smoke_ids = set(chosen)
        (out_dir / "smoke_item_ids.json").write_text(
            json.dumps(chosen, indent=2), encoding="utf-8"
        )

    selected_specs = STAGE1_RUN_SPECS
    if args.runs:
        want = set(args.runs)
        selected_specs = [sp for sp in STAGE1_RUN_SPECS if run_key(*sp) in want]
        missing = want - {run_key(*sp) for sp in selected_specs}
        if missing:
            raise ValueError(f"Unknown run keys: {sorted(missing)}")

    def _resolve_cache_dtype(m_key: str) -> torch.dtype:
        if args.cache_dtype == "float16":
            return torch.float16
        if args.cache_dtype == "bfloat16":
            return torch.bfloat16
        # Gemma-3 late layers reach ~85k (> FP16 max 65504); bfloat16 is same 2 bytes/elem with zero overflow
        return torch.bfloat16 if m_key.startswith("g3_") else torch.float16

    print(
        f"Stage 1 ({'SMOKE' if args.smoke else 'FULL'}) | out_dir={out_dir} | "
        f"manifest_sha={manifest['items_sha256'][:12]} | stage0_trials={len(df_trials):,} | "
        f"runs={[run_key(*s) for s in selected_specs]} | cache_dtype={args.cache_dtype}"
    )

    # ------------------------------------------------------------------
    # Phase 1: Activation Caching & Exact Logit-Lens (Read-Only Forward)
    # ------------------------------------------------------------------
    if not args.analysis_only:
        by_model: dict[str, list[str]] = defaultdict(list)
        for m_key, fmt in selected_specs:
            by_model[m_key].append(fmt)

        for m_key, fmts in by_model.items():
            pending_fmts = [
                f
                for f in fmts
                if args.force or not _cache_complete(out_dir / "activations" / run_key(m_key, f))
            ]
            if not pending_fmts:
                print(f"[{m_key}] all requested formats already cached, skipping.")
                continue

            print(f"\nLoading {m_key} (BF16, read-only) for formats={pending_fmts} ...")
            model, formatter, tokenizer = load_model(m_key, device="cuda", dtype=torch.bfloat16)
            try:
                for fmt in pending_fmts:
                    cache_model_format_run(
                        model_key=m_key,
                        fmt=fmt,
                        model=model,
                        tokenizer=tokenizer,
                        df_trials=df_trials,
                        entity_group_map=entity_group_map,
                        out_dir=out_dir,
                        batch_size=args.batch_size,
                        include_ablations=not args.core_only,
                        include_ab_fc=args.include_ab_fc,
                        smoke_item_ids=smoke_ids,
                        verify_all_batches=args.smoke,
                        cache_dtype=_resolve_cache_dtype(m_key),
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            finally:
                del model, formatter, tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if args.cache_only:
        print(f"\nStage 1 caching complete in {time.monotonic() - t_start:.1f}s -> {out_dir}")
        return

    # ------------------------------------------------------------------
    # Phase 2: Analysis A — Logit-Lens Race Aggregation
    # ------------------------------------------------------------------
    print("\nRunning Analysis A (Logit-Lens Race Aggregation) ...")
    ll_df = run_logit_lens_analysis(out_dir)

    # ------------------------------------------------------------------
    # Phase 3: Analysis B — 6 Directions, Entity-Grouped Probes & Geometry
    # ------------------------------------------------------------------
    print("\nRunning Analysis B (Probing, Geometry & Base-vs-IT Shift) ...")
    probe_df, cos_df, shift_df, _ = run_probing_and_geometry(
        out_dir=out_dir,
        reg_c=args.reg_c,
        n_jobs=args.n_jobs,
    )

    # ------------------------------------------------------------------
    # Phase 4: Summary Report & Go/No-Go Gate Check
    # ------------------------------------------------------------------
    print("\nGenerating summary report ...")
    generate_summary_report(out_dir, ll_df, probe_df, cos_df, shift_df)
    print(f"\nStage 1 finished cleanly in {time.monotonic() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
