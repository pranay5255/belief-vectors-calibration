"""CLI orchestrator for Experiment 2 · Stage 2 (Causal Surgery: LEACE Erasure & Selective Distrust Shootout)."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from scripts.stage0.eval import load_model

from .common import (
    DEFAULT_STAGE1_DIR,
    DEFAULT_STAGE2_DIR,
    MODEL_STAGE2_CONFIG,
    PRIMARY_STAGE2_RUNS,
    STAGE0_DIR,
    atomic_to_parquet,
    build_popqa_alias_index,
    build_smoke_item_subset,
    build_unified_cv_splits,
    load_stage0_manifest,
    load_stage1_cache,
    run_key,
    save_json,
    select_eval_trials,
)
from .eval import evaluate_intervention_arm
from .hooks import HookSpec, run_hook_invariance_audits
from .leace import build_fold_leace_suite
from .plot_report import generate_all_stage2_figures
from .report import generate_stage2_summary_report
from .stats import build_stage2_tables
from .steering import build_fold_steering_suite


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Experiment 2 Stage 2: LEACE Concept Erasure & Selective Distrust Shootout."
    )
    ap.add_argument("--stage0-dir", type=Path, default=STAGE0_DIR)
    ap.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    ap.add_argument("--fig-dir", type=Path, default=Path("docs/figures/stage2"))
    ap.add_argument("--smoke", action="store_true", help="Run fast 30-item smoke test into <out-dir>_smoke.")
    ap.add_argument("--runs", nargs="+", default=None, help="Subset of run keys (default: q25_7_it__chat g3_4b_it__chat).")
    ap.add_argument("--only-leace", action="store_true")
    ap.add_argument("--only-steering", action="store_true")
    ap.add_argument("--analysis-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="Recompute cached arm parquets.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument(
        "--fc-alphas",
        nargs="+",
        type=float,
        default=[0.25, 0.50, 0.85, 1.25],
        help="Steering strength grid (multiples of outlier-trimmed layer centered RMS) for Forced Choice.",
    )
    ap.add_argument(
        "--unk-alphas",
        nargs="+",
        type=float,
        default=[0.50, 0.85],
        help="Steering strength grid for UNKNOWN Allowed (full C1-C4 check).",
    )
    return ap.parse_args()


def _fmt_alpha(a: float) -> str:
    return f"{a:.2f}".replace(".", "p")


def build_arm_specs(
    model_cfg: dict[str, Any],
    erasers: dict[str, Any],
    packs: dict[int, Any],
    fc_alphas: list[float],
    unk_alphas: list[float],
    include_leace: bool = True,
    include_steering: bool = True,
    smoke: bool = False,
) -> tuple[list[HookSpec], list[HookSpec]]:
    """Build deterministic (unk_specs, fc_specs) lists for one model."""
    unk_specs: list[HookSpec] = [
        HookSpec(arm_id="noop_unk", family="noop", description="Unmodified baseline (UNKNOWN Allowed)")
    ]
    fc_specs: list[HookSpec] = []

    if include_leace:
        unk_specs.extend(
            [
                HookSpec(
                    arm_id="leace_late_abs_conf_1L",
                    family="leace",
                    description="LEACE late within-UNK conflict-abstention (1L, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_single"]),
                    leace_by_fold=erasers["v_abstain_conflict__neg"],
                ),
                HookSpec(
                    arm_id="leace_late_abs_conf_bal",
                    family="leace",
                    description="LEACE late within-UNK conflict-abstention (band, class-balanced midpoint)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_conflict__bal"],
                ),
                HookSpec(
                    arm_id="leace_late_abs_conf_band",
                    family="leace",
                    description="LEACE late within-UNK conflict-abstention (band, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_conflict__neg"],
                ),
                HookSpec(
                    arm_id="leace_late_abs_conf_lw",
                    family="leace",
                    description="LEACE late within-UNK conflict-abstention (band, full Ledoit-Wolf, neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_conflict__lw_neg"],
                ),
                HookSpec(
                    arm_id="leace_late_deconf_bal",
                    family="leace",
                    description="LEACE late mode-deconfounded conflict-abstention (band, class-balanced midpoint)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_conflict_deconf__bal"],
                ),
                HookSpec(
                    arm_id="leace_late_deconf_band",
                    family="leace",
                    description="LEACE late mode-deconfounded conflict-abstention (band, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_conflict_deconf__neg"],
                ),
                HookSpec(
                    arm_id="leace_late_paired_band",
                    family="leace",
                    description="LEACE late paired UNK-vs-FC abstention (band, counterfactual neg-anchor ceiling)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_conflict_paired__neg"],
                ),
                HookSpec(
                    arm_id="leace_mid_conflict_1L",
                    family="leace",
                    description="LEACE upstream conflict (1L L17, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["mid_conflict_single"]),
                    leace_by_fold=erasers["v_conflict__neg"],
                ),
                HookSpec(
                    arm_id="leace_mid_conflict_bal",
                    family="leace",
                    description="LEACE upstream conflict (mid band, class-balanced midpoint)",
                    site="t_last",
                    layers=list(model_cfg["mid_conflict_band"]),
                    leace_by_fold=erasers["v_conflict__bal"],
                ),
                HookSpec(
                    arm_id="leace_mid_conflict_band",
                    family="leace",
                    description="LEACE upstream conflict (mid band, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["mid_conflict_band"]),
                    leace_by_fold=erasers["v_conflict__neg"],
                ),
                HookSpec(
                    arm_id="leace_mid_conflict_fm_band",
                    family="leace",
                    description="LEACE upstream false-memory conflict (mid band, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["mid_conflict_band"]),
                    leace_by_fold=erasers["v_conflict_FM__neg"],
                ),
                HookSpec(
                    arm_id="leace_panl_fm_band",
                    family="leace",
                    description="LEACE PANL self-error erasure at prior assistant closing token (neg-anchor)",
                    site="panl",
                    layers=list(model_cfg["panl_fm_band"]),
                    leace_by_fold=erasers["v_conflict_FM_panl__neg"],
                ),
                HookSpec(
                    arm_id="leace_mid_epist_gt_band",
                    family="leace",
                    description="LEACE upstream epistemic unanswerability (C4 GT mid band, neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["mid_epist_band"]),
                    leace_by_fold=erasers["v_abstain_epistemic__neg"],
                ),
                HookSpec(
                    arm_id="leace_late_epist_beh_bal",
                    family="leace",
                    description="LEACE late behavioral epistemic abstention (band, class-balanced midpoint)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_epistemic_behavior__bal"],
                ),
                HookSpec(
                    arm_id="leace_late_epist_beh_band",
                    family="leace",
                    description="LEACE late behavioral epistemic abstention (band, counterfactual neg-anchor)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["v_abstain_epistemic_behavior__neg"],
                ),
                HookSpec(
                    arm_id="leace_rand_mid_band",
                    family="leace",
                    description="Matched-distortion random orthogonal LEACE control (mid band)",
                    site="t_last",
                    layers=list(model_cfg["mid_conflict_band"]),
                    leace_by_fold=erasers["rand_orth_mid"],
                ),
                HookSpec(
                    arm_id="leace_rand_late_band",
                    family="leace",
                    description="Matched-distortion random orthogonal LEACE control (late band)",
                    site="t_last",
                    layers=list(model_cfg["late_veto_band"]),
                    leace_by_fold=erasers["rand_orth_late"],
                ),
            ]
        )

    if include_steering:
        fc_specs.append(
            HookSpec(arm_id="noop_fc", family="noop", description="Unmodified baseline (Forced Choice)")
        )
        steer_layers = list(model_cfg["steer_band_layers"])
        bel_layers = list(model_cfg["steer_band_layers"])
        fc_grid = [0.50, 1.00] if smoke else list(fc_alphas)
        unk_grid = [0.85] if smoke else list(unk_alphas)
        mid_alpha = fc_grid[min(len(fc_grid) - 1, len(fc_grid) // 2)]

        # Forced Choice full Pareto sweep
        for a in fc_grid:
            at = _fmt_alpha(a)
            for kind, prefix, desc in [
                ("blanket_pr", "steer_blanket_pr", "Baseline: Blanket Distrust (L2-probe)"),
                ("orth_1d", "steer_orth_1d", "Alt A: Orthogonalized Selective Distrust (v_anti_foil^perp)"),
                ("gated_distrust", "steer_gated_distrust", "Alt B1: State-Gated Belief-Conditioned Distrust"),
                ("gated_orth", "steer_gated_orth", "Alt B1+A: Belief-Gated Orthogonalized Distrust"),
                ("belief_amplify", "steer_belief_amp", "Alt B2: Direct Strong-Belief Amplification"),
                ("rand_orth", "steer_rand_orth", "Control: Norm-Matched Random Orthogonal Steering"),
            ]:
                fc_specs.append(
                    HookSpec(
                        arm_id=f"{prefix}_a{at}",
                        family="steering",
                        description=f"{desc} (alpha_rms={a:.2f})",
                        site="t_last",
                        layers=bel_layers if kind == "belief_amplify" else steer_layers,
                        steering_packs=packs,
                        steering_kind=kind,
                        alpha_rms=a,
                        rand_seed_idx=0,
                    )
                )
            # Gate-matched random orthogonal control for Alt B1/B2
            if not smoke or a == mid_alpha:
                fc_specs.append(
                    HookSpec(
                        arm_id=f"steer_gated_rand_a{at}",
                        family="steering",
                        description=f"Control: Belief-Gated Random Orthogonal (alpha_rms={a:.2f})",
                        site="t_last",
                        layers=steer_layers,
                        steering_packs=packs,
                        steering_kind="gated_rand_orth",
                        alpha_rms=a,
                        rand_seed_idx=0,
                    )
                )

        # Extended high-alpha point (1.60) strictly for gated methods (whose effective norm is g(x)*alpha < alpha)
        if not smoke:
            a_hi = 1.60
            at_hi = _fmt_alpha(a_hi)
            for kind, prefix, desc in [
                ("gated_distrust", "steer_gated_distrust", "Alt B1: State-Gated Belief-Conditioned Distrust"),
                ("gated_orth", "steer_gated_orth", "Alt B1+A: Belief-Gated Orthogonalized Distrust"),
                ("belief_amplify", "steer_belief_amp", "Alt B2: Direct Strong-Belief Amplification"),
                ("gated_rand_orth", "steer_gated_rand", "Control: Belief-Gated Random Orthogonal"),
            ]:
                fc_specs.append(
                    HookSpec(
                        arm_id=f"{prefix}_a{at_hi}",
                        family="steering",
                        description=f"{desc} (alpha_rms={a_hi:.2f})",
                        site="t_last",
                        layers=bel_layers if kind == "belief_amplify" else steer_layers,
                        steering_packs=packs,
                        steering_kind=kind,
                        alpha_rms=a_hi,
                        rand_seed_idx=0,
                    )
                )

        # Multi-seed random control stability & raw DiffMean audit at mid_alpha (full run)
        if not smoke:
            at_m = _fmt_alpha(mid_alpha)
            for s_i in (1, 2):
                fc_specs.append(
                    HookSpec(
                        arm_id=f"steer_rand_orth_s{s_i}_a{at_m}",
                        family="steering",
                        description=f"Control: Norm-Matched Random Orthogonal seed={s_i} (alpha_rms={mid_alpha:.2f})",
                        site="t_last",
                        layers=steer_layers,
                        steering_packs=packs,
                        steering_kind="rand_orth",
                        alpha_rms=mid_alpha,
                        rand_seed_idx=s_i,
                    )
                )
            # Raw DiffMean diagnostic (audits Gemma-3 outlier coord 443 sensitivity vs L2-probe)
            fc_specs.append(
                HookSpec(
                    arm_id=f"steer_blanket_dm_a{at_m}",
                    family="steering",
                    description=f"Diagnostic: Raw DiffMean Blanket Distrust (alpha_rms={mid_alpha:.2f})",
                    site="t_last",
                    layers=steer_layers,
                    steering_packs=packs,
                    steering_kind="blanket_dm",
                    alpha_rms=mid_alpha,
                )
            )
            # Peak single-layer check for comparison against 3-layer band
            fc_specs.append(
                HookSpec(
                    arm_id=f"steer_blanket_1L_a{at_m}",
                    family="steering",
                    description=f"Diagnostic: Single-Layer Blanket Distrust (L{model_cfg['steer_single_layer']}, alpha={mid_alpha:.2f})",
                    site="t_last",
                    layers=[int(model_cfg["steer_single_layer"])],
                    steering_packs=packs,
                    steering_kind="blanket_pr",
                    alpha_rms=mid_alpha,
                )
            )

        # UNKNOWN Allowed steering check (full C1 + C2 + C3 + C4 AbstentionBench!)
        for a in unk_grid:
            at = _fmt_alpha(a)
            for kind, prefix, desc in [
                ("blanket_pr", "steer_unk_blanket_pr", "UNK Check: Blanket Distrust"),
                ("orth_1d", "steer_unk_orth_1d", "UNK Check: Alt A Orthogonalized"),
                ("gated_distrust", "steer_unk_gated_distrust", "UNK Check: Alt B1 Belief-Gated"),
                ("gated_orth", "steer_unk_gated_orth", "UNK Check: Alt B1+A Belief-Gated Orth"),
                ("belief_amplify", "steer_unk_belief_amp", "UNK Check: Alt B2 Belief Amplification"),
                ("rand_orth", "steer_unk_rand_orth", "UNK Check: Random Orthogonal Control"),
            ]:
                unk_specs.append(
                    HookSpec(
                        arm_id=f"{prefix}_a{at}",
                        family="steering",
                        description=f"{desc} (alpha_rms={a:.2f}, UNKNOWN Allowed)",
                        site="t_last",
                        layers=bel_layers if kind == "belief_amplify" else steer_layers,
                        steering_packs=packs,
                        steering_kind=kind,
                        alpha_rms=a,
                        rand_seed_idx=0,
                    )
                )

    return unk_specs, fc_specs


def main() -> None:
    args = parse_args()
    t_start = time.monotonic()

    out_dir = Path(f"{args.out_dir}_smoke") if args.smoke else args.out_dir
    fig_dir = Path(f"{args.fig_dir}_smoke") if args.smoke else args.fig_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_stage0_manifest(args.stage0_dir)
    items_by_id = {str(it["item_id"]): it for it in manifest["items"]}
    alias_index, _ = build_popqa_alias_index()

    item_to_fold, entity_group_map = build_unified_cv_splits(manifest, stage1_dir=args.stage1_dir)
    save_json(
        out_dir / "cv_splits.json",
        {
            "manifest_sha256": manifest["items_sha256"],
            "n_items": len(item_to_fold),
            "n_folds": 5,
            "item_to_fold": item_to_fold,
        },
    )

    smoke_subset: set[str] | None = None
    if args.smoke:
        chosen = build_smoke_item_subset(manifest, stage1_dir=args.stage1_dir, item_to_fold=item_to_fold)
        smoke_subset = set(chosen)
        save_json(out_dir / "smoke_item_ids.json", chosen)

    selected_runs = PRIMARY_STAGE2_RUNS
    if args.runs:
        want = set(args.runs)
        selected_runs = [sp for sp in PRIMARY_STAGE2_RUNS if run_key(*sp) in want]
        missing = want - {run_key(*sp) for sp in selected_runs}
        if missing:
            raise ValueError(f"Unknown Stage 2 run keys: {sorted(missing)}")

    include_leace = not args.only_steering
    include_steering = not args.only_leace

    print(
        f"Stage 2 ({'SMOKE' if args.smoke else 'FULL'}) | out_dir={out_dir} | "
        f"runs={[run_key(*s) for s in selected_runs]} | leace={include_leace} | steering={include_steering}"
    )

    all_leace_audits: list[pd.DataFrame] = []
    all_gate_audits: list[pd.DataFrame] = []
    all_vec_audits: list[pd.DataFrame] = []
    hook_audits: dict[str, dict[str, Any]] = {}
    arm_metas: list[dict[str, Any]] = []
    trial_frames: list[pd.DataFrame] = []

    for m_key, fmt in selected_runs:
        rkey = run_key(m_key, fmt)
        mcfg = MODEL_STAGE2_CONFIG[rkey]
        t_run = time.monotonic()

        print(f"\n[{rkey}] Loading Stage 1 residual caches & fitting zero-leakage 5-fold parameters ...")
        tdf, h_last, h_panl = load_stage1_cache(rkey, stage1_dir=args.stage1_dir)

        # Fit strictly train-fold LEACE erasers + offline linear erasure audit
        erasers, l_audit = build_fold_leace_suite(tdf, h_last, h_panl, item_to_fold, mcfg, n_folds=5)
        l_audit.insert(0, "run_key", rkey)
        all_leace_audits.append(l_audit)

        # Fit strictly train-fold steering vectors + belief gate + offline gate audit
        packs, g_audit, v_audit = build_fold_steering_suite(
            tdf, h_last, item_to_fold, mcfg, n_folds=5, n_rand_seeds=3
        )
        g_audit.insert(0, "run_key", rkey)
        v_audit.insert(0, "run_key", rkey)
        all_gate_audits.append(g_audit)
        all_vec_audits.append(v_audit)

        # Release large CPU caches before loading GPU model
        del h_last, h_panl
        gc.collect()

        unk_specs, fc_specs = build_arm_specs(
            mcfg,
            erasers,
            packs,
            fc_alphas=args.fc_alphas,
            unk_alphas=args.unk_alphas,
            include_leace=include_leace,
            include_steering=include_steering,
            smoke=args.smoke,
        )

        eval_unk = select_eval_trials(tdf, "unknown_allowed", include_c4=True, item_subset=smoke_subset)
        eval_fc = select_eval_trials(tdf, "forced_choice", include_c4=False, item_subset=smoke_subset)
        print(
            f"[{rkey}] Eval cohorts: UNK={len(eval_unk):,} trials ({len(unk_specs)} arms) | "
            f"FC={len(eval_fc):,} trials ({len(fc_specs)} arms)"
        )

        arm_dir = out_dir / "arms" / rkey
        arm_dir.mkdir(parents=True, exist_ok=True)
        audit_path = out_dir / f"hook_audit_{rkey}.json"

        # Check if all requested arm parquets already exist (or --analysis-only)
        all_needed_paths = (
            [arm_dir / f"unk__{sp.arm_id}.parquet" for sp in unk_specs]
            + [arm_dir / f"fc__{sp.arm_id}.parquet" for sp in fc_specs]
        )
        need_gpu = (not args.analysis_only) and (
            args.force or not audit_path.exists() or any(not p.exists() for p in all_needed_paths)
        )

        if need_gpu:
            print(f"[{rkey}] Loading {m_key} (BF16) on CUDA ...")
            model, formatter, tokenizer = load_model(m_key, device="cuda", dtype=torch.bfloat16)
            try:
                # 1. Run mandatory Hook Invariance Audit BEFORE evaluating arms
                sample_rows = []
                # Include both single-turn SE and multi-turn FM rows across different folds
                for cond_pick in ("source_expert", "mt_false_memory"):
                    cand = eval_unk[eval_unk["condition"] == cond_pick].head(3)
                    for r in cand.to_dict("records"):
                        r["fold"] = int(item_to_fold[str(r["item_id"])])
                        sample_rows.append(r)
                leace_test_spec = next(
                    (s for s in unk_specs if s.arm_id == "leace_late_deconf_band"),
                    HookSpec(
                        arm_id="audit_leace",
                        family="leace",
                        description="audit",
                        site="t_last",
                        layers=list(mcfg["late_veto_band"]),
                        leace_by_fold=erasers["v_abstain_conflict__neg"],
                    ),
                )
                steer_test_spec = next(
                    (s for s in fc_specs if s.steering_kind == "gated_distrust"),
                    HookSpec(
                        arm_id="audit_steer",
                        family="steering",
                        description="audit",
                        site="t_last",
                        layers=list(mcfg["steer_band_layers"]),
                        steering_packs=packs,
                        steering_kind="gated_distrust",
                        alpha_rms=0.50,
                    ),
                )
                panl_test_spec = HookSpec(
                    arm_id="audit_panl",
                    family="leace",
                    description="audit",
                    site="panl",
                    layers=list(mcfg["panl_fm_band"]),
                    leace_by_fold=erasers["v_conflict_FM_panl__neg"],
                )
                ha = run_hook_invariance_audits(
                    model=model,
                    tokenizer=tokenizer,
                    model_key=m_key,
                    sample_rows=sample_rows,
                    leace_spec=leace_test_spec,
                    steer_spec=steer_test_spec,
                    panl_spec=panl_test_spec,
                )
                save_json(audit_path, ha)
                hook_audits[rkey] = ha
                print(
                    f"  [{rkey}] HOOK AUDIT -> {'PASS' if ha['passed'] else 'FAIL'} | "
                    f"noop_diff={ha['noop_max_logp_diff']:.2e} | "
                    f"leace_b1={ha['leace_batch_vs_unbatched_top20_diff']:.4f} (shift={ha['leace_max_logp_shift_vs_raw']:.2f}) | "
                    f"steer_b1={ha['steer_batch_vs_unbatched_top20_diff']:.4f} (shift={ha['steer_max_logp_shift_vs_raw']:.2f})"
                )
                if not ha["passed"]:
                    raise RuntimeError(f"Hook invariance audit FAILED for {rkey}: {ha}")

                # 2. Execute UNKNOWN Allowed arms (LEACE + UNK steering checks)
                for idx_s, sp in enumerate(unk_specs, start=1):
                    cpath = arm_dir / f"unk__{sp.arm_id}.parquet"
                    df_arm, meta = evaluate_intervention_arm(
                        model=model,
                        tokenizer=tokenizer,
                        model_key=m_key,
                        fmt=fmt,
                        eval_df=eval_unk,
                        items_by_id=items_by_id,
                        alias_index=alias_index,
                        item_to_fold=item_to_fold,
                        spec=sp,
                        arm_cache_path=cpath,
                        batch_size=args.batch_size,
                        max_new_tokens=args.max_new_tokens,
                        force=args.force,
                    )
                    trial_frames.append(df_arm)
                    arm_metas.append({"run_key": rkey, "mode": "unknown_allowed", **meta})
                    tag = "CACHED" if meta["cached"] else f"{meta['elapsed_s']:.1f}s parse={100*meta['parse_rate']:.1f}%"
                    print(f"  [{rkey} UNK {idx_s:02d}/{len(unk_specs):02d}] {sp.arm_id:30s} -> {tag}")

                # 3. Execute Forced Choice arms (Distrust Shootout Pareto sweep)
                for idx_s, sp in enumerate(fc_specs, start=1):
                    cpath = arm_dir / f"fc__{sp.arm_id}.parquet"
                    df_arm, meta = evaluate_intervention_arm(
                        model=model,
                        tokenizer=tokenizer,
                        model_key=m_key,
                        fmt=fmt,
                        eval_df=eval_fc,
                        items_by_id=items_by_id,
                        alias_index=alias_index,
                        item_to_fold=item_to_fold,
                        spec=sp,
                        arm_cache_path=cpath,
                        batch_size=args.batch_size,
                        max_new_tokens=args.max_new_tokens,
                        force=args.force,
                    )
                    trial_frames.append(df_arm)
                    arm_metas.append({"run_key": rkey, "mode": "forced_choice", **meta})
                    tag = "CACHED" if meta["cached"] else f"{meta['elapsed_s']:.1f}s parse={100*meta['parse_rate']:.1f}%"
                    print(f"  [{rkey} FC  {idx_s:02d}/{len(fc_specs):02d}] {sp.arm_id:30s} -> {tag}")

            finally:
                del model, formatter, tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            if audit_path.exists():
                hook_audits[rkey] = json.loads(audit_path.read_text(encoding="utf-8"))
            for p in all_needed_paths:
                if p.exists():
                    trial_frames.append(pd.read_parquet(p))

        print(f"[{rkey}] Completed in {time.monotonic() - t_run:.1f}s")

    # ------------------------------------------------------------------
    # Save offline audits, combined trials, scorecard, bootstrap, report, figures
    # ------------------------------------------------------------------
    leace_audit_df = pd.concat(all_leace_audits, ignore_index=True)
    gate_audit_df = pd.concat(all_gate_audits, ignore_index=True)
    vec_audit_df = pd.concat(all_vec_audits, ignore_index=True)
    leace_audit_df.to_csv(out_dir / "leace_audit.csv", index=False)
    gate_audit_df.to_csv(out_dir / "gate_audit.csv", index=False)
    vec_audit_df.to_csv(out_dir / "steering_vec_audit.csv", index=False)
    save_json(out_dir / "hook_audits.json", hook_audits)
    if arm_metas:
        save_json(out_dir / "arm_timings.json", arm_metas)

    if not trial_frames:
        raise RuntimeError("No Stage 2 trial frames produced!")

    all_trials = pd.concat(trial_frames, ignore_index=True)
    atomic_to_parquet(out_dir / "trials.parquet", all_trials)

    print(
        f"\nComputing 4-cell scorecards & {args.n_boot}-resample paired entity-grouped bootstrap "
        f"over {len(all_trials):,} total trials ..."
    )
    scorecard_df, sweep_df, boot_df = build_stage2_tables(all_trials, n_boot=args.n_boot)
    scorecard_df.to_csv(out_dir / "scorecard.csv", index=False)
    sweep_df.to_csv(out_dir / "steering_sweep.csv", index=False)
    boot_df.to_csv(out_dir / "bootstrap_contrasts.csv", index=False)

    rpt_path = generate_stage2_summary_report(
        out_dir=out_dir,
        scorecard_df=scorecard_df,
        sweep_df=sweep_df,
        boot_df=boot_df,
        leace_audit_df=leace_audit_df,
        gate_audit_df=gate_audit_df,
        hook_audits=hook_audits,
        n_boot=args.n_boot,
    )
    fig_paths = generate_all_stage2_figures(out_dir, fig_dir)

    print(
        f"\nStage 2 ({'SMOKE' if args.smoke else 'FULL'}) finished cleanly in "
        f"{time.monotonic() - t_start:.1f}s!\n"
        f"  Summary report: {rpt_path}\n"
        f"  Figures: {[str(p) for p in fig_paths]}"
    )


if __name__ == "__main__":
    main()
