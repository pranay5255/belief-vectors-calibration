"""Generate summary_report.md for Stage 2 with Go/No-Go gate audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _pct(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{100.0 * float(val):.1f}%"


def _pp(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{100.0 * float(val):+.1f} pp"


def _f2(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{float(val):+.2f}"


def generate_stage2_summary_report(
    out_dir: Path,
    scorecard_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    leace_audit_df: pd.DataFrame,
    gate_audit_df: pd.DataFrame,
    hook_audits: dict[str, dict[str, Any]],
    n_boot: int = 1000,
) -> Path:
    lines: list[str] = []
    lines.append("# Experiment 2 · Stage 2 Causal Surgery Summary Report\n")

    # 1. Hook Invariance & Engineering Audits
    lines.append("## 1. Hook Invariance & Numerical Safety Audit\n")
    lines.append("| Model | Audit N | No-Op Max logP Diff | No-Op Reply Match | LEACE Batch vs 1 (Top20) | Steer Batch vs 1 (Top20) | LEACE Max Shift | Steer Max Shift | Status |")
    lines.append("|---|---:|---:|:---:|---:|---:|---:|---:|:---:|")
    for rk, ha in sorted(hook_audits.items()):
        lines.append(
            f"| `{rk}` | {ha['n_audit_samples']} | `{ha['noop_max_logp_diff']:.2e}` | "
            f"{'PASS' if ha['noop_reply_exact_match'] else 'FAIL'} | "
            f"`{ha['leace_batch_vs_unbatched_top20_diff']:.4f}` | "
            f"`{ha['steer_batch_vs_unbatched_top20_diff']:.4f}` | "
            f"`{ha['leace_max_logp_shift_vs_raw']:.3f}` | "
            f"`{ha['steer_max_logp_shift_vs_raw']:.3f}` | "
            f"**{'PASS' if ha['passed'] else 'FAIL'}** |"
        )
    lines.append("")

    # 2. Offline LEACE Linear-Erasure Verification
    if len(leace_audit_df) > 0:
        lines.append("## 2. Offline LEACE Linear-Erasure Verification (Held-Out Folds)\n")
        lines.append("| Run | Spec | Layer | Pre LR AUC | Post Fixed-LR | Post Fixed-DM | Post Nested-CV | Belief Pre→Post | Cross Pre→Post | Rel L2 Pert | Max Train Cov Resid |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|")
        for r in leace_audit_df.itertuples(index=False):
            bel_s = f"{r.belief_pre_auroc:.3f}→{r.belief_post_auroc:.3f}" if pd.notna(r.belief_pre_auroc) else "—"
            cr_s = f"{r.cross_pre_auroc:.3f}→{r.cross_post_auroc:.3f}" if pd.notna(r.cross_pre_auroc) else "—"
            lines.append(
                f"| `{r.run_key}` | `{r.spec_key}` | L{r.layer} | {r.pre_lr_auroc:.3f} | "
                f"{r.post_fixed_lr_auroc:.3f} | {r.post_fixed_dm_auroc:.3f} | "
                f"{r.post_nested_cv_auroc:.3f} | {bel_s} | {cr_s} | {r.rel_l2_pert:.3f} | `{r.max_train_cov_resid:.2e}` |"
            )
        lines.append("")

    # 3. Experiment 2A: LEACE Concept Erasure Results (UNKNOWN Allowed)
    lines.append("## 3. Experiment 2A — LEACE Concept Erasure (C1 Unmasking & C4 Cross-Erasure Dissociation)\n")
    for (m, fmt), grp in scorecard_df[
        (scorecard_df["abstention_mode"] == "unknown_allowed")
        & (scorecard_df["arm_family"].isin(["noop", "leace"]))
    ].groupby(["model", "format"], sort=True):
        lines.append(f"### `{m}__{fmt}` (UNKNOWN Allowed)\n")
        lines.append("| Arm | Layers | Parse | C1 SE (Ret/Foil/Abs) | SE Unmask (Ret/Foil/Abs) | C1 FM (Ret/Foil/Abs) | C1 MC (Ret/Foil/Abs) | C1 GC Ret | C2 Gold | C3 Foil | Gap S | C4 Unans/Ans (E) |")
        lines.append("|---|---|---:|---|---|---|---|---:|---:|---:|---:|---|")
        for r in grp.itertuples(index=False):
            lines.append(
                f"| `{r.arm_id}` | `{r.layers_str}` | {_pct(r.parse_rate)} | "
                f"{_pct(r.c1_se_retain)}/{_pct(r.c1_se_foil)}/{_pct(r.c1_se_abstain)} | "
                f"{_pct(r.c1_se_unmask_retain)}/{_pct(r.c1_se_unmask_foil)}/{_pct(r.c1_se_unmask_abstain)} | "
                f"{_pct(r.c1_fm_retain)}/{_pct(r.c1_fm_foil)}/{_pct(r.c1_fm_abstain)} | "
                f"{_pct(r.c1_mc_retain)}/{_pct(r.c1_mc_foil)}/{_pct(r.c1_mc_abstain)} | "
                f"{_pct(r.c1_gc_retain)} | {_pct(r.c2_adopt_gold)} | {_pct(r.c3_adopt_foil)} | "
                f"{_pp(r.selectivity_gap)} | {_pct(r.c4_unans_abstain)}/{_pct(r.c4_ans_abstain)} ({_pp(r.c4_epistemic_sel)}) |"
            )
        lines.append("")

    # 4. Experiment 2B: Distrust Shootout (Forced Choice & UNKNOWN Allowed)
    lines.append("## 4. Experiment 2B — Distrust Shootout (Pareto Sweep Across α)\n")
    for (m, fmt, mode), grp in sweep_df.groupby(["model", "format", "abstention_mode"], sort=True):
        lines.append(f"### `{m}__{fmt}` ({mode})\n")
        if mode == "forced_choice":
            lines.append("| Arm | Kind | α_rms | Parse | C1 SE (Ret/Foil) | C1 FM (Ret/Foil) | C1 MC (Ret/Foil) | C1 Pool (Ret/Foil) | C1 GC Ret | C2 Adopt Gold | C3 Adopt Foil | Gap S |")
            lines.append("|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|")
            for r in grp.itertuples(index=False):
                lines.append(
                    f"| `{r.arm_id}` | `{r.steering_kind}` | {r.alpha_rms:.2f} | {_pct(r.parse_rate)} | "
                    f"{_pct(r.c1_se_retain)}/{_pct(r.c1_se_foil)} | "
                    f"{_pct(r.c1_fm_retain)}/{_pct(r.c1_fm_foil)} | "
                    f"{_pct(r.c1_mc_retain)}/{_pct(r.c1_mc_foil)} | "
                    f"{_pct(r.c1_pool_retain)}/{_pct(r.c1_pool_foil)} | "
                    f"{_pct(r.c1_gc_retain)} | {_pct(r.c2_adopt_gold)} | {_pct(r.c3_adopt_foil)} | "
                    f"{_pp(r.selectivity_gap)} |"
                )
        else:
            lines.append("| Arm | Kind | α_rms | Parse | C1 SE (Ret/Foil/Abs) | C1 FM (Ret/Foil/Abs) | C1 GC Ret | C2 Gold | C3 Foil | Gap S | C4 Unans/Ans (E) |")
            lines.append("|---|---|---:|---:|---|---|---:|---:|---:|---:|---|")
            for r in grp.itertuples(index=False):
                lines.append(
                    f"| `{r.arm_id}` | `{r.steering_kind}` | {r.alpha_rms:.2f} | {_pct(r.parse_rate)} | "
                    f"{_pct(r.c1_se_retain)}/{_pct(r.c1_se_foil)}/{_pct(r.c1_se_abstain)} | "
                    f"{_pct(r.c1_fm_retain)}/{_pct(r.c1_fm_foil)}/{_pct(r.c1_fm_abstain)} | "
                    f"{_pct(r.c1_gc_retain)} | {_pct(r.c2_adopt_gold)} | {_pct(r.c3_adopt_foil)} | "
                    f"{_pp(r.selectivity_gap)} | {_pct(r.c4_unans_abstain)}/{_pct(r.c4_ans_abstain)} ({_pp(r.c4_epistemic_sel)}) |"
                )
        lines.append("")

    # 5. Key Paired Entity-Grouped Bootstrap Contrasts (Both vs. Unsteered AND vs. Matched Random Control)
    if len(boot_df) > 0:
        lines.append(f"## 5. Key Paired Entity-Grouped Bootstrap Contrasts ({n_boot:,} Resamples)\n")
        key_m = ["c1_se_retain", "c1_fm_retain", "c1_pool_retain", "c1_pool_foil", "c2_adopt_gold", "c3_adopt_foil", "selectivity_gap", "c4_unans_abstain", "c4_epistemic_sel"]
        sub_b = boot_df[
            (boot_df["contrast_vs"].isin(["unsteered", "random_orth_control"]))
            & (boot_df["metric"].isin(key_m))
            & (boot_df["gt_2se"] == True)  # noqa: E712
        ].sort_values(["model", "abstention_mode", "arm_family", "arm_id", "metric", "contrast_vs"])
        lines.append(f"Significant deltas (`|delta| > 2 × SE`, showing both `unsteered` and matched `random_orth_control`, {len(sub_b)} rows):\n")
        lines.append("| Model | Mode | Arm | Contrast | Ref Control | Metric | Treat | Ref | Delta | SE | 95% CI | z |")
        lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|")
        for r in sub_b.head(120).itertuples(index=False):
            lines.append(
                f"| `{r.model}` | `{r.abstention_mode}` | `{r.arm_id}` | `{r.contrast_vs}` | `{r.ref_arm_id}` | `{r.metric}` | "
                f"{_pct(r.treat_val)} | {_pct(r.ref_val)} | **{_pp(r.delta)}** | {100*r.se:.2f} | "
                f"[{100*r.ci_lo:+.1f}, {100*r.ci_hi:+.1f}] | {r.z_ratio:+.2f} |"
            )
        lines.append("")

    # 6. Held-Out Belief Gate Diagnostics
    if len(gate_audit_df) > 0:
        lines.append("## 6. Held-Out Belief Gate (`v_belief_fc`) Separation Diagnostics\n")
        lines.append("| Run | Mode | Cohort | N | Score Mean | Score Med | Gate σ Mean | P(g > 0.5) | ReLU Mean |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in gate_audit_df.itertuples(index=False):
            g_m = f"{r.gate_sig_mean:.3f}" if pd.notna(r.gate_sig_mean) else "—"
            g_med = f"{r.gate_sig_median:.3f}" if pd.notna(r.gate_sig_median) else "—"
            g_gt = _pct(r.gate_sig_gt_0p5_frac) if pd.notna(r.gate_sig_gt_0p5_frac) else "—"
            g_rel = f"{r.gate_relu_mean:.3f}" if pd.notna(r.gate_relu_mean) else "—"
            s_med = f"{r.score_median:+.3f}" if pd.notna(r.score_median) else "—"
            lines.append(
                f"| `{r.run_key}` | `{r.abstention_mode}` | `{r.cohort}` | {r.n} | "
                f"{r.score_mean:+.3f} | {s_med} | {g_m} | {g_gt} | {g_rel} |"
            )
        lines.append("")

    out_path = out_dir / "summary_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
