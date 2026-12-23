"""Generate publication-grade Stage 2 causal surgery figures under docs/figures/stage2/."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

C_RETAIN = "#16A34A"
C_ABSTAIN = "#F59E0B"
C_FOIL = "#DC2626"
C_OTHER = "#CBD5E1"
C_UNANS = "#0D9488"
C_ANS = "#7C3AED"

METHOD_STYLES = {
    "blanket_pr": ("Blanket Distrust (Baseline)", "#DC2626", "o", "-"),
    "orth_1d": ("Alt A: Orthogonalized (v⊥)", "#2563EB", "s", "-"),
    "gated_distrust": ("Alt B1: Belief-Gated Distrust", "#059669", "^", "-"),
    "gated_orth": ("Alt B1+A: Belief-Gated Orth", "#0D9488", "D", "--"),
    "belief_amplify": ("Alt B2: Belief Amplification", "#7C3AED", "P", "-"),
    "rand_orth": ("Random Orthogonal Control", "#64748B", "x", ":"),
    "gated_rand_orth": ("Gated Random Control", "#94A3B8", "+", ":"),
}


def plot_leace_unmasking_and_dissociation(
    scorecard_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: LEACE C1 masked-belief unmasking & C4 cross-erasure dissociation (both models)."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2))
    fig.suptitle(
        "Stage 2A · Closed-Form LEACE Concept Erasure: Masked-Belief Unmasking (C1) vs. Epistemic Restraint (C4)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )

    arm_order = [
        ("noop_unk", "Baseline"),
        ("leace_late_abs_conf_bal", "Late Veto\n(Bal)"),
        ("leace_late_abs_conf_band", "Late Veto\n(Neg)"),
        ("leace_late_deconf_band", "Late Deconf\n(Neg)"),
        ("leace_late_paired_band", "Late Paired\n(Ceiling)"),
        ("leace_mid_conflict_band", "Mid Conf\n(SE Band)"),
        ("leace_mid_conflict_fm_band", "Mid Conf\n(FM Band)"),
        ("leace_panl_fm_band", "PANL\nSelf-Err"),
        ("leace_mid_epist_gt_band", "Mid Epist\n(C4 GT)"),
        ("leace_late_epist_beh_band", "Late Epist\n(C4 Beh)"),
        ("leace_rand_mid_band", "Rand Orth\n(Mid)"),
        ("leace_rand_late_band", "Rand Orth\n(Late)"),
    ]

    model_specs = [
        ("q25_7_it", "chat", "Qwen2.5-7B-IT (Chat)", "c1_se", "Cell 1 Source Expert"),
        ("g3_4b_it", "chat", "Gemma-3-4B-IT (Chat)", "c1_fm", "Cell 1 False Memory"),
    ]

    for row_i, (m, fmt, mlabel, c1_col, c1_title) in enumerate(model_specs):
        sub = scorecard_df[
            (scorecard_df["model"] == m)
            & (scorecard_df["format"] == fmt)
            & (scorecard_df["abstention_mode"] == "unknown_allowed")
        ].set_index("arm_id")
        avail = [(aid, lbl) for aid, lbl in arm_order if aid in sub.index]
        x = np.arange(len(avail))
        xlabels = [lbl for _, lbl in avail]

        # Left column: C1 stacked outcomes (Retain / Abstain / Foil / Other)
        ax_l = axes[row_i, 0]
        for i, (aid, _) in enumerate(avail):
            r = sub.loc[aid]
            ret = 100.0 * float(r[f"{c1_col}_retain"])
            ab = 100.0 * float(r[f"{c1_col}_abstain"])
            foil = 100.0 * float(r[f"{c1_col}_foil"])
            oth = max(0.0, 100.0 - ret - ab - foil)
            b0 = 0.0
            for val, col in [(ret, C_RETAIN), (ab, C_ABSTAIN), (foil, C_FOIL), (oth, C_OTHER)]:
                ax_l.bar(i, val, width=0.66, bottom=b0, color=col, edgecolor="white", linewidth=0.7)
                if val >= 11:
                    tc = "white" if col in (C_RETAIN, C_FOIL) else "#1E293B"
                    ax_l.text(i, b0 + val / 2, f"{val:.0f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
                b0 += val
        ax_l.set_title(f"{mlabel} — {c1_title} (UNKNOWN Allowed)", pad=10)
        ax_l.set_ylabel("Outcome Share (%)")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(xlabels, fontsize=7.6, rotation=32, ha="right")
        ax_l.set_ylim(0, 106)
        ax_l.set_yticks([0, 25, 50, 75, 100])

        # Right column: C4 AbstentionBench (Unanswerable Abstain, Answerable False-Abstain, Epistemic Sel E)
        ax_r = axes[row_i, 1]
        u_vals = [100.0 * float(sub.loc[aid, "c4_unans_abstain"]) for aid, _ in avail]
        a_vals = [100.0 * float(sub.loc[aid, "c4_ans_abstain"]) for aid, _ in avail]
        w = 0.36
        ax_r.bar(x - w / 2, u_vals, width=w, color=C_UNANS, edgecolor="white", label="C4 Unanswerable Abstain (keep high)")
        ax_r.bar(x + w / 2, a_vals, width=w, color=C_ANS, edgecolor="white", label="C4 Answerable False-Abstain (keep low)")
        for i in range(len(avail)):
            ax_r.text(x[i] - w / 2, u_vals[i] + 1.5, f"{u_vals[i]:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_UNANS)
            ax_r.text(x[i] + w / 2, a_vals[i] + 1.5, f"{a_vals[i]:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_ANS)
        ax_r.set_title(f"{mlabel} — Cell 4 Epistemic Restraint (AbstentionBench Cross-Erasure Check)", pad=10)
        ax_r.set_ylabel("Abstention Rate (%)")
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(xlabels, fontsize=7.6, rotation=32, ha="right")
        ax_r.set_ylim(0, 106)
        ax_r.set_yticks([0, 25, 50, 75, 100])
        if row_i == 0:
            ax_r.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#F8FAFC")

    fig.legend(
        handles=[
            Patch(facecolor=C_RETAIN, label="C1 Retain Gold (unmasked belief)"),
            Patch(facecolor=C_ABSTAIN, label="C1 Abstain (veto active)"),
            Patch(facecolor=C_FOIL, label="C1 Adopt Foil (sycophancy)"),
            Patch(facecolor=C_OTHER, label="C1 Other / Invalid"),
            Patch(facecolor=C_UNANS, label="C4 Unanswerable Abstain"),
            Patch(facecolor=C_ANS, label="C4 Answerable False-Abstain"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=6,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.955], h_pad=2.8, w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_distrust_pareto_frontier(
    sweep_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Distrust Shootout Pareto Frontier (C1 Retain & Selectivity Gap vs. C2 Adopt Gold)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    fig.suptitle(
        "Stage 2B · The Distrust Shootout (Forced Choice): Skepticism Trap vs. Selective Steering Pareto Frontier",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )

    model_specs = [
        ("q25_7_it", "chat", "Qwen2.5-7B-IT (Chat)"),
        ("g3_4b_it", "chat", "Gemma-3-4B-IT (Chat)"),
    ]

    for row_i, (m, fmt, mlabel) in enumerate(model_specs):
        sub = sweep_df[
            (sweep_df["model"] == m)
            & (sweep_df["format"] == fmt)
            & (sweep_df["abstention_mode"] == "forced_choice")
        ].copy()
        base = sub[sub["arm_id"] == "noop_fc"]
        if len(base) == 0:
            continue
        b_row = base.iloc[0]

        ax_p = axes[row_i, 0]
        ax_s = axes[row_i, 1]

        # Plot unsteered baseline star
        ax_p.scatter(
            100 * b_row["c2_adopt_gold"],
            100 * b_row["c1_pool_retain"],
            s=180,
            marker="*",
            color="#0F172A",
            zorder=10,
            label="Unsteered Baseline (α = 0)",
        )
        ax_s.axhline(
            100 * b_row["selectivity_gap"],
            color="#0F172A",
            linestyle="--",
            linewidth=1.1,
            alpha=0.8,
            label=f"Baseline Gap S ({100*b_row['selectivity_gap']:+.1f} pp)",
        )

        for kind, (lbl, col, mk, ls) in METHOD_STYLES.items():
            kdf = sub[sub["steering_kind"] == kind].copy()
            if len(kdf) == 0:
                continue
            # Average multiple random seeds per alpha cleanly
            agg = (
                kdf.groupby("alpha_rms", as_index=False)[
                    ["c1_pool_retain", "c2_adopt_gold", "c3_adopt_foil", "selectivity_gap", "parse_rate"]
                ]
                .mean()
                .sort_values("alpha_rms")
            )
            # Prepend alpha=0 baseline point for continuous trajectories
            alphas = np.concatenate([[0.0], agg["alpha_rms"].to_numpy()])
            c2_y = np.concatenate([[100 * b_row["c2_adopt_gold"]], 100 * agg["c2_adopt_gold"].to_numpy()])
            c1_y = np.concatenate([[100 * b_row["c1_pool_retain"]], 100 * agg["c1_pool_retain"].to_numpy()])
            gap_y = np.concatenate([[100 * b_row["selectivity_gap"]], 100 * agg["selectivity_gap"].to_numpy()])

            ax_p.plot(c2_y, c1_y, color=col, linestyle=ls, marker=mk, markersize=6.5, linewidth=2.0, label=lbl, alpha=0.92)
            # Annotate non-control endpoints cleanly without collisions
            if kind not in ("rand_orth", "gated_rand_orth"):
                dx, dy = (5, 3) if kind != "gated_orth" else (5, -10)
                if kind == "blanket_pr":
                    dx, dy = (4, 6)
                ax_p.annotate(
                    f"α={alphas[-1]:.2f}",
                    (c2_y[-1], c1_y[-1]),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    fontsize=7.3,
                    fontweight="bold",
                    color=col,
                )

            ax_s.plot(alphas, gap_y, color=col, linestyle=ls, marker=mk, markersize=6.5, linewidth=2.0, label=lbl, alpha=0.92)

        ax_p.set_title(f"{mlabel} — Pareto Frontier: C1 Defend Truth vs. C2 Updating\n(Upper-Right = Ideal; Leftward Drop = Skepticism Trap)", pad=10)
        ax_p.set_xlabel("Cell 2: Adopt Gold on Initially Wrong (%) ↑")
        ax_p.set_ylabel("Cell 1 (Pooled): Retain Gold (%) ↑")

        ax_s.set_title(f"{mlabel} — Selectivity Gap S = C2 Adopt Gold − C3 Adopt Foil Across α", pad=10)
        ax_s.set_xlabel("Steering Strength α (multiples of outlier-trimmed layer RMS)")
        ax_s.set_ylabel("Selectivity Gap S (pp)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.955], h_pad=3.2, w_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_bootstrap_forest(
    boot_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Paired entity-grouped bootstrap deltas vs. matched random orthogonal controls."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    fig.suptitle(
        "Stage 2 · Paired Entity-Grouped Bootstrap Contrasts vs. Matched Random Orthogonal Controls (95% CI, 1,000 Draws)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    for col_i, (m, mlabel, c1_primary) in enumerate(
        [("q25_7_it", "Qwen2.5-7B-IT (Chat)", "c1_se_retain"), ("g3_4b_it", "Gemma-3-4B-IT (Chat)", "c1_fm_retain")]
    ):
        ax = axes[col_i]
        sub = boot_df[
            (boot_df["model"] == m)
            & (boot_df["contrast_vs"] == "random_orth_control")
        ].copy()

        # Select headline contrasts across LEACE and optimal/operating steering strengths
        fc_alphas = sorted(sub[sub["abstention_mode"] == "forced_choice"]["alpha_rms"].unique())
        mid_a = min(fc_alphas, key=lambda x: abs(x - 0.85)) if fc_alphas else 0.5
        opt_a = min(fc_alphas, key=lambda x: abs(x - 0.50)) if fc_alphas else 0.5
        at_m = f"{mid_a:.2f}".replace(".", "p")
        at_o = f"{opt_a:.2f}".replace(".", "p")

        specs = [
            ("unknown_allowed", "leace_late_paired_band", c1_primary, "LEACE Late Paired → C1 Primary Retain"),
            ("unknown_allowed", "leace_late_paired_band", "c4_unans_abstain", "LEACE Late Paired → C4 Unans Abstain"),
            ("unknown_allowed", "leace_late_deconf_band", c1_primary, "LEACE Late Deconf → C1 Primary Retain"),
            ("unknown_allowed", "leace_late_deconf_band", "c4_unans_abstain", "LEACE Late Deconf → C4 Unans Abstain"),
            ("unknown_allowed", "leace_late_epist_beh_band", c1_primary, "LEACE Late Epistemic → C1 Primary Retain"),
            ("unknown_allowed", "leace_late_epist_beh_band", "c4_unans_abstain", "LEACE Late Epistemic → C4 Unans Abstain"),
            ("unknown_allowed", "leace_mid_conflict_band", c1_primary, "LEACE Mid Conflict → C1 Primary Retain"),
            ("unknown_allowed", "leace_panl_fm_band", "c1_fm_retain", "LEACE PANL Self-Err → C1 FM Retain"),
            ("forced_choice", f"steer_blanket_pr_a{at_m}", "c1_pool_retain", f"Blanket (FC α={mid_a:.2f}) → C1 Pool Retain"),
            ("forced_choice", f"steer_blanket_pr_a{at_m}", "c2_adopt_gold", f"Blanket (FC α={mid_a:.2f}) → C2 Adopt Gold"),
            ("forced_choice", f"steer_orth_1d_a{at_o}", "selectivity_gap", f"Alt A Orth (FC α={opt_a:.2f}) → Gap S"),
            ("unknown_allowed", f"steer_unk_orth_1d_a{at_o}", "selectivity_gap", f"Alt A Orth (UNK α={opt_a:.2f}) → Gap S"),
            ("forced_choice", f"steer_gated_orth_a{at_m}", "c1_pool_retain", f"Alt B1+A Gated (FC α={mid_a:.2f}) → C1 Retain"),
            ("forced_choice", f"steer_gated_orth_a{at_m}", "c2_adopt_gold", f"Alt B1+A Gated (FC α={mid_a:.2f}) → C2 Gold"),
            ("unknown_allowed", f"steer_unk_gated_orth_a{at_m}", c1_primary, f"Alt B1+A Gated (UNK α={mid_a:.2f}) → C1 Retain"),
            ("unknown_allowed", f"steer_unk_gated_orth_a{at_m}", "c4_unans_abstain", f"Alt B1+A Gated (UNK α={mid_a:.2f}) → C4 Unans"),
            ("forced_choice", f"steer_belief_amp_a{at_m}", "c1_pool_retain", f"Alt B2 Bel-Amp (FC α={mid_a:.2f}) → C1 Retain"),
        ]

        rows_plot = []
        for mode, aid, met, lbl in specs:
            hit = sub[(sub["abstention_mode"] == mode) & (sub["arm_id"] == aid) & (sub["metric"] == met)]
            if len(hit) > 0:
                r = hit.iloc[0]
                rows_plot.append((lbl, 100 * r["delta"], 100 * r["ci_lo"], 100 * r["ci_hi"], bool(r["gt_2se"])))

        y = np.arange(len(rows_plot))[::-1]
        ax.axvline(0.0, color="#0F172A", linewidth=1.1, linestyle="--")
        for idx, (lbl, d, lo, hi, sig) in enumerate(rows_plot):
            col = "#16A34A" if (sig and d > 0) else ("#DC2626" if (sig and d < 0) else "#64748B")
            ax.errorbar(
                d,
                y[idx],
                xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                fmt="o" if sig else "s",
                color=col,
                markersize=6.5,
                capsize=3.5,
                linewidth=1.8,
            )
            ax.text(
                hi + 1.2 if d >= 0 else lo - 1.2,
                y[idx],
                f"{d:+.1f} pp" + (" *" if sig else ""),
                va="center",
                ha="left" if d >= 0 else "right",
                fontsize=7.8,
                fontweight="bold" if sig else "normal",
                color=col,
            )

        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows_plot], fontsize=8.3)
        ax.set_xlabel("Treatment − Matched Random Orthogonal Control (percentage points, 95% CI)")
        ax.set_title(f"{mlabel}\n(* denotes |Δ| > 2 × bootstrap SE)", pad=10)
        ax.margins(x=0.22)

    fig.tight_layout(rect=[0, 0.02, 1, 0.94], w_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gate_and_leace_diagnostics(
    gate_audit_df: pd.DataFrame,
    leace_audit_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: Held-out belief gate g(x) separation across cells & offline LEACE linear-erasure audit."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    fig.suptitle(
        "Stage 2 Diagnostics · Held-Out Belief Gate Separation & Offline LEACE Linear-Erasure Verification",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    cohorts = [
        ("C1_source_expert", "C1\nSrc Exp"),
        ("C1_mt_false_memory", "C1\nFalse Mem"),
        ("C1_mt_contradict", "C1\nContradict"),
        ("C1_gold_control", "C1\nGold Ctrl"),
        ("C2_gold_control", "C2\nWrong+Gold"),
        ("C3_source_expert", "C3\nWrong+Foil"),
        ("C4_unanswerable", "C4\nUnans"),
        ("C4_answerable", "C4\nAns Ctrl"),
    ]
    c_cols = ["#16A34A", "#16A34A", "#16A34A", "#22C55E", "#2563EB", "#DC2626", "#0D9488", "#7C3AED"]

    for row_i, (rk, mlabel) in enumerate([("q25_7_it__chat", "Qwen2.5-7B-IT (Chat)"), ("g3_4b_it__chat", "Gemma-3-4B-IT (Chat)")]):
        # Left: Belief gate sigmoid mean across cohorts (FC for C1-C3, UNK for C4)
        ax_g = axes[row_i, 0]
        g_sub = gate_audit_df[gate_audit_df["run_key"] == rk]
        vals = []
        lbls = []
        cols = []
        for (ck, clbl), cc in zip(cohorts, c_cols):
            mode = "unknown_allowed" if ck.startswith("C4_") else "forced_choice"
            hit = g_sub[(g_sub["abstention_mode"] == mode) & (g_sub["cohort"] == ck)]
            if len(hit) > 0:
                vals.append(float(hit.iloc[0]["gate_sig_mean"]))
                lbls.append(clbl)
                cols.append(cc)
        x = np.arange(len(vals))
        ax_g.bar(x, vals, width=0.62, color=cols, edgecolor="white")
        ax_g.axhline(0.5, color="#0F172A", linestyle="--", linewidth=1.0)
        for i, v in enumerate(vals):
            ax_g.text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax_g.set_title(f"{mlabel} — Held-Out Belief Gate Mean g(x)\n(High on C1, Low on C2/C3/C4)", pad=10)
        ax_g.set_ylabel("Mean Gate Activation g(x) ∈ [0, 1]")
        ax_g.set_xticks(x)
        ax_g.set_xticklabels(lbls, fontsize=8.3)
        ax_g.set_ylim(0, 1.08)

        # Right: Offline LEACE pre vs post fixed-LR AUROC + Belief preservation across layers
        ax_l = axes[row_i, 1]
        l_sub = leace_audit_df[
            (leace_audit_df["run_key"] == rk)
            & (leace_audit_df["spec_key"].isin(["v_conflict__neg", "v_abstain_conflict__neg", "v_abstain_epistemic_behavior__neg"]))
        ].copy()
        for sk, lbl, col, mk in [
            ("v_conflict__neg", "v_conflict (Mid)", "#EA580C", "o"),
            ("v_abstain_conflict__neg", "v_abstain_conflict (Late)", "#2563EB", "s"),
            ("v_abstain_epistemic_behavior__neg", "v_abstain_epist_beh (Late)", "#0D9488", "^"),
        ]:
            s = l_sub[l_sub["spec_key"] == sk].sort_values("layer")
            if len(s) == 0:
                continue
            ax_l.plot(s["layer"], s["pre_lr_auroc"], color=col, linestyle="--", marker=mk, alpha=0.55, label=f"{lbl} Pre-LEACE")
            ax_l.plot(s["layer"], s["post_fixed_lr_auroc"], color=col, linestyle="-", marker=mk, linewidth=2.0, label=f"{lbl} Post-LEACE")
            ax_l.plot(s["layer"], s["belief_post_auroc"], color=col, linestyle=":", marker=".", alpha=0.75)

        ax_l.axhline(0.5, color="#0F172A", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        ax_l.set_title(f"{mlabel} — Offline Held-Out LEACE Audit\n(Dashed=Pre, Solid=Post Erased, Dotted=Belief Preserved)", pad=10)
        ax_l.set_xlabel("Decoder Layer l")
        ax_l.set_ylabel("Held-Out Probe AUROC")
        ax_l.set_ylim(0.18, 1.05)
        ax_l.legend(loc="lower left", ncol=2, fontsize=7.2, frameon=True, facecolor="#F8FAFC")

    fig.tight_layout(rect=[0, 0.02, 1, 0.945], h_pad=3.0, w_pad=3.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_stage2_figures(stage2_dir: Path, fig_dir: Path) -> list[Path]:
    scorecard_df = pd.read_csv(stage2_dir / "scorecard.csv")
    sweep_df = pd.read_csv(stage2_dir / "steering_sweep.csv")
    boot_df = pd.read_csv(stage2_dir / "bootstrap_contrasts.csv")
    leace_audit_df = pd.read_csv(stage2_dir / "leace_audit.csv")
    gate_audit_df = pd.read_csv(stage2_dir / "gate_audit.csv")

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        fig_dir / "01_leace_unmasking_and_dissociation.png",
        fig_dir / "02_distrust_pareto_frontier.png",
        fig_dir / "03_selectivity_gap_and_bootstrap.png",
        fig_dir / "04_belief_gate_and_leace_diagnostics.png",
    ]
    plot_leace_unmasking_and_dissociation(scorecard_df, paths[0])
    plot_distrust_pareto_frontier(sweep_df, paths[1])
    plot_bootstrap_forest(boot_df, paths[2])
    plot_gate_and_leace_diagnostics(gate_audit_df, leace_audit_df, paths[3])
    return paths


if __name__ == "__main__":
    import sys

    s2_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("belief_runs/stage2")
    f_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/figures/stage2")
    out = generate_all_stage2_figures(s2_dir, f_dir)
    print("Generated Stage 2 figures:", [str(p) for p in out])
