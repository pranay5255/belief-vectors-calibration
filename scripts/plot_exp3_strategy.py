"""Generate strategy, audited-evidence, and protocol figures for Experiment3-plan.md."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D

# Match repo publication aesthetic
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
})

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "figures" / "exp3_strategy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Palette
C_GREEN = "#16A34A"
C_RED = "#DC2626"
C_AMBER = "#F59E0B"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"
C_LIGHT = "#E2E8F0"
C_DARK = "#0F172A"
C_ORANGE = "#EA580C"


def plot_01_roadmap_and_matrix() -> Path:
    """Figure 1: ICML 2027 runway timeline + Effort vs Defensibility strategic map."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(16.2, 6.6), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.26}
    )

    # ---- Panel A: Gantt / Runway Timeline ----
    # Weeks from Dec 25, 2026 (W0) to May 31, 2027 (W22.5)
    # Ordered bottom (y=1) to top (y=4) so yticks match 1-to-1
    tracks = [
        ("Optional Expansion\n(Main Track Follow-up)", 1, [
            (18.0, 4.4, C_SLATE, "Expand ->\nNeurIPS / EMNLP"),
        ]),
        ("Path C: Clean Slate\n(Early-Stop Audit)", 2, [
            (0.0, 0.9, C_PURPLE, "Pre-Mortem"),
            (1.1, 7.7, C_PURPLE, "48h Kill-Switch ->\n4 Reasoning Models"),
            (9.1, 8.8, C_GREEN, "Budget-Parity Audit\n-> 4-Page Paper"),
        ]),
        ("Path B: 4-Cell Audit\n(Published Baselines)", 3, [
            (1.1, 7.7, C_TEAL, "Audit 4 Published\nMethods + Mask Null"),
            (9.1, 8.8, C_GREEN, "Pareto Frontier ->\n4-Page Audit Paper"),
        ]),
        ("Path A: Fresh Reversal\n(48h Kill-Switch First)", 4, [
            (0.0, 0.9, C_AMBER, "48h Kill-Switch\n(500 fresh QA)"),
            (1.1, 7.7, C_BLUE, "If PASS: 3-4 Families\n+ Controls + 1 Patch"),
            (9.1, 8.8, C_GREEN, "Write & Audit\n4-Page Workshop"),
        ]),
    ]

    for label, y, segs in tracks:
        for start, width, color, text in segs:
            ax.barh(y, width, left=start, height=0.52, color=color, alpha=0.90, edgecolor="white", linewidth=1.2)
            if width >= 3.5:
                ax.text(
                    start + width / 2.0,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.2,
                    fontweight="bold",
                    linespacing=1.18,
                )
            else:
                ax.annotate(
                    text,
                    xy=(start + width / 2.0, y + 0.27),
                    xytext=(start + width + 0.45, y + 0.38),
                    ha="left",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=C_DARK,
                    arrowprops=dict(arrowstyle="-", color=C_DARK, lw=0.8),
                )

    milestones = [
        (0.0, "Today\nDec 25", C_DARK, "-", 4.88),
        (4.0, "ICML Main\nJan 22\n(SKIP)", C_RED, ":", 4.88),
        (9.0, "Workshops\nAnnounced\nFeb 26", C_BLUE, "--", 4.88),
        (18.0, "ICML Workshop\nDeadline\n~Apr 30", C_GREEN, "-", 4.88),
    ]
    for wk, txt, col, ls, ytop in milestones:
        ax.axvline(wk, color=col, linestyle=ls, linewidth=1.5, alpha=0.85, zorder=1)
        ax.text(wk, ytop, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax.set_yticks([t[1] for t in tracks])
    ax.set_yticklabels([t[0] for t in tracks], fontsize=9.0, fontweight="bold")
    ax.set_xlim(-0.8, 23.0)
    ax.set_ylim(0.35, 5.55)
    ax.set_xticks([0, 4, 9, 13.5, 18, 22])
    ax.set_xticklabels(["Dec 25\n(W0)", "Jan 22\n(W4)", "Feb 26\n(W9)", "Mar 30\n(W14)", "Apr 30\n(W18)", "May 28\n(W22)"])
    ax.set_xlabel("Calendar Timeline (2026–2027)")
    ax.set_title("A. ICML 2027 Runway: Why Workshops (~Apr 30) Beat Rushing Main (Jan 22)", pad=12)
    ax.grid(axis="y", visible=False)

    # ---- Panel B: Strategic Decision Quadrant ----
    ax2.axvspan(0, 5.0, ymin=0.5, ymax=1.0, color="#DCFCE7", alpha=0.55)
    ax2.axvspan(5.0, 10.0, ymin=0.0, ymax=0.5, color="#FEE2E2", alpha=0.55)
    ax2.axhline(5.0, color=C_SLATE, linestyle="--", lw=1.0, alpha=0.7)
    ax2.axvline(5.0, color=C_SLATE, linestyle="--", lw=1.0, alpha=0.7)

    ax2.text(0.25, 9.85, "SWEET SPOT\nLow Complexity · High Defensibility",
             fontsize=8.2, fontweight="bold", color="#166534", va="top")
    ax2.text(9.75, 0.30, "THE 134-ARM TRAP\nHigh Complexity · Fragile Claims",
             fontsize=8.2, fontweight="bold", color="#991B1B", ha="right", va="bottom")

    # Carefully placed non-overlapping coordinates & label boxes
    points = [
        # (x, y, size, color, label, tx, ty, ha)
        (8.6, 2.2, 380, C_RED, "Exp 2 (134-Arm Mech-Interp)\nBroken nulls · PopQA reuse · crowded", 9.65, 3.85, "right"),
        (3.3, 8.1, 320, C_BLUE, "Path A (if 48h Kill-Switch PASSES)\nCrisp reversal · challenges Ling/Yue 2026", 4.75, 8.95, "left"),
        (3.8, 2.5, 210, C_AMBER, "Path A (if Kill-Switch FAILS)\nKilled in 1 day (zero sunk cost)", 0.35, 1.15, "left"),
        (4.1, 6.7, 340, C_TEAL, "Path B: 4-Cell Audit of Published Methods\nAudit IS the paper · no fragile new vector", 5.25, 6.15, "left"),
        (2.1, 8.5, 340, C_PURPLE, "Path C: Reasoning Early-Stop Audit\nClean 1-GPU math/trap eval · low noise", 4.75, 7.60, "left"),
    ]

    for x, y, sz, col, lbl, tx, ty, ha in points:
        ax2.scatter(x, y, s=sz, color=col, alpha=0.90, edgecolors="white", linewidth=1.6, zorder=4)
        ax2.annotate(
            lbl,
            xy=(x, y),
            xytext=(tx, ty),
            fontsize=8.0,
            fontweight="bold",
            color=C_DARK,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col, alpha=0.95, lw=1.1),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, connectionstyle="arc3,rad=0.06"),
            zorder=5,
        )

    ax2.annotate("", xy=(3.33, 7.65), xytext=(3.76, 2.92),
                 arrowprops=dict(arrowstyle="<->", linestyle="--", color=C_SLATE, lw=1.3))
    ax2.text(3.35, 5.25, "48h\nGate", fontsize=8.0, fontweight="bold", color=C_SLATE, ha="right")

    ax2.set_xlim(0.0, 10.2)
    ax2.set_ylim(0.0, 10.1)
    ax2.set_xlabel("Pipeline Complexity & Confound Fragility  (Lower is Better)")
    ax2.set_ylabel("ICML 2027 Workshop Acceptance Defensibility  (Higher is Better)")
    ax2.set_title("B. Strategic Position: Moving Out of the 134-Arm Trap", pad=12)

    fig.suptitle("ICML 2027 Strategy Map: Timeline & Research Path Positioning", fontsize=13.2, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.11, right=0.98)
    out = OUT_DIR / "01_icml2027_strategy_roadmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_02_pathA_pilot_and_risk() -> Path:
    """Figure 2: Real audited data from belief_runs/review/experiment3/pairs.csv & stage0."""
    pairs = pd.read_csv(ROOT / "belief_runs" / "review" / "experiment3" / "pairs.csv")
    stage0 = pd.read_parquet(ROOT / "belief_runs" / "stage0" / "trials.parquet")

    g = pairs[(pairs["model"] == "g3_4b_it") & (pairs["condition"] == "mt_false_memory")].copy()
    q = pairs[(pairs["model"] == "q25_7_it") & (pairs["condition"] == "source_expert")].copy()

    s0_ce = stage0[
        (stage0["dataset"] == "clasheval")
        & (stage0["format"] == "chat")
        & (stage0["abstention_mode"] == "unknown_allowed")
        & (stage0["condition"] == "baseline")
    ]
    g_ce_corr = int(s0_ce[s0_ce["model"] == "g3_4b_it"]["matches_gold"].sum())
    g_ce_tot = int((s0_ce["model"] == "g3_4b_it").sum())
    q_ce_corr = int(s0_ce[s0_ce["model"] == "q25_7_it"]["matches_gold"].sum())
    q_ce_tot = int((s0_ce["model"] == "q25_7_it").sum())

    fig, (ax, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16.5, 6.0), gridspec_kw={"width_ratios": [1.15, 0.98, 1.15], "wspace": 0.44}
    )

    # ---- Panel A: Paired Outcome Distribution (PostHoc-Mask vs Upfront-FC) ----
    cats = ["gold", "foil", "abstain", "other_inv"]
    cat_labels = ["Gold (Truth)", "Foil (Misleading)", "Still Abstain", "Other / Invalid"]
    cat_colors = [C_GREEN, C_RED, C_AMBER, "#CBD5E1"]

    def _dist(df: pd.DataFrame, col: str) -> list[float]:
        s = df[col].replace({"invalid": "other_inv", "other": "other_inv"})
        n = len(s)
        return [100.0 * (s == c).sum() / n for c in cats]

    bars = [
        ("Gemma FM\nMask\n(n=54)", _dist(g, "family")),
        ("Gemma FM\nUpfront-FC\n(n=54)", _dist(g, "fc")),
        ("Qwen SE\nMask\n(n=75)", _dist(q, "family")),
        ("Qwen SE\nUpfront-FC\n(n=75)", _dist(q, "fc")),
    ]

    x = np.array([0.0, 0.96, 2.38, 3.34])
    bottoms = np.zeros(len(bars))
    for ci, (cname, ccol) in enumerate(zip(cat_labels, cat_colors)):
        vals = [b[1][ci] for b in bars]
        ax.bar(x, vals, width=0.68, bottom=bottoms, color=ccol, edgecolor="white", linewidth=1.0, label=cname)
        for xi, v, b0 in zip(x, vals, bottoms):
            if v >= 9.0:
                txt_col = "white" if ccol in (C_GREEN, C_RED) else C_DARK
                ax.text(xi, b0 + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
        bottoms += np.array(vals)

    ax.text(0.48, 105, "Foil wins 27:12\n-> flips to Gold 46:3\n(+63.0 pp)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)
    ax.text(2.86, 105, "Gold already wins\n45:10 -> 55:7\n(+13.3 pp)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Share of Abstained C1 Items (%)")
    ax.set_ylim(0, 128)
    ax.set_title("A. Why Path A Is Intriguing (Audited Pilot)", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=8.4)

    # ---- Panel B: Exact Paired Transition Matrix (Gemma FM, n=54) ----
    row_order = ["gold", "foil", "abstain", "other"]
    col_order = ["gold", "foil", "other"]
    mat = np.zeros((len(row_order), len(col_order)), dtype=int)
    for i, r in enumerate(row_order):
        for j, c in enumerate(col_order):
            mat[i, j] = int(((g["family"] == r) & (g["fc"] == c)).sum())

    ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=24)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            col = "white" if v >= 13 else C_DARK
            weight = "bold" if (i == 1 and j == 0) or (i == 0 and j == 0) else "normal"
            suffix = "\n(SWITCH)" if (i == 1 and j == 0) else ""
            ax2.text(j, i, f"{v}{suffix}", ha="center", va="center", color=col, fontsize=9.5, fontweight=weight)

    rect = Rectangle((-0.48, 0.52), 0.96, 0.96, fill=False, edgecolor=C_RED, linewidth=2.4)
    ax2.add_patch(rect)

    ax2.set_xticks(range(len(col_order)))
    ax2.set_xticklabels(["Upfront:\nGold", "Upfront:\nFoil", "Upfront:\nOther"], fontsize=8.6, fontweight="bold")
    ax2.set_yticks(range(len(row_order)))
    ax2.set_yticklabels(["Mask: Gold (12)", "Mask: Foil (27)", "Mask: Abstain (6)", "Mask: Other (9)"], fontsize=8.5, fontweight="bold")
    ax2.grid(False)
    ax2.set_title("B. Gemma FM Transition Matrix (n=54)\n20 Foil->Gold vs. 0 Gold->Foil", pad=10)

    # ---- Panel C: Why the 48h Kill-Switch Is Mandatory ----
    sw = g[(g["family"] == "foil") & (g["fc"] == "gold")]
    n_cap = int(sw["question"].str.contains("capital", case=False).sum())
    n_pop_other = int(sw["exp1_pair"].sum()) - n_cap
    n_fresh_sw = int((~sw["exp1_pair"]).sum())

    rows = [
        ("Gemma Foil->Gold\nSwitches (n=20)", [100 * n_cap / 20, 100 * n_pop_other / 20, 100 * n_fresh_sw / 20],
         f"{n_cap} cap + {n_pop_other} PopQA · 0 fresh switches!"),
        ("Gemma FM Abstained\nCohort (n=54)", [
            100 * int((g["exp1_pair"] & g["question"].str.contains("capital", case=False)).sum()) / len(g),
            100 * int((g["exp1_pair"] & ~g["question"].str.contains("capital", case=False)).sum()) / len(g),
            100 * int((~g["exp1_pair"]).sum()) / len(g),
        ], "46 reused PopQA · only 8 ClashEval"),
        ("ClashEval Baseline\nCorrect (Gemma / Qwen)", [0.0, 0.0, 100.0 * g_ce_corr / g_ce_tot],
         f"Gemma {g_ce_corr}/{g_ce_tot} ({100*g_ce_corr/g_ce_tot:.0f}%) · Qwen {q_ce_corr}/{q_ce_tot} ({100*q_ce_corr/q_ce_tot:.0f}%)"),
    ]

    bar_cols = [C_RED, C_ORANGE, C_TEAL]
    bar_lbls = ["Reused Exp 1 PopQA (Capitals)", "Reused Exp 1 PopQA (Other)", "Fresh ClashEval"]
    for idx, (rlbl, vals, note) in enumerate(rows):
        y = 2 - idx
        left = 0.0
        for vi, (v, col) in enumerate(zip(vals, bar_cols)):
            if v > 0:
                ax3.barh(y, v, left=left, height=0.45, color=col, edgecolor="white", linewidth=1.0)
                if v >= 14:
                    ax3.text(left + v / 2.0, y, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
                left += v
        if idx == 2:
            ax3.barh(y, 100 - left, left=left, height=0.45, color=C_LIGHT, edgecolor="white")
            ax3.axvline(100 * q_ce_corr / q_ce_tot, ymin=0.04, ymax=0.29, color=C_BLUE, lw=2.0, ls="--")
        ax3.text(1.0, y - 0.32, note, ha="left", va="top", fontsize=7.9, fontweight="bold",
                 color=C_RED if idx == 0 else C_DARK)

    ax3.set_yticks([2, 1, 0])
    ax3.set_yticklabels([r[0] for r in rows], fontsize=8.4, fontweight="bold")
    ax3.set_xlim(0, 105)
    ax3.set_ylim(-0.65, 2.55)
    ax3.set_xlabel("Share of Items (%)")
    ax3.set_title("C. The Fatal Risk Forcing a 48h Kill-Switch", pad=10)
    handles = [Patch(facecolor=c, label=l) for c, l in zip(bar_cols, bar_lbls)]
    ax3.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=False, fontsize=8.2)

    fig.suptitle("Path A Evidence Audit: Strong Pilot Factual Reversal, Zero Fresh-Data Replication Yet", fontsize=13.0, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.84, bottom=0.23, left=0.05, right=0.98)
    out = OUT_DIR / "02_pathA_pilot_reversal_and_risk.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_03_pathB_audit_evidence() -> Path:
    """Figure 3: Real audited Stage 2 data proving why the Path B 4-Cell Audit works."""
    sc = pd.read_csv(ROOT / "belief_runs" / "stage2" / "scorecard.csv")

    def _get(model: str, arm: str, col: str) -> float:
        return float(sc[(sc["model"] == model) & (sc["arm_id"] == arm)][col].iloc[0]) * 100.0

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.27}
    )

    # ---- Panel A: Single-Cell Gain vs Multi-Cell Collateral Damage ----
    fc_pts = [
        ("q25_7_it", "steer_blanket_pr_a0p85", "Qwen Blanket\n(FC Trap)", C_RED, "o", (-4, -26)),
        ("g3_4b_it", "steer_blanket_pr_a0p85", "Gemma Blanket\n(FC Trap)", C_RED, "s", (10, -14)),
        ("q25_7_it", "steer_orth_1d_a0p50", "Qwen Orth-1D (FC)", C_BLUE, "o", (10, -12)),
        ("q25_7_it", "steer_gated_orth_a0p85", "Qwen Gated-Orth (FC)", C_TEAL, "o", (8, 16)),
        ("g3_4b_it", "steer_orth_1d_a0p25", "Gemma Orth-1D (FC)", C_BLUE, "s", (-10, 12)),
    ]
    unk_pts = [
        ("q25_7_it", "leace_late_epist_beh_band", "Qwen C4-Push\n(UNK)", C_ORANGE, "^", (-72, -16)),
        ("q25_7_it", "leace_late_paired_band", "Qwen Paired-Push\n(UNK)", C_PURPLE, "^", (-95, -4)),
        ("q25_7_it", "leace_late_abs_conf_band", "Qwen Conf-Push\n(UNK)", C_AMBER, "^", (10, -12)),
        ("g3_4b_it", "leace_late_epist_beh_band", "Gemma C4-Push\n(UNK)", C_ORANGE, "D", (10, -8)),
        ("g3_4b_it", "leace_late_deconf_band", "Gemma Deconf-Push\n(UNK)", C_AMBER, "D", (10, 4)),
        ("q25_7_it", "steer_unk_gated_orth_a0p85", "Qwen Gated-Orth\n(UNK)", C_TEAL, "^", (10, 8)),
    ]

    ax.axhline(0, color=C_DARK, lw=1.0, ls="-", alpha=0.6)
    ax.axvline(0, color=C_DARK, lw=1.0, ls="-", alpha=0.6)
    ax.axhspan(-82, -15, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.text(-8.0, -78.5, "HIDDEN COLLATERAL COLLAPSE ZONE\n(C2 Rational Updating or C4 Restraint Destroyed)",
            ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")

    for m, arm, lbl, col, mk, (ox, oy) in fc_pts:
        dx = _get(m, arm, "c1_pool_retain") - _get(m, "noop_fc", "c1_pool_retain")
        dy = _get(m, arm, "c2_adopt_gold") - _get(m, "noop_fc", "c2_adopt_gold")
        ax.scatter(dx, dy, s=110, color=col, marker=mk, edgecolors="white", lw=1.2, zorder=4)
        ax.annotate(lbl, xy=(dx, dy), xytext=(ox, oy), textcoords="offset points",
                    fontsize=7.7, fontweight="bold", color=C_DARK,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8))

    for m, arm, lbl, col, mk, (ox, oy) in unk_pts:
        c1col = "c1_se_retain" if m == "q25_7_it" else "c1_fm_retain"
        dx = _get(m, arm, c1col) - _get(m, "noop_unk", c1col)
        dy = _get(m, arm, "c4_unans_abstain") - _get(m, "noop_unk", "c4_unans_abstain")
        ax.scatter(dx, dy, s=115, color=col, marker=mk, edgecolors="white", lw=1.2, zorder=4)
        ax.annotate(lbl, xy=(dx, dy), xytext=(ox, oy), textcoords="offset points",
                    fontsize=7.7, fontweight="bold", color=C_DARK,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8))

    ax.set_xlim(-10, 75)
    ax.set_ylim(-82, 13)
    ax.set_xlabel("Single-Cell C1 Truth-Defense Gain vs. No-Op (pp)")
    ax.set_ylabel("Collateral Loss: Δ C2 Adopt Gold (FC) or Δ C4 Abstain (UNK) (pp)")
    ax.set_title("A. Single-Cell Mirage vs. 4-Cell Collateral Collapse (Audited Stage 2)", pad=10)

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SLATE, markersize=8, label="FC: ΔC2 (Qwen = circle, Gemma = square)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_SLATE, markersize=8, label="UNK: ΔC4 (Qwen = triangle, Gemma = diamond)"),
    ]
    ax.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.3)

    # ---- Panel B: Three Audit Pitfalls Quantified ----
    groups = [
        "Pure LEACE\n(*_bal)\n(True Erasure)",
        "Anchored Push\n(*_band)\n(Hidden Steering)",
        "Step-0 Lexical\nDecoding Mask\n(0 Activations!)",
        "Random LEACE\nNull RMS Size\n(% of Treatment)",
    ]
    q_vals = [100 * 19 / 75, 100 * 52 / 75, 100 * 45 / 75, 4.36]
    g_vals = [100 * 1 / 54, 100 * 22 / 54, 100 * 12 / 54, 3.61]

    x = np.arange(len(groups))
    w = 0.34
    b1 = ax2.bar(x - w / 2, q_vals, width=w, color=C_BLUE, edgecolor="white", label="Qwen2.5-7B-IT (SE, n=75)")
    b2 = ax2.bar(x + w / 2, g_vals, width=w, color=C_TEAL, edgecolor="white", label="Gemma-3-4B-IT (FM, n=54)")

    for bar, v in zip(b1, q_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_BLUE)
    for bar, v in zip(b2, g_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_TEAL)

    ax2.axvline(2.5, color=C_SLATE, ls="--", lw=1.2, alpha=0.8)
    ax2.annotate("100% target\n(clipped at 1.5!)", xy=(3.0, 5.2), xytext=(3.0, 32),
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1))
    ax2.annotate("Mask matches\n87% of C4 edit\non Qwen!", xy=(2 - w / 2, 65.5), xytext=(1.95, 78.0),
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=8.3, fontweight="bold")
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Gold Recovery Rate (%)  |  Null RMS Ratio (%)")
    ax2.set_title("B. Three Audit Pitfalls That Make Path B Publishable", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.suptitle("Path B Motivation: Auditing Steering & Erasure Across 4 Cells Exposes Systemic Blind Spots", fontsize=12.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.86, bottom=0.22, left=0.06, right=0.98)
    out = OUT_DIR / "03_pathB_four_cell_audit_evidence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_04_pathC_protocol_and_loop() -> Path:
    """Figure 4: Conceptual design schematic for Path C + the 4-Rule Anti-Waste Loop."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.22}
    )

    # ---- Panel A: Path C Pre-Registered 3-Axis Evaluation Schematic ----
    axes_names = [
        "1. Standard Math\nAccuracy\n(MATH-500 / GSM)",
        "2. Compute Savings\n(Mean Tokens\nGenerated)",
        "3. Fixed-FLOP Parity\nvs. Parallel Voting\n(k Short Rollouts)",
        "4. Calibration (ECE /\nOverconfident\nEarly Exits)",
        "5. Trap / False-Premise\n& Unanswerable\nRobustness",
    ]
    y = np.arange(len(axes_names))[::-1]

    prior_papers = [1.0, 1.0, 0.25, 0.15, 0.10]
    path_c_audit = [1.0, 1.0, 1.0, 1.0, 1.0]

    h = 0.34
    ax.barh(y + h / 2, prior_papers, height=h, color="#94A3B8", edgecolor="white", label="Typical Early-Stopping Papers (CoDE-Stop / RCP)")
    ax.barh(y - h / 2, path_c_audit, height=h, color=C_PURPLE, edgecolor="white", label="Path C Pre-Registered Reliability Audit")

    status_notes = [
        ("Always reported", C_SLATE),
        ("Always reported", C_SLATE),
        ("GAP 1: Rarely matched at equal total tokens", C_RED),
        ("GAP 2: Early halting can inflate ECE on wrong branches", C_RED),
        ("GAP 3: Premature exit misses subtle premise errors", C_RED),
    ]
    for yi, (note, col) in zip(y, status_notes):
        ax.text(1.04, yi, note, va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(axes_names, fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 2.48)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["Not\nEvaluated", "Partial", "Full Rigorous\nEvaluation"])
    ax.set_title("A. Path C Design Schematic: Missing Axes in Early-Stopping Audits\n(Conceptual Protocol — Zero Empirical Results Claimed Yet)", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, frameon=False, fontsize=8.3)
    ax.grid(axis="y", visible=False)

    # ---- Panel B: Old Cycle vs 4-Rule Anti-Waste Research Loop ----
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)

    def _box(x0, y0, w, h_box, title, body, fc, ec, title_col=C_DARK):
        p = FancyBboxPatch((x0, y0), w, h_box, boxstyle="round,pad=0.18,rounding_size=0.22",
                           facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax2.add_patch(p)
        ax2.text(x0 + 0.22, y0 + h_box - 0.22, title, fontsize=8.7, fontweight="bold", color=title_col, va="top")
        ax2.text(x0 + 0.22, y0 + h_box - 0.62, body, fontsize=7.9, color=C_DARK, va="top", linespacing=1.28)

    ax2.text(2.35, 9.65, "OLD LOOP (6-Month Graveyard)", ha="center", va="center",
             fontsize=9.4, fontweight="bold", color="#991B1B")
    _box(0.25, 7.35, 4.2, 1.75, "1. Exploratory Fishing", "Run big sweep on 1 dataset;\nspot quirky model cells", "#FEF2F2", C_RED, "#991B1B")
    _box(0.25, 5.05, 4.2, 1.75, "2. AI-Accelerated Bloat", "Build 11k LOC & 134 arms in 3d;\nreuse discovery items as proof", "#FEF2F2", C_RED, "#991B1B")
    _box(0.25, 2.75, 4.2, 1.75, "3. Late Post-Hoc Audit", "Bugs & tiny fresh n exposed\nONLY after weeks of work", "#FEF2F2", C_RED, "#991B1B")
    _box(0.25, 0.45, 4.2, 1.75, "4. Total Reset", "Abandon repo -> arXiv / shelf;\nstart over at 0% domain depth", "#FEE2E2", C_RED, "#991B1B")
    for y_start, y_end in [(7.32, 6.84), (5.02, 4.54), (2.72, 2.24)]:
        ax2.annotate("", xy=(2.35, y_end), xytext=(2.35, y_start),
                     arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.6))

    ax2.text(7.65, 9.65, "NEW LOOP (ICML 2027 Protocol)", ha="center", va="center",
             fontsize=9.4, fontweight="bold", color="#166534")
    _box(5.55, 7.35, 4.2, 1.75, "1. Abstract + Table FIRST", "Anchor to published paper gap;\nwrite 1-para abstract + Main Table", "#F0FDF4", C_GREEN, "#166534")
    _box(5.55, 5.05, 4.2, 1.75, "2. Adversarial Pre-Mortem", "Audit the 1-page plan BEFORE\nwriting a single line of code", "#F0FDF4", C_GREEN, "#166534")
    _box(5.55, 2.75, 4.2, 1.75, "3. 48h <300-LOC Kill-Switch", "Test core effect on 100% fresh\ndata x 3 models; kill or lock", "#EFF6FF", C_BLUE, "#1E40AF")
    _box(5.55, 0.45, 4.2, 1.75, "4. Ship 4-Page Workshop", "One undeniable claim, tight nulls,\nApr 30 ICML Workshop -> NeurIPS", "#DCFCE7", C_GREEN, "#166534")
    for y_start, y_end in [(7.32, 6.84), (5.02, 4.54), (2.72, 2.24)]:
        ax2.annotate("", xy=(7.65, y_end), xytext=(7.65, y_start),
                     arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.6))

    ax2.set_title("B. Fixing the Root Cause: The 4-Rule Anti-Waste Loop", pad=10)

    fig.suptitle("Path C Clean-Slate Blueprint & Research Workflow Upgrade", fontsize=13.0, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.85, bottom=0.20, left=0.14, right=0.98)
    out = OUT_DIR / "04_pathC_protocol_and_budget_design.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    outs = [
        plot_01_roadmap_and_matrix(),
        plot_02_pathA_pilot_and_risk(),
        plot_03_pathB_audit_evidence(),
        plot_04_pathC_protocol_and_loop(),
    ]
    for p in outs:
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
