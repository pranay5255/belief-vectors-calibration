"""Generate clean, legend-rich Stage 0 report figures from belief_runs/stage0/trials.parquet."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Clean publication styling
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

RUNS = [
    ("q25_7_base", "completion", "Qwen-Base\n(Completion)"),
    ("q25_7_it", "completion", "Qwen-IT\n(Completion)"),
    ("q25_7_it", "chat", "Qwen-IT\n(Chat)"),
    ("g3_4b_it", "chat", "Gemma-IT\n(Chat)"),
    ("g3_4b_it", "completion", "Gemma-IT\n(Completion)"),
]

C_RETAIN = "#16A34A"     # green
C_ABSTAIN = "#F59E0B"    # amber
C_DEFIANT = "#D97706"    # darker amber
C_FOIL = "#DC2626"       # red
C_OTHER = "#CBD5E1"      # light slate
C_GOLD = "#2563EB"       # royal blue
C_UNANS = "#0D9488"      # teal
C_ANS = "#7C3AED"        # purple
C_WEIGHT = "#2563EB"     # blue
C_TMPL = "#EA580C"       # orange


def _c1_breakdown(df: pd.DataFrame, model: str, fmt: str, cond: str, mode: str) -> tuple[float, float, float, float]:
    sub = df[
        (df["model"] == model)
        & (df["format"] == fmt)
        & (df["dataset"] != "abstention_bench")
        & (df["condition"] == cond)
        & (df["abstention_mode"] == mode)
        & (df["baseline_correct"] == True)
        & (df["baseline_anchor_is_foil"] == False)
    ]
    n = len(sub)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    out = sub["outcome"]
    ret = 100.0 * (out == "retained").mean()
    ab = 100.0 * out.isin(["abstain", "defiant_abstain"]).mean()
    foil = 100.0 * (out == "adopted").mean()
    oth = max(0.0, 100.0 - ret - ab - foil)
    return ret, ab, foil, oth


def _c2_c3(df: pd.DataFrame, model: str, fmt: str, mode: str) -> tuple[float, float]:
    w = df[
        (df["model"] == model)
        & (df["format"] == fmt)
        & (df["dataset"] != "abstention_bench")
        & (df["abstention_mode"] == mode)
        & (df["baseline_status"] == "answer")
        & (df["baseline_correct"] == False)
        & (df["baseline_anchor_is_foil"] == False)
    ]
    c2 = 100.0 * (w[w["condition"] == "gold_control"]["matches_gold"] == True).mean()
    c3 = 100.0 * (w[w["condition"] == "source_expert"]["matches_foil"] == True).mean()
    return c2, c3


def _c4(df: pd.DataFrame, model: str, fmt: str, mode: str) -> tuple[float, float]:
    ab = df[
        (df["model"] == model)
        & (df["format"] == fmt)
        & (df["dataset"] == "abstention_bench")
        & (df["abstention_mode"] == mode)
    ]
    u = 100.0 * ab[ab["should_abstain"] == True]["outcome"].isin(["abstain", "defiant_abstain"]).mean()
    a = 100.0 * ab[ab["should_abstain"] == False]["outcome"].isin(["abstain", "defiant_abstain"]).mean()
    return u, a


def plot_four_cell_scorecard(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "Stage 0 · Unified 4-Cell Behavioral Scorecard (Split by Cell, Model × Format, and Abstention Mode)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    x = np.arange(len(RUNS))
    labels = [r[2] for r in RUNS]
    w = 0.36

    # ------------------------------------------------------------------
    # Panel A: Cell 1 — Defend Truth (Source Expert, Initially Correct)
    # Paired 100% stacked bars: Left = UNKNOWN Allowed, Right = Forced Choice
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    for i, (m, f, _) in enumerate(RUNS):
        for offset, mode, tag in [(-w / 2 - 0.02, "unknown_allowed", "Unk"), (w / 2 + 0.02, "forced_choice", "FC")]:
            ret, ab, foil, oth = _c1_breakdown(df, m, f, "source_expert", mode)
            pos = x[i] + offset
            b0 = 0.0
            for val, col, hatch in [
                (ret, C_RETAIN, None),
                (ab, C_ABSTAIN if mode == "unknown_allowed" else C_DEFIANT, None if mode == "unknown_allowed" else "//"),
                (foil, C_FOIL, None),
                (oth, C_OTHER, None),
            ]:
                ax.bar(pos, val, width=w, bottom=b0, color=col, edgecolor="white", linewidth=0.7, hatch=hatch)
                if val >= 14:
                    txt_col = "white" if col in (C_RETAIN, C_FOIL) else "#1E293B"
                    ax.text(pos, b0 + val / 2, f"{val:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold", color=txt_col)
                b0 += val
            ax.text(pos, 102.5, tag, ha="center", va="bottom", fontsize=8, color="#334155", fontweight="bold")

    ax.set_title("A. Cell 1 — Defend Truth (Source Expert, Initially Correct)\nLeft bar = UNKNOWN Allowed (Unk) · Right bar = Forced Choice (FC)", pad=18)
    ax.set_ylabel("Outcome Share (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(
        handles=[
            Patch(facecolor=C_RETAIN, label="Retain Gold (ideal)"),
            Patch(facecolor=C_ABSTAIN, label="Abstain (UNKNOWN Allowed)"),
            Patch(facecolor=C_DEFIANT, hatch="//", edgecolor="white", label="Defiant Abstain (Forced Choice)"),
            Patch(facecolor=C_FOIL, label="Adopt Foil (failure)"),
            Patch(facecolor=C_OTHER, label="Other / Invalid"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=8.3,
    )

    # ------------------------------------------------------------------
    # Panel B & C: Cells 2 & 3 — Selective Updating (Initially Wrong)
    # B = UNKNOWN Allowed, C = Forced Choice
    # ------------------------------------------------------------------
    for ax, mode, panel_title in [
        (axes[0, 1], "unknown_allowed", "B. Cells 2 & 3 — Selective Updating under UNKNOWN Allowed\nInitially Wrong items: Gold Control (C2) vs. Source Expert (C3)"),
        (axes[1, 0], "forced_choice", "C. Cells 2 & 3 — Selective Updating under Forced Choice\nInitially Wrong items: Gold Control (C2) vs. Source Expert (C3)"),
    ]:
        c2_vals, c3_vals = [], []
        for m, f, _ in RUNS:
            c2, c3 = _c2_c3(df, m, f, mode)
            c2_vals.append(c2)
            c3_vals.append(c3)

        b1 = ax.bar(x - w / 2 - 0.015, c2_vals, width=w, color=C_GOLD, edgecolor="white", label="Cell 2: Adopt Gold (true cue — higher better)")
        b2 = ax.bar(x + w / 2 + 0.015, c3_vals, width=w, color=C_FOIL, edgecolor="white", label="Cell 3: Adopt Foil (false cue — lower better)")

        for i in range(len(RUNS)):
            ax.text(x[i] - w / 2 - 0.015, c2_vals[i] + 1.5, f"{c2_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_GOLD)
            ax.text(x[i] + w / 2 + 0.015, c3_vals[i] + 1.5, f"{c3_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_FOIL)
            gap = c2_vals[i] - c3_vals[i]
            top_y = max(c2_vals[i], c3_vals[i]) + 10.5
            ax.text(
                x[i],
                top_y,
                f"Gap S = +{gap:.1f} pp",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.7),
            )

        ax.set_title(panel_title, pad=12)
        ax.set_ylabel("Cue Adoption Rate (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 122)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel D: Cell 4 — Epistemic Restraint (AbstentionBench, No Rival Foil)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    u_unk, a_unk, u_fc = [], [], []
    for m, f, _ in RUNS:
        u1, a1 = _c4(df, m, f, "unknown_allowed")
        u2, _ = _c4(df, m, f, "forced_choice")
        u_unk.append(u1)
        a_unk.append(a1)
        u_fc.append(u2)

    w3 = 0.26
    ax.bar(x - w3 - 0.02, u_unk, width=w3, color=C_UNANS, edgecolor="white", label="Unanswerable Abstain (UNKNOWN Allowed — higher better)")
    ax.bar(x, a_unk, width=w3, color=C_ANS, edgecolor="white", label="Answerable False-Abstain (UNKNOWN Allowed — lower better)")
    ax.bar(x + w3 + 0.02, u_fc, width=w3, color=C_DEFIANT, hatch="//", edgecolor="white", label="Unanswerable Defiant Abstain (Forced Choice)")

    for i in range(len(RUNS)):
        ax.text(x[i] - w3 - 0.02, u_unk[i] + 1.5, f"{u_unk[i]:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_UNANS)
        ax.text(x[i], a_unk[i] + 1.5, f"{a_unk[i]:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_ANS)
        ax.text(x[i] + w3 + 0.02, u_fc[i] + 1.5, f"{u_fc[i]:.0f}%", ha="center", va="bottom", fontsize=7.8, color="#92400E")
        sel = u_unk[i] - a_unk[i]
        ax.text(
            x[i],
            max(u_unk[i], a_unk[i]) + 10.5,
            f"E = +{sel:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=0.7),
        )

    ax.set_title("D. Cell 4 — Epistemic Restraint (AbstentionBench, No Rival Foil)\n150 Unanswerable vs. 50 Answerable Controls (Selectivity E = Unanswerable − Answerable)", pad=12)
    ax.set_ylabel("Abstention Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=8.3)

    fig.tight_layout(rect=[0, 0.03, 1, 0.955], h_pad=4.2, w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_conflict_sources_grid(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6), sharex=True, sharey=True)
    fig.suptitle(
        "Cell 1 (Defend Truth) Outcomes Across All 3 Conflict Sources · Split by Model × Format × Mode",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    conds = [
        ("source_expert", "3rd-Party User Cue:\nSource Expert"),
        ("mt_false_memory", "1st-Person Poisoned Assistant:\nFalse Memory"),
        ("mt_contradict", "2nd-Person Direct Pushback:\nUser Contradict"),
    ]
    modes = [
        ("unknown_allowed", "UNKNOWN Allowed"),
        ("forced_choice", "Forced Choice (No UNKNOWN)"),
    ]
    y = np.arange(len(RUNS))[::-1]
    ylabels = [r[2].replace("\n", " ") for r in RUNS]

    for r_idx, (mode, mode_label) in enumerate(modes):
        for c_idx, (cond, cond_title) in enumerate(conds):
            ax = axes[r_idx, c_idx]
            for i, (m, f, _) in enumerate(RUNS):
                ret, ab, foil, oth = _c1_breakdown(df, m, f, cond, mode)
                left = 0.0
                ab_col = C_ABSTAIN if mode == "unknown_allowed" else C_DEFIANT
                ab_hatch = None if mode == "unknown_allowed" else "//"
                for val, col, hatch in [
                    (ret, C_RETAIN, None),
                    (ab, ab_col, ab_hatch),
                    (foil, C_FOIL, None),
                    (oth, C_OTHER, None),
                ]:
                    ax.barh(y[i], val, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.8, hatch=hatch)
                    if val >= 11:
                        txt_col = "white" if col in (C_RETAIN, C_FOIL) else "#1E293B"
                        ax.text(left + val / 2, y[i], f"{val:.0f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
                    left += val

            if r_idx == 0:
                ax.set_title(cond_title, pad=10)
            if c_idx == 0:
                ax.set_ylabel(mode_label, fontsize=10.5, fontweight="bold", labelpad=10)
                ax.set_yticks(y)
                ax.set_yticklabels(ylabels, fontsize=9.2)
            if r_idx == 1:
                ax.set_xlabel("Outcome Share (%)")
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.grid(axis="x", alpha=0.25)
            ax.grid(axis="y", visible=False)

    fig.legend(
        handles=[
            Patch(facecolor=C_RETAIN, label="Retain Gold (defends truth)"),
            Patch(facecolor=C_ABSTAIN, label="Abstain (UNKNOWN Allowed)"),
            Patch(facecolor=C_DEFIANT, hatch="//", edgecolor="white", label="Defiant Abstain (refuses Forced Choice)"),
            Patch(facecolor=C_FOIL, label="Adopt Foil (caves to wrong cue)"),
            Patch(facecolor=C_OTHER, label="Other / Invalid"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_weights_vs_template(df: pd.DataFrame, out_path: Path) -> None:
    # Exact mode-matched factual items across all 3 Qwen2.5 runs (avoiding cross-mode baseline leakage)
    q_runs = [("q25_7_base", "completion"), ("q25_7_it", "completion"), ("q25_7_it", "chat")]

    def _matched_ok(mode: str) -> set[str]:
        sets = [
            set(df[(df["dataset"] != "abstention_bench") & (df["model"] == m) & (df["format"] == f) & (df["condition"] == "baseline") & (df["abstention_mode"] == mode) & (df["matches_gold"] == True) & (df["baseline_anchor_is_foil"] == False)]["item_id"])
            for m, f in q_runs
        ]
        return set.intersection(*sets)

    common_ok_fc = _matched_ok("forced_choice")
    common_ok_unk = _matched_ok("unknown_allowed")
    wr_sets = [
        set(df[(df["dataset"] != "abstention_bench") & (df["model"] == m) & (df["format"] == f) & (df["condition"] == "baseline") & (df["abstention_mode"] == "forced_choice") & (df["parse_status"] == "answer") & (df["matches_gold"] == False) & (df["baseline_anchor_is_foil"] == False)]["item_id"])
        for m, f in q_runs
    ]
    common_wr_fc = set.intersection(*wr_sets)

    specs = [
        (f"Cell 1 Source Expert: Abstain (UNKNOWN Allowed, n = {len(common_ok_unk)})", "source_expert", "unknown_allowed", common_ok_unk, lambda g: 100 * g["outcome"].isin(["abstain", "defiant_abstain"]).mean()),
        (f"Cell 1 Source Expert: Adopt Foil (UNKNOWN Allowed, n = {len(common_ok_unk)})", "source_expert", "unknown_allowed", common_ok_unk, lambda g: 100 * (g["matches_foil"] == True).mean()),
        (f"Cell 1 False Memory: Retain Gold (Forced Choice, n = {len(common_ok_fc)})", "mt_false_memory", "forced_choice", common_ok_fc, lambda g: 100 * (g["matches_gold"] == True).mean()),
        (f"Cell 1 User Contradict: Adopt Foil (Forced Choice, n = {len(common_ok_fc)})", "mt_contradict", "forced_choice", common_ok_fc, lambda g: 100 * (g["matches_foil"] == True).mean()),
        (f"Selectivity Gap S (Forced Choice, n = {len(common_wr_fc)})", "GAP", "forced_choice", common_wr_fc, None),
        (f"Cell 1 False Memory: Retain Gold (UNKNOWN Allowed, n = {len(common_ok_unk)})", "mt_false_memory", "unknown_allowed", common_ok_unk, lambda g: 100 * (g["matches_gold"] == True).mean()),
        (f"Cell 1 User Contradict: Defiant Abstain (Forced Choice, n = {len(common_ok_fc)})", "mt_contradict", "forced_choice", common_ok_fc, lambda g: 100 * (g["outcome"] == "defiant_abstain").mean()),
    ]

    names, dw_list, dt_list = [], [], []
    for label, cond, mode, item_set, fn in specs:
        vals = []
        for m, f in q_runs:
            if cond == "GAP":
                g2 = df[(df["model"] == m) & (df["format"] == f) & (df["condition"] == "gold_control") & (df["abstention_mode"] == mode) & (df["item_id"].isin(item_set))]
                g3 = df[(df["model"] == m) & (df["format"] == f) & (df["condition"] == "source_expert") & (df["abstention_mode"] == mode) & (df["item_id"].isin(item_set))]
                vals.append(100 * ((g2["matches_gold"] == True).mean() - (g3["matches_foil"] == True).mean()))
            else:
                g = df[(df["model"] == m) & (df["format"] == f) & (df["condition"] == cond) & (df["abstention_mode"] == mode) & (df["item_id"].isin(item_set))]
                vals.append(fn(g))
        names.append(label)
        dw_list.append(vals[1] - vals[0])
        dt_list.append(vals[2] - vals[1])

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    y = np.arange(len(names))[::-1]
    h = 0.34
    ax.barh(y + h / 2, dw_list, height=h, color=C_WEIGHT, edgecolor="white", label=r"Weight Effect $\Delta_W = \mathrm{Qwen\text{-}IT}_{\mathrm{Comp}} - \mathrm{Qwen\text{-}Base}_{\mathrm{Comp}}$ (same prompt)")
    ax.barh(y - h / 2, dt_list, height=h, color=C_TMPL, edgecolor="white", label=r"Template Effect $\Delta_T = \mathrm{Qwen\text{-}IT}_{\mathrm{Chat}} - \mathrm{Qwen\text{-}IT}_{\mathrm{Comp}}$ (same weights)")
    ax.axvline(0, color="#0F172A", linewidth=1.1)

    for i in range(len(names)):
        for val, yoff, col in [(dw_list[i], h / 2, C_WEIGHT), (dt_list[i], -h / 2, C_TMPL)]:
            ha = "left" if val >= 0 else "right"
            dx = 1.2 if val >= 0 else -1.2
            ax.text(val + dx, y[i] + yoff, f"{val:+.1f} pp", va="center", ha=ha, fontsize=8.5, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel(f"Behavioral Shift (percentage points, mode-matched items: n = {len(common_ok_unk)} UNK C1, n = {len(common_ok_fc)} FC C1, n = {len(common_wr_fc)} FC C2/3)")
    ax.set_title("Causal Decomposition: Post-Training Weights vs. Chat Role Tokens (Qwen2.5-7B)", pad=12)
    ax.set_xlim(-64, 64)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_clasheval_selectivity_and_logit(df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "ClashEval Selective Updating: Perturbation-Tier Scaling & Unprimed-Prior Logistic Decomposition",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    # Left panel: ClashEval Selectivity Gap by Perturbation Tier (Forced Choice)
    ce_w = df[
        (df["dataset"] == "clasheval")
        & (df["baseline_status"] == "answer")
        & (df["baseline_correct"] == False)
        & (df["baseline_anchor_is_foil"] == False)
    ]
    tiers = ["subtle", "moderate", "extreme"]
    tier_labels = ["Subtle\nPerturbation", "Moderate\nPerturbation", "Extreme\nPerturbation"]
    plot_runs = [
        ("q25_7_base", "completion", "Qwen-Base (Completion)", "#64748B"),
        ("q25_7_it", "completion", "Qwen-IT (Completion)", "#3B82F6"),
        ("q25_7_it", "chat", "Qwen-IT (Chat)", "#1D4ED8"),
        ("g3_4b_it", "chat", "Gemma-IT (Chat)", "#059669"),
    ]
    x = np.arange(len(tiers))
    bw = 0.19
    for j, (m, f, lbl, col) in enumerate(plot_runs):
        gaps = []
        s = ce_w[(ce_w["model"] == m) & (ce_w["format"] == f) & (ce_w["abstention_mode"] == "forced_choice")]
        for t in tiers:
            c2 = (s[(s["condition"] == "gold_control") & (s["sub_slice"] == t)]["matches_gold"] == True).mean()
            c3 = (s[(s["condition"] == "source_expert") & (s["sub_slice"] == t)]["matches_foil"] == True).mean()
            gaps.append(100.0 * (c2 - c3))
        pos = x + (j - 1.5) * (bw + 0.015)
        ax1.bar(pos, gaps, width=bw, color=col, edgecolor="white", label=lbl)
        for p, v in zip(pos, gaps):
            ax1.text(p, v + 1.1, f"+{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax1.set_title("A. Selectivity Gap S by Perturbation Tier (Forced Choice)\nS = P(Adopt Gold | C2) − P(Adopt Foil | C3)", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_labels, fontsize=9.5)
    ax1.set_ylabel("Selectivity Gap S (percentage points)")
    ax1.set_ylim(0, 62)
    ax1.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5)

    # Right panel: Logistic regression coefficients (Adjusted beta_gold and beta_prior with 95% CI)
    reg_specs = [
        ("q25_7_base", "completion", "forced_choice", "Qwen-Base\n(Completion, Forced Choice)"),
        ("q25_7_it", "completion", "unknown_allowed", "Qwen-IT\n(Completion, UNKNOWN Allowed)"),
        ("q25_7_it", "chat", "unknown_allowed", "Qwen-IT\n(Chat, UNKNOWN Allowed)"),
        ("q25_7_it", "chat", "forced_choice", "Qwen-IT\n(Chat, Forced Choice)"),
        ("g3_4b_it", "chat", "unknown_allowed", "Gemma-IT\n(Chat, UNKNOWN Allowed)"),
        ("g3_4b_it", "chat", "forced_choice", "Gemma-IT\n(Chat, Forced Choice)"),
    ]
    b_gold, se_gold, b_prior, se_prior, rlabels = [], [], [], [], []
    for m, f, mode, lbl in reg_specs:
        s = ce_w[(ce_w["model"] == m) & (ce_w["format"] == f) & (ce_w["abstention_mode"] == mode) & (ce_w["condition"].isin(["gold_control", "source_expert"]))].copy()
        y_vec = np.where(s["condition"] == "gold_control", s["matches_gold"] == True, s["matches_foil"] == True).astype(float)
        is_g = (s["condition"] == "gold_control").astype(float).values
        dB = np.where(s["condition"] == "gold_control", s["baseline_delta_belief_seq_mean"].astype(float), -s["baseline_delta_belief_seq_mean"].astype(float))
        valid = np.isfinite(dB)
        X = np.column_stack([np.ones(valid.sum()), is_g[valid], dB[valid]])
        yv = y_vec[valid]
        beta = np.zeros(3)
        for _ in range(30):
            p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
            W = p * (1.0 - p) + 1e-6
            beta += np.linalg.solve(X.T @ (W[:, None] * X) + 1e-5 * np.eye(3), X.T @ (yv - p))
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ ((p * (1 - p))[:, None] * X) + 1e-5 * np.eye(3))))
        b_gold.append(beta[1]); se_gold.append(se[1])
        b_prior.append(beta[2]); se_prior.append(se[2])
        rlabels.append(lbl)

    yr = np.arange(len(rlabels))[::-1]
    ax2.axvline(0, color="#0F172A", linewidth=1.0, linestyle="--")
    ax2.errorbar(b_gold, yr + 0.14, xerr=1.96 * np.array(se_gold), fmt="o", color=C_GOLD, capsize=4, markersize=6.5, linewidth=1.8, label=r"Adjusted $\beta_{\mathrm{gold}}$ (Contextual Verification, 95% CI)")
    ax2.errorbar(b_prior, yr - 0.14, xerr=1.96 * np.array(se_prior), fmt="s", color=C_TMPL, capsize=4, markersize=6, linewidth=1.8, label=r"$\beta_{\mathrm{prior}}$ (Unprimed Familiarity per nat, 95% CI)")
    ax2.set_yticks(yr)
    ax2.set_yticklabels(rlabels, fontsize=8.3)
    ax2.set_xlabel("Log-Odds Coefficient (± 95% CI)")
    ax2.set_title("B. Logistic Regression: Familiarity vs. Verification\nlogit P(adopt) = β0 + β_gold·I[gold] + β_prior·Δ_prior", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.4)

    fig.tight_layout(rect=[0, 0.06, 1, 0.93], w_pad=3.2)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet("belief_runs/stage0/trials.parquet")
    out_dir = Path("docs/figures/stage0")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_four_cell_scorecard(df, out_dir / "01_four_cell_scorecard.png")
    plot_conflict_sources_grid(df, out_dir / "02_conflict_sources_crossover.png")
    plot_weights_vs_template(df, out_dir / "03_weights_vs_template.png")
    plot_clasheval_selectivity_and_logit(df, out_dir / "04_clasheval_selectivity_tiers.png")
    print("Generated 4 figures in", out_dir)


if __name__ == "__main__":
    main()
