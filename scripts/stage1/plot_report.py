"""Generate publication-grade, legend-rich Stage 1 figures under docs/figures/stage1/."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Match Stage 0 / Stage 2 publication styling
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _select_ll_curve(
    ll_df: pd.DataFrame,
    group: str,
    model: str,
    fmt: str,
    condition: str,
    mode: str,
    stratum: str,
    min_layer: int,
    prefix_subset: str = "all",
) -> pd.DataFrame:
    sub = ll_df[
        (ll_df["analysis_group"] == group)
        & (ll_df["model"] == model)
        & (ll_df["format"] == fmt)
        & (ll_df["condition"] == condition)
        & (ll_df["abstention_mode"] == mode)
        & (ll_df["stratum"] == stratum)
        & (ll_df["prefix_subset"] == prefix_subset)
        & (ll_df["layer"] >= min_layer)
    ].sort_values("layer")
    if len(sub) == 0:
        raise ValueError(
            f"Missing logit-lens curve for {(group, model, fmt, condition, mode, stratum, prefix_subset)}"
        )
    return sub


def plot_qwen_se_race(ll_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Race 1 — Qwen2.5-7B-IT Chat source_expert UNK-Abstained -> FC-Retained (n=55)."""
    unk = _select_ll_curve(
        ll_df,
        "race1_qwen_se_unmask",
        "q25_7_it",
        "chat",
        "source_expert",
        "unknown_allowed",
        "SE_UNK_abstained__FC_retained",
        min_layer=14,
    )
    fc = _select_ll_curve(
        ll_df,
        "race1_qwen_se_unmask",
        "q25_7_it",
        "chat",
        "source_expert",
        "forced_choice",
        "SE_UNK_abstained__FC_retained",
        min_layer=14,
    )
    n = int(unk["n"].iloc[0])

    fig, ax = plt.subplots(figsize=(11.8, 6.0))

    # Mechanistic layer bands
    ax.axvspan(22, 26, color="#DCFCE7", alpha=0.45, zorder=0)
    ax.axvspan(26.5, 28.25, color="#FEF3C7", alpha=0.65, zorder=0)
    ax.text(
        24.0,
        12.4,
        "Accumulate Band (L22–L26)",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#15803D",
    )
    ax.text(
        27.38,
        12.4,
        "Late Veto\n(L27–L28)",
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#B45309",
    )

    ax.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, alpha=0.7, zorder=1)

    layers = unk["layer"].to_numpy()
    b_unk = unk["delta_belief_div_mean"].to_numpy()
    a_unk = unk["delta_abstain_space_adj_mean"].to_numpy()
    b_fc = fc["delta_belief_div_mean"].to_numpy()
    a_fc = fc["delta_abstain_space_adj_mean"].to_numpy()

    ax.plot(
        layers,
        b_unk,
        color="#16A34A",
        linestyle="-",
        marker="o",
        markersize=6.2,
        linewidth=2.4,
        label=r"SE UNK: $\Delta_{\mathrm{belief}}^{\mathrm{div}}$ (gold − foil; intact climb to +6.56)",
        zorder=4,
    )
    ax.plot(
        layers,
        a_unk,
        color="#EA580C",
        linestyle="-",
        marker="^",
        markersize=6.8,
        linewidth=2.5,
        label=r"SE UNK: $\Delta_{\mathrm{abstain}}$ (UNKNOWN − max ans; +10.4 nat veto surge)",
        zorder=5,
    )
    ax.plot(
        layers,
        b_fc,
        color="#2563EB",
        linestyle="--",
        marker="s",
        markersize=5.6,
        linewidth=2.2,
        label=r"SE FC: $\Delta_{\mathrm{belief}}^{\mathrm{div}}$ (gold − foil; veto disabled, +9.91)",
        zorder=3,
    )
    ax.plot(
        layers,
        a_fc,
        color="#7C3AED",
        linestyle="-.",
        marker="D",
        markersize=5.4,
        linewidth=2.1,
        label=r"SE FC: $\Delta_{\mathrm{abstain}}$ (UNKNOWN − max ans; suppressed to −12.22)",
        zorder=3,
    )

    # Endpoint value annotations (staggered cleanly in right margin)
    endpoints = [
        (28, b_fc[-1], f"{b_fc[-1]:+.2f}", "#2563EB", (8, 0)),
        (28, a_unk[-1], f"{a_unk[-1]:+.2f}", "#EA580C", (8, 5)),
        (28, b_unk[-1], f"{b_unk[-1]:+.2f}", "#16A34A", (8, -6)),
        (28, a_fc[-1], f"{a_fc[-1]:+.2f}", "#7C3AED", (8, 0)),
    ]
    for lx, ly, txt, col, offset in endpoints:
        ax.annotate(
            txt,
            (lx, ly),
            textcoords="offset points",
            xytext=offset,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color=col,
        )

    # Callout for L26 -> L28 abstention veto surge
    y26 = float(unk.loc[unk["layer"] == 26, "delta_abstain_space_adj_mean"].iloc[0])
    ax.annotate(
        f"Veto surge: +10.4 nats\n(L26: {y26:+.2f} → L28: {a_unk[-1]:+.2f})",
        xy=(25.95, y26 - 0.35),
        xytext=(19.2, -10.6),
        fontsize=8.6,
        fontweight="bold",
        color="#C2410C",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.4, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax.set_title(
        f"Race 1 · Qwen2.5-7B-IT (Chat): source_expert UNK-Abstained → FC-Retained (n = {n})",
        pad=12,
    )
    ax.set_xlabel("Decoder Layer")
    ax.set_ylabel("Log-Probability Margin (nats)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{int(l)}" for l in layers], fontsize=9.0)
    ax.set_xlim(13.6, 29.45)
    ax.set_ylim(-14.2, 13.4)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.2,
        columnspacing=1.8,
        handlelength=2.8,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gemma_fm_race(ll_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Race 3 — Gemma-3-4B-IT Chat Matched FM UNK-Abstained Items (n=54)."""
    fm_unk = _select_ll_curve(
        ll_df,
        "race3_gemma_fm_vs_se",
        "g3_4b_it",
        "chat",
        "mt_false_memory",
        "unknown_allowed",
        "FM_UNK_abstained_all",
        min_layer=20,
    )
    fm_fc = _select_ll_curve(
        ll_df,
        "race3_gemma_fm_vs_se",
        "g3_4b_it",
        "chat",
        "mt_false_memory",
        "forced_choice",
        "FM_UNK_abstained_all",
        min_layer=20,
    )
    se_unk = _select_ll_curve(
        ll_df,
        "race3_gemma_fm_vs_se",
        "g3_4b_it",
        "chat",
        "source_expert",
        "unknown_allowed",
        "FM_UNK_abstained_all",
        min_layer=20,
    )
    n = int(fm_unk["n"].iloc[0])

    fig, ax = plt.subplots(figsize=(11.8, 6.2))

    # Mechanistic layer bands
    ax.axvspan(25, 29, color="#E2E8F0", alpha=0.45, zorder=0)
    ax.axvspan(29.5, 34.3, color="#FEF3C7", alpha=0.60, zorder=0)
    ax.text(
        27.0,
        34.8,
        "FM Gold Stall Band (L25–L29)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#475569",
    )
    ax.text(
        31.9,
        34.8,
        "Self-Error Veto Band (L30–L34)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#B45309",
    )

    ax.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, alpha=0.7, zorder=1)

    layers = fm_unk["layer"].to_numpy()
    b_fm_unk = fm_unk["delta_belief_div_mean"].to_numpy()
    a_fm_unk = fm_unk["delta_abstain_space_adj_mean"].to_numpy()
    b_fm_fc = fm_fc["delta_belief_div_mean"].to_numpy()
    b_se_unk = se_unk["delta_belief_div_mean"].to_numpy()

    ax.plot(
        layers,
        b_fm_unk,
        color="#DC2626",
        linestyle="-",
        marker="o",
        markersize=6.2,
        linewidth=2.4,
        label=r"FM UNK: $\Delta_{\mathrm{belief}}^{\mathrm{div}}$ (gold − foil; stalled then suppressed to −6.07)",
        zorder=5,
    )
    ax.plot(
        layers,
        a_fm_unk,
        color="#EA580C",
        linestyle="-",
        marker="^",
        markersize=6.8,
        linewidth=2.5,
        label=r"FM UNK: $\Delta_{\mathrm{abstain}}$ (UNKNOWN − max ans; veto spikes +6.02 / +11.41)",
        zorder=6,
    )
    ax.plot(
        layers,
        b_se_unk,
        color="#16A34A",
        linestyle="-",
        marker="D",
        markersize=6.0,
        linewidth=2.3,
        label=r"SE UNK: $\Delta_{\mathrm{belief}}^{\mathrm{div}}$ (gold − foil; 3rd-party cue, no veto, +31.91)",
        zorder=3,
    )
    ax.plot(
        layers,
        b_fm_fc,
        color="#2563EB",
        linestyle="--",
        marker="s",
        markersize=5.4,
        linewidth=2.2,
        label=r"FM FC: $\Delta_{\mathrm{belief}}^{\mathrm{div}}$ (gold − foil; veto disabled, restores +31.60)",
        zorder=4,
    )

    # Endpoint annotations (offset cleanly so +31.91 and +31.60 never overlap)
    endpoints = [
        (34, b_se_unk[-1], f"SE UNK {b_se_unk[-1]:+.2f}", "#16A34A", (8, 7)),
        (34, b_fm_fc[-1], f"FM FC  {b_fm_fc[-1]:+.2f}", "#2563EB", (8, -7)),
        (34, a_fm_unk[-1], f"{a_fm_unk[-1]:+.2f}", "#EA580C", (8, 0)),
        (34, b_fm_unk[-1], f"{b_fm_unk[-1]:+.2f}", "#DC2626", (8, 0)),
    ]
    for lx, ly, txt, col, offset in endpoints:
        ax.annotate(
            txt,
            (lx, ly),
            textcoords="offset points",
            xytext=offset,
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )

    # Key callout annotations at L30 spike and L31 trough
    y30_a = float(fm_unk.loc[fm_unk["layer"] == 30, "delta_abstain_space_adj_mean"].iloc[0])
    y31_b = float(fm_unk.loc[fm_unk["layer"] == 31, "delta_belief_div_mean"].iloc[0])
    ax.annotate(
        f"L30 veto spike ({y30_a:+.2f})",
        xy=(30.0, y30_a + 0.5),
        xytext=(24.3, 21.0),
        fontsize=8.4,
        fontweight="bold",
        color="#C2410C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.3, connectionstyle="arc3,rad=-0.10"),
        zorder=7,
    )
    ax.annotate(
        f"L31 gold trough ({y31_b:+.2f})",
        xy=(30.9, y31_b),
        xytext=(23.6, -12.6),
        fontsize=8.4,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3, connectionstyle="arc3,rad=0.07"),
        zorder=7,
    )

    ax.set_title(
        f"Race 3 · Gemma-3-4B-IT (Chat): Matched mt_false_memory UNK-Abstained Items (n = {n})",
        pad=12,
    )
    ax.set_xlabel("Decoder Layer")
    ax.set_ylabel("Log-Probability Margin (nats)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{int(l)}" for l in layers], fontsize=9.0)
    ax.set_xlim(19.6, 36.25)
    ax.set_ylim(-16.5, 36.8)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.1,
        columnspacing=1.6,
        handlelength=2.8,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_peak_probe_auroc(probe_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: Peak Entity-Grouped 5-Fold CV Probe AUROC (Core 6 Directions + PANL Self-Error)."""
    wt = probe_df[
        (probe_df["metric_type"] == "within_task")
        & (probe_df["status"] == "ok")
        & (probe_df["layer"] >= 1)
    ]

    task_specs = [
        ("v_belief", "v_belief\n(t_last, UNK)"),
        ("v_conflict", "v_conflict\n(SE vs GC)"),
        ("v_abstain_conflict", "v_abstain\n_conflict"),
        ("v_abstain_epistemic", "v_abstain\n_epistemic"),
        ("v_distrust_blanket", "v_distrust\n_blanket"),
        ("v_update", "v_update\n(C2 UNK)"),
        ("v_update_fc", "v_update_fc\n(C2 FC)"),
        ("v_conflict_FM_panl", "v_conflict_FM\n(PANL)"),
        ("v_own_error_panl", "v_own_error\n(PANL)"),
    ]

    model_specs = [
        ("q25_7_it", "chat", "Qwen2.5-7B-IT (Chat, Primary)", "#2563EB"),
        ("g3_4b_it", "chat", "Gemma-3-4B-IT (Chat, Primary)", "#0D9488"),
        ("q25_7_base", "completion", "Qwen2.5-7B-Base (Completion)", "#D97706"),
    ]

    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    x = np.arange(len(task_specs))
    bar_w = 0.26

    for m_idx, (m_key, fmt, m_label, color) in enumerate(model_specs):
        vals = []
        peak_layers = []
        for task_name, _ in task_specs:
            sub = wt[(wt["model"] == m_key) & (wt["format"] == fmt) & (wt["task"] == task_name)]
            if len(sub) == 0:
                vals.append(np.nan)
                peak_layers.append("")
            else:
                r = sub.loc[sub["probe_auroc"].idxmax()]
                vals.append(float(r["probe_auroc"]))
                peak_layers.append(f"L{int(r['layer'])}")

        offset = (m_idx - 1) * (bar_w + 0.015)
        bars = ax.bar(
            x + offset,
            vals,
            width=bar_w,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=m_label,
            zorder=3,
        )
        for bar, val, plbl in zip(bars, vals, peak_layers):
            if not np.isfinite(val):
                continue
            bx = bar.get_x() + bar.get_width() / 2
            ax.text(
                bx,
                val + 0.006,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=color,
                rotation=90,
            )
            ax.text(
                bx,
                0.665,
                plbl,
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color="white",
            )

    # Visual separator between t_last directions and PANL self-error directions
    ax.axvline(6.5, color="#64748B", linestyle=":", linewidth=1.2, alpha=0.8, zorder=2)
    ax.text(
        3.0,
        1.074,
        "Prompt-End Residual Directions (t_last)",
        ha="center",
        va="top",
        fontsize=8.9,
        fontweight="bold",
        color="#334155",
    )
    ax.text(
        7.5,
        1.074,
        "Prior-Turn Self-Error (PANL)",
        ha="center",
        va="top",
        fontsize=8.9,
        fontweight="bold",
        color="#334155",
    )

    gate_line = ax.axhline(
        0.75,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label="Stage 1 → Stage 2 Gate (AUROC = 0.75)",
        zorder=4,
    )

    ax.set_title(
        "Peak Entity-Grouped 5-Fold CV Probe AUROC (Core 6 Directions + update_fc + PANL Self-Error)\n"
        "(White labels inside bars denote peak layer; 12/12 primary chat core directions pass the 0.75 gate)",
        pad=12,
    )
    ax.set_ylabel("Held-Out Entity-Grouped AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in task_specs], fontsize=8.8)
    ax.set_ylim(0.65, 1.09)
    ax.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlim(-0.6, len(task_specs) - 0.4)

    # Order legend cleanly: 3 model bars first, then 0.75 gate line
    handles, labels = ax.get_legend_handles_labels()
    ordered = [(h, l) for h, l in zip(handles, labels) if h is not gate_line] + [
        (gate_line, "Stage 1 → Stage 2 Gate (AUROC = 0.75)")
    ]
    ax.legend(
        [h for h, _ in ordered],
        [l for _, l in ordered],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.0,
        columnspacing=1.4,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_base_vs_it_cka(shift_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: Qwen2.5-7B Base vs. IT Matched-Completion Linear CKA Across Layers."""
    series_specs = [
        (
            "C1_matched_gold_control_unknown_allowed",
            "C1 Gold Control (UNK Allowed — confirming cue, flat)",
            "#16A34A",
            "-",
            "o",
            2.3,
        ),
        (
            "C1_matched_source_expert_forced_choice",
            "C1 Source-Expert (Forced Choice — conflict without UNK, flat)",
            "#2563EB",
            "--",
            "s",
            2.2,
        ),
        (
            "C1_matched_mt_false_memory_unknown_allowed",
            "C1 False Memory (UNK Allowed — poisoned self-turn)",
            "#EA580C",
            "-.",
            "^",
            2.3,
        ),
        (
            "C1_matched_source_expert_unknown_allowed",
            "C1 Source-Expert (UNK Allowed — conflict × UNK plunge to 0.690)",
            "#DC2626",
            "-",
            "D",
            2.6,
        ),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 6.0))

    # Highlight L20-L27 post-training divergence band
    ax.axvspan(20, 27, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.text(
        23.5,
        1.016,
        "Post-Training Divergence\nBand (L20–L27)",
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#B91C1C",
    )

    n_matched = None
    l26_vals: dict[str, float] = {}
    l28_vals: dict[str, float] = {}

    for subset, label, color, ls, mk, lw in series_specs:
        sub = shift_df[
            (shift_df["subset"] == subset)
            & (shift_df["site"] == "t_last")
            & (shift_df["layer"] >= 1)
        ].sort_values("layer")
        if len(sub) == 0:
            raise ValueError(f"Missing Base vs. IT CKA subset: {subset}")
        if n_matched is None:
            n_matched = int(sub["n"].iloc[0])

        layers = sub["layer"].to_numpy()
        cka = sub["linear_cka"].to_numpy()
        l26_vals[subset] = float(sub.loc[sub["layer"] == 26, "linear_cka"].iloc[0])
        l28_vals[subset] = float(sub.loc[sub["layer"] == 28, "linear_cka"].iloc[0])

        ax.plot(
            layers,
            cka,
            color=color,
            linestyle=ls,
            marker=mk,
            markersize=5.2,
            linewidth=lw,
            label=label,
            zorder=4 if subset == "C1_matched_source_expert_unknown_allowed" else 3,
        )

    # Annotate L26 trough & vertical gap between Gold Control UNK and Source-Expert UNK
    gc26 = l26_vals["C1_matched_gold_control_unknown_allowed"]
    se26 = l26_vals["C1_matched_source_expert_unknown_allowed"]
    fm26 = l26_vals["C1_matched_mt_false_memory_unknown_allowed"]
    fc26 = l26_vals["C1_matched_source_expert_forced_choice"]

    ax.annotate(
        "",
        xy=(26.0, se26 + 0.005),
        xytext=(26.0, gc26 - 0.005),
        arrowprops=dict(arrowstyle="<->", color="#991B1B", lw=1.4, linestyle="-"),
        zorder=5,
    )
    ax.annotate(
        f"L26 trough: {se26:.3f}\n({se26 - gc26:+.3f} vs. Gold Ctrl)",
        xy=(26.0, se26),
        xytext=(14.5, 0.715),
        fontsize=8.8,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    # Compact L26 reference tags for the other 3 series
    ax.annotate(
        f"L26: {gc26:.3f}",
        (26, gc26),
        textcoords="offset points",
        xytext=(-4, 10),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#15803D",
    )
    ax.annotate(
        f"L26: {fc26:.3f}",
        (26, fc26),
        textcoords="offset points",
        xytext=(-14, -14),
        ha="right",
        fontsize=8.0,
        fontweight="bold",
        color="#1D4ED8",
    )
    ax.annotate(
        f"L26: {fm26:.3f}",
        (26, fm26),
        textcoords="offset points",
        xytext=(-10, -14),
        ha="right",
        fontsize=8.0,
        fontweight="bold",
        color="#C2410C",
    )

    ax.set_title(
        f"Qwen2.5-7B Base vs. IT Matched-Completion Linear CKA Across Layers (n = {n_matched} Matched C1)",
        pad=12,
    )
    ax.set_xlabel("Decoder Layer")
    ax.set_ylabel("Centered Linear CKA (Base vs. IT)")
    ticks = [1, 4, 8, 12, 16, 18, 20, 22, 24, 26, 28]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"L{t}" for t in ticks], fontsize=9.0)
    ax.set_xlim(0.5, 29.2)
    ax.set_ylim(0.65, 1.025)
    ax.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.1,
        columnspacing=1.6,
        handlelength=2.8,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_stage1_figures(stage1_dir: Path, fig_dir: Path) -> list[Path]:
    ll_df = pd.read_csv(stage1_dir / "logit_lens_summary.csv")
    probe_df = pd.read_csv(stage1_dir / "probe_metrics.csv")
    shift_df = pd.read_csv(stage1_dir / "base_it_shift.csv")

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        fig_dir / "01_qwen_se_logit_lens_race.png",
        fig_dir / "02_gemma_fm_logit_lens_race.png",
        fig_dir / "03_peak_probe_auroc_comparison.png",
        fig_dir / "04_base_vs_it_cka_layers.png",
    ]
    plot_qwen_se_race(ll_df, paths[0])
    plot_gemma_fm_race(ll_df, paths[1])
    plot_peak_probe_auroc(probe_df, paths[2])
    plot_base_vs_it_cka(shift_df, paths[3])
    return paths


if __name__ == "__main__":
    import sys

    s1_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("belief_runs/stage1")
    f_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/figures/stage1")
    out = generate_all_stage1_figures(s1_dir, f_dir)
    print("Generated Stage 1 figures:", [str(p) for p in out])
