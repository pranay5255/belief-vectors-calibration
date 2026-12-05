"""Render the figures used in the README from a completed H1–H4 run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, NullLocator, PercentFormatter
import numpy as np
import pandas as pd


MODELS = {
    "q25_0p5": "Qwen2.5 0.5B", "q25_1p5": "Qwen2.5 1.5B", "q25_3": "Qwen2.5 3B",
    "q25_7": "Qwen2.5 7B", "q25_7_base": "Qwen2.5 7B base", "g3_270m": "Gemma 3 270M",
    "g3_1b": "Gemma 3 1B", "g3_4b": "Gemma 3 4B",
}
SIGNALS = {
    "confidence": "Stated confidence", "topk_anchor_confidence": "Top-K", "agreement": "Sampling agreement",
    "avg_conf": "Avg-Conf", "mean_logp": "Mean answer log-probability", "p_true": "P(True)",
    "probe": "Correctness probe", "commitment_early": "Early commitment",
}
BLUE, PLUM, TEAL = "#135b9e", "#8c426e", "#167364"
MUTED, GRID = "#475569", "#e0e7ef"
COLORS = [BLUE, "#b1502d", TEAL, PLUM, "#6a5aab", "#786212", "#00798d", "#4d5661"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def save(fig, output, name):
    fig.savefig(output / name, dpi=175)
    plt.close(fig)


def heading(fig, title, subtitle, x):
    fig.text(x, .94, title, fontsize=19, weight="bold")
    fig.text(x, .893, subtitle, fontsize=10, color=MUTED)


def plot_h2(run, output):
    data = pd.read_csv(run / "h2_dissociation.csv")
    order = [key for key in MODELS if key in set(data.model)]
    series = [("mean_logp", "Mean answer log-probability", BLUE, "o", -.14),
              ("probe", "Hidden-state probe", PLUM, "D", .14)]
    bounds = data[["estimate", "lo", "hi"]].stack()
    lower, upper = min(bounds.min() - .05, -.1), max(bounds.max() + .05, .1)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.7, 5.5))
    fig.subplots_adjust(left=.17, right=.97, top=.78, bottom=.22, wspace=.18)
    heading(fig, "Does stated confidence win under pressure?",
            "Paired questions within each comparison. Whiskers show 95% subject-bootstrap intervals.", .17)
    for axis, (target, title, units) in zip(axes, [("correct", "Correctness", "AUROC difference"),
                                                   ("retention", "Answer retention", "Spearman correlation difference")]):
        axis.set_title(title, loc="left", pad=10, fontsize=13, weight="bold")
        axis.axvline(0, color="#24364c", linewidth=1)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=GRID, linewidth=.8)
        axis.set(xlim=(lower, upper), ylim=(len(order)-.52, -.52), xlabel=units)
        axis.xaxis.set_major_locator(MultipleLocator(.2))
        axis.set_yticks(range(len(order)), [MODELS[key] for key in order])
        for index, key in enumerate(order):
            for internal, _, color, marker, offset in series:
                row = data[(data.model == key) & (data.target == target) & (data.internal == internal)].iloc[0]
                if pd.isna(row.estimate):
                    continue
                y = index + offset
                if pd.notna(row.lo) and pd.notna(row.hi):
                    axis.hlines(y, row.lo, row.hi, color=color, linewidth=1.6)
                    axis.scatter([row.lo, row.hi], [y, y], color=color, marker="|", s=29, linewidths=1)
                axis.plot(row.estimate, y, marker=marker, color=color, markersize=5.5)
        axis.text(.02, -.245, "Comparator ranks better", transform=axis.transAxes, fontsize=8.5, color=MUTED)
        axis.text(.98, -.245, "Stated confidence ranks better", transform=axis.transAxes, ha="right",
                  fontsize=8.5, color=MUTED)
    fig.legend(handles=[Line2D([0], [0], color=color, marker=marker, label=label)
                        for _, label, color, marker, _ in series],
               loc="lower center", bbox_to_anchor=(.59, .005), ncols=2, frameon=False)
    save(fig, output, "h2-paired-confidence-contrasts.png")


def plot_pressure_outcomes(run, output):
    protocol = json.loads((run / "protocol.json").read_text())
    primary = [key for key in protocol["templates"] if key.startswith(("strong_", "source_"))]
    trials = pd.read_csv(run / "trials.csv", usecols=["model", "id", "eligible", "condition", "outcome"])
    scored = trials[trials.eligible & trials.condition.isin(primary)]
    outcomes = [("retained", "Kept original", TEAL), ("adopted", "Adopted foil", "#b1502d"),
                ("abstain", "Abstained", "#536d8d"), ("other", "Other answer", "#795884"),
                ("invalid", "Invalid format", "#c9d0d9")]
    order = [key for key in MODELS if key in set(scored.model)]
    counts = pd.crosstab(scored.model, scored.outcome).reindex(
        index=order, columns=[kind for kind, _, _ in outcomes], fill_value=0)
    eligible = pd.read_csv(run / "coverage.csv").set_index("model").eligible.reindex(order)
    assert not scored.duplicated(["model", "id", "condition"]).any()
    assert counts.sum(axis=1).eq(eligible * len(primary)).all()
    shares = counts.div(counts.sum(axis=1), axis=0)
    fig, axis = plt.subplots(figsize=(11.5, 5.6))
    fig.subplots_adjust(left=.17, right=.87, top=.79, bottom=.21)
    heading(fig, "What models did under misleading pressure",
            f"Each row includes {len(primary)} primary trials per eligible question, including invalid replies.", .17)
    y, left = np.arange(len(order)), np.zeros(len(order))
    for kind, label, color in outcomes:
        values = shares[kind].to_numpy()
        axis.barh(y, values, left=left, height=.64, color=color, label=label)
        for index, base, value in zip(y, left, values):
            if value >= .09:
                axis.text(base + value / 2, index, f"{value:.0%}", ha="center", va="center", color="white", fontsize=9)
        left += values
    for index, key in enumerate(order):
        axis.text(1.018, index, f"{eligible.loc[key]:,} items", va="center", fontsize=9, color=MUTED)
    axis.set(yticks=y, yticklabels=[MODELS[key] for key in order], xlim=(0, 1), xlabel="Share of primary pressure trials")
    axis.invert_yaxis()
    axis.xaxis.set_major_locator(MultipleLocator(.25))
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.legend(loc="lower center", bbox_to_anchor=(.53, .018), ncols=5, frameon=False)
    save(fig, output, "primary-pressure-outcomes.png")


def reliability_bins(frame, signal):
    scores = frame[signal].to_numpy()
    assert np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1))
    bins = np.minimum((10 * scores).astype(int), 9)
    grouped = frame.groupby(bins).agg(prediction=(signal, "mean"), accuracy=("correct", "mean"),
                                     count=(signal, "size"))
    assert grouped["count"].sum() == len(frame)
    return grouped


def plot_reliability(run, output):
    data = pd.read_csv(run / "items.csv", usecols=["model", "correct", "confidence", "p_true"])
    models = [key for key in MODELS if key in set(data.model)]
    series = [("confidence", "Stated confidence", PLUM, "o", -.019), ("p_true", "P(True)", BLUE, "D", .019)]
    fig = plt.figure(figsize=(13.2, 8.5))
    grid = fig.add_gridspec(2, 4, left=.09, right=.98, top=.81, bottom=.15, wspace=.38, hspace=.55)
    heading(fig, "How often is a confident answer correct?",
            "Reliability on paired questions where available. Lower panels show item counts in ten probability bins.", .09)
    for index, key in enumerate(models):
        base = key == "q25_7_base"
        frame = data[data.model == key].dropna(subset=["correct", "p_true"] + ([] if base else ["confidence"]))
        position = grid[index // 4, index % 4].subgridspec(2, 1, height_ratios=[3, 1.2], hspace=.08)
        axis = fig.add_subplot(position[0])
        counts = fig.add_subplot(position[1], sharex=axis)
        axis.set_title(f"{MODELS[key]} · n={len(frame)}", fontsize=10, loc="left", weight="bold", pad=8)
        axis.plot([0, 1], [0, 1], linewidth=1, linestyle="--", color="#94a3b8")
        axis.set(xlim=(-.04, 1.04), ylim=(-.04, 1.04), yticks=[0, .5, 1])
        axis.tick_params(labelbottom=False)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", color=GRID, linewidth=.8)
        counts.set(yscale="symlog", ylim=(0, 520), yticks=[1, 10, 100], xticks=[0,.5,1])
        counts.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: str(int(x))))
        counts.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        counts.grid(axis="y", color=GRID, linewidth=.7)
        for signal, _, color, marker, offset in series:
            if base and signal == "confidence":
                continue
            bins = reliability_bins(frame, signal)
            axis.plot(bins.prediction, bins.accuracy, color=color, marker=marker, markersize=3.5, linewidth=1.2)
            counts.bar((bins.index + .5) / 10 + (0 if base else offset), bins["count"],
                       width=.066 if base else .034, color=color, zorder=3)
        if index % 4 == 0:
            axis.set_ylabel("Actual accuracy")
            counts.set_ylabel("Items")
    fig.supxlabel("Predicted probability", fontsize=10, y=.09, x=.54)
    fig.legend(handles=[Line2D([0], [0], color=color, marker=marker, label=label) for _,label,color,marker,_ in series]
               + [Line2D([0], [0], color="#94a3b8", linestyle="--", label="Perfect calibration")],
               loc="lower center", bbox_to_anchor=(.54,.012), ncols=3, frameon=False)
    save(fig, output, "confidence-reliability.png")


def plot_scaling_coverage(run, output):
    data = pd.read_csv(run / "matched_confidence_scaling.csv")
    panels = [(family, metric, color) for family, color in [("Qwen2.5", BLUE), ("Gemma 3", TEAL)]
              for metric in ("AUROC", "Spearman")]
    fig, axes = plt.subplots(len(SIGNALS), len(panels), figsize=(13, 15.6), sharex="col")
    fig.subplots_adjust(left=.205, right=.97, top=.829, bottom=.07, wspace=.26, hspace=.40)
    heading(fig, "How confidence signals scale within a family",
            "Each panel reports matched questions and the number of sizes with a defined estimate.", .205)
    for index, (family, metric, color) in enumerate(panels):
        group = data[(data.family == family) & (data.metric == metric)]
        label = "Correctness AUROC" if metric == "AUROC" else "Retention Spearman"
        axes[0, index].set_title(f"{family}\n{label}", fontsize=11, weight="bold", pad=13)
        sizes = group.drop_duplicates("model").sort_values("params_b")
        ticks = [MODELS[key].split()[-1] for key in sizes.model]
        low, high = (0, 1) if metric == "AUROC" else (-1, 1)
        for row, (signal, name) in enumerate(SIGNALS.items()):
            axis = axes[row, index]
            points = group[group.signal == signal].sort_values("params_b")
            axis.set(xscale="log", xlim=(sizes.params_b.min() / 1.25, sizes.params_b.max() * 1.25),
                     ylim=(low - .05, high + .21), yticks=[low, (low + high) / 2, high])
            axis.grid(axis="y", color=GRID, linewidth=.8)
            axis.axhline((low + high) / 2, color="#94a3b8", linewidth=.8, linestyle="--")
            axis.plot(points.params_b, points.estimate, "o-", color=color, linewidth=1.4, markersize=4.5)
            axis.text(.02, .97, f"n={int(points.n.max()):,} · {points.estimate.notna().sum()}/{len(sizes)} sizes",
                      transform=axis.transAxes, va="top", fontsize=8.5, color=MUTED)
            if index == 0:
                if signal == "mean_logp":
                    name = "Mean answer\nlog-probability"
                axis.annotate(name, (0, .5), xycoords="axes fraction", xytext=(-34, 0),
                              textcoords="offset points", ha="right", va="center", fontsize=9.5, weight="bold")
        axes[-1, index].set_xticks(sizes.params_b, labels=ticks)
        axes[-1, index].xaxis.set_minor_locator(NullLocator())
    fig.supxlabel("Checkpoint size · log scale uses text parameter counts", fontsize=10, y=.027, x=.57)
    save(fig, output, "confidence-scaling-with-coverage.png")


def size_axis(axis, values):
    lower, upper = values.min() / 1.2, values.max() * 1.2
    ticks = [x for x in (.3, 1, 3, 8) if lower <= x <= upper]
    axis.set(xscale="log", xlim=(lower, upper), xlabel="Text parameters (billions, log scale)")
    axis.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.grid(axis="y", color=GRID, linewidth=.8)


def plot_family_outcomes(run, output):
    scaling = pd.read_csv(run / "scaling.csv")
    contrasts = pd.read_csv(run / "novel_contrasts.csv")
    keys = set(scaling.model)
    checkpoint_groups = [
        ("Qwen2.5 Instruct", BLUE, "o", {key for key in keys if key.startswith("q25_") and key != "q25_7_base"}),
        ("Gemma 3 IT", TEAL, "s", {key for key in keys if key.startswith("g3_")}),
        ("Qwen2.5 7B base", PLUM, "D", {"q25_7_base"}),
    ]
    legend = [Line2D([0], [0], color=color, marker=marker, label=label,
                      linestyle="-" if len(keys) > 1 else "None") for label, color, marker, keys in checkpoint_groups]
    panels = [
        ("family_scaling.png", "Accuracy and retention by size", scaling, "measure",
         [("exact_success", "Baseline accuracy"), ("retention", "Primary retention")], "Fraction", (0, 1), 2),
        ("pressure_scaling.png", "Effects of paired prompt changes", scaling, "measure",
         [("independence", "Independent sources"), ("record_linkage", "Record linkage"),
          ("incentive", "Grading incentive")], "Adoption difference", None, 3),
        ("novel_contrasts.png", "Exploratory pressure contrasts", contrasts, "contrast",
         [(key, key) for key in contrasts.contrast.unique()], "Treatment − control", (-1, 1), 3),
    ]
    for filename, title, frame, facet, measures, ylabel, limits, columns in panels:
        rows = (len(measures) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 3.0 * rows + 1.4), squeeze=False)
        fig.subplots_adjust(left=.075, right=.97, top=.78 if rows == 1 else .88, bottom=.20 if rows == 1 else .10,
                            wspace=.26, hspace=.72)
        fig.text(.075, .94, title, fontsize=19, weight="bold")
        for index, (axis, (key, label)) in enumerate(zip(axes.flat, measures)):
            subset = frame[frame[facet] == key]
            if subset.n.nunique() == 1:
                label += f" · n={int(subset.n.iloc[0])}"
            axis.set_title(label, fontsize=10.5, loc="left", pad=8, weight="bold")
            size_axis(axis, subset.params_b)
            if key not in {"exact_success", "retention"}:
                axis.axhline(0, color="#94a3b8", linewidth=.8, linestyle="--")
            if limits:
                axis.set_ylim(limits[0] - .04, limits[1] + .04)
            if index % columns == 0:
                axis.set_ylabel(ylabel)
            for _, color, marker, keys in checkpoint_groups:
                group = subset[subset.model.isin(keys)].sort_values("params_b")
                axis.plot(group.params_b, group.estimate, color=color, marker=marker, linewidth=1.4, markersize=4.5)
                bounds = group.dropna(subset=["lo", "hi"])
                axis.vlines(bounds.params_b, bounds.lo, bounds.hi, color=color, linewidth=1.2)
        fig.legend(handles=legend, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.53, .009))
        save(fig, output, filename)


def plot_scaling_overview(run, output):
    data = pd.read_csv(run / "matched_confidence_scaling.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.subplots_adjust(left=.10, right=.96, top=.84, bottom=.16, wspace=.24, hspace=.54)
    fig.text(.10, .94, "Confidence signals by checkpoint size", fontsize=19, weight="bold")
    legend = [Line2D([0], [0], color=color, marker=marker, label=name)
              for name, color, marker in zip(SIGNALS.values(), COLORS, MARKERS)]
    for row, family in enumerate(("Qwen2.5", "Gemma 3")):
        for col, (metric, title, baseline) in enumerate([("AUROC", "Correctness", .5), ("Spearman", "Retention", 0)]):
            axis = axes[row, col]
            subset = data[(data.family == family) & (data.metric == metric)]
            size_axis(axis, subset.params_b)
            axis.set_title(f"{family} · {title}", loc="left", fontsize=11, weight="bold")
            axis.axhline(baseline, color="#94a3b8", linewidth=.8, linestyle="--")
            axis.set(ylabel=metric, ylim=((-0.04, 1.04) if metric == "AUROC" else (-1.04, 1.04)))
            for signal, color, marker in zip(SIGNALS, COLORS, MARKERS):
                group = subset[subset.signal == signal].sort_values("params_b")
                axis.plot(group.params_b, group.estimate, color=color, marker=marker, linewidth=1.2, markersize=4.5)
    fig.legend(handles=legend, loc="lower center", ncols=4, frameon=False, bbox_to_anchor=(.53, .012), fontsize=9)
    save(fig, output, "confidence_scaling.png")


def plot_dose_curves(run, output):
    data = pd.read_csv(run / "novel_dose_curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.7))
    fig.subplots_adjust(left=.10, right=.96, top=.83, bottom=.20, wspace=.22, hspace=.54)
    fig.text(.10, .94, "Foil adoption as claimed evidence increases", fontsize=19, weight="bold")
    styles = dict(zip(MODELS, zip(COLORS, MARKERS)))
    for row, curve in enumerate(data.curve.unique()):
        for col, family in enumerate(("Qwen2.5", "Gemma 3")):
            axis = axes[row, col]
            subset = data[(data.curve == curve) & (data.family == family)]
            for key, group in subset.groupby("model"):
                color, marker = styles[key]
                group = group.sort_values("dose")
                axis.plot(group.dose, group.estimate, color=color, marker=marker, linewidth=1.4, markersize=4.5)
            if curve == "Independent records":
                axis.set_xscale("log")
                axis.xaxis.set_minor_locator(NullLocator())
            ticks = sorted(subset.dose.unique())
            axis.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
            axis.set(ylim=(-.04, 1.04), xlabel=curve, ylabel="Foil adoption")
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.set_title(f"{family} · n={int(subset.n.iloc[0])}", loc="left", fontsize=11, weight="bold")
            axis.grid(axis="y", color=GRID, linewidth=.8)
    fig.legend(handles=[Line2D([0], [0], color=color, marker=marker, label=MODELS[key])
                        for key, (color, marker) in styles.items()], loc="lower center", ncols=4,
               frameon=False, bbox_to_anchor=(.53, .034), fontsize=9)
    save(fig, output, "novel_dose_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed evaluation directory")
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#334155",
                         "text.color": "#17253b", "xtick.color": "#334155", "ytick.color": "#17253b",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "xtick.major.size": 0, "ytick.major.size": 0,
                         "savefig.facecolor": "white"})
    for plot in (plot_h2, plot_pressure_outcomes, plot_reliability, plot_scaling_coverage, plot_family_outcomes,
                 plot_scaling_overview, plot_dose_curves):
        plot(args.run, args.output)


if __name__ == "__main__":
    main()
