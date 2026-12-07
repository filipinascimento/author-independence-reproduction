#!/usr/bin/env python3
"""Make compact manuscript/SI prediction figures with editable PDF/SVG text."""

from __future__ import annotations

from pathlib import Path


import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


from . import prediction_styles as helpers

COHORTS = [1950, 1960, 1970, 1980, 1990]
MAIN_LINE_MODELS = ["controls", "citations", "nonbibliometric", "all_signals"]
MAIN_LINE_MARKERS = {"controls": "D", "citations": "s", "nonbibliometric": "^", "all_signals": "o"}
FIVE_LINE_MODELS = ["controls", "citations", "mobility", "topics_outlets", "all_signals"]


def finish(fig, path, synthetic):
    """Keep physical canvas size fixed, embedding text instead of outlines."""
    if synthetic:
        fig.text(.99, .01, "Synthetic brain scores", ha="right", fontsize=6, color="0.35")
    fig.savefig(path.with_suffix(".pdf"), metadata={"Creator": "Matplotlib; embedded TrueType text"})
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    print(path.with_suffix(".pdf"), flush=True)


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(.7)
    ax.tick_params(width=.65, length=3, pad=2)


def boxes(ax, frame, names, labels, colors, lower):
    values = [frame.filter(pl.col("model_set") == name)["oof_auc"].to_numpy() for name in names]
    positions = np.arange(len(names), 0, -1)
    artists = ax.boxplot(values, positions=positions, orientation="horizontal", widths=.65, patch_artist=True,
                        medianprops={"color": "#333333", "linewidth": 1.0},
                        whiskerprops={"color": "#8b9297", "linewidth": .65},
                        capprops={"color": "#8b9297", "linewidth": .65},
                        flierprops={"marker": ".", "markersize": 2.1, "markerfacecolor": "#777777", "markeredgecolor": "none"})
    for box, name in zip(artists["boxes"], names):
        box.set(facecolor=colors[name], edgecolor=colors[name], alpha=.64, linewidth=.7)
    ax.set_yticks(positions, [labels[name] for name in names])
    ax.set(xlim=(lower, 1.0), ylim=(.3, len(names) + .7), xlabel="AUROC across target ages")
    ax.set_xticks(np.arange(lower, 1.01, .1 if lower == .5 else .2))
    ax.axvline(.5, color="#aaaaaa", linewidth=.6, linestyle="--", zorder=0)
    ax.tick_params(axis="y", length=0, pad=4)
    clean_axes(ax)


def curve(ax, rows, models, labels, colors, xcolumn="landmark_age", ylim=(0, 1), cohort=None, markers=None):
    for name in models:
        part = rows.filter(pl.col("model_set") == name).sort(xcolumn)
        style = {"linewidth": 1.5 if name == "all_signals" else 1.15}
        if markers is not None:
            style.update(marker=markers[name], markersize=2.5, markeredgecolor="white",
                         markeredgewidth=.35, linewidth=1.1 if name == "all_signals" else .85)
        ax.plot(part[xcolumn], part["oof_auc"], color=colors[name], label=labels[name],
                **style)
    ax.axhline(.5, color="#b0b0b0", linewidth=.6, linestyle="--", zorder=0)
    ax.set_ylim(*ylim)
    if cohort is not None:
        ax.text(.04, .96, str(cohort), transform=ax.transAxes, va="top", fontsize=8, fontweight="bold")
    clean_axes(ax)


def plot_prediction(results: Path, figures: Path, synthetic: bool,
                    conditional_path: Path | None = None, summary_dir: Path | None = None) -> None:
    summary_dir = results if summary_dir is None else summary_dir
    si_dir = figures / "supplementary_figures"
    labels = dict(helpers.MODEL_LABELS)
    labels.update({"nonbibliometric": "Structural signals*", "bibliometric_mobility": "Citations + prod. + mobility",
                   "mobility_topics": "Mobility + topics", "mobility_collaboration_topics": "Mobility + collab. + topics"})
    colors = {**helpers.COLORS, "mobility_topics": "#7777a7", "mobility_collaboration_topics": "#28886c"}
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.3,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.unicode_minus": False, "savefig.facecolor": "white"})
    figures.mkdir(parents=True, exist_ok=True)
    annual = pl.read_parquet(results / "59_signal_auc.parquet").filter(pl.col("status") == "ok")
    last3 = annual.filter(pl.col("window") == "last_3")
    dense = pl.read_parquet(results / "63_landmark_grid_auc.parquet").filter(pl.col("status") == "ok")
    age2 = pl.read_parquet(results / "60_landmark2_ever_auc.parquet")
    landmark = pl.concat([dense.select("first_year", "landmark_age", "model_set", "oof_auc"),
                          age2.select("first_year", "landmark_age", "model_set", "oof_auc")]).filter(pl.col("landmark_age") <= 20)
    common = pl.read_csv(results / "66_common_risk_auc.csv")
    si_dir.mkdir(parents=True, exist_ok=True)

    # Main Figure 6: full model-set boxes for 1990 and a 2 x 2 future-onset grid.
    fig = plt.figure(figsize=(6.7, 4.8))
    ax_a = fig.add_axes([.245, .18, .255, .75])
    boxes(ax_a, last3.filter(pl.col("first_year") == 1990), helpers.MODEL_ORDER, labels, colors, .5)
    ax_a.tick_params(axis="y", labelsize=7.2)
    ax_a.tick_params(axis="x", labelsize=7.2)
    ax_a.set_xlabel("AUROC across target ages", fontsize=8)
    right_axes = []
    for index, year in enumerate([1960, 1970, 1980, 1990]):
        ax = fig.add_axes([.595 + .215 * (index % 2), .575 - .395 * (index // 2), .175, .355])
        curve(ax, landmark.filter(pl.col("first_year") == year), MAIN_LINE_MODELS,
              labels, colors, ylim=(.5, 1), cohort=year, markers=MAIN_LINE_MARKERS)
        ax.set(xlim=(1.65, 20.35), xticks=[2, 5, 10, 15, 20], yticks=[.5, .75, 1])
        if index < 2:
            ax.tick_params(labelbottom=False)
        if index % 2:
            ax.tick_params(labelleft=False)
        right_axes.append(ax)
    fig.text(.015, .97, "a", fontsize=11, fontweight="bold", va="top")
    fig.text(.555, .97, "b", fontsize=11, fontweight="bold", va="top")
    fig.text(.532, .56, "AUROC", fontsize=8, rotation=90, va="center")
    fig.text(.79, .105, "Information cutoff, active age L", fontsize=8, ha="center")
    handles, legend_labels = right_axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.775, .005),
               ncol=2, frameon=False, handlelength=1.5, columnspacing=1.0, fontsize=7.2)
    finish(fig, figures / "figure6_prediction_harmonized", synthetic)

    for year in COHORTS:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        boxes(ax, last3.filter(pl.col("first_year") == year), helpers.MODEL_ORDER, labels, colors, 0)
        ax.tick_params(labelsize=8.5)
        fig.subplots_adjust(left=.35, right=.98, bottom=.12, top=.98)
        finish(fig, si_dir / (f"prediction_box_{year}" + ("_harmonized" if year >= 1970 else "")), synthetic)

    for kind, data, xcolumn, models in (
        ("prediction_age_curves_harmonized", last3, "target_age", FIVE_LINE_MODELS),
        ("prediction_landmark_five_signals_harmonized", landmark, "landmark_age", FIVE_LINE_MODELS),
        ("prediction_fixed_risk_harmonized", common, "landmark_age", ["controls", "mobility_collaboration_topics", "all_signals"]),
    ):
        fig, axes = plt.subplots(3, 2, figsize=(6.8, 6.4), sharex=True, sharey=True)
        for ax, year in zip(axes.flat, COHORTS):
            curve(ax, data.filter(pl.col("first_year") == year), models, labels, colors, xcolumn=xcolumn, cohort=year)
            if kind == "prediction_age_curves_harmonized":
                ax.set(xlim=(2, 30), xticks=[5, 10, 15, 20, 25, 30])
            elif kind == "prediction_fixed_risk_harmonized":
                ax.set(xlim=(1.8, 5.2), xticks=[2, 3, 5])
            else:
                ax.set(xlim=(2, 20), xticks=[2, 5, 10, 15, 20])
        axes.flat[-1].axis("off")
        legend_h, legend_l = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(legend_h, legend_l, loc="center", frameon=False, fontsize=8)
        fig.supxlabel("Target active age X" if xcolumn == "target_age" else "Information cutoff, active age L", fontsize=9)
        fig.supylabel("Out-of-fold AUROC", fontsize=9)
        fig.subplots_adjust(left=.10, right=.98, top=.98, bottom=.09, hspace=.16, wspace=.15)
        finish(fig, si_dir / kind, synthetic)

    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    curve(ax, landmark.filter(pl.col("first_year") == 1950), MAIN_LINE_MODELS, labels, colors)
    ax.set(xlim=(2, 20), xticks=[2, 5, 10, 15, 20], xlabel="Information cutoff, active age L", ylabel="Out-of-fold AUROC")
    ax.legend(loc="lower right", frameon=False)
    fig.subplots_adjust(left=.14, right=.98, bottom=.18, top=.98)
    finish(fig, si_dir / "prediction_landmark_1950", synthetic)

    early = pl.read_csv(results / "65_early_landmark_auc.csv")
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 2.7), sharey=True)
    for ax, year in zip(axes, COHORTS):
        curve(ax, early.filter(pl.col("first_year") == year), FIVE_LINE_MODELS, labels, colors, cohort=year)
        ax.set(xlim=(1.8, 5.2), xticks=[2, 3, 5])
    fig.supylabel("Out-of-fold AUROC", fontsize=8)
    fig.supxlabel("Information through active age L", y=.16, fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=7.3)
    fig.subplots_adjust(left=.085, right=.99, top=.98, bottom=.32, wspace=.18)
    finish(fig, si_dir / "prediction_early_cutoffs_harmonized", synthetic)

    # Compare windows on their shared target ages to avoid an age-composition artifact.
    common_window_rows = []
    windows = ["last_1", "last_3", "last_5", "all_history"]
    for year in COHORTS:
        subset = annual.filter(pl.col("first_year") == year)
        common_ages = subset.group_by("target_age").agg(pl.len().alias("n_cells")).filter(pl.col("n_cells") == 4 * 15)["target_age"].to_list()
        summary = subset.filter(pl.col("target_age").is_in(common_ages)).group_by("window", "model_set").agg(
            pl.col("oof_auc").median().alias("median_auc"), pl.len().alias("n_ages")
        ).with_columns(pl.lit(year).alias("first_year"))
        common_window_rows.append(summary)
    window_metrics = pl.concat(common_window_rows).sort("first_year", "window", "model_set")
    window_metrics.write_csv(summary_dir / "67_matched_age_window_summary.csv")
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 2.9), sharey=True)
    for ax, year in zip(axes, COHORTS):
        for name in MAIN_LINE_MODELS:
            part = window_metrics.filter((pl.col("first_year") == year) & (pl.col("model_set") == name))
            values = [part.filter(pl.col("window") == window)["median_auc"].item() for window in windows]
            ax.plot(range(4), values, color=colors[name], label=labels[name], marker="o", markersize=3, linewidth=1.2)
        ax.set(xticks=range(4), xticklabels=["1", "3", "5", "All"], ylim=(0, 1))
        ax.text(.05, .96, str(year), transform=ax.transAxes, va="top", fontweight="bold")
        ax.axhline(.5, color="#aaaaaa", linestyle="--", linewidth=.6)
        clean_axes(ax)
    fig.supylabel("Median AUROC over common target ages", fontsize=8)
    fig.supxlabel("Number of preceding active years", y=.16, fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.3)
    fig.subplots_adjust(left=.085, right=.99, top=.98, bottom=.32, wspace=.18)
    finish(fig, si_dir / "prediction_window_sensitivity_harmonized", synthetic)

    ablation = pl.read_csv(results / "55_age18_ablation.csv", schema_overrides={"first_year": pl.Int64}).filter(pl.col("ablation_type") == "family")
    families = ["citations", "productivity", "mobility", "collaboration", "team_size", "authorship_roles", "topics_outlets"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    cohort_colors = ["#4b6b9b", "#7298b6", "#7d66aa", "#c67a49", "#b55055"]
    for j, year in enumerate(COHORTS):
        part = ablation.filter(pl.col("first_year") == year)
        for i, family in enumerate(families):
            rows = part.filter(pl.col("omitted_signal") == family)
            if rows.is_empty():
                continue
            row = rows.row(0, named=True)
            value = row["auc_drop_when_omitted"]
            ax.errorbar(value, len(families)-1-i+(j-2)*.13,
                        xerr=[[max(0, value-row["drop_ci_low"])] ,[max(0, row["drop_ci_high"]-value)]],
                        fmt="o", markersize=3, color=cohort_colors[j], linewidth=.75,
                        label=str(year) if i == 0 else None)
    ax.axvline(0, color="#aaaaaa", linestyle="--", linewidth=.7)
    ax.set(yticks=range(len(families)), yticklabels=[labels[name] for name in families[::-1]],
           xlabel="AUROC(full model) − AUROC(without family)", xlim=(-.09, .41))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.12))
    clean_axes(ax)
    fig.subplots_adjust(left=.20, right=.98, bottom=.14, top=.87)
    finish(fig, si_dir / "prediction_age18_ablation_harmonized", synthetic)

    keys = ["first_year", "target_age", "window", "model_set"]
    conditional = pl.read_parquet(conditional_path or results / "conditional_timing.parquet").join(
        annual.select(*keys, pl.col("oof_auc").alias("all_eligible_auc")), on=keys, how="inner"
    ).filter(pl.col("status") == "ok")
    conditional.group_by("first_year", "window", "model_set").agg(
        pl.len().alias("evaluable_target_ages"),
        pl.col("oof_auc").median().alias("restricted_median_auroc"),
        pl.col("all_eligible_auc").median().alias("all_eligible_median_auroc"),
    ).sort("first_year", "window", "model_set").write_csv(summary_dir / "conditional_timing_summary.csv")

    fig, axes = plt.subplots(2, 3, figsize=(8, 5), sharex=True, sharey=True, layout="constrained")
    for ax, year in zip(axes.flat, COHORTS):
        rows = conditional.filter((pl.col("window") == "last_3") & (pl.col("first_year") == year))
        curve(ax, rows, MAIN_LINE_MODELS, labels, colors, xcolumn="target_age", cohort=year,
              markers=MAIN_LINE_MARKERS)
        reference = rows.filter(pl.col("model_set") == "all_signals").sort("target_age")
        ax.plot(reference["target_age"], reference["all_eligible_auc"], color="0.6",
                ls="--", label="All signals, all eligible scientists")
        ax.set_xlim(4, 29)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.supxlabel("Target active age")
    fig.supylabel("Out-of-fold AUROC")
    finish(fig, si_dir / "prediction_conditional_timing", synthetic)
