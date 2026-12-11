"""Recompute the descriptive endpoints, clustering, and sensitivity figures."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from tqdm.auto import tqdm

from .openalex import FIRST_COHORT, LAST_COHORT, OBSERVATION_END, PREDICTION_COHORTS

COHORTS = np.arange(FIRST_COHORT, LAST_COHORT + 1)
DOMAINS = ["Life Sciences", "Social Sciences", "Physical Sciences", "Health Sciences"]
GROUPS = [
    ["Overall", *DOMAINS],
    ["Male", "Female"],
    ["Top 10% cited", "Others"],
]
COLORS = dict(zip(
    sum(GROUPS, []),
    ["#222222", "#3a8955", "#e47e31", "#446aa2", "#a8497e",
     "#416da9", "#d96c9a", "#bd584c", "#5782a1"],
    strict=True,
))
MAIN_COLORS = dict(zip(
    sum(GROUPS, []),
    ["#333333", "#7b70b5", "#f1776e", "#00b5d9", "#fcbb45",
     "#87b8e0", "#de8ca6", "#f96148", "#6395eb"],
    strict=True,
))
SUFFIXES = (
    "", "_gender", "_citation", "_tta", "_fig3A_tta_domain_name",
    "_fig3B_tta_gender_clean", "_fig3C_tta_citation_group", "_fig3D_si_domain_name",
    "_fig3E_si_gender_clean", "_fig3F_si_citation_group",
)
THRESHOLDS = [.10, .20, .30, .40, .50, .85, .90, .95]
DURATIONS = [1, 2, 3]
MAX_AGES = OBSERVATION_END - FIRST_COHORT + 1
DESCRIPTIVE_GAP = 4
DESCRIPTIVE_WINDOW = 30


def save(fig, path: Path, synthetic: bool):
    if synthetic:
        fig.text(.99, .01, "Synthetic brain scores", ha="right", fontsize=7, color="0.35")
    fig.savefig(path)
    plt.close(fig)


def first_onset(above: np.ndarray, duration: int, limit: int) -> np.ndarray:
    """Find one-based onset ages; zero denotes no completed streak."""
    stop = min(limit, above.shape[1])
    confirmed = above[:, :stop - duration + 1].copy()
    for offset in range(1, duration):
        confirmed &= above[:, offset:stop - duration + 1 + offset]
    return np.where(confirmed.any(axis=1), confirmed.argmax(axis=1) + 1, 0)


def elapsed_onset(active, calendar_to_active):
    """Find the first qualifying active-year pair and date its start in elapsed years."""
    ever = first_onset(active >= .50, 2, MAX_AGES)
    elapsed = (calendar_to_active == ever[:, None]).argmax(axis=1)
    within_window = (ever > 0) & (elapsed <= DESCRIPTIVE_WINDOW)
    return ever, np.where(within_window, elapsed, np.nan)


def persistence(active: np.ndarray, active_onset: np.ndarray, threshold: float):
    selected = np.arange(1, active.shape[1] + 1) > active_onset[:, None]
    observed = (np.isfinite(active) & selected).sum(axis=1)
    high = ((active >= threshold) & selected).sum(axis=1)
    return (active_onset > 0) & (observed > 0) & (2 * high >= observed)


def group_memberships(authors, mask):
    """Rank within cohort and domain, with author ID as the citation tie-break."""
    sub = authors.filter(pl.Series(mask)).with_row_index("subset_index")
    field = pl.col("domain_id")
    ranked = sub.filter(
        field.is_in(["1", "2", "3", "4"]) & pl.col("career_citations").is_not_null()
    ).sort(
        ["first_year", "domain_id", "career_citations", "author_id"],
        descending=[False, False, True, False],
    ).with_columns(
        (pl.col("author_id").cum_count().over("first_year", "domain_id")
         <= (pl.len().over("first_year", "domain_id") / 10).ceil()).alias("top")
    )
    n = sub.height
    top = np.zeros(n, dtype=bool)
    others = np.zeros(n, dtype=bool)
    top[ranked["subset_index"].to_numpy()] = ranked["top"].to_numpy()
    others[ranked["subset_index"].to_numpy()] = ~ranked["top"].to_numpy()
    return [np.ones(n, dtype=bool),
            *[sub.select((field == key).fill_null(False)).to_series().to_numpy()
              for key in ["1", "2", "3", "4"]],
            *[sub.select((pl.col("gender") == key).fill_null(False)).to_series().to_numpy()
              for key in ["male", "female"]], top, others]


def summarize(values, year_indices, memberships):
    stats = []
    for member in memberships:
        keep = member & np.isfinite(values)
        y, v = year_indices[keep], values[keep]
        count = np.bincount(y, minlength=len(COHORTS))
        total = np.bincount(y, weights=v, minlength=len(COHORTS))
        squares = np.bincount(y, weights=v**2, minlength=len(COHORTS))
        mean = np.divide(total, count, out=np.full(len(COHORTS), np.nan), where=count > 0)
        variance_sum = np.maximum(0, squares - total * np.nan_to_num(mean))
        se2 = np.divide(variance_sum, count * (count - 1), out=np.full(len(COHORTS), np.nan), where=count > 1)
        stats.append((mean, 1.96 * np.sqrt(se2), count))
    return stats


def make_matrices(annual: Path):
    rows = pl.scan_parquet(annual)
    authors = rows.select("author_id", "first_year", "career_length", "paper_count",
                          "max_gap_year", "domain_id", "gender", "career_citations").unique(
        subset=["author_id"]
    ).sort("author_id").collect(engine="streaming")
    data = rows.select("author_id", "active_age", "publication_year", "score", "team_sum", "team_n").join(
        authors.select("author_id", "first_year").with_row_index("index").lazy(),
        on="author_id", how="inner",
    ).collect(engine="streaming")
    index = data["index"].to_numpy()
    active_age = data["active_age"].to_numpy() - 1
    cal_age = (data["publication_year"] - data["first_year"]).to_numpy()
    shape = (authors.height, MAX_AGES)
    active, calendar = (np.full(shape, np.nan, dtype=np.float32) for _ in range(2))
    calendar_to_active = np.zeros(shape, dtype=np.uint8)
    active[index, active_age] = data["score"].to_numpy()
    calendar[index, cal_age] = data["score"].to_numpy()
    calendar_to_active[index, cal_age] = active_age + 1
    teams = (index, active_age, data["team_sum"].fill_null(0).to_numpy(),
             data["team_n"].fill_null(0).to_numpy())
    return authors, active, calendar, calendar_to_active, teams


def draw_lines(ax, stats, names, scale=1, bands=False, colors=COLORS, linewidth=1):
    for name in names:
        mean, half_width, _ = stats[sum(GROUPS, []).index(name)]
        ax.plot(COHORTS, scale * mean, color=colors[name], label=name, lw=linewidth)
        if bands:
            ax.fill_between(COHORTS, scale * (mean - half_width), scale * (mean + half_width),
                            color=colors[name], alpha=.14, lw=0)


def density(ax, values, window, color, label="", line=True):
    if not len(values):
        return
    density, edges = np.histogram(values, bins=np.arange(.5, window + 1.5), density=True)
    ax.stairs(density, edges, color=color, label=label)
    if line:
        ax.axvline(values.mean(), color=color, ls=":", lw=.9)


def figure_cluster(authors, active, output, metrics, synthetic):
    cohort = authors["first_year"].is_between(1988, 1992).to_numpy()
    eligible = np.flatnonzero(cohort & np.isfinite(active[:, 29]))
    if len(eligible) < 6:
        raise ValueError("Figure 1 requires at least six authors with 30 active years in 1988–1992.")
    rng = np.random.default_rng(42)
    selected = rng.choice(eligible, min(len(eligible), 10_000), replace=False)
    trajectories = active[selected, :30]
    elbow = []
    for k in tqdm(range(2, min(10, len(selected)) + 1), desc="Cluster counts"):
        fitted = KMeans(n_clusters=k, n_init=10, random_state=42).fit(trajectories)
        elbow.append((k, fitted.inertia_))
        if k == 6:
            model = fitted
    pl.DataFrame(elbow, schema=["k", "inertia"], orient="row").write_csv(metrics / "cluster_elbow.csv")

    persist_cluster_results(
        trajectories, model.labels_, model.cluster_centers_, authors["author_id"].gather(selected),
        output, metrics, synthetic, rng,
    )


def figure_archived_cluster(prefix, output, metrics):
    assignments = pl.read_parquet(f"{prefix}_assignments.parquet").filter(pl.col("k") == 6).sort("series_id")
    raw = pl.read_parquet(f"{prefix}_raw_timeseries.parquet").sort("series_id", "time")
    centers = pl.read_parquet(f"{prefix}_centroids.parquet").filter(pl.col("k") == 6).sort("cluster", "time")
    trajectories = raw["brain_probability"].to_numpy().reshape(-1, 30)
    center_matrix = centers["value"].to_numpy().reshape(6, 30)
    if raw["series_id"].gather_every(30).to_list() != assignments["series_id"].to_list():
        raise ValueError("Archived cluster assignments and raw series IDs differ")
    pl.read_parquet(f"{prefix}_metrics.parquet").write_csv(metrics / "cluster_elbow.csv")
    persist_cluster_results(
        trajectories, assignments["cluster"].to_numpy(), center_matrix, assignments["author_id"],
        output, metrics, False, np.random.default_rng(42),
    )


def persist_cluster_results(trajectories, labels, centers, authors, output, metrics, synthetic, rng):
    def order_key(i):
        center = centers[i]
        hits = np.flatnonzero(center >= .5)
        if not len(hits):
            return 0, center.mean()
        if center[-5:].mean() < .5:
            return 1, hits[0]
        return 2, hits[0]

    order = sorted(range(6), key=order_key)
    remap = {cluster: rank + 1 for rank, cluster in enumerate(order)}
    pl.DataFrame({"author_id": authors, "cluster": [remap[i] for i in labels]}).write_parquet(
        metrics / "clusters.parquet"
    )
    pl.DataFrame(centers[order], schema=[str(age) for age in range(1, 31)]
                 ).with_row_index("cluster", offset=1).write_csv(metrics / "cluster_centroids.csv")
    fig, axs = plt.subplots(2, 3, figsize=(10, 5), sharex=True, sharey=True, layout="constrained")
    ages = np.arange(1, 31)
    for i, cluster in enumerate(order):
        ax = axs[i % 2, i // 2]
        members = trajectories[labels == cluster]
        shown = rng.choice(len(members), min(len(members), 120), replace=False)
        ax.plot(ages, members[shown].T, color="0.4", alpha=.09, lw=.5, rasterized=True)
        ax.plot(ages, centers[cluster], color="#bb2f33", lw=2)
        ax.set(title=f"{chr(97+i)}   Cluster {i+1} ({100*len(members)/len(trajectories):.1f}%)",
               xlim=(1, 30), ylim=(0, 1), yticks=[0, .5, 1])
    fig.supxlabel("Active years since career entry")
    fig.supylabel("Mean annual brain probability")
    save(fig, output / "figure 1.pdf", synthetic)


def main_plots(authors, active, calendar_to_active, teams, output, metrics, synthetic):
    mask = authors["max_gap_year"].to_numpy() <= DESCRIPTIVE_GAP
    selected = active[mask]
    year = authors["first_year"].to_numpy()[mask]
    gender_labels = pl.col("gender").replace({"mostly_male": "male", "mostly_female": "female"})
    memberships = group_memberships(authors.with_columns(gender_labels), mask)
    indices = year - FIRST_COHORT
    ever, time = elapsed_onset(selected, calendar_to_active[mask])
    onset = np.where(np.isfinite(time), ever, 0)
    sustained = persistence(selected, onset, .50).astype(float)
    summaries = [summarize(values, indices, memberships)
                 for values in [(ever == 0).astype(float), time, sustained]]
    entries = []
    for name, stats in zip(["never", "time_to_independence", "sustained"], summaries, strict=True):
        for group, (mean, ci, n) in zip(sum(GROUPS, []), stats, strict=True):
            for cohort, value, half_width, size in zip(COHORTS, mean, ci, n, strict=True):
                entries.append((name, group, cohort, value, half_width, size))
    pl.DataFrame(entries, schema=["measure", "group", "first_year", "value", "ci_half_width", "n"],
                 orient="row").write_csv(metrics / "descriptive_summary.csv")

    figure_cohort_trends("figure2.pdf", summaries[:1], (12, 4), output, synthetic)
    figure_timing(year, time, output, synthetic)
    figure_team_size(mask, year, memberships, onset, time, teams, output, synthetic)
    figure_cohort_trends("figure5.pdf", summaries[1:], (12, 7.1), output, synthetic)


def figure_timing(year, time, output, synthetic):
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.5), sharey=True, layout="constrained")
    for ax, cohort in zip(axes, PREDICTION_COHORTS, strict=True):
        values = time[(year == cohort) & np.isfinite(time)]
        ax.set(title=str(cohort), xlim=(0, DESCRIPTIVE_WINDOW + 5), xticks=[0, 10, 20, 30])
        ax.title.set_fontsize(16)
        ax.tick_params(labelsize=14)
        if len(values):
            mean = values.mean()
            if np.ptp(values) > 0:
                kde = gaussian_kde(values)
                bandwidth = np.sqrt(kde.covariance[0, 0])
                points = np.linspace(values.min() - 3 * bandwidth, values.max() + 3 * bandwidth, 200)
                heights = kde(points)
                ax.fill_between(points, 0, heights, color="#75add0", alpha=.37)
                ax.plot(points, heights, color="#377aab", lw=1.4)
            ax.axvline(mean, color="#b62c42", ls="--", lw=1.1)
            ax.text(.97, .94, f"Mean: {mean:.1f}", ha="right", va="top", transform=ax.transAxes, fontsize=14)
    axes[0].set_ylabel("Density", fontsize=16)
    fig.supxlabel("Elapsed calendar years to independence", fontsize=14)
    save(fig, output / "figure3.pdf", synthetic)


def figure_team_size(mask, year, memberships, onset, time, teams, output, synthetic):
    index, age, team_sum, team_n = teams
    onset_by_index = np.zeros(len(mask), dtype=np.int16)
    onset_by_index[mask] = onset
    pre = (age + 1 < onset_by_index[index]) & (team_n > 0)
    total = np.bincount(index[pre], weights=team_sum[pre], minlength=len(mask))[mask]
    number = np.bincount(index[pre], weights=team_n[pre], minlength=len(mask))[mask]
    team = np.divide(total, number, out=np.full(len(total), np.nan), where=number > 0)
    team_bins = np.digitize(team, [2, 5, 10, 20, 50], right=True)
    fig, axes = plt.subplots(4, 5, figsize=(16.25, 8), sharex=True, sharey=True, layout="constrained")
    for j, cohort in enumerate(PREDICTION_COHORTS):
        axes[0, j].set_title(str(cohort), fontweight="bold")
        for i, domain in enumerate(DOMAINS):
            ax = axes[i, j]
            sub = (year == cohort) & memberships[1 + i] & np.isfinite(team)
            groups = [time[sub & (team_bins == k)] for k in range(6)]
            present = [k for k, group in enumerate(groups) if len(group)]
            samples = [groups[k] for k in present]
            means = [sample.mean() for sample in samples]
            intervals = [1.96 * sample.std(ddof=1) / np.sqrt(len(sample)) if len(sample) > 1 else np.nan
                         for sample in samples]
            ax.errorbar(present, means, yerr=intervals, color=MAIN_COLORS[domain],
                        fmt="o-", capsize=2.5, lw=1.2, ms=4)
            if j == 0:
                ax.set_ylabel(domain)
    for ax in axes[-1]:
        ax.set_xticks(range(6), ["1–2", "3–5", "6–10", "11–20", "21–50", ">50"], rotation=35)
    axes[0, 0].set(xlim=(-.25, 5.25), ylim=(0, max(40, axes[0, 0].get_ylim()[1])))
    fig.supxlabel("Mean pre-independence team size")
    fig.supylabel("Elapsed calendar years to independence")
    save(fig, output / "figure4.pdf", synthetic)


def figure_cohort_trends(filename, summaries, figsize, output, synthetic):
    prevalence = len(summaries) == 1
    fig, axes = plt.subplots(len(summaries), 3, figsize=figsize, sharex=True, sharey="row",
                             layout="constrained", squeeze=False)
    for row, stats in enumerate(summaries):
        for col, groups in enumerate(GROUPS):
            ax = axes[row, col]
            draw_lines(ax, stats, groups, scale=100 if prevalence else 1, bands=not prevalence and row == 0,
                       colors=MAIN_COLORS, linewidth=1.55)
            ax.set_title(chr(97 + 3*row + col), loc="left", fontweight="bold")
            if row == 0:
                ax.legend()
        if prevalence:
            axes[row, 0].set_ylabel("Never independent (%)")
        else:
            axes[row, 0].set_ylabel(["Elapsed years to independence", "Proportion sustained"][row])
    axes[0, 0].set(xlim=(COHORTS[0], COHORTS[-1]), xticks=range(COHORTS[0], COHORTS[-1] + 1, 10))
    fig.supxlabel("Career starting year")
    save(fig, output / filename, synthetic)


def sensitivity(authors, active, calendar, calendar_to_active, output, synthetic, windows=(30, 40)):
    definitions = list(product(THRESHOLDS, DURATIONS))
    for window, metric, gap in tqdm(
        product(windows, ("active_year", "calendar_year"), (2, 4, 6)),
        total=6*len(windows), desc="Supplementary specifications",
    ):
        spec = (6 if window == 40 else 0) + (3 if metric == "calendar_year" else 0) + (gap // 2 - 1)
        mask = (
            (authors["max_gap_year"].to_numpy() <= gap)
            & (authors["career_length"].to_numpy() >= window)
            & (authors["paper_count"].to_numpy() >= window)
            & (authors["first_year"].to_numpy() <= OBSERVATION_END-window)
        )
        years = authors["first_year"].to_numpy()[mask]
        memberships = group_memberships(authors, mask)
        scores = (active if metric == "active_year" else calendar)[mask]
        active_scores = scores if metric == "active_year" else active[mask]
        age_map = calendar_to_active[mask] if metric == "calendar_year" else None
        result = {}
        for threshold, duration in definitions:
            onset = first_onset(scores >= threshold, duration, window)
            ever = first_onset(scores >= threshold, duration, MAX_AGES)
            active_onset = onset if age_map is None else np.where(
                onset > 0, age_map[np.arange(len(onset)), onset - 1], 0
            )
            sustained = persistence(active_scores, active_onset, threshold).astype(float)
            values = [(ever == 0).astype(float), np.where(onset > 0, onset, np.nan), sustained]
            result[threshold, duration] = (
                [summarize(x, years - FIRST_COHORT, memberships) for x in values],
                [onset[(years == cohort) & (onset > 0)] for cohort in PREDICTION_COHORTS],
            )
        title = f"Maximum gap {gap} years · {window}-year career window · {metric.replace('_', ' ')}"
        for family, suffix in enumerate(SUFFIXES):
            name = f"figure_S{family*12+spec+1:02d}_gap{gap}_career{window}_{metric}{suffix}.pdf"
            if family == 3:
                fig, axes = plt.subplots(8, 5, figsize=(13, 15), sharex=True, layout="constrained")
                for i, threshold in enumerate(THRESHOLDS):
                    axes[i, 0].set_ylabel(f"{threshold:.0%}")
                    for j, cohort in enumerate(PREDICTION_COHORTS):
                        ax = axes[i, j]
                        for duration, color in zip(DURATIONS, ["#466b9b", "#ad5053", "#568561"], strict=True):
                            density(ax, result[threshold, duration][1][j], window, color, f"{duration} year(s)")
                        if i == 0:
                            ax.set_title(str(cohort))
                axes[0, 0].legend(frameon=False, fontsize=7)
                fig.supxlabel("Time to independence (years)")
                fig.supylabel("Density by probability threshold")
            else:
                stat = 0 if family < 3 else (1 if family < 7 else 2)
                group_names = GROUPS[(family if family < 3 else family-1) % 3]
                fig, axes = plt.subplots(8, 3, figsize=(12, 15), sharex=True, layout="constrained")
                for ax, (threshold, duration) in zip(axes.flat, definitions, strict=True):
                    draw_lines(ax, result[threshold, duration][0][stat], group_names, 100 if stat == 0 else 1,
                               bands=stat == 1)
                    ax.set_title(f"{threshold:.0%} · {duration} year(s)", fontsize=8)
                axes[0, 0].legend(frameon=False, fontsize=6)
                fig.supxlabel("Career starting year")
                fig.supylabel(["Never independent (%)", "Years to independence", "Sustained fraction"][stat])
            fig.suptitle(title)
            save(fig, output / name, synthetic)


def plot_descriptive(annual, figures, metrics, synthetic, supplementary=True,
                     annual40=None, cluster_prefix=None):
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    figures.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    authors, active, calendar, calendar_to_active, teams = make_matrices(annual)
    if cluster_prefix is None:
        figure_cluster(authors, active, figures, metrics, synthetic)
    else:
        figure_archived_cluster(cluster_prefix, figures, metrics)
    with mpl.rc_context({"font.size": 11.5, "axes.titlesize": 12, "axes.labelsize": 11.5,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 9,
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False}):
        main_plots(authors, active, calendar_to_active, teams, figures, metrics, synthetic)
    if supplementary:
        output = figures / "supplementary_figures"
        output.mkdir(exist_ok=True)
        windows = (30, 40) if annual40 is None else (30,)
        sensitivity(authors, active, calendar, calendar_to_active, output, synthetic, windows)
        if annual40 is not None:
            del authors, active, calendar, calendar_to_active, teams
            authors, active, calendar, calendar_to_active, _ = make_matrices(annual40)
            sensitivity(authors, active, calendar, calendar_to_active, output, synthetic, (40,))
