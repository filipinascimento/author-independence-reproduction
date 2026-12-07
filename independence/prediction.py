"""Refit the annual, future-onset, fixed-sample and conditional timing models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from . import model_helpers as models
from .annual_signals import build_annual_signals
from .outcomes import first_sustained_rise

CONTROL_COLUMNS = ["author_id", "event", "fold", "first_year_domain", "prior_gap_years"]
COMMON_CUTOFFS = [2, 3, 5]
STRICT_STRUCTURAL = "mobility_collaboration_topics"
N_BOOTSTRAPS = 300
SMOKE_AGES = (4, 8, 12, 18, 24, 28, 30)
SMOKE_CUTOFFS = (2, 3, 5, 10, 15, 20)


def make_panel(data: Path, annual: pl.LazyFrame, metrics: Path):
    timeline = annual.filter(pl.col("predict")).with_columns(
        (pl.lit("A") + pl.col("author_id").cast(pl.String)).alias("author_id")
    )
    works = pl.scan_parquet(data / "predictor_works.parquet")
    citations = pl.scan_parquet(data / "citation_years.parquet")
    years = timeline.select(
        pl.col("author_id").alias("author_id_compact"), "publication_year", "active_age"
    ).with_columns(pl.col("active_age").cast(pl.Int32))
    panel = build_annual_signals(years, works, citations).collect(engine="streaming")
    panel.write_parquet(metrics / "annual_signals.parquet")
    return panel, build_outcomes(timeline, works, metrics)


def build_outcomes(timeline, works, metrics):
    domains = works.filter(pl.col("active_age") == 1).group_by("author_id").agg(
        pl.col("domain_id").drop_nulls().mode().sort().first().alias("first_year_domain")
    )
    outcomes = first_sustained_rise(timeline.rename({"score": "avg_brain_prob"})).join(
        domains, on="author_id", how="left"
    ).with_columns(
        pl.col("first_year_domain").fill_null("Unknown"),
        pl.col("author_id").map_elements(
            lambda value: models.fold_for_author(value, models.N_FOLDS), return_dtype=pl.Int64
        ).alias("fold"),
    ).collect(engine="streaming")
    outcomes.write_parquet(metrics / "prediction_outcomes.parquet")
    return outcomes


def feature_frame(panel, authors, cutoff, window):
    prior = panel.filter(pl.col("active_age") <= cutoff).join(
        authors.select("author_id"), on="author_id", how="semi"
    )
    coverage = prior.group_by("author_id").agg(
        pl.col("gap_years_before_age").sum().alias("prior_gap_years"),
        pl.col("active_age").n_unique().alias("ages_covered"),
        pl.col("openalex_year_covered").min().alias("covered"),
    ).filter((pl.col("ages_covered") == cutoff) & (pl.col("covered") == 1))
    summary = models.summarize_window(prior, cutoff + 1, window)
    features = [name for name in summary.columns if name not in {
        "author_id", "minimum_feature_age", "maximum_feature_age", "feature_years"
    }]
    frame = authors.join(coverage, on="author_id", how="inner").join(
        summary, on="author_id", how="inner"
    ).sort("author_id")
    expected = cutoff if window is None else window
    if frame.filter(
        (pl.col("feature_years") != expected) | (pl.col("maximum_feature_age") != cutoff)
    ).height:
        raise AssertionError("Prediction features do not match the requested pre-event window")
    transforms = [pl.col(name).clip(lower_bound=0).log1p().alias(name) for name in features
                  if name.startswith(models.LOG_COUNT_PREFIXES) and not name.endswith("_change_per_age")]
    return frame.select(*CONTROL_COLUMNS, *features).with_columns(transforms).to_pandas(), features


def enough_events(frame):
    target = frame.event.to_numpy()
    if min(int(target.sum()), int((1 - target).sum())) < models.MIN_TOTAL_EVENTS:
        return False
    for fold in np.unique(frame.fold):
        train = target[frame.fold != fold]
        if min(int(train.sum()), int((1 - train).sum())) < models.MIN_TRAIN_EVENTS:
            return False
    return True


def fit_scores(frame, features, specifications):
    if not enough_events(frame):
        return {}
    columns = {}
    for name in specifications:
        if name == STRICT_STRUCTURAL:
            prefixes = tuple(value + "_" for family in ("mobility", "collaboration", "topics_outlets")
                             for value in models.FAMILIES[family])
            numeric = [feature for feature in features if feature.startswith(prefixes)]
        else:
            numeric = models.chosen_features(name, features)
        columns[name] = ["prior_gap_years", *numeric]
    return models.cross_fit(frame, columns)


def metrics_rows(frame, scores, fields, specifications):
    return [
        {**fields, "model_set": name, "n_authors": len(frame), "n_events": int(frame.event.sum()),
         "status": "ok" if name in scores else "insufficient_events",
         "oof_auc": roc_auc_score(frame.event, scores[name]) if name in scores else None}
        for name in specifications
    ]


def paired_contrast(frame, full, reduced, seed):
    y = frame.event.to_numpy()
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(N_BOOTSTRAPS):
        idx = np.r_[rng.choice(positive, len(positive), replace=True),
                    rng.choice(negative, len(negative), replace=True)]
        replicates.append(roc_auc_score(y[idx], full[idx]) - roc_auc_score(y[idx], reduced[idx]))
    lo, hi = np.quantile(replicates, [.025, .975])
    return roc_auc_score(y, full) - roc_auc_score(y, reduced), float(lo), float(hi)


def ablate(frame, features, scores, cohort):
    entries = []
    if not scores:
        return entries
    specifications = {}
    for family, signals in models.FAMILIES.items():
        prefixes = tuple(name + "_" for name in signals)
        reduced = [name for name in features if not name.startswith(prefixes)]
        specifications[family] = ["prior_gap_years", *reduced]
    for i, (family, removed) in enumerate(models.cross_fit(frame, specifications).items()):
        drop, lo, hi = paired_contrast(frame, scores["all_signals"], removed, 1750 + cohort*10 + i)
        entries.append({"first_year": cohort, "ablation_type": "family", "omitted_signal": family,
                        "auc_drop_when_omitted": drop, "drop_ci_low": lo, "drop_ci_high": hi})
    return entries


def score_frame(frame, scores, cohort, age):
    return pl.DataFrame({"author_id": frame.author_id.to_numpy(), "fold": frame.fold.to_numpy(),
                         "event": frame.event.to_numpy(), **scores}).with_columns(
        pl.lit(cohort).alias("first_year"), pl.lit(age).alias("landmark_age")
    )


def fixed_sample(panel, authors, cohort, landmark_frame, results):
    fixed = authors.join(pl.DataFrame({"author_id": landmark_frame.author_id.to_numpy()}),
                         on="author_id", how="semi")
    predictions, scores_at, rows = [], {}, []
    specs = [*models.MODEL_SETS, STRICT_STRUCTURAL]
    for cutoff in COMMON_CUTOFFS:
        frame, features = feature_frame(panel, fixed, cutoff, cutoff)
        if len(frame) != len(landmark_frame) or not np.array_equal(frame.event, landmark_frame.event):
            raise AssertionError("Fixed-sample cohort or outcomes changed between cutoffs")
        scores = fit_scores(frame, features, specs)
        rows.extend(metrics_rows(frame, scores, {"first_year": cohort, "landmark_age": cutoff}, specs))
        if scores:
            scores_at[cutoff] = scores
            predictions.append(score_frame(frame, scores, cohort, cutoff))
    if predictions:
        pl.concat(predictions).write_parquet(results / f"fixed_sample_scores_{cohort}.parquet")
    contrasts = []
    if len(scores_at) == len(COMMON_CUTOFFS):
        for name, full, reduced in [
            ("all_signals_age5_minus_age2", scores_at[5]["all_signals"], scores_at[2]["all_signals"]),
            ("strict_structural_minus_controls_age5", scores_at[5][STRICT_STRUCTURAL], scores_at[5]["controls"]),
        ]:
            diff, lo, hi = paired_contrast(landmark_frame, full, reduced, 20261001 + cohort)
            contrasts.append({"first_year": cohort, "comparison": name, "auc_difference": diff,
                              "ci_low": lo, "ci_high": hi})
    return rows, contrasts


def annual_models(panel, outcome, cohort, results, ages):
    rows, conditional, ablations = [], [], []
    for age in tqdm(ages, desc=f"{cohort} annual timing", leave=False):
        at_risk = models.make_age_risk(outcome, age)
        for name, window in models.WINDOWS.items():
            if window is not None and window >= age:
                continue
            frame, features = feature_frame(panel, at_risk, age - 1, window)
            specs = models.MODEL_SETS
            scores = fit_scores(frame, features, specs)
            keys = {"first_year": cohort, "target_age": age, "window": name}
            rows.extend(metrics_rows(frame, scores, keys, specs))
            only_eventual = at_risk.filter(pl.col(models.EVENT_AGE).is_not_null())
            # Conditional models have the same window summaries and event labels.
            available = set(only_eventual["author_id"])
            restricted = frame.loc[frame.author_id.isin(available)].reset_index(drop=True)
            subset_scores = fit_scores(restricted, features, specs)
            conditional.extend(metrics_rows(restricted, subset_scores, keys, specs))
            if age == 18 and name == "last_3":
                ablations.extend(ablate(frame, features, scores, cohort))
                if scores:
                    score_frame(frame, scores, cohort, age).rename(
                        {"landmark_age": "target_age"}
                    ).write_parquet(results / f"age18_scores_{cohort}.parquet")
    return rows, conditional, ablations


def landmark_models(panel, outcome, cohort, results, cutoffs):
    records, fixed, contrasts = [], [], []
    for cutoff in tqdm(cutoffs, desc=f"{cohort} future onset", leave=False):
        at_risk = models.select_landmark_authors(outcome, cutoff)
        frame, features = feature_frame(panel, at_risk, cutoff, cutoff)
        scores = fit_scores(frame, features, models.MODEL_SETS)
        records.extend(metrics_rows(frame, scores, {"first_year": cohort, "landmark_age": cutoff},
                                    models.MODEL_SETS))
        if cutoff == 5:
            fixed, contrasts = fixed_sample(panel, at_risk, cohort, frame, results)
            if scores:
                score_frame(frame, scores, cohort, cutoff).write_parquet(
                    results / f"future_onset_scores_{cohort}.parquet"
                )
    return records, fixed, contrasts


def fit_prediction(data: Path, annual_path: Path, results: Path, sparse_grid: bool = False):
    results.mkdir(parents=True, exist_ok=True)
    panel, outcomes = make_panel(data, pl.scan_parquet(annual_path), results)
    fit_from_panel(panel, outcomes, results, sparse_grid)


def fit_from_panel(panel, outcomes, results, sparse_grid=False):
    results.mkdir(parents=True, exist_ok=True)
    annual, conditional, ablation, landmark, fixed, contrasts = [], [], [], [], [], []
    ages = SMOKE_AGES if sparse_grid else range(2, 31)
    cutoffs = SMOKE_CUTOFFS if sparse_grid else range(2, 21)
    with threadpool_limits(limits=1):
        for year in tqdm(models.COHORTS, desc="Prediction cohorts"):
            outcome = outcomes.filter(pl.col("first_year") == year)
            history = panel.join(outcome.select("author_id"), on="author_id", how="semi")
            a, c, b = annual_models(history, outcome, year, results, ages)
            annual.extend(a)
            conditional.extend(c)
            ablation.extend(b)
            l, f, k = landmark_models(history, outcome, year, results, cutoffs)
            landmark.extend(l)
            fixed.extend(f)
            contrasts.extend(k)

    auc_schema = {"oof_auc": pl.Float64}
    pl.from_dicts(annual, schema_overrides=auc_schema).write_parquet(results / "59_signal_auc.parquet")
    pl.from_dicts(conditional, schema_overrides=auc_schema).write_parquet(results / "conditional_timing.parquet")
    lm = pl.from_dicts(landmark, schema_overrides=auc_schema)
    lm.filter(pl.col("landmark_age") > 2).write_parquet(results / "63_landmark_grid_auc.parquet")
    lm.filter(pl.col("landmark_age") == 2).write_parquet(results / "60_landmark2_ever_auc.parquet")
    lm.filter(pl.col("landmark_age").is_in(COMMON_CUTOFFS)).write_csv(results / "65_early_landmark_auc.csv")
    pl.from_dicts(fixed, schema_overrides=auc_schema).write_csv(results / "66_common_risk_auc.csv")
    pl.DataFrame(contrasts, schema={"first_year": pl.Int64, "comparison": pl.String,
                                  "auc_difference": pl.Float64, "ci_low": pl.Float64,
                                  "ci_high": pl.Float64}).write_csv(results / "66_common_risk_contrasts.csv")
    pl.DataFrame(ablation, schema={"first_year": pl.Int64, "ablation_type": pl.String, "omitted_signal": pl.String,
                                  "auc_drop_when_omitted": pl.Float64, "drop_ci_low": pl.Float64,
                                  "drop_ci_high": pl.Float64}).write_csv(results / "55_age18_ablation.csv")
    (results / "prediction_manifest.json").write_text(json.dumps({
        "target": "first confirmed rise, sustained over remaining observed active years",
        "cohorts": models.COHORTS, "follow_up_end_year": 2023, "target_age_limit": 30,
        "annual_ages": list(ages), "cutoffs": list(cutoffs),
        "folds": models.N_FOLDS, "regularization_C": models.FIXED_C, "windows": models.WINDOWS,
        "bootstrap_replicates": N_BOOTSTRAPS,
    }, indent=2) + "\n")
