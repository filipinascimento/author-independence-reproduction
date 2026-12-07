"""Manuscript prediction windows, model specifications, and cross-fitting."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SIGNAL_COLUMNS = [
    "papers", "nonself_citations", "mean_team_size", "first_author_share",
    "last_author_share", "corresponding_share", "distinct_topics", "distinct_sources",
    "distinct_coauthors", "new_coauthors", "new_institutions",
    "institution_changed", "new_coauthor_share", "new_institution_share",
]

COUNT_COLUMNS = [
    "papers", "nonself_citations", "new_coauthors", "new_institutions",
    "institution_changed",
]

LEVEL_COLUMNS = [name for name in SIGNAL_COLUMNS if name not in COUNT_COLUMNS]

LOG_COUNT_PREFIXES = (
    "papers_", "nonself_citations_", "new_coauthors_", "new_institutions_",
    "distinct_coauthors_", "distinct_institutions_", "distinct_topics_",
    "distinct_sources_", "mean_team_size_",
)

COHORTS = [1950, 1960, 1970, 1980, 1990]

WINDOWS = {"last_1": 1, "last_3": 3, "last_5": 5, "all_history": None}

FAMILIES = {
    "citations": ["nonself_citations"],
    "productivity": ["papers"],
    "mobility": ["new_institutions", "institution_changed", "new_institution_share"],
    "collaboration": ["new_coauthors", "distinct_coauthors", "new_coauthor_share"],
    "team_size": ["mean_team_size"],
    "authorship_roles": ["first_author_share", "last_author_share", "corresponding_share"],
    "topics_outlets": ["distinct_topics", "distinct_sources"],
}

COMBINATIONS = {
    "citations_productivity": ["citations", "productivity"],
    "mobility_collaboration": ["mobility", "collaboration"],
    "collaboration_authorship": ["collaboration", "authorship_roles"],
    "authorship_teams": ["authorship_roles", "team_size"],
    "bibliometric_mobility": ["citations", "productivity", "mobility"],
    "nonbibliometric": ["mobility", "collaboration", "authorship_roles", "team_size", "topics_outlets"],
}

MODEL_SETS = ["controls", *FAMILIES, *COMBINATIONS, "all_signals"]

N_FOLDS = 5

FIXED_C = 0.1

MIN_TOTAL_EVENTS = 10

MIN_TRAIN_EVENTS = 5

def fold_for_author(author_id: str, n_folds: int) -> int:
    digest = hashlib.blake2b(author_id.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n_folds

def chosen_features(model_set: str, all_features: list[str]) -> list[str]:
    if model_set == "controls":
        return []
    if model_set == "all_signals":
        return all_features
    families = [model_set] if model_set in FAMILIES else COMBINATIONS[model_set]
    prefixes = tuple(signal + "_" for family in families for signal in FAMILIES[family])
    result = [name for name in all_features if name.startswith(prefixes)]
    if not result:
        raise AssertionError(f"Model set {model_set} has no window features")
    return result

def summarize_window(panel: pl.DataFrame, age: int, window: int | None) -> pl.DataFrame:
    """Summarize the selected history ending at active age X - 1."""
    start = 1 if window is None else age - window
    history = panel.filter(pl.col("active_age").is_between(start, age - 1))
    expressions: list[pl.Expr] = [
        pl.col("active_age").min().alias("minimum_feature_age"),
        pl.col("active_age").max().alias("maximum_feature_age"),
        pl.len().alias("feature_years"),
    ]
    for column in COUNT_COLUMNS:
        expressions.append(pl.col(column).sum().alias(f"{column}_total"))
        if window != 1:
            expressions.append(pl.col(column).sort_by("active_age").last().alias(f"{column}_last"))
            change = (
                (
                    pl.col(column).sort_by("active_age").last()
                    - pl.col(column).sort_by("active_age").first()
                )
                / (pl.len() - 1).clip(lower_bound=1)
            ).alias(f"{column}_change_per_age")
            expressions.append(change)
    for column in LEVEL_COLUMNS:
        expressions.append(pl.col(column).mean().alias(f"{column}_mean"))
        if window != 1:
            expressions.append(pl.col(column).sort_by("active_age").last().alias(f"{column}_last"))
            change = (
                (
                    pl.col(column).sort_by("active_age").last()
                    - pl.col(column).sort_by("active_age").first()
                )
                / (pl.len() - 1).clip(lower_bound=1)
            ).alias(f"{column}_change_per_age")
            expressions.append(change)
    return history.group_by("author_id").agg(expressions)

EVENT_AGE = "first_sustained_onset_age_30"


def make_age_risk(authors: pl.DataFrame, age: int) -> pl.DataFrame:
    event_age = pl.col(EVENT_AGE)
    return authors.filter(
        (pl.col("observed_active_years") >= age + 1)
        & (event_age.is_null() | (event_age >= age))
    ).with_columns((event_age == age).fill_null(False).cast(pl.Int8).alias("event"))


def select_landmark_authors(
    authors: pl.DataFrame,
    landmark: int,
) -> pl.DataFrame:
    """Keep observed post-cutoff careers, including histories shorter than 31 years."""
    event_age = pl.col(EVENT_AGE)
    return authors.filter(
        (pl.col("observed_active_years") > landmark)
        & (event_age.is_null() | (event_age > landmark))
    ).with_columns(event_age.is_not_null().cast(pl.Int8).alias("event"))

def cross_fit(frame: pd.DataFrame, specifications: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Preprocess once per fold, then fit each feature specification on its columns."""
    numeric_names = list(dict.fromkeys(column for columns in specifications.values() for column in columns))
    numeric = frame[numeric_names].to_numpy(dtype=np.float64)
    categorical = frame[["first_year_domain"]].to_numpy()
    target = frame["event"].to_numpy()
    assignments = frame["fold"].to_numpy()
    scores = {name: np.full(len(frame), np.nan) for name in specifications}
    positions = {name: index for index, name in enumerate(numeric_names)}
    selected = {name: [positions[column] for column in columns] for name, columns in specifications.items()}

    for fold in range(N_FOLDS):
        test = assignments == fold
        if not test.any():
            continue
        train = ~test
        impute = SimpleImputer(strategy="median", keep_empty_features=True)
        train_numeric = impute.fit_transform(numeric[train])
        test_numeric = impute.transform(numeric[test])
        scale = StandardScaler()
        train_numeric = scale.fit_transform(train_numeric)
        test_numeric = scale.transform(test_numeric)
        encode = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        train_features = np.column_stack((train_numeric, encode.fit_transform(categorical[train])))
        test_features = np.column_stack((test_numeric, encode.transform(categorical[test])))
        domain_columns = list(range(len(numeric_names), train_features.shape[1]))
        for name, columns in selected.items():
            indices = columns + domain_columns
            model = LogisticRegression(C=FIXED_C, max_iter=1000, solver="lbfgs")
            model.fit(train_features[:, indices], target[train])
            scores[name][test] = model.predict_proba(test_features[:, indices])[:, 1]

    if any(not np.isfinite(values).all() for values in scores.values()):
        raise AssertionError("Incomplete out-of-fold predictions")
    return scores
