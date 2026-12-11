import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from independence.brain_scores import synthetic_score
from independence.descriptive import elapsed_onset, first_onset
from independence.model_helpers import cross_fit, make_age_risk, select_landmark_authors
from independence.outcomes import first_sustained_rise


def test_first_confirmed_rise_cannot_be_replaced_by_later_episode():
    transient = [.7, .8, .2, .1, .1, .1, .1, .9, .9]
    sustained = [.1, .7, .7, .3, .8]
    confirms_at_31 = [.1] * 29 + [.6, .7]
    frame = pl.DataFrame([
        (author, 1950, 1950 + age, score)
        for author, scores in {
            "A1": transient, "A2": sustained, "A3": confirms_at_31,
        }.items()
        for age, score in enumerate(scores)
    ], schema=["author_id", "first_year", "publication_year", "avg_brain_prob"], orient="row")
    outcomes = first_sustained_rise(frame.lazy()).collect().sort("author_id")
    assert outcomes["first_sustained_onset_age_30"].to_list() == [None, 2, 30]
    assert make_age_risk(outcomes, 30).select("author_id", "event").rows() == [("A3", 1)]
    assert select_landmark_authors(outcomes, 2).sort("author_id").select("author_id", "event").rows() == [
        ("A1", 0), ("A3", 1)
    ]


def test_calendar_gap_breaks_a_streak():
    scores = np.array([[.6, np.nan, .6, .7], [.8, .8, np.nan, .9]])
    assert first_onset(scores >= .5, 2, 4).tolist() == [3, 1]
    assert first_onset(scores >= .5, 2, 3).tolist() == [0, 1]


def test_main_timing_dates_an_active_year_pair_on_the_elapsed_calendar():
    scores = np.array([
        [.2, .6, .5, .3],
        [.2, .5, .6, .3],
        [.2, .5, .6, .3],
        [.5, .5, .2, .3],
        [.2, .5, .2, .3],
    ])
    years = np.array([[0, 5, 7, 8], [0, 30, 32, 33], [0, 31, 32, 33], [0, 1, 2, 3], [0, 1, 2, 3]])
    calendar_to_active = np.zeros((len(scores), 34), dtype=np.uint8)
    calendar_to_active[np.arange(len(scores))[:, None], years] = np.arange(1, 5)

    ever, elapsed = elapsed_onset(scores, calendar_to_active)

    assert ever.tolist() == [2, 2, 2, 1, 0]
    np.testing.assert_array_equal(elapsed, [5, 30, np.nan, 0, np.nan])


def test_synthetic_scores_are_finite_and_deterministic():
    series = [synthetic_score(15, age) for age in range(1, 41)]
    assert series == [synthetic_score(15, age) for age in range(1, 41)]
    assert all(0 <= value <= 1 for value in series)


def test_shared_fold_transforms_agree_with_independent_pipelines():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({
        "event": rng.binomial(1, .5, 100),
        "fold": np.arange(100) % 5,
        "prior_gap_years": rng.integers(0, 5, 100),
        "papers": rng.normal(0, 1, 100),
        "first_year_domain": rng.choice(["1", "2", "Unknown"], 100),
    })
    frame.loc[frame.index % 3 == 0, "papers"] = np.nan
    specifications = {"base": ["prior_gap_years"], "full": ["prior_gap_years", "papers"]}
    actual = cross_fit(frame, specifications)
    for name, columns in specifications.items():
        expected = np.full(len(frame), np.nan)
        for fold in range(5):
            test = frame.fold == fold
            preprocess = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                           StandardScaler()), columns),
                ("domain", OneHotEncoder(handle_unknown="ignore"), ["first_year_domain"]),
            ])
            fit = make_pipeline(preprocess, LogisticRegression(C=.1, max_iter=1000, solver="lbfgs"))
            fit.fit(frame.loc[~test], frame.loc[~test, "event"])
            expected[test] = fit.predict_proba(frame.loc[test])[:, 1]
        np.testing.assert_allclose(actual[name], expected, atol=1e-10)
