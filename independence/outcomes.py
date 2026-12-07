"""Annual threshold crossings and the first qualifying sustained episode."""

import polars as pl

MAX_ACTIVE_AGE = 30

def add_event_row_columns(
    frame: pl.LazyFrame,
    threshold: float = 0.50,
) -> pl.LazyFrame:
    """Add ordered active-year and two-consecutive-year event columns."""
    ordered = frame.sort(["author_id", "publication_year"])
    ordered = ordered.with_columns(
        pl.col("publication_year")
        .cum_count()
        .over("author_id")
        .cast(pl.Int32)
        .alias("active_year"),
        (pl.col("avg_brain_prob") >= threshold).alias("above_threshold"),
        pl.col("publication_year")
        .shift(1)
        .over("author_id")
        .alias("previous_publication_year"),
    )
    ordered = ordered.with_columns(
        (
            pl.col("above_threshold")
            & pl.col("above_threshold")
            .shift(1)
            .over("author_id")
            .fill_null(False)
        ).alias("event_confirmation_row")
    )
    ordered = ordered.with_columns(
        pl.when(pl.col("event_confirmation_row"))
        .then(pl.col("active_year") - 1)
        .otherwise(None)
        .min()
        .over("author_id")
        .cast(pl.Int32)
        .alias("event_onset_active_year"),
        pl.when(pl.col("event_confirmation_row"))
        .then(pl.col("active_year"))
        .otherwise(None)
        .min()
        .over("author_id")
        .cast(pl.Int32)
        .alias("event_confirmation_active_year"),
        pl.when(pl.col("event_confirmation_row"))
        .then(pl.col("previous_publication_year"))
        .otherwise(None)
        .min()
        .over("author_id")
        .cast(pl.Int32)
        .alias("event_onset_calendar_year"),
        pl.when(pl.col("event_confirmation_row"))
        .then(pl.col("publication_year"))
        .otherwise(None)
        .min()
        .over("author_id")
        .cast(pl.Int32)
        .alias("event_confirmation_calendar_year"),
    )
    return ordered

def first_sustained_rise(annual: pl.LazyFrame) -> pl.LazyFrame:
    """Apply persistence to the first confirmed rise through all observed active years."""
    rows = add_event_row_columns(annual)
    later = (pl.col("active_year") > pl.col("event_onset_active_year")).fill_null(False)
    result = rows.group_by("author_id").agg(
        pl.col("first_year").first(),
        pl.len().alias("observed_active_years"),
        pl.col("event_onset_active_year").first().alias("first_rise"),
        later.sum().alias("later_years"),
        (later & pl.col("above_threshold")).sum().alias("later_above_threshold"),
    )
    return result.with_columns(
        pl.when(
            (pl.col("first_rise") <= MAX_ACTIVE_AGE)
            & (pl.col("later_years") > 0)
            & (2 * pl.col("later_above_threshold") >= pl.col("later_years"))
        ).then(pl.col("first_rise")).alias("first_sustained_onset_age_30")
    )
