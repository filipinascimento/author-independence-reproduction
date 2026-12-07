"""Aggregate OpenAlex metadata and historical citations by active career age."""

import polars as pl


def build_annual_signals(
    year_map: pl.LazyFrame, works: pl.LazyFrame, citation_years: pl.LazyFrame
) -> pl.LazyFrame:
    years = year_map.select(
        pl.col("author_id_compact").alias("author_id"),
        pl.col("publication_year").cast(pl.Int32), "active_age",
    )
    citations = citation_years.select(
        "author_id", pl.col("citing_publication_year").cast(pl.Int32), "nonself_citing_works"
    )
    # The forward as-of join assigns citations in inactive calendar years to the
    # next publication-active year. Such citations are not visible before that
    # active-year observation, so this is conservative for prediction at X.
    assigned = (
        citations.sort("citing_publication_year")
        .join_asof(
            years.sort("publication_year"),
            left_on="citing_publication_year", right_on="publication_year",
            by="author_id", strategy="forward", check_sortedness=False,
        )
        .filter(pl.col("active_age").is_not_null())
        .group_by("author_id", "active_age")
        .agg(pl.col("nonself_citing_works").sum().alias("nonself_citations"))
    )
    # The calendar-year aggregation can count the same citing work in different
    # years only if OpenAlex assigned different publication years to one ID;
    # extraction records one year per citing work, so summation is valid here.

    print("Stage 3: annual productivity, authorship, collaboration, mobility", flush=True)
    base = works.group_by("author_id", "active_age").agg(
        pl.col("work_id").n_unique().alias("papers"),
        pl.col("team_size").mean().alias("mean_team_size"),
        (pl.col("author_position") == "first").mean().alias("first_author_share"),
        (pl.col("author_position") == "last").mean().alias("last_author_share"),
        pl.col("is_corresponding").mean().alias("corresponding_share"),
        pl.col("is_corresponding").is_not_null().mean().alias("corresponding_observed_share"),
        (pl.col("institution_ids").list.len() > 0).mean().alias("affiliation_observed_share"),
        pl.col("primary_topic_id").drop_nulls().n_unique().alias("distinct_topics"),
        pl.col("source_id").drop_nulls().n_unique().alias("distinct_sources"),
    )
    coauthors = (
        works.select("author_id", "active_age", "coauthor_ids")
        .explode("coauthor_ids").rename({"coauthor_ids": "coauthor_id"})
        .filter(pl.col("coauthor_id").is_not_null()).unique()
    )
    new_coauthors = (
        coauthors.group_by("author_id", "coauthor_id")
        .agg(pl.col("active_age").min().alias("active_age"))
        .group_by("author_id", "active_age")
        .agg(pl.len().alias("new_coauthors"))
    )
    coauthor_count = coauthors.group_by("author_id", "active_age").agg(
        pl.col("coauthor_id").n_unique().alias("distinct_coauthors")
    )
    institutions = (
        works.select("author_id", "active_age", "institution_ids")
        .explode("institution_ids").rename({"institution_ids": "institution_id"})
        .filter(pl.col("institution_id").is_not_null()).unique()
    )
    new_institutions = (
        institutions.group_by("author_id", "institution_id")
        .agg(pl.col("active_age").min().alias("active_age"))
        .group_by("author_id", "active_age")
        .agg(pl.len().alias("new_institutions"))
    )
    institution_sets = institutions.group_by("author_id", "active_age").agg(
        pl.col("institution_id").sort().alias("institution_set"),
        pl.col("institution_id").n_unique().alias("distinct_institutions"),
    )
    institution_changes = (
        years.select("author_id", "active_age")
        .join(institution_sets, on=["author_id", "active_age"], how="left")
        .sort("author_id", "active_age")
        .with_columns(
            pl.col("institution_set").shift(1).over("author_id").alias("previous_institution_set")
        )
        .with_columns(
            (
                pl.col("institution_set").is_not_null()
                & pl.col("previous_institution_set").is_not_null()
                & (pl.col("institution_set") != pl.col("previous_institution_set"))
            ).fill_null(False).cast(pl.Int8).alias("institution_changed")
        )
        .select("author_id", "active_age", "distinct_institutions", "institution_changed")
    )
    panel = (
        years.join(base, on=["author_id", "active_age"], how="left")
        .join(assigned, on=["author_id", "active_age"], how="left")
        .join(coauthor_count, on=["author_id", "active_age"], how="left")
        .join(new_coauthors, on=["author_id", "active_age"], how="left")
        .join(institution_changes, on=["author_id", "active_age"], how="left")
        .join(new_institutions, on=["author_id", "active_age"], how="left")
    )
    panel = (
        panel
        .sort("author_id", "active_age")
        .with_columns(
            pl.col("papers").is_not_null().cast(pl.Int8).alias("openalex_year_covered"),
            (pl.col("publication_year") - pl.col("publication_year").shift(1).over("author_id") - 1)
            .fill_null(0).clip(lower_bound=0).alias("gap_years_before_age")
        )
        .with_columns(
            pl.col(name).fill_null(0)
            for name in ["papers", "nonself_citations", "distinct_coauthors", "new_coauthors",
                         "distinct_institutions", "new_institutions", "institution_changed",
                         "distinct_topics", "distinct_sources"]
        )
        .with_columns(
            pl.when(pl.col("distinct_coauthors") > 0)
            .then(pl.col("new_coauthors") / pl.col("distinct_coauthors"))
            .otherwise(None).alias("new_coauthor_share"),
            pl.when(pl.col("distinct_institutions") > 0)
            .then(pl.col("new_institutions") / pl.col("distinct_institutions"))
            .otherwise(None).alias("new_institution_share"),
        )
    )
    return panel
