"""Attach deposited classifier outputs or generate labeled synthetic test inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from .openalex import MAIN_GAP, OBSERVATION_END


def synthetic_score(author_id: int, active_age: int) -> float:
    """Generate a repeatable example trajectory using IDs and active age only."""
    digest = hashlib.blake2b(f"synthetic-v1:{author_id}".encode(), digest_size=8).digest()
    start = 2 + int.from_bytes(digest[:2], "big") % 29
    mode = digest[2] % 10
    high = mode < 7 and active_age >= start
    if mode in {5, 6} and active_age > start + 5:
        high = mode == 6 and active_age > max(start + 7, 20)
    jitter = ((digest[(active_age % 5) + 3] + active_age * 31) % 100) / 1000
    return (.78 if high else .15) + jitter


def numeric_id(column, prefix):
    return pl.col(column).cast(pl.String).str.extract(rf"(?:^|/){prefix}?([0-9]+)/?$", 1).cast(pl.UInt64)


def score_file(path: Path) -> pl.LazyFrame:
    if path.suffix == ".parquet":
        scores = pl.scan_parquet(path)
    elif path.suffix in {".csv", ".tsv"}:
        scores = pl.scan_csv(path, separator="\t" if path.suffix == ".tsv" else ",")
    else:
        raise ValueError("Scores must be a Parquet, CSV, or TSV file")
    names = scores.collect_schema().names()
    score = "brain_probability" if "brain_probability" in names else "avg_brain_prob"
    year = pl.col("publication_year").cast(pl.Int16, strict=True)
    result = scores.select(
        numeric_id("author_id", "A").alias("author_id"),
        year.alias("publication_year"),
        pl.col(score).cast(pl.Float64).alias("score"),
        *([numeric_id("work_id", "W").alias("work_id")] if "work_id" in names else []),
    )
    return result


def attach_scores(data: Path, output: Path, source: Path | None, allow_unscored: bool):
    years = pl.scan_parquet(data / "years.parquet")
    if source is None:
        # Process bounded batches so synthetic runs do not allocate Python tuples for all careers.
        scores = years.with_columns(
            pl.struct("author_id", "active_age").map_elements(
                lambda row: synthetic_score(row["author_id"], row["active_age"]),
                return_dtype=pl.Float64,
            ).alias("score")
        )
        summary = scores.select(pl.len().alias("scored_author_years")).collect().row(0, named=True)
    else:
        scores = score_file(source)
        keys = ["author_id", "publication_year"]
        by_work = "work_id" in scores.collect_schema().names()
        if by_work:
            keys.append("work_id")
        invalid = scores.filter(
            pl.any_horizontal(pl.col(key).is_null() for key in keys)
            | pl.col("score").is_null() | ~pl.col("score").is_finite()
            | ~pl.col("score").is_between(0, 1)
        ).select(pl.len()).collect(engine="streaming").item()
        if invalid:
            raise ValueError(f"{invalid:,} invalid score rows. Expected valid IDs and finite scores in [0, 1].")
        if by_work:
            works = pl.scan_parquet(data / "authors/*.parquet").select(keys)
            scores = works.join(scores, on=keys, how="left", validate="1:1").group_by(
                "author_id", "publication_year"
            ).agg(
                pl.when(pl.col("score").null_count() == 0).then(pl.col("score").mean()).alias("score")
            )
        scores = years.join(scores, on=["author_id", "publication_year"], how="left", validate="1:1")
        summary = scores.select(
            pl.col("score").count().alias("scored_author_years"),
            pl.col("score").null_count().alias("missing_author_years"),
            pl.col("author_id").filter(pl.col("score").is_null()).n_unique().alias("incomplete_authors"),
        ).collect(engine="streaming").row(0, named=True)
        if summary["missing_author_years"] and not allow_unscored:
            raise ValueError(f"Missing score rows for {summary['missing_author_years']:,} author-years "
                             f"from {summary['incomplete_authors']:,} authors. Supply matching scores "
                             "or use --allow-unscored to exclude incomplete careers.")
        scores = scores.filter(pl.col("score").is_not_null().all().over("author_id"))
    output.mkdir(parents=True, exist_ok=True)
    scores = scores.join(
        pl.scan_parquet(data / "team_size.parquet"), on=["author_id", "publication_year"], how="left"
    ).join(
        pl.scan_parquet(data / "author_metadata.parquet"), on="author_id", how="inner"
    ).join(
        pl.scan_parquet(data / "career_citations.parquet"), on="author_id", how="left"
    ).with_columns(pl.col("career_citations").fill_null(0))
    temporary = output / "annual_scores.tmp"
    scores.sink_parquet(temporary, engine="streaming")
    temporary.replace(output / "annual_scores.parquet")
    evidence = {"brain_score_source": str(source) if source else "synthetic-v1",
                "observation_end": OBSERVATION_END, "main_max_missing_gap": MAIN_GAP, **summary}
    (output / "score_manifest.json").write_text(json.dumps(evidence, indent=2) + "\n")
