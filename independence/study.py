"""Render figures from archived study careers and fitted prediction metrics."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import polars as pl

from .openalex import FIRST_COHORT, MAIN_GAP, OBSERVATION_END, PREDICTION_COHORTS, parquet, write_query


def study_rows(path: Path, window: int) -> pl.LazyFrame:
    return pl.scan_parquet(path).filter(
        pl.col("first_year").is_between(FIRST_COHORT, OBSERVATION_END - window)
        & (pl.col("paper_count") >= window) & (pl.col("career_length") >= window)
        & (pl.col("max_gap_year") <= 6) & (pl.col("publication_year") <= OBSERVATION_END)
    ).select(
        "author_id", "publication_year", "first_year", "career_length", "paper_count",
        "max_gap_year", "gender",
        pl.col("domain_y").str.split("/").list.last().alias("domain_id"),
        pl.col("avg_brain_prob").alias("score"),
    )


def work_parquet_shards(snapshot: Path):
    for directory in (snapshot / "data/parquet/works", snapshot / "parquet/works",
                      snapshot / "works", snapshot):
        if next(directory.glob("updated_date=*/*.parquet"), None):
            return directory / "updated_date=*/*.parquet"
    raise FileNotFoundError("No OpenAlex Parquet works shards found in the supplied snapshot")


def enrich_study(annual30, annual40, career_works, snapshot, output, workers, memory):
    """Join the study's paper IDs to snapshot team sizes and cumulative citations."""
    output.mkdir(parents=True, exist_ok=True)
    stats_path = output / "study_work_statistics.parquet"
    available = pl.concat([study_rows(annual30, 30).select("author_id"),
                           study_rows(annual40, 40).select("author_id")]).unique()
    authors = output / "study_author_ids.parquet"
    available.sort("author_id").sink_parquet(authors, engine="streaming")
    if career_works is None:
        from .study_snapshot import scan_study_cohorts

        pattern = work_parquet_shards(snapshot)
        shards = sorted(pattern.parent.parent.glob(pattern.parent.name + "/" + pattern.name))
        return scan_study_cohorts(shards, authors, output, workers, memory)
    print("Joining archived author-work histories to OpenAlex work metadata", flush=True)
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [workers])
        db.execute("SET memory_limit = ?", [memory])
        db.execute("SET temp_directory = ?", [str(output / "spill")])
        db.execute("SET preserve_insertion_order = false")
        db.execute(f"""CREATE TEMP TABLE history AS
            SELECT DISTINCT h.author_id, h.publication_year, h.paper_id
            FROM {parquet(career_works)} h SEMI JOIN {parquet(authors)} a USING (author_id)
            WHERE h.publication_year BETWEEN {FIRST_COHORT} AND {OBSERVATION_END}""")
        db.execute("CREATE TEMP TABLE work_ids AS SELECT DISTINCT paper_id FROM history")
        db.execute(f"""CREATE TEMP TABLE matched AS
            SELECT w.id AS paper_id, max(w.authors_count) AS team_size, max(w.cited_by_count) AS citations
            FROM {parquet(work_parquet_shards(snapshot))} w
            SEMI JOIN work_ids i ON w.id = i.paper_id GROUP BY w.id""")
        write_query(db, stats_path, """
            SELECT author_id, publication_year, sum(team_size) AS team_sum,
                   count(team_size) AS team_n, sum(citations) AS citations,
                   count(citations) AS citation_works, count(*) AS history_works
            FROM history LEFT JOIN matched USING (paper_id) GROUP BY author_id, publication_year""")
        coverage = db.execute(
            "SELECT (SELECT count(*) FROM work_ids), (SELECT count(*) FROM matched)"
        ).fetchone()
    (output / "study_work_coverage.json").write_text(json.dumps({
        "requested_works": coverage[0], "matched_works": coverage[1],
        "snapshot": str(snapshot), "citation_measure": "OpenAlex snapshot cumulative cited_by_count",
    }, indent=2) + "\n")
    print(f"Matched {coverage[1]:,} of {coverage[0]:,} archived work IDs", flush=True)
    return stats_path


def assemble_study(annual, window, work_statistics, output):
    rows = study_rows(annual, window).sort("author_id", "publication_year")
    rows = rows.with_columns(
        pl.col("publication_year").cum_count().over("author_id").alias("active_age")
    ).join(pl.scan_parquet(work_statistics), on=["author_id", "publication_year"], how="left")
    rows = rows.with_columns(
        pl.when((pl.col("citation_works") > 0).fill_null(False).any().over("author_id"))
        .then(pl.col("citations").sum().over("author_id")).alias("career_citations")
    )
    temporary = output.with_suffix(".tmp")
    rows.sink_parquet(temporary, engine="streaming")
    temporary.replace(output)


def refit_study(annual, panel_path, works_path, metrics):
    from .prediction import build_outcomes, fit_from_panel

    timeline = pl.scan_parquet(annual).filter(
        pl.col("first_year").is_in(PREDICTION_COHORTS) & (pl.col("max_gap_year") <= MAIN_GAP)
    ).with_columns(pl.col("author_id").str.split("/").list.last())
    works = pl.scan_parquet(works_path)
    outcomes = build_outcomes(timeline, works, metrics)
    fit_from_panel(pl.read_parquet(panel_path), outcomes, metrics)


def render_study(args, output):
    from .descriptive import plot_descriptive
    from .prediction_figures import plot_prediction

    metrics, figures = output / "metrics", output / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    stats = args.work_statistics
    if stats is None:
        stats = enrich_study(args.annual_30, args.annual_40, args.career_works,
                             args.snapshot, metrics, args.workers, args.memory)
    annual30, annual40 = metrics / "study_annual_30.parquet", metrics / "study_annual_40.parquet"
    assemble_study(args.annual_30, 30, stats, annual30)
    if not args.main_only:
        assemble_study(args.annual_40, 40, stats, annual40)
    if args.prediction_panel:
        refit_study(annual30, args.prediction_panel, args.predictor_works, metrics)
    plot_prediction(args.prediction_metrics or metrics, figures, False,
                    conditional_path=args.conditional_metrics, summary_dir=metrics)
    plot_descriptive(annual30, figures, metrics, False, supplementary=not args.main_only,
                     annual40=annual40, cluster_prefix=args.cluster_prefix)
