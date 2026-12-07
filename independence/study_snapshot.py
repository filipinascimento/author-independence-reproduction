"""Recover team sizes and citation totals for archived cohorts from Parquet works."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from .openalex import FIRST_COHORT, OBSERVATION_END, parquet, write_query

COLUMNS = ("publication_year", "authors_count", "cited_by_count", "authorships.list.element.author.id")
AGGREGATES = ["team_sum", "team_n", "citations", "citation_works", "history_works"]


def initialize(author_ids, output):
    global _AUTHOR_IDS, _OUTPUT
    os.environ["POLARS_MAX_THREADS"] = "1"
    _AUTHOR_IDS = pq.read_table(author_ids, columns=["author_id"]).column("author_id").combine_chunks()
    _OUTPUT = output


def project_statistics(shard):
    key = hashlib.sha256(f"{shard.parent.name}/{shard.name}".encode()).hexdigest()[:20]
    destination = _OUTPUT / f"{key}.parquet"
    if destination.exists():
        return
    parts = []
    with pq.ParquetFile(shard) as source:
        for batch in source.iter_batches(columns=COLUMNS, batch_size=524_288, use_threads=False):
            year = batch.column("publication_year")
            batch = batch.filter(pc.and_(pc.greater_equal(year, FIRST_COHORT),
                                         pc.less_equal(year, OBSERVATION_END)))
            if not batch.num_rows:
                continue
            bylines = batch.column("authorships")
            ids = pc.list_flatten(bylines).field("author").field("id")
            eligible = pc.is_in(ids, value_set=_AUTHOR_IDS)
            indices = pc.filter(pc.list_parent_indices(bylines), eligible)
            if not len(indices):
                continue
            fields = pa.table({
                "author_id": pc.filter(ids, eligible),
                "row": indices,
                "publication_year": pc.take(batch.column("publication_year"), indices),
                "team_size": pc.take(batch.column("authors_count"), indices),
                "work_citations": pc.take(batch.column("cited_by_count"), indices),
            })
            parts.append(pl.from_arrow(fields).unique(["author_id", "row"]).group_by(
                "author_id", "publication_year"
            ).agg(
                pl.col("team_size").sum().alias("team_sum"),
                pl.col("team_size").count().alias("team_n"),
                pl.col("work_citations").sum().alias("citations"),
                pl.col("work_citations").count().alias("citation_works"),
                pl.len().alias("history_works"),
            ))
    schema = {"author_id": pl.String, "publication_year": pl.Int32,
              **{name: pl.Int64 for name in AGGREGATES}}
    if parts:
        table = pl.concat(parts).group_by("author_id", "publication_year").agg(
            pl.col(name).sum().cast(pl.Int64) for name in AGGREGATES
        ).select(*schema)
    else:
        table = pl.DataFrame(schema=schema)
    temporary = destination.with_suffix(".tmp")
    table.write_parquet(temporary, compression="zstd")
    temporary.replace(destination)


def scan_study_cohorts(shards: list[Path], authors: Path, output: Path, workers: int, memory: str):
    """Retain the archived authors, using only four leaf columns of each file."""
    output.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(authors.read_bytes())
    for shard in shards:
        stat = shard.stat()
        identity.update(f"{shard}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    pieces = output / "study_snapshot_parts" / identity.hexdigest()[:20]
    pieces.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize,
                             initargs=(authors, pieces)) as pool:
        for _ in tqdm(pool.map(project_statistics, shards), total=len(shards), desc="Study works", unit="shard"):
            pass
    output_path = output / "study_work_statistics.parquet"
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [workers])
        db.execute("SET memory_limit = ?", [memory])
        db.execute("SET temp_directory = ?", [str(output / "spill")])
        db.execute("SET preserve_insertion_order = false")
        sums = ", ".join(f"sum({column}) AS {column}" for column in AGGREGATES)
        write_query(db, output_path, f"""
            SELECT author_id, publication_year, {sums}
            FROM {parquet(pieces / '*.parquet')} GROUP BY author_id, publication_year""")
        coverage = db.execute(
            f"SELECT count(DISTINCT author_id), count(*), sum(history_works) FROM {parquet(output_path)}"
        ).fetchone()
    (output / "study_work_coverage.json").write_text(json.dumps({
        "snapshot_works_shards": len(shards), "matched_authors": coverage[0],
        "matched_author_years": coverage[1], "matched_author_works": int(coverage[2] or 0),
        "citation_measure": "OpenAlex snapshot cumulative cited_by_count",
        "method": "Full Parquet snapshot authorships joined to archived author IDs and career years",
    }, indent=2) + "\n")
    return output_path
