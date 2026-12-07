"""Build career, work and citation tables from OpenAlex gzip JSON Lines."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from gender_guesser.detector import Detector
from tqdm.auto import tqdm

OBSERVATION_END = 2023
FIRST_COHORT = 1950
LAST_COHORT = 1993
MAIN_GAP = 3
PREDICTION_COHORTS = (1950, 1960, 1970, 1980, 1990)
BATCH_ROWS = 20_000
EXCLUDED_COUNTRIES = {"CN", "HK", "MO", "TW", "MY", "JP", "SG", "KP", "KR"}

CATALOG = pa.schema([
    ("work_id", pa.uint64()), ("publication_year", pa.int16()),
    ("authors", pa.list_(pa.uint64())),
])
FEATURES = pa.schema([
    ("author_id", pa.uint64()), ("work_id", pa.uint64()), ("publication_year", pa.int16()),
    ("team_size", pa.int32()), ("domain_id", pa.string()), ("country_codes", pa.list_(pa.string())),
    ("author_position", pa.string()), ("is_corresponding", pa.bool_()),
    ("coauthor_ids", pa.list_(pa.uint64())), ("institution_ids", pa.list_(pa.uint64())),
    ("primary_topic_id", pa.uint64()), ("source_id", pa.uint64()),
])
REFERENCES = pa.schema([
    ("citing_work_id", pa.uint64()), ("citing_year", pa.int16()),
    ("authors", pa.list_(pa.uint64())), ("references", pa.list_(pa.uint64())),
])
AUTHOR_NAMES = pa.schema([("author_id", pa.uint64()), ("name", pa.string())])


def openalex_number(identifier, prefix):
    if not isinstance(identifier, str):
        return None
    short = identifier.rstrip("/").rsplit("/", 1)[-1]
    if short.startswith(prefix) and short[len(prefix):].isascii() and short[len(prefix):].isdigit():
        return int(short[len(prefix):])
    return None


def snapshot_shards(root: Path, entity: str) -> list[Path]:
    for directory in (root / "data/jsonl" / entity, root / "data" / entity,
                      root / "jsonl" / entity, root / entity):
        shards = sorted(directory.glob("updated_date=*/part*.gz"))
        if shards:
            for name in ("manifest.json", "manifest"):
                manifest = directory / name
                if manifest.exists():
                    contents = orjson.loads(manifest.read_bytes())
                    entries = contents.get("files", contents.get("entries", []))
                    if entries and all("url" in entry for entry in entries):
                        expected = {"/".join(entry["url"].split("/")[-2:]) for entry in entries}
                        actual = {f"{p.parent.name}/{p.name}" for p in shards}
                        if expected != actual:
                            raise ValueError(f"{entity} files differ from the manifest: "
                                             f"{len(expected-actual)} missing, {len(actual-expected)} extra")
                    break
            return shards
    raise FileNotFoundError(f"No gzip JSONL {entity} shards in {root}")


def records(path):
    with gzip.open(path, "rb") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield orjson.loads(line)
            except orjson.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_number}: {exc}") from exc


def work_fields(record):
    year = record.get("publication_year")
    work = openalex_number(record.get("id"), "W")
    if work is None or not isinstance(year, int) or not 0 < year <= OBSERVATION_END:
        return None
    authorships = {}
    for row in record.get("authorships") or ():
        author = openalex_number((row.get("author") or {}).get("id"), "A")
        if author is not None:
            authorships.setdefault(author, []).append(row)
    return work, year, authorships


def catalog_rows(path):
    for work in records(path):
        fields = work_fields(work)
        if fields and fields[2]:
            work_id, year, authorships = fields
            yield work_id, year, list(authorships)


def metadata_rows(path):
    for record in records(path):
        if _STAGE == "names":
            author = openalex_number(record.get("id"), "A")
            if author in _TARGETS:
                yield author, record.get("display_name")
            continue
        fields = work_fields(record)
        if fields is None:
            continue
        work, year, authorships = fields
        if _STAGE == "references":
            refs = sorted({ref for value in record.get("referenced_works") or ()
                           if (ref := openalex_number(value, "W")) in _TARGETS})
            if refs:
                yield work, year, list(authorships), refs
            continue
        topic = record.get("primary_topic") or {}
        source = (record.get("primary_location") or {}).get("source") or {}
        domain = openalex_number((topic.get("domain") or {}).get("id"), "")
        for author in _TARGETS.keys() & authorships.keys():
            rows = authorships[author]
            institutions = [item for row in rows for item in row.get("institutions") or ()]
            countries = {country for row in rows for country in row.get("countries") or () if country}
            countries.update(item["country_code"] for item in institutions if item.get("country_code"))
            predict = _TARGETS[author]
            yield (author, work, year, len(authorships), str(domain) if domain else None,
                   sorted(countries), rows[0].get("author_position"), rows[0].get("is_corresponding"),
                   sorted(set(authorships) - {author}) if predict else [],
                   sorted({i for item in institutions
                           if (i := openalex_number(item.get("id"), "I")) is not None}) if predict else [],
                   openalex_number(topic.get("id"), "T"), openalex_number(source.get("id"), "S"))


def initialize(stage, output, targets):
    global _STAGE, _OUTPUT, _TARGETS
    _STAGE, _OUTPUT, _TARGETS = stage, output, targets


def write_rows(path, schema, rows):
    columns = [[] for _ in schema]
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for row in rows:
                for column, value in zip(columns, row, strict=True):
                    column.append(value)
                if len(columns[0]) == BATCH_ROWS:
                    writer.write_table(pa.Table.from_arrays(columns, schema=schema))
                    columns = [[] for _ in schema]
            if columns[0]:
                writer.write_table(pa.Table.from_arrays(columns, schema=schema))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def scan_shard(shard):
    key = hashlib.sha256(f"{shard.parent.name}/{shard.name}".encode()).hexdigest()[:20]
    output = _OUTPUT / f"{key}.parquet"
    if output.exists():
        return
    schema = {"catalog": CATALOG, "authors": FEATURES, "references": REFERENCES,
              "names": AUTHOR_NAMES}[_STAGE]
    rows = catalog_rows(shard) if _STAGE == "catalog" else metadata_rows(shard)
    write_rows(output, schema, rows)


def scan(shards, target_dir, stage, targets, workers):
    target_dir.mkdir(exist_ok=True, parents=True)
    if workers == 1:
        initialize(stage, target_dir, targets)
        for shard in tqdm(shards, desc=stage, unit="shard"):
            scan_shard(shard)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                                 initargs=(stage, target_dir, targets)) as pool:
            for _ in tqdm(pool.map(scan_shard, shards), total=len(shards), desc=stage, unit="shard"):
                pass


def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def parquet(path):
    return f"read_parquet({sql_path(path)})"


def write_query(db, path, query):
    temporary = path.with_suffix(".pending")
    temporary.unlink(missing_ok=True)
    db.execute(f"COPY ({query}) TO {sql_path(temporary)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    temporary.replace(path)


def select_careers(db, output):
    catalog = parquet(output / "catalog/*.parquet")
    works = f"SELECT publication_year, unnest(authors) AS author_id FROM {catalog}"
    db.execute(f"""CREATE TEMP TABLE potential AS
        SELECT author_id, min(publication_year) AS first_year, max(publication_year) AS last_year,
               count(*) AS paper_count
        FROM ({works}) GROUP BY author_id
        HAVING first_year BETWEEN {FIRST_COHORT} AND {LAST_COHORT} AND paper_count >= 30
               AND last_year - first_year + 1 >= 30""")
    db.execute(f"""CREATE TEMP TABLE active_years AS
        SELECT author_id, publication_year, count(*) AS papers
        FROM ({works}) JOIN potential USING (author_id) GROUP BY author_id, publication_year""")
    db.execute(f"""CREATE TEMP TABLE careers AS
        SELECT p.*, last_year - first_year + 1 AS career_length, gaps.max_gap_year,
               cast(last_year - first_year + 1 - gaps.n_years AS INTEGER) AS num_gap_year,
               first_year IN {PREDICTION_COHORTS} AND gaps.max_gap_year <= {MAIN_GAP} AS predict
        FROM potential p JOIN (
            SELECT author_id, coalesce(max(gap), 0) AS max_gap_year, count(*) AS n_years
            FROM (
                SELECT author_id, publication_year - lag(publication_year)
                       OVER (PARTITION BY author_id ORDER BY publication_year) - 1 AS gap
                FROM active_years
            ) GROUP BY author_id
        ) gaps USING (author_id) WHERE gaps.max_gap_year <= 6""")
    write_query(db, output / "careers.parquet", "SELECT * FROM careers")
    write_query(db, output / "years.parquet", """
        SELECT y.*, cast(row_number() OVER (PARTITION BY author_id ORDER BY publication_year) AS INTEGER) AS active_age
        FROM active_years y SEMI JOIN careers USING (author_id)""")


def classify(db, output):
    works = parquet(output / "authors/*.parquet")
    names = parquet(output / "names/*.parquet")
    detector = Detector(case_sensitive=False)

    def infer(name: str, country: str) -> str:
        if not name or country in EXCLUDED_COUNTRIES:
            return "unknown"
        label = detector.get_gender(name.split()[0]) if name.split() else "unknown"
        return label if label in {"male", "female"} else "unknown"

    db.create_function("infer_gender", infer, null_handling="special")
    write_query(db, output / "author_metadata.parquet", f"""
        WITH field AS (
            SELECT author_id, domain_id FROM {works} WHERE domain_id IS NOT NULL
            GROUP BY author_id, domain_id
            QUALIFY row_number() OVER (PARTITION BY author_id ORDER BY count(*) DESC, domain_id) = 1
        ), affiliation AS (
            SELECT author_id, country FROM (
                SELECT author_id, unnest(country_codes) AS country FROM {works}
            ) GROUP BY author_id, country
            QUALIFY row_number() OVER (PARTITION BY author_id ORDER BY count(*) DESC, country) = 1
        ), author_names AS (
            SELECT author_id, min(name) AS name FROM {names} GROUP BY author_id
        )
        SELECT c.*, f.domain_id, infer_gender(n.name, a.country) AS gender
        FROM {parquet(output / "careers.parquet")} c LEFT JOIN field f USING (author_id)
        LEFT JOIN affiliation a USING (author_id) LEFT JOIN author_names n USING (author_id)""")


def prepare_work_features(db, output):
    works = parquet(output / "authors/*.parquet")
    careers = parquet(output / "careers.parquet")
    refs = parquet(output / "references/*.parquet")
    years = parquet(output / "years.parquet")
    write_query(db, output / "team_size.parquet", f"""
        SELECT author_id, publication_year, sum(team_size) AS team_sum, count(*) AS team_n
        FROM {works} GROUP BY author_id, publication_year""")
    write_query(db, output / "predictor_works.parquet", f"""
        SELECT 'A' || author_id AS author_id, 'W' || work_id AS work_id, active_age,
               team_size, domain_id, author_position, is_corresponding, coauthor_ids,
               institution_ids, primary_topic_id, source_id
        FROM {works} w JOIN {years} y USING (author_id, publication_year)
        SEMI JOIN (SELECT author_id FROM {careers} WHERE predict) p USING (author_id)""")
    db.execute(f"""CREATE TEMP TABLE owners AS
        SELECT w.work_id, w.author_id, w.publication_year, c.predict
        FROM {works} w JOIN {careers} c USING (author_id)""")
    # Descriptive career citations sum incoming work citations across an author's papers.
    # For prediction we count each distinct non-self citing work once per author-year.
    db.execute(f"""CREATE TEMP VIEW relevant_edges AS
        SELECT author_id, work_id, citing_work_id, citing_year, predict,
               list_contains(authors, author_id) AS self_citation
        FROM (
            SELECT citing_work_id, citing_year, authors, unnest("references") AS work_id FROM {refs}
        ) JOIN owners USING (work_id) WHERE citing_year >= publication_year""")
    write_query(db, output / "career_citations.parquet", """
        SELECT author_id, count(*) AS career_citations FROM relevant_edges GROUP BY author_id""")
    write_query(db, output / "citation_years.parquet", """
        SELECT 'A' || author_id AS author_id, citing_year AS citing_publication_year,
               count(DISTINCT citing_work_id) AS nonself_citing_works
        FROM relevant_edges WHERE predict AND NOT self_citation GROUP BY author_id, citing_year""")


def prepare(snapshot: Path, output: Path, workers: int, memory: str):
    output.mkdir(exist_ok=True, parents=True)
    works = snapshot_shards(snapshot, "works")
    names = snapshot_shards(snapshot, "authors")
    identity = {"snapshot": str(snapshot.resolve()), "end_year": OBSERVATION_END, "schema_version": 1}
    fingerprints = hashlib.sha256()
    for path in works + names:
        stat = path.stat()
        fingerprints.update(f"{path.relative_to(snapshot)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    identity["snapshot_shard_fingerprint"] = fingerprints.hexdigest()
    identity["work_shards"], identity["author_shards"] = len(works), len(names)
    manifest = output / "snapshot.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Snapshot or extraction version changed. Choose a new run directory.")
    if (output / "complete").exists():
        return
    manifest.write_text(json.dumps(identity, indent=2) + "\n")
    scan(works, output / "catalog", "catalog", {}, workers)
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [workers])
        db.execute("SET memory_limit = ?", [memory])
        db.execute("SET temp_directory = ?", [str(output / "spill")])
        db.execute("SET preserve_insertion_order = false")
        print("Selecting author careers", flush=True)
        select_careers(db, output)
        targets = dict(db.execute("SELECT author_id, predict FROM careers").fetchall())
        if not targets:
            raise ValueError("Snapshot has no eligible authors")
        scan(works, output / "authors", "authors", targets, workers)
        scan(names, output / "names", "names", targets, workers)
        work_ids = set(db.execute(
            f"SELECT DISTINCT work_id FROM {parquet(output / 'authors/*.parquet')}"
        ).fetchnumpy()["work_id"].tolist())
        scan(works, output / "references", "references", work_ids, workers)
        print("Aggregating career metadata and historical citations", flush=True)
        classify(db, output)
        prepare_work_features(db, output)
    (output / "complete").touch()
