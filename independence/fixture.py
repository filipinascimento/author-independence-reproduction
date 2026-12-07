"""Generate invented OpenAlex-shaped input for an offline integration run."""

import gzip
from pathlib import Path

import orjson

from .openalex import PREDICTION_COHORTS


def make_snapshot(root: Path, cohort_size: int = 640):
    paths = [root / "data/jsonl" / entity / "updated_date=2023-12-31" for entity in ("works", "authors")]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    with gzip.open(paths[0] / "part_0000.gz", "wb") as works, gzip.open(
        paths[1] / "part_0000.gz", "wb"
    ) as authors:
        for cohort in PREDICTION_COHORTS:
            for i in range(cohort_size):
                author = cohort * 10_000 + i
                author_id = f"https://openalex.org/A{author}"
                name = "John Doe" if i % 2 else "Jane Doe"
                authors.write(orjson.dumps({"id": author_id, "display_name": name}) + b"\n")
                previous = None
                for age in range(1, 34):
                    if age == 9 and i % 11 == 0:
                        continue
                    year = cohort + age - 1
                    domain = 1 + i % 4
                    work_id = f"https://openalex.org/W{author*100+age}"
                    work = {
                        "id": work_id, "publication_year": year,
                        "primary_topic": {"id": f"https://openalex.org/T{i % 5 + age % 3}",
                                          "domain": {"id": f"https://openalex.org/domains/{domain}"}},
                        "primary_location": {"source": {"id": f"https://openalex.org/S{i%7+1}"}},
                        "authorships": [
                            {"author": {"id": author_id}, "author_position": "first" if (age+i) % 3 else "last",
                             "is_corresponding": (age+i) % 5 != 0,
                             "institutions": [{"id": f"https://openalex.org/I{(age//5+i)%6+1}", "country_code": "US"}]},
                            {"author": {"id": f"https://openalex.org/A{900000000+i%7+age%12}"}},
                        ],
                        "referenced_works": [previous] if previous else [],
                    }
                    works.write(orjson.dumps(work) + b"\n")
                    # An external citing work supplies a verifiable non-self citation signal.
                    if (age + i) % 4:
                        citing = {"id": f"https://openalex.org/W{author*100+age+50}",
                                  "publication_year": year,
                                  "referenced_works": [work_id]}
                        works.write(orjson.dumps(citing) + b"\n")
                    previous = work_id
