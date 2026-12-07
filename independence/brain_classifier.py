"""Integration point for a future implementation of the brain-role classifier.

The original method is Xu, Wu and Evans (2022), Flat teams drive scientific
innovation, https://doi.org/10.1073/pnas.2200927119.
"""

from pathlib import Path


def score_openalex(snapshot: Path, output: Path) -> None:
    """Write one row per author-work pair with its publication year and brain probability.

    Output columns are author_id, work_id, publication_year and brain_probability.
    The score must be in [0, 1]. Pass the resulting file to --brain-scores.
    """
    raise NotImplementedError(
        "Insert the fitted Xu, Wu and Evans classifier and its feature extraction here. "
        "Use --brain-scores with archived scores or --synthetic-brain for pipeline testing."
    )
