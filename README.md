# Quantifying and predicting independence in scientific careers

Reproduction code for the paper by Bili Zheng, Ana C. M. Brito, Filipi N. Silva, Satyaki Sikdar, Diego R. Amancio, and Santo Fortunato. The Overleaf export from 2026-12-07 contains six main figures and 133 supplementary figures. [Figure inventory](independence/figures.csv)

## Install

Use Python 3.11 or later on Linux or macOS. We tested the code with Python 3.13. [Tested dependency versions](requirements-tested.txt)

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-tested.txt -e ".[test]"
python -m pytest -q
```

## Regenerate figures from the study data

The study data will be available on Zenodo. The DOI is pending. Use the paths where you saved the archive files.

```sh
independence study \
  --run-dir runs/study \
  --annual-30 data/30_author_yearly_analysis.parquet \
  --annual-40 data/40_author_yearly_analysis.parquet \
  --work-statistics data/study_work_statistics.parquet \
  --prediction-metrics data/prediction_date_harmonization \
  --conditional-metrics data/conditional_timing_metrics.parquet \
  --cluster-prefix data/cluster_results_30_author_yearly_analysis_euclidean_normalize_0_y1988_1992
```

| Input | What to supply |
|---|---|
| Annual study tables | Scored author-year histories for the 30-year and 40-year windows, with cohort, domain, gender, gaps, and publication counts. |
| Work statistics | Author-year aggregates from the study. To build this table, replace `--work-statistics` with `--snapshot /path/to/openalex-snapshot`. The command reads four leaf columns from the Parquet works files and matches them to the authors and career years in the study. If you have an author-work crosswalk for the study cohorts, add `--career-works` to use its publication years and work IDs. |
| Prediction metrics | The directory containing `59_signal_auc.parquet`, `60_landmark2_ever_auc.parquet`, `63_landmark_grid_auc.parquet`, `65_early_landmark_auc.csv`, `66_common_risk_auc.csv`, and `55_age18_ablation.csv`. Figure S133 uses the separate file passed to `--conditional-metrics`. |
| Cluster prefix | The shared path prefix for `_assignments.parquet`, `_centroids.parquet`, `_raw_timeseries.parquet`, and `_metrics.parquet`. Omit the prefix to draw a new sample and fit six clusters. |

To refit the prediction models, replace `--prediction-metrics` and `--conditional-metrics` with `--prediction-panel data/annual_signals.parquet --predictor-works data/aligned_works.parquet`. Use the prediction panel and work extract with the same author-work publication-year alignment. The annual scores determine the prediction targets, and the work extract supplies the first-year domain control. This runs the timing, future-onset, fixed-sample, conditional timing, and signal ablation analyses.

The command writes PDFs under `runs/study/figures` using the manuscript filenames and supplementary directory structure. It also saves prediction plots as SVGs. Find the tables used to draw the figures and the work-matching counts under `runs/study/metrics`.

The main descriptive figures allow at most four years without publications between successive publication years. Independence starts at the first of two successive publication-active years with mean brain probability at least 0.50. Figure 2 follows each career for as long as it is observed. Figures 3 to 5 measure elapsed calendar years from the first publication and include starts through year 30. Persistence requires a score of at least 0.50 in half or more of the active years after the start of independence.

Figure 4 groups authors by their average team size across papers published before independence. Points show bin means with approximate 95% confidence intervals. The citation panels rank authors by career citations within each field and entry cohort.

## Build the analysis from the OpenAlex snapshot

Download the works and authors entities in gzip JSON Lines format. Use the dated study snapshot if you have it. [OpenAlex download instructions](https://help.openalex.org/tutorials/download-the-snapshot/)

```sh
aws s3 sync s3://openalex/data/jsonl/works openalex-snapshot/data/jsonl/works --no-sign-request
aws s3 sync s3://openalex/data/jsonl/authors openalex-snapshot/data/jsonl/authors --no-sign-request
```

The extractor accepts `data/jsonl/<entity>/updated_date=*/part*.gz` and `data/<entity>/updated_date=*/part*.gz`. If your legacy snapshot is stored under `legacy-data`, pass that directory as the snapshot path.

Extraction makes three passes over the works files. The run directory holds the per-shard Parquet files and DuckDB's temporary files. You can resume a run with the same snapshot. Start a new run directory for a different snapshot.

```sh
independence prepare --snapshot /path/to/openalex-snapshot \
  --run-dir runs/openalex --workers 12 --memory 32GB

independence analyze --run-dir runs/openalex --workers 12 \
  --brain-scores data/brain_probabilities.parquet
```

`independence run` runs both steps. The workflow builds publication histories, domain and gender labels, and publication and collaboration measures. It counts each non-self citing work once per focal author per year. It then constructs the prediction targets and risk sets, fits logistic models with author-level folds, fits the clusters, and draws the figures.

By default the run checks all 139 figure paths. Use `--main-only` to skip the 120 descriptive sensitivity PDFs and keep the prediction supplement.

### Brain-probability scores

Fengli Xu, Lingfei Wu, and James Evans describe the method in *Flat teams drive scientific innovation*, PNAS 119(23), e2200927119 (2022). The classifier and feature extraction belong in the placeholder module. [Classifier placeholder](independence/brain_classifier.py) · [Publication](https://doi.org/10.1073/pnas.2200927119) · [Supporting information](https://knowledge.uchicago.edu/records/q05ca-nq160) · [Xu et al. contribution data](https://doi.org/10.5281/zenodo.6569339)

Pass a Parquet, CSV, or TSV file to `--brain-scores`.

| One row per | Required columns |
|---|---|
| Author-year | `author_id`, `publication_year`, `brain_probability` |
| Author-work | `author_id`, `work_id`, `publication_year`, `brain_probability` |

Scores must be finite and fall between 0 and 1, inclusive. When you supply author-work scores, the loader averages them over each author's works in that active year. It also accepts `avg_brain_prob` from the study archive. The default requires scores for every active year of each eligible career. Use `--allow-unscored` to drop incomplete careers and record how many were dropped.

Run `independence smoke --run-dir runs/smoke` to test the pipeline offline. It builds a small synthetic snapshot and generates every figure using fewer ages and cutoffs. Add `--full-grid` to fit every age and cutoff from the paper. To use deterministic placeholder scores with a full snapshot, pass `--synthetic-brain`. The figures label those scores as synthetic.

## Manuscript source checksums

| Overleaf source file | SHA-256 |
|---|---|
| `main.tex` | `2fc80b2b1e9134502726f1954411bf7a7a5c4bd32df89859a24a761ab747bbf1` |
| `supplementary information.tex` | `5f82b57a32cb7888fea81d39d034c77910dc22ed24436a8e220dd4406f66345a` |
