"""Run the snapshot, scoring, figure and prediction stages."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from importlib.resources import files
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("run", "Run all stages and verify the manuscript figure inventory"),
        ("prepare", "Extract careers, metadata and citations from the snapshot"),
        ("analyze", "Use prepared snapshot files to compute and plot the analyses"),
        ("smoke", "Run the complete pipeline on invented OpenAlex records"),
        ("study", "Render figures using archived study datasets and fitted metrics"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--workers", type=int, default=4)
        if name in {"run", "prepare"}:
            command.add_argument("--snapshot", type=Path, required=True)
        if name in {"run", "prepare", "smoke"}:
            command.add_argument("--memory", default="16GB", help="DuckDB memory limit")
        if name in {"run", "analyze"}:
            scores = command.add_mutually_exclusive_group(required=True)
            scores.add_argument("--brain-scores", type=Path)
            scores.add_argument("--synthetic-brain", action="store_true")
            command.add_argument("--allow-unscored", action="store_true")
        if name in {"run", "analyze", "smoke", "study"}:
            command.add_argument("--main-only", action="store_true", help="Skip the 120 descriptive supplement PDFs")
        if name == "smoke":
            command.add_argument("--full-grid", action="store_true", help="Fit every manuscript age and cutoff")
        if name == "study":
            command.add_argument("--annual-30", required=True, type=Path)
            command.add_argument("--annual-40", required=True, type=Path)
            prediction = command.add_mutually_exclusive_group(required=True)
            prediction.add_argument("--prediction-metrics", type=Path)
            prediction.add_argument("--prediction-panel", type=Path)
            command.add_argument("--conditional-metrics", type=Path)
            command.add_argument("--predictor-works", type=Path)
            command.add_argument("--cluster-prefix", type=Path)
            command.add_argument("--career-works", type=Path)
            command.add_argument("--snapshot", type=Path)
            command.add_argument("--work-statistics", type=Path)
            command.add_argument("--memory", default="16GB")
    return parser


def verify_figures(output: Path, main_only: bool):
    with files("independence").joinpath("figures.csv").open(newline="") as source:
        expected = [row["path"] for row in csv.DictReader(source)
                    if not main_only or row["stage"] != "descriptive_supplement"]
    missing = [name for name in expected if not (output / name).is_file()]
    if missing:
        raise RuntimeError("Missing figure files: " + ", ".join(missing))
    print(f"Verified {len(expected)} manuscript PDFs in {output}", flush=True)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error("--workers must be between 1 and 24")
    os.environ["POLARS_MAX_THREADS"] = str(args.workers)
    os.environ["OMP_NUM_THREADS"] = str(args.workers)
    os.environ["MPLBACKEND"] = "Agg"
    output = args.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # An advisory lock is released on process exit, including an interrupted run.
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is writing to {output}")
        run(args, output, parser)


def run(args, output, parser):
    if args.command != "prepare":
        (output / "figure_run.json").unlink(missing_ok=True)
    if args.command == "study":
        from .study import render_study

        if args.work_statistics is None and args.snapshot is None:
            parser.error("Provide --work-statistics or --snapshot")
        if args.prediction_metrics and args.conditional_metrics is None:
            parser.error("--prediction-metrics requires --conditional-metrics")
        if args.prediction_panel and args.predictor_works is None:
            parser.error("--prediction-panel requires --predictor-works")
        render_study(args, output)
        verify_figures(output / "figures", args.main_only)
        (output / "figure_run.json").write_text(json.dumps({
            "source": "archived study datasets", "main_only": args.main_only,
            "descriptive_max_gap_years": 4, "prediction_max_gap_years": 3,
            "prediction_source": "refit" if args.prediction_panel else "archived metrics",
        }, indent=2) + "\n")
        return
    data = output / "prepared"
    if args.command in {"run", "prepare", "smoke"}:
        from .openalex import prepare

        if args.command == "smoke":
            from .fixture import make_snapshot

            snapshot = output / "fixture"
            if not (data / "complete").exists() and not (snapshot / "complete").exists():
                make_snapshot(snapshot)
                (snapshot / "complete").touch()
        else:
            snapshot = args.snapshot.resolve()
        prepare(snapshot, data, args.workers, args.memory)
    if args.command == "prepare":
        return
    if not (data / "complete").is_file():
        parser.error(f"No completed snapshot preparation at {data}")

    from .brain_scores import attach_scores
    from .descriptive import plot_descriptive
    from .prediction import fit_prediction
    from .prediction_figures import plot_prediction

    source = getattr(args, "brain_scores", None)
    synthetic = source is None
    metrics = output / "metrics"
    figures = output / "figures"
    attach_scores(data, metrics, source.resolve() if source else None, getattr(args, "allow_unscored", False))
    annual = metrics / "annual_scores.parquet"
    fit_prediction(data, annual, metrics, sparse_grid=args.command == "smoke" and not args.full_grid)
    plot_prediction(metrics, figures, synthetic)
    plot_descriptive(annual, figures, metrics, synthetic, supplementary=not args.main_only)
    verify_figures(figures, args.main_only)
    (output / "figure_run.json").write_text(json.dumps({"synthetic_brain": synthetic,
                                                        "main_only": args.main_only}, indent=2) + "\n")


if __name__ == "__main__":
    main()
