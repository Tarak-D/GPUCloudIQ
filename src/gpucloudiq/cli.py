"""Command-line entry points for local trace preparation."""

import argparse
from pathlib import Path

from gpucloudiq.dataset import download_dataset, prepare_dataset
from gpucloudiq.models import train_models
from gpucloudiq.pipeline import build_pod_hourly_aggregates


def _print_model_results(results: dict[str, object], output_dir: Path) -> None:
    print(f"Evaluation report: {output_dir / 'metrics.json'}")
    classifier = results.get("role_classifier")
    if classifier:
        print(
            "Role classifier: "
            f"macro F1={classifier['macro_f1']:.3f}, "
            f"accuracy={classifier['accuracy']:.3f}, "
            f"test rows={classifier['test_rows']:,}"
        )
    regressor = results.get("runtime_regressor")
    if regressor:
        print(
            "Runtime regressor: "
            f"MAE={regressor['mae_trace_units']:.2f} trace units, "
            f"median-baseline MAE={regressor['median_baseline_mae_trace_units']:.2f}, "
            f"RMSE={regressor['rmse_trace_units']:.2f} "
            f"(baseline {regressor['median_baseline_rmse_trace_units']:.2f}), "
            f"R2={regressor['r2']:.3f}, test rows={regressor['test_rows']:,}"
        )
    anomaly = results.get("anomaly_detector")
    if anomaly:
        print(
            "Anomaly review candidates: "
            f"{anomaly['flagged_training_rows']:,} "
            f"of {anomaly['training_rows']:,} rows"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="gpucloudiq")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "download-dataset",
        help="Download the compact public GPU-disaggregated DLRM trace.",
    )
    prepare_dlrm = commands.add_parser(
        "prepare-dlrm",
        help="Validate the DLRM CSV and derive lifecycle measures.",
    )
    prepare_dlrm.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/disaggregated_DLRM_trace.csv"),
    )
    prepare_dlrm.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/gpu_instances.csv"),
    )
    train = commands.add_parser(
        "train",
        help="Train role, runtime, and anomaly models from prepared data.",
    )
    train.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/gpu_instances.csv"),
    )
    train.add_argument("--output", type=Path, default=Path("models"))
    demo = commands.add_parser(
        "demo",
        help="Download data if needed, prepare it, and train all supported models.",
    )
    demo.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/disaggregated_DLRM_trace.csv"),
    )
    demo.add_argument(
        "--prepared",
        type=Path,
        default=Path("data/processed/gpu_instances.csv"),
    )
    demo.add_argument("--models", type=Path, default=Path("models"))

    prepare = commands.add_parser(
        "prepare",
        help="Create compact aggregates from pod-hourly Parquet partitions.",
    )
    prepare.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/asi_opensource_pod_hourly"),
        help="Extracted pod-hourly dataset directory.",
    )
    prepare.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Directory for curated Parquet tables.",
    )
    prepare.add_argument("--day-start", type=int, default=0)
    prepare.add_argument("--day-end", type=int, default=0)

    args = parser.parse_args()
    if args.command == "download-dataset":
        print(f"Downloaded {download_dataset(Path('data/raw'))}")
    elif args.command == "prepare-dlrm":
        frame = prepare_dataset(args.input, args.output)
        print(f"Prepared {len(frame):,} instances at {args.output}")
    elif args.command == "train":
        results = train_models(args.input, args.output)
        _print_model_results(results, args.output)
    elif args.command == "demo":
        if not args.raw.is_file():
            args.raw = download_dataset(args.raw.parent)
        frame = prepare_dataset(args.raw, args.prepared)
        print(f"Prepared {len(frame):,} instances at {args.prepared}")
        results = train_models(args.prepared, args.models)
        _print_model_results(results, args.models)
    elif args.command == "prepare":
        hourly, workload = build_pod_hourly_aggregates(
            args.input,
            args.output,
            args.day_start,
            args.day_end,
        )
        print(f"Wrote {hourly}")
        print(f"Wrote {workload}")


if __name__ == "__main__":
    main()
