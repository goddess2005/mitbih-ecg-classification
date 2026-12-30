"""Command-line entry point for the ECG course project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .data import download_dataset, validate_dataset
from .experiment import run_experiment
from .reporting import build_documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ecgcourse",
        description="MIT-BIH binary ECG beat classification course project",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML configuration (default: configs/default.yaml)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download and validate MIT-BIH records")
    download.add_argument("--force", action="store_true", help="Redownload existing files")

    subparsers.add_parser("validate", help="Validate local WFDB records and update manifest")
    subparsers.add_parser("train-evaluate", help="Run preprocessing, features, models, and evaluation")
    subparsers.add_parser("build-documents", help="Generate the two English PDF documents")
    subparsers.add_parser("all", help="Download, run experiment, and build documents")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = Path(args.config) if args.config else None

    try:
        if args.command == "download":
            config = load_config(config_path)
            manifest = download_dataset(config, force=args.force)
            print(
                f"Validated {manifest['record_count']} records; "
                f"manifest saved under {config['paths']['artifacts_dir']}"
            )
        elif args.command == "validate":
            config = load_config(config_path)
            manifest = validate_dataset(config, write_manifest=True)
            print(f"Validated {manifest['record_count']} records successfully")
        elif args.command == "train-evaluate":
            results = run_experiment(config_path)
            rf = results["models"]["random_forest"]
            print(
                f"Completed: random forest macro F1={rf['macro_f1']:.4f}, "
                f"balanced accuracy={rf['balanced_accuracy']:.4f}"
            )
        elif args.command == "build-documents":
            outputs = build_documents(config_path)
            for label, path in outputs.items():
                print(f"{label}: {path}")
        elif args.command == "all":
            config = load_config(config_path)
            download_dataset(config)
            run_experiment(config_path)
            outputs = build_documents(config_path)
            for label, path in outputs.items():
                print(f"{label}: {path}")
        else:
            parser.error(f"Unknown command: {args.command}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
