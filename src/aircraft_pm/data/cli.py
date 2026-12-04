"""Command-line entry point: `python -m aircraft_pm.data {download,validate}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aircraft_pm.config.settings import Settings
from aircraft_pm.data.explore import write_report
from aircraft_pm.data.sources import SUBSET_FILES
from aircraft_pm.data.validation import validate_subset


def cmd_download(data_dir: Path, force: bool) -> int:
    from aircraft_pm.pipeline.ingestion import IngestionError, ingest

    try:
        result = ingest(data_dir, force=force)
    except IngestionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    action = (
        "Downloaded and verified" if result.downloaded else "Reused verified archive"
    )
    print(f"{action}; archive sha256 {result.archive_sha256}")
    print(f"Extracted {len(result.extracted_files)} files")
    print(f"Manifest written to {result.manifest_path}")
    return 0


def cmd_validate(data_dir: Path, subsets: list[str]) -> int:
    extract_dir = data_dir / "raw" / "cmapss"
    exit_code = 0
    for subset in subsets:
        report = validate_subset(extract_dir, subset)
        status = "PASS" if report.passed else "FAIL"
        print(f"[{status}] {subset}")
        for failure in report.failures:
            print(f"  - {failure}")
        if not report.passed:
            exit_code = 1
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aircraft_pm.data")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser(
        "download", help="Download, verify, extract, and write manifest"
    )
    dl.add_argument("--force", action="store_true", help="Re-download even if present")

    val = sub.add_parser("validate", help="Validate extracted C-MAPSS files")
    val.add_argument(
        "--subset",
        action="append",
        choices=sorted(SUBSET_FILES),
        help="Subset to validate (repeatable). Default: FD001",
    )

    ex = sub.add_parser("explore", help="Write a data-understanding report")
    ex.add_argument("--subset", default="FD001", choices=sorted(SUBSET_FILES))
    ex.add_argument(
        "--output",
        type=Path,
        default=Path("docs/data-exploration-fd001.md"),
        help="Markdown report path",
    )

    args = parser.parse_args(argv)
    data_dir = Path(Settings().data_dir).resolve()
    if args.command == "download":
        return cmd_download(data_dir, force=args.force)
    if args.command == "explore":
        write_report(data_dir / "raw" / "cmapss", args.subset, args.output)
        print(f"Report written to {args.output}")
        return 0
    subsets = args.subset or ["FD001"]
    return cmd_validate(data_dir, subsets)


if __name__ == "__main__":
    raise SystemExit(main())
