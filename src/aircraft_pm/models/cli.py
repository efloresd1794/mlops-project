"""CLI for the models package: preprocess, train, evaluate, and experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.config.settings import Settings
from aircraft_pm.models.benchmark import write_benchmark
from aircraft_pm.models.capped import DEFAULT_CAP, write_capped_report
from aircraft_pm.models.comparison import write_comparison
from aircraft_pm.models.experiment import prepare, run

PROCESSED_SUBDIR = Path("processed") / "FD001"
REPORT_PATH = Path("reports") / "generated" / "fd001_experiment.json"


def _data_dir() -> Path:
    return Path(Settings().data_dir).resolve()


def cmd_preprocess(seed: int) -> int:
    out_dir = _data_dir() / PROCESSED_SUBDIR
    prepared = prepare(_data_dir(), seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared.artifact.save(out_dir / "preprocessing.json")
    atomic_write_text(
        (out_dir / "split.json"),
        json.dumps(prepared.split.as_dict(), indent=2) + "\n",
    )
    print(f"Preprocessing artifact: {out_dir / 'preprocessing.json'}")
    print(f"Features: {len(prepared.artifact.feature_names)}")
    dropped = list(prepared.artifact.dropped_constant_sensors)
    print(f"Dropped constant sensors: {dropped}")
    return 0


def cmd_train(seed: int) -> int:
    report = run(_data_dir(), _data_dir() / PROCESSED_SUBDIR, seed)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(REPORT_PATH, json.dumps(report, indent=2) + "\n")
    print(f"Report written to {REPORT_PATH}")
    return cmd_evaluate()


def cmd_evaluate() -> int:
    if not REPORT_PATH.exists():
        print("No report found. Run `make train` first.")
        return 1
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    for split_name in ("validation", "official_test"):
        print(f"\n{split_name} (seed={report['seed']})")
        print(f"{'model':<24}{'MAE':>10}{'RMSE':>10}{'R2':>10}")
        for model_name, m in report["results"][split_name].items():
            if "mae_cycles" not in m:
                continue
            print(
                f"{model_name:<24}{m['mae_cycles']:>10.2f}"
                f"{m['rmse_cycles']:>10.2f}{m['r2']:>10.3f}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aircraft_pm.models")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preprocess", "train"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=Settings().seed)
    sub.add_parser("evaluate")
    capped = sub.add_parser(
        "capped", help="Compare a capped-RUL model with the uncapped one"
    )
    capped.add_argument("--cap", type=int, default=DEFAULT_CAP)
    capped.add_argument("--seed", type=int, default=Settings().seed)
    bench = sub.add_parser(
        "benchmark", help="Measure training time, size, latency, throughput"
    )
    bench.add_argument("--seed", type=int, default=Settings().seed)
    compare = sub.add_parser("compare", help="Compare model families (comparison only)")
    compare.add_argument("--seed", type=int, default=Settings().seed)
    args = parser.parse_args(argv)
    if args.command == "compare":
        write_comparison(_data_dir(), args.seed)
        return 0
    if args.command == "preprocess":
        return cmd_preprocess(args.seed)
    if args.command == "train":
        return cmd_train(args.seed)
    if args.command == "capped":
        write_capped_report(_data_dir(), args.seed, args.cap)
        return 0
    if args.command == "benchmark":
        write_benchmark(_data_dir(), args.seed)
        return 0
    return cmd_evaluate()


if __name__ == "__main__":
    raise SystemExit(main())
