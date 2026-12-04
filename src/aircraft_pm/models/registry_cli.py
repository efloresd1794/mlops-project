"""CLI for the MLflow registry workflow.

python -m aircraft_pm.models.registry_cli register --kind hgb|naive [--seed N]
python -m aircraft_pm.models.registry_cli validate --version V
python -m aircraft_pm.models.registry_cli promote --version V
python -m aircraft_pm.models.registry_cli rollback --version V
python -m aircraft_pm.models.registry_cli status
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aircraft_pm.config.settings import Settings
from aircraft_pm.models.experiment import MODEL_KINDS
from aircraft_pm.models.gates import load_gates
from aircraft_pm.models.promote import promote, rollback, status
from aircraft_pm.models.tracking import train_and_register
from aircraft_pm.models.validate_candidate import validate

GATES_PATH = Path("configs") / "quality_gates.yaml"


def _print_report(report_dict: dict[str, object]) -> None:
    checks = report_dict["checks"]
    assert isinstance(checks, list)
    for check in checks:
        mark = "PASS" if check["passed"] else "FAIL"
        print(f"  [{mark}] {check['name']}: {check['detail']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aircraft_pm.models.registry_cli")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser(
        "register", help="Train, log to MLflow, register a new version"
    )
    reg.add_argument("--kind", choices=MODEL_KINDS, required=True)
    reg.add_argument("--seed", type=int, default=None)
    val = sub.add_parser("validate", help="Run quality gates on a registered version")
    val.add_argument("--version", required=True)
    pro = sub.add_parser(
        "promote", help="Validate, then move the champion alias if passing"
    )
    pro.add_argument("--version", required=True)
    rol = sub.add_parser(
        "rollback", help="Point the champion alias at an approved version"
    )
    rol.add_argument("--version", required=True)
    sub.add_parser("status", help="Show the champion alias and registered versions")
    args = parser.parse_args(argv)

    settings = Settings()
    try:
        if args.command == "register":
            seed = args.seed if args.seed is not None else settings.seed
            result = train_and_register(settings, args.kind, seed)
            print(
                f"Registered {result.model_name} v{result.version} "
                f"(kind={result.kind}, run_id={result.run_id}, "
                f"val MAE={result.validation_mae_cycles:.2f} cycles)"
            )
            return 0

        if args.command == "validate":
            report = validate(settings, args.version, load_gates(GATES_PATH))
            verdict = "PASSED" if report.passed else "FAILED"
            print(f"Validation of v{args.version}: {verdict}")
            _print_report(report.to_dict())
            return 0 if report.passed else 2

        if args.command == "promote":
            outcome = promote(settings, args.version, load_gates(GATES_PATH))
            _print_report(outcome.report.to_dict())
            if outcome.promoted:
                print(
                    f"PROMOTED v{args.version}: {settings.champion_alias} "
                    f"{outcome.previous_champion or '(none)'} -> {args.version}"
                )
                return 0
            print(
                f"REJECTED v{args.version}: {settings.champion_alias} stays at "
                f"{outcome.previous_champion or '(none)'}"
            )
            return 2

        if args.command == "rollback":
            previous = rollback(settings, args.version)
            print(
                f"ROLLED BACK: {settings.champion_alias} "
                f"{previous or '(none)'} -> {args.version}"
            )
            return 0

        print(json.dumps(status(settings), indent=2))
        return 0
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
