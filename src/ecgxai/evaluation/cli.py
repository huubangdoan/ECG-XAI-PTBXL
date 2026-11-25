"""Command-line entry point for stage 06 evaluation and stage 09 error analysis."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from ecgxai.config import SPLITS
from ecgxai.data.prepare import DEFAULT_CONFIG
from ecgxai.evaluation.error_analysis import analyze_run
from ecgxai.evaluation.evaluate import evaluate_run

LOGGER = logging.getLogger(__name__)


class _ArgumentParser(argparse.ArgumentParser):
    """Route CLI syntax errors through the same log and exit code as stage errors."""

    def error(self, message: str) -> NoReturn:
        """Let main report the argument error and return status one."""
        raise ValueError(message)


def _parser() -> _ArgumentParser:
    """Build the evaluate and errors subcommands."""
    parser = _ArgumentParser(description="Evaluate a stage 05 run or analyze its errors.")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="stage 06: thresholds, predictions and metrics")
    evaluate.add_argument("--data-config", type=Path, default=DEFAULT_CONFIG)
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--splits", nargs="+", choices=SPLITS, default=["val", "test"])
    evaluate.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    errors = commands.add_parser("errors", help="stage 09: error and subgroup reports")
    errors.add_argument("--data-config", type=Path, default=DEFAULT_CONFIG)
    errors.add_argument("--run-dir", type=Path, required=True)
    errors.add_argument("--split", choices=SPLITS, default="test")
    errors.add_argument("--top-k", type=int, default=10)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected stage and report failures to the shell."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        args = _parser().parse_args(argv)
        if args.command == "evaluate":
            result = evaluate_run(args.run_dir, args.data_config, splits=args.splits, device=args.device)
            LOGGER.info("Thresholds, predictions and metrics written to %s", result["run_dir"])
        else:
            analyze_run(args.run_dir, args.data_config, split=args.split, top_k=args.top_k)
            LOGGER.info("Error analysis for %s written to %s", args.split, args.run_dir.resolve())
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
