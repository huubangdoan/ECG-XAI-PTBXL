"""Command-line entry point for stage 07 attributions and stage 08 occlusion verification."""

import argparse
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

from ecgxai.data.prepare import DEFAULT_CONFIG
from ecgxai.explainability.config import DEFAULT_EXPLAIN_CONFIG, TARGET_SPLITS, load_explain_config
from ecgxai.explainability.explain import explain_run
from ecgxai.explainability.occlusion import verify_run

LOGGER = logging.getLogger(__name__)


class _ArgumentParser(argparse.ArgumentParser):
    """Route CLI syntax errors through the same log and exit code as stage errors."""

    def error(self, message: str) -> NoReturn:
        """Let main report the argument error and return status one."""
        raise ValueError(message)


def _parser() -> _ArgumentParser:
    """Build the explain and verify subcommands."""
    parser = _ArgumentParser(description="Explain a stage 05 run or verify its attributions.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("explain", "stage 07: Integrated Gradients attributions and heatmaps"),
                       ("verify", "stage 08: occlusion check of the stage 07 attributions")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--data-config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--explain-config", type=Path, default=DEFAULT_EXPLAIN_CONFIG)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--split", choices=TARGET_SPLITS, default=None,
                             help="defaults to xai.target_split")
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected stage and report failures to the shell."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        args = _parser().parse_args(argv)
        explain_cfg = load_explain_config(args.explain_config)
        if args.command == "explain":
            if args.split is not None:
                explain_cfg = replace(explain_cfg, target_split=args.split)
            result = explain_run(args.run_dir, args.data_config, explain_cfg, device=args.device)
            LOGGER.info("%d attributions for %s indexed in %s", result["n_attributions"], result["split"],
                        result["index"])
        else:
            summary = verify_run(args.run_dir, args.data_config, explain_cfg, split=args.split,
                                 device=args.device)
            LOGGER.info("Occlusion check of %d pairs written to %s", summary["n_pairs"],
                        args.run_dir.resolve())
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
