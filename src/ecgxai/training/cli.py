"""Command-line entry point for stage 05 training."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from ecgxai.data.dataset import TRAIN_CONFIG
from ecgxai.data.prepare import DEFAULT_CONFIG
from ecgxai.training.config import load_train_config
from ecgxai.training.trainer import train

LOGGER = logging.getLogger(__name__)


class _ArgumentParser(argparse.ArgumentParser):
    """Route CLI syntax errors through the same log and exit code as training errors."""

    def error(self, message: str) -> NoReturn:
        """Let main report the argument error and return status one."""
        raise ValueError(message)


def main(argv: Sequence[str] | None = None) -> int:
    """Read the supplied configs, run training and report failures to the shell."""
    parser = _ArgumentParser(description="Train a stage 05 ECG model.")
    parser.add_argument("--data-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--run-name", help="name for a new run directory")
    parser.add_argument("--max-batches", type=int, help="cap batches per split per epoch for testing")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        args = parser.parse_args(argv)
        paths = train(load_train_config(args.train_config), args.data_config,
                      run_name=args.run_name, max_batches=args.max_batches)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    LOGGER.info("Training artifacts written to %s", paths.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
