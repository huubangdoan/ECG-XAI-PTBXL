"""Evaluate a stage 05 run with validation-selected thresholds (stage 06)."""

import sys

from ecgxai.evaluation.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
