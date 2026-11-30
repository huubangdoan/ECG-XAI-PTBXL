"""Evaluate prediction and attribution stability on the test fold (stage 13)."""

import sys

from ecgxai.explainability.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["noise-robustness", *sys.argv[1:]]))
