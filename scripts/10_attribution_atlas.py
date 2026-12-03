"""Summarize stage 07 attributions by lead and R-relative window (stage 10)."""

import sys

from ecgxai.explainability.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["atlas", *sys.argv[1:]]))
