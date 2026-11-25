"""Write Integrated Gradients attributions and heatmaps for a stage 05 run (stage 07)."""

import sys

from ecgxai.explainability.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["explain", *sys.argv[1:]]))
