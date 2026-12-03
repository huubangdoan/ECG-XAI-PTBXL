"""Test stage 10 attribution windows and leads with occlusion (stage 11)."""

import sys

from ecgxai.explainability.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["window-occlusion", *sys.argv[1:]]))
