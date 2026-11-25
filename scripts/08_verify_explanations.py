"""Check stage 07 attributions by occluding high and control windows (stage 08)."""

import sys

from ecgxai.explainability.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["verify", *sys.argv[1:]]))
