"""Check stage 10 IG against cascading parameter randomization and amplitude (stage 12)."""

import sys

from ecgxai.explainability.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["sanity-check", *sys.argv[1:]]))
