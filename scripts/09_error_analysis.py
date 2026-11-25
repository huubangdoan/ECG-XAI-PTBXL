"""Write stage 09 error-analysis reports for an evaluated run."""

import sys

from ecgxai.evaluation.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["errors", *sys.argv[1:]]))
