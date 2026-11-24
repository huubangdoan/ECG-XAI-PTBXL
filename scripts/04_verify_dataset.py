"""Verify the model-ready dataset and write its dataset card."""

from ecgxai.data.prepare import main

if __name__ == "__main__":
    raise SystemExit(main(step="verify"))
