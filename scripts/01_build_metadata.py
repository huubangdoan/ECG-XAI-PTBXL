"""Build the PTB-XL master table and label report from verified CSVs."""

from ecgxai.data.prepare import main

if __name__ == "__main__":
    raise SystemExit(main(step="metadata"))
