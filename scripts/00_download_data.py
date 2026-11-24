"""Download and verify the selected PTB-XL source files."""

from ecgxai.data.prepare import main

if __name__ == "__main__":
    raise SystemExit(main(step="download"))
