"""Audit all PTB-XL waveforms referenced by the master metadata."""

from ecgxai.data.prepare import main

if __name__ == "__main__":
    raise SystemExit(main(step="audit"))
