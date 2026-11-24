"""Build model-ready PTB-XL arrays from the signal audit."""

from ecgxai.data.prepare import main

if __name__ == "__main__":
    raise SystemExit(main(step="arrays"))
