"""Run data preparation steps in the requested order."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import yaml

from ecgxai.config import DataConfig, load_config
from ecgxai.data.arrays import build_arrays
from ecgxai.data.audit import DEFAULT_WORKERS, audit_signals
from ecgxai.data.download import download_dataset
from ecgxai.data.metadata import build_metadata
from ecgxai.data.verify import verify_dataset

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "data.yaml"
STEPS = {
    "download": download_dataset,
    "metadata": build_metadata,
    "audit": audit_signals,
    "arrays": build_arrays,
    "verify": verify_dataset,
}
LOGGER = logging.getLogger(__name__)


def _audit_workers(config_path: Path) -> int:
    """Read the audit-specific option alongside the existing data config schema."""
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8")).get(
        "audit", {"workers": DEFAULT_WORKERS})
    workers = settings.get("workers") if isinstance(settings, dict) else None
    if type(workers) is not int or workers < 1:
        raise ValueError("audit.workers: expected a positive integer")
    return workers


def run_steps(
    cfg: DataConfig, steps: Sequence[str], *, source_dir: Path | None = None,
    force: bool = False, audit_workers: int = DEFAULT_WORKERS,
) -> int:
    """Execute registered steps in order, returning 1 after a failed step."""
    if list(steps) == ["all"]:
        steps = list(STEPS)
    unknown = [name for name in steps if name not in STEPS]
    if unknown:
        raise ValueError(f"steps: unknown step(s) {', '.join(unknown)}")
    options = {
        "download": {"source_dir": source_dir},
        "audit": {"workers": audit_workers},
        "arrays": {"force": force, "audit_workers": audit_workers},
        "verify": {"audit_workers": audit_workers},
    }
    for name in steps:
        result = STEPS[name](cfg, **options.get(name, {}))
        if result.get("n_failed", 0):
            return 1
    return 0


def main(argv: Sequence[str] | None = None, *, step: str | None = None) -> int:
    """Parse CLI options and run the pipeline or a single fixed step."""
    description = f"Run PTB-XL step: {step}" if step else "Prepare PTB-XL data in the requested step order."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="data YAML (default: configs/data.yaml)")
    if step is None:
        names = ",".join(STEPS)
        parser.add_argument("--steps", default="all",
                            help=f"all (default) or comma-separated steps ({names})")
    if step in (None, "download"):
        parser.add_argument("--source-dir", type=Path, help="copy verified files from a local PTB-XL source")
    if step in (None, "arrays"):
        parser.add_argument("--force", action="store_true", help="rebuild step 03 even if a manifest exists")
    args = parser.parse_args(argv)
    selected = [step] if step else [name.strip() for name in args.steps.split(",")]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = load_config(args.config)
        extended = {"all", "audit", "arrays", "verify"}.intersection(selected)
        workers = _audit_workers(args.config) if extended else DEFAULT_WORKERS
        return run_steps(cfg, selected, source_dir=getattr(args, "source_dir", None),
                         force=getattr(args, "force", False), audit_workers=workers)
    except (OSError, ValueError, KeyError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
