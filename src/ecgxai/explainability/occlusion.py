"""Stage 08: check attributions by occluding the highest-attribution window against a control window."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from torch import nn

from ecgxai.artifacts import open_run
from ecgxai.config import LEADS, SPLITS, SUPERCLASSES, DataConfig
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.evaluation.evaluate import resolve_data_config
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.evaluation.thresholds import read_thresholds
from ecgxai.explainability.config import ExplainConfig, resolve_explain_config
from ecgxai.explainability.explain import load_signals, read_attribution_index, split_records
from ecgxai.io_utils import atomic_write_csv, atomic_write_json, sha256_file
from ecgxai.training.config import resolve_device

REPORT_COLUMNS = ("ecg_id", "patient_id", "class", "prob", "high_start", "control_start", "drop_high",
                  "drop_control")
PROVENANCE_KEYS = ("checkpoint_sha256", "data_config_hash", "signal_variant", "baseline", "n_steps", "seed",
                   "window_size", "step_size")
STATISTIC_KEYS = ("n_pairs", "n_patients", "mean_drop_high", "mean_drop_control", "frac_high_gt_control",
                  "wilcoxon_statistic", "wilcoxon_p", "wilcoxon_note")
SUMMARY_KEYS = (*PROVENANCE_KEYS, *STATISTIC_KEYS)
MIN_PATIENTS = 10


def legal_starts(n_samples: int, window_size: int, step_size: int) -> np.ndarray:
    """Return the window starts ``range(0, n_samples - window_size + 1, step_size)``."""
    if window_size > n_samples:
        raise ValueError(f"xai.occlusion.window_size: {window_size} exceeds n_samples {n_samples}")
    return np.arange(0, n_samples - window_size + 1, step_size)


def check_control_windows(n_samples: int, window_size: int, step_size: int) -> None:
    """Require a non-overlapping legal control start for every legal high-attribution start."""
    starts = legal_starts(n_samples, window_size, step_size)
    for high in starts:
        if not ((starts + window_size <= high) | (starts >= high + window_size)).any():
            raise ValueError(
                f"xai.occlusion.window_size {window_size} / xai.occlusion.step_size {step_size}: no legal "
                f"control window avoids a high-attribution window at {high} (n_samples {n_samples})")


def high_start(attribution: np.ndarray, starts: np.ndarray, window_size: int) -> int:
    """Return the start whose window has the largest positive attribution over all leads (lowest on ties)."""
    positive = np.clip(np.asarray(attribution, dtype=np.float64), 0, None).sum(axis=0)
    scores = np.array([positive[start:start + window_size].sum() for start in starts])
    return int(starts[np.argmax(scores)])


def control_start(
    starts: np.ndarray, high: int, window_size: int, step_size: int, rng: np.random.Generator,
) -> int:
    """Draw a legal start whose window does not overlap the high-attribution window."""
    free = starts[(starts + window_size <= high) | (starts >= high + window_size)]
    if not len(free):
        raise ValueError(f"xai.occlusion.window_size {window_size} / xai.occlusion.step_size {step_size}: "
                         f"no legal control window avoids the high-attribution window at {high}")
    return int(rng.choice(free))


def occlude(x: np.ndarray, start: int, window_size: int) -> np.ndarray:
    """Return a copy of (leads, samples) with every lead set to 0 (the train mean) in the window."""
    occluded = np.array(x, dtype=np.float32, copy=True)
    occluded[:, start:start + window_size] = 0
    return occluded


def occlusion_pair(
    model: nn.Module, x: np.ndarray, attribution: np.ndarray, class_index: int, *,
    window_size: int, step_size: int, rng: np.random.Generator,
) -> dict:
    """Occlude the high and control windows of one z-scored ECG and return both probability drops."""
    if np.shape(attribution) != np.shape(x):
        raise ValueError(f"attribution: expected shape {np.shape(x)}, got {np.shape(attribution)}")
    starts = legal_starts(np.shape(x)[-1], window_size, step_size)
    high = high_start(attribution, starts, window_size)
    control = control_start(starts, high, window_size, step_size, rng)
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    batch = torch.from_numpy(np.stack([np.asarray(x, dtype=np.float32), occlude(x, high, window_size),
                                       occlude(x, control, window_size)])).to(device)
    model.eval()
    with torch.inference_mode():
        before, after_high, after_control = model(batch)[:, class_index].sigmoid().double().cpu().tolist()
    return {"high_start": high, "control_start": control, "drop_high": before - after_high,
            "drop_control": before - after_control}


def summarize_occlusion(report: pd.DataFrame) -> dict:
    """Aggregate drops and run a one-sided Wilcoxon test on one mean difference per patient."""
    if report.empty:
        return {"n_pairs": 0, "n_patients": 0, "mean_drop_high": None, "mean_drop_control": None,
                "frac_high_gt_control": None, "wilcoxon_statistic": None, "wilcoxon_p": None,
                "wilcoxon_note": "no indexed (ecg_id, class) pair reaches its threshold"}
    difference = report["drop_high"] - report["drop_control"]
    per_patient = difference.groupby(report["patient_id"]).mean()
    summary = {
        "n_pairs": len(report), "n_patients": len(per_patient),
        "mean_drop_high": float(report["drop_high"].mean()),
        "mean_drop_control": float(report["drop_control"].mean()),
        "frac_high_gt_control": float((report["drop_high"] > report["drop_control"]).mean()),
        "wilcoxon_statistic": None, "wilcoxon_p": None, "wilcoxon_note": None,
    }
    if len(per_patient) < MIN_PATIENTS:
        summary["wilcoxon_note"] = f"fewer than {MIN_PATIENTS} patients ({len(per_patient)}); test not run"
    elif (per_patient == 0).all():
        summary["wilcoxon_note"] = "every per-patient mean difference is zero; test not run"
    else:
        result = wilcoxon(per_patient.to_numpy(), alternative="greater")
        summary["wilcoxon_statistic"] = float(result.statistic)
        summary["wilcoxon_p"] = float(result.pvalue)
    return summary


def verify_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, explain_cfg: str | Path | ExplainConfig, *,
    split: str | None = None, device: str = "cpu",
) -> dict:
    """Occlude sampled above-threshold (ecg_id, class) pairs from the latest stage 07 index of ``split``.

    The old summary and report are removed before any drop is computed; the report is published first
    and the summary, with the stage 07 provenance in front, last.
    """
    paths = open_run(run_dir)
    cfg = resolve_data_config(data_cfg)
    xai = resolve_explain_config(explain_cfg)
    split = xai.target_split if split is None else split
    if split not in SPLITS:
        raise ValueError(f"split: expected one of {SPLITS}")
    occlusion = xai.occlusion
    check_control_windows(cfg.n_samples, occlusion.window_size, occlusion.step_size)
    if not paths.thresholds.is_file():
        raise ValueError(f"{paths.thresholds}: missing; run stage 06 (evaluate) first")
    checkpoint_sha256 = sha256_file(paths.best_checkpoint)
    thresholds = read_thresholds(paths.thresholds, checkpoint_sha256=checkpoint_sha256)
    device = resolve_device(device)
    model, checkpoint = load_checkpoint(paths.best_checkpoint, device)
    check_data_identity(checkpoint, cfg)
    index, identity = read_attribution_index(paths, split, checkpoint, checkpoint_sha256)
    # Stage 08 draws with xai.seed, and the summary records the stage 07 seed: they must agree.
    if identity["seed"] != xai.seed:
        raise ValueError(f"xai.seed: {xai.seed} differs from the stage 07 seed {identity['seed']} of "
                         f"{split}; verify with the explain config of stage 07 or rerun stage 07")
    provenance = {"checkpoint_sha256": identity["checkpoint_sha256"],
                  "data_config_hash": identity["data_config_hash"],
                  "signal_variant": identity["signal_variant"], "baseline": identity["baseline"],
                  "n_steps": identity["n_steps"], "seed": identity["seed"],
                  "window_size": occlusion.window_size, "step_size": occlusion.step_size}
    paths.occlusion_summary(split).unlink(missing_ok=True)
    paths.occlusion_report(split).unlink(missing_ok=True)

    order = {cls: position for position, cls in enumerate(SUPERCLASSES)}
    candidates = index.loc[index["prob"] >= index["class"].map(thresholds)]
    candidates = candidates.sort_values(["ecg_id", "class"], key=lambda column: column.map(order)
                                        if column.name == "class" else column, kind="stable")
    count = min(occlusion.n_verification_samples, len(candidates))
    chosen = np.sort(np.random.default_rng(xai.seed).choice(len(candidates), size=count, replace=False))
    sample = candidates.iloc[chosen].reset_index(drop=True)
    records = split_records(cfg, split).set_index("ecg_id", drop=False)
    dataset = PTBXLDataset(cfg.processed_dir, split, variant=checkpoint["signal_variant"], return_ids=True)
    rows = []
    for values in sample.to_dict("records"):
        ecg_id, cls = int(values["ecg_id"]), values["class"]
        record = records.loc[[ecg_id]]
        x = load_signals(dataset, record)[0]
        try:
            attribution = np.load(paths.attribution(split, ecg_id, cls), allow_pickle=False)
        except Exception as exc:
            raise ValueError(
                f"{paths.attribution(split, ecg_id, cls).name}: unreadable attribution: {exc}") from exc
        if attribution.shape != (len(LEADS), cfg.n_samples) or x.shape != attribution.shape:
            raise ValueError(f"{paths.attribution(split, ecg_id, cls).name}: expected shape "
                             f"{(len(LEADS), cfg.n_samples)}, got {attribution.shape}")
        drops = occlusion_pair(
            model, x, attribution, order[cls], window_size=occlusion.window_size,
            step_size=occlusion.step_size, rng=np.random.default_rng([xai.seed, ecg_id, order[cls]]))
        rows.append({"ecg_id": ecg_id, "patient_id": record["patient_id"].iloc[0], "class": cls,
                     "prob": float(values["prob"]), **drops})
    report = pd.DataFrame(rows, columns=list(REPORT_COLUMNS))
    summary = {**provenance, **summarize_occlusion(report)}
    atomic_write_csv(paths.occlusion_report(split), report)
    atomic_write_json(paths.occlusion_summary(split), summary)
    return summary
