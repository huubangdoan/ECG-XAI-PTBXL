"""Stage 11 window and lead occlusion of eligible true-positive ECG/class pairs."""

# Intent: compare window logit drops to time-matched controls and raw lead drops to IG ranks.
# The atlas pairs digest binds both cohort selection and IG shares to the stage 10 summary.

import logging
from contextlib import contextmanager
from io import BytesIO
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.special import expit
from scipy.stats import spearmanr, wilcoxon

from ecgxai.artifacts import RunPaths, open_run
from ecgxai.config import LEADS, SUPERCLASSES, DataConfig
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.evaluation.evaluate import resolve_data_config
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.explainability import atlas
from ecgxai.explainability.config import TARGET_SPLITS, ExplainConfig, resolve_explain_config
from ecgxai.explainability.explain import attribution_sidecar, load_signals, split_records
from ecgxai.explainability.occlusion import MIN_PATIENTS
from ecgxai.explainability.phases import WINDOW_MS, WINDOWS, detect_r_peaks, window_labels
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, atomic_write_json, read_json, sha256_file
from ecgxai.training.config import resolve_device

LOGGER = logging.getLogger(__name__)
BATCH_SIZE = 128
FILLS = ("zero", "interp")
N_CONTROLS = 5
N_BOOT = 1000
# Stage 06/07 probabilities may carry CUDA TF32 rounding (up to 3.6e-4 on the RTX 3090 run, 2026-11-30);
# 1e-3 absorbs that rounding; the check exists to reject a different model or input.
PROB_TOLERANCE = 1e-3
PAIR_ROW_COLUMNS = (
    "ecg_id", "patient_id", "class", "kind", "target", "fill", "n_masked", "time_fraction",
    "logit0", "prob0", "drop_logit", "drop_prob", "control_drop_logit", "control_drop_prob",
    "control_overlap", "ig_share",
)


def fill_masked(x: np.ndarray, mask: np.ndarray, fill: str) -> np.ndarray:
    """Fill masked time positions on every lead, extending the nearest sample at either edge."""
    x, mask = np.asarray(x), np.asarray(mask)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("x: expected a lead matrix with at least two time samples")
    if mask.shape != (x.shape[1],) or mask.dtype != np.bool_:
        raise ValueError("mask: expected one boolean per time sample")
    if fill not in FILLS:
        raise ValueError(f"fill: expected one of {FILLS}, got {fill!r}")
    result = np.array(x, dtype=np.float32, copy=True)
    if fill == "zero" or mask.all():
        result[:, mask] = 0
    elif mask.any():
        known, missing = np.flatnonzero(~mask), np.flatnonzero(mask)
        for source, dest in zip(x, result, strict=True):
            dest[missing] = np.interp(missing, known, source[known])
    return result


def control_masks(
    mask: np.ndarray, rng: np.random.Generator, n: int = N_CONTROLS,
) -> tuple[np.ndarray, np.ndarray]:
    """Circularly shift the mask and measure the fraction overlapping its original positions."""
    mask = np.asarray(mask)
    if mask.ndim != 1 or mask.dtype != np.bool_ or mask.size < 2 or not mask.any():
        raise ValueError("mask: expected at least two boolean positions, with at least one masked")
    shifts = rng.integers(1, len(mask), size=n)
    masks = np.empty((n, len(mask)), dtype=bool)
    for i, shift in enumerate(shifts):
        masks[i] = np.roll(mask, shift)
    return masks, (masks & mask).sum(axis=1) / mask.sum()


def perturbation_batch(
    x: np.ndarray, labels: np.ndarray, *, ecg_id: int, seed: int,
) -> tuple[np.ndarray, list[dict]]:
    """Build the original, window and control perturbations, then the single-lead ablations."""
    x, labels = np.asarray(x), np.asarray(labels)
    if x.ndim != 2 or x.shape[0] != len(LEADS) or x.shape[1] < 2:
        raise ValueError(f"x: expected ({len(LEADS)}, samples) with at least two time samples")
    t = x.shape[1]
    if labels.shape != (t,) or not np.isin(labels, np.arange(len(WINDOWS))).all():
        raise ValueError("labels: expected a valid window index for each time sample")

    inputs, specs = [], []

    def append(signal, kind, target, fill, n_masked, control=None, overlap=None):
        inputs.append(signal)
        specs.append({"kind": kind, "target": target, "fill": fill, "control": control,
                      "n_masked": n_masked, "n_samples": t, "overlap": overlap})

    original = np.asarray(x, dtype=np.float32)
    append(original, "original", None, None, 0)
    for fill in FILLS:
        for i, window in enumerate(WINDOWS):
            mask = labels == i
            count = int(mask.sum())
            if count == 0:
                continue
            append(fill_masked(x, mask, fill), "window", window, fill, count)
            if count < t:
                rng = np.random.default_rng([seed, ecg_id, i])
                controls, overlaps = control_masks(mask, rng)
                for k, (selected, overlap) in enumerate(zip(controls, overlaps, strict=True)):
                    append(fill_masked(x, selected, fill), "control", window, fill, count, k, float(overlap))
    for i, lead in enumerate(LEADS):
        signal = original.copy()
        signal[i] = 0
        append(signal, "lead", lead, "zero", t)
    return np.stack(inputs), specs


def pair_rows(specs: list[dict], logits: np.ndarray, *, ecg_id: int, patient_id, cls: str,
              ig_shares: dict) -> list[dict]:
    """Report raw target drops and mean matched-control drops for a single ECG/class pair."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (len(specs), len(SUPERCLASSES)) or not np.isfinite(logits).all():
        raise ValueError("logits: expected one finite logit per batch entry and superclass")
    t = specs[0]["n_samples"]
    if t < 2:
        raise ValueError("n_samples: expected at least two time samples")
    for target in (*WINDOWS, *LEADS):
        key = f"share_{target}"
        share = ig_shares.get(key)
        if not isinstance(share, Real) or not np.isfinite(share):
            raise ValueError(f"ig_shares: expected a finite {key}")

    values = logits[:, SUPERCLASSES.index(cls)]
    probs = expit(values)
    drop, drop_prob = values[0] - values, probs[0] - probs
    observations, controls = {}, {}
    for i, spec in enumerate(specs):
        key = spec["target"], spec["fill"]
        if spec["kind"] == "control":
            controls.setdefault(key, []).append(i)
        elif spec["kind"] in ("window", "lead"):
            observations[key] = i

    def row(kind, target, fill):
        key = target, fill
        i = observations.get(key)
        indices = controls.get(key, [])
        count = specs[i]["n_masked"] if i is not None else 0
        return {
            "ecg_id": ecg_id, "patient_id": patient_id, "class": cls, "kind": kind, "target": target,
            "fill": fill, "n_masked": count, "time_fraction": count / t,
            "logit0": float(values[0]), "prob0": float(probs[0]),
            "drop_logit": float(drop[i]) if i is not None else np.nan,
            "drop_prob": float(drop_prob[i]) if i is not None else np.nan,
            "control_drop_logit": float(drop[indices].mean()) if indices else np.nan,
            "control_drop_prob": float(drop_prob[indices].mean()) if indices else np.nan,
            "control_overlap": float(np.mean([specs[j]["overlap"] for j in indices])) if indices else np.nan,
            "ig_share": float(ig_shares[f"share_{target}"]),
        }

    rows = [row("window", window, fill) for fill in FILLS for window in WINDOWS]
    rows.extend(row("lead", lead, "zero") for lead in LEADS)
    return rows


def holm(pvalues) -> list[float]:
    """Apply Holm step-down adjustment and return the adjusted p-values in input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def rank_rho(ig, drop) -> float:
    """Spearman correlation on jointly finite positions with at least three informative observations."""
    ig, drop = np.asarray(ig, dtype=float), np.asarray(drop, dtype=float)
    finite = np.isfinite(ig) & np.isfinite(drop)
    ig, drop = ig[finite], drop[finite]
    if len(ig) < 3 or (ig == ig[0]).all() or (drop == drop[0]).all():
        return np.nan
    return float(spearmanr(ig, drop).statistic)


def _signed_rank(patient_means: np.ndarray) -> dict:
    if len(patient_means) < MIN_PATIENTS or (patient_means == 0).all():
        return {"wilcoxon_statistic": None, "wilcoxon_p": None}
    result = wilcoxon(patient_means, alternative="greater")
    return {"wilcoxon_statistic": float(result.statistic), "wilcoxon_p": float(result.pvalue)}


def _window_summary(rows: pd.DataFrame, rng: np.random.Generator) -> dict:
    metrics = ("time_fraction", "drop_logit", "control_drop_logit", "excess_logit", "excess_per_time",
               "drop_prob", "control_drop_prob")
    result = {"n_pairs": 0, "n_patients": 0, **dict.fromkeys(f"mean_{m}" for m in metrics),
              "frac_excess_gt0": None, "ci_low": None, "ci_high": None, "wilcoxon_statistic": None,
              "wilcoxon_p": None, "p_holm": None}
    if rows.empty:
        return result
    eligible = rows.loc[np.isfinite(rows["drop_logit"]) & np.isfinite(rows["control_drop_logit"])]
    if eligible.empty:
        return result
    excess = eligible["drop_logit"] - eligible["control_drop_logit"]
    eligible = eligible.assign(excess_logit=excess, excess_per_time=excess / eligible["time_fraction"])
    patients = eligible.groupby("patient_id", observed=True)[list(metrics)].mean()
    means = patients.mean()
    result.update({f"mean_{m}": float(means[m]) if np.isfinite(means[m]) else None for m in metrics})
    result.update(n_pairs=len(eligible), n_patients=len(patients), frac_excess_gt0=float((excess > 0).mean()))
    patient_excess = patients["excess_logit"].to_numpy()
    result.update(_signed_rank(patient_excess))
    if len(patients) >= MIN_PATIENTS:
        draws = [rng.choice(patient_excess, size=len(patients), replace=True).mean() for _ in range(N_BOOT)]
        low, high = np.percentile(draws, [2.5, 97.5])
        result.update(ci_low=float(low), ci_high=float(high))
    return result


def _rank_summary(rows: pd.DataFrame) -> dict:
    records = []
    for (patient, _), pair in rows.groupby(["patient_id", "ecg_id"], observed=True):
        rho = rank_rho(pair["ig_share"], pair["drop_logit"])
        if np.isfinite(rho):
            records.append((patient, rho))
    pairs = pd.DataFrame(records, columns=["patient_id", "rho"])
    patients = pairs.groupby("patient_id")["rho"].mean().to_numpy(dtype=float)
    return {"n_pairs": len(pairs), "n_patients": len(patients),
            "median_rho": float(pairs["rho"].median()) if records else None,
            "mean_rho": float(patients.mean()) if records else None,
            "frac_rho_gt0": float((pairs["rho"] > 0).mean()) if records else None,
            **_signed_rank(patients)}


def summarize_window_occlusion(rows: pd.DataFrame, *, seed: int) -> dict:
    """Summarize eligible pairs by class, adjusting the single family of window-excess tests."""
    if rows.empty:
        rows = pd.DataFrame(columns=PAIR_ROW_COLUMNS)
    summary, tested = {}, []
    for class_i, cls in enumerate(SUPERCLASSES):
        group = rows.loc[rows["class"] == cls]
        window_rows = group.loc[group["kind"] == "window"]
        windows = {}
        scores = {fill: {} for fill in FILLS}
        for window_i, window in enumerate(WINDOWS):
            target = window_rows.loc[window_rows["target"] == window]
            windows[window] = {}
            for fill_i, fill in enumerate(FILLS):
                rng = np.random.default_rng([seed, class_i, window_i, fill_i])
                cell = _window_summary(target.loc[target["fill"] == fill], rng)
                windows[window][fill] = cell
                if cell["wilcoxon_p"] is not None:
                    tested.append(cell)
                score = cell["mean_excess_per_time"]
                if score is not None:
                    scores[fill][window] = score
        top = {fill: max(values, key=values.get, default=None) for fill, values in scores.items()}
        ranks = {f: _rank_summary(window_rows.loc[window_rows["fill"] == f]) for f in FILLS}
        summary[cls] = {
            "n_pairs": int(group["ecg_id"].nunique()), "n_patients": int(group["patient_id"].nunique()),
            "windows": windows, "top_window": top,
            "rank_agreement": {"window": ranks, "lead": _rank_summary(group.loc[group["kind"] == "lead"])},
        }
    for cell, adjusted in zip(tested, holm([c["wilcoxon_p"] for c in tested]), strict=True):
        cell["p_holm"] = adjusted
    return summary


def window_figure(groups: dict, caption: str) -> Figure:
    """Plot patient-weighted excess logit drops with their patient bootstrap intervals."""
    figure = Figure(figsize=(16, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(SUPERCLASSES), sharey=True)
    width = 0.8 / len(FILLS)
    handles = [Patch(facecolor=f"C{i}", label=fill) for i, fill in enumerate(FILLS)]
    legend_drawn = False
    for axis, cls in zip(axes, SUPERCLASSES, strict=True):
        group = groups[cls]
        axis.axhline(0, color="0.5", linewidth=1)
        for i, window in enumerate(WINDOWS):
            for j, fill in enumerate(FILLS):
                cell = group["windows"][window][fill]
                mean = cell["mean_excess_logit"]
                if mean is None or not np.isfinite(mean):
                    continue
                centre = i + (j - (len(FILLS) - 1) / 2) * width
                axis.bar(centre, mean, width=width, color=f"C{j}")
                if cell["ci_low"] is not None and cell["ci_high"] is not None:
                    axis.vlines(centre, cell["ci_low"], cell["ci_high"], colors="black", linewidth=1)
        if not axis.patches:
            axis.text(0.5, 0.5, "no data", ha="center", va="center", transform=axis.transAxes)
        elif not legend_drawn:
            axis.legend(handles=handles)
            legend_drawn = True
        axis.set_xticks(range(len(WINDOWS)), labels=WINDOWS, rotation=45, ha="right")
        axis.set_xlim(-0.5, len(WINDOWS) - 0.5)
        axis.set_ylabel("excess logit drop")
        axis.set_title(f"{cls} (n={group['n_patients']} patients)")
    figure.suptitle("true-positive cohort, logit drop when a window is occluded in every beat, "
                    f"minus time-matched control\n{caption}")
    return figure


def _atlas_inputs(paths: RunPaths, split, cfg, variant, checkpoint_hash, seed):
    """Check the stage 10 marker and table before invalidating a previous stage 11 run."""
    marker = paths.atlas(split, "summary")
    if not marker.is_file():
        raise ValueError(f"{marker}: missing; run stage 10 (atlas)")
    pairs_path = paths.atlas(split, "pairs")
    processed = atlas._processed_hashes(cfg.processed_dir, split, variant)
    files = {"index_csv": paths.attribution_index(split), "index_json": attribution_sidecar(paths, split),
             "thresholds": paths.thresholds, "predictions": paths.predictions(split)}
    try:
        summary = read_json(marker)
        fingerprints = summary["fingerprints"]
        for key, path in files.items():
            if fingerprints[key] != sha256_file(path):
                raise ValueError(f"{path} differs from fingerprints.{key}")
        if fingerprints["processed"] != processed:
            raise ValueError("processed file digests differ from fingerprints.processed")
        expected = {"fs": cfg.sampling_rate, "n_samples": cfg.n_samples,
                    "window_ms": {w: list(bounds) for w, bounds in WINDOW_MS.items()}}
        for key, value in expected.items():
            if summary[key] != value:
                raise ValueError(f"{key} differs from the current window configuration")
        for key, value in (("checkpoint_sha256", checkpoint_hash), ("seed", seed)):
            if summary["provenance"][key] != value:
                raise ValueError(f"provenance.{key} differs from the current run")
        hashes = {"summary_sha256": sha256_file(marker), "pairs_sha256": sha256_file(pairs_path)}
        if summary["outputs"]["pairs_sha256"] != hashes["pairs_sha256"]:
            raise ValueError(f"{pairs_path} differs from outputs.pairs_sha256")
        ig_top = {}
        for cls in SUPERCLASSES:
            enrichment = summary["groups"]["true_positive"][cls]["enrichment"]
            means = {w: enrichment[w]["mean"] for w in WINDOWS}
            observed = {w: m for w, m in means.items() if m is not None}
            ig_top[cls] = max(observed, key=observed.get, default=None)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"{marker}: {exc}; rerun stage 10 (atlas)") from exc
    records = split_records(cfg, split).set_index("ecg_id", drop=False)
    try:
        # A subset can contain only numeric-looking string IDs such as "01" and "1".
        pairs = pd.read_csv(pairs_path, dtype={"patient_id": records["patient_id"].dtype})
        missing = set(atlas.PAIR_COLUMNS).difference(pairs.columns)
        if missing:
            raise ValueError(f"missing columns {sorted(missing)}")
        atlas._validate_index(pairs, records.index)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{pairs_path}: {exc}; rerun stage 10 (atlas)") from exc
    return summary["provenance"], hashes, ig_top, pairs, records


@contextmanager
def _full_precision():
    """Turn CUDA TF32 off so logit drops carry float32 precision, then restore the previous flags."""
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


def _score_ecgs(eligible, dataset, records, model, device, cfg, seed, pairs_path):
    rows, max_diff = [], None
    model.eval()
    for count, (ecg_id, pairs) in enumerate(eligible.groupby("ecg_id", sort=True), start=1):
        ecg_id = int(ecg_id)
        x = load_signals(dataset, records.loc[[ecg_id]])[0]
        if x.shape != (len(LEADS), cfg.n_samples):
            raise ValueError(f"ECG {ecg_id}: unexpected signal shape {x.shape}; rerun data preparation")
        peaks = detect_r_peaks(x, cfg.sampling_rate)
        labels = window_labels(peaks, cfg.n_samples, cfg.sampling_rate)
        times = [float((labels == i).mean()) for i in range(len(WINDOWS))]
        stored = pairs[[f"time_{w}" for w in WINDOWS]].to_numpy(dtype=float)
        if not pairs["n_beats"].eq(len(peaks)).all() or not np.allclose(times, stored, atol=1e-12, rtol=0):
            raise ValueError(f"{pairs_path}: ecg_id {ecg_id} beat count or window times differ; "
                             "rerun stage 10 (atlas)")
        batch, specs = perturbation_batch(x, labels, ecg_id=ecg_id, seed=seed)
        chunks = []
        with torch.inference_mode(), _full_precision():
            for start in range(0, len(batch), BATCH_SIZE):
                inputs = torch.from_numpy(batch[start:start + BATCH_SIZE]).to(device)
                chunks.append(model(inputs).double().cpu().numpy())
        logits = np.concatenate(chunks)
        if not np.isfinite(logits).all():
            _, class_index = np.argwhere(~np.isfinite(logits))[0]
            raise ValueError(f"ecg_id {ecg_id}, {SUPERCLASSES[class_index]}: model produced a non-finite "
                             "logit; rerun stages 06-10")
        probabilities = expit(logits[0])
        for pair in pairs.to_dict("records"):
            cls, prob = pair["class"], pair["prob"]
            diff = float(np.round(abs(probabilities[SUPERCLASSES.index(cls)] - prob), 12))
            if not 0 <= prob <= 1 or diff > PROB_TOLERANCE:
                raise ValueError(f"{pairs_path}: ecg_id {ecg_id}, {cls}: stored prob {prob} vs model "
                                 f"{probabilities[SUPERCLASSES.index(cls)]:.6f}; probabilities must be "
                                 f"finite, within [0, 1] and agree within {PROB_TOLERANCE}; "
                                 "rerun stages 06-10")
            max_diff = diff if max_diff is None else max(max_diff, diff)
            rows.extend(pair_rows(specs, logits, ecg_id=ecg_id, patient_id=pair["patient_id"],
                                  cls=cls, ig_shares=pair))
        if count % 200 == 0:
            LOGGER.info("Window occlusion scored %d ECGs", count)
    return pd.DataFrame(rows, columns=PAIR_ROW_COLUMNS), max_diff


def eligible_pairs(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select true positives, then pairs with at least three beats and all finite IG shares."""
    true_positive = pairs.loc[pairs["is_true_positive"].eq(True)]
    shares = [f"share_{target}" for target in (*WINDOWS, *LEADS)]
    finite = np.isfinite(true_positive[shares].to_numpy(dtype=float)).all(axis=1)
    eligible = true_positive.loc[true_positive["n_beats"].ge(3) & finite]
    return true_positive, eligible.assign(prob=pd.to_numeric(eligible["prob"], errors="coerce"))


def window_occlusion_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, explain_cfg: str | Path | ExplainConfig, *,
    split: str | None = None, device: str = "cpu",
) -> dict:
    """Run stage 11 on eligible atlas pairs and publish the completion marker last."""
    paths = open_run(run_dir)
    cfg, xai = resolve_data_config(data_cfg), resolve_explain_config(explain_cfg)
    split = xai.target_split if split is None else split
    if split not in TARGET_SPLITS:
        raise ValueError(f"split: expected one of {TARGET_SPLITS}")
    if not paths.thresholds.is_file():
        raise ValueError(f"{paths.thresholds}: missing; rerun stage 06 (evaluate)")
    device = resolve_device(device)
    checkpoint_hash = sha256_file(paths.best_checkpoint)
    model, checkpoint = load_checkpoint(paths.best_checkpoint, device)
    check_data_identity(checkpoint, cfg)
    variant = checkpoint["signal_variant"]
    provenance, hashes, ig_top, pairs, records = _atlas_inputs(
        paths, split, cfg, variant, checkpoint_hash, xai.seed)
    dataset = PTBXLDataset(cfg.processed_dir, split, variant=variant, return_ids=True)
    marker = paths.faithfulness(split, "window_summary")
    png = paths.faithfulness(split, "window")
    marker.unlink(missing_ok=True)
    png.unlink(missing_ok=True)
    true_positive, eligible = eligible_pairs(pairs)
    rows, max_diff = _score_ecgs(eligible, dataset, records, model, device, cfg, xai.seed,
                                 paths.atlas(split, "pairs"))
    groups = summarize_window_occlusion(rows, seed=xai.seed)
    for cls in SUPERCLASSES:
        groups[cls]["ig_top_window"] = ig_top[cls]
    n_ecgs = int(eligible["ecg_id"].nunique())
    summary = {
        "provenance": provenance, "atlas": hashes, "fills": list(FILLS), "n_controls": N_CONTROLS,
        "window_ms": {w: list(bounds) for w, bounds in WINDOW_MS.items()}, "fs": cfg.sampling_rate,
        "n_samples": cfg.n_samples, "device": device, "tf32": False,
        "prob_tolerance": PROB_TOLERANCE, "max_abs_prob_diff": max_diff,
        "coverage": {"n_atlas_true_positive_pairs": len(true_positive), "n_eligible_pairs": len(eligible),
                     "n_excluded_pairs": len(true_positive) - len(eligible), "n_ecgs": n_ecgs,
                     "n_patients": int(eligible["patient_id"].nunique())},
        "groups": groups,
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(paths.faithfulness(split, "window_pairs"), rows)
    figure = window_figure(groups, f"{split}: {len(eligible)} pairs from {n_ecgs} ECGs")
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=100)
    atomic_write_bytes(png, stream.getvalue())
    atomic_write_json(marker, summary)
    return summary
