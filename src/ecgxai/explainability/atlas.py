"""Stage 10 attribution shares, beat profiles and patient-weighted window enrichment."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ecgxai.artifacts import open_run
from ecgxai.config import LEADS, SUPERCLASSES, DataConfig
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation.evaluate import prediction_columns, resolve_data_config
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.evaluation.thresholds import read_thresholds
from ecgxai.explainability.config import TARGET_SPLITS, ExplainConfig, resolve_explain_config
from ecgxai.explainability.explain import (
    attribution_sidecar,
    load_signals,
    read_attribution_index,
    split_records,
)
from ecgxai.explainability.occlusion import MIN_PATIENTS
from ecgxai.explainability.phases import WINDOW_MS, WINDOWS, detect_r_peaks, rr_quality, window_labels
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, atomic_write_json, read_json, sha256_file


def pair_shares(attribution: np.ndarray, labels: np.ndarray) -> dict | None:
    """Partition the positive class-logit IG of one ECG by lead and R-relative window."""
    positive = np.clip(np.asarray(attribution, dtype=np.float64), 0, None)
    labels = np.asarray(labels)
    if positive.ndim != 2 or positive.shape[0] != len(LEADS):
        raise ValueError(f"attribution: expected ({len(LEADS)}, samples), got {positive.shape}")
    if labels.shape != (positive.shape[1],):
        raise ValueError(f"labels: expected one window index per sample, got {labels.shape}")
    total = positive.sum()
    if total == 0:
        return None
    cell = np.empty((len(LEADS), len(WINDOWS)))
    result = {"cell": cell}
    for index, window in enumerate(WINDOWS):
        mask = labels == index
        cell[:, index] = positive[:, mask].sum(axis=1) / total
        result[f"share_{window}"] = float(cell[:, index].sum())
        result[f"time_{window}"] = float(mask.mean())
    for lead, share in zip(LEADS, cell.sum(axis=1), strict=True):
        result[f"share_{lead}"] = float(share)
    return result


def beat_profile(attribution: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray | None:
    """Normalize mean positive IG within complete beat windows, which may overlap for adjacent beats."""
    positive = np.clip(np.asarray(attribution, dtype=np.float64), 0, None).sum(axis=0)
    start, stop = round(-0.3 * fs), round(0.5 * fs)
    profile = np.zeros(stop - start)
    for peak in peaks:
        if peak + start >= 0 and peak + stop <= positive.size:
            profile += positive[peak + start:peak + stop]
    # Dividing by the number of kept beats cancels when normalizing the mean profile to unit mass.
    mass = profile.sum()
    return profile / mass if mass > 0 else None


def patient_ratio(share_means: np.ndarray, time_means: np.ndarray, indices: np.ndarray) -> float | None:
    """Divide summed patient shares by summed patient times, counting repeated draws."""
    denominator = np.asarray(time_means)[indices].sum()
    if denominator == 0:
        return None
    return float(np.asarray(share_means)[indices].sum() / denominator)


def enrichment(
    shares: np.ndarray, times: np.ndarray, patients: np.ndarray, *, rng: np.random.Generator,
    n_boot: int = 1000, min_patients: int = MIN_PATIENTS,
) -> dict:
    """Estimate enrichment from per-patient means and bootstrap whole patients with replacement."""
    shares, times, patients = np.asarray(shares), np.asarray(times), np.asarray(patients)
    if shares.ndim != 1 or shares.shape != times.shape or shares.shape != patients.shape:
        raise ValueError("shares, times, patients: expected one value per pair in each vector")
    ids, group, counts = np.unique(patients, return_inverse=True, return_counts=True)
    n_patients = len(ids)
    result = {"mean": None, "ci_low": None, "ci_high": None, "n_pairs": len(shares),
              "n_patients": n_patients}
    if n_patients == 0:
        return result
    share_means = np.bincount(group, weights=shares) / counts
    time_means = np.bincount(group, weights=times) / counts
    result["mean"] = patient_ratio(share_means, time_means, np.arange(n_patients))
    if n_patients >= min_patients:
        draws = []
        for _ in range(n_boot):
            indices = rng.integers(n_patients, size=n_patients)
            ratio = patient_ratio(share_means, time_means, indices)
            if ratio is not None and np.isfinite(ratio):
                draws.append(ratio)
        if draws:
            low, high = np.percentile(draws, [2.5, 97.5])
            result.update(ci_low=float(low), ci_high=float(high))
    return result


COHORTS = ("predicted", "true_positive")
INPUT_COLUMNS = ("ecg_id", "patient_id", "class", "prob", "is_true_positive")
LEAD_COLUMNS = tuple(f"share_{lead}" for lead in LEADS)
PAIR_COLUMNS = (*INPUT_COLUMNS, "n_beats", "mean_hr_bpm", "rr_cv", *LEAD_COLUMNS,
                *(f"share_{w}" for w in WINDOWS), *(f"time_{w}" for w in WINDOWS))
CELL_COLUMNS = ("cohort", "class", "lead", "window", "mean_share", "n_pairs", "n_patients")
PROFILE_COLUMNS = ("cohort", "class", "offset_ms", "mean_share", "n_pairs", "n_patients")


@dataclass(frozen=True)
class AtlasTables:
    """Pair measurements, dense cohort estimates and their eligibility counts."""

    pairs: pd.DataFrame
    cells: pd.DataFrame
    beat_profile: pd.DataFrame
    groups: dict
    detection: dict


def _validate_index(pairs: pd.DataFrame, ecg_ids: pd.Index) -> None:
    if ecg_ids.empty:
        raise ValueError("ecg_ids: expected at least one indexed ECG")
    if ecg_ids.has_duplicates:
        raise ValueError("ecg_ids: duplicate ECG")
    missing = set(INPUT_COLUMNS).difference(pairs.columns)
    if missing:
        raise ValueError(f"pairs: missing columns {sorted(missing)}")
    if not pairs["ecg_id"].isin(ecg_ids).all():
        raise ValueError("pairs: ecg_id outside the index")
    if pairs.duplicated(["ecg_id", "class"]).any():
        raise ValueError("pairs: duplicate (ecg_id, class)")
    if not pairs["class"].isin(SUPERCLASSES).all():
        raise ValueError(f"pairs: class must be in {SUPERCLASSES}")
    if pairs["patient_id"].isna().any():
        raise ValueError("pairs: missing patient_id")
    patient_type = pd.api.types.infer_dtype(pairs["patient_id"], skipna=False)
    if patient_type not in {"integer", "floating", "mixed-integer-float", "string", "empty"}:
        raise ValueError("pairs: patient_id must be all numbers or all strings")
    # Below 2**53 every integer is exact in float64, so the float patient key never merges two IDs.
    if patient_type != "string" and pairs["patient_id"].astype(np.float64).abs().ge(2**53).any():
        raise ValueError("pairs: numeric patient_id must be smaller than 2**53 in magnitude")
    if pairs.groupby("ecg_id", observed=True)["patient_id"].nunique().gt(1).any():
        raise ValueError("pairs: multiple patient_id values for one ecg_id")


def _lead_array(values, name: str, shape: tuple | None = None) -> np.ndarray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: expected a real-valued numeric array") from exc
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name}: expected a real-valued numeric array, got {array.dtype}")
    array = array.astype(np.float64, copy=False)
    if array.ndim != 2 or array.shape[0] != len(LEADS) or (shape is not None and array.shape != shape):
        expected = shape if shape is not None else (len(LEADS), "samples")
        raise ValueError(f"{name}: expected shape {expected}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: expected finite values")
    return array


def _measure_pairs(pairs, ecg_ids, load_x, load_attribution, fs):
    key = pairs["patient_id"]
    if not pd.api.types.is_string_dtype(key):
        key = key.astype(np.float64)
    patient_codes = pd.factorize(key, sort=True)[0]
    indexed_pairs = pairs.loc[:, INPUT_COLUMNS].assign(patient_code=patient_codes)
    by_ecg = {ecg_id: frame.to_dict("records") for ecg_id, frame in
              indexed_pairs.groupby("ecg_id", sort=False, observed=True)}
    rows, heart_rates = [], []
    ge3 = 0
    for ecg_id in ecg_ids:
        x = _lead_array(load_x(ecg_id), f"signal for ECG {ecg_id}")
        peaks = detect_r_peaks(x, fs)
        labels = window_labels(peaks, x.shape[1], fs)
        rr = rr_quality(peaks, fs)
        ge3 += rr["n_beats"] >= 3
        if rr["mean_hr_bpm"] is not None:
            heart_rates.append(rr["mean_hr_bpm"])
        for pair in by_ecg.get(ecg_id, ()):
            cls = pair["class"]
            a = _lead_array(load_attribution(ecg_id, cls), f"attribution for ECG {ecg_id}, {cls}", x.shape)
            shares = pair_shares(a, labels)
            rows.append({**pair, **rr, **(shares or {}), "profile": beat_profile(a, peaks, fs)})

    measurements = pd.DataFrame(rows, columns=[*PAIR_COLUMNS, "patient_code", "cell", "profile"])
    metric_dtypes = dict.fromkeys(("prob", *PAIR_COLUMNS[len(INPUT_COLUMNS):]), float)
    measurements = measurements.astype({**metric_dtypes, "is_true_positive": bool, "patient_code": int})
    order = {cls: i for i, cls in enumerate(SUPERCLASSES)}
    measurements = measurements.sort_values(
        ["ecg_id", "class"], key=lambda col: col.map(order) if col.name == "class" else col,
        ignore_index=True)
    detection = {"n_indexed_ecgs": len(ecg_ids), "share_ge3_beats": ge3 / len(ecg_ids),
                 "median_hr_bpm": float(np.median(heart_rates)) if heart_rates else None}
    return measurements, detection


def _patient_mean(vectors, patients: pd.Series, shape: tuple) -> np.ndarray:
    """Average each coordinate within patient, then give each patient equal weight."""
    if patients.empty:
        return np.full(shape, np.nan)
    matrix = np.stack(vectors).reshape(len(patients), -1)
    means = pd.DataFrame(matrix).groupby(patients.to_numpy(), sort=False).mean()
    return means.mean().to_numpy().reshape(shape)


def _counts(rows: pd.DataFrame) -> dict:
    return {"n_pairs": len(rows), "n_patients": int(rows["patient_code"].nunique())}


def _summarize_group(rows, n_offsets, seed, cohort_i, class_i):
    lead = rows.loc[rows["cell"].notna()]
    window = lead.loc[lead["n_beats"] >= 3]
    profile = rows.loc[rows["profile"].notna()]
    lead_mean = _patient_mean(lead.loc[:, LEAD_COLUMNS].to_numpy(), lead["patient_code"], (len(LEADS),))
    shares = dict.fromkeys(LEADS)
    top3 = []
    if not lead.empty:
        shares = dict(zip(LEADS, map(float, lead_mean), strict=True))
        top3 = sorted(LEADS, key=shares.__getitem__, reverse=True)[:3]
    summary = {
        **_counts(rows), "n_zero_mass": len(rows) - len(lead),
        "n_few_beats": int((rows["n_beats"] < 3).sum()),
        "n_no_profile": len(rows) - len(profile),
        "lead": {**_counts(lead), "share": shares, "top3": top3},
        "window": _counts(window), "profile": _counts(profile),
        "enrichment": {
            w: enrichment(window[f"share_{w}"], window[f"time_{w}"], window["patient_code"],
                          rng=np.random.default_rng([seed, cohort_i, class_i, window_i]))
            for window_i, w in enumerate(WINDOWS)
        },
    }
    cell_mean = _patient_mean(window["cell"], window["patient_code"], (len(LEADS), len(WINDOWS)))
    profile_mean = _patient_mean(profile["profile"], profile["patient_code"], (n_offsets,))
    return summary, cell_mean, profile_mean


def atlas_tables(pairs, ecg_ids, load_x, load_attribution, *, fs, seed) -> AtlasTables:
    """Measure each indexed ECG once and aggregate eligible pairs within each cohort and class."""
    ecg_ids = pd.Index(ecg_ids)
    _validate_index(pairs, ecg_ids)
    measurements, detection = _measure_pairs(pairs, ecg_ids, load_x, load_attribution, fs)
    offsets_ms = np.arange(round(-0.3 * fs), round(0.5 * fs)) * 1000 / fs
    groups, cells, profiles = {}, [], []
    for cohort_i, cohort in enumerate(COHORTS):
        cohort_rows = measurements
        if cohort == "true_positive":
            cohort_rows = measurements.loc[measurements["is_true_positive"].astype(bool)]
        groups[cohort] = {}
        for class_i, cls in enumerate(SUPERCLASSES):
            rows = cohort_rows.loc[cohort_rows["class"] == cls]
            summary, cell_mean, profile_mean = _summarize_group(
                rows, len(offsets_ms), seed, cohort_i, class_i)
            groups[cohort][cls] = summary
            window = summary["window"]
            for lead, lead_cells in zip(LEADS, cell_mean, strict=True):
                cells.extend((cohort, cls, lead, w, share, window["n_pairs"], window["n_patients"])
                             for w, share in zip(WINDOWS, lead_cells, strict=True))
            profile = summary["profile"]
            profiles.extend((cohort, cls, ms, share, profile["n_pairs"], profile["n_patients"])
                            for ms, share in zip(offsets_ms, profile_mean, strict=True))

    return AtlasTables(measurements.loc[:, PAIR_COLUMNS], pd.DataFrame(cells, columns=CELL_COLUMNS),
                       pd.DataFrame(profiles, columns=PROFILE_COLUMNS), groups, detection)


def _true_positive_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the cohort's full grid so unavailable estimates appear as gaps."""
    rows = frame.loc[frame["cohort"] == "true_positive"]
    shares = rows["mean_share"].astype(float)
    return rows.assign(mean_share=shares.where(np.isfinite(shares) & rows["n_patients"].ge(1)))


def atlas_figure(cells: pd.DataFrame, caption: str) -> Figure:
    """Plot patient-weighted lead and window shares on a common color scale."""
    rows = _true_positive_shares(cells)
    vmax = rows["mean_share"].max()
    figure = Figure(figsize=(15, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(SUPERCLASSES))
    image = None
    for axis, cls in zip(axes, SUPERCLASSES, strict=True):
        panel = rows.loc[rows["class"] == cls]
        grid = panel.pivot(index="lead", columns="window", values="mean_share")
        shares = np.ma.masked_invalid(grid.reindex(index=LEADS, columns=WINDOWS).to_numpy())
        if shares.count():
            image = axis.imshow(shares, vmin=0, vmax=vmax, cmap="viridis", aspect="auto",
                                interpolation="nearest")
        else:
            axis.text(0.5, 0.5, "no data", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(cls)
        axis.set_xticks(range(len(WINDOWS)), labels=WINDOWS, rotation=45, ha="right")
        axis.set_yticks(range(len(LEADS)), labels=LEADS)
        axis.set_xlim(-0.5, len(WINDOWS) - 0.5)
        axis.set_ylim(len(LEADS) - 0.5, -0.5)
    if image is not None:
        # A single swatch keeps the colorbar from expanding an observed range of [0, 0].
        scale = {"values": [0], "boundaries": [-0.5, 0.5], "ticks": [0]} if vmax == 0 else {}
        figure.colorbar(image, ax=list(axes), label="mean positive IG share", **scale)
    figure.suptitle(f"true-positive cohort, positive IG share (pairs with >= 3 beats)\n{caption}")
    return figure


def beat_figure(profile: pd.DataFrame, caption: str) -> Figure:
    """Plot each available true-positive class profile against its offset from the R peak."""
    rows = _true_positive_shares(profile)
    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.axvline(0, color="0.5", linestyle="--", linewidth=1)
    missing = []
    for cls in SUPERCLASSES:
        panel = rows.loc[rows["class"] == cls].sort_values("offset_ms")
        if panel["mean_share"].notna().any():
            axis.plot(panel["offset_ms"], panel["mean_share"], marker=".", markersize=3,
                      label=f"{cls} (n={int(panel['n_patients'].max())} patients)")
        else:
            missing.append(cls)
    if missing:
        axis.set_title(f"no data: {', '.join(missing)}")
    if len(missing) == len(SUPERCLASSES):
        axis.text(0.5, 0.5, "no data", ha="center", va="center", transform=axis.transAxes)
    else:
        axis.legend()
    axis.set_xlabel("offset from R peak (ms)")
    axis.set_ylabel("mean positive IG share")
    figure.suptitle(f"true-positive cohort, beat-averaged positive IG\n{caption}")
    return figure


def _processed_hashes(root: Path, split: str, variant: str) -> dict[str, str]:
    """Fingerprint the selected waveform, normalization and metadata against the preparation manifest."""
    manifest_error = "manifest.json: cannot read; rerun data preparation"
    try:
        manifest = read_json(root / "manifest.json")
    except (OSError, ValueError) as exc:
        raise ValueError(manifest_error) from exc
    if not isinstance(manifest, dict):
        raise ValueError(manifest_error)
    names = split_artifact_names(split)
    hashes = {}
    for name in (names[variant], f"norm_stats_{variant}.json", names["meta"]):
        try:
            expected = manifest["files"][name]["sha256"]
            digest = sha256_file(root / name)
        except (KeyError, TypeError, OSError) as exc:
            raise ValueError(f"{name}: cannot verify against manifest.json; rerun data preparation") from exc
        if digest != expected:
            raise ValueError(f"{name}: SHA256 differs from manifest.json; rerun data preparation")
        hashes[name] = digest
    return hashes


def _indexed_predictions(path: Path, ecg_ids: list[int]) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"{path}: predictions missing; rerun stage 06 (evaluate)")
    frame = pd.read_csv(path)
    missing = set(prediction_columns()).difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}; rerun stage 06 (evaluate)")
    if frame["ecg_id"].isna().any() or frame["ecg_id"].duplicated().any():
        raise ValueError(f"{path}: missing or duplicate ecg_id; rerun stage 06 (evaluate)")
    frame = frame.set_index("ecg_id")
    absent = pd.Index(ecg_ids).difference(frame.index)
    if len(absent):
        raise ValueError(f"{path}: no prediction for indexed ecg_id {absent[0]}; rerun stage 06 (evaluate)")
    return frame.reindex(pd.Index(ecg_ids, name="ecg_id"))


def _predicted_pairs(index, predictions, labels, patients, thresholds, split):
    """Compare the two published probabilities before selecting on the stage 07 probability."""
    indexed = index.pivot(index="ecg_id", columns="class", values="prob").loc[predictions.index]
    frames = []
    max_diff = 0.0
    for cls in SUPERCLASSES:
        prob = pd.to_numeric(indexed[cls], errors="coerce")
        predicted_prob = pd.to_numeric(predictions[f"prob_{cls}"], errors="coerce")
        diff = (prob - predicted_prob).abs()
        # Inclusive 1e-4 limit compared at 12 decimals: removes float roundoff (0.1000 - 0.0999) only.
        valid = prob.between(0, 1) & predicted_prob.between(0, 1) & diff.round(12).le(1e-4)
        if not valid.all():
            ecg_id = valid.index[~valid][0]
            raise ValueError(f"index.csv / predictions/{split}.csv: ecg_id {ecg_id}, {cls}: probabilities "
                             "must be finite, within [0, 1] and agree within 1e-4; rerun stages 06 and 07")
        max_diff = max(max_diff, float(diff.round(12).max()))
        truth = pd.to_numeric(predictions[f"true_{cls}"], errors="coerce")
        meta_truth = pd.to_numeric(labels[cls], errors="coerce")
        if not (truth.isin((0, 1)) & truth.eq(meta_truth)).all():
            raise ValueError(f"predictions/{split}.csv true_{cls}: expected binary labels matching "
                             f"{split}_meta.csv; rerun stage 06 (evaluate)")
        decisions = pd.to_numeric(predictions[f"pred_{cls}"], errors="coerce")
        if not decisions.eq((predicted_prob >= thresholds[cls]).astype(int)).all():
            raise ValueError(f"predictions/{split}.csv pred_{cls}: differs from thresholds.json; "
                             "rerun stage 06 (evaluate)")
        frame = pd.DataFrame({"patient_id": patients, "class": cls, "prob": prob,
                              "is_true_positive": truth.eq(1).astype(bool)})
        frames.append(frame.loc[prob >= thresholds[cls]])
    # Frames are in SUPERCLASSES order. A stable ECG sort preserves that order for the digest.
    pairs = pd.concat(frames).sort_index(kind="stable").reset_index()
    return pairs, max_diff


def atlas_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, explain_cfg: str | Path | ExplainConfig, *,
    split: str | None = None,
) -> dict:
    """Validate inputs and publish three tables and two figures, with the summary last."""
    paths = open_run(run_dir)
    cfg = resolve_data_config(data_cfg)
    xai = resolve_explain_config(explain_cfg)
    split = xai.target_split if split is None else split
    if split not in TARGET_SPLITS:
        raise ValueError(f"split: expected one of {TARGET_SPLITS}")
    if not paths.thresholds.is_file():
        raise ValueError(f"{paths.thresholds}: missing; rerun stage 06 (evaluate)")
    checkpoint_hash = sha256_file(paths.best_checkpoint)
    thresholds = read_thresholds(paths.thresholds, checkpoint_sha256=checkpoint_hash)
    _, checkpoint = load_checkpoint(paths.best_checkpoint, "cpu")
    index, identity = read_attribution_index(paths, split, checkpoint, checkpoint_hash)
    if index.empty:
        raise ValueError(f"{paths.attribution_index(split)}: no ECG IDs; rerun stage 07 (explain)")
    if identity["seed"] != xai.seed:
        raise ValueError(f"index.json seed {identity['seed']} differs from xai.seed {xai.seed}; "
                         "use the stage 07 config or rerun stage 07 (explain)")
    variant = checkpoint["signal_variant"]
    processed = _processed_hashes(cfg.processed_dir, split, variant)
    check_data_identity(checkpoint, cfg)
    meta_name = split_artifact_names(split)["meta"]
    records = split_records(cfg, split).set_index("ecg_id", drop=False)
    absent = pd.Index(identity["ecg_ids"]).difference(records.index)
    if len(absent):
        raise ValueError(f"index.csv: ecg_id {absent[0]} is outside {meta_name}; rerun stage 07 (explain)")
    ecg_ids = sorted(int(i) for i in identity["ecg_ids"])
    patients = records.loc[ecg_ids, "patient_id"]
    if patients.isna().any():
        raise ValueError(f"{meta_name}: indexed ECG has missing patient_id; rerun data preparation")
    labels = pd.read_csv(cfg.processed_dir / meta_name, usecols=["ecg_id", *SUPERCLASSES]).set_index("ecg_id")
    predictions = _indexed_predictions(paths.predictions(split), ecg_ids)
    pairs, max_diff = _predicted_pairs(index, predictions, labels.loc[ecg_ids], patients, thresholds, split)
    _validate_index(pairs, pd.Index(ecg_ids))
    fingerprints = {"index_csv": sha256_file(paths.attribution_index(split)),
                    "index_json": sha256_file(attribution_sidecar(paths, split)),
                    "thresholds": sha256_file(paths.thresholds),
                    "predictions": sha256_file(paths.predictions(split)), "processed": processed}
    dataset = PTBXLDataset(cfg.processed_dir, split, variant=variant, return_ids=True)
    digest = hashlib.sha256()

    def load_x(ecg_id):
        x = load_signals(dataset, records.loc[[ecg_id]])[0]
        if x.shape != (len(LEADS), cfg.n_samples):
            raise ValueError(f"ECG {ecg_id}: expected signal shape {(len(LEADS), cfg.n_samples)}, "
                             f"got {x.shape}; rerun data preparation")
        return x

    def load_attribution(ecg_id, cls):
        path = paths.attribution(split, ecg_id, cls)
        try:
            content = path.read_bytes()
            digest.update(content)
            return np.load(BytesIO(content), allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(f"{path.name}: unreadable attribution; rerun stage 07 (explain)") from exc

    marker = paths.atlas(split, "summary")
    marker.unlink(missing_ok=True)
    paths.faithfulness(split, "window_summary").unlink(missing_ok=True)
    paths.faithfulness(split, "sanity_summary").unlink(missing_ok=True)
    for kind in ("atlas", "beat"):
        paths.atlas(split, kind).unlink(missing_ok=True)
    tables = atlas_tables(pairs, ecg_ids, load_x, load_attribution, fs=cfg.sampling_rate, seed=xai.seed)
    provenance_keys = ("checkpoint_sha256", "data_config_hash", "signal_variant", "baseline", "n_steps",
                       "seed")
    summary = {
        "provenance": {key: identity[key] for key in provenance_keys},
        "fs": cfg.sampling_rate, "n_samples": cfg.n_samples,
        "window_ms": {name: list(bounds) for name, bounds in WINDOW_MS.items()},
        "fingerprints": {**fingerprints, "attributions": digest.hexdigest()},
        "max_abs_prob_diff": max_diff,
        "coverage": {"n_split_ecgs": len(records), "n_indexed_ecgs": len(ecg_ids),
                     "full_coverage": set(ecg_ids) == set(records.index)},
        "detection": tables.detection, "groups": tables.groups,
    }
    for kind in ("pairs", "cells", "beat_profile"):
        atomic_write_csv(paths.atlas(split, kind), getattr(tables, kind))
    summary["outputs"] = {"pairs_sha256": sha256_file(paths.atlas(split, "pairs"))}
    coverage = summary["coverage"]
    caption = f"{split}: {coverage['n_indexed_ecgs']} of {coverage['n_split_ecgs']} ECGs indexed"
    if not coverage["full_coverage"]:
        caption += " (partial coverage)"
    for kind, plot, frame in (("atlas", atlas_figure, tables.cells),
                              ("beat", beat_figure, tables.beat_profile)):
        figure = plot(frame, caption)
        stream = BytesIO()
        figure.savefig(stream, format="png", dpi=100)
        atomic_write_bytes(paths.atlas(split, kind), stream.getvalue())
    atomic_write_json(marker, summary)
    return summary
