"""Stage 13 synthetic noise stress test and descriptive PTB-XL quality-flag comparison."""

import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from sys import float_info
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score

from ecgxai.artifacts import open_run
from ecgxai.config import LEADS, SUPERCLASSES
from ecgxai.data.noise import ADDITIVE_KINDS, add_noise, noise_rng
from ecgxai.data.normalize import apply_stats
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation.evaluate import resolve_data_config
from ecgxai.evaluation.metrics import compute_multilabel_metrics
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.evaluation.thresholds import read_thresholds
from ecgxai.explainability import atlas
from ecgxai.explainability.config import resolve_explain_config
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.phases import detect_r_peaks, window_labels
from ecgxai.explainability.sanity import reference_row
from ecgxai.explainability.window_occlusion import PROB_TOLERANCE, _full_precision
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, atomic_write_json, read_json, sha256_file
from ecgxai.training.config import resolve_device, validate_seed

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "robustness.yaml"
FLAGS = ("has_baseline_drift", "has_static_noise", "has_burst_noise", "has_electrodes_problems")
ATTR_METRICS = ("rho_abs", "rho_signed", "rho_cell", "delta_share_QRS", "delta_share_ST",
                "burst_clean_enrichment", "burst_noisy_enrichment", "ig_delta", "clean_ig_delta")
PAIR_COLUMNS = ("condition", "kind", "level", "ecg_id", "patient_id", "class", "n_beats", "duty",
                "constant_map", *ATTR_METRICS)


def load_config(path):
    """Read the complete test-only design, preserving the requested order of conditions."""
    try:
        node = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"robustness: invalid YAML in {path}: {exc}") from exc
    if not isinstance(node, dict) or set(node) != {"robustness"}:
        raise ValueError(f"robustness: expected a single configuration block, got {node!r}")
    cfg = node["robustness"]
    counts = ("batch_size", "attribution_pairs_per_class", "n_bootstrap")
    keys = {"seed", "split", "snr_db", "additive_kinds", "dropout_leads", *counts}
    if not isinstance(cfg, dict) or set(cfg) != keys:
        invalid = keys ^ set(cfg) if isinstance(cfg, dict) else keys
        raise ValueError(f"robustness: unknown or missing keys {invalid}")
    if cfg["split"] != "test":
        raise ValueError("split: expected test")
    validate_seed(cfg["seed"], "seed")
    for k in counts:
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k}: expected a positive integer")
    checks = {"snr_db": lambda v: type(v) in (float, int) and -float_info.max <= v <= float_info.max,
              "additive_kinds": lambda v: v in ADDITIVE_KINDS,
              "dropout_leads": lambda v: type(v) is int and 1 <= v <= 11}
    for k, valid in checks.items():
        values = cfg[k]
        if (not isinstance(values, list) or not values or not all(valid(v) for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{k}: expected a non-empty list of distinct valid values")
    return cfg


def conditions(cfg):
    return [("clean", None), *((k, s) for k in cfg["additive_kinds"] for s in cfg["snr_db"]),
            *(("lead_dropout", k) for k in cfg["dropout_leads"])]


def stability(clean, noisy, thresholds):
    """Return cell-level flips and probability distances from the recomputed clean arm."""
    return (clean >= thresholds) != (noisy >= thresholds), np.abs(noisy - clean)


def quality_masks(meta):
    flags = {}
    for col in FLAGS:
        if col not in meta or not meta[col].astype(str).isin(("True", "False")).all():
            raise ValueError(f"{col}: expected True or False for each test ECG")
        flags[col] = meta[col].astype(str).eq("True").to_numpy()
    any_flag = np.logical_or.reduce(list(flags.values()))
    return {"none": ~any_flag, "any": any_flag, **flags}


def _metric_dict(columns):
    """Name per-class metrics and their arithmetic means in stage 06 class order."""
    result = {}
    for key, values in columns.items():
        macro = key if key in ("flip_rate", "mean_abs_delta_p", "hamming_loss") else f"macro_{key}"
        result[macro] = float(np.mean(values))
        result.update({f"{key}_{cls}": v for cls, v in zip(SUPERCLASSES, values, strict=True)})
    return result


def _point_metrics(y, clean, prob, thresholds):
    out = compute_multilabel_metrics(y, prob, list(SUPERCLASSES), thresholds)
    flips, changes = stability(clean, prob, thresholds)
    extra = {"flip_rate": flips.mean(axis=0), "mean_abs_delta_p": changes.mean(axis=0),
             "hamming_loss": ((prob >= thresholds) != y).mean(axis=0)}
    for m in ("precision", "recall"):
        extra[m] = [out[f"{m}_{c}"] for c in SUPERCLASSES]
    return {**out, **_metric_dict(extra)}


class _BootstrapArm:
    """Sort scores once. Each draw then counts tied scores with patient multiplicities."""

    def __init__(self, y, prob, clean, thresholds, auc_only):
        self.y = y
        self.pred = prob >= thresholds
        self.flips, self.changes = stability(clean, prob, thresholds)
        self.auc_only = auc_only
        self.orders = []
        for j, column in enumerate(prob.T):
            order = np.argsort(-column, kind="stable")
            starts = np.r_[0, 1 + np.flatnonzero(np.diff(column[order]))]
            self.orders.append((order, starts, y[order, j]))

    def score(self, weights):
        n = weights.sum()
        pos = weights @ self.y
        if (pos == 0).any() or (pos == n).any():
            return None
        auc, ap = [], []
        for order, starts, truth in self.orders:
            w = weights[order]
            tp = np.add.reduceat(w * truth, starts)
            fp = np.add.reduceat(w * (1 - truth), starts)
            cumulative_tp = tp.cumsum()
            auc.append(np.dot(fp, cumulative_tp - .5 * tp) / (tp.sum() * fp.sum()))
            if not self.auc_only:
                count = cumulative_tp + fp.cumsum()
                ap.append(np.dot(tp, cumulative_tp / np.maximum(1, count)) / tp.sum())
        if self.auc_only:
            return {"macro_auroc": float(np.mean(auc))}
        tp = weights @ (self.pred * self.y)
        predicted = weights @ self.pred
        return _metric_dict({
            "auroc": auc, "auprc": ap, "precision": tp / np.maximum(1, predicted),
            "recall": tp / pos, "f1": 2 * tp / (pos + predicted),
            "hamming_loss": (pos + predicted - 2 * tp) / n,
            "flip_rate": weights @ self.flips / n, "mean_abs_delta_p": weights @ self.changes / n,
        })


def paired_bootstrap(y, clean, prob, patients, thresholds, first, second, *, n_draws, seed,
                     auc_only=False):
    """Draw from the union of patients; apply the same count to every record in both arms."""
    population = np.unique(patients[first | second])
    a, b = np.searchsorted(population, patients[first]), np.searchsorted(population, patients[second])
    left = _BootstrapArm(y[first], clean[first], clean[first], thresholds, auc_only)
    right = _BootstrapArm(y[second], prob[second], clean[second], thresholds, auc_only)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        counts = np.bincount(rng.integers(len(population), size=len(population)), minlength=len(population))
        x, z = left.score(counts[a]), right.score(counts[b])
        if x is not None and z is not None:
            draws.append({**z, **{f"delta_{k}": z[k] - x[k] for k in z}})
    result = {"valid_draws": len(draws)}
    if auc_only:
        keys = ["macro_auroc"]
    else:
        keys = _metric_dict(dict.fromkeys(("auroc", "auprc", "f1", "precision", "recall", "hamming_loss",
                                           "flip_rate", "mean_abs_delta_p"), np.zeros(len(SUPERCLASSES))))
    intervals = {}
    if draws and len(draws) * 2 >= n_draws:
        table = pd.DataFrame(draws)
        intervals = dict(zip(table, np.percentile(table, [2.5, 97.5], axis=0).T.tolist(), strict=True))
    for k in [*keys, *(f"delta_{k}" for k in keys)]:
        result[f"{k}_ci"] = intervals.get(k, [None, None])
    return result


def _ci_columns(result):
    out = {"valid_draws": result["valid_draws"]}
    for k, bounds in result.items():
        if k.endswith("_ci"):
            out[f"{k}_low"], out[f"{k}_high"] = bounds
    return out


def _quality_table(y, clean, patients, thresholds, masks, cfg):
    def reason(mask):
        if mask.sum() < 30:
            return "fewer than 30 ECGs"
        if np.any(y[mask].min(axis=0) == y[mask].max(axis=0)):
            return "at least one class lacks both labels"
        return ""

    rows = []
    none = masks["none"]
    none_reason = reason(none)
    reference_auc = None if none_reason else roc_auc_score(y[none], clean[none], average="macro")
    for group, mask in masks.items():
        row = {"group": group, "n_ecgs": int(mask.sum()), "n_patients": len(np.unique(patients[mask])),
               "patients_shared_with_none": len(np.intersect1d(patients[none], patients[mask])),
               **{f"support_{c}": int(y[mask, j].sum()) for j, c in enumerate(SUPERCLASSES)},
               "macro_auroc": None, "delta_macro_auroc": None, "valid_draws": 0,
               "macro_auroc_ci_low": None, "macro_auroc_ci_high": None,
               "delta_macro_auroc_ci_low": None, "delta_macro_auroc_ci_high": None,
               "reason": reason(mask), "comparison": "descriptive vs none (case mix differs)"}
        if not row["reason"]:
            row["macro_auroc"] = roc_auc_score(y[mask], clean[mask], average="macro")
            reference_mask = none if reference_auc is not None else mask
            boot = paired_bootstrap(y, clean, clean, patients, thresholds, reference_mask,
                                    mask, n_draws=cfg["n_bootstrap"], seed=cfg["seed"], auc_only=True)
            row.update(_ci_columns(boot))
            if reference_auc is not None:
                row["delta_macro_auroc"] = row["macro_auroc"] - reference_auc
            else:
                row["reason"] = f"none: {none_reason}"
                row["delta_macro_auroc_ci_low"] = row["delta_macro_auroc_ci_high"] = None
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class _TestFold:
    raw: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    patients: np.ndarray
    masks: dict
    stats: dict
    published: np.ndarray
    provenance: dict


def _read_fold(paths, data, checkpoint_hash, checkpoint):
    root = data.processed_dir
    names = split_artifact_names("test")
    hashes = atlas._processed_hashes(root, "test", "raw")
    manifest = read_json(root / "manifest.json")
    label_name = names["y"]
    hashes[label_name] = sha256_file(root / label_name)
    if manifest["files"].get(label_name, {}).get("sha256") != hashes[label_name]:
        raise ValueError(f"{label_name}: SHA256 differs from manifest.json")
    # Preserve flag spelling; pandas' inferred booleans also accept lowercase CSV tokens.
    meta = pd.read_csv(root / names["meta"], dtype=dict.fromkeys(FLAGS, str))
    masks = quality_masks(meta)
    pred = pd.read_csv(paths.predictions("test"))
    for frame in (meta, pred):
        ids = frame["ecg_id"]
        if not (pd.api.types.is_integer_dtype(ids) and ids.is_unique and ids.gt(0).all()):
            raise ValueError("ecg_id: expected unique positive integers in metadata and predictions")
    if meta.empty or set(meta.ecg_id) != set(pred.ecg_id):
        raise ValueError("ecg_id: metadata and predictions must cover exactly the test fold")
    if meta.patient_id.isna().any() or not np.array_equal(meta.row_index, np.arange(len(meta))):
        raise ValueError("test_meta.csv: missing patient_id or row_index differs from array order")
    pred = pred.set_index("ecg_id").loc[meta.ecg_id]
    y = np.load(root / label_name, allow_pickle=False)
    if (not np.isin(y, (0, 1)).all() or not np.array_equal(y, meta[list(SUPERCLASSES)])
            or not np.array_equal(y, pred[[f"true_{c}" for c in SUPERCLASSES]])):
        raise ValueError("test labels: array, metadata and predictions must have identical binary labels")
    published = pred[[f"prob_{c}" for c in SUPERCLASSES]].to_numpy(dtype=float)
    if not (np.isfinite(published) & (published >= 0) & (published <= 1)).all():
        raise ValueError("test probabilities: expected finite probabilities in [0, 1]")
    raw = np.load(root / names["raw"], mmap_mode="r")
    if raw.shape != (len(meta), len(LEADS), data.n_samples) or raw.dtype != np.float32:
        raise ValueError("test_X_raw.npy: expected one float32 ECG in mV per metadata row")
    stats = read_json(root / "norm_stats_raw.json")
    for key in ("mean", "std"):
        values = np.asarray(stats[key])
        if (values.shape != (len(LEADS),) or not np.isfinite(values).all()
                or (key == "std" and np.any(values <= 0))):
            raise ValueError(f"norm_stats_raw.json: invalid {key}")
    provenance = {"checkpoint_sha256": checkpoint_hash, "signal_variant": "raw",
                  "data_config_hash": checkpoint["data_config_hash"], "processed": hashes,
                  "manifest_sha256": sha256_file(root / "manifest.json"),
                  "predictions_sha256": sha256_file(paths.predictions("test")),
                  "thresholds_sha256": sha256_file(paths.thresholds)}
    return _TestFold(raw, y, meta.ecg_id.to_numpy(), meta.patient_id.to_numpy(), masks,
                     stats, published, provenance)


@dataclass
class _Signals:
    x: np.ndarray
    active: np.ndarray | None
    mean_duty: float | None
    mean_snr_record_db: float | None
    example_mv: np.ndarray | None
    dropped: tuple


def _signals(raw_records, ids, stats, kind, level, seed, fs):
    x = np.empty_like(raw_records, subok=False)
    active = np.empty((len(x), x.shape[-1]), dtype=bool) if kind == "burst" else None
    duties, snrs = [], []
    dropped = ()
    example = None
    for i, (raw, ecg_id) in enumerate(zip(raw_records, ids, strict=True)):
        if kind != "clean":
            noise = add_noise(raw, kind, level, noise_rng(seed, kind, int(ecg_id)), fs)
            raw = noise.x
            duties.append(noise.duty)
            if np.isfinite(noise.snr_record_db):
                snrs.append(noise.snr_record_db)
            if active is not None:
                active[i] = noise.active
            if i == 0:
                dropped = noise.dropped
        elif not np.isfinite(raw).all() or not (raw != raw[:, :1]).any():
            raise ValueError(f"test_X_raw.npy: ECG {ecg_id} needs finite samples and positive signal power")
        if i == 0:
            example = raw.copy()
        x[i] = apply_stats(raw, stats)
        if not np.isfinite(x[i]).all():
            raise ValueError(f"ecg_id {ecg_id}: nonfinite normalized waveform")
    return _Signals(x, active, float(np.mean(duties)) if duties else None,
                    float(np.mean(snrs)) if snrs else None, example, dropped)


@torch.inference_mode()
def _predict(model, x, device, batch_size):
    batches = []
    with _full_precision(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        for start in range(0, len(x), batch_size):
            logits = model(torch.from_numpy(x[start:start + batch_size]).to(device))
            if not torch.isfinite(logits).all():
                raise ValueError("model produced nonfinite logits")
            batches.append(logits.sigmoid().double().cpu().numpy())
    return np.concatenate(batches)


def _select_pairs(fold, clean, thresholds, cfg):
    rng = np.random.default_rng(cfg["seed"])
    selected = {}
    for j, cls in enumerate(SUPERCLASSES):
        tp = np.flatnonzero((fold.y[:, j] == 1) & (clean[:, j] >= thresholds[j]))
        by_patient = {}
        for i in tp:
            by_patient.setdefault(fold.patients[i], []).append(i)
        rows = [rng.choice(indices) for indices in by_patient.values()]
        n = min(len(rows), cfg["attribution_pairs_per_class"])
        selected[cls] = np.sort(rng.choice(rows, size=n, replace=False)).astype(int)
    return selected


def _burst_enrichment(attr, active):
    pos = np.maximum(attr, 0).sum(axis=0, dtype=float)
    return pos[active].sum() / pos.sum() / active.mean() if pos.sum() > 0 else np.nan


@torch.inference_mode(False)
@torch.enable_grad()
def _attribute(model, ids, patients, signals, selected, windows, clean_maps, condition, ig,
               device, batch_size):
    rows = []
    for j, cls in enumerate(SUPERCLASSES):
        indices = selected[cls]
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            with _full_precision(), torch.autocast(device_type=torch.device(device).type, enabled=False):
                maps, deltas = compute_attributions(model, signals.x[chunk], j, ids[chunk], **ig)
            for i, attr, delta in zip(chunk, maps, deltas, strict=True):
                if not np.isfinite(attr).all() or not np.isfinite(delta):
                    raise ValueError(f"ecg_id {ids[i]}, {cls}: nonfinite IG or convergence delta")
                n_beats, labels = windows[i]
                if condition["kind"] == "clean":
                    clean_shares = atlas.pair_shares(attr, labels)
                    clean_maps[i, j] = attr, delta, clean_shares
                base, base_delta, clean_shares = clean_maps[i, j]
                ranks = reference_row(base, attr, labels)
                constant = np.all(attr == attr.flat[0]) or np.all(base == base.flat[0])
                use_windows = (n_beats >= 3 and not constant and clean_shares is not None
                               and np.isfinite(ranks["share_QRS_win"]))
                row = {**condition, "ecg_id": ids[i], "patient_id": patients[i], "class": cls,
                       "n_beats": n_beats, "ig_delta": delta, "clean_ig_delta": base_delta,
                       "constant_map": constant, "rho_abs": ranks["rho_abs"],
                       "rho_signed": ranks["rho_signed"],
                       "rho_cell": ranks["rho_cell"] if use_windows else np.nan}
                for w in ("QRS", "ST"):
                    col = f"share_{w}_win"
                    row[f"delta_share_{w}"] = ranks[col] - clean_shares[col] if use_windows else np.nan
                if signals.active is not None:
                    mask = signals.active[i]
                    row.update(duty=mask.mean(), burst_clean_enrichment=_burst_enrichment(base, mask),
                               burst_noisy_enrichment=_burst_enrichment(attr, mask))
                rows.append(row)
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def _attr_summary(pairs):
    by_class = {}
    for cls in SUPERCLASSES:
        part = pairs.loc[pairs["class"] == cls]
        group = {"n_pairs": len(part), "n_constant_map_pairs": int(part.constant_map.sum()),
                 "n_pairs_with_three_beats": int(part.n_beats.ge(3).sum())}
        for key in ATTR_METRICS:
            values = part[key].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            q = np.percentile(finite, [25, 50, 75]).tolist() if len(finite) else [None] * 3
            group[key] = dict(n_finite=len(finite), q25=q[0], median=q[1], q75=q[2])
        by_class[cls] = group
    return by_class


def _robustness_figure(table, pairs):
    fig = Figure(figsize=(13, 8), layout="constrained")
    FigureCanvasAgg(fig)
    (snr, dropout), (flip, rho) = fig.subplots(2, 2)
    for kind, part in table.loc[table.kind != "clean"].groupby("kind", sort=False):
        part = part.sort_values("level")
        ax = dropout if kind == "lead_dropout" else snr
        label = kind if kind != "burst" else f"burst (mean duty {part.mean_duty.mean():.1%})"
        x = part.level.to_numpy(dtype=float)
        line, = ax.plot(x, part.macro_auroc, marker="o", label=label)
        ax.fill_between(x, part.macro_auroc_ci_low.to_numpy(dtype=float),
                        part.macro_auroc_ci_high.to_numpy(dtype=float), alpha=.18, color=line.get_color())
    for ax in (snr, dropout):
        ax.axhline(table.macro_auroc.iloc[0], linestyle="--", color=".4", label="clean")
        ax.set_ylabel("Macro AUROC (95% patient bootstrap CI)")
        ax.legend(fontsize=8)
    snr.set_xlabel("Additive noise SNR (dB, active samples for burst)")
    snr.invert_xaxis()
    dropout.set_xlabel("Number of dropped leads")
    positions = np.arange(len(table))
    flip.plot(positions, table.flip_rate, marker="o")
    flip.set_ylabel("Fraction of class decisions changed")
    for cls in SUPERCLASSES:
        medians = pairs.loc[pairs["class"] == cls].groupby("condition").rho_abs.median()
        rho.plot(positions, medians.reindex(table.condition).to_numpy(dtype=float), marker=".", label=cls)
    rho.set_ylabel("Median Spearman correlation of |IG|")
    rho.legend(ncol=3, fontsize=8)
    for ax in (flip, rho):
        ax.set_xticks(positions, table.condition, rotation=65, ha="right", fontsize=7)
    fig.suptitle("Test fold synthetic noise stress test")
    return fig


def _examples_figure(ecg_id, fs, examples):
    fig = Figure(figsize=(13, 2.1 * len(examples)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(examples), 2, sharex=True, sharey="col", squeeze=False)
    clean = examples["clean"]
    t = np.arange(clean.shape[-1]) / fs
    for row, (name, signal) in zip(axes, examples.items(), strict=True):
        for ax, lead in zip(row, ("II", "V1"), strict=True):
            i = LEADS.index(lead)
            if name != "clean":
                ax.plot(t, clean[i], color=".65", lw=1, label="clean")
            ax.plot(t, signal[i], lw=.8, label=name)
            ax.set_title(f"{lead} · {name}", fontsize=9)
        row[0].set_ylabel("mV")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(f"ECG {ecg_id} · gray trace shows the original signal")
    return fig


def _write_png(path, figure):
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=110)
    atomic_write_bytes(path, stream.getvalue())


def _score_fold(model, fold, cfg, fs, device):
    """Exercise every requested noise level before invalidating a previous publication."""
    near_snr = min(cfg["snr_db"], key=lambda s: abs(s - 6))
    near_drop = min(cfg["dropout_leads"], key=lambda k: abs(k - 3))
    arms, examples, seconds = [], {}, {}
    for kind, level in conditions(cfg):
        start = perf_counter()
        name = kind if level is None else f"{kind}_{level}"
        signals = _signals(fold.raw, fold.ids, fold.stats, kind, level, cfg["seed"], fs)
        prob = _predict(model, signals.x, device, cfg["batch_size"])
        if kind == "clean":
            diff = float(np.max(np.abs(prob - fold.published)))
            if diff > PROB_TOLERANCE:
                raise ValueError(f"clean probabilities differ from published by {diff:.8g} "
                                 f"(limit {PROB_TOLERANCE})")
            examples["clean"] = signals.example_mv
        elif kind in ADDITIVE_KINDS and level == near_snr:
            examples[f"{kind} {level} dB"] = signals.example_mv
        elif kind == "lead_dropout" and level == near_drop:
            leads = ", ".join(LEADS[i] for i in signals.dropped)
            examples[f"drop {level} ({leads})"] = signals.example_mv
        condition = {"kind": kind, "level": level, "condition": name}
        arms.append((condition, prob, signals.mean_duty, signals.mean_snr_record_db))
        del signals
        seconds[name] = perf_counter() - start
        LOGGER.info("Predicted %s in %.2f s", name, seconds[name])
    return arms, examples, seconds, diff


@torch.inference_mode(False)
def robustness_run(run_dir, data_cfg, explain_cfg, robustness_cfg=DEFAULT_CONFIG, *, device="cpu"):
    """Verify inputs and the clean reference, then publish the six test-fold artifacts."""
    paths = open_run(run_dir)
    cfg = load_config(robustness_cfg)
    data, xai = resolve_data_config(data_cfg), resolve_explain_config(explain_cfg)
    ig = {"baseline": "zeros", "n_steps": xai.n_steps, "internal_batch_size": xai.internal_batch_size,
          "seed": xai.seed}
    device = resolve_device(device)
    digest = sha256_file(paths.best_checkpoint)
    model, checkpoint = load_checkpoint(paths.best_checkpoint, device)
    if checkpoint["signal_variant"] != "raw":
        raise ValueError("signal_variant: stage 13 requires a raw checkpoint")
    check_data_identity(checkpoint, data)
    cutoffs = read_thresholds(paths.thresholds, checkpoint_sha256=digest)
    thresholds = np.array([cutoffs[c] for c in SUPERCLASSES])
    fold = _read_fold(paths, data, digest, checkpoint)
    del checkpoint

    fs = data.sampling_rate
    arms, examples, seconds, diff = _score_fold(model, fold, cfg, fs, device)
    clean = arms[0][1]
    selected = _select_pairs(fold, clean, thresholds, cfg)
    cohort = np.unique(np.concatenate(list(selected.values())))
    ids, patients, raw = fold.ids[cohort], fold.patients[cohort], fold.raw[cohort]
    selected = {cls: np.searchsorted(cohort, rows) for cls, rows in selected.items()}

    marker = paths.robustness("test", "summary")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    all_rows = np.ones(len(clean), dtype=bool)
    clean_metrics = _point_metrics(fold.y, clean, clean, thresholds)
    windows, clean_maps, summaries, valid_draws = {}, {}, {}, {}
    pairs, metrics = [], []
    for condition, prob, duty, snr in arms:
        start = perf_counter()
        kind, name = condition["kind"], condition["condition"]
        signals = _signals(raw, ids, fold.stats, kind, condition["level"], cfg["seed"], fs)
        if kind == "clean":
            for i, x in enumerate(signals.x):
                peaks = detect_r_peaks(x, fs)
                windows[i] = len(peaks), window_labels(peaks, data.n_samples, fs)
        point = _point_metrics(fold.y, clean, prob, thresholds) if kind != "clean" else clean_metrics
        boot = paired_bootstrap(fold.y, clean, prob, fold.patients, thresholds, all_rows, all_rows,
                                n_draws=cfg["n_bootstrap"], seed=cfg["seed"])
        metrics.append({**condition, "n_ecgs": len(clean), "mean_duty": duty,
                        "mean_snr_record_db": snr, **point,
                        **{f"delta_{k}": v - clean_metrics[k] for k, v in point.items()},
                        **_ci_columns(boot)})
        valid_draws[name] = boot["valid_draws"]
        frame = _attribute(model, ids, patients, signals, selected, windows, clean_maps, condition, ig,
                           device, cfg["batch_size"])
        pairs.append(frame)
        summaries[name] = _attr_summary(frame)
        del signals
        seconds[name] += perf_counter() - start
        LOGGER.info("Scored %s in %.2f s", name, seconds[name])

    table = pd.DataFrame(metrics)
    quality = _quality_table(fold.y, clean, fold.patients, thresholds, fold.masks, cfg)
    pair_table = pd.concat(pairs, ignore_index=True)
    summary = {"provenance": fold.provenance, "config": cfg, "thresholds": cutoffs, "ig": ig,
               "device": device, "tf32": False, "fs": fs, "n_samples": data.n_samples,
               "n_ecgs": len(clean), "n_patients": len(np.unique(fold.patients)),
               "n_clean_tp_pairs_selected": sum(map(len, selected.values())),
               "max_abs_prob_diff": diff, "prob_tolerance": PROB_TOLERANCE, "valid_draws": valid_draws,
               "quality_valid_draws": dict(zip(quality.group, quality.valid_draws, strict=True)),
               "attribution": summaries, "per_condition_seconds": seconds}
    for kind, frame in (("conditions", table), ("quality", quality), ("attribution_pairs", pair_table)):
        atomic_write_csv(paths.robustness("test", kind), frame)
    _write_png(paths.robustness("test", "robustness"), _robustness_figure(table, pair_table))
    _write_png(paths.robustness("test", "examples"), _examples_figure(fold.ids[0], fs, examples))
    atomic_write_json(marker, summary)
    return summary
