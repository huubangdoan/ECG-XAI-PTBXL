"""Stage 12 sanity check of stored IG against one parameter cascade and input amplitude."""

# Reproduce the published atlas cohort and trained enrichment before invalidating any outputs.
# The trained recomputation controls for numerical differences across IG devices and precision settings.
import copy
import hashlib
import logging
import sys
from collections.abc import Iterator, Sequence
from io import BytesIO
from itertools import chain
from pathlib import Path
from tokenize import TokenError
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.special import expit
from torch import nn

from ecgxai.artifacts import open_run
from ecgxai.config import LEADS, SUPERCLASSES, DataConfig
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.evaluation.evaluate import resolve_data_config
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.explainability import atlas
from ecgxai.explainability.config import TARGET_SPLITS, ExplainConfig, resolve_explain_config
from ecgxai.explainability.explain import attribution_sidecar, load_signals
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.phases import WINDOW_MS, WINDOWS, detect_r_peaks, window_labels
from ecgxai.explainability.window_occlusion import (
    BATCH_SIZE,
    PROB_TOLERANCE,
    _atlas_inputs,
    _full_precision,
    eligible_pairs,
    rank_rho,
)
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, atomic_write_json, read_json, sha256_file
from ecgxai.training.config import resolve_device

LOGGER = logging.getLogger(__name__)
SHARE_COLUMNS = tuple(f"share_{target}" for target in (*WINDOWS, *LEADS))
TIME_COLUMNS = tuple(f"time_{w}" for w in WINDOWS)
RHO_COLUMNS = ("rho_abs", "rho_signed", "rho_cell")
SANITY_COLUMNS = ("ecg_id", "patient_id", "class", "reference", *RHO_COLUMNS, "ig_delta",
                  *SHARE_COLUMNS, *TIME_COLUMNS)


def cascade_levels(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Return the head, residual stages in reverse order and stem."""
    if not all(isinstance(getattr(model, k, None), nn.Module) for k in ("stem", "stages", "head")):
        raise ValueError("cascade requires a model with stem, stages and head modules")
    stages = [(f"stage{i}", block) for i, block in enumerate(model.stages, 1)]
    return [("head", model.head), *reversed(stages), ("stem", model.stem)]


def references(levels: Sequence[str]) -> tuple[str, ...]:
    """Return the reporting order for the two controls, the cascade and input amplitude."""
    return ("trained", "trained_recomputed", *levels, "amplitude")


def randomized_models(model: nn.Module, seed: int) -> Iterator[tuple[str, int, nn.Module]]:
    """Yield one cumulative CPU copy. Finish using it before advancing because the next level mutates it."""
    cumulative = copy.deepcopy(model).cpu()
    for i, (name, block) in enumerate(cascade_levels(cumulative), 1):
        seed_used = seed * 1000 + i
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed_used)
            for module in block.modules():
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()
        yield name, seed_used, cumulative


def reference_row(trained: np.ndarray, other: np.ndarray, labels: np.ndarray) -> dict:
    """Compare pointwise ranks and positive lead-by-window mass against stored IG."""
    base = atlas.pair_shares(trained, labels)
    shares = base if trained is other else atlas.pair_shares(other, labels)
    return {
        "rho_abs": rank_rho(np.abs(trained, dtype=np.float64).ravel(),
                            np.abs(other, dtype=np.float64).ravel()),
        "rho_signed": rank_rho(trained.ravel(), other.ravel()),
        "rho_cell": rank_rho(base["cell"].ravel(), shares["cell"].ravel())
        if base is not None and shares is not None else np.nan,
        **{k: shares[k] if shares is not None else np.nan for k in SHARE_COLUMNS},
    }


def _rank_summary(values, patients):
    finite = np.isfinite(values.to_numpy(dtype=float))
    observed = values.loc[finite].astype(float)
    means = observed.groupby(patients[finite]).mean()
    q25, median, q75 = np.percentile(observed, [25, 50, 75]).tolist() if len(observed) else (None,) * 3
    return {"n_pairs": len(observed), "n_patients": len(means), "median": median, "q25": q25, "q75": q75,
            "patient_mean": float(means.mean()) if len(means) else None}


def _reference_summary(rows, name, seed, class_i, ref_i):
    key = rows["patient_id"]
    if not pd.api.types.is_string_dtype(key):
        key = key.astype(np.float64)
    patients = pd.factorize(key, sort=True)[0]
    finite = np.isfinite(rows.loc[:, SHARE_COLUMNS].to_numpy(dtype=float)).all(axis=1)
    mass = rows.loc[finite]
    delta = rows["ig_delta"].to_numpy(dtype=float)
    delta = np.abs(delta[np.isfinite(delta)])
    return {
        "n_pairs_with_mass": len(mass),
        "enrichment": {
            w: atlas.enrichment(mass[f"share_{w}"], mass[f"time_{w}"], patients[finite],
                                rng=np.random.default_rng([seed, class_i, ref_i, window_i]))
            for window_i, w in enumerate(WINDOWS)},
        **{metric: _rank_summary(rows[metric], patients) for metric in RHO_COLUMNS},
        "ig_delta": None if name in ("trained", "amplitude") else {
            "n_pairs": len(delta), "median_abs": float(np.median(delta)) if len(delta) else None,
            "max_abs": float(delta.max()) if len(delta) else None},
    }


def _add_reference(groups, rows, name, seed, ref_i):
    for class_i, cls in enumerate(SUPERCLASSES):
        subset = rows.loc[rows["class"] == cls]
        groups[cls]["references"][name] = _reference_summary(subset, name, seed, class_i, ref_i)


def _plot_estimates(axis, estimates, centre, low, high, **style):
    y = np.asarray([e[centre] for e in estimates], dtype=float)
    x = np.arange(len(y))
    axis.plot(x, y, marker="o", markersize=3, linewidth=1, **style)
    bounds = np.asarray([(e[low], e[high]) for e in estimates], dtype=float)
    finite = np.isfinite(bounds).all(axis=1) & np.isfinite(y)
    if finite.any():
        axis.vlines(x[finite], bounds[finite, 0], bounds[finite, 1], color=style["color"])
    return np.isfinite(y).any()


def sanity_figure(groups: dict, references: Sequence[str], caption: str) -> Figure:
    """Plot enrichment and magnitude rank agreement for each class across the cascade."""
    figure = Figure(figsize=(19, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, len(SUPERCLASSES), sharex="col", sharey="row")
    legend_drawn = False
    for cls, top, bottom in zip(SUPERCLASSES, *axes, strict=True):
        group = groups[cls]
        cells = [group["references"][r] for r in references]
        top.set_title(f"{cls} (n={group['n_patients']} patients)")
        top.axhline(1, color="0.6", linestyle="--", linewidth=1)
        top_data = False
        for i, window in enumerate(WINDOWS):
            estimates = [cell["enrichment"][window] for cell in cells]
            top_data |= _plot_estimates(top, estimates, "mean", "ci_low", "ci_high",
                                        color=f"C{i}", label=window)
        if top_data and not legend_drawn:
            top.legend(fontsize="small", ncol=2)
            legend_drawn = True
        bottom_data = _plot_estimates(bottom, [c["rho_abs"] for c in cells], "median", "q25", "q75",
                                      color="C0")
        for ax, has_data in ((top, top_data), (bottom, bottom_data)):
            if not has_data:
                ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        bottom.set_xticks(range(len(references)), labels=references, rotation=60, ha="right")
    axes[0, 0].set_ylabel("enrichment (share / time)")
    axes[1, 0].set_ylabel("Spearman |attribution| vs stored IG")
    figure.suptitle("true-positive cohort, cascading parameter randomization (one seed) "
                    f"and |x| amplitude reference\n{caption}")
    return figure


def _stored_maps(paths, split, pairs, eligible, expected_hash, n_samples):
    selected = set(zip(eligible.ecg_id, eligible["class"], strict=True))
    digest = hashlib.sha256()
    eligible_bytes = {}
    for ecg_id, cls in pairs[["ecg_id", "class"]].itertuples(index=False, name=None):
        path = paths.attribution(split, ecg_id, cls)
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"{path}: unreadable attribution ({exc}); rerun stage 07 (explain)") from exc
        digest.update(content)
        if (ecg_id, cls) in selected:
            eligible_bytes[ecg_id, cls] = content
        del content
    if digest.hexdigest() != expected_hash:
        raise ValueError("attributions differ from the stage 10 fingerprint; rerun stage 10 (atlas)")

    maps = {}
    for key in tuple(eligible_bytes):
        path = paths.attribution(split, *key)
        try:
            array = np.load(BytesIO(eligible_bytes.pop(key)), allow_pickle=False)
            atlas._lead_array(array, path.name, (len(LEADS), n_samples))
            maps[key] = array
        except (OSError, EOFError, ValueError, BadZipFile, TokenError, TypeError, IndexError,
                OverflowError) as exc:
            raise ValueError(f"{path}: unreadable attribution ({exc}); rerun stage 07 (explain)") from exc
    return maps


def _check_ecgs(eligible, dataset, records, model, device, cfg, pairs_path, maps):
    signals, windows, rows = {}, {}, []
    max_prob = max_share = None
    model.eval()
    for ecg_id, pairs in eligible.groupby("ecg_id", sort=True):
        x = load_signals(dataset, records.loc[[ecg_id]])[0]
        if x.shape != (len(LEADS), cfg.n_samples):
            raise ValueError(f"ECG {ecg_id}: unexpected signal shape {x.shape}; rerun data preparation")
        peaks = detect_r_peaks(x, cfg.sampling_rate)
        labels = window_labels(peaks, cfg.n_samples, cfg.sampling_rate)
        times = [float((labels == i).mean()) for i in range(len(WINDOWS))]
        stored = pairs.loc[:, TIME_COLUMNS].to_numpy(dtype=float)
        if not pairs["n_beats"].eq(len(peaks)).all() or not np.allclose(times, stored, atol=1e-12, rtol=0):
            raise ValueError(f"{pairs_path}: ecg_id {ecg_id} beat count or window times differ; "
                             "rerun stage 10 (atlas)")
        with torch.inference_mode(), _full_precision():
            with torch.autocast(device_type=torch.device(device).type, enabled=False):
                logits = model(torch.from_numpy(x[None]).to(device))[0].double().cpu().numpy()
        if not np.isfinite(logits).all():
            cls = SUPERCLASSES[np.flatnonzero(~np.isfinite(logits))[0]]
            raise ValueError(f"ecg_id {ecg_id}, {cls}: model produced a non-finite logit; rerun stages 06-10")
        probs = expit(logits)
        signals[ecg_id], windows[ecg_id] = x, labels
        for pair in pairs.to_dict("records"):
            cls, prob = pair["class"], pair["prob"]
            actual = probs[SUPERCLASSES.index(cls)]
            diff = float(np.round(abs(actual - prob), 12))
            if not 0 <= prob <= 1 or diff > PROB_TOLERANCE:
                raise ValueError(f"{pairs_path}: ecg_id {ecg_id}, {cls}: stored prob {prob} vs model "
                                 f"{actual:.6f}; probabilities must be finite, within [0, 1] and agree "
                                 f"within {PROB_TOLERANCE}; rerun stages 06-10")
            trained = maps[ecg_id, cls]
            row = reference_row(trained, trained, labels)
            shares = np.array([row[k] for k in SHARE_COLUMNS])
            expected = [pair[k] for k in SHARE_COLUMNS]
            if not np.allclose(shares, expected, atol=1e-9, rtol=0):
                raise ValueError(f"{pairs_path}: ecg_id {ecg_id}, {cls}: IG shares differ; "
                                 "rerun stage 10 (atlas)")
            share_diff = float(np.max(np.abs(shares - expected)))
            max_prob = diff if max_prob is None else max(max_prob, diff)
            max_share = share_diff if max_share is None else max(max_share, share_diff)
            rows.append({**pair, **row, "reference": "trained", "ig_delta": np.nan})
    return signals, windows, pd.DataFrame(rows, columns=SANITY_COLUMNS), max_prob, max_share


def _check_enrichment(groups, atlas_groups):
    """Validate stored means and, once trained groups are available, check their agreement."""
    for cls in SUPERCLASSES:
        for w in WINDOWS:
            try:
                expected = atlas_groups[cls]["enrichment"][w]["mean"]
            except KeyError as exc:
                raise ValueError(f"{cls}, {w}: missing enrichment key {exc}; rerun stage 10 (atlas)") from exc
            except TypeError as exc:
                raise ValueError(f"{cls}, {w}: invalid enrichment entry; rerun stage 10 (atlas)") from exc
            if expected is not None and (type(expected) not in (int, float)
                                         or not -sys.float_info.max <= expected <= sys.float_info.max):
                raise ValueError(f"{cls}, {w}: expected a finite enrichment mean or null; "
                                 "rerun stage 10 (atlas)")
            if groups is None:
                continue
            value = groups[cls]["references"]["trained"]["enrichment"][w]["mean"]
            if value is None and expected is None:
                continue
            if value is None or expected is None or not abs(float(value) - float(expected)) <= 1e-9:
                raise ValueError(f"{cls}, {w}: trained enrichment differs; rerun stage 10 (atlas)")


@torch.inference_mode(False)
@torch.enable_grad()
def _recompute(name, cpu_model, device, eligible, signals, windows, maps, ig):
    rows = []
    model = copy.deepcopy(cpu_model).to(device).eval()
    try:
        for class_i, cls in enumerate(SUPERCLASSES):
            pairs = eligible.loc[eligible["class"] == cls].sort_values("ecg_id")
            for start in range(0, len(pairs), BATCH_SIZE):
                chunk = pairs.iloc[start:start + BATCH_SIZE]
                ids = chunk.ecg_id.tolist()
                x = np.stack([signals[i] for i in ids])
                with _full_precision(), torch.autocast(device_type=torch.device(device).type, enabled=False):
                    attrs, deltas = compute_attributions(model, x, class_i, ids, **ig)
                for pair, attr, delta in zip(chunk.to_dict("records"), attrs, deltas, strict=True):
                    i = pair["ecg_id"]
                    if not np.isfinite(attr).all():
                        raise ValueError(f"{name}: ecg_id {i}, {cls}: non-finite attribution")
                    row = reference_row(maps[i, cls], attr, windows[i])
                    rows.append({**pair, **row, "reference": name, "ig_delta": float(delta)})
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


def sanity_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, explain_cfg: str | Path | ExplainConfig, *,
    split: str | None = None, device: str = "cpu",
) -> dict:
    """Check the stored cohort and IG, then publish one cascade with the summary last."""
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
    del checkpoint
    marker = paths.atlas(split, "summary")
    try:
        atlas_summary = read_json(marker)
        atlas_groups = atlas_summary["groups"]["true_positive"]
    except FileNotFoundError as exc:
        raise ValueError(f"{marker}: missing; run stage 10 (atlas)") from exc
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise ValueError(f"{marker}: {exc}; rerun stage 10 (atlas)") from exc
    # The shared stage 11 loader ranks these means before returning the atlas pairs.
    _check_enrichment(None, atlas_groups)
    provenance, hashes, _, pairs, records = _atlas_inputs(paths, split, cfg, variant, checkpoint_hash,
                                                         xai.seed)
    sidecar = attribution_sidecar(paths, split)
    identity = read_json(sidecar)
    ig = {}
    for key in ("baseline", "n_steps", "seed"):
        if key not in identity or key not in provenance or identity[key] != provenance[key]:
            raise ValueError(f"{sidecar}: {key} differs from stage 10 provenance; rerun stage 10 (atlas)")
        ig[key] = identity[key]
    ig["internal_batch_size"] = xai.internal_batch_size
    levels = [name for name, _ in cascade_levels(model)]
    refs = references(levels)
    true_positive, eligible = eligible_pairs(pairs)
    maps = _stored_maps(paths, split, pairs, eligible, atlas_summary["fingerprints"].get("attributions"),
                        cfg.n_samples)
    dataset = PTBXLDataset(cfg.processed_dir, split, variant=variant, return_ids=True)
    signals, windows, trained, max_prob, max_share = _check_ecgs(
        eligible, dataset, records, model, device, cfg, paths.atlas(split, "pairs"), maps)
    groups = {}
    for cls in SUPERCLASSES:
        subset = trained.loc[trained["class"] == cls]
        groups[cls] = {"n_pairs": len(subset), "n_patients": int(subset.patient_id.nunique()),
                       "references": {}}
    _add_reference(groups, trained, "trained", ig["seed"], 0)
    _check_enrichment(groups, atlas_groups)
    cpu_model = model.cpu()
    del model
    marker = paths.faithfulness(split, "sanity_summary")
    png = paths.faithfulness(split, "sanity")
    marker.unlink(missing_ok=True)
    png.unlink(missing_ok=True)
    LOGGER.info("Sanity check scored trained")

    pair_info = eligible.loc[:, ["ecg_id", "patient_id", "class", *TIME_COLUMNS]]
    frames = [trained]
    level_seeds = {}
    control = ("trained_recomputed", None, cpu_model)
    for name, seed_used, net in chain([control], randomized_models(cpu_model, ig["seed"])):
        rows = _recompute(name, net, device, pair_info, signals, windows, maps, ig)
        frame = pd.DataFrame(rows, columns=SANITY_COLUMNS)
        _add_reference(groups, frame, name, ig["seed"], refs.index(name))
        frames.append(frame)
        if seed_used is not None:
            level_seeds[name] = seed_used
        LOGGER.info("Sanity check scored %s", name)
    rows = []
    for pair in pair_info.to_dict("records"):
        i, cls = pair["ecg_id"], pair["class"]
        row = reference_row(maps[i, cls], np.abs(signals[i]), windows[i])
        rows.append({**pair, **row, "reference": "amplitude", "ig_delta": np.nan})
    amplitude = pd.DataFrame(rows, columns=SANITY_COLUMNS)
    _add_reference(groups, amplitude, "amplitude", ig["seed"], refs.index("amplitude"))
    LOGGER.info("Sanity check scored amplitude")
    table = pd.concat([*frames, amplitude], ignore_index=True)
    order = {"class": {c: i for i, c in enumerate(SUPERCLASSES)},
             "reference": {r: i for i, r in enumerate(refs)}}
    table = table.sort_values(["ecg_id", "class", "reference"],
                              key=lambda col: col.map(order[col.name]) if col.name in order else col)
    n_ecgs = len(signals)
    summary = {
        "provenance": provenance, "atlas": hashes,
        "ig": {**ig, "stage07_precision": "as run by stage 07 (TF32 not controlled)",
               "recomputed_precision": "float32, TF32 off"},
        "n_cascades": 1, "levels": levels, "references": list(refs), "level_seeds": level_seeds,
        "reinit": "reset_parameters on every submodule, cascading from head to stem; "
                  "BatchNorm running statistics reset",
        "fs": cfg.sampling_rate, "n_samples": cfg.n_samples,
        "window_ms": {w: list(bounds) for w, bounds in WINDOW_MS.items()}, "device": device, "tf32": False,
        "prob_tolerance": PROB_TOLERANCE, "max_abs_prob_diff": max_prob, "max_abs_share_diff": max_share,
        "coverage": {"n_atlas_true_positive_pairs": len(true_positive), "n_eligible_pairs": len(eligible),
                     "n_excluded_pairs": len(true_positive) - len(eligible), "n_ecgs": n_ecgs,
                     "n_patients": int(eligible.patient_id.nunique())},
        "groups": groups,
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(paths.faithfulness(split, "sanity_pairs"), table)
    figure = sanity_figure(groups, refs, f"{split}: {len(eligible)} pairs from {n_ecgs} ECGs")
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=100)
    atomic_write_bytes(png, stream.getvalue())
    atomic_write_json(marker, summary)
    return summary
