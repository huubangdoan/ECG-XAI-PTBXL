"""Draw the paper's four method diagrams without run artifacts or ECG data.

Usage: python scripts/paper_diagrams.py --out-dir docs/figures/paper
"""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawPath

from ecgxai.config import SUPERCLASSES
from ecgxai.models import build_model

ROOT = Path(__file__).resolve().parents[1]
# docs/eda/EDA_FINDINGS.md §5 (patient count and full fold totals).
TOTAL_ECGS, PATIENTS = 21_799, 18_869
# docs/PAPER.md §3.1 (D2 exclusions and eligible folds, which sum to INCLUDED).
# docs/DATA_DECISIONS.md defines the decision labels D2–D5.
EXCLUDED, INCLUDED = 411, 21_388
TRAIN, VALIDATION, TEST = 17_084, 2_146, 2_158
assert TOTAL_ECGS - EXCLUDED == INCLUDED
assert TRAIN + VALIDATION + TEST == INCLUDED
INPUT_SHAPE = (12, 1000)  # PAPER.md §3.1, excluding the batch dimension.

# Paper reproduction checks only. Every plotted model dimension comes from the forward pass.
PAPER_PARAMETERS = 3_851_397  # PAPER.md §3.2
PAPER_STAGES = [(64, 250), (64, 250), (128, 125), (256, 63), (512, 32)]

DPI, WIDTH = 200, 11.8
INK, MUTED = "#172932", "#42545E"
# Light tints of the Okabe–Ito blue, orange, bluish green, reddish purple and yellow.
DATA, MODEL, XAI, AUDIT, VIEWER = (
    ("#E5F1F8", "#397AA4"), ("#FFF0D5", "#A26A10"), ("#DFF4ED", "#257B62"),
    ("#F5E8F1", "#93537F"), ("#FAF4D5", "#897629"),
)


def load_model():
    params = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))["model"]
    return build_model(params.pop("name"), params).eval()


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def stage_shapes(model):
    """Measure one pass, including the pooling and flattened parts of the head."""
    signal = torch.zeros(1, *INPUT_SHAPE)
    shapes = {"input": tuple(signal.shape[1:])}
    layers = {"stem": model.stem, **{f"stage{i}": layer for i, layer in enumerate(model.stages, 1)},
              "pool": model.head[0], "dropout": model.head[2], "linear": model.head[3], "head": model.head}

    def record(key, _module, _inputs, output):
        shapes[key] = tuple(output.shape[1:])

    with ExitStack() as handles, torch.inference_mode():
        for key, layer in layers.items():
            handles.enter_context(layer.register_forward_hook(partial(record, key)))
        model(signal)
    return shapes


def canvas(height, title, subtitle):
    """Use inches for layout so font sizes, clearances and export dimensions agree."""
    fig = plt.figure(figsize=(WIDTH, height), dpi=DPI, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    ax.text(.3, .15, title, va="top", fontsize=17, weight="bold", color=INK)
    ax.text(.3, .52, subtitle, va="top", fontsize=9, color=MUTED)
    return fig, ax


def box(ax, cx, cy, width, height, palette, title, detail="", *, size=10):
    """Centre two text blocks inside a rounded box. Return the box for edge attachment."""
    fill, edge = palette
    patch = FancyBboxPatch((cx - width / 2, cy - height / 2), width, height,
                           boxstyle="round,pad=0,rounding_size=0.07", facecolor=fill,
                           edgecolor=edge, linewidth=1.1, zorder=2)
    ax.add_patch(patch)
    # Reserve fixed line heights in inches, including the gap between title and detail.
    title_h = (title.count("\n") + 1) * (size * 1.3 / 72)
    detail_h = (detail.count("\n") + 1) * .155 if detail else 0
    gap = .045 if detail else 0
    ax.text(cx, cy - (detail_h + gap) / 2, title, ha="center", va="center",
            multialignment="center", fontsize=size, weight="bold", color=INK)
    if detail:
        ax.text(cx, cy + (title_h + gap) / 2, detail, ha="center", va="center",
                multialignment="center", fontsize=8.5, linespacing=1.2, color=MUTED)
    return patch


def port(box_patch, side, offset=0):
    x, y, w, h = box_patch.get_bbox().bounds
    return {"top": (x + w / 2 + offset, y), "bottom": (x + w / 2 + offset, y + h),
            "left": (x, y + h / 2 + offset), "right": (x + w, y + h / 2 + offset)}[side]


def arrow(ax, start, end, *bends, dashed=False):
    """Connect edge ports, optionally via right-angle bends in a routing lane."""
    path = DrawPath([start, *bends, end])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=10,
                                 linewidth=1.05, linestyle="--" if dashed else "-",
                                 edgecolor=MUTED, facecolor=MUTED, zorder=2.5))


def between_rows(ax, source, target, via_y, *, dx_source=0, dx_target=0, dashed=False):
    start, end = port(source, "bottom", dx_source), port(target, "top", dx_target)
    arrow(ax, start, end, (start[0], via_y), (end[0], via_y), dashed=dashed)


def save(fig, path):
    try:
        fig.savefig(path, dpi=DPI, facecolor="white")
    finally:
        plt.close(fig)


def draw_pipeline(path):
    fig, ax = canvas(9.05, "End-to-end ECG pipeline",
                     "Solid arrows trace selected file dependencies. Dashed = run order. "
                     "Each box lists all direct input stages.")
    bands = [("Data preparation", DATA), ("Model", MODEL), ("Explanation", XAI),
             ("Atlas and audit", AUDIT), ("Delivery", VIEWER)]
    for i, (name, (fill, edge)) in enumerate(bands):
        top = .83 + 1.65 * i
        ax.add_patch(Rectangle((.14, top), 11.52, 1.48, facecolor=fill, alpha=.36, edgecolor="none"))
        ax.text(.31, top + .09, name, fontsize=10, color=edge, weight="bold", va="top")

    # ARCHITECTURE.md:11-24, one row per stage. Output basenames omit their directory prefixes.
    rows = [
        [(1.31, "00  Download", "records100/", "PhysioNet / source directory"),
         (3.61, "01  Metadata", "master_metadata.csv", "00"),
         (5.91, "02  Audit", "qc_report.csv", "00, 01"),
         (8.21, "03  Arrays", "<split>_X_raw.npy", "00, 01, 02"),
         (10.51, "04  Verify", "verify_report.json", "00–03")],
        [(2.32, "05  Train", "checkpoints/best.pt", "03"),
         (10.51, "06  Evaluate", "thresholds.json", "03, 05")],
        [(2.32, "07  Explain", "Attribution arrays (.npy)", "03, 05"),
         (5.91, "08  Verify explanations", "<split>_occlusion.csv", "03, 06, 07"),
         (10.51, "09  Error analysis", "<split>_errors.csv", "03, 06")],
        [(2.32, "10  Attribution atlas", "<split>_cells.csv", "03, 05–07"),
         (5.13, "11  Window occlusion", "<split>_window_pairs.csv", "03, 05–07, 10"),
         (7.77, "12  Sanity check", "<split>_sanity_pairs.csv", "03, 05–07, 10"),
         (10.51, "13  Noise robustness", "test_conditions.csv", "03, 05, 06")],
    ]
    nodes = []
    for i, row in enumerate(rows):
        for x, name, output, inputs in row:
            detail = output + "\n" + ("Inputs: " if nodes else "") + inputs
            nodes.append(box(ax, x, 1.70 + i * 1.65, 2.10, .85, bands[i][1], name, detail, size=9))
    viewer = box(ax, 5.13, 8.30, 3.25, .94, VIEWER, "Streamlit viewer",
                 "Reads the run directory\napp/streamlit_app.py\nInputs: 03, 05–07, 10–12")
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (7, 8), (10, 11)]:
        arrow(ax, port(nodes[a], "right"), port(nodes[b], "left"))
    for a, b in [(5, 7), (6, 9), (7, 10)]:
        arrow(ax, port(nodes[a], "bottom"), port(nodes[b], "top"))
    between_rows(ax, nodes[3], nodes[5], 2.38)
    between_rows(ax, nodes[6], nodes[7], 4.02, dx_source=-.44, dx_target=.44, dashed=True)
    between_rows(ax, nodes[6], nodes[8], 4.28, dx_source=-.22)
    # The stage 10 pair list fans out to both faithfulness tests.
    start, end = port(nodes[10], "top", .45), port(nodes[12], "top")
    arrow(ax, start, end, (start[0], 5.85), (end[0], 5.85))
    start, end = port(nodes[6], "right"), port(nodes[13], "right")
    arrow(ax, start, end, (11.73, start[1]), (11.73, end[1]))
    arrow(ax, port(nodes[11], "bottom"), port(viewer, "top"))
    save(fig, path)


def draw_data_flow(path):
    fig, ax = canvas(6.55, "Data flow and cohort",
                     "PTB-XL records follow the recommended patient-level folds.")
    source = box(ax, 5.9, 1.25, 4.55, .71, DATA, "PTB-XL 1.0.3, 100 Hz",
                 f"{TOTAL_ECGS:,} ECGs, {PATIENTS:,} patients")
    exclude = box(ax, 5.9, 2.38, 3.75, .75, DATA, f"Exclude {EXCLUDED:,} ECGs",
                  "Without a diagnostic superclass (D2)")
    kept = box(ax, 5.9, 3.50, 3.00, .65, DATA, f"{INCLUDED:,} ECGs")
    box(ax, 9.78, 2.38, 3.48, 1.00, DATA, "Waveform quality (D4)",
        "Waveforms with flat leads, extreme amplitude\nor clipping are flagged, not removed.")
    splits = [box(ax, x, 4.70, 3.08, .76, DATA, label, f"{count:,} ECGs")
              for x, label, count in [(2.03, "Train, folds 1–8", TRAIN),
                                      (5.9, "Validation, fold 9", VALIDATION),
                                      (9.77, "Test, fold 10", TEST)]]
    inputs = box(ax, 5.9, 5.95, 6.2, .86, DATA, "Input: unfiltered mV signal",
                 f"{INPUT_SHAPE[0]} × {INPUT_SHAPE[1]:,}, per-lead z-score "
                 "with train-fold statistics (D3, D5)")
    for a, b in [(source, exclude), (exclude, kept), (kept, splits[1]), (splits[1], inputs)]:
        arrow(ax, port(a, "bottom"), port(b, "top"))
    for i, shift in [(0, -1), (2, 1)]:
        between_rows(ax, kept, splits[i], 4.01, dx_source=shift)
        between_rows(ax, splits[i], inputs, 5.36, dx_target=2.55 * shift)
    save(fig, path)


def draw_resnet(path, model, shapes, count):
    fig, ax = canvas(4.85, f"{type(model).__name__}, {count:,} parameters",
                     "The lower line in each box gives its measured output shape. "
                     "Signal shapes are channels × time, with the batch dimension omitted.")
    conv, _, _, maxpool = model.stem
    labels = [
        ("input", "Input", "Z-scored ECG"),
        ("stem", "Stem", f"Conv1d k{conv.kernel_size[0]} s{conv.stride[0]}\nBatchNorm, ReLU\n"
         f"MaxPool k{maxpool.kernel_size} s{maxpool.stride}"),
    ]
    for i, stage in enumerate(model.stages, 1):
        key = f"stage{i}"
        labels.append((key, f"Stage {i}", f"{len(stage)} basic blocks\n{shapes[key][0]} channels"))
    labels.extend([
        ("pool", "Global average pooling", "Over time"),
        ("dropout", f"Dropout {model.head[2].p:g}", "Flattened features"),
        ("linear", "Linear", "Class scores"),
        ("head", f"{shapes['head'][0]} logits", ", ".join(SUPERCLASSES)),
    ])
    nodes = []
    for i, (key, title, description) in enumerate(labels):
        col = i if i < 5 else 9 - i
        shape = " × ".join(f"{dim:,}" for dim in shapes[key])
        nodes.append(box(ax, 1.29 + 2.30 * col, 1.88 if i < 5 else 3.84, 2.10, 1.52,
                         DATA if key == "input" else MODEL, title, f"{description}\n{shape}", size=9.5))
    for i, (source, target) in enumerate(zip(nodes[:-1], nodes[1:], strict=True)):
        sides = ("right", "left") if i < 4 else ("bottom", "top") if i == 4 else ("left", "right")
        arrow(ax, port(source, sides[0]), port(target, sides[1]))
    save(fig, path)


def draw_xai_audit(path):
    fig, ax = canvas(6.75, "Explanation and audit workflow",
                     "Validation ECGs supply the atlas and faithfulness tests. "
                     "The dashed branch marks a parallel audit on test ECGs.")
    ig = box(ax, 2.65, 1.30, 3.85, .82, XAI, "07  Integrated Gradients",
             "Zero baseline (per-lead training mean)")
    maps = box(ax, 7.95, 1.30, 4.00, .82, XAI, "Per-ECG attribution maps",
               "One map for each ECG and class")
    atlas = box(ax, 4.07, 2.90, 6.70, 1.16, AUDIT, "10  Patient-weighted attribution atlas",
                "Positive lead and window shares: P, PR, QRS, ST, T and other\n"
                "Enrichment relative to duration, with class contrasts against NORM")
    local = box(ax, 9.56, 2.90, 3.65, 1.16, XAI, "08  Local window occlusion",
                "Highest-attribution window versus a\nrandom, non-overlapping control")
    window = box(ax, 2.10, 4.72, 3.68, 1.25, AUDIT, "11  Window-level occlusion",
                 "Zero and linear interpolation fills\nFive circularly shifted, time-matched controls\n"
                 "Wilcoxon tests with Holm correction")
    sanity = box(ax, 5.90, 4.72, 3.54, 1.25, AUDIT, "12  Parameter randomization",
                 "Cumulative resets from the head through\nthe residual stages to the stem")
    noise = box(ax, 9.77, 4.72, 3.66, 1.25, AUDIT, "13  Synthetic noise and lead loss",
                "Baseline wander, Gaussian static or bursts\nRandom lead dropout on test ECGs")
    outcome = box(ax, 4.07, 6.12, 6.70, .88, VIEWER, "Evidence status per window",
                  "Confirmed by occlusion / not confirmed (shown in the viewer)")
    arrow(ax, port(ig, "right"), port(maps, "left"))
    between_rows(ax, maps, atlas, 2.00, dx_source=-1.30)
    between_rows(ax, maps, local, 2.00, dx_source=1.30)
    between_rows(ax, atlas, window, 3.77, dx_source=-1.30)
    between_rows(ax, atlas, sanity, 3.77, dx_source=.88)
    between_rows(ax, atlas, noise, 3.64, dx_source=2.60, dashed=True)
    between_rows(ax, window, outcome, 5.54)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    out = parser.parse_args().out_dir
    model = load_model()
    shapes, count = stage_shapes(model), parameter_count(model)
    stages = [shapes["stem"], *(shapes[f"stage{i}"] for i in range(1, len(model.stages) + 1))]
    if count != PAPER_PARAMETERS or stages != PAPER_STAGES:
        raise ValueError(f"Model differs from the paper: {count:,} parameters, stem and stages {stages}")
    print(f"{type(model).__name__}: {count:,} parameters, stem and stages {stages}")
    out.mkdir(parents=True, exist_ok=True)
    draw_pipeline(out / "pipeline.png")
    draw_data_flow(out / "data_flow.png")
    draw_resnet(out / "resnet1d.png", model, shapes, count)
    draw_xai_audit(out / "xai_audit.png")


if __name__ == "__main__":
    main()
