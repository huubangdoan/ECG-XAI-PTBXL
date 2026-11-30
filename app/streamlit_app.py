"""Browse a stage 05 run with published predictions and cohort evidence."""

import os
from pathlib import Path
from threading import RLock

import pandas as pd
import streamlit as st
import torch
from matplotlib import pyplot as plt

from ecgxai.app import viewer
from ecgxai.config import SUPERCLASSES
from ecgxai.explainability.config import TARGET_SPLITS
from ecgxai.visualization.heatmap import plot_ecg_attribution

load_run = st.cache_resource(viewer.load_run)


@st.cache_resource
def plot_lock():
    return RLock()


@st.cache_data(max_entries=128, show_spinner="Loading heatmap…")
def cached_attribution(run_dir, data_config, device, split, ecg_id, cls):
    return viewer.attribution(load_run(run_dir, data_config, device), split, ecg_id, cls)


def reload_run():
    load_run.clear()
    cached_attribution.clear()


def enrichment_interval(row):
    if row["enrichment"] is None:
        return None
    estimate = f'{row["enrichment"]:.2f}'
    if row["ci_low"] is None or row["ci_high"] is None:
        return estimate + " [CI unavailable]"
    return f'{estimate} [{row["ci_low"]:.2f}, {row["ci_high"]:.2f}]'


def show_evidence(run, split, cls):
    st.subheader(f"{cls} window evidence")
    st.caption(f"True-positive cohort · {split} split · patient-weighted estimates. "
               "Excess is the mean logit drop above the shifted control. "
               "Confirmation requires positive excess and Holm-adjusted p < 0.05 for both fills.")
    rows = viewer.evidence_card(run, split, cls)
    frame = pd.DataFrame(rows)
    frame["estimate"] = [enrichment_interval(row) for row in rows]
    columns = {"window": "Window", "status": "Status", "estimate": "Enrichment [95% CI]",
               "share_ratio": "Share / NORM", "zero_excess": "Zero excess",
               "zero_holm": "Zero Holm < 0.05", "interp_excess": "Interp excess",
               "interp_holm": "Interp Holm < 0.05", "stem_enrichment": "Stem enrichment"}
    st.dataframe(frame[list(columns)].rename(columns=columns), hide_index=True)
    for reason in frame.reason.dropna().unique():
        affected = ", ".join(frame.loc[frame.reason.eq(reason), "window"])
        st.caption(f"{affected} · {reason}")


def main():
    st.set_page_config(page_title="ECG evidence viewer", layout="wide")
    st.title("ECG evidence viewer")
    st.sidebar.button("Reload run", on_click=reload_run)
    root = Path(os.environ.get("ECGXAI_RUN_DIR", "artifacts/runs/ptbxl_raw_v1")).resolve()
    config = Path(os.environ.get("ECGXAI_DATA_CONFIG", "configs/data.yaml")).resolve()
    if not root.is_dir():
        st.error(f"Run directory missing: `{root}`. Set ECGXAI_RUN_DIR to an existing run, "
                 "or prepare the model and predictions with these commands. "
                 "Stage 05 writes to the output directory in train.yaml.\n\n"
                 f'```text\npython scripts/05_train.py --run-name "{root.name}" --data-config "{config}"\n'
                 f'python scripts/06_evaluate.py --run-dir "{root}" --data-config "{config}" '
                 '--splits val test\n```')
        return
    split = st.sidebar.selectbox("Split", TARGET_SPLITS, key="split")
    class_filter = st.sidebar.selectbox("Class filter", ("All", *SUPERCLASSES), key="class_filter")
    status_filter = st.sidebar.selectbox("Status filter", ("All", "TP", "FP", "FN", "TN"),
                                         key="status_filter")
    device = st.sidebar.selectbox("Device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    try:
        run = load_run(str(root), str(config), device)
        table = viewer.ecg_table(run, split)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        st.error(str(exc))
        return
    matches = table if class_filter == "All" else table.loc[table["class"].eq(class_filter)]
    if status_filter != "All":
        matches = matches.loc[matches.status.eq(status_filter)]
    ids = matches.ecg_id.unique().tolist()
    if not ids:
        st.info("No ECG matches these filters. Change the class or status to select another ECG.")
        return
    ecg_id = st.sidebar.selectbox("ECG ID", ids, key="ecg_id")
    cls = st.sidebar.selectbox("Class", SUPERCLASSES, key="target_class")
    heatmap = st.sidebar.toggle("Show heatmap")
    duration = run.data.n_samples / run.data.sampling_rate
    zoom = st.sidebar.slider("Time range (s)", 0.0, duration, (0.0, duration), step=0.1)
    selected = table.loc[table.ecg_id.eq(ecg_id)]
    st.subheader(f"ECG {ecg_id} predictions")
    st.caption(f"Patient {selected.patient_id.iloc[0]} · {split} split")
    st.dataframe(selected.drop(columns=["ecg_id", "patient_id"]).rename(columns={
        "class": "Class", "prob": "Probability", "threshold": "Threshold",
        "predicted": "Predicted", "label": "Label", "status": "Status"}), hide_index=True)
    st.subheader(f"12-lead ECG · {cls} heatmap" if heatmap else "12-lead ECG")
    if zoom[0] == zoom[1]:
        st.info("Widen the time range to show the leads.")
    else:
        values = None
        if heatmap:
            try:
                values = cached_attribution(str(root), str(config), device, split, ecg_id, cls)
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Heatmap unavailable for {cls}. {exc}")
        with plot_lock():
            fig = plot_ecg_attribution(
                viewer.signal_mv(run, split, ecg_id), values, fs=run.data.sampling_rate,
                leads=run.data.leads, percentile=run.explain.color_percentile, time_range=zoom)
            try:
                st.pyplot(fig)
            finally:
                plt.close(fig)
    st.caption("Integrated Gradients (IG) highlights large gradient-weighted inputs. "
               "It cannot establish cause. High amplitude favours QRS. "
               "Use only windows marked “confirmed by occlusion” as evidence.")
    show_evidence(run, split, cls)


if __name__ == "__main__":
    main()
