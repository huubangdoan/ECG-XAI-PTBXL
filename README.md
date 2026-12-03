# Explainable Multi-Label ECG Classification

This project classifies 12-lead ECGs from PTB-XL 1.0.3 into five diagnostic superclasses: `NORM`, `MI`, `STTC`, `CD` and `HYP`. One ECG can belong to more than one class, so the task is multi-label. The model input is the 100 Hz signal, one `float32` array of shape `12 x 1000` (12 leads, 10 seconds) per ECG. A one-dimensional residual network (`ResNet1D`) predicts five logits. Integrated Gradients attributes each class logit to leads and time samples, and an occlusion test checks the attributions. The scope and research questions are in [docs/PROJECT_PROPOSAL.md](docs/PROJECT_PROPOSAL.md).

## Status

| Stage | Name | Status |
| --- | --- | --- |
| 00 | Download and verify PTB-XL | Done, verified on the full dataset |
| 01 | Build metadata and labels | Done, verified on the full dataset |
| 02 | Audit signals | Done, verified on the full dataset |
| 03 | Build arrays | Done, verified on the full dataset |
| 04 | Verify dataset | Done, verified on the full dataset |
| 05 | Train | Done, run on the full dataset |
| 06 | Evaluate | Done, run on the full dataset |
| 07 | Explain (Integrated Gradients) | Done, run on the full dataset |
| 08 | Verify explanations (occlusion) | Done, run on the full dataset |
| 09 | Error analysis | Done, run on the full dataset |
| 10 | Attribution atlas (lead x R-window) | Done (full run, validation fold) |
| 11 | Window occlusion (R-window and lead) | Done (full run, validation fold) |
| 12 | Sanity check (parameter randomization, \|x\|) | Done (full run, validation fold) |
| 13 | Noise robustness and quality flags | Done (full run, test fold) |
| app | Interactive viewer | Implemented (proposal step 7). Run `streamlit run app/streamlit_app.py`. |

First full run (seed 42, test fold): macro AUROC 0.925, macro AUPRC 0.820, macro F1 0.741. The occlusion test supports the Integrated Gradients attributions (one-sided Wilcoxon p = 6.6e-6, 98 patients). The full report is in [docs/RESULTS.md](docs/RESULTS.md), with a Vietnamese version in [docs/RESULTS.vi.md](docs/RESULTS.vi.md). The [interactive viewer](#interactive-viewer) shows each ECG alongside the window evidence for its class and split.

## Pipeline overview

```mermaid
flowchart LR
    src["PhysioNet PTB-XL 1.0.3"]
    subgraph data ["Data"]
        s00["00 download"] --> s01["01 metadata"] --> s02["02 audit"] --> s03["03 arrays"] --> s04["04 verify"]
    end
    subgraph model ["Model"]
        s05["05 train"] --> s06["06 evaluate"]
    end
    subgraph xai ["Explainability"]
        s07["07 explain"] --> s08["08 verify explanations"]
        s07 --> s10["10 attribution atlas"]
        s10 --> s11["11 window occlusion"]
        s10 --> s12["12 sanity check"]
        s06 --> s13["13 noise robustness"]
    end
    subgraph delivery ["Delivery"]
        s09["09 error analysis"] --> report["Final report"]
        app["Streamlit ECG viewer"]
    end
    src --> s00
    s04 --> s05
    s05 --> s07
    s06 --> s08
    s06 --> s09
    s06 --> s10
    s08 --> report
    s10 --> report
    s11 --> report
    s12 --> report
    s13 --> report
    s06 --> app
    s07 --> app
    s10 --> app
    s11 --> app
    s12 --> app
```

Stage 07 needs only the stage 05 checkpoint. Stage 08 needs the stage 06 thresholds and the stage 07 attributions. Stage 09 needs the stage 06 thresholds and predictions.

## Repository layout

```text
.
├── .github/workflows/ci.yml       # CI: ruff and pytest on Python 3.10 and 3.12
├── configs/
│   ├── data.yaml                  # Data pipeline settings (stages 00-04)
│   ├── train.yaml                 # Model and training settings (stage 05)
│   ├── explain.yaml               # IG settings and explanation checks
│   └── robustness.yaml            # Test-fold noise and sampling settings (stage 13)
├── data/
│   ├── raw/                       # Verified PTB-XL source files (local only, ignored by Git)
│   ├── interim/                   # Local scratch files (ignored by Git)
│   └── processed/                 # Versioned model-ready datasets (local only, ignored by Git)
├── artifacts/
│   └── runs/                      # One directory per stage 05 run (local only, ignored by Git)
├── docs/
│   ├── ARCHITECTURE.md            # Stage contracts, run layout and frozen rules
│   ├── DATA_DECISIONS.md          # Approved data decisions D1-D7
│   ├── PROJECT_PROPOSAL.md        # Research proposal and implementation plan
│   ├── ROADMAP.md                 # Track A and Track B analysis tasks
│   ├── eda/                       # EDA findings, figures and data preparation notes
│   └── references/                # PTB-XL benchmark report and papers
├── notebooks/                     # Numbered EDA notebooks
├── app/                           # Streamlit entry point
├── scripts/                       # One command-line script per stage
├── src/ecgxai/
│   ├── config.py                  # Data config schema, LEADS, SUPERCLASSES, SPLITS
│   ├── artifacts.py               # Run directory and artifact paths (stages 05-13)
│   ├── io_utils.py                # SHA256, atomic writes and config hashing
│   ├── app/                       # Run loading, predictions, IG and cohort evidence
│   ├── data/                      # Stages 00-04 and the PyTorch dataset
│   ├── models/                    # ResNet1D and the model registry
│   ├── training/                  # Stage 05 config, trainer and command line
│   ├── evaluation/                # Metrics, thresholds, error analysis and noise robustness
│   ├── explainability/            # Stages 07, 08, 10, 11 and 12: Integrated Gradients, occlusion, atlas and sanity check
│   ├── visualization/             # ECG attribution heatmaps
│   └── utils/                     # Random seed helper
├── tests/                         # Offline pytest suite with synthetic data
├── CONTRIBUTING.md                # Branch model, commits and coding rules
├── pyproject.toml                 # Package metadata, extras, ruff and pytest settings
└── requirements.txt               # Installs the package with all extras
```

## Quick start

Use Python 3.10 or newer. Run every command from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/prepare_data.py --config configs/data.yaml
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

- `pip install -e ".[dev]"` installs the data pipeline dependencies plus pytest and ruff. This is enough for stages 00-04.
- `pip install -e ".[all]"` installs everything: PyTorch, Captum, Matplotlib, the notebook tools and the test tools. Stages 05-13, the DataLoader and the full test suite need it (or at least `.[xai]`).
- `scripts/prepare_data.py` runs `download,metadata,audit,arrays,verify` in this order. Use `--steps` to run a subset, for example `--steps arrays,verify`.
- If you already have a PTB-XL 1.0.3 copy, add `--source-dir <dir>`. The directory must hold the PTB-XL 1.0.3 layout: `SHA256SUMS.txt`, the metadata files and `records100/`. The step then copies and verifies the files with no network access.

Load the processed data:

```python
from ecgxai.data.dataset import get_dataloaders

train, val, test = get_dataloaders("configs/data.yaml", batch_size=64, variant="raw")
x, y = next(iter(train))
print(x.shape, x.dtype, y.shape)  # torch.Size([64, 12, 1000]) torch.float32 torch.Size([64, 5])
```

`get_dataloaders()` reads `training.seed` from `configs/train.yaml` and shuffles only the train loader.

## Data pipeline

All outputs of steps 01-04 go to `processed_dir`, which is `data/processed/ptbxl_100hz_v1/` by default. Each step has its own script. All scripts accept `--config`.

| Step | Script | Module | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| 00 download | `scripts/00_download_data.py` | `ecgxai.data.download` | PhysioNet URLs in `download.base_urls`, or `--source-dir` | `data/raw/ptb-xl-1.0.3/`: `SHA256SUMS.txt`, `ptbxl_database.csv`, `scp_statements.csv`, `LICENSE.txt`, `RECORDS`, `example_physionet.py`, `records100/` |
| 01 metadata | `scripts/01_build_metadata.py` | `ecgxai.data.metadata`, `ecgxai.data.labels` | `SHA256SUMS.txt`, `ptbxl_database.csv`, `scp_statements.csv` | `master_metadata.csv`, `label_report.json` |
| 02 audit | `scripts/02_audit_signals.py` | `ecgxai.data.audit`, `ecgxai.data.signals`, `ecgxai.data.qc` | `master_metadata.csv`, `records100/` | `qc_report.csv` |
| 03 arrays | `scripts/03_build_arrays.py` | `ecgxai.data.arrays`, `ecgxai.data.filters`, `ecgxai.data.normalize`, `ecgxai.data.splits` | `master_metadata.csv`, `qc_report.csv`, `records100/`, raw CSVs | `<split>_X_raw.npy`, `<split>_X_filt.npy`, `<split>_y.npy`, `<split>_meta.csv`, `norm_stats_raw.json`, `norm_stats_filt.json`, `manifest.json` |
| 04 verify | `scripts/04_verify_dataset.py` | `ecgxai.data.verify`, `ecgxai.data.dataset_card` | All step 01-03 outputs, raw CSVs | `verify_report.json`, `DATASET_CARD.md` |

Step behavior:

- Step 00 downloads `SHA256SUMS.txt`, checks it against `download.checksums_sha256`, and then fetches each selected file and checks its SHA256. A rerun keeps files whose SHA256 is already correct.
- Step 01 checks the SHA256 of both CSVs before it reads them. It keeps every `ecg_id`. Records without a diagnostic superclass get `included=False` and `exclusion_reason=no_superclass` (decision D2).
- Step 02 reads every waveform with WFDB. It excludes a waveform only when it cannot be read, breaks the header contract or holds NaN/inf (D4). It flags flat, extreme, plateau and high-variance leads but keeps them.
- Step 03 puts a record into the arrays only if `included=True` and `status=ok`. It checks that no patient is in two splits. If `manifest.json` matches the current inputs, the step does nothing. If the data configuration or a raw CSV changed, the step stops; rerun it with `--force`.
- Step 04 runs 12 independent checks and returns a non-zero exit code if one fails. Step 04 also writes the English dataset card `DATASET_CARD.md`.

```mermaid
flowchart TD
    raw["data/raw/ptb-xl-1.0.3"]
    master["master_metadata.csv"]
    labels["label_report.json"]
    qc["qc_report.csv"]
    arrays["split arrays: X_raw, X_filt, y, meta"]
    stats["norm_stats_raw.json and norm_stats_filt.json"]
    manifest["manifest.json"]
    verify["verify_report.json and DATASET_CARD.md"]
    raw -- "01 metadata" --> master
    raw -- "01 metadata" --> labels
    master -- "02 audit" --> qc
    master -- "03 arrays" --> arrays
    qc -- "03 arrays" --> arrays
    arrays -- "03 arrays" --> stats
    arrays -- "03 arrays" --> manifest
    stats -- "03 arrays" --> manifest
    manifest -- "04 verify" --> verify
```

## Dataset facts

These counts come from the verified full build of `data/processed/ptbxl_100hz_v1/`.

| Fact | Value |
| --- | --- |
| Records in PTB-XL 1.0.3 | 21,799 |
| Patients | 18,869 |
| Records without a diagnostic superclass (kept in `master_metadata.csv`, excluded from the arrays) | 411 |
| Records excluded by the signal audit | 0 |
| Records with at least one QC flag (flagged, not excluded) | 683 |
| Train (folds 1-8) | 17,084 records |
| Validation (fold 9) | 2,146 records |
| Test (fold 10) | 2,158 records |
| Class positives: `NORM` / `MI` / `STTC` / `CD` / `HYP` | 9,514 / 5,469 / 5,235 / 4,898 / 2,649 |

The class positives add up to more than the record count because one ECG can have several classes. The data analysis is in [docs/eda/EDA_FINDINGS.md](docs/eda/EDA_FINDINGS.md).

## Processed data contract

| File | Shape | Dtype | Content |
| --- | --- | --- | --- |
| `<split>_X_raw.npy` | `(N, 12, 1000)` | `float32` | Unfiltered signal in mV |
| `<split>_X_filt.npy` | `(N, 12, 1000)` | `float32` | Butterworth band-pass 0.5-40 Hz, order 3, zero-phase, in mV |
| `<split>_y.npy` | `(N, 5)` | `uint8` | Binary labels in `SUPERCLASSES` order |
| `<split>_meta.csv` | `N` rows | CSV | `row_index`, `ecg_id`, `patient_id`, `strat_fold`, `age`, `age_over_89`, `sex`, the five class columns, `has_<annotation>` columns and QC columns |
| `norm_stats_<variant>.json` | 12 means, 12 stds | JSON | Per-lead statistics fitted on train only |
| `manifest.json` | - | JSON | `config_hash`, raw CSV and upstream SHA256, file SHA256 with shape and dtype, split counts, exclusion counts, versions |

Rules:

- `<split>` is `train`, `val` or `test`. Folds 1-8 are train, fold 9 is val and fold 10 is test.
- Lead order is `LEADS`: `I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6`. Class order is `SUPERCLASSES`: `NORM, MI, STTC, CD, HYP`.
- Rows are sorted by `ecg_id`. Row `i` of every array of a split belongs to the ECG with `row_index` `i` in `<split>_meta.csv`.
- The arrays store mV. They are not normalized on disk.
- `PTBXLDataset` applies a per-lead z-score at load time with the train statistics of the same variant (`norm_stats_<variant>.json`). Validation and test reuse the train statistics.
- `raw` is the main model input. `filt` exists to measure the effect of filtering (D3). Select the variant with `training.signal_variant` or the `variant` argument.

## Stages 05-13

Each stage takes `--run-dir`, except stage 05, which creates the run directory. All paths below are relative to `artifacts/runs/<run>/`. `--data-config` defaults to `configs/data.yaml` and `--device` defaults to `cpu` for stages 06-08, 11 and 12. The full contracts are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### 05 Train

```powershell
python scripts/05_train.py --data-config configs/data.yaml --train-config configs/train.yaml
```

- Options: `--run-name <name>` sets the run directory name. `--max-batches <n>` caps the batches per epoch for smoke tests. The default name is `<YYYYmmdd-HHMMSS>_<model name in lowercase>`.
- Config keys: all of `model.*` and `training.*` in `configs/train.yaml`.
- Behavior: AdamW, `BCEWithLogitsLoss`, `ReduceLROnPlateau` on validation macro AUROC, and early stopping after `training.early_stopping_patience` epochs without improvement.
- Outputs: `config.yaml` (original YAML, effective settings and data config hash), `checkpoints/best.pt`, `checkpoints/last.pt`, `history.csv`.

### 06 Evaluate

```powershell
python scripts/06_evaluate.py --run-dir artifacts/runs/<run> --splits val test
```

- Options: `--splits` (default `val test`), `--device`.
- Config keys: none. The checkpoint carries the model, the signal variant and the data config hash.
- Behavior: selects one threshold per class on val from the grid 0.05, 0.10, ..., 0.95 by maximum F1. Ties go to the threshold closest to 0.5, then to the lower one. Thresholds always come from val, whatever `--splits` contains.
- Outputs: `thresholds.json`, `predictions/<split>.csv`, `metrics/<split>.json`.

### 07 Explain

```powershell
python scripts/07_explain.py --run-dir artifacts/runs/<run> --explain-config configs/explain.yaml
```

- Options: `--split val|test` (default `xai.target_split`), `--device`.
- Config keys: `xai.method`, `xai.baseline`, `xai.n_steps`, `xai.internal_batch_size`, `xai.target_split`, `xai.max_ecgs`, `xai.n_figures_per_class`, `xai.color_percentile`, `xai.seed`.
- Behavior: computes Integrated Gradients for each class logit of each ECG in the split. It draws heatmaps for the `xai.n_figures_per_class` ECGs with the highest probability per class.
- Outputs: `attributions/<split>/<ecg_id>_<class>.npy` (`float32 (12, 1000)`), `attributions/<split>/index.csv`, `attributions/<split>/index.json`, `figures/<split>_<ecg_id>_<class>.png` (class name in lowercase).

### 08 Verify explanations

```powershell
python scripts/08_verify_explanations.py --run-dir artifacts/runs/<run> --explain-config configs/explain.yaml
```

- Options: `--split val|test` (default `xai.target_split`), `--device`.
- Config keys: `xai.seed`, `xai.target_split`, `xai.occlusion.window_size`, `xai.occlusion.step_size`, `xai.occlusion.n_verification_samples`.
- Behavior: samples up to `xai.occlusion.n_verification_samples` indexed (ECG, class) pairs whose probability reaches the class threshold. For each pair it sets the highest-attribution window and a random non-overlapping control window to the train mean, and records both probability drops. A one-sided Wilcoxon test compares the per-patient mean differences when at least 10 patients are present.
- Outputs: `xai_verification/<split>_occlusion.csv`, `xai_verification/<split>_summary.json`.

### 09 Error analysis

```powershell
python scripts/09_error_analysis.py --run-dir artifacts/runs/<run> --split test --top-k 10
```

- Options: `--split` (default `test`), `--top-k` (default 10).
- Config keys: none. The stage reads `thresholds.json`, `predictions/<split>.csv` and `<split>_meta.csv`.
- Behavior: lists every false positive and false negative, computes metrics per sex, age band and QC flag group, and ranks review cases.
- Outputs: `error_analysis/<split>_errors.csv`, `error_analysis/<split>_subgroups.csv`, `error_analysis/<split>_review_cases.csv`, `error_analysis/<split>_summary.json`.

### 10 Attribution atlas

```powershell
python scripts/10_attribution_atlas.py --run-dir artifacts/runs/<run> --explain-config configs/explain.yaml
```

- Options: `--split val|test` (default `xai.target_split`). There is no `--device` option because the atlas does not run a model forward pass.
- Config keys: `xai.seed`, `xai.target_split`.
- Inputs: `checkpoints/best.pt` (hashed and loaded on CPU), `thresholds.json`, `predictions/<split>.csv`, the stage 07 `index.csv`, `index.json` and attribution arrays, the processed split and its `manifest.json`.
- Behavior: the `predicted` cohort includes each indexed ECG and class whose index probability reaches its class threshold. The `true_positive` cohort includes those pairs with true label 1. The atlas measures positive IG only and gives each patient equal weight by averaging within patients first.
  - The fixed R-relative windows in milliseconds are P `[-250, -120)`, PR `[-120, -50)`, QRS `[-50, 60)`, ST `[60, 180)` and T `[180, 400)`. Each window includes its start and excludes its end. Overlaps between beats use priority QRS > ST > PR > T > P. Remaining samples are `other`. These windows do not delineate individual waves.
  - Lead x window cells use pairs with positive IG mass and at least 3 detected beats. Beat profiles use pairs with positive IG mass inside complete beat windows.
  - Enrichment divides the patient-mean window share by the patient-mean window time fraction. A patient bootstrap gives a confidence interval when at least 10 patients qualify and the window has nonzero time.
  - Both figures show the `true_positive` cohort. Their captions flag partial coverage when stage 07 used `xai.max_ecgs` to index only part of the split.
- Outputs: `xai_atlas/<split>_pairs.csv`, `xai_atlas/<split>_cells.csv`, `xai_atlas/<split>_beat_profile.csv`, `xai_atlas/<split>_atlas.png`, `xai_atlas/<split>_beat.png`, `xai_atlas/<split>_summary.json`.

### 11 Window occlusion

```powershell
python scripts/11_window_occlusion.py --run-dir artifacts/runs/<run> --explain-config configs/explain.yaml --device cuda
```

- Options: `--split val|test` (default `xai.target_split`), `--device auto|cpu|cuda` (default `cpu`).
- Config keys: `xai.seed`, `xai.target_split`.
- Inputs: the stage 10 summary and pairs CSV, `checkpoints/best.pt`, `thresholds.json`, split predictions, attribution indexes (`index.csv` and `index.json`) and the processed split with its manifest.
- Before running: if the stage 10 summary lacks `outputs.pairs_sha256`, rerun stage 10 for this split in the same run directory.
- Behavior: stage 11 uses true-positive atlas pairs with at least three detected beats and finite IG shares for all six windows and twelve leads. It checks the detected windows and the original class probability against the atlas.
  - For each window, it occludes that window in every beat on all leads using zero and linear-interpolation fills. Five circular shifts of the mask provide time-matched controls. It also zeros each of the 12 leads separately.
  - A logit drop is the original class logit minus the occluded logit. The figure shows `mean_excess_logit`, the patient-weighted mean of the window drop minus the mean control drop. The summary selects `top_window` per fill by `mean_excess_per_time`, which divides each pair’s excess by its masked time fraction before averaging. The class’s `ig_top_window` comes from its largest stage 10 true-positive enrichment mean.
  - Patient bootstrap intervals and one-sided Wilcoxon tests use patient means. Holm adjustment covers the window-excess tests across all classes and both fills. Spearman rank agreement compares IG share with raw `drop_logit` across windows or across leads within each ECG/class pair.
- Outputs: `xai_faithfulness/<split>_window_pairs.csv`, `xai_faithfulness/<split>_window.png`, `xai_faithfulness/<split>_window_summary.json`.

### 12 Sanity check

```powershell
python scripts/12_sanity_check.py --run-dir artifacts/runs/<run> --explain-config configs/explain.yaml --device cuda
```

- Options: `--split val|test` (default `xai.target_split`), `--device auto|cpu|cuda` (default `cpu`).
- Config keys: `xai.seed`, `xai.target_split`, `xai.internal_batch_size`.
- Inputs: the stage 10 summary and pairs CSV, stage 07 attribution arrays, index and sidecar, checkpoint, thresholds, split predictions, and the processed split with its manifest.
- Behavior: stage 12 uses the same eligible true-positive ECG/class pairs as stage 11. A single seeded cascade calls `reset_parameters` on each submodule of the head, then each residual stage in reverse order, then the stem. Earlier resets stay in effect, including BatchNorm running statistics.
  - IG uses the stage 07 baseline, step count and seed. The `trained_recomputed` control uses trained weights with the same float32 settings as the randomized levels (TF32 off).
  - The amplitude reference is the absolute value of the z-scored input. Its enrichment shows what amplitude alone produces in each window.
  - Spearman correlations compare each map with stored IG by sample magnitude (`rho_abs`), signed sample value (`rho_signed`) and positive mass across lead-by-window cells (`rho_cell`). Window enrichment uses the stage 10 patient-weighted ratio of share to time.
- Outputs: `xai_faithfulness/<split>_sanity_pairs.csv`, `xai_faithfulness/<split>_sanity.png`, `xai_faithfulness/<split>_sanity_summary.json`.
- Runtime: about seven IG passes over the eligible pairs for the four-stage ResNet1D. Use a GPU for the full split.

### 13 Noise robustness

```powershell
python scripts/13_noise_robustness.py --run-dir artifacts/runs/<run> --robustness-config configs/robustness.yaml --explain-config configs/explain.yaml --device cuda
```

Stage 13 runs a **synthetic stress test** on the test fold. It adds baseline wander, static or burst noise in mV, or drops leads to 0 mV, before applying the training normalization. It uses the raw checkpoint, validation thresholds, stage 06 test predictions and the processed test waveforms, labels, metadata, normalization stats and manifest.

The stage recomputes clean probabilities in float32 and checks them against the published probabilities within 0.001. It measures classification performance, threshold flips and changes in IG for clean true positives. IG uses a zero baseline and the same class logit for each clean and noisy pair. The quality table compares the original recordings by PTB-XL flag. Those differences are descriptive because the groups have different case mixes. Each bootstrap draw samples patients with replacement and gives all ECGs from each patient the same draw count in both arms.

The run's `robustness/` directory contains `test_conditions.csv`, `test_quality.csv`, `test_attribution_pairs.csv`, `test_robustness.png`, `test_examples.png` and `test_summary.json`. Use the tables and figures only when the summary exists. It records the input hashes, valid bootstrap draws and finite IG counts and quartiles.

Use a GPU for the full run. The default design scores 19 conditions and computes IG for up to 200 ECG/class pairs per condition. The summary records elapsed seconds for each condition in `per_condition_seconds`.

## Interactive viewer

Install the app extra with `python -m pip install -e ".[app]"`. Start the viewer from the repository root.

```powershell
streamlit run app/streamlit_app.py
```

Set `ECGXAI_RUN_DIR` to the stage 05 run directory (default `artifacts/runs/ptbxl_raw_v1`). Set `ECGXAI_DATA_CONFIG` to its data YAML (default `configs/data.yaml`). The run needs stage 06 predictions and thresholds.

- **Predictions.** Select a split and filter ECGs by class and decision status. Select an ECG ID to see all five probabilities, thresholds, decisions, reference labels and TP/FP/FN/TN results.
- **12-lead ECG.** Read the signal in mV. Use the time slider to zoom. Select a class and turn on **Show heatmap** to overlay its stage 07 IG map. For an unindexed ECG, the viewer computes IG on the selected device (CPU by default). It uses `explain.yaml` beside the data YAML when present, otherwise `configs/explain.yaml`.
- **Window evidence.** Read the true-positive cohort results for the selected split and class. Stage 10 gives enrichment, its 95% interval and the share ratio to NORM. Stage 11 gives excess logit drop and the Holm test for each fill. Stage 12 gives enrichment after stem randomization. A window is **confirmed by occlusion** only when both fills have positive excess and Holm-adjusted p < 0.05. Missing results leave empty cells with a reason.

## Configuration reference

Configuration paths are relative to the repository root.

### configs/data.yaml

| Key | Meaning |
| --- | --- |
| `dataset_version` | PTB-XL release, `1.0.3` |
| `raw_dir` | Directory for the verified source files |
| `processed_dir` | Versioned output directory for steps 01-04 |
| `sampling_rate` | Sampling rate in Hz (100) |
| `n_samples` | Samples per lead (1000) |
| `leads` | Lead order; must equal `LEADS` |
| `superclasses` | Class order; must equal `SUPERCLASSES` |
| `folds.train`, `folds.val`, `folds.test` | `strat_fold` values per split; together they must cover folds 1-10 once |
| `min_likelihood` | Label likelihood cut-off; must be 0 (D1) |
| `report_likelihood_thresholds` | Extra likelihood thresholds used only for counts in `label_report.json` |
| `download.base_urls` | Ordered HTTPS mirrors |
| `download.checksums_sha256` | Pinned SHA256 of `SHA256SUMS.txt` |
| `download.workers` | Parallel downloads |
| `download.attempts` | Attempts per mirror |
| `audit.workers` | Parallel readers in step 02 |
| `qc.flat_std_mv` | A lead with a standard deviation below this value (mV) is flat |
| `qc.extreme_abs_mv` | A lead with an absolute value above this value (mV) is extreme |
| `qc.high_var_factor` | A lead with a standard deviation above this factor times the median lead standard deviation has high variance |
| `qc.plateau_min_samples` | Minimum run length at the lead minimum or maximum that counts as a plateau |
| `filter.type` | Must be `bandpass` |
| `filter.low_hz`, `filter.high_hz` | Pass band in Hz |
| `filter.order` | Butterworth order |
| `filter.zero_phase` | Must be `true` (`sosfiltfilt`) |
| `normalization.scope` | Must be `per_lead` |
| `normalization.fit_split` | Must be `train` |
| `normalization.std_floor` | Lower bound for each lead standard deviation |

### configs/train.yaml

| Key | Meaning |
| --- | --- |
| `model.name` | Registered model name; only `ResNet1D` |
| `model.in_channels` | Input leads; must be 12 |
| `model.base_filters` | Channel width of the first stage; each later stage doubles it |
| `model.kernel_size` | Kernel size of the stem convolution |
| `model.stride` | Stride of the stem convolution |
| `model.num_classes` | Output logits; must be 5 |
| `model.dropout` | Dropout before the final linear layer |
| `model.blocks_per_stage` | Residual blocks in each of the four stages |
| `training.batch_size` | ECGs per batch |
| `training.epochs` | Maximum epochs |
| `training.learning_rate` | AdamW learning rate |
| `training.weight_decay` | AdamW weight decay |
| `training.loss` | Must be `BCEWithLogitsLoss` |
| `training.seed` | Seed for all libraries and the train shuffle |
| `training.device` | `auto`, `cuda` or `cpu` |
| `training.output_dir` | Parent directory of run directories |
| `training.signal_variant` | `raw` or `filt` |
| `training.num_workers` | DataLoader worker processes |
| `training.monitor` | Must be `val_macro_auroc` |
| `training.early_stopping_patience` | Epochs without improvement before training stops |
| `training.lr_scheduler.name` | Must be `reduce_on_plateau` |
| `training.lr_scheduler.factor` | Learning rate multiplier on a plateau |
| `training.lr_scheduler.patience` | Epochs without improvement before the learning rate drops |

### configs/explain.yaml

| Key | Meaning |
| --- | --- |
| `xai.method` | Must be `IntegratedGradients` |
| `xai.baseline` | `zeros` (the train mean in z-score space) or `gaussian` (N(0, 0.1) per ECG) |
| `xai.n_steps` | Integration steps |
| `xai.internal_batch_size` | Batch size inside Captum; `null` means one batch |
| `xai.target_split` | Default split for stages 07, 08, 10, 11 and 12 (`val` or `test`) |
| `xai.max_ecgs` | Explain only the first N ECGs by `ecg_id`; `null` explains all |
| `xai.n_figures_per_class` | Heatmaps per class |
| `xai.color_percentile` | Percentile of absolute attribution that sets the heatmap color limit |
| `xai.seed` | Seed for the gaussian baseline, occlusion sampling, patient bootstrap and stage 12 parameter randomization. Stages 08, 10, 11 and 12 must use the stage 07 value |
| `xai.occlusion.window_size` | Occlusion window in samples |
| `xai.occlusion.step_size` | Step between window starts in samples |
| `xai.occlusion.n_verification_samples` | Maximum (ECG, class) pairs per occlusion check |

## Testing and CI

```powershell
python -m pip install -e ".[all]"
ruff check .
python -m pytest -q
```

- The tests use small synthetic datasets. They need no network and no real data.
- Ruff settings are in `pyproject.toml`: line length 110, target Python 3.10, rules `E`, `F`, `W`, `I`, `UP`, `B`, notebooks excluded.
- CI (`.github/workflows/ci.yml`) runs on pushes and pull requests to `main` and `develop`. It uses Python 3.10 and 3.12, installs `.[app,dev]` with the CPU build of PyTorch, and runs `ruff check .` and `pytest -q`.

## Reproducibility

- **SHA256 pin.** `download.checksums_sha256` pins `SHA256SUMS.txt`. Every downloaded file must match its SHA256 in that manifest. `.gitattributes` sets `data/** -text` so Git never changes line endings under `data/`.
- **Seeds.** `training.seed` seeds Python, NumPy, PyTorch and the train shuffle. `xai.seed` seeds the gaussian baseline, the occlusion sampling and control windows, the patient bootstrap in stages 10–12 and the parameter cascade in stage 12.
- **Config hash.** `manifest.json` stores `config_hash`, a SHA256 of the validated data config. Stage 05 copies it into every checkpoint as `data_config_hash`. Stages 06, 07, 08, 10, 11, 12 and 13 refuse processed data with a different hash.
- **Versioned processed directory.** A changed data decision gets a new `ptbxl_100hz_vN` directory. Step 03 refuses to rebuild over a changed configuration unless you pass `--force`.
- **Exclusive run directories.** Stage 05 creates a new run directory and fails if it exists. Stages 06-13 write only into an existing run directory.
- **Provenance.** `thresholds.json`, `attributions/<split>/index.json` and `xai_verification/<split>_summary.json` record the checkpoint SHA256. Later stages reject stale files. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Branching workflow

```mermaid
gitGraph
    commit id: "initial"
    branch develop
    checkout develop
    commit id: "data pipeline"
    branch "feat/example"
    checkout "feat/example"
    commit id: "add feature"
    commit id: "add tests"
    checkout develop
    merge "feat/example"
    checkout main
    merge develop
```

- `main` is protected. Nobody pushes to it directly.
- `develop` is the team base branch.
- Create `feat/<topic>`, `fix/<topic>` or `docs/<topic>` from `develop` and open a pull request into `develop`.

Details are in [CONTRIBUTING.md](CONTRIBUTING.md) and decision D6 in [docs/DATA_DECISIONS.md](docs/DATA_DECISIONS.md).

## Limitations and ethics

- This is research code. Do not use it for clinical decisions.
- An attribution shows which inputs moved the model output. It is not clinical evidence and does not prove that a disease sign is present.
- The occlusion test checks one simple relation between attributions and model output. It does not validate the full heatmap.
- Labels come from PTB-XL annotations, not from confirmed clinical diagnoses. Decision D1 counts a class as positive even when its SCP likelihood is 0, so some positives are uncertain.
- Quality annotations are incomplete. An ECG without a QC flag can still contain noise.
- The reported results come from one training run with seed 42, without repeated seeds. Classification metrics on the clean test fold have no confidence intervals.

## Citation and license

PTB-XL is distributed under the license in `data/raw/ptb-xl-1.0.3/LICENSE.txt` (downloaded by step 00): "Creative Commons Attribution 4.0 International Public License". Cite the dataset and the benchmark when you use this work:

- Wagner et al., 2020. "PTB-XL, a large publicly available electrocardiography dataset". Scientific Data.
- Strodthoff et al., 2021. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL". IEEE Journal of Biomedical and Health Informatics.

A summary of the benchmark is in [docs/references/ptbxl_benchmark_report.md](docs/references/ptbxl_benchmark_report.md). The code in this repository is under the MIT License. See [LICENSE](LICENSE). The MIT License does not apply to PTB-XL data. The data stays under CC BY 4.0 and is not stored in this repository.
