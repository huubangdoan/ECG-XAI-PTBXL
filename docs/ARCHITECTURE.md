# Architecture

This document describes the contracts between the pipeline stages. Every name, path and key below comes from the code in `src/ecgxai/`. The data decisions behind the contracts are in [DATA_DECISIONS.md](DATA_DECISIONS.md). The project plan is in [PROJECT_PROPOSAL.md](PROJECT_PROPOSAL.md).

## Stage contracts

Data stages write to `processed_dir` (`data/processed/ptbxl_100hz_v1/` by default). Stages 05-13 write to one run directory `artifacts/runs/<run>/`. `N` is the number of records in a split. `<split>` is `train`, `val` or `test`.

| Stage | Script | Module | Config | Inputs | Outputs (path, shape, dtype) |
| --- | --- | --- | --- | --- | --- |
| 00 download | `scripts/00_download_data.py` | `ecgxai.data.download` | `dataset_version`, `raw_dir`, `sampling_rate`, `download.*` | PhysioNet mirrors or `--source-dir` | `data/raw/ptb-xl-1.0.3/SHA256SUMS.txt`, metadata files and `records100/` (WFDB `.hea` and `.dat`), bytes checked by SHA256 |
| 01 metadata | `scripts/01_build_metadata.py` | `ecgxai.data.metadata`, `ecgxai.data.labels` | `superclasses`, `folds.*`, `min_likelihood`, `report_likelihood_thresholds` | `SHA256SUMS.txt`, `ptbxl_database.csv`, `scp_statements.csv` | `master_metadata.csv` (21,799 rows, one per `ecg_id`), `label_report.json` |
| 02 audit | `scripts/02_audit_signals.py` | `ecgxai.data.audit`, `ecgxai.data.signals`, `ecgxai.data.qc` | `sampling_rate`, `n_samples`, `leads`, `qc.*`, `audit.workers` | `master_metadata.csv`, `records100/` | `qc_report.csv` (one row per `ecg_id`: `status` `ok` or `excluded`, `reason`, QC columns) |
| 03 arrays | `scripts/03_build_arrays.py` | `ecgxai.data.arrays`, `ecgxai.data.filters`, `ecgxai.data.normalize`, `ecgxai.data.splits` | `filter.*`, `normalization.*`, `folds.*` | `master_metadata.csv`, `qc_report.csv`, `records100/`, raw CSVs | `<split>_X_raw.npy` and `<split>_X_filt.npy` `(N, 12, 1000)` `float32` mV; `<split>_y.npy` `(N, 5)` `uint8`; `<split>_meta.csv`; `norm_stats_raw.json`, `norm_stats_filt.json`; `manifest.json` |
| 04 verify | `scripts/04_verify_dataset.py` | `ecgxai.data.verify`, `ecgxai.data.dataset_card` | whole `configs/data.yaml` | all step 01-03 outputs, raw CSVs | `verify_report.json` (12 checks, `n_failed`), `DATASET_CARD.md` |
| 05 train | `scripts/05_train.py` | `ecgxai.training.trainer`, `ecgxai.models.resnet1d` | `model.*`, `training.*` | split arrays, `norm_stats_<variant>.json`, `manifest.json` | `config.yaml`; `checkpoints/best.pt` and `checkpoints/last.pt` (`torch.save` dict; later stages load it with `weights_only=True`); `history.csv` |
| 06 evaluate | `scripts/06_evaluate.py` | `ecgxai.evaluation.evaluate`, `ecgxai.evaluation.thresholds`, `ecgxai.evaluation.predict` | none (checkpoint) | `checkpoints/best.pt`, processed splits | `thresholds.json`; `predictions/<split>.csv` (`ecg_id`, `true_<class>`, `prob_<class>`, `pred_<class>`); `metrics/<split>.json` |
| 07 explain | `scripts/07_explain.py` | `ecgxai.explainability.explain`, `ecgxai.explainability.integrated_gradients`, `ecgxai.visualization.heatmap` | `xai.*` except `xai.occlusion.*` | `checkpoints/best.pt`, processed split | `attributions/<split>/<ecg_id>_<class>.npy` `(12, 1000)` `float32`; `attributions/<split>/index.csv`; `attributions/<split>/index.json`; `figures/<split>_<ecg_id>_<class>.png` |
| 08 verify explanations | `scripts/08_verify_explanations.py` | `ecgxai.explainability.occlusion` | `xai.seed`, `xai.target_split`, `xai.occlusion.*` | `thresholds.json`, stage 07 index and attributions, processed split | `xai_verification/<split>_occlusion.csv`; `xai_verification/<split>_summary.json` |
| 09 error analysis | `scripts/09_error_analysis.py` | `ecgxai.evaluation.error_analysis` | none | `thresholds.json`, `predictions/<split>.csv`, `<split>_meta.csv` | `error_analysis/<split>_errors.csv`, `error_analysis/<split>_subgroups.csv`, `error_analysis/<split>_review_cases.csv`, `error_analysis/<split>_summary.json` |
| 10 attribution atlas | `scripts/10_attribution_atlas.py` | `ecgxai.explainability.atlas` | `xai.seed`, `xai.target_split` | `checkpoints/best.pt`, `thresholds.json`, `predictions/<split>.csv`, `attributions/<split>/index.csv`, `attributions/<split>/index.json`, attribution arrays, processed split and `manifest.json` | `xai_atlas/<split>_pairs.csv`, `xai_atlas/<split>_cells.csv`, `xai_atlas/<split>_beat_profile.csv`, `xai_atlas/<split>_atlas.png`, `xai_atlas/<split>_beat.png`, `xai_atlas/<split>_summary.json` |
| 11 window occlusion | `scripts/11_window_occlusion.py` | `ecgxai.explainability.window_occlusion` | `xai.seed`, `xai.target_split` | Stage 10 summary and pairs CSV, checkpoint, thresholds, split predictions, attribution index and sidecar, processed split and manifest | `xai_faithfulness/<split>_window_pairs.csv` (24 rows per eligible pair), `xai_faithfulness/<split>_window.png`, `xai_faithfulness/<split>_window_summary.json` |
| 12 sanity check | `scripts/12_sanity_check.py` | `ecgxai.explainability.sanity` | `xai.target_split`, `xai.seed`, `xai.internal_batch_size` | Stage 10 summary and pairs CSV, checkpoint, thresholds, split predictions, stage 07 attribution arrays, index and sidecar, processed split and manifest | `xai_faithfulness/<split>_sanity_pairs.csv` (one row per eligible pair and reference), `xai_faithfulness/<split>_sanity.png`, `xai_faithfulness/<split>_sanity_summary.json` |
| 13 noise robustness | `scripts/13_noise_robustness.py` | `ecgxai.evaluation.robustness` | `robustness.*`, IG settings from `explain.yaml` | Raw checkpoint, thresholds, test predictions, test waveforms, labels, metadata, normalization stats and manifest | `robustness/test_conditions.csv`, `test_quality.csv`, `test_attribution_pairs.csv`, `test_robustness.png`, `test_examples.png`, `test_summary.json` in the same directory |

Model input and output: `ecgxai.models` maps z-scored `float32` ECGs `(B, 12, 1000)` to logits `(B, 5)` in `SUPERCLASSES` order. Probabilities are `sigmoid(logits)`.

`src/ecgxai/app/` reads the checkpoint, stage 06 decisions and indexed IG maps. It loads waveform samples in mV and normalizes them for live IG. It reads stage 10–12 results for the selected split to build the class evidence card. `app/` contains the Streamlit entry point, controls, figure and tables. Start it with `streamlit run app/streamlit_app.py`.

## Run directory layout

`ecgxai.artifacts.RunPaths` defines every path inside a run. `create_run()` reserves the run root and creates the directories. `open_run()` opens an existing run for stages 06-13.

```text
artifacts/runs/<run>/
├── config.yaml                    # stage 05: source YAML, effective settings, data config hash
├── history.csv                    # stage 05: one row per epoch
├── thresholds.json                # stage 06: per-class thresholds selected on val
├── checkpoints/
│   ├── best.pt                    # stage 05: best val_macro_auroc
│   └── last.pt                    # stage 05: latest epoch
├── predictions/<split>.csv        # stage 06
├── metrics/<split>.json           # stage 06
├── attributions/<split>/
│   ├── <ecg_id>_<class>.npy       # stage 07: 5-digit ecg_id, class in upper case
│   ├── index.csv                  # stage 07: ecg_id, class, prob, convergence_delta, path
│   └── index.json                 # stage 07: identity sidecar
├── figures/<split>_<ecg_id>_<class>.png  # stage 07: 5-digit ecg_id, class in lower case
├── xai_verification/
│   ├── <split>_occlusion.csv      # stage 08: one row per occluded pair
│   └── <split>_summary.json       # stage 08: provenance and statistics
├── xai_atlas/
│   ├── <split>_pairs.csv          # stage 10
│   ├── <split>_cells.csv          # stage 10
│   ├── <split>_beat_profile.csv   # stage 10
│   ├── <split>_atlas.png          # stage 10
│   ├── <split>_beat.png           # stage 10
│   └── <split>_summary.json       # stage 10
├── xai_faithfulness/
│   ├── <split>_window_pairs.csv   # stage 11
│   ├── <split>_window.png         # stage 11
│   ├── <split>_window_summary.json # stage 11
│   ├── <split>_sanity_pairs.csv   # stage 12
│   ├── <split>_sanity.png         # stage 12
│   └── <split>_sanity_summary.json # stage 12
├── robustness/                    # stage 13 test-fold tables, figures and summary
└── error_analysis/
    ├── <split>_errors.csv         # stage 09
    ├── <split>_subgroups.csv      # stage 09
    ├── <split>_review_cases.csv   # stage 09
    └── <split>_summary.json       # stage 09
```

Run and figure names must match `[a-z0-9][a-z0-9._-]{0,63}`, must not end with `.` and must not be a reserved Windows device name. The default run name is `<YYYYmmdd-HHMMSS>_<model name in lowercase>`.

## Frozen rules

These rules hold for every change. To change one, follow "How to change a contract" below.

1. **Class order.** `SUPERCLASSES` in `ecgxai.config` is `NORM, MI, STTC, CD, HYP`. Labels, logits, thresholds and reports use this order. `configs/data.yaml` must repeat it, and checkpoints must store it.
2. **Lead order.** `LEADS` in `ecgxai.config` is `I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6`. Arrays, attributions and heatmaps use this order.
3. **Versioned processed directory.** `processed_dir` names a version, for example `ptbxl_100hz_v1`. A changed data decision never overwrites an existing version. It gets a new `ptbxl_100hz_vN` directory. `--force` rebuilds the current version in place. Use it only to repair a build with unchanged decisions.
4. **Test split.** Stages 06, 09 and 13 use the test split for final reporting. Stages 07, 08, 10, 11 and 12 accept `--split test` for the final report. Never select a threshold, a hyperparameter or a checkpoint on test.
5. **Thresholds.** Stage 06 fits thresholds on val only (`SOURCE_SPLIT` in `ecgxai.evaluation.thresholds`).
6. **Attribution target.** Integrated Gradients explains the pre-sigmoid class logit (`TARGET` in `ecgxai.explainability.explain` is `logit`), not the probability.
7. **Run directories.** `create_run()` fails if the run directory exists. A run directory is never reused for a new training run.

## Artifact provenance contracts

### thresholds.json (stage 06)

- Keys are exactly `THRESHOLDS_KEYS`: `source_split`, `grid`, `checkpoint_sha256`, `thresholds`.
- `source_split` is `val`. `checkpoint_sha256` is the SHA256 of `checkpoints/best.pt` at stage 06 time.
- `read_thresholds()` rejects a file with other keys or a different checkpoint SHA256 with the message "rerun stage 06 (evaluate)". Stages 08, 09, 10 and 13 read thresholds through it.

### attributions/<split>/index.json (stage 07)

- The sidecar keys are exactly `IDENTITY_KEYS`: `checkpoint_sha256`, `data_config_hash`, `signal_variant`, `target`, `baseline`, `n_steps`, `seed`, `ecg_ids`.
- `read_attribution_index()` compares `checkpoint_sha256`, `data_config_hash`, `signal_variant` and `target` with the current checkpoint. A mismatch asks you to rerun stage 07.
- `index.csv` must have the columns `INDEX_COLUMNS`, cover all five classes for every ECG in `ecg_ids`, and list the expected attribution paths. Stage 08 uses only the files that the index lists.

### xai_verification/<split>_summary.json (stage 08)

- The keys are `PROVENANCE_KEYS` followed by `STATISTIC_KEYS`, both from `ecgxai.explainability.occlusion`.
- `PROVENANCE_KEYS`: `checkpoint_sha256`, `data_config_hash`, `signal_variant`, `baseline`, `n_steps`, `seed`, `window_size`, `step_size`.
- `STATISTIC_KEYS`: `n_pairs`, `n_patients`, `mean_drop_high`, `mean_drop_control`, `frac_high_gt_control`, `wilcoxon_statistic`, `wilcoxon_p`, `wilcoxon_note`.
- Stage 08 refuses an `xai.seed` that differs from the stage 07 `seed` in `index.json`.
- Stage 08 needs `thresholds.json`. Without it, the stage stops and asks you to run stage 06 first.

### xai_atlas/<split>_summary.json (stage 10)

- The summary records the checkpoint and input fingerprints, window definitions, coverage, beat detection and cohort estimates. `outputs.pairs_sha256` is the SHA256 of the published pairs CSV. Stages 11 and 12 check it before using the table’s IG shares.

### Publish order

Each stage publishes its completion marker after its other outputs.

- **Stage 07** first deletes the split's `index.csv`, `index.json` and heatmaps (`<split>_<5-digit id>_<class>.png`). It also deletes the split's stage 08 `<split>_occlusion.csv` and `<split>_summary.json`, stage 10 `xai_atlas/<split>_summary.json`, stage 11 `xai_faithfulness/<split>_window_summary.json` and stage 12 `xai_faithfulness/<split>_sanity_summary.json`. It then writes the attribution arrays and heatmaps, then `index.json`, and the index CSV last.
- **Stage 08** first runs every check: control-window feasibility, thresholds, data identity, attribution index and seed. A failed check leaves the old outputs unchanged. Then it deletes the old summary and report. It writes `<split>_occlusion.csv`, then `<split>_summary.json` last.
- **Stage 10** first checks the thresholds, checkpoint, data identity, processed manifest hashes, attribution index and seed, split membership, predictions, labels and patient IDs. A failed input check preserves the old outputs. After those checks pass, it deletes the old summary, the split’s stage 11 and 12 summaries and both old atlas PNGs. It reads each indexed signal and selected attribution and checks their shape, dtype and finiteness. A failure here leaves no summary. Any CSV or PNG left without its split's summary may come from an earlier run and must not be used. Stage 10 writes the pairs, cells and beat profile CSVs, then the atlas and beat PNGs, then `<split>_summary.json` last.
- **Stage 11** checks the stage 10 marker, input fingerprints, pairs CSV and split membership. Failed prechecks preserve all three old outputs. It then deletes the old stage 11 summary and PNG. It checks beat counts, window time fractions and original class probabilities while scoring the eligible ECGs. It writes the pairs CSV, the PNG and the summary JSON in that order. A failure before the final write leaves no completion marker.
- **Stage 12** checks the stage 10 marker and hashes, stage 07 IG settings, attribution bytes, eligible ECG windows and probabilities, trained shares and trained enrichment. All input checks preserve the three old outputs on failure. It then deletes the old stage 12 summary and PNG, runs the cascade and writes the pairs CSV, the PNG and the summary last. A later failure leaves no stage 12 summary.
- **Stage 13** checks the raw checkpoint, manifest hashes, thresholds, test IDs, binary labels, quality flags and recomputed clean probabilities before invalidating its summary. It writes three CSVs and two PNGs, then publishes `robustness/test_summary.json` last.
- **Step 03** builds a full generation in a staging directory, replaces the outputs and publishes `manifest.json` last.
- All JSON and CSV files are written by `atomic_write_bytes()`: a temporary file in the same directory, then an atomic replace.

### Data identity

- `manifest.json` stores `config_hash`, the output of `data_config_hash()` in `ecgxai.io_utils`. Stage 05 copies it into each checkpoint as `data_config_hash`.
- `check_data_identity()` in `ecgxai.evaluation.predict` compares the two. Stages 06, 07, 08, 10, 11, 12 and 13 call it and stop on a mismatch.
- The hash covers the resolved absolute `raw_dir` and `processed_dir`, so it is machine-specific (D7).

## Module dependencies

The diagram shows the main imports. Almost every module also imports `ecgxai.config`, and the writers import `ecgxai.io_utils`. These edges are left out.

```mermaid
flowchart LR
    subgraph scripts ["scripts"]
        prep["prepare_data and 00-04"]
        s05["05_train"]
        s0609["06_evaluate and 09_error_analysis"]
        xai_scripts["07_explain, 08_verify_explanations, 10_attribution_atlas, 11_window_occlusion, 12_sanity_check and 13_noise_robustness"]
    end
    subgraph data ["ecgxai.data"]
        prepare["prepare"]
        download["download"]
        metadata["metadata"]
        labels["labels"]
        audit["audit"]
        signals["signals"]
        qc["qc"]
        arrays["arrays"]
        verify["verify"]
        dataset["dataset"]
        normalize["normalize"]
        noise["noise"]
        splits["splits"]
    end
    subgraph core ["shared"]
        artifacts["ecgxai.artifacts"]
        models["ecgxai.models"]
        seed["ecgxai.utils.seed"]
    end
    subgraph training ["ecgxai.training"]
        tcli["cli"]
        trainer["trainer"]
        tconfig["config"]
    end
    subgraph evaluation ["ecgxai.evaluation"]
        ecli["cli"]
        evaluate["evaluate"]
        predict["predict"]
        thresholds["thresholds"]
        metrics["metrics"]
        errors["error_analysis"]
        robustness["robustness"]
    end
    subgraph explainability ["ecgxai.explainability"]
        xcli["cli"]
        xconfig["config"]
        explain["explain"]
        ig["integrated_gradients"]
        occlusion["occlusion"]
        atlas["atlas"]
        windows["window_occlusion"]
        sanity["sanity"]
    end
    heatmap["ecgxai.visualization.heatmap"]
    app["app/streamlit_app.py"] --> viewer["ecgxai.app.viewer"]
    app --> heatmap
    viewer --> predict & thresholds & explain & ig & dataset & artifacts
    prep --> prepare
    prepare --> download & metadata & audit & arrays & verify
    metadata --> labels
    audit --> signals & qc
    arrays --> signals & normalize & splits
    verify --> labels & splits
    s05 --> tcli --> trainer
    trainer --> tconfig & dataset & models & artifacts & metrics & seed
    dataset --> normalize & splits & tconfig & seed
    s0609 --> ecli
    ecli --> evaluate & errors
    evaluate --> predict & thresholds & metrics & artifacts
    predict --> dataset & models
    errors --> thresholds & evaluate & artifacts
    xai_scripts --> xcli
    xcli --> explain & occlusion & atlas & windows & sanity & robustness & xconfig
    robustness --> noise & normalize & predict & thresholds & metrics & atlas & sanity & ig
    sanity --> windows & atlas & explain & ig & predict & evaluate & dataset & artifacts
    windows --> atlas & explain & occlusion & evaluate & predict & dataset & artifacts
    atlas --> explain & occlusion & evaluate & thresholds & predict & dataset & artifacts
    explain --> ig & predict & heatmap & dataset & artifacts
    occlusion --> explain & thresholds & predict & artifacts
```

## How to change a contract

A contract is a name, order, shape, dtype, key set, file name or rule in this document. A new stage that only adds files, or a new summary key, is additive and may be added to an existing run directory without a decision record.

1. **Record the decision.** Add a new decision record (D8, D9, ...) to [DATA_DECISIONS.md](DATA_DECISIONS.md). State the change, the reason and the source. Do not edit an approved decision in place.
2. **Bump the version.** A change to processed data gets a new `ptbxl_100hz_vN` in `processed_dir`. Rebuild with `scripts/prepare_data.py`. Never overwrite the old version. A change to a run artifact needs a new run directory.
3. **Update the tests first.** Change the test that defines the contract in `tests/`, see it fail, and then change the code in `src/ecgxai/`.
4. **Update the docs.** Update this file, `README.md` and the stage docstrings in the same pull request.
