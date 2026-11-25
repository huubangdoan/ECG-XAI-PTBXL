# PTB-XL Data Preparation Decisions

The team approved D1-D6 on 2026-11-25. D7 records how the data config hash behaves across machines. The pipeline downloads the data, builds the metadata, audits the waveforms, builds the arrays and verifies the outputs in steps `00`-`04`. The stage contracts are in [ARCHITECTURE.md](ARCHITECTURE.md).

| ID | Decision and reason | Source |
| --- | --- | --- |
| D1 | One of the five superclasses is positive when `scp_codes` holds at least one code with `diagnostic == 1` and the matching `diagnostic_class`. A code with likelihood 0 can still make a class positive. `label_report.json` also reports the positives at likelihood `>= 30` for comparison with the earlier notebook. | Track A label mapper and config, team EDA rule on likelihood 0, the diagnostic aggregation in the official PhysioNet example (`example_physionet.py`). |
| D2 | Keep every `ecg_id` in `master_metadata.csv` so the table matches the source. A record without a diagnostic superclass gets `included=False` and `exclusion_reason=no_superclass`. | Track A label table and the project traceability requirement. |
| D3 | Use the unfiltered mV signal as the main input. This keeps results comparable with the PTB-XL benchmark of Strodthoff et al. and keeps the noise for robustness research. Build a comparison variant with a Butterworth band-pass filter, 0.5-40 Hz, order 3, zero-phase with `sosfiltfilt`, to measure the effect of filtering. Store both variants in mV and normalize at load time. | Project proposal, PTB-XL benchmark, team decision. |
| D4 | Exclude a waveform only when it cannot be read, breaks the WFDB header contract or holds NaN/inf. Flag flat leads, extreme amplitudes, plateaus or clipping, and high variance in `qc_report.csv` and in each `<split>_meta.csv`. Keep these ECGs, because they hold abnormal waveforms that the research needs. | Project proposal, Track B findings on flat leads and high variance, header checks, and an earlier incident where a bad signal was saved as ok. |
| D5 | Apply a per-lead z-score with 12 means and 12 standard deviations fitted on train folds 1-8. Each variant has its own `norm_stats_<variant>.json`. Train, validation and test all load with the stored train statistics, which prevents leakage. | Track B config and per-lead normalization, patient-split check. |
| D6 | `main` is protected and receives no direct pushes. `develop` is the team base branch. Create work branches `feat/<topic>`, `fix/<topic>` or `docs/<topic>` from `develop` and merge them back into `develop` by pull request. | Team contribution rules, team decision. |
| D7 | The data config hash covers the resolved absolute paths of `raw_dir` and `processed_dir`. Processed data is therefore machine-local. On a new machine, rebuild the processed data with `scripts/prepare_data.py`; do not copy `processed_dir` from another machine. | `data_config_hash()` in `src/ecgxai/io_utils.py`. |

## Data provenance

- Step `00` downloads or copies the exact bytes of PTB-XL 1.0.3 and checks each SHA256 before the file goes into `data/raw/`. The data stays outside Git. A Windows checkout of data that was once stored in Git changed LF to CRLF and so changed the SHA256. `.gitattributes` sets `data/** -text` so Git keeps the bytes under `data/` unchanged.
- Step `01` checks the SHA256 of the manifest and the two source CSVs before it reads them. A `has_<annotation>` column is true when the annotation is not empty after whitespace is removed. An empty cell or NaN means no annotation. Age `300` stays as it is, and `age_over_89` marks this privacy code for ages over 89. Source: Track B analysis of how to read the quality annotations, and team EDA rules.
- Step `02` writes `qc_report.csv` for every ECG. Step `03` puts only rows with `included=True` and `status=ok` into the arrays, and checks that each `patient_id` belongs to exactly one split.
- Step `03` builds all outputs in a staging directory, replaces each output file atomically and publishes `manifest.json` last. The manifest records the SHA256 of the configuration, the source CSVs and the output files. A rebuild after a change to the configuration or a source CSV requires `--force`. Rerun step `02` after a change to the QC settings.
- Step `04` writes `verify_report.json` and `DATASET_CARD.md` after it checks the splits, the checksums, the counts and the train statistics, which it computes again.

## Rejected ideas

Conditional filtering based on the quality flags, as in the 500 Hz notebook (`notebooks/02_signal_preprocessing_500hz.ipynb`), was rejected. Annotations can be missing at inference time, ECGs would be processed differently, and the dataset would lose the noise needed to test model robustness. D3 applies the same processing to every ECG in each variant.
