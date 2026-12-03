# ECG Analysis Roadmap

## Track A - metadata and labels

Track A covers metadata, labels, and PTB-XL+ features.

| ID | Task | Work | Output | Dependencies |
|---|---|---|---|---|
| A1 | Build the master table | Use one row per `ecg_id` with superclass labels, fold, age, sex, quality flags, and a flag for records without a superclass. | Shared master table and data dictionary. | Step 0 |
| A2 | Metadata EDA | Count records and patients, records per patient, records per class, and labels per record. Examine co-occurrence, label share by split, and age and sex by class. Age 300 means over 89. | Figures, tables, and concise findings. | A1 |
| A3 | Audit feature data | Load the selected PTB-XL+ feature set and join on `ecg_id`. Check feature coverage by ECG, missing values by feature, and units. | Feature coverage report and feature dictionary. | A1 |
| A4 | Feature EDA | Examine distributions overall and by class, implausible values such as extreme heart rates, and highly correlated features that may be redundant. | Figures and a list of problematic features. | A3 |
| A5 | Clean features | Define rules for missing values and outliers and select a short list of key features. Compute any imputation values from the training folds only. | Cleaned feature table and a cleaning log with counts. | A4 |
| A6 | Statistical comparison | Compare each superclass with NORM on key features using a nonparametric test, effect size, and multiple-testing correction. Check whether age differences between classes could explain the results. | Results table and interpretation. | A5 |
| A7 | Tabular baseline model | Train logistic regression and one tree model on the features. Use the same split and metrics as ResNet1D (macro AUROC, AUPRC, F1) and report feature importance. | Baseline scores for the model team. | A5 |
| A8 | Pattern mining | Treat each record as a transaction containing SCP codes, age group, sex, quality flags, discretized features such as wide QRS or tachycardia, and signal flags from Track B. Mine rules, rank by lift, and compare men and women and age groups. | Top rules table and interpretation. | A5, B4 |
| A9 | Write-up | Write chapters on metadata EDA, feature analysis, the baseline, and pattern mining. | Report sections. | All A tasks |

## Track B - signals

Track B covers waveforms, quality, and preprocessing.

| ID | Task | Work | Output | Dependencies |
|---|---|---|---|---|
| B1 | Signal audit | Verify that every 100 Hz file opens. Check shape (1000 × 12), lead order, missing values, flat leads, and clipping. | Audit report and a list of problematic records. | A1 |
| B2 | Signal EDA | Examine amplitude range by lead, overall and by class, and plot one 12-lead example per class. | Figures and findings. | B1 |
| B3 | Quality flag analysis | Report each flag's rate overall, by class, and by split. Examine flag co-occurrence and plot examples of each noise type. State that unflagged records can still contain noise. | Tables, example plots, and findings. | A1 |
| B4 | Per-record signal statistics | For each ECG, compute a noise level, a baseline drift level, a flat-lead flag, and an amplitude outlier flag. Check whether these statistics distinguish flagged and unflagged records. | Statistics table for Track A. | B1, B3 |
| B5 | Preprocessing pipeline | Select and justify a baseline wander filter. Normalize each lead using training-fold statistics and make before-and-after plots. | Pipeline description, parameters, and figures. | B1 |
| B6 | Prepared datasets | Save raw, filtered, and normalized versions of the training, validation, and test sets consistently. Write a short dataset card. | Prepared datasets for the model team and the ablation. | B5 |
| B7 | Cross-check with tabular features | Optionally compare heart rate or another simple waveform measurement with the PTB-XL+ value as a validity check. | Agreement plot and a note. | A3, B1 |
| B8 | Robustness setup | Define types and levels of noise, including baseline wander, static noise, burst noise, and lead dropout. Apply them only to the test set with fixed random seeds and plot examples. | Noisy test sets and a noise protocol. | B6 |
| B9 | Write-up | Write chapters on signal EDA, quality analysis, preprocessing, and the robustness setup. | Report sections. | All B tasks |
