# ECG Model Benchmark on PTB-XL

**Workflow, architectures, labels, and evaluation criteria**  
PTB-XL methods and reference results, 24/10/2026

<!-- page 1 -->

The current waveform notebook evaluates 10 architectures on two tasks: 5 superclass labels (Super 5) and 23 subclass labels (Sub 23). Each task runs separately for 30 epochs on two T4 GPUs with seed 42. This report describes the implementation and reproduces reference tables from the paper. Complete project training results on PTB-XL were unavailable for this report.

1. **ECG waveforms and metadata.** Read 12-lead, 10-second, 500 Hz recordings with WFDB.
2. **Label generation and data splitting.** Use Super 5 or Sub 23. Train on folds 1–8, validate on fold 9, and test on fold 10.
3. **Model input preparation.** Crop, resample, and transform according to each wrapper.
4. **Encoder and classification head.** CNN / Transformer / S4 → pooling → `Linear(K)`.
5. **Training and checkpoint selection.** Train with BCEWithLogits. Select the best checkpoint by validation record-level macro-AUROC.
6. **Record-level inference.** Apply sigmoid to each window's logits and average probabilities by `ecg_id`.
7. **Label prediction and evaluation.** Apply validation thresholds on test data and save metrics, CSV, and NPZ files.

Repeat the workflow for 10 models × 2 tasks = 20 training runs. Each model has an independent Super and Sub run. The workflow has no two-head multi-task model.

| Component | Current setup |
|---|---|
| Input | Waveforms only. The model excludes age and sex. |
| Split | Folds 1–8 for train, 9 for validation, and 10 for test. Check for patient overlap between splits. |
| Output | `K=5` or `K=23` logits. Apply sigmoid independently to each label. |
| Display | Print metrics only after the model completes both Super and Sub. Save detailed logs to a file. |

Implementation sources are `kaggle/ptbxl_runtime.py` and `ptbxl_full_models_super_sub_kaggle_2xt4.ipynb`.

<!-- page 2 -->

## Architectures of the ten models

The table uses the pretraining sample counts and parameter counts from Table 1 of the paper. M means million and k means thousand. Parameter counts refer to the paper's figures. The notebook does not measure trainable parameter counts for this table.

| Name | Backbone | Pretraining | Pretraining samples | Parameters |
|---|---|---|---:|---:|
| ECGFounder | CNN | Supervised | 10.7M | 33.8M |
| ECG-JEPA | Transformer | JEPA | 174k | 87.2M |
| ST-MEM | Transformer | Masked Autoencoder | 174k | 90.3M |
| MERL | CNN | Weak sup., contrastive | 800k | 4.6M |
| ECGFM-KED | CNN | Weak sup., contrastive | 800k | 9.7M |
| HuBERT-ECG | Transformer | MLM | 9.1M | 97.2M |
| ECG-FM | Transformer | MLM+contrastive | 1.5M | 93.9M |
| ECG-CPC | SSM | CPC | 10.7M | 3.8M |
| Net1D | CNN | - | - | 33.8M |
| S4 | SSM | - | - | 2.2M |

Source: Table 1 of the paper.

Supervised training uses existing labels. JEPA predicts representations of masked regions. MAE and MLM learn from masked regions. Contrastive learning brings related representations closer together. CPC predicts the representation of the next signal segment.

- **CNN.** ECGFounder and Net1D use Net1D with residual blocks and grouped convolutions. MERL uses ResNet18 1D. KED uses XResNet1D-101. These filters learn ECG waveform shapes and combinations of features.
- **Transformer.** JEPA divides ECGs into patches and learns relationships between them. ST-MEM uses position and lead embeddings. HuBERT-ECG and ECG-FM use convolutions before the Transformer. For classification, the models take the encoder representation and add a prediction head.
- **SSM.** The repository's ECG-CPC uses a 4-layer CNN followed by a 4-layer causal S4. The S4 baseline uses 4 bidirectional S4 blocks. Both aggregate information over time through a structured hidden state.

The notebook fine-tunes the encoders of 8 foundation models with new linear heads. It trains Net1D and S4 from scratch. It does not run the pretraining losses again. MERL and KED use only their ECG branches for classification.

<!-- page 3 -->

## Prediction labels and how to generate Super and Sub targets

Super uses `diagnostic_class` and Sub uses `diagnostic_subclass` from `scp_statements.csv`. Map only codes with `diagnostic > 0`. These are two levels of the taxonomy. They do not represent random choices or the top 5/top 23 labels.

| Super | Meaning | Subclasses |
|---|---|---|
| NORM | ECG annotated as normal | NORM |
| MI | Myocardial infarction patterns | AMI, IMI, LMI, PMI |
| STTC | ST-segment and T-wave changes | ISCA, ISCI, ISC_, NST_, STTC |
| CD | Conduction disturbances | CLBBB, CRBBB, ILBBB, IRBBB, IVCD, LAFB/LPFB, WPW, \_AVB |
| HYP | Cardiac chamber hypertrophy or overload | LAO/LAE, LVH, RAO/RAE, RVH, SEHYP |

The mapping comes from PTB-XL's `scp_statements.csv`. There are 5 superclasses and 23 subclasses.

### Label generation

1. Read each ECG's SCP keys in `scp_codes`.
2. Map each code to its superclass or subclass using `diagnostic > 0`.
3. Apply `min_count=10` using the repository's counting rule. Verify that there are 5/23 labels.
4. Sort the label names and generate a 0/1 multi-hot vector. Set each label at most once per ECG.
5. Keep records with all-zero vectors without assigning NORM to them automatically.

The current code uses all recorded SCP keys, including those with likelihood 0. It uses likelihood as neither a negative label nor a regression target. The `min_count` rule counts SCP mapping occurrences, which may include multiple mappings from one ECG.

### Label example

For an ECG with the codes 1AVB and LVH, 1AVB maps to subclass `_AVB` and superclass CD. LVH maps to subclass LVH and superclass HYP. The Super target sets CD and HYP. The Sub target sets `_AVB` and LVH.

The code orders Super labels as `[CD, HYP, MI, NORM, STTC]`. The example has vector `[1, 1, 0, 0, 0]`. Both tasks stay multi-label and avoid using softmax or argmax to force a single class.

Use Super to evaluate broad diagnostic groups. Use Sub to evaluate finer distinctions in type or anatomical location. The current benchmark runs both without imposing automatic consistency between the levels.

<!-- page 4 -->

## Metrics and how to apply them

| Metric | What it measures | Current application |
|---|---|---|
| Record-level macro-AUROC | Mean label AUROC, with equal weight for each label. | Primary metric for checkpoint selection on validation and comparison with the paper. |
| Micro-AUROC | AUROC after pooling all ECG–label pairs. | Supplementary metric in `metrics.json`. More common labels have more influence. |
| Macro-AP | Mean Average Precision across eligible labels. | Measures precision–recall performance. It uses Average Precision rather than trapezoidal PR area. |
| Macro-F1 / Micro-F1 | Balance of precision and recall by label (macro) or pooled TP/FP/FN counts (micro). | Computed at threshold 0.5 and with label-specific thresholds selected on validation. |
| Macro precision / recall | Proportion of positive predictions that are correct and proportion of positive labels recovered. | Helps interpret false alarms and missed positives after thresholding. |
| Hamming loss | Proportion of incorrect ECG–label decisions. Lower is better. | Counts errors at each position of the multi-label vector. |
| Exact match | Proportion of ECGs with an entirely correct predicted label vector. | A strict record-level criterion distinct from per-label accuracy. |
| BCEWithLogits loss | Training loss on logits and 0/1 label vectors. | Tracks convergence. AUROC ranks final results. |

### Evaluation order

Training uses random crops and BCEWithLogitsLoss. Validation and test use non-overlapping windows configured per model and discard short remainders. Apply sigmoid to each window's logits and average probabilities by `ecg_id` before calculating record-level macro-AUROC.

Use validation fold 9 to choose the best checkpoint. After loading that checkpoint, select each label's threshold to maximize validation F1. Use 0.5 for labels without both classes. Keep these thresholds fixed when scoring test fold 10. Also save metrics at a common threshold of 0.5.

AUROC requires no threshold. F1, precision, recall, Hamming loss, and exact match require thresholds. In the multi-label code, `accuracy_score` calculates exact match at the record level.

AUROC and macro-AP currently aggregate only validation or test labels with both positive and negative examples. `metrics.json` saves `valid_auc_classes`. The current runtime does not export specificity, calibration, or confidence intervals.

<!-- page 5 -->

## PTB-XL reference benchmark

This table reproduces the fine-tuning results with a linear head from Table 3. Values represent record-level macro-AUROC, a metric distinct from accuracy. Higher is better. All is included for reference because the current notebook does not train that task.

| Model | Super 5 | Sub 23 | All 71 |
|---|---:|---:|---:|
| ECGFounder | **0.935** | **0.943** | 0.934 |
| ECG-JEPA | 0.921 | 0.935 | 0.940 |
| ST-MEM | 0.901 | 0.916 | 0.908 |
| MERL | 0.930 | 0.937 | 0.925 |
| ECGFM-KED | 0.905 | 0.908 | 0.889 |
| HuBERT-ECG | 0.908 | 0.918 | 0.915 |
| ECG-FM | 0.916 | 0.932 | 0.927 |
| ECG-CPC | 0.934 | 0.940 | **0.949** |
| Net1D | 0.924 | 0.926 | 0.929 |
| S4 | 0.932 | 0.938 | 0.941 |

Source: Table 3, arXiv 2509.25095v2, 04/03/2026. Bold marks the maximum in each column. The table omits the paper's statistical significance markers.

### Using the table to report new results

The paper used 100 epochs. The notebook uses 30 epochs and seed 42, and it selects the best checkpoint within those 30 epochs. The current configuration is a shorter benchmark and does not reproduce all of the paper's conditions.

Put the paper and project results in separate columns. Add project scores only after obtaining valid `metrics.json` files. Before attributing differences, check epoch counts, initial checkpoints, crop settings, sampling rates, leads, dataset versions, head settings, and window aggregation.

A score higher by a few thousandths is insufficient evidence of a reliable difference. Examine variation across seeds and confidence intervals. Keep the test set out of hyperparameter selection.

<!-- page 6 -->

## Next steps

1. **Complete the 30-epoch milestone.** Finish all 20 runs. Check for 20 `metrics.json` files and the associated `best.pt`, `thresholds.json`, and prediction files. Report failed runs.
2. **Build the project results table.** Summarize macro-AUROC, macro-AP, F1, best epoch, measured runtime, and total and trainable parameter counts. Keep the paper's results in a separate column.
3. **Inspect individual labels.** Plot ROC and PR curves and a 2×2 confusion matrix for each label. Analyze FN/FP, prevalence, and cases where NORM appears with an abnormality label.
4. **Increase reliability.** Select 2–3 candidates based on validation and compute cost. If the budget allows, train for longer with more seeds and use a `patient_id` bootstrap to estimate confidence intervals.
5. **Test hierarchical classification.** Use one encoder with two heads for the 5/23 labels and a Sub-to-Super mapping matrix. Compare with the current 20 independent runs. This is a proposed experiment.
6. **Match any extension to the objective.** Predicting future cardiovascular risk requires follow-up data, outcomes, and explicit time points. The current PTB-XL diagnostic labels do not define that outcome.

### Sources and checks

1. Benchmarking ECG FMs, arXiv 2509.25095v2, Tables 1 and 3.
2. PTB-XL 1.0.3, `scp_statements.csv` for label mapping.
3. `kaggle/ptbxl_runtime.py` for `make_labels`, `evaluate`, `fit_thresholds`, `label_metrics`, and `train`.
4. `kaggle/build_full_notebook.py` and `ptbxl_full_models.py` for the current configuration and model adapters.

Cross-checked on 24/10/2026. The proposals above have yet to change the training code or existing results. NORM is an ECG annotation. The current task classifies ECG labels and does not estimate the probability of future cardiovascular events.
