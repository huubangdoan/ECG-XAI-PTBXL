# Explainable Multi-Label ECG Classification on PTB-XL: Results of the First Full Run

Vietnamese version: [RESULTS.vi.md](RESULTS.vi.md).

## Abstract

We trained a one-dimensional residual network (ResNet1D) on 12-lead, 100 Hz electrocardiograms (ECGs) from PTB-XL 1.0.3 to predict five diagnostic superclasses: NORM, MI, STTC, CD and HYP. We then explained its predictions with Integrated Gradients (IG) and tested the explanations with an occlusion experiment. On the held-out test fold (2,158 ECGs), the model reached a macro AUROC of 0.925, a macro AUPRC of 0.820 and a macro F1 of 0.741, with per-class thresholds chosen on the validation fold only. This performance is comparable to the published PTB-XL benchmark for the same task at 100 Hz. Hypertrophy (HYP) was the weakest class (AUPRC 0.669, F1 0.602). In the occlusion test, masking the 0.5 s window with the highest IG attribution lowered the predicted probability more than masking a random control window of the same size: 0.028 against 0.012 on average, larger in 74 of 100 pairs, with a one-sided Wilcoxon p = 6.6 × 10⁻⁶ over 98 patients. The attributions therefore point to inputs that the model uses. They are not clinical evidence. One heatmap shows strong attribution on a baseline artifact. All numbers come from one training run with seed 42.

## 1. Introduction

PTB-XL is a large public 12-lead ECG dataset with expert annotations and a recommended patient-level split. It supports both classification and an analysis of how a model reaches its decisions. This project builds an end-to-end, reproducible pipeline that answers three research questions from the [project proposal](PROJECT_PROPOSAL.md):

- **RQ1 (classification).** How well does ResNet1D classify 12-lead ECGs into the five diagnostic superclasses?
- **RQ2 (explanation).** Which leads and time regions receive high IG attribution for each predicted class?
- **RQ3 (verification).** Do regions with high IG attribution change the model output more than control regions when they are masked?

This document reports the first run of the full pipeline (stages 00-09) on the complete dataset. The interactive application (proposal step 7) is not part of this run.

## 2. Data

We used PTB-XL 1.0.3 at 100 Hz. Each ECG is a 12 × 1,000 array (10 s, leads I, II, III, aVR, aVL, aVF, V1-V6). Labels are the five diagnostic superclasses derived from `scp_codes` and `scp_statements.csv`. One ECG can have several labels.

| Item | Value |
| --- | --- |
| Records / patients | 21,799 / 18,869 |
| Records without a diagnostic superclass (excluded from the arrays, decision D2) | 411 |
| Records excluded by the signal audit (decision D4) | 0 |
| Records with at least one QC flag (kept) | 683 |
| Train, folds 1-8 | 17,084 ECGs |
| Validation, fold 9 | 2,146 ECGs |
| Test, fold 10 | 2,158 ECGs |
| Positives in all splits: NORM / MI / STTC / CD / HYP | 9,514 / 5,469 / 5,235 / 4,898 / 2,649 |

The split follows the PTB-XL recommendation, and no patient appears in two splits (checked by step 03). Decision D1 counts a superclass as positive even when its SCP likelihood is 0. The data decisions are in [DATA_DECISIONS.md](DATA_DECISIONS.md). Step 04 passed all 12 dataset checks on this build.

## 3. Methods

### 3.1 Pipeline

The pipeline has ten stages. Each stage is a script in `scripts/` that reads the outputs of earlier stages and writes its own outputs. The diagram reads in an S shape: left to right, then right to left, then left to right.

```mermaid
flowchart TB
    subgraph R1["Data preparation"]
        direction LR
        s00["00 Download<br/>PTB-XL 1.0.3, SHA256 checked"] --> s01["01 Metadata<br/>superclass labels"] --> s02["02 Signal audit<br/>QC flags"] --> s03["03 Arrays<br/>patient-level splits"]
    end
    subgraph R2["Model"]
        direction RL
        s04["04 Verify<br/>12 dataset checks"] --> s05["05 Train<br/>ResNet1D"] --> s06["06 Evaluate<br/>thresholds on val"]
    end
    subgraph R3["Explanation and analysis"]
        direction LR
        s07["07 Explain<br/>Integrated Gradients"] --> s08["08 Verify explanations<br/>occlusion test"] --> s09["09 Error analysis<br/>subgroups"]
    end
    R1 --> R2 --> R3
```

Each split has one role. Only the train fold fits the model and the normalization statistics. Only the validation fold selects the checkpoint and the thresholds. The test fold is used once, for the final metrics and the error analysis.

```mermaid
flowchart LR
    train["Train, folds 1-8<br/>fit weights and<br/>normalization statistics"] --> val["Validation, fold 9<br/>best epoch, class thresholds,<br/>IG and occlusion"] --> test["Test, fold 10<br/>final metrics and<br/>error analysis"]
```

### 3.2 Preprocessing

The model input is the unfiltered (`raw`) signal in mV. At load time each lead gets a z-score with the mean and standard deviation of the train fold. Validation and test reuse the train statistics. A band-pass variant (`filt`, Butterworth 0.5-40 Hz, order 3, zero-phase) exists for a later ablation (decision D3), but this run did not use it.

### 3.3 Model

ResNet1D has a stem (convolution with kernel 7 and stride 2, batch normalization, ReLU, max pooling) and four residual stages with two basic blocks each. The stages have 64, 128, 256 and 512 channels. Each new stage halves the time axis. The head applies global average pooling, dropout 0.2 and a linear layer with five outputs, one logit per class. The model has 3,851,397 parameters.

### 3.4 Training

| Setting | Value |
| --- | --- |
| Loss | `BCEWithLogitsLoss` (independent sigmoid per class) |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Batch size / maximum epochs | 64 / 50 |
| Learning rate schedule | Reduce on plateau of validation macro AUROC, factor 0.5, patience 3 |
| Early stopping | 10 epochs without improvement of validation macro AUROC |
| Checkpoint | Epoch with the best validation macro AUROC |
| Seed | 42 |
| Hardware | NVIDIA GeForce RTX 3090 (24 GB), PyTorch CUDA 12.8 build, Windows |

### 3.5 Thresholds and metrics

The model outputs one probability per class. Stage 06 chooses one threshold per class on the validation fold, from the grid 0.05, 0.10, ..., 0.95, by maximum F1. Ties go to the threshold closest to 0.5, then to the lower one. A class is predicted when `probability >= threshold`. We report AUROC, AUPRC, F1, precision and recall per class, their macro averages, and the Hamming loss.

### 3.6 Integrated Gradients

IG attributes a class logit to every input sample by integrating gradients along a straight path from a baseline to the input. We used Captum's `IntegratedGradients` on the logit of each class. The baseline is all zeros in z-score space, which equals the per-lead train mean. The integral uses 50 steps (Gauss-Legendre). We explained every validation ECG for every class: 2,146 × 5 = 10,730 attribution maps of size 12 × 1,000. For each class, the five ECGs with the highest probability were plotted as heatmaps over the waveform, with a symmetric color scale at the 99th percentile of the absolute attribution.

### 3.7 Occlusion test

The test samples 100 (ECG, class) pairs from the validation fold where the probability reaches the class threshold. For each pair, the window of 50 samples (0.5 s) with the largest positive attribution summed over all leads is the high window. The window positions use a step of 25 samples. A random window of the same size that does not overlap the high window is the control window. Each window is set to the train mean on all 12 leads, and we record the drop in the class probability. A one-sided Wilcoxon signed-rank test compares the per-patient mean of (drop in the high window − drop in the control window) against zero.

### 3.8 Error analysis

Stage 09 lists every false positive (FP) and false negative (FN) on the test fold. It computes the metrics by sex, age band (<40, 40-59, 60-79, ≥80) and QC flag status, and ranks review cases per class.

## 4. Results

### 4.1 Training

Training stopped after 22 epochs. The best validation macro AUROC was 0.930 at epoch 12, and that epoch became the checkpoint. The learning rate was halved after epochs 16 and 20. After epoch 12 the model overfit: the train loss fell from 0.223 to 0.073, while the validation loss rose from 0.276 to 0.478. Early stopping kept the epoch 12 weights. On the RTX 3090 one epoch took 3.3 s on average, and the whole training took 72 s. The full history is in the appendix.

### 4.2 Classification performance

**Validation fold (2,146 ECGs), which selected the checkpoint and the thresholds**

| Class | AUROC | AUPRC | F1 | Precision | Recall | Positives |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.947 | 0.932 | 0.866 | 0.831 | 0.904 | 955 |
| MI | 0.930 | 0.832 | 0.749 | 0.739 | 0.759 | 540 |
| STTC | 0.933 | 0.800 | 0.766 | 0.709 | 0.833 | 528 |
| CD | 0.937 | 0.870 | 0.791 | 0.820 | 0.764 | 495 |
| HYP | 0.905 | 0.665 | 0.615 | 0.579 | 0.657 | 268 |
| **Macro** | **0.930** | **0.820** | **0.757** | | | Hamming loss 0.115 |

**Test fold (2,158 ECGs), the final result**

| Class | Threshold | AUROC | AUPRC | F1 | Precision | Recall | Positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.50 | 0.944 | 0.925 | 0.859 | 0.817 | 0.904 | 963 |
| MI | 0.30 | 0.925 | 0.831 | 0.742 | 0.745 | 0.738 | 550 |
| STTC | 0.40 | 0.932 | 0.827 | 0.755 | 0.701 | 0.818 | 521 |
| CD | 0.60 | 0.920 | 0.846 | 0.748 | 0.781 | 0.718 | 496 |
| HYP | 0.20 | 0.905 | 0.669 | 0.602 | 0.570 | 0.637 | 262 |
| **Macro** | | **0.925** | **0.820** | **0.741** | | | Hamming loss 0.121 |

The test macro AUROC (0.925) is close to the validation value (0.930), so the checkpoint and threshold selection did not overfit the validation fold in a visible way. The test metrics were recomputed independently from `predictions/test.csv` with scikit-learn, and they matched `metrics/test.json` exactly.

**Comparison with the PTB-XL benchmark.** The PTB-XL benchmark reports test macro AUC for the super-diagnostic task at 100 Hz on the recommended split (values with the 95% bootstrap interval as printed):

| Model (benchmark) | Macro AUROC |
| --- | --- |
| resnet1d_wang | 0.930 (±0.006) |
| xresnet1d101 | 0.928 (±0.006) |
| lstm | 0.927 (±0.005) |
| fcn_wang | 0.925 (±0.006) |
| inception1d | 0.921 (±0.006) |
| Wavelet + NN | 0.874 (±0.008) |
| **This work, ResNet1D** | **0.925** |

Our result is in the range of the benchmark's deep models. This is not a controlled comparison: the training details, the label handling and the number of runs differ.

### 4.3 Errors per class (test)

| Class | FP | FN | Tendency |
| --- | --- | --- | --- |
| NORM | 195 | 92 | Predicts NORM too often |
| MI | 139 | 144 | Balanced |
| STTC | 182 | 95 | Predicts STTC too often |
| CD | 100 | 140 | Misses CD more often |
| HYP | 126 | 95 | Low precision (0.570) |

In total, 1,308 of 10,790 label decisions (2,158 ECGs × 5 classes) were wrong, which equals the Hamming loss of 0.121. 858 of the 2,158 test ECGs (39.8%) had at least one wrong label.

### 4.4 Subgroups (test)

**By sex** (PTB-XL code 0 = male, 1 = female): AUROC and F1.

| Class | Male AUROC | Male F1 | Female AUROC | Female F1 |
| --- | --- | --- | --- | --- |
| NORM | 0.948 | 0.865 | 0.940 | 0.851 |
| MI | 0.934 | 0.773 | 0.914 | 0.704 |
| STTC | 0.943 | 0.767 | 0.919 | 0.745 |
| CD | 0.932 | 0.768 | 0.908 | 0.725 |
| HYP | 0.900 | 0.587 | 0.909 | 0.617 |

**By age band**: AUROC, with the number of positives in parentheses. The bands hold 284, 639, 914 and 321 ECGs.

| Class | < 40 | 40-59 | 60-79 | ≥ 80 |
| --- | --- | --- | --- | --- |
| NORM | 0.883 (236) | 0.924 (388) | 0.938 (318) | 0.919 (21) |
| MI | 0.962 (7) | 0.938 (113) | 0.896 (279) | 0.886 (151) |
| STTC | 0.944 (20) | 0.938 (98) | 0.925 (260) | 0.877 (143) |
| CD | 0.855 (37) | 0.910 (104) | 0.921 (220) | 0.928 (135) |
| HYP | 0.969 (10) | 0.904 (43) | 0.907 (149) | 0.821 (60) |

**By QC flag**: ECGs without a QC flag (2,087) had an error rate of 12.1% per label decision. ECGs with a flag (71) had 13.0%.

The model detected MI better in men than in women (F1 0.773 against 0.704, recall 0.778 against 0.692). Performance fell in the oldest band for MI, STTC and HYP. In that band, NORM had an F1 of only 0.492 (21 positives, precision 0.364). Several cells hold fewer than 40 positives, and the QC-flagged group holds only 71 ECGs. Those differences are not conclusive.

### 4.5 Integrated Gradients heatmaps

Figure 1 shows validation ECG 184, predicted MI with probability 0.994. Positive attribution (red) concentrates on the QRS complexes of every beat. It is strongest in the inferior leads II, III and aVF, which show deep negative QRS deflections, and in V1-V3.

![Figure 1. IG heatmap for validation ECG 184, class MI](figures/results/val_00184_mi.png)

*Figure 1. Integrated Gradients for validation ECG 184, class MI (p = 0.994). Red raises the MI logit and blue lowers it. Zero baseline, 50 steps.*

Figure 2 shows validation ECG 62, predicted NORM with probability 0.999. Attribution again follows the QRS complexes and the T waves in V4-V6. But lead V2 has a baseline jump between about 0.3 s and 1.3 s, and IG gives that artifact some of the strongest attribution in the whole ECG. Lead III, which has baseline wander, also receives scattered attribution.

![Figure 2. IG heatmap for validation ECG 62, class NORM](figures/results/val_00062_norm.png)

*Figure 2. Integrated Gradients for validation ECG 62, class NORM (p = 0.999). The artifact in V2 (0.3-1.3 s) receives strong attribution.*

All 25 heatmaps (five per class) are in the run directory `artifacts/runs/ptbxl_raw_v1/figures/`.

### 4.6 Occlusion test

| Measure | Value |
| --- | --- |
| Pairs / patients | 100 / 98 |
| Mean probability drop, high window | 0.0277 |
| Mean probability drop, control window | 0.0119 |
| Median drop, high / control | 0.0174 / 0.0079 |
| Pairs where high > control | 74% |
| Wilcoxon statistic, one-sided p | 3655, p = 6.6 × 10⁻⁶ |

Per class (descriptive only, because each class has 10-30 pairs):

| Class | Pairs | Mean drop, high | Mean drop, control | High > control |
| --- | --- | --- | --- | --- |
| NORM | 30 | 0.0505 | 0.0372 | 80% |
| STTC | 27 | 0.0034 | −0.0137 | 67% |
| MI | 18 | 0.0070 | 0.0041 | 61% |
| CD | 15 | 0.0287 | 0.0132 | 80% |
| HYP | 10 | 0.0607 | 0.0171 | 90% |

## 5. Discussion

**RQ1.** ResNet1D classified the five superclasses with a test macro AUROC of 0.925 and a macro AUPRC of 0.820. This is in the range of the PTB-XL benchmark. NORM was the easiest class. HYP was the hardest, with the fewest positives (262 in test), the lowest AUPRC (0.669) and the lowest validation threshold (0.20). The errors show a bias toward predicting NORM and STTC (more FP than FN) and toward missing CD (more FN than FP).

**RQ2.** IG put most positive attribution on QRS complexes and, for NORM, on T waves in the lateral leads. For the MI example, the inferior leads dominated. The attributions are spread over many beats rather than one region, which fits the periodic structure of the ECG. IG also attributed strongly to a baseline artifact (Figure 2). A high attribution means that the input moved the model output. It does not mean that a disease sign is present.

**RQ3.** Masking the high-attribution window lowered the probability 2.3 times more than masking a control window, with p = 6.6 × 10⁻⁶ over 98 patients. So the attributions identify inputs the model depends on. The absolute effect is small (under 3 percentage points on average), probably because the other beats in the 10 s recording still carry the same information. The effect was clear for HYP, CD and NORM. It was weak for MI (61% of pairs), and for STTC the control window even raised the probability on average. With 10-30 pairs per class, these per-class differences need a larger test before any conclusion.

**Overfitting.** The validation loss started to rise after epoch 12 while the validation AUROC stayed nearly flat. Early stopping and checkpoint selection handled this, but stronger regularization or data augmentation could help in future runs.

## 6. Limitations

- **One run.** All results come from one training run with seed 42. There are no repeated seeds and no confidence intervals for this work.
- **Labels.** Labels come from PTB-XL annotations, not from confirmed clinical diagnoses. Decision D1 counts a class as positive even at SCP likelihood 0, so some positives are uncertain.
- **Explanations.** IG depends on the baseline (zeros here). The occlusion test checks one simple relation between attribution and model output. It does not validate the whole heatmap or its clinical meaning.
- **Subgroups.** Several subgroup cells have few positives. The QC-flagged group has 71 ECGs, and ECGs without a QC flag can still contain noise.
- **Scope.** This run used only the unfiltered signal at 100 Hz and one architecture. The filtered variant, the robustness tests with added noise, and the interactive application are future work.
- **Use.** This is research code. Do not use it for clinical decisions.

## 7. Reproducibility

The run used commit `39b96a809` of branch `develop`. The data configuration hash is `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b`. The checkpoint SHA256 is `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86`. The commands below reproduce the run from the repository root. For a GPU, install the CUDA build of PyTorch before the project.

```powershell
python scripts/prepare_data.py --config configs/data.yaml
python scripts/05_train.py --data-config configs/data.yaml --train-config configs/train.yaml --run-name ptbxl_raw_v1
python scripts/06_evaluate.py --run-dir artifacts/runs/ptbxl_raw_v1 --splits val test --device cuda
python scripts/07_explain.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/08_verify_explanations.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/09_error_analysis.py --run-dir artifacts/runs/ptbxl_raw_v1 --split test --top-k 10
```

GPU training is not bit-exact across hardware and library versions, so a rerun can differ slightly in the last digits.

## 8. Conclusion

The full pipeline ran end to end on PTB-XL. A 3.9 M-parameter ResNet1D reached a test macro AUROC of 0.925, which is comparable to the published benchmark. Integrated Gradients highlighted inputs that the model demonstrably uses, as the occlusion test confirmed. The heatmaps also show that attribution can fall on artifacts, so they need careful reading. The next steps are the interactive viewer, repeated seeds, the filtered-signal ablation and the robustness tests.

## References

1. Wagner et al., 2020. "PTB-XL, a large publicly available electrocardiography dataset". Scientific Data.
2. Strodthoff et al., 2021. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL". IEEE Journal of Biomedical and Health Informatics. Benchmark values in section 4.2 are from Table II of arXiv:2004.13701 (read 2026-11-29).
3. Sundararajan et al., 2017. "Axiomatic Attribution for Deep Networks". Proceedings of ICML.
4. He et al., 2016. "Deep Residual Learning for Image Recognition". Proceedings of CVPR.
5. Kokhlikyan et al., 2020. "Captum: A unified and generic model interpretability library for PyTorch". arXiv:2009.07896.

## Appendix: training history

| Epoch | Train loss | Val loss | Val macro AUROC | Val macro AUPRC | Learning rate |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.3491 | 0.3128 | 0.9018 | 0.7671 | 0.001 |
| 2 | 0.2985 | 0.3247 | 0.9072 | 0.7787 | 0.001 |
| 3 | 0.2800 | 0.3025 | 0.9149 | 0.7944 | 0.001 |
| 4 | 0.2721 | 0.2813 | 0.9224 | 0.8061 | 0.001 |
| 5 | 0.2625 | 0.3023 | 0.9155 | 0.7938 | 0.001 |
| 6 | 0.2559 | 0.3074 | 0.9180 | 0.7953 | 0.001 |
| 7 | 0.2503 | 0.2936 | 0.9223 | 0.7993 | 0.001 |
| 8 | 0.2452 | 0.2833 | 0.9243 | 0.8111 | 0.001 |
| 9 | 0.2388 | 0.2797 | 0.9278 | 0.8142 | 0.001 |
| 10 | 0.2356 | 0.2895 | 0.9227 | 0.8035 | 0.001 |
| 11 | 0.2291 | 0.2873 | 0.9251 | 0.8088 | 0.001 |
| **12** | **0.2229** | **0.2763** | **0.9304** | **0.8198** | **0.001** |
| 13 | 0.2177 | 0.2984 | 0.9269 | 0.8118 | 0.001 |
| 14 | 0.2134 | 0.2854 | 0.9226 | 0.8086 | 0.001 |
| 15 | 0.2072 | 0.3006 | 0.9203 | 0.8012 | 0.001 |
| 16 | 0.2012 | 0.2978 | 0.9253 | 0.8092 | 0.001 |
| 17 | 0.1694 | 0.3149 | 0.9221 | 0.8057 | 0.0005 |
| 18 | 0.1554 | 0.3255 | 0.9205 | 0.8008 | 0.0005 |
| 19 | 0.1426 | 0.3703 | 0.9132 | 0.7869 | 0.0005 |
| 20 | 0.1325 | 0.3818 | 0.9130 | 0.7849 | 0.0005 |
| 21 | 0.0926 | 0.4314 | 0.9099 | 0.7836 | 0.00025 |
| 22 | 0.0728 | 0.4776 | 0.9103 | 0.7840 | 0.00025 |
