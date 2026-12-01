# Explainable Multi-Label ECG Classification on PTB-XL: Results of the First Full Run

Vietnamese version: [RESULTS.vi.md](RESULTS.vi.md).

## Key findings

- On the test fold, macro AUROC was 0.925, macro AUPRC was 0.820 and macro F1 was 0.741. The macro AUROC was within the published PTB-XL benchmark range.
- HYP was the weakest class, with a test AUPRC of 0.669 and an F1 of 0.602.
- In stage 08, the highest-IG window lowered probability more than a random window when masked (0.028 vs 0.012, one-sided Wilcoxon p = 6.6 × 10⁻⁶). When masked in every beat, QRS exceeded time-matched controls in every class with both fills, and T did so only for NORM. For STTC, masking ST or T lowered the logit less than the controls did.
- QRS enrichment was 2.7-4.0 in every class. Zero-baseline IG tends to follow signal amplitude, which favors the QRS complex.
- HYP emphasized V5, V1 and V6. CD emphasized V1, III and aVF and had the widest beat profile. Only NORM had T-window enrichment above 1. The ST-window share for STTC, CD and HYP was 2.1-2.3 times the NORM share.
- Even the fully random network gave QRS enrichment of 2.99-3.22, and input amplitude alone gave 2.46-2.83. For NORM, T enrichment was higher with trained weights (1.20) than in either control (0.90 and 1.02).
- With all three additive noise kinds, test macro AUROC changed by at most 0.004 from 24 down to 12 dB. Static at 0 dB and loss of 6 leads changed it by -0.056 and -0.123, respectively.

## Abstract

We trained a one-dimensional residual network (ResNet1D) on 12-lead, 100 Hz electrocardiograms (ECGs) from PTB-XL 1.0.3 to predict NORM, MI, STTC, CD and HYP. On the held-out test fold (2,158 ECGs), macro AUROC was 0.925, macro AUPRC was 0.820 and macro F1 was 0.741. We selected class thresholds on the validation fold. The macro AUROC was within the published benchmark range, and HYP was the weakest class (AUPRC 0.669, F1 0.602). We used Integrated Gradients (IG) to explain class predictions. Masking the highest-attribution 0.5 s window lowered the predicted probability by 0.028 on average, versus 0.012 for a random window of the same length (74 of 100 pairs, one-sided Wilcoxon p = 6.6 × 10⁻⁶ over 98 patients). The patient-weighted attribution atlas covered the full validation fold. QRS enrichment was 2.7-4.0 across classes, as expected because zero-baseline IG tends to follow amplitude. Class differences emerged across leads, windows and beat profiles. With either fill, QRS was the only window whose all-beat logit drop exceeded time-matched controls in every class. For STTC, masking ST or T had less effect than the controls. One heatmap also assigned strong attribution to a baseline artifact. All results come from one training run with seed 42.

## 1. Introduction

PTB-XL is a large public 12-lead ECG dataset with expert annotations and a recommended patient-level split. It supports both classification and an analysis of how a model reaches its decisions. This project builds an end-to-end, reproducible pipeline that answers three research questions from the [project proposal](PROJECT_PROPOSAL.md):

- **RQ1 (classification).** How well does ResNet1D classify 12-lead ECGs into the five diagnostic superclasses?
- **RQ2 (explanation).** Which leads and time regions receive high IG attribution for each predicted class?
- **RQ3 (verification).** Do regions with high IG attribution change the model output more than control regions when they are masked?

This document reports the first run of the full pipeline (stages 00-12) on the complete dataset. Stage 13 adds the test-fold noise stress test. The interactive application (proposal step 7) displays results from the run. See [PAPER.md](PAPER.md) for the full paper.

## 2. Data

We used PTB-XL 1.0.3 at 100 Hz. Each ECG is a 12 × 1,000 array (10 s, leads I, II, III, aVR, aVL, aVF, V1-V6). Labels are the five diagnostic superclasses derived from `scp_codes` and `scp_statements.csv`. One ECG can have several labels.

*Table 1. PTB-XL records, patient splits and positive labels.*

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

The pipeline has thirteen stages (00-12). Each stage is a script in `scripts/` that reads the outputs of earlier stages and writes its own outputs. The diagram reads in an S shape: left to right, then right to left, then left to right.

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
        s07["07 Explain<br/>Integrated Gradients"] --> s08["08 Verify explanations<br/>occlusion test"] --> s09["09 Error analysis<br/>subgroups"] --> s10["10 Attribution atlas<br/>lead x R-window"] --> s11["11 Window occlusion<br/>time-matched controls"]
        s10 --> s12["12 Sanity check<br/>parameter randomization"]
    end
    R1 --> R2 --> R3
```

*Figure 1. Pipeline from data preparation to window occlusion and the sanity check.*

Each split has one role. Only the train fold fits the model and the normalization statistics. Only the validation fold selects the checkpoint and the thresholds. The test fold is used once, for the final metrics and the error analysis.

```mermaid
flowchart LR
    train["Train, folds 1-8<br/>fit weights and<br/>normalization statistics"] --> val["Validation, fold 9<br/>best epoch, class thresholds,<br/>IG and occlusion"] --> test["Test, fold 10<br/>final metrics and<br/>error analysis"]
```

*Figure 2. Roles of the training, validation and test folds.*

### 3.2 Preprocessing

The model input is the unfiltered (`raw`) signal in mV. At load time each lead gets a z-score with the mean and standard deviation of the train fold. Validation and test reuse the train statistics. A band-pass variant (`filt`, Butterworth 0.5-40 Hz, order 3, zero-phase) exists for a later ablation (decision D3), but this run did not use it.

### 3.3 Model

ResNet1D has a stem (convolution with kernel 7 and stride 2, batch normalization, ReLU, max pooling) and four residual stages with two basic blocks each. The stages have 64, 128, 256 and 512 channels. Each new stage halves the time axis. The head applies global average pooling, dropout 0.2 and a linear layer with five outputs, one logit per class. The model has 3,851,397 parameters.

### 3.4 Training

*Table 2. Training settings.*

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

### 3.9 Attribution atlas

Stage 10 groups validation (ECG, class) pairs into a predicted cohort, where the probability reaches the class threshold, and a true-positive cohort, where the pair also has a positive label. We use `scipy.signal.find_peaks` to detect R peaks on an envelope formed by summing each lead's absolute deviation from its median at each time point. The five half-open windows relative to each R peak are P [−250, −120), PR [−120, −50), QRS [−50, 60), ST [60, 180) and T [180, 400) ms. Where beats overlap, priority is QRS > ST > PR > T > P, and samples outside all windows are labeled “other”. We use only positive IG and average shares within each patient before averaging across patients. Enrichment is the patient-mean share of positive IG divided by the patient-mean time share, with a 95% CI from bootstrap resampling of whole patients when at least 10 patients qualify [11]. For each pair, we sum positive IG across leads and complete beats from −300 to +500 ms around the R peak, normalize the profile to unit mass, and average within and across patients.

With a zero baseline, attribution equals the input multiplied by the path-averaged gradient, so it tends to follow amplitude [9].

### 3.10 Window occlusion

Stage 11 included true-positive validation pairs with at least 3 detected beats and finite IG shares, and checked the original probability in float32 against the published value within 1e-3. We masked each R-relative window in every beat and lead at once, filling it with zeros or by linear interpolation. For each fill, we subtracted the mean logit drop under five circular shifts of the same mask from the window's logit drop to obtain its excess. We report patient-weighted means and 95% intervals from bootstrap resampling of patients. We used one-sided Wilcoxon signed-rank tests with Holm correction across 60 tests. For each pair, we computed Spearman rho between IG shares and raw occlusion drops across windows and, separately, across leads by masking each lead alone for the whole recording.

### 3.11 Sanity check

Stage 12 used the eligible pairs from stage 11 and compared stored stage 07 IG (`trained`) with a precision control (`trained_recomputed`, float32 with TF32 and autocast off). We reset the head, residual stages 4 to 1 and finally the stem, using seeds 42001-42006 in order and resetting BatchNorm running statistics at each level. Earlier resets stayed in effect, so the stem was fully random, while the `amplitude` reference used only the absolute z-scored input ($|x|$). With the stage 07 IG settings (zero baseline, 50 steps, seed 42, internal batch size 64), we compared each map with stored IG by Spearman rank correlation for sample magnitudes, signed samples and positive mass in lead-by-window cells. For each reference we computed patient-weighted window enrichment as in stage 10, with 1,000 patient-bootstrap resamples.

### 3.12 Noise robustness

On the test fold we added baseline wander, Gaussian static or Gaussian bursts in mV at 24, 18, 12, 6 and 0 dB before applying training normalization. SNR is the ratio of mean per-lead signal variance to noise power, expressed in decibels. For bursts we measured noise power inside the bursts. Dropout flattened 1, 3 or 6 random leads to 0 mV without recomputing derived leads. Each ECG reused its random stream across levels within a noise kind. We omitted powerline interference because 50 Hz is Nyquist at 100 Hz. These synthetic stress tests do not model recording noise or PTB-XL annotator labels.

We used 1,000 paired patient bootstrap draws for 95% percentile intervals on prediction metrics, including changes in macro AUROC and F1, flip rate at fixed stage 06 thresholds and mean absolute probability change. For IG we reused 40 clean true-positive pairs per class across conditions (zero baseline, 50 steps, internal batch size 64, seed 42). We compared sample and cell ranks, changes in QRS/ST shares and burst enrichment. We also compared clean macro AUROC by annotator label.

## 4. Results

### 4.1 Training

Training stopped after 22 epochs. The best validation macro AUROC was 0.930 at epoch 12, and that epoch became the checkpoint. The learning rate was halved after epochs 16 and 20. After epoch 12 the model overfit: the train loss fell from 0.223 to 0.073, while the validation loss rose from 0.276 to 0.478. Early stopping kept the epoch 12 weights. On the RTX 3090 one epoch took 3.3 s on average, and the whole training took 72 s. The appendix gives the full training history (Table 20).

### 4.2 Classification performance

*Table 3. Validation fold (2,146 ECGs), which selected the checkpoint and the thresholds.*

| Class | AUROC | AUPRC | F1 | Precision | Recall | Positives |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.947 | 0.932 | 0.866 | 0.831 | 0.904 | 955 |
| MI | 0.930 | 0.832 | 0.749 | 0.739 | 0.759 | 540 |
| STTC | 0.933 | 0.800 | 0.766 | 0.709 | 0.833 | 528 |
| CD | 0.937 | 0.870 | 0.791 | 0.820 | 0.764 | 495 |
| HYP | 0.905 | 0.665 | 0.615 | 0.579 | 0.657 | 268 |
| **Macro** | **0.930** | **0.820** | **0.757** | | | Hamming loss 0.115 |

*Table 4. Test fold (2,158 ECGs), the final result.*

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

*Table 5. Test macro AUROC compared with the PTB-XL benchmark.*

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

*Table 6. False positives and false negatives by class.*

| Class | FP | FN | Tendency |
| --- | --- | --- | --- |
| NORM | 195 | 92 | Predicts NORM too often |
| MI | 139 | 144 | Balanced |
| STTC | 182 | 95 | Predicts STTC too often |
| CD | 100 | 140 | Misses CD more often |
| HYP | 126 | 95 | Low precision (0.570) |

In total, 1,308 of 10,790 label decisions (2,158 ECGs × 5 classes) were wrong, which equals the Hamming loss of 0.121. 858 of the 2,158 test ECGs (39.8%) had at least one wrong label.

### 4.4 Subgroups (test)

*Table 7. AUROC and F1 by sex (PTB-XL code 0 = male, 1 = female).*

| Class | Male AUROC | Male F1 | Female AUROC | Female F1 |
| --- | --- | --- | --- | --- |
| NORM | 0.948 | 0.865 | 0.940 | 0.851 |
| MI | 0.934 | 0.773 | 0.914 | 0.704 |
| STTC | 0.943 | 0.767 | 0.919 | 0.745 |
| CD | 0.932 | 0.768 | 0.908 | 0.725 |
| HYP | 0.900 | 0.587 | 0.909 | 0.617 |

*Table 8. AUROC by age band, with the number of positives in parentheses. The bands hold 284, 639, 914 and 321 ECGs.*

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

Figure 3 shows validation ECG 184, predicted MI with probability 0.994. Positive attribution (red) concentrates on the QRS complexes of every beat. It is strongest in the inferior leads II, III and aVF, which show deep negative QRS deflections, and in V1-V3.

![Figure 3. IG heatmap for validation ECG 184, class MI](figures/results/val_00184_mi.png)

*Figure 3. Integrated Gradients for validation ECG 184, class MI (p = 0.994). Red raises the MI logit and blue lowers it. Zero baseline, 50 steps.*

Figure 4 shows validation ECG 62, predicted NORM with probability 0.999. Attribution again follows the QRS complexes and the T waves in V4-V6. But lead V2 has a baseline jump between about 0.3 s and 1.3 s, and IG gives that artifact some of the strongest attribution in the whole ECG. Lead III, which has baseline wander, also receives scattered attribution.

![Figure 4. IG heatmap for validation ECG 62, class NORM](figures/results/val_00062_norm.png)

*Figure 4. Integrated Gradients for validation ECG 62, class NORM (p = 0.999). The artifact in V2 (0.3-1.3 s) receives strong attribution.*

All 25 heatmaps (five per class) are in the run directory `artifacts/runs/ptbxl_raw_v1/figures/`.

### 4.6 Occlusion test

*Table 9. Occlusion results for all sampled pairs.*

| Measure | Value |
| --- | --- |
| Pairs / patients | 100 / 98 |
| Mean probability drop, high window | 0.0277 |
| Mean probability drop, control window | 0.0119 |
| Median drop, high / control | 0.0174 / 0.0079 |
| Pairs where high > control | 74% |
| Wilcoxon statistic, one-sided p | 3655, p = 6.6 × 10⁻⁶ |

*Table 10. Occlusion by class. The results are descriptive because each class has 10-30 pairs.*

| Class | Pairs | Mean drop, high | Mean drop, control | High > control |
| --- | --- | --- | --- | --- |
| NORM | 30 | 0.0505 | 0.0372 | 80% |
| STTC | 27 | 0.0034 | −0.0137 | 67% |
| MI | 18 | 0.0070 | 0.0041 | 61% |
| CD | 15 | 0.0287 | 0.0132 | 80% |
| HYP | 10 | 0.0607 | 0.0171 | 90% |

### 4.7 Attribution atlas

The atlas covered 2,146 of 2,146 validation ECGs, with 2,979 predicted pairs and 2,267 true-positive pairs, at least 3 detected beats in every ECG, and a median heart rate of 72.6 bpm.

*Table 11. True-positive pairs and patients per class.*

| Class | True-positive pairs | Patients |
| --- | --- | --- |
| NORM | 863 | 818 |
| MI | 410 | 369 |
| STTC | 440 | 397 |
| CD | 378 | 338 |
| HYP | 176 | 161 |

*Table 12. Enrichment by window, true-positive cohort. Brackets show 95% CIs for QRS and the highest non-QRS enrichment per class.*

| Class | P | PR | QRS | ST | T | other |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.53 | 0.66 | 3.09 [3.04, 3.13] | 0.42 | 1.20 [1.18, 1.22] | 0.42 |
| MI | 0.48 | 0.87 [0.83, 0.90] | 3.99 [3.88, 4.11] | 0.51 | 0.48 | 0.34 |
| STTC | 0.59 | 0.80 | 2.85 [2.77, 2.93] | 0.80 | 0.89 [0.86, 0.93] | 0.38 |
| CD | 0.72 | 0.69 | 3.51 [3.40, 3.61] | 0.82 [0.78, 0.86] | 0.49 | 0.41 |
| HYP | 0.66 | 0.56 | 2.69 [2.58, 2.82] | 0.93 [0.88, 0.98] | 0.93 [0.89, 0.98] | 0.49 |

QRS had the highest enrichment in every class. Only the NORM T window also exceeded 1. The predicted cohort showed a similar pattern (Appendix B of [PAPER.md](PAPER.md)).

*Table 13. Top leads by share of positive IG, true-positive cohort.*

| Class | Top leads (share) |
| --- | --- |
| NORM | V5 0.129, aVR 0.105, V6 0.104 |
| MI | V1 0.111, V5 0.111, aVL 0.091, aVF 0.091 |
| STTC | V2 0.111, V5 0.098, V6 0.093 |
| CD | V1 0.136, aVF 0.105, III 0.104 |
| HYP | V5 0.138, V1 0.121, V6 0.100 |

![Attribution atlas by lead and R-relative window](figures/results/val_atlas.png)

*Figure 5. Attribution atlas for the true-positive cohort on the validation fold. Each cell shows the patient-mean share of positive IG for one lead and one R-relative window. Panels share a color scale.*

All classes peak at the R peak (0 ms), with the largest peaks for NORM (0.143 of profile mass per 10 ms bin) and MI (0.125). CD has the lowest and widest peak (0.073) and stays above half of its maximum from −20 to +40 ms, compared with −10 to +10 ms for MI and HYP. Secondary maxima appear at +260 ms for NORM (0.030), +190 ms for STTC (0.020) and +210 ms for HYP (0.018). The secondary maxima for MI and CD are below 0.009.

![Beat-aligned profiles of positive IG by class](figures/results/val_beat.png)

*Figure 6. Beat-averaged positive IG around the R peak in the true-positive cohort. Legend counts are patients.*

### 4.8 Window occlusion

All 2,267 of 2,267 true-positive pairs qualified (1,865 ECGs, 1,689 patients, none excluded) for both fills and five controls per mask at commit `6793ad9d6` on `develop`, with a maximum absolute probability difference of 3.6e-4 on CUDA in float32 (TF32 off, tolerance 1e-3).

*Table 14. Patient-weighted mean excess logit drop [95% patient-bootstrap CI]. Bold marks Holm-adjusted one-sided Wilcoxon p < 0.05 over 60 tests.*

| Class | Fill | Pairs / patients | P | PR | QRS | ST | T | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | zero | 863 / 818 | -0.75 [-0.80, -0.71] | -0.22 [-0.27, -0.17] | **2.63 [2.54, 2.71]** | -1.44 [-1.50, -1.37] | **2.25 [2.17, 2.33]** | -1.41 [-1.50, -1.33] |
| NORM | interp | 863 / 818 | -1.00 [-1.05, -0.95] | -0.53 [-0.57, -0.49] | **2.49 [2.39, 2.59]** | -1.30 [-1.35, -1.25] | **2.88 [2.74, 3.01]** | -2.24 [-2.34, -2.14] |
| MI | zero | 410 / 369 | -0.20 [-0.25, -0.15] | -0.32 [-0.38, -0.25] | **1.53 [1.38, 1.68]** | -0.31 [-0.36, -0.26] | -0.50 [-0.58, -0.42] | -0.20 [-0.27, -0.13] |
| MI | interp | 410 / 369 | -0.14 [-0.18, -0.10] | -0.16 [-0.20, -0.13] | **1.65 [1.49, 1.82]** | -0.15 [-0.19, -0.11] | -0.59 [-0.68, -0.50] | -0.42 [-0.50, -0.35] |
| STTC | zero | 440 / 397 | -0.40 [-0.45, -0.35] | -0.21 [-0.26, -0.16] | **1.38 [1.27, 1.49]** | -0.10 [-0.16, -0.04] | -0.52 [-0.59, -0.45] | -0.49 [-0.55, -0.43] |
| STTC | interp | 440 / 397 | -0.55 [-0.60, -0.51] | -0.35 [-0.38, -0.31] | **0.98 [0.85, 1.11]** | -0.47 [-0.52, -0.42] | -1.30 [-1.39, -1.21] | -0.27 [-0.33, -0.22] |
| CD | zero | 378 / 338 | -0.38 [-0.48, -0.29] | -0.42 [-0.48, -0.36] | **2.75 [2.55, 2.93]** | -0.37 [-0.47, -0.28] | -1.34 [-1.46, -1.23] | -1.02 [-1.12, -0.92] |
| CD | interp | 378 / 338 | -0.34 [-0.41, -0.27] | -0.07 [-0.12, -0.03] | **3.25 [3.06, 3.44]** | -0.15 [-0.24, -0.07] | -1.08 [-1.19, -0.99] | -0.91 [-1.01, -0.80] |
| HYP | zero | 176 / 161 | -0.46 [-0.54, -0.37] | -0.37 [-0.45, -0.30] | **2.87 [2.64, 3.13]** | -0.29 [-0.39, -0.19] | -1.01 [-1.15, -0.89] | -1.02 [-1.15, -0.90] |
| HYP | interp | 176 / 161 | -0.39 [-0.48, -0.30] | -0.41 [-0.48, -0.34] | **2.77 [2.49, 3.02]** | -0.60 [-0.68, -0.51] | -1.36 [-1.50, -1.23] | -0.92 [-1.06, -0.79] |

*Table 15. Per-pair Spearman rank agreement between IG shares and occlusion drops. Each cell gives median rho, followed in parentheses by the fraction of pairs with rho > 0 and the one-sided Wilcoxon p-value.*

| Class | Windows, zero fill | Windows, interp fill | 12 leads |
| --- | --- | --- | --- |
| NORM | 0.83 (1.00; p = 1e-136) | 0.66 (1.00; p = 4e-136) | 0.42 (0.81; p = 2e-82) |
| MI | 0.26 (0.80; p = 1e-30) | 0.26 (0.78; p = 3e-30) | 0.38 (0.80; p = 2e-39) |
| STTC | 0.60 (0.84; p = 6e-49) | 0.14 (0.69; p = 9e-15) | 0.47 (0.91; p = 1e-60) |
| CD | 0.66 (0.97; p = 7e-54) | 0.60 (0.97; p = 3e-55) | 0.59 (0.98; p = 9e-57) |
| HYP | 0.60 (0.94; p = 1e-26) | 0.26 (0.83; p = 8e-21) | 0.65 (0.97; p = 6e-27) |

![Figure 7](figures/results/val_window.png)

*Figure 7. Excess logit drop after masking each window in all beats and leads, relative to five time-matched controls on the true-positive validation cohort. Bars show patient-weighted means with 95% patient-bootstrap intervals. Legend counts are patients.*

QRS was the only window with positive excess in every class under both fills (0.98-3.25 logit units, Holm p ≤ 7.3e-26, 79-99% of pairs positive). For NORM alone, T also exceeded controls, and with interpolation it had the larger absolute excess (2.88 vs 2.49 for QRS), while QRS had the larger excess per unit time (19.8 vs 12.3). In STTC, masking ST or T reduced the logit less than the controls did, and the negative ST and T excesses for HYP give no support for a strain pattern. The positive HYP QRS excess fits voltage criteria, and CD had the largest QRS excess with interpolation (3.25 [3.06, 3.44]), consistent with a wide or abnormal QRS. Only QRS exceeded controls for MI, and masking ST or T with zero fill slightly raised its logit, consistent with established infarction.

### 4.9 Parameter-randomization sanity check

Stage 12 covered all 2,267 of 2,267 eligible true-positive (ECG, class) pairs on the validation fold, the same pairs as stage 11 (1,865 ECGs, 1,689 patients, none excluded).

*Table 16. Spearman correlation of sample magnitudes with stored IG (`rho_abs`), median [q25, q75] across pairs.*

| Class | Pairs / patients | trained_recomputed | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 863 / 818 | 1.00 [1.00, 1.00] | 0.65 [0.63, 0.68] | 0.54 [0.52, 0.57] | 0.52 [0.50, 0.55] | 0.51 [0.49, 0.53] | 0.51 [0.49, 0.53] | 0.50 [0.48, 0.52] | 0.67 [0.65, 0.69] |
| MI | 410 / 369 | 1.00 [1.00, 1.00] | 0.65 [0.62, 0.68] | 0.58 [0.56, 0.60] | 0.54 [0.52, 0.57] | 0.52 [0.50, 0.55] | 0.53 [0.50, 0.55] | 0.51 [0.49, 0.54] | 0.66 [0.64, 0.69] |
| STTC | 440 / 397 | 1.00 [1.00, 1.00] | 0.64 [0.61, 0.67] | 0.62 [0.59, 0.64] | 0.53 [0.51, 0.55] | 0.54 [0.52, 0.57] | 0.54 [0.52, 0.57] | 0.52 [0.50, 0.54] | 0.69 [0.67, 0.71] |
| CD | 378 / 338 | 1.00 [1.00, 1.00] | 0.61 [0.58, 0.64] | 0.57 [0.55, 0.59] | 0.55 [0.52, 0.57] | 0.54 [0.51, 0.56] | 0.54 [0.52, 0.57] | 0.53 [0.50, 0.55] | 0.68 [0.65, 0.70] |
| HYP | 176 / 161 | 1.00 [1.00, 1.00] | 0.60 [0.57, 0.63] | 0.58 [0.55, 0.61] | 0.55 [0.52, 0.58] | 0.55 [0.51, 0.58] | 0.55 [0.51, 0.58] | 0.52 [0.48, 0.55] | 0.69 [0.65, 0.72] |

*Table 17. Window enrichment by reference, patient-weighted mean [95% stage 12 patient-bootstrap CI].*

| Class | Window | trained | stem | amplitude |
| --- | --- | --- | --- | --- |
| NORM | QRS | 3.09 [3.04, 3.13] | 3.08 [3.04, 3.12] | 2.46 [2.43, 2.49] |
| NORM | ST | 0.42 [0.41, 0.43] | 0.58 [0.57, 0.59] | 0.70 [0.69, 0.71] |
| NORM | T | 1.20 [1.18, 1.22] | 0.90 [0.89, 0.92] | 1.02 [1.01, 1.04] |
| MI | QRS | 3.99 [3.89, 4.10] | 3.20 [3.11, 3.29] | 2.55 [2.48, 2.61] |
| MI | ST | 0.51 [0.49, 0.54] | 0.66 [0.65, 0.68] | 0.84 [0.82, 0.86] |
| MI | T | 0.48 [0.45, 0.50] | 0.74 [0.72, 0.76] | 0.88 [0.86, 0.90] |
| STTC | QRS | 2.85 [2.76, 2.93] | 3.03 [2.95, 3.10] | 2.68 [2.61, 2.74] |
| STTC | ST | 0.80 [0.77, 0.82] | 0.77 [0.76, 0.79] | 0.87 [0.85, 0.88] |
| STTC | T | 0.89 [0.86, 0.93] | 0.71 [0.69, 0.72] | 0.79 [0.78, 0.81] |
| CD | QRS | 3.51 [3.40, 3.61] | 2.99 [2.91, 3.07] | 2.60 [2.54, 2.66] |
| CD | ST | 0.82 [0.78, 0.86] | 0.75 [0.72, 0.77] | 0.84 [0.82, 0.86] |
| CD | T | 0.49 [0.48, 0.51] | 0.82 [0.80, 0.84] | 0.92 [0.90, 0.94] |
| HYP | QRS | 2.69 [2.58, 2.82] | 3.22 [3.10, 3.34] | 2.83 [2.73, 2.93] |
| HYP | ST | 0.93 [0.87, 0.98] | 0.76 [0.73, 0.79] | 0.85 [0.82, 0.87] |
| HYP | T | 0.93 [0.89, 0.97] | 0.77 [0.73, 0.80] | 0.87 [0.83, 0.90] |

Enrichment for `trained_recomputed` matched `trained` to two decimals in every cell. Stage 12 drew its own bootstrap resamples. The trained means agree with stage 10, but the intervals can differ slightly.

![Figure 8](figures/results/val_sanity.png)

*Figure 8. Window enrichment (top) and Spearman correlation of sample magnitudes with stored IG (bottom) for each reference on the validation fold. Each panel shows one class. The lower row shows medians with interquartile bars.*

Recomputing IG with the trained weights reproduced the stored maps. Across classes, median `rho_abs` was 0.9997-0.9998 (q25 ≥ 0.9995), median `rho_signed` was 0.9999 and median `rho_cell` was 1.0000. Every enrichment mean was within 0.0003 of its stored-IG value. The precision difference between TF32 and float32 was negligible beside the drop of at least 0.35 in median `rho_abs` after randomization.

Signed sample ranks were sensitive to the weights in this cascade. Class medians of `rho_signed` ranged from -0.43 to 0.38 after the head reset, from -0.04 to 0.04 at stage 2, from -0.01 to 0.02 at stage 1 and from -0.01 to 0.00 at the stem.

Sample magnitudes kept part of their rank order. Class medians of `rho_abs` were 0.60-0.65 after the head reset, 0.50-0.53 at the stem and 0.50-0.65 across all randomized levels. The model-free amplitude reference gave 0.66-0.69, above every randomized class median. With a zero baseline, the input factor $x$ remains in IG whatever the weights. This is consistent with the observed ranks, but the correlations do not quantify how much of the ranking amplitude explains. The ordering of lead-by-window cells by positive mass also stayed similar. Class medians of `rho_cell` were 0.74-0.91 across randomized levels and 0.81-0.89 for amplitude alone.

QRS enrichment across classes was 2.69-3.99 with trained weights, 2.99-3.22 with the fully random network and 2.46-2.83 with amplitude alone. An absolute QRS enrichment near 3 therefore gives insufficient evidence on its own to say what the classifier learned. These controls neither quantify how much amplitude inflates the trained QRS share nor separate amplitude from architecture. The gradient-free occlusion test in stage 11 supplies the evidence that the classifier relies on QRS.

The trained QRS point estimate exceeded the stem estimate for MI (3.99 [3.89, 4.10] vs 3.20 [3.11, 3.29]) and CD (3.51 [3.40, 3.61] vs 2.99 [2.91, 3.07]). The estimates were close for NORM (3.09 vs 3.08) and lower with trained weights for STTC (2.85 vs 3.03) and HYP (2.69 vs 3.22). These comparisons describe one cascade. Each interval applies to one reference, so the intervals do not test paired differences.

QRS enrichment did not change monotonically. Across classes it ranged from 1.75 to 2.66 at stage 4, from 1.75 to 2.29 at stage 3, from 2.86 to 3.34 at stage 1 and from 2.99 to 3.22 at the stem. STTC rose from 2.58 at the head to 2.66 at stage 4, then fell to 1.75 at stage 3.

Selected ST and T contrasts were larger with trained weights. For NORM, T enrichment was 1.20 [1.18, 1.22] with trained weights, 0.90 at the stem and 1.02 with amplitude alone. Stage 11 also confirmed T-wave evidence for NORM. T enrichment for MI and CD was 0.48 and 0.49 with trained weights, compared with 0.74 and 0.82 at the stem. NORM ST enrichment was 0.42 with trained weights, 0.58 at the stem and 0.70 with amplitude alone. For STTC, CD and HYP, the ST enrichment ratio to NORM (ratio of enrichment means) was 1.90-2.21 with trained weights, 1.29-1.34 at the stem and 1.21-1.24 with amplitude alone.

### 4.10 Noise robustness

On the clean test fold, macro AUROC was 0.925 and macro F1 was 0.741, matching the reported scores. Recomputed probabilities differed from stage 05 by at most 0.000521, within the 0.001 tolerance. From 24 down to 12 dB, the absolute change in macro AUROC was at most 0.004 for all three additive noise kinds. At 0 dB, macro AUROC changed by -0.056 with static, -0.014 with baseline wander and -0.003 with bursts (Table 18). The 0 dB burst level applies inside the bursts. They occupied a mean fraction of 0.170 of samples, giving a mean whole-record SNR of 7.8 dB.

Dropping 1, 3 and 6 leads changed macro AUROC by -0.007, -0.039 and -0.123, respectively. With 6 leads dropped, macro F1 fell further (-0.258). F1 scores decisions at the fixed stage 06 thresholds, while AUROC measures ranking. The fraction of ECG–class decisions that changed from clean increased with noise severity, reaching 0.156 with static at 0 dB and 0.229 with 6 leads dropped.

*Table 18. Test-fold performance. Δ is the perturbed value minus the clean value. Brackets give paired patient bootstrap 95% confidence intervals.*

| Condition | Macro AUROC [CI] | Δ macro AUROC [CI] | Macro F1 | Δ macro F1 [CI] | Flip rate |
| --- | --- | --- | --- | --- | --- |
| Clean | 0.925 [0.918, 0.932] | 0.000 [0.000, 0.000] | 0.741 | 0.000 [0.000, 0.000] | 0.000 |
| Baseline wander 12 dB | 0.925 [0.917, 0.931] | -0.001 [-0.001, 0.000] | 0.740 | 0.000 [-0.005, 0.004] | 0.011 |
| Baseline wander 6 dB | 0.922 [0.914, 0.929] | -0.004 [-0.005, -0.002] | 0.730 | -0.011 [-0.018, -0.004] | 0.031 |
| Baseline wander 0 dB | 0.911 [0.903, 0.919] | -0.014 [-0.017, -0.011] | 0.708 | -0.032 [-0.042, -0.023] | 0.062 |
| Static 12 dB | 0.922 [0.914, 0.929] | -0.004 [-0.005, -0.002] | 0.734 | -0.007 [-0.013, -0.001] | 0.026 |
| Static 6 dB | 0.911 [0.902, 0.918] | -0.015 [-0.018, -0.011] | 0.701 | -0.040 [-0.050, -0.029] | 0.069 |
| Static 0 dB | 0.870 [0.859, 0.880] | -0.056 [-0.064, -0.048] | 0.608 | -0.133 [-0.150, -0.117] | 0.156 |
| Burst 12 dB | 0.925 [0.917, 0.931] | -0.001 [-0.001, 0.000] | 0.739 | -0.001 [-0.005, 0.002] | 0.008 |
| Burst 6 dB | 0.924 [0.916, 0.930] | -0.002 [-0.002, -0.001] | 0.736 | -0.005 [-0.008, 0.000] | 0.013 |
| Burst 0 dB | 0.922 [0.914, 0.929] | -0.003 [-0.004, -0.002] | 0.736 | -0.005 [-0.011, 0.001] | 0.022 |
| Drop 1 lead | 0.919 [0.911, 0.926] | -0.007 [-0.010, -0.004] | 0.725 | -0.016 [-0.025, -0.006] | 0.039 |
| Drop 3 leads | 0.886 [0.877, 0.895] | -0.039 [-0.045, -0.033] | 0.659 | -0.081 [-0.097, -0.064] | 0.100 |
| Drop 6 leads | 0.802 [0.790, 0.814] | -0.123 [-0.134, -0.112] | 0.483 | -0.258 [-0.278, -0.237] | 0.229 |

Across 200 clean true-positive ECG–class pairs (40 per class), sample-level IG rankings changed even when classification performance changed little (Table 19). With static at 12 dB, macro AUROC changed by -0.004. Across classes, median clean-to-noisy Spearman correlation ranged from 0.48 to 0.56 for sample IG magnitudes (rho_abs) and from 0.95 to 0.97 for positive IG shares in lead-by-window cells aligned to the R peak (rho_cell). With static at 0 dB, the corresponding ranges were 0.17 to 0.24 and 0.70 to 0.80. The median change in the QRS share of positive IG ranged from -0.20 to -0.10. With 6 leads dropped, median rho_cell fell to 0.28 to 0.38.

With burst noise at 0 dB, positive IG concentrated in the burst samples. Burst enrichment divides the share of positive IG inside the bursts by the fraction of samples they occupy. Using identical masks, class medians ranged from 1.33 to 1.57 on noisy maps and from 0.95 to 1.02 on clean maps. Figure 9 shows performance and IG stability across noise levels.

*Table 19. Test-fold IG stability. Entries span the lowest to highest class median (40 pairs per class). Δ QRS share is the noisy share minus the clean share.*

| Condition | rho_abs | rho_cell | Δ QRS share | Burst enrichment (clean) | Burst enrichment (noisy) |
| --- | --- | --- | --- | --- | --- |
| Baseline wander 12 dB | 0.65 to 0.72 | 0.94 to 0.97 | -0.03 to -0.02 | — | — |
| Baseline wander 6 dB | 0.46 to 0.55 | 0.83 to 0.91 | -0.08 to -0.06 | — | — |
| Baseline wander 0 dB | 0.30 to 0.41 | 0.68 to 0.82 | -0.16 to -0.10 | — | — |
| Static 12 dB | 0.48 to 0.56 | 0.95 to 0.97 | -0.04 to -0.03 | — | — |
| Static 6 dB | 0.31 to 0.39 | 0.84 to 0.91 | -0.10 to -0.08 | — | — |
| Static 0 dB | 0.17 to 0.24 | 0.70 to 0.80 | -0.20 to -0.10 | — | — |
| Burst 12 dB | 0.89 to 0.91 | 0.99 to 1.00 | -0.01 to 0.00 | 0.95 to 1.02 | 1.02 to 1.15 |
| Burst 6 dB | 0.85 to 0.88 | 0.98 to 0.99 | -0.02 to -0.01 | 0.95 to 1.02 | 1.14 to 1.31 |
| Burst 0 dB | 0.80 to 0.84 | 0.95 to 0.97 | -0.04 to -0.03 | 0.95 to 1.02 | 1.33 to 1.57 |
| Drop 1 lead | 0.71 to 0.75 | 0.83 to 0.85 | 0.00 to 0.01 | — | — |
| Drop 3 leads | 0.47 to 0.49 | 0.53 to 0.59 | -0.03 to 0.02 | — | — |
| Drop 6 leads | 0.23 to 0.29 | 0.28 to 0.38 | -0.04 to 0.03 | — | — |

![Figure 9. Performance and IG stability by noise condition](figures/results/test_robustness.png)

*Figure 9. Test fold. The panels show macro AUROC against SNR for the three additive noise kinds, macro AUROC against the number of dropped leads, decision flip rate by condition and median Spearman correlation of IG magnitudes by class and condition.*

On ECGs without added noise, macro AUROC was 0.921 for the 513 ECGs with any PTB-XL annotator noise label and 0.927 for the 1,645 with none. The difference was -0.006 [-0.025, 0.011]. Relative to the unlabelled group, differences were -0.001 [-0.022, 0.021] for baseline drift, -0.008 [-0.034, 0.013] for static noise and -0.025 [-0.105, 0.031] for burst noise. Every difference interval included 0. Only 2 ECGs carried the `electrodes_problems` label, so this group was unevaluated. These annotator labels are distinct from stage 02 QC flags. One ECG can carry several labels, so the single-label groups overlap, but each is compared with the same group of ECGs without a label. The groups differ in case mix, so the comparisons are descriptive.

## 5. Discussion

**RQ1.** ResNet1D classified the five superclasses with a test macro AUROC of 0.925 and a macro AUPRC of 0.820. This is in the range of the PTB-XL benchmark. NORM was the easiest class. HYP was the hardest, with the fewest positives (262 in test), the lowest AUPRC (0.669) and the lowest validation threshold (0.20). The errors show a bias toward predicting NORM and STTC (more FP than FN) and toward missing CD (more FN than FP).

**RQ2.** Zero-baseline IG tends to follow amplitude, so QRS dominance across all classes is expected [8, 9]. The class signal emerges when shares are compared with NORM. STTC, CD and HYP put 2.1-2.3 times the NORM share on the ST window. HYP highlights V5, V1 and V6, which contribute to the Sokolow-Lyon voltage criterion [10]. CD emphasizes V1 and the inferior leads III and aVF, and its wider beat profile agrees with prolonged QRS in conduction disturbances. MI partly matches ECG criteria through its strong QRS attribution, consistent with changes in established infarction. STTC shows the weakest agreement, with ST and T enrichment below 1 despite its higher ST share relative to NORM. Occlusion confirms reliance on QRS and T-wave evidence for NORM, while the STTC result gives no support for preferential reliance on ST or T. Earlier ECG attribution studies motivate this dataset-wide comparison and further sanity checks [6, 7].

**RQ3.** Masking the high-attribution window lowered the probability 2.3 times more than masking a control window, with p = 6.6 × 10⁻⁶ over 98 patients. When we masked every beat, QRS alone exceeded time-matched controls in every class with both fills (7.2-24.1 excess logit units per unit time). This gradient-free result confirms QRS reliance, although amplitude may still inflate its IG share. For STTC, removing ST or T had less effect than the controls, so the evidence points mainly to QRS, possibly because QRS changes accompany ST-T changes. Median window rho was positive in every class. It ranged from 0.26 to 0.83 with zero fill (lowest for MI) and from 0.14 to 0.66 with interpolation (lowest for STTC at 0.14 vs 0.26 for MI). Median lead rho ranged from 0.38 to 0.65, and every rank-agreement test (Table 15) had a one-sided Wilcoxon p below 1e-14.

QRS enrichment near 3 also arose in the fully random network, so this value alone cannot tell us what the classifier learned. NORM T enrichment and the ST enrichment ratios of STTC, CD and HYP to NORM were larger with trained weights than in either control. Because strong QRS enrichment survived randomization, a report should cite a region as evidence for a prediction only when it shows a contrast against a reference group and occlusion confirms its role.

For RQ3, static at 12 dB preserved the ranking of lead-by-window shares more closely than the ranking of individual samples. At 0 dB, bursts drew positive IG into the affected samples. Reports should therefore cite evidence aggregated over windows and confirmed by occlusion. A single heatmap peak can move with the noise.

**Overfitting.** The validation loss started to rise after epoch 12 while the validation AUROC stayed nearly flat. Early stopping and checkpoint selection handled this, but stronger regularization or data augmentation could help in future runs.

## 6. Limitations

- **One run.** All results come from one training run with seed 42. The atlas bootstrap measures patient-level uncertainty for this fitted model.
- **Labels.** Labels come from PTB-XL annotations, not from confirmed clinical diagnoses. Decision D1 counts a class as positive even at SCP likelihood 0, so some positives are uncertain.
- **Explanations.** The atlas uses only positive IG and a single zero baseline. Fixed R-relative windows approximate cardiac phases and do not delineate individual waves. The local occlusion test checks model sensitivity on sampled windows. The clinical meaning of the heatmaps remains unverified.
- **Subgroups.** Several subgroup cells have few positives. The QC-flagged group has 71 ECGs, and ECGs without a QC flag can still contain noise.
- **Atlas fold.** The atlas uses the validation fold, which also selected the checkpoint and thresholds.
- **Scope.** This run used only the unfiltered signal at 100 Hz and one architecture. The filtered variant remains to be evaluated. The Streamlit viewer displays ECGs, predictions, optional IG heatmaps and available cohort evidence by window.
- **Occlusion.** Shifted control masks can overlap other waves, including QRS. A negative excess means that the target mask lowered the logit less than the same mask elsewhere on average. Occluded inputs are out of distribution. Both fills found the same positive windows within each class and ranked QRS first by excess per unit time in every class, reducing uncertainty about the fill. Logit drops are not calibrated across classes.
- **Parameter randomization.** We ran one seeded cascade, with no independent layer resets or repeated cascades. The intervals describe each reference separately.
- **Noise robustness.** We tested synthetic perturbations with one seed per level. Powerline interference and recordings of muscle noise or electrode motion remain untested. IG stability covers 40 clean true-positive pairs per class. Comparisons by PTB-XL annotator noise label are descriptive.
- **Use.** This is research code. Do not use it for clinical decisions.

## 7. Reproducibility

Stages 00-09 ran with commit `39b96a809` of branch `develop`. Stage 10 ran with commit `48d122dca` of branch `develop`. Stage 11 ran with commit `6793ad9d6` of branch `develop` on CUDA in float32 (TF32 off). Stage 12 ran with commit `d9e44162f` of branch `develop` on CUDA in float32 (TF32 and autocast off). Stage 13 ran on CUDA in float32 (TF32 off) with stage 13 code identical to commit `775de529d`; its summary does not record a commit. The maximum absolute difference from the published test probability was 5.2e-4 (tolerance 1e-3). The data configuration hash is `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b`. The checkpoint SHA256 is `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86`. The commands below reproduce the run from the repository root. For a GPU, install the CUDA build of PyTorch before the project.

```powershell
python scripts/prepare_data.py --config configs/data.yaml
python scripts/05_train.py --data-config configs/data.yaml --train-config configs/train.yaml --run-name ptbxl_raw_v1
python scripts/06_evaluate.py --run-dir artifacts/runs/ptbxl_raw_v1 --splits val test --device cuda
python scripts/07_explain.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/08_verify_explanations.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/09_error_analysis.py --run-dir artifacts/runs/ptbxl_raw_v1 --split test --top-k 10
python scripts/10_attribution_atlas.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml
python scripts/11_window_occlusion.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/12_sanity_check.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/13_noise_robustness.py --run-dir artifacts/runs/ptbxl_raw_v1 --robustness-config configs/robustness.yaml --explain-config configs/explain.yaml --device cuda
```

GPU training is not bit-exact across hardware and library versions, so a rerun can differ slightly in the last digits.

## 8. Conclusion

The full pipeline ran end to end on PTB-XL. A 3.9 M-parameter ResNet1D reached a test macro AUROC of 0.925, which is comparable to the published benchmark. Integrated Gradients highlighted inputs that the model demonstrably uses, as the occlusion test confirmed. The heatmaps also show that attribution can fall on artifacts, so they need careful reading. The validation atlas shows QRS dominance consistent with the amplitude bias of zero-baseline IG and class differences across leads, windows and beat profiles. All-beat occlusion confirmed QRS reliance in every class and T-wave evidence for NORM, while the ST and T windows for STTC fell below time-matched controls. Both the fully random network and amplitude alone gave strong QRS enrichment, while NORM T enrichment and the ST enrichment ratios of STTC, CD and HYP to NORM were larger with trained weights. Across all three additive noise kinds, test macro AUROC changed by at most 0.004 from 24 down to 12 dB, with changes of -0.056 for static at 0 dB and -0.123 for loss of 6 leads. The next steps are repeated seeds, the filtered-signal ablation and tests with recorded noise.

## References

1. Wagner et al., 2020. "PTB-XL, a large publicly available electrocardiography dataset". Scientific Data.
2. Strodthoff et al., 2021. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL". IEEE Journal of Biomedical and Health Informatics. Benchmark values in section 4.2 are from Table II of arXiv:2004.13701 (read 2026-11-29).
3. Sundararajan et al., 2017. "Axiomatic Attribution for Deep Networks". Proceedings of ICML.
4. He et al., 2016. "Deep Residual Learning for Image Recognition". Proceedings of CVPR.
5. Kokhlikyan et al., 2020. "Captum: A unified and generic model interpretability library for PyTorch". arXiv:2009.07896.
6. Wagner, Mehari, Haverkamp and Strodthoff, 2024. "Explaining deep learning for ECG analysis: building blocks for auditing and knowledge discovery". Comput Biol Med 176:108525.
7. Arends et al., 2026. "Signal or noise? Evaluating commonly used attribution methods for explaining deep neural networks in electrocardiogram classification". Eur Heart J Digit Health 7(3), doi:10.1093/ehjdh/ztag038.
8. Gumpfer et al., 2026. "Beyond local inspection: global, guideline-grounded evaluation of post-hoc XAI methods for ECG classification". arXiv:2607.24035.
9. Sturmfels, Lundberg and Lee, 2020. "Visualizing the impact of feature attribution baselines". Distill.
10. Sokolow and Lyon, 1949. "The ventricular complex in left ventricular hypertrophy as obtained by unipolar precordial and limb leads". Am Heart J 37:161-186.
11. Efron and Tibshirani, 1993. "An Introduction to the Bootstrap". Chapman & Hall.

## Appendix: training history

*Table 20. Training history by epoch.*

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
