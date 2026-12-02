# Where Does a 12-Lead ECG Classifier Look? A Patient-Weighted Attribution Atlas and Faithfulness Audit of Integrated Gradients on PTB-XL

**Working paper, version of 2026-12-02.** Project: *Explainable ECG-Based Heart Failure Prediction with Evidence-Grounded Report Generation*. Code: branch `develop`, commits `39b96a809` (stages 00-09), `48d122dca` (stage 10), `6793ad9d6` (stage 11), `d9e44162f` (stage 12) and `775de529d` (stage 13). Run: `ptbxl_raw_v1`, checkpoint SHA256 `b7489d1b…1f86`.

Vietnamese version: [PAPER.vi.md](PAPER.vi.md).

> **Status of the results.** Sections 4.2-4.9 report completed runs of stages 05-12 on the full PTB-XL dataset. No number in this paper is a projection.

---

## Abstract

**Background.** ECG reports that cite a waveform as evidence require explanations faithful to the classifier. Integrated Gradients (IG) can follow signal amplitude.

**Methods.** We trained a 3.85 M-parameter ResNet1D on PTB-XL 1.0.3 (100 Hz, 12 leads, five diagnostic superclasses). We computed zero-baseline IG (50 steps) for all classes on 2,146 validation ECGs. A patient-weighted atlas summarized positive IG by lead and window. We tested local and all-beat occlusion, compared trained IG with cumulative parameter resets and amplitude alone, and stress-tested noise and lead loss on test ECGs.

**Results.** Test macro AUROC was 0.925 (point estimates for benchmark deep models 0.921-0.930), macro AUPRC 0.820 and macro F1 0.741. In 2,267 true-positive pairs, QRS held 37-58% of positive IG in 13-15% of the time, giving 2.7-4.0 enrichment across classes. Only NORM had T enrichment above 1. The ST share of STTC, CD and HYP was 2.1-2.3 times the NORM share. HYP concentrated on V5, V1 and V6, the Sokolow-Lyon leads. Locally occluding the highest-attribution window reduced probability 2.3 times as much as controls (0.028 vs 0.012, one-sided Wilcoxon p = 6.6 × 10⁻⁶ over 98 patients). With both all-beat fills, QRS was the only window above controls in every class; the only other was T, for NORM. For STTC, the ST and T logit drops were below controls. In stage 12, at the fully random stem, median signed Spearman ρ was near 0 in every class. QRS enrichment was 2.99-3.22 for the random network, 2.46-2.83 for amplitude alone and 2.69-3.99 with trained weights. Across additive noises, macro AUROC stayed within 0.004 of clean down to 12 dB (−0.056 for static at 0 dB and −0.123 for 6 dropped leads), while static 12 dB gave median IG correlations of 0.48–0.56 by sample and 0.95–0.97 by lead-by-window cell (40 true-positive pairs per class).

**Conclusions.** IG was faithful in a weak, local sense. Occlusion confirmed QRS reliance across classes and T-wave evidence for NORM. Absolute QRS enrichment near 3 also arose without trained weights. NORM T enrichment and the ST enrichment ratios of STTC, CD and HYP to NORM were larger with trained weights than in either control. ECG reports should cite evidence that passes both contrast and faithfulness checks.

**Keywords:** electrocardiogram, explainable AI, Integrated Gradients, attribution faithfulness, PTB-XL, ResNet, heart failure, report generation.

---

## 1. Introduction

### 1.1 Clinical motivation

Heart failure (HF) affects tens of millions of people worldwide. Its diagnosis starts with simple tests, and the 12-lead ECG is one of them. The 2021 ESC guideline recommends an ECG in every patient with suspected HF, because a completely normal ECG makes HF unlikely [1]. AI-enabled ECG (AI-ECG) has made this signal much more useful. A convolutional network detected left ventricular systolic dysfunction from the ECG alone [2], and a 2025 model trained on more than a million ECG-echocardiogram pairs detected structural heart disease, outperformed cardiologists in a controlled reading and was tested prospectively [3]. Before these, deep networks reached cardiologist-level arrhythmia detection [4] and automatic 12-lead diagnosis [5].

PTB-XL [6] is the standard public benchmark for multi-label 12-lead ECG classification, with a documented label hierarchy, recommended patient-level folds and a published benchmark [7]. Since 2024 the field has moved toward *foundation models* pretrained on millions of ECGs: ECGFounder (10.7 M ECGs, NEJM AI 2025) [8], ECG-FM (JAMIA Open 2025) [9] and HuBERT-ECG (9.1 M ECGs) [10]. An ICLR 2026 benchmark of eight such models across 26 tasks found that only three consistently beat strong supervised baselines, and that a compact 3.8 M-parameter state-space model was competitive with them [11]. A 2026 study showed that published 12-lead foundation models lose 12-35 AUROC points when only one or two leads are available [12]. Model size alone does not settle the question of what these networks rely on.

### 1.2 The explanation gap

Two developments make faithful explanation urgent. First, regulation: the EU AI Act (Regulation 2024/1689) classifies most medical AI as high-risk and requires transparency and human oversight [13]. Second, *ECG report generation* with multimodal language models: MEIT [14], ECG-Chat [15], PULSE [16] and GEM [17] produce free-text interpretations. GEM (NeurIPS 2025) explicitly grounds its statements in heartbeat-level features. A report that says "ST depression in V5-V6 supports the prediction" is only trustworthy if the model's decision actually depended on that region. Otherwise the report is a plausible story, not evidence.

Post-hoc attribution methods such as Integrated Gradients (IG) [18] are the usual source of such evidence. Their reliability is in doubt. Saliency maps can survive the randomization of model weights [19]. They can depend strongly on the baseline [20]. They can change under input shifts that do not change the model [21]. For ECGs specifically, a 2026 study of 12 attribution methods on 873,710 median-beat ECGs found low agreement between methods and instability across model variants [22]. Another 2026 study of 13 gradient-based methods on PTB-XL found that methods transferred from computer vision follow signal amplitude rather than clinical relevance, and that 9 of the 13 methods fall below chance for at least one condition [23]. Explanations are often judged by how plausible they look. Plausibility is not faithfulness [24, 25].

### 1.3 This work

This paper audits IG for a standard 12-lead classifier on *the full validation fold* rather than by inspecting single heatmaps. We ask three questions, taken from the project proposal:

- **RQ1 (classification).** How well does a ResNet1D classify 12-lead ECGs into the five PTB-XL diagnostic superclasses?
- **RQ2 (explanation).** Which leads and which phases of the cardiac cycle receive positive IG attribution for each class, measured over all patients rather than chosen examples?
- **RQ3 (verification).** Do the regions with high IG attribution influence the model output more than control regions do, and does the attribution pattern depend on the trained weights?

**Contributions.**

1. **A reproducible, provenance-checked pipeline** (stages 00-12). Each stage checks the hashes of its inputs (checkpoint, thresholds, predictions, processed arrays, attribution index) and publishes a completion marker last, so results from different runs cannot be mixed silently (Section 3.8).
2. **A patient-weighted attribution atlas** of all 2,146 validation ECGs (10,730 attribution maps). It partitions positive IG by lead and fixed R-relative window, reports *enrichment* (attribution share ÷ time share) with patient-level bootstrap intervals, and averages beats around the R peak (Sections 3.6 and 4.6).
3. **Faithfulness tests.** Local occlusion shows that IG is faithful in a weak sense (Section 4.7, Table 13). A gradient-free test occludes each window across all beats using two fills and time-matched circular-shift controls (Sections 3.7 and 4.8).
4. **Amplitude coupling and parameter randomization.** A short derivation shows why zero-baseline IG favours high-amplitude samples, which can inflate the QRS share in every class (Section 3.5). We tested how sample ranks, lead-by-window ranks and window enrichment changed under cascading parameter randomization and compared them with amplitude alone (Sections 3.7 and 4.9).
5. **Contrastive reading of the atlas.** The class-specific information is in the contrasts between classes, not in the absolute window shares. These contrasts match known ECG criteria for HYP and CD, partly match for MI and are weak for STTC (Section 4.11).

PTB-XL has no HF or ejection-fraction labels, so this paper does not predict HF. MI and left ventricular hypertrophy are two of the most common substrates of HF [1]. The explanation and verification tools here are the base for the HF and report-generation stages planned in Section 6.

---

## 2. Related Work

### 2.1 Deep learning for 12-lead ECG classification

End-to-end convolutional networks on raw ECG waveforms are now standard [4, 5]. On PTB-XL, Strodthoff et al. [7] benchmarked convolutional, recurrent and wavelet models on the recommended folds. For the five-superclass task at 100 Hz, the best test macro AUROCs were 0.930 (`resnet1d_wang`), 0.928 (`xresnet1d101`) and 0.927 (LSTM). Self-supervised pretraining on ECGs improved downstream results [26]. Our model is a plain ResNet [27] adapted to one-dimensional signals. We deliberately do not chase the state of the art, because the audit is the contribution.

### 2.2 ECG foundation models (2024-2026)

ECGFounder [8] trained a supervised RegNet-style CNN on about 10.7 M ECGs with 150 labels from the Harvard-Emory ECG Database. ECG-FM [9] combined masked reconstruction and contrastive learning on about 1.5 M ECGs and reported AUROC 0.929 for LVEF ≤ 40%. HuBERT-ECG [10] adapted the HuBERT speech model to 9.1 M ECGs from four countries. Independent benchmarks are sobering. Al-Masud et al. [11] found that only three of eight foundation models consistently beat supervised baselines in adult ECG interpretation, and that large gaps remain in structure, outcome and patient characterization tasks. Coppola et al. [12] reported zero-shot AUROCs of 0.41-0.81 for published models on point-of-care data. Filice et al. [28] argued for benchmarks that look past accuracy at the learned representations. These results motivate auditing *what* a model uses, at any scale.

### 2.3 Attribution methods and their evaluation

Gradient-based attributions include saliency maps [29], Grad-CAM [30], Layer-wise Relevance Propagation (LRP) [31] and Integrated Gradients [18]. IG satisfies completeness (attributions sum to the difference in output between input and baseline) and implementation invariance [18]. Its result depends on the baseline [20]. Perturbation methods such as occlusion [32] measure output changes directly but must handle the out-of-distribution inputs they create. Evaluation protocols include parameter-randomization sanity checks [19], remove-and-retrain [33] and robustness checks [21]. Doshi-Velez and Kim [25] separate application-, human- and function-grounded evaluation. Ghassemi et al. [24] warned that explanations in health care are often mistaken for justification.

### 2.4 Explainable AI for ECGs

Suh et al. [34] proposed ECG-specific localization and degradation metrics for eleven attribution methods. Wagner et al. [35] combined local attributions with global, concept-based analyses on PTB-XL and its successors. They proposed sanity checks for ECG explanations and used dataset-wide statistics to test agreement with cardiologists' decision rules. Arends et al. [22] (EHJ Digital Health, 2026) found poor agreement and limited reliability across 12 methods and recommended task-specific sanity checks. Gumpfer et al. [23] (2026) scored 13 gradient-based methods against guideline-derived reference regions on PTB-XL and found amplitude-driven attribution: mean Spearman correlations with amplitude up to 0.69, and for ischemia, ST-segment relevance between 4.6% and 63.8% depending on the method. Getnet et al. [36] proposed a shift-invariant baseline and aggregated relevance by cardiac phase.

Our atlas is closest to the dataset-wide analyses of [35] and [23]. It differs in three ways. (i) It weights patients, not ECGs or beats, so patients with many ECGs do not dominate. (ii) It normalizes by the time each window occupies (enrichment), which separates "the model looks here" from "this window is long". (iii) It sits in a pipeline with explicit provenance checks and an all-beat occlusion test of the same windows.

### 2.5 ECG-language models and evidence-grounded reports

MEIT [14] introduced instruction tuning of language models for ECG report generation with ECG-report pairs. ECG-Chat [15] aligned an ECG encoder with a large language model for diagnosis and structured reports. PULSE [16] targeted ECG *images* and introduced the ECGBench benchmark. GEM [17] combined raw signals, plotted ECGs and text, and trained on heartbeat-level grounded instructions. These systems ground text in *features* of the signal. They do not test whether the classifier's decision depended on those features. We argue that evidence for a report should pass a faithfulness test such as the ones in this paper.

### 2.6 AI-ECG for heart failure

AI-ECG detects reduced ejection fraction [2] and, with large paired echocardiography datasets, a broad range of structural heart diseases [3]. ECG-FM [9] also reports LVEF prediction. The proposed project extends from PTB-XL superclasses toward HF-related targets (Section 6).

---

## 3. Methodology

Stages 00–04 prepare the metadata, audit waveforms and verify the split arrays. Stages 05–06 train and evaluate the classifier. Stages 07–09 compute explanations, test them locally and examine prediction errors. Stages 10–13 build the attribution atlas and audit faithfulness and noise robustness. The Streamlit viewer displays individual ECGs alongside class-level evidence.

![Figure 1](figures/paper/pipeline.png)

*Figure 1. Pipeline from all 21,799 source ECGs to the viewer. Solid arrows show selected file dependencies. The dashed arrow marks run order.*

### 3.1 Data

#### 3.1.1 Source and variables

We used PTB-XL 1.0.3 [6] at 100 Hz. Each record is a 10 s, 12-lead ECG (leads I, II, III, aVR, aVL, aVF, V1-V6), stored as a 12 × 1,000 array.

PhysioNet distributes the same recordings at 100 Hz and 500 Hz. The release contains 21,799 ECGs from 18,869 patients. Each row of `ptbxl_database.csv` links a recording to its patient, demographics, height and weight, annotated codes, acquisition notes, assigned fold and waveform paths. The code catalogue `scp_statements.csv` gives each code's meaning and diagnostic group.

Height and weight are often missing. Age 300 masks ages over 89. The quality fields contain free text, and a blank field means that no issue was recorded. Diagnostic codes capture annotations in the source reports and do not establish confirmed diagnoses. Appendix G defines the fields used in this study.

#### 3.1.2 Labelling and cleaning decisions

Labels are the five diagnostic superclasses NORM, MI, STTC, CD and HYP, derived from `scp_codes` and `scp_statements.csv`. A record can have several labels (Table 1 gives positive counts by superclass and split). We counted a superclass as positive even when the SCP likelihood was 0 (decision D1). We excluded the 411 records without a diagnostic superclass (decision D2).

**Table 1.** Positive ECGs by diagnostic superclass and split.

| Superclass | Positives, all splits | Validation positives | Test positives |
| --- | --- | --- | --- |
| NORM | 9,514 | 955 | 963 |
| MI | 5,469 | 540 | 550 |
| STTC | 5,235 | 528 | 521 |
| CD | 4,898 | 495 | 496 |
| HYP | 2,649 | 268 | 262 |

**Table 2.** Rules for assigning targets, retaining ECGs and preparing model inputs.

| Decision | Rule | Effect |
| --- | --- | --- |
| D1 | A diagnostic code makes its superclass positive even at likelihood 0, which means the report supplies no likelihood estimate. For comparison with the earlier analysis, D1 also tallies positives at likelihood ≥ 30. | Table 1 gives the positive counts. The change attributable to this rule was not counted. |
| D2 | Keep every source ID in the metadata for traceability. Mark records without a diagnostic superclass with `included=False` and `exclusion_reason=no_superclass`. | 411 ECGs excluded from modelling. |
| D3 | Use unfiltered mV signals for benchmark comparability and to preserve acquisition noise. For comparison, apply a zero-phase Butterworth band-pass filter of order 3 at 0.5–40 Hz to a separate copy. | Not counted. |
| D4 | Exclude unreadable waveforms, header violations and nonfinite samples. Flag flat leads, extreme amplitudes, plateaus, clipping and high variance to retain unusual waveforms for study. | No ECG removed for these flags alone. |
| D5 | Fit a separate per-lead z-score for each signal variant on training data. Reuse it on every split to prevent leakage. | Not counted. |

#### 3.1.3 Splits and leakage control

Before exclusion, training comprised 17,418 ECGs from 15,023 patients, validation 2,183 ECGs from 1,942 patients, and test 2,198 ECGs from 1,904 patients.

The split follows the recommended patient-level folds: folds 1-8 for training (17,084 ECGs), fold 9 for validation (2,146) and fold 10 for testing (2,158). No patient appears in two splits.

We used the training means and standard deviations for each lead when normalizing validation and test ECGs.

![Figure 2](figures/paper/data_flow.png)

*Figure 2. Patient-level folds for all 21,799 ECGs. Removing records without a diagnostic superclass leaves 21,388 ECGs across training, validation and test.*

### 3.2 Preprocessing and model

The input is the unfiltered signal in mV, z-scored per lead with the mean and standard deviation of the training fold. In z-score space, 0 equals the training mean of each lead.

The ResNet1D [27] has a stem (convolution with kernel 7 and stride 2, batch normalization, ReLU, max pooling), four residual stages of two basic blocks with 64, 128, 256 and 512 channels (each new stage halves the time axis), global average pooling, dropout 0.2 and a linear layer with five logits. It has 3,851,397 parameters.

![Figure 3](figures/paper/resnet1d.png)

*Figure 3. ResNet1D for the 21,388 included ECGs. The diagram follows a single standardized waveform through the residual stages, temporal pooling and linear layer to its superclass logits.*

### 3.3 Training, thresholds and metrics

We minimized `BCEWithLogitsLoss` with AdamW (learning rate 10⁻³, weight decay 10⁻⁴, batch 64, at most 50 epochs). The learning rate was halved when the validation macro AUROC plateaued for 3 epochs, and training stopped after 10 epochs without improvement. The checkpoint is the epoch with the best validation macro AUROC. The seed was 42, and training ran on an RTX 3090.

Per-class decision thresholds were chosen on the validation fold from {0.05, 0.10, …, 0.95} by maximum F1 (ties go to the value closest to 0.5, then to the lower one). We report AUROC, AUPRC, F1, precision, recall and Hamming loss. The test fold was used once.

### 3.4 Integrated Gradients

For class c with logit $f_c$, input $x \in \mathbb{R}^{12 \times T}$ and baseline $x'$, IG [18] assigns to lead $\ell$ and sample $t$

$$
A_{\ell,t} \;=\; (x_{\ell,t} - x'_{\ell,t}) \int_0^1 \frac{\partial f_c\big(x' + \alpha (x - x')\big)}{\partial x_{\ell,t}} \, d\alpha ,
\qquad \sum_{\ell,t} A_{\ell,t} = f_c(x) - f_c(x') .
$$

We used Captum [37] on the pre-sigmoid logit, the zero baseline (the per-lead training mean), 50 Gauss-Legendre steps, and every validation ECG for every class: 2,146 × 5 = 10,730 maps of size 12 × 1,000.

### 3.5 Why zero-baseline IG favours high amplitude

With $x' = 0$ the definition becomes

$$
A_{\ell,t} = x_{\ell,t} \cdot \bar g_{\ell,t}, \qquad \bar g_{\ell,t} = \int_0^1 \partial_{\ell,t} f_c(\alpha x)\, d\alpha .
$$

The attribution is the input value multiplied by a path-averaged gradient. In z-score space $x_{\ell,t}$ is the deviation from the lead mean, and the QRS complex holds the largest deviations. Unless $\bar g$ is systematically smaller at QRS samples, attribution mass follows amplitude. When path-averaged gradients have comparable magnitudes, smaller input deviations yield smaller attribution magnitudes. Low-amplitude regions such as the PR and ST segments, whose clinical meaning lies in small deviations from the isoelectric line, therefore tend to receive little attribution. This is not a flaw of the implementation. It is the expected behaviour of the method, and it matches the amplitude-driven attribution reported in [23]. Therefore we read absolute window shares with caution and compare classes (Section 4.11).

### 3.6 The attribution atlas (stage 10)

**Cohorts.** A (ECG, class) pair is *predicted* when the class probability reaches its validation threshold, and *true positive* when, in addition, the label is 1 (Table F1). All atlas figures (Figures 10 and 11) use the true-positive cohort.

**R peaks and windows.** We detected R peaks on the envelope $e_t = \sum_\ell |x_{\ell,t} - \operatorname{median}(x_\ell)|$ with `scipy.signal.find_peaks`, a minimum distance of 0.3 s and a prominence of $0.35\,(P_{99}(e) - \operatorname{median}(e))$. Around each peak, fixed half-open windows (in ms) are P [−250, −120), PR [−120, −50), QRS [−50, 60), ST [60, 180) and T [180, 400). Where beats overlap, the priority is QRS > ST > PR > T > P. All remaining samples are "other". These windows approximate the cardiac phases. They are not a delineation of individual waves.

**Shares.** Only positive attribution is counted, $[A]_+ = \max(A, 0)$. For window $w$ and lead $\ell$,

$$
s_{\ell,w} = \frac{\sum_{t:\,w(t)=w} [A_{\ell,t}]_+}{\sum_{\ell',t'} [A_{\ell',t'}]_+}, \qquad
s_w = \sum_\ell s_{\ell,w}, \qquad
\tau_w = \frac{|\{t : w(t) = w\}|}{T}.
$$

**Patient weighting and enrichment.** We first average within patient, then across patients. Enrichment is

$$
E_w = \frac{\frac{1}{P}\sum_{p} \bar s_{p,w}}{\frac{1}{P}\sum_{p} \bar \tau_{p,w}} ,
$$

where $\bar s_{p,w}$ and $\bar\tau_{p,w}$ are patient means. $E_w > 1$ means that window $w$ receives more positive attribution than its duration alone predicts. A 95% interval comes from 1,000 bootstrap resamples of whole patients [38] when at least 10 patients qualify. Lead × window cells use pairs with positive mass and at least 3 detected beats.

**Beat profile.** For each pair we summed positive attribution over leads, cut segments from −300 ms to +500 ms around every complete beat, summed them and normalized to unit mass. Profiles were then averaged within and across patients.

### 3.7 Faithfulness tests

Figure 4 shows how the validation atlas and its faithfulness tests relate to the noise audit on the test fold.

![Figure 4](figures/paper/xai_audit.png)

*Figure 4. Validation ECGs supply the class-specific IG maps, patient-weighted atlas and faithfulness tests. The dashed branch marks the test-fold audit of synthetic noise and lead loss.*

**Stage 08: local window occlusion (completed).** From the predicted pairs of the validation fold we sampled 100 pairs. In each, we found the 0.5 s window (50 samples, step 25) with the largest positive attribution summed over all leads, and drew a random non-overlapping control window of the same size. Each window was set to 0 (the training mean) on all 12 leads. A one-sided Wilcoxon signed-rank test [39] compared the per-patient mean of (drop in the high window − drop in the control window) against zero.

**Stage 11: window-level occlusion with time-matched controls.** For every true-positive pair with at least 3 detected beats and finite IG shares, every R-relative window $w$ is occluded *in all beats and all leads at once*. Two fills are used, because each creates a different kind of out-of-distribution input: *zero* (the training mean) and *linear interpolation* across each masked run, which removes the waveform shape but keeps baseline continuity. The effect is the logit drop $\Delta_w = f_c(x) - f_c(\tilde x_w)$. We use logits rather than probabilities, because true-positive probabilities near 1 saturate. Each window gets five *time-matched controls*: the same mask circularly shifted by a random offset, so it has exactly the same number and length of masked segments at other phases of the cycle. The excess drop $\Delta_w - \bar\Delta_w^{\text{ctrl}}$ and its time-normalized form, divided by $\tau_w$, are compared with IG enrichment. We report patient-weighted means, patient bootstrap intervals and one-sided Wilcoxon tests with Holm correction [40] over the family of 60 window × class × fill tests. The test also measures rank agreement (Spearman ρ, per pair) between IG window shares and occlusion drops, and between IG lead shares and single-lead occlusion drops. For the lead comparison, we occlude each lead alone over the whole recording and use its raw logit drop. We recompute the original probability in float32 and check it against the published value (Section 3.8).

**Stage 12: cascading parameter randomization.** For the same eligible true-positive pairs as stage 11, we used the stored stage 07 IG (`trained`) as the reference map and recomputed IG with trained weights as a precision control (`trained_recomputed`). In one cumulative cascade [19], we called `reset_parameters` on every submodule of the head, then residual stages 4, 3, 2 and 1, then the stem. BatchNorm running statistics were reset too. Each level retained the earlier resets, so the stem was fully random. The seeds were 42001-42006 in order (`xai.seed * 1000 + i`). The last reference, `amplitude`, was the absolute z-scored input ($|x|$) and used no model. IG used the stage 07 settings (zero baseline, 50 steps, seed 42, internal batch size 64). For each pair, we computed Spearman ρ against stored IG for magnitudes (`rho_abs`) and signed values (`rho_signed`) across 12 × 1,000 samples, and for positive attribution mass across 12 × 6 lead-by-window cells (`rho_cell`). For each reference, we divided the patient-weighted attribution share by the patient-weighted time share as in stage 10 and drew 1,000 patient-bootstrap resamples.

### 3.8 Provenance and reproducibility

Each stage records and checks fingerprints of its inputs: the checkpoint SHA256, the data-configuration hash, the SHA256 of the processed arrays against the preparation manifest, the attribution index and its seed, and the thresholds and prediction files. Stage 10 also checks that the two published probability files agree within 10⁻⁴; the maximum difference on this run was 0.0. The published probabilities were computed on an RTX 3090 with PyTorch's default TF32 convolution arithmetic, which differs from full float32 by at most 3.6 × 10⁻⁴ on this run. Stage 11 therefore computes in float32 (TF32 off) and requires each recomputed probability to match the published one within 10⁻³. The check is meant to catch a different model or input, not arithmetic rounding. Each stage deletes its old completion marker before it computes, and writes the new marker last. A failed run therefore never leaves outputs that look current. All results come from one training run (seed 42).

Stage 12 recomputes IG on CUDA in float32 with TF32 and autocast off and checks four quantities before replacing outputs: the SHA256 digest of all stored stage 07 attribution files against the stage 10 fingerprint, the sidecar IG settings against the stage 10 provenance, the trained probabilities against the published values (tolerance 10⁻³, maximum difference 3.6 × 10⁻⁴), and the per-pair IG shares from stored maps against the stage 10 pairs CSV (maximum difference 0.0). After computing enrichment, it also checks that the trained means match stage 10 within 10⁻⁹.

### 3.9 Noise robustness (stage 13)

We added sinusoidal baseline wander, Gaussian static or Gaussian bursts at 24, 18, 12, 6 and 0 dB to test ECGs in mV before z-scoring with training statistics. SNR expresses the mean per-lead signal variance divided by noise power in decibels. For bursts, noise power was measured inside the bursts. We omitted powerline interference because 50 Hz is the Nyquist frequency at 100 Hz. For dropout we set 1, 3 or 6 random leads to 0 mV without recomputing derived leads. Record-specific random streams paired realizations across levels within each noise kind. These synthetic perturbations stress-test the model without simulating clinical recording noise or PTB-XL annotator labels.

We measured changes in macro AUROC and F1, the decision flip rate at stage 06 thresholds and mean absolute probability change, with 95% percentile intervals from 1,000 paired patient bootstrap draws. We reused 40 clean true-positive ECG–class pairs per class across conditions (one ECG per patient within class). IG used a zero baseline, 50 steps, internal batches of 64 and seed 42. We compared clean and noisy maps by Spearman correlation of sample magnitudes (ρ<sub>abs</sub>) and lead-by-window shares (ρ<sub>cell</sub>), changes in positive QRS/ST shares and burst enrichment. Separately, we compared clean macro AUROC descriptively by PTB-XL annotator noise label.

---

## 4. Results

### 4.1 Exploratory data analysis

#### 4.1.1 Label distribution and imbalance

Of the 21,799 source ECGs, 21,388 carry a diagnostic superclass. The metadata EDA counted a class whenever its diagnostic code was present, regardless of likelihood. The exploratory notebook excluded ECGs with invalid weight measurements and counted up to 4 fewer ECGs per class than Table 1 (9,510 versus 9,514 for NORM). NORM is the most frequent label and HYP the rarest across all splits.

![Figure 5](eda/figures/metadata_eda/superclass_distribution.png)

*Figure 5. ECGs per diagnostic superclass among the 21,380 labelled recordings retained by `notebooks/01_metadata_eda_v2.ipynb`. An ECG can contribute to several bars.*

**What this means for the model.** Macro AUROC gives each class equal weight, and validation sets a separate decision threshold for each class.

#### 4.1.2 Multi-label structure and co-occurrence

Most labelled ECGs carry one or two superclasses (Figure 6).

![Figure 6](eda/figures/metadata_eda/superclass_multilabel_bar.png)

*Figure 6. Diagnostic superclass labels per ECG across the 21,791 records counted by `notebooks/03_data_analyst.ipynb`. The zero bar contains the 411 ECGs without a diagnostic superclass.*

**Table 3.** ECG counts by number of superclass labels in Figure 6.

| Superclass labels per ECG | ECGs |
| ---: | ---: |
| 0 | 411 |
| 1 | 16,237 |
| 2 | 4,068 |
| 3 | 918 |
| 4 | 157 |
| 5 | 0 |
| **Total** | **21,791** |

The notebook covers 21,791 of the 21,799 source records, including 21,380 labelled ECGs. The cleaning step in `notebooks/01_metadata_eda_v2.ipynb` removes eight labelled ECGs with invalid weight measurements, which matches this gap. `notebooks/03_data_analyst.ipynb` does not record the removal itself.

Table 4 reads each pair from left to right. Among ECGs labelled HYP, 57% also carry STTC. The reverse percentage is lower because STTC has more ECGs. Hypertrophy can alter repolarization and produce ST/T changes. Infarction can also affect the conduction system, a possible explanation for the overlap between MI and CD.

**Table 4.** Conditional co-occurrence among labelled ECGs. Each percentage uses ECGs with the first label as its denominator.

| First label | Also carries | Percentage |
| --- | --- | ---: |
| HYP | STTC | 57% |
| CD | MI | 36.6% |
| MI | CD | 32.8% |
| HYP | MI | 30.9% |
| STTC | HYP | 28.8% |

**What this means for the model.** A sigmoid for each superclass and binary cross-entropy (BCE) allow several positive predictions per ECG. The atlas compares each class with NORM, with overlap between cohorts possible.

#### 4.1.3 Patients and repeated recordings

**Table 5.** Recording frequency among the 18,869 patients in the full release.

| Recordings per patient | Patients |
| --- | ---: |
| One | 16,758 |
| Several | 2,111 |

The maximum was 10 ECGs for one patient. Counting each ECG equally gives patients with repeated recordings more influence.

**What this means for the model.** We keep each patient in one split and average within patient before estimating class-level atlas values.

#### 4.1.4 Demographics and missing data

Before exclusion, median recorded ages were 61, 62 and 63 years in training, validation and test, respectively, with the privacy code 300 set aside. Male patients accounted for 52.18%, 51.90% and 51.50% of ECGs in the same splits. Among labelled records, abnormal superclasses generally occurred more often in older age groups (Figure 7). The metadata EDA reported higher MI and CD rates in females, without adjustment for age. Across all 21,799 ECGs, 68.01% lacked height and 56.78% lacked weight.

![Figure 7](eda/figures/metadata_eda/superclass_age_group.png)

*Figure 7. Percentage of ECGs carrying each superclass within each age group at recording. The notebook `notebooks/03_data_analyst.ipynb` grouped the 21,380 labelled ECGs by age and used the ECG count in each group as its denominator.*

**What this means for the model.** The classifier uses waveforms alone. We use age and sex to assess test AUROC by subgroup in Appendix D.

#### 4.1.5 Signal quality annotations

The four acquisition fields record baseline drift, static noise, burst noise and electrode problems. Table 6 counts nonempty notes in ECGs labelled NORM. A blank field leaves waveform quality uncertain. In the waveform audit, lead V5 of training ECG 12722 was flat throughout the recording.

**Table 6.** Acquisition notes among all 9,514 ECGs labelled NORM.

| Field | ECGs with a note / NORM ECGs | Percentage |
| --- | ---: | ---: |
| `baseline_drift` | 769/9,514 | 8.08% |
| `static_noise` | 1,278/9,514 | 13.43% |

**What this means for the model.** D3 and D4 retain readable, valid ECGs with noise or flat leads. Stage 13 tests how synthetic noise and lead loss affect predictions and IG.

#### 4.1.6 Summary of findings and decisions

**Table 7.** How the exploratory findings informed model design and evaluation.

| EDA finding | Evidence | Decision in this study |
| --- | --- | --- |
| Superclass frequencies differ | NORM is most frequent and HYP rarest (Table 1). | Report macro AUROC and choose thresholds per class. |
| Labels overlap | STTC often accompanies HYP (Table 4). | Train with BCE and compare atlas estimates with NORM. |
| Some patients contribute several ECGs | Table 5 counts patients by recording frequency. | Split and weight atlas estimates by patient. |
| Demographics vary and measurements are incomplete | Median age differs across splits. Height and weight are often missing. | Use waveform inputs and evaluate AUROC by age and sex. |
| A normal label can coexist with an acquisition note | Table 6 counts drift and static noise notes within NORM. | Retain flagged ECGs and test noise robustness. |

**What this means for the model.** Each prediction describes one ECG. Patient-level splitting and atlas weighting account for repeated recordings when we evaluate and explain those predictions.

### 4.2 Training

Training stopped after 22 epochs. The best validation macro AUROC (0.930) occurred at epoch 12, which became the checkpoint. After epoch 12 the training loss kept falling (0.223 → 0.073) while the validation loss rose (0.276 → 0.478). Early stopping and checkpoint selection contained this overfitting (Table A1). Training took 72 s on the RTX 3090.

### 4.3 Classification performance (RQ1)

**Table 8.** Test fold (2,158 ECGs, used once). Thresholds were chosen on the validation fold. Hamming loss 0.121.

| Class | Threshold | AUROC | AUPRC | F1 | Precision | Recall | Positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.50 | 0.944 | 0.925 | 0.859 | 0.817 | 0.904 | 963 |
| MI | 0.30 | 0.925 | 0.831 | 0.742 | 0.745 | 0.738 | 550 |
| STTC | 0.40 | 0.932 | 0.827 | 0.755 | 0.701 | 0.818 | 521 |
| CD | 0.60 | 0.920 | 0.846 | 0.748 | 0.781 | 0.718 | 496 |
| HYP | 0.20 | 0.905 | 0.669 | 0.602 | 0.570 | 0.637 | 262 |
| **Macro** | | **0.925** | **0.820** | **0.741** | | |  |

The validation macro AUROC was 0.930 and the test macro AUROC 0.925 (see Table 9 for the benchmark comparison), so checkpoint selection did not visibly overfit the validation fold in terms of discrimination (AUROC does not depend on the thresholds). The test metrics in Table 8 were recomputed independently from the saved predictions and matched exactly.

**Table 9.** Comparison with the PTB-XL benchmark [7] (super-diagnostic task, 100 Hz, test macro AUROC). The comparison is not controlled: training details, label handling and the number of runs differ.

| Model | Macro AUROC |
| --- | --- |
| resnet1d_wang [7] | 0.930 (±0.006) |
| xresnet1d101 [7] | 0.928 (±0.006) |
| lstm [7] | 0.927 (±0.005) |
| fcn_wang [7] | 0.925 (±0.006) |
| inception1d [7] | 0.921 (±0.006) |
| **This work, ResNet1D** | **0.925** |

HYP was the hardest class: the fewest positives, the lowest AUPRC (0.669) and the lowest threshold (0.20). The model over-predicted NORM (195 false positives vs 92 false negatives) and STTC (182 vs 95), and missed CD more often than it over-called it (140 false negatives vs 100 false positives). In total, 858 of the 2,158 test ECGs (39.8%) had at least one wrong label. MI was detected better in men than in women (F1 0.773 vs 0.704; subgroup AUROC in Table D1), and performance fell for MI, STTC and HYP in patients aged 80 or older. Several subgroup cells hold fewer than 40 positives, so these differences are not conclusive.

### 4.4 Single-ECG heatmaps

Figure 8 shows a validation ECG predicted as MI (p = 0.994). Positive attribution follows the QRS complexes of every beat, most strongly in II, III, aVF and V1-V3. Figure 9 shows an ECG predicted as NORM (p = 0.999). There, IG gives some of its strongest attribution to a baseline jump in V2. Single heatmaps can therefore look convincing and still highlight artifacts, which is why we analyse attributions on the full validation fold.

![Figure 8](figures/results/val_00184_mi.png)

*Figure 8. IG for validation ECG 184, class MI (p = 0.994). Red raises the MI logit, blue lowers it.*

![Figure 9](figures/results/val_00062_norm.png)

*Figure 9. IG for validation ECG 62, class NORM (p = 0.999). The baseline artifact in V2 (0.3-1.3 s) receives strong attribution.*

### 4.5 Atlas coverage

The atlas covers all 2,146 validation ECGs (full coverage). The detector found at least 3 beats in every ECG. The median heart rate was 72.6 bpm, and the median RR coefficient of variation per pair was 0.028. There were 2,979 predicted pairs and 2,267 true-positive pairs (Table 10). No pair had zero positive mass, so none was excluded.

**Table 10.** Atlas coverage by superclass and cohort on the validation fold.

| Class | True-positive pairs | Patients (true-positive) | Predicted pairs | Patients (predicted) |
| --- | --- | --- | --- | --- |
| NORM | 863 | 818 | 1,038 | 969 |
| MI | 410 | 369 | 555 | 488 |
| STTC | 440 | 397 | 621 | 556 |
| CD | 378 | 338 | 461 | 407 |
| HYP | 176 | 161 | 304 | 280 |

### 4.6 Where the model looks (RQ2)

**Window shares and enrichment.** Table 11 gives the patient-weighted share of positive IG per window, its time share, and the enrichment with its 95% patient-bootstrap interval.

**Table 11.** True-positive cohort. *s* = share of positive IG, *τ* = share of time, *E* = enrichment [95% CI].

| Class | Window | s | τ | E [95% CI] |
| --- | --- | --- | --- | --- |
| NORM | QRS | 0.404 | 0.131 | **3.09** [3.04, 3.13] |
| | T | 0.300 | 0.250 | **1.20** [1.18, 1.22] |
| | PR | 0.055 | 0.083 | 0.66 [0.64, 0.69] |
| | P | 0.075 | 0.143 | 0.53 [0.52, 0.54] |
| | ST | 0.059 | 0.142 | 0.42 [0.41, 0.43] |
| | other | 0.107 | 0.252 | 0.42 [0.41, 0.43] |
| MI | QRS | 0.578 | 0.145 | **3.99** [3.88, 4.11] |
| | PR | 0.079 | 0.092 | 0.87 [0.83, 0.90] |
| | ST | 0.080 | 0.157 | 0.51 [0.49, 0.54] |
| | T | 0.128 | 0.270 | 0.48 [0.45, 0.50] |
| | P | 0.065 | 0.137 | 0.48 [0.46, 0.49] |
| | other | 0.069 | 0.201 | 0.34 [0.33, 0.36] |
| STTC | QRS | 0.407 | 0.143 | **2.85** [2.77, 2.93] |
| | T | 0.239 | 0.268 | 0.89 [0.86, 0.93] |
| | PR | 0.073 | 0.091 | 0.80 [0.77, 0.83] |
| | ST | 0.123 | 0.155 | 0.80 [0.77, 0.82] |
| | P | 0.081 | 0.139 | 0.59 [0.57, 0.60] |
| | other | 0.077 | 0.205 | 0.38 [0.36, 0.39] |
| CD | QRS | 0.496 | 0.142 | **3.51** [3.40, 3.61] |
| | ST | 0.125 | 0.153 | 0.82 [0.78, 0.86] |
| | P | 0.099 | 0.138 | 0.72 [0.68, 0.76] |
| | PR | 0.062 | 0.090 | 0.69 [0.66, 0.72] |
| | T | 0.131 | 0.265 | 0.49 [0.48, 0.51] |
| | other | 0.087 | 0.213 | 0.41 [0.39, 0.43] |
| HYP | QRS | 0.369 | 0.137 | **2.69** [2.58, 2.82] |
| | T | 0.241 | 0.260 | 0.93 [0.89, 0.98] |
| | ST | 0.138 | 0.149 | 0.93 [0.88, 0.98] |
| | P | 0.090 | 0.137 | 0.66 [0.61, 0.70] |
| | PR | 0.048 | 0.087 | 0.56 [0.52, 0.60] |
| | other | 0.114 | 0.231 | 0.49 [0.46, 0.52] |

The QRS window is enriched 2.7-4.0-fold in every class, including NORM. Only one other enrichment exceeds 1: the T window for NORM (1.20). The intervals are narrow (all widths below 0.25), so these are precise estimates *of the model's attribution*, not of clinical truth. The predicted cohort, which adds the false-positive pairs, gives nearly identical values (Table B1), so including incorrect predictions does not change the pattern.

**Leads.** Table 12 lists the three leads with the largest share (leads tied at the printed value are all listed), and the strongest lead × window cells. Table C1 gives the shares for all leads.

**Table 12.** True-positive cohort, patient-weighted shares of positive IG by lead (sum to 1 over 12 leads; uniform = 0.083).

| Class | Top leads (share) | Strongest cells (share) |
| --- | --- | --- |
| NORM | V5 0.129, aVR 0.105, V6 0.104 | aVR-QRS 0.055, V5-QRS 0.049, V5-T 0.048 |
| MI | V1 0.111, V5 0.111, aVL 0.091, aVF 0.091 | V5-QRS 0.076, V1-QRS 0.068, III-QRS 0.054 |
| STTC | V2 0.111, V5 0.098, V1 0.093, V6 0.093 | V2-QRS 0.060, aVR-QRS 0.046, V3-QRS 0.043 |
| CD | V1 0.136, aVF 0.105, III 0.104 | V1-QRS 0.078, III-QRS 0.061, aVF-QRS 0.056 |
| HYP | V5 0.138, V1 0.121, V6 0.100 | V5-QRS 0.065, V1-QRS 0.055, V6-QRS 0.036 |

![Figure 10](figures/results/val_atlas.png)

*Figure 10. Attribution atlas, 2,267 true-positive pairs from 1,865 of the 2,146 validation ECGs. Each cell is the patient-weighted mean share of positive IG for one lead (rows) and one R-relative window (columns). One colour scale is shared by all panels.*

**Beat profile.** All classes peak at the R peak (0 ms; Figure 11). The peak is highest for NORM (0.143 of the profile mass per 10 ms bin) and MI (0.125), and lowest and widest for CD (0.073). For CD the profile stays above half of its peak from −20 to +40 ms, against −10 to +10 ms for MI and HYP. Secondary maxima appear after the QRS: NORM at +260 ms (0.030), STTC at +190 ms (0.020) and HYP at +210 ms (0.018). MI and CD have almost no secondary maximum (below 0.009).

![Figure 11](figures/results/val_beat.png)

*Figure 11. Beat-averaged positive IG around the R peak, true-positive cohort. Legend counts are patients.*

### 4.7 Local faithfulness (RQ3, stage 08)

**Table 13.** Stage 08 occlusion test (validation, predicted pairs).

| Measure | Value |
| --- | --- |
| Pairs / patients | 100 / 98 |
| Mean probability drop, high-attribution window | 0.0277 |
| Mean probability drop, control window | 0.0119 |
| Median drop, high / control | 0.0174 / 0.0079 |
| Pairs where high > control | 74% |
| One-sided Wilcoxon (per-patient means) | W = 3655, p = 6.6 × 10⁻⁶ |

Per class (10-30 pairs each, descriptive only), the high window beat the control in 90% of HYP pairs, 80% of NORM and CD pairs, 67% of STTC pairs and 61% of MI pairs.

### 4.8 Window-level occlusion (RQ3, stage 11)

All 2,267 of 2,267 true-positive validation pairs qualified (1,865 ECGs, 1,689 patients, none excluded) for both fills and five controls per mask at commit `6793ad9d6` on `develop`, with a maximum absolute probability difference of 3.6 × 10⁻⁴ on CUDA in float32 (TF32 off, tolerance 10⁻³).

**Table 14.** Patient-weighted mean excess logit drop [95% patient-bootstrap CI]. Bold marks Holm-adjusted one-sided Wilcoxon p < 0.05 over 60 tests.

| Class | Fill | Pairs / patients | P | PR | QRS | ST | T | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | zero | 863 / 818 | −0.75 [−0.80, −0.71] | −0.22 [−0.27, −0.17] | **2.63 [2.54, 2.71]** | −1.44 [−1.50, −1.37] | **2.25 [2.17, 2.33]** | −1.41 [−1.50, −1.33] |
| NORM | interp | 863 / 818 | −1.00 [−1.05, −0.95] | −0.53 [−0.57, −0.49] | **2.49 [2.39, 2.59]** | −1.30 [−1.35, −1.25] | **2.88 [2.74, 3.01]** | −2.24 [−2.34, −2.14] |
| MI | zero | 410 / 369 | −0.20 [−0.25, −0.15] | −0.32 [−0.38, −0.25] | **1.53 [1.38, 1.68]** | −0.31 [−0.36, −0.26] | −0.50 [−0.58, −0.42] | −0.20 [−0.27, −0.13] |
| MI | interp | 410 / 369 | −0.14 [−0.18, −0.10] | −0.16 [−0.20, −0.13] | **1.65 [1.49, 1.82]** | −0.15 [−0.19, −0.11] | −0.59 [−0.68, −0.50] | −0.42 [−0.50, −0.35] |
| STTC | zero | 440 / 397 | −0.40 [−0.45, −0.35] | −0.21 [−0.26, −0.16] | **1.38 [1.27, 1.49]** | −0.10 [−0.16, −0.04] | −0.52 [−0.59, −0.45] | −0.49 [−0.55, −0.43] |
| STTC | interp | 440 / 397 | −0.55 [−0.60, −0.51] | −0.35 [−0.38, −0.31] | **0.98 [0.85, 1.11]** | −0.47 [−0.52, −0.42] | −1.30 [−1.39, −1.21] | −0.27 [−0.33, −0.22] |
| CD | zero | 378 / 338 | −0.38 [−0.48, −0.29] | −0.42 [−0.48, −0.36] | **2.75 [2.55, 2.93]** | −0.37 [−0.47, −0.28] | −1.34 [−1.46, −1.23] | −1.02 [−1.12, −0.92] |
| CD | interp | 378 / 338 | −0.34 [−0.41, −0.27] | −0.07 [−0.12, −0.03] | **3.25 [3.06, 3.44]** | −0.15 [−0.24, −0.07] | −1.08 [−1.19, −0.99] | −0.91 [−1.01, −0.80] |
| HYP | zero | 176 / 161 | −0.46 [−0.54, −0.37] | −0.37 [−0.45, −0.30] | **2.87 [2.64, 3.13]** | −0.29 [−0.39, −0.19] | −1.01 [−1.15, −0.89] | −1.02 [−1.15, −0.90] |
| HYP | interp | 176 / 161 | −0.39 [−0.48, −0.30] | −0.41 [−0.48, −0.34] | **2.77 [2.49, 3.02]** | −0.60 [−0.68, −0.51] | −1.36 [−1.50, −1.23] | −0.92 [−1.06, −0.79] |

**Table 15.** Per-pair Spearman rank agreement between IG shares and occlusion drops. Each cell gives median ρ, followed in parentheses by the fraction of pairs with ρ > 0 and the one-sided Wilcoxon p-value.

| Class | Windows, zero fill | Windows, interp fill | 12 leads |
| --- | --- | --- | --- |
| NORM | 0.83 (1.00; p = 10⁻¹³⁶) | 0.66 (1.00; p = 4 × 10⁻¹³⁶) | 0.42 (0.81; p = 2 × 10⁻⁸²) |
| MI | 0.26 (0.80; p = 10⁻³⁰) | 0.26 (0.78; p = 3 × 10⁻³⁰) | 0.38 (0.80; p = 2 × 10⁻³⁹) |
| STTC | 0.60 (0.84; p = 6 × 10⁻⁴⁹) | 0.14 (0.69; p = 9 × 10⁻¹⁵) | 0.47 (0.91; p = 10⁻⁶⁰) |
| CD | 0.66 (0.97; p = 7 × 10⁻⁵⁴) | 0.60 (0.97; p = 3 × 10⁻⁵⁵) | 0.59 (0.98; p = 9 × 10⁻⁵⁷) |
| HYP | 0.60 (0.94; p = 10⁻²⁶) | 0.26 (0.83; p = 8 × 10⁻²¹) | 0.65 (0.97; p = 6 × 10⁻²⁷) |

![Figure 12](figures/results/val_window.png)

*Figure 12. Excess logit drop in the true-positive validation cohort: the drop from occluding a window in every beat and lead minus the mean drop for five time-matched controls. Bars are patient-weighted means with 95% patient-bootstrap intervals; legend counts are patients.*

Figure 12 shows that QRS alone had positive excess in every class with both fills (0.98-3.25 logit units, Holm p ≤ 7.3 × 10⁻²⁶, 79-99% of pairs positive). Its excess per unit time ranged from 7.2 to 24.1. With zero and interpolation fills respectively, the values were 20.8 and 19.8 for NORM, 11.4 and 12.3 for MI, 10.0 and 7.2 for STTC, 20.6 and 24.1 for CD, and 22.7 and 21.8 for HYP. Masking every beat removed beat redundancy. Raw QRS drops with zero fill were 1.57-4.09 logit units, whereas stage 08 measured a probability drop of 0.028 for one 0.5 s window.

Only NORM had a second positive window, T (excess per unit time 9.6 with zero fill and 12.3 with interpolation). With interpolation, T exceeded QRS in absolute excess (2.88 vs 2.49), but QRS ranked higher per unit time (19.8 vs 12.3). ST and T fell below controls for both STTC and HYP. The positive HYP QRS excess fits voltage criteria, and CD had the largest QRS excess with interpolation, consistent with a wide or abnormal QRS. Only QRS exceeded controls for MI, consistent with established infarction. Median window ρ was positive in every class (Table 15). MI ranked lowest with zero fill (0.26), and STTC ranked lowest with interpolation (0.14 vs 0.26 for MI). Median lead ρ ranged from 0.38 to 0.65 (all window and lead tests, p < 10⁻¹⁴).

### 4.9 Parameter-randomization sanity check (RQ3, stage 12)

Stage 12 covered all 2,267 of 2,267 eligible true-positive (ECG, class) pairs on the validation fold, the same pairs as stage 11 (1,865 ECGs, 1,689 patients, none excluded).

**Table 16.** Spearman correlation of sample magnitudes with stored IG (`rho_abs`), median [q25, q75] across pairs.

| Class | Pairs / patients | trained_recomputed | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 863 / 818 | 1.00 [1.00, 1.00] | 0.65 [0.63, 0.68] | 0.54 [0.52, 0.57] | 0.52 [0.50, 0.55] | 0.51 [0.49, 0.53] | 0.51 [0.49, 0.53] | 0.50 [0.48, 0.52] | 0.67 [0.65, 0.69] |
| MI | 410 / 369 | 1.00 [1.00, 1.00] | 0.65 [0.62, 0.68] | 0.58 [0.56, 0.60] | 0.54 [0.52, 0.57] | 0.52 [0.50, 0.55] | 0.53 [0.50, 0.55] | 0.51 [0.49, 0.54] | 0.66 [0.64, 0.69] |
| STTC | 440 / 397 | 1.00 [1.00, 1.00] | 0.64 [0.61, 0.67] | 0.62 [0.59, 0.64] | 0.53 [0.51, 0.55] | 0.54 [0.52, 0.57] | 0.54 [0.52, 0.57] | 0.52 [0.50, 0.54] | 0.69 [0.67, 0.71] |
| CD | 378 / 338 | 1.00 [1.00, 1.00] | 0.61 [0.58, 0.64] | 0.57 [0.55, 0.59] | 0.55 [0.52, 0.57] | 0.54 [0.51, 0.56] | 0.54 [0.52, 0.57] | 0.53 [0.50, 0.55] | 0.68 [0.65, 0.70] |
| HYP | 176 / 161 | 1.00 [1.00, 1.00] | 0.60 [0.57, 0.63] | 0.58 [0.55, 0.61] | 0.55 [0.52, 0.58] | 0.55 [0.51, 0.58] | 0.55 [0.51, 0.58] | 0.52 [0.48, 0.55] | 0.69 [0.65, 0.72] |

**Table 17.** Window enrichment by reference, patient-weighted mean [95% stage 12 patient-bootstrap CI].

| Class | Window | trained | head | stage4 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | QRS | 3.09 [3.04, 3.13] | 2.97 [2.93, 3.01] | 1.75 [1.72, 1.77] | 3.08 [3.04, 3.12] | 2.46 [2.43, 2.49] |
| NORM | ST | 0.42 [0.41, 0.43] | 0.40 [0.39, 0.41] | 0.65 [0.64, 0.66] | 0.58 [0.57, 0.59] | 0.70 [0.69, 0.71] |
| NORM | T | 1.20 [1.18, 1.22] | 1.13 [1.11, 1.15] | 1.20 [1.19, 1.21] | 0.90 [0.89, 0.92] | 1.02 [1.01, 1.04] |
| MI | QRS | 3.99 [3.89, 4.10] | 2.92 [2.85, 3.01] | 2.21 [2.16, 2.27] | 3.20 [3.11, 3.29] | 2.55 [2.48, 2.61] |
| MI | ST | 0.51 [0.49, 0.54] | 0.60 [0.58, 0.62] | 0.80 [0.78, 0.83] | 0.66 [0.65, 0.68] | 0.84 [0.82, 0.86] |
| MI | T | 0.48 [0.45, 0.50] | 0.94 [0.91, 0.98] | 0.84 [0.83, 0.86] | 0.74 [0.72, 0.76] | 0.88 [0.86, 0.90] |
| STTC | QRS | 2.85 [2.76, 2.93] | 2.58 [2.50, 2.65] | 2.66 [2.60, 2.72] | 3.03 [2.95, 3.10] | 2.68 [2.61, 2.74] |
| STTC | ST | 0.80 [0.77, 0.82] | 1.00 [0.97, 1.04] | 0.79 [0.76, 0.81] | 0.77 [0.76, 0.79] | 0.87 [0.85, 0.88] |
| STTC | T | 0.89 [0.86, 0.93] | 0.69 [0.67, 0.72] | 0.87 [0.85, 0.90] | 0.71 [0.69, 0.72] | 0.79 [0.78, 0.81] |
| CD | QRS | 3.51 [3.40, 3.61] | 3.29 [3.22, 3.37] | 1.92 [1.87, 1.97] | 2.99 [2.91, 3.07] | 2.60 [2.54, 2.66] |
| CD | ST | 0.82 [0.78, 0.86] | 0.57 [0.54, 0.61] | 0.66 [0.63, 0.68] | 0.75 [0.72, 0.77] | 0.84 [0.82, 0.86] |
| CD | T | 0.49 [0.48, 0.51] | 0.77 [0.74, 0.80] | 0.93 [0.91, 0.95] | 0.82 [0.80, 0.84] | 0.92 [0.90, 0.94] |
| HYP | QRS | 2.69 [2.58, 2.82] | 2.57 [2.44, 2.70] | 2.19 [2.11, 2.27] | 3.22 [3.10, 3.34] | 2.83 [2.73, 2.93] |
| HYP | ST | 0.93 [0.87, 0.98] | 0.98 [0.93, 1.05] | 0.77 [0.73, 0.81] | 0.76 [0.73, 0.79] | 0.85 [0.82, 0.87] |
| HYP | T | 0.93 [0.89, 0.97] | 0.87 [0.81, 0.95] | 0.96 [0.93, 0.99] | 0.77 [0.73, 0.80] | 0.87 [0.83, 0.90] |

**Table 18.** QRS window enrichment at every level of the cascade, patient-weighted mean [95% stage 12 patient-bootstrap CI].

| Class | trained | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 3.09 [3.04, 3.13] | 2.97 [2.93, 3.01] | 1.75 [1.72, 1.77] | 2.22 [2.20, 2.24] | 2.35 [2.32, 2.38] | 3.34 [3.28, 3.38] | 3.08 [3.04, 3.12] | 2.46 [2.43, 2.49] |
| MI | 3.99 [3.89, 4.10] | 2.92 [2.85, 3.01] | 2.21 [2.16, 2.27] | 2.27 [2.22, 2.33] | 2.28 [2.22, 2.33] | 3.15 [3.08, 3.24] | 3.20 [3.11, 3.29] | 2.55 [2.48, 2.61] |
| STTC | 2.85 [2.76, 2.93] | 2.58 [2.50, 2.65] | 2.66 [2.60, 2.72] | 1.75 [1.71, 1.78] | 2.11 [2.06, 2.16] | 3.07 [2.99, 3.15] | 3.03 [2.95, 3.10] | 2.68 [2.61, 2.74] |
| CD | 3.51 [3.40, 3.61] | 3.29 [3.22, 3.37] | 1.92 [1.87, 1.97] | 2.29 [2.24, 2.33] | 2.22 [2.17, 2.26] | 2.86 [2.79, 2.94] | 2.99 [2.91, 3.07] | 2.60 [2.54, 2.66] |
| HYP | 2.69 [2.58, 2.82] | 2.57 [2.44, 2.70] | 2.19 [2.11, 2.27] | 2.04 [1.98, 2.11] | 2.16 [2.10, 2.23] | 3.02 [2.92, 3.14] | 3.22 [3.10, 3.34] | 2.83 [2.73, 2.93] |

Enrichment for `trained_recomputed` matched `trained` to two decimals in every cell. Stage 12 drew its own bootstrap resamples. The trained means agree with stage 10, but the intervals can differ slightly.

**Table 19.** Median Spearman correlation with stored IG across pairs, for signed samples (`rho_signed`) and positive mass in lead-by-window cells (`rho_cell`).

| Class | Pairs / patients | Metric | trained_recomputed | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 863 / 818 | `rho_signed` | 1.00 | 0.38 | −0.04 | 0.14 | −0.01 | −0.01 | 0.00 | 0.10 |
| NORM | 863 / 818 | `rho_cell` | 1.00 | 0.91 | 0.81 | 0.86 | 0.82 | 0.83 | 0.84 | 0.86 |
| MI | 410 / 369 | `rho_signed` | 1.00 | −0.43 | −0.11 | 0.08 | 0.04 | 0.01 | 0.00 | 0.00 |
| MI | 410 / 369 | `rho_cell` | 1.00 | 0.76 | 0.76 | 0.78 | 0.76 | 0.80 | 0.80 | 0.81 |
| STTC | 440 / 397 | `rho_signed` | 1.00 | −0.36 | 0.25 | −0.03 | −0.03 | 0.00 | 0.00 | −0.03 |
| STTC | 440 / 397 | `rho_cell` | 1.00 | 0.74 | 0.88 | 0.77 | 0.80 | 0.84 | 0.83 | 0.85 |
| CD | 378 / 338 | `rho_signed` | 1.00 | −0.07 | −0.04 | 0.12 | −0.01 | 0.02 | −0.01 | 0.03 |
| CD | 378 / 338 | `rho_cell` | 1.00 | 0.79 | 0.76 | 0.77 | 0.79 | 0.81 | 0.80 | 0.81 |
| HYP | 176 / 161 | `rho_signed` | 1.00 | −0.06 | 0.08 | −0.06 | −0.04 | 0.00 | 0.00 | 0.06 |
| HYP | 176 / 161 | `rho_cell` | 1.00 | 0.80 | 0.86 | 0.83 | 0.84 | 0.86 | 0.87 | 0.89 |

![Figure 13](figures/results/val_sanity.png)

*Figure 13. Window enrichment (top) and Spearman correlation of sample magnitudes with stored IG (bottom) for each reference on the validation fold. Each panel shows one class. The lower row shows medians with interquartile bars.*

Recomputing IG with the trained weights reproduced the stored maps. Across classes, median `rho_abs` was 0.9997-0.9998 (q25 ≥ 0.9995), median `rho_signed` was 0.9999 and median `rho_cell` was 1.0000. Every enrichment mean was within 0.0003 of its stored-IG value. The precision difference between TF32 and float32 was negligible beside the drop of at least 0.35 in median `rho_abs` after randomization.

Signed sample ranks were sensitive to the weights in this cascade (Table 19). Class medians of `rho_signed` ranged from −0.43 to 0.38 after the head reset, from −0.04 to 0.04 at stage 2, from −0.01 to 0.02 at stage 1 and from −0.01 to 0.00 at the stem.

Sample magnitudes kept part of their rank order (Table 16). Class medians of `rho_abs` were 0.60-0.65 after the head reset, 0.50-0.53 at the stem and 0.50-0.65 across all randomized levels. The model-free amplitude reference gave 0.66-0.69, above every randomized class median. As shown in Section 3.5, with a zero baseline, the input factor $x$ remains in IG whatever the weights. This is consistent with the observed ranks, but the correlations do not quantify how much of the ranking amplitude explains. The ordering of lead-by-window cells by positive mass also stayed similar. Class medians of `rho_cell` were 0.74-0.91 across randomized levels and 0.81-0.89 for amplitude alone.

QRS enrichment across classes was 2.69-3.99 with trained weights, 2.99-3.22 with the fully random network and 2.46-2.83 with amplitude alone (Figure 13). An absolute QRS enrichment near 3 therefore gives insufficient evidence on its own to say what the classifier learned. These controls neither quantify how much amplitude inflates the trained QRS share nor separate amplitude from architecture. The gradient-free occlusion test in stage 11 supplies the evidence that the classifier relies on QRS.

The trained QRS point estimate exceeded the stem estimate for MI (3.99 [3.89, 4.10] vs 3.20 [3.11, 3.29]) and CD (3.51 [3.40, 3.61] vs 2.99 [2.91, 3.07]). The estimates were close for NORM (3.09 vs 3.08) and lower with trained weights for STTC (2.85 vs 3.03) and HYP (2.69 vs 3.22). These comparisons describe one cascade. Each interval applies to one reference, so the intervals do not test paired differences.

QRS enrichment did not change monotonically (Table 18). Across classes it ranged from 1.75 to 2.66 at stage 4, from 1.75 to 2.29 at stage 3, from 2.11 to 2.35 at stage 2, from 2.86 to 3.34 at stage 1 and from 2.99 to 3.22 at the stem. STTC rose from 2.58 at the head to 2.66 at stage 4, then fell to 1.75 at stage 3.

NORM T enrichment and selected ST enrichment contrasts were larger with trained weights (Table 17). For NORM, T enrichment was 1.20 [1.18, 1.22] with trained weights, 0.90 at the stem and 1.02 with amplitude alone. Stage 11 also confirmed T-wave evidence for NORM. T enrichment for MI and CD was 0.48 and 0.49 with trained weights, compared with 0.74 and 0.82 at the stem. NORM ST enrichment was 0.42 with trained weights, 0.58 at the stem and 0.70 with amplitude alone. For STTC, CD and HYP, the ST enrichment ratio to NORM (ratio of enrichment means) was 1.90-2.21 with trained weights, 1.29-1.34 at the stem and 1.21-1.24 with amplitude alone.

### 4.10 Noise robustness (RQ3, stage 13)

On the clean test fold, macro AUROC was 0.925 and macro F1 was 0.741, matching the reported scores. Recomputed probabilities differed from stage 05 by at most 0.000521, within the 0.001 tolerance. From 24 down to 12 dB, the absolute change in macro AUROC was at most 0.004 for all three additive noise kinds. At 0 dB, macro AUROC changed by −0.056 with static, −0.014 with baseline wander and −0.003 with bursts (Table 20). The 0 dB burst level applies inside the bursts. They occupied a mean fraction of 0.170 of samples, giving a mean whole-record SNR of 7.8 dB.

Dropping 1, 3 and 6 leads changed macro AUROC by −0.007, −0.039 and −0.123, respectively. With 6 leads dropped, macro F1 fell further (−0.258). F1 scores decisions at the fixed stage 06 thresholds, while AUROC measures ranking. The fraction of ECG–class decisions that changed from clean increased with noise severity, reaching 0.156 with static at 0 dB and 0.229 with 6 leads dropped.

**Table 20.** Test-fold performance. Δ is the perturbed value minus the clean value. Brackets give paired patient bootstrap 95% confidence intervals.

| Condition | Macro AUROC [CI] | Δ macro AUROC [CI] | Macro F1 | Δ macro F1 [CI] | Flip rate |
| --- | --- | --- | --- | --- | --- |
| Clean | 0.925 [0.918, 0.932] | 0.000 [0.000, 0.000] | 0.741 | 0.000 [0.000, 0.000] | 0.000 |
| Baseline wander 12 dB | 0.925 [0.917, 0.931] | −0.001 [−0.001, 0.000] | 0.740 | 0.000 [−0.005, 0.004] | 0.011 |
| Baseline wander 6 dB | 0.922 [0.914, 0.929] | −0.004 [−0.005, −0.002] | 0.730 | −0.011 [−0.018, −0.004] | 0.031 |
| Baseline wander 0 dB | 0.911 [0.903, 0.919] | −0.014 [−0.017, −0.011] | 0.708 | −0.032 [−0.042, −0.023] | 0.062 |
| Static 12 dB | 0.922 [0.914, 0.929] | −0.004 [−0.005, −0.002] | 0.734 | −0.007 [−0.013, −0.001] | 0.026 |
| Static 6 dB | 0.911 [0.902, 0.918] | −0.015 [−0.018, −0.011] | 0.701 | −0.040 [−0.050, −0.029] | 0.069 |
| Static 0 dB | 0.870 [0.859, 0.880] | −0.056 [−0.064, −0.048] | 0.608 | −0.133 [−0.150, −0.117] | 0.156 |
| Burst 12 dB | 0.925 [0.917, 0.931] | −0.001 [−0.001, 0.000] | 0.739 | −0.001 [−0.005, 0.002] | 0.008 |
| Burst 6 dB | 0.924 [0.916, 0.930] | −0.002 [−0.002, −0.001] | 0.736 | −0.005 [−0.008, 0.000] | 0.013 |
| Burst 0 dB | 0.922 [0.914, 0.929] | −0.003 [−0.004, −0.002] | 0.736 | −0.005 [−0.011, 0.001] | 0.022 |
| Drop 1 lead | 0.919 [0.911, 0.926] | −0.007 [−0.010, −0.004] | 0.725 | −0.016 [−0.025, −0.006] | 0.039 |
| Drop 3 leads | 0.886 [0.877, 0.895] | −0.039 [−0.045, −0.033] | 0.659 | −0.081 [−0.097, −0.064] | 0.100 |
| Drop 6 leads | 0.802 [0.790, 0.814] | −0.123 [−0.134, −0.112] | 0.483 | −0.258 [−0.278, −0.237] | 0.229 |

Across 200 clean true-positive ECG–class pairs (40 per class), sample-level IG rankings changed even when classification performance changed little (Table 21). With static at 12 dB, macro AUROC changed by −0.004. Across classes, median clean-to-noisy Spearman correlation ranged from 0.48 to 0.56 for sample IG magnitudes (ρ<sub>abs</sub>) and from 0.95 to 0.97 for positive IG shares in lead-by-window cells aligned to the R peak (ρ<sub>cell</sub>). With static at 0 dB, the corresponding ranges were 0.17 to 0.24 and 0.70 to 0.80. The median change in the QRS share of positive IG ranged from −0.20 to −0.10. With 6 leads dropped, median ρ<sub>cell</sub> fell to 0.28 to 0.38.

With burst noise at 0 dB, positive IG concentrated in the burst samples. Burst enrichment divides the share of positive IG inside the bursts by the fraction of samples they occupy. Using identical masks, class medians ranged from 1.33 to 1.57 on noisy maps and from 0.95 to 1.02 on clean maps. Figure 14 shows performance and IG stability across noise levels.

**Table 21.** Test-fold IG stability. Entries span the lowest to highest class median (40 pairs per class). Δ QRS share is the noisy share minus the clean share.

| Condition | ρ<sub>abs</sub> | ρ<sub>cell</sub> | Δ QRS share | Burst enrichment (clean) | Burst enrichment (noisy) |
| --- | --- | --- | --- | --- | --- |
| Baseline wander 12 dB | 0.65 to 0.72 | 0.94 to 0.97 | −0.03 to −0.02 | — | — |
| Baseline wander 6 dB | 0.46 to 0.55 | 0.83 to 0.91 | −0.08 to −0.06 | — | — |
| Baseline wander 0 dB | 0.30 to 0.41 | 0.68 to 0.82 | −0.16 to −0.10 | — | — |
| Static 12 dB | 0.48 to 0.56 | 0.95 to 0.97 | −0.04 to −0.03 | — | — |
| Static 6 dB | 0.31 to 0.39 | 0.84 to 0.91 | −0.10 to −0.08 | — | — |
| Static 0 dB | 0.17 to 0.24 | 0.70 to 0.80 | −0.20 to −0.10 | — | — |
| Burst 12 dB | 0.89 to 0.91 | 0.99 to 1.00 | −0.01 to 0.00 | 0.95 to 1.02 | 1.02 to 1.15 |
| Burst 6 dB | 0.85 to 0.88 | 0.98 to 0.99 | −0.02 to −0.01 | 0.95 to 1.02 | 1.14 to 1.31 |
| Burst 0 dB | 0.80 to 0.84 | 0.95 to 0.97 | −0.04 to −0.03 | 0.95 to 1.02 | 1.33 to 1.57 |
| Drop 1 lead | 0.71 to 0.75 | 0.83 to 0.85 | 0.00 to 0.01 | — | — |
| Drop 3 leads | 0.47 to 0.49 | 0.53 to 0.59 | −0.03 to 0.02 | — | — |
| Drop 6 leads | 0.23 to 0.29 | 0.28 to 0.38 | −0.04 to 0.03 | — | — |

![Figure 14](figures/results/test_robustness.png)

*Figure 14. Test fold. The panels show macro AUROC against SNR for the three additive noise kinds, macro AUROC against the number of dropped leads, decision flip rate by condition and median Spearman correlation of IG magnitudes by class and condition.*

On ECGs without added noise, macro AUROC was 0.921 for the 513 ECGs with any PTB-XL annotator noise label and 0.927 for the 1,645 with none. The difference was −0.006 [−0.025, 0.011]. Relative to the unlabelled group, differences were −0.001 [−0.022, 0.021] for baseline drift, −0.008 [−0.034, 0.013] for static noise and −0.025 [−0.105, 0.031] for burst noise. Every difference interval included 0. Only 2 ECGs carried the `electrodes_problems` label, so this group was unevaluated. These annotator labels are distinct from stage 02 QC flags. One ECG can carry several labels, so the single-label groups overlap, but each is compared with the same group of ECGs without a label. The groups differ in case mix, so the comparisons are descriptive.

### 4.11 Analysis

**(a) QRS reliance and the size of its IG share.** The QRS window is enriched in every class, including NORM (2.7-4.0). Zero-baseline IG gives more weight to high-amplitude samples (Section 3.5), as Gumpfer et al. [23] observed for gradient methods on PTB-XL. Stage 11 confirms that the classifier relies on QRS even when the test uses no gradients. A fully random network gave QRS enrichment of 2.99-3.22 and amplitude alone gave 2.46-2.83 (Section 4.9), so an absolute value near 3 is insufficient evidence of learning. The trained point estimate exceeded the random network's for MI and CD, was close for NORM and was lower for STTC and HYP. Neither control isolates amplitude from architecture or quantifies how much amplitude inflates the trained QRS share.

**(b) The class-specific information is in the contrasts.** Taking NORM as the reference, the share of positive IG in the ST window is 1.36 times the NORM share for MI, 2.08 for STTC, 2.12 for CD and 2.34 for HYP (0.080, 0.123, 0.125 and 0.138 vs 0.059). The T-window share is highest for NORM (0.300) and lowest for MI (0.128) and CD (0.131). The P-window share is highest for CD (0.099 vs 0.075 for NORM). Within each class the ST window is under-enriched (E < 1), but between classes it separates STTC, CD and HYP from NORM by a factor of about 2. An absolute enrichment of $E_{\mathrm{ST}}$ < 1 alone cannot show whether the classifier ignores ST. The between-class contrast describes the distribution of positive IG mass. To assess how predictions respond, we masked ST or T in every beat (Section 4.8) and found no support for reliance on either window in STTC. The ST enrichment ratio to NORM for STTC, CD and HYP was 1.90-2.21 with trained weights, 1.29-1.34 at the stem and 1.21-1.24 with amplitude alone. The ST share ratios (2.08-2.34, ratios of $s$) differ from the enrichment ratios (1.90-2.21, ratios of $E_{\mathrm{ST}}$) because the ST time share τ differs between classes (0.142 for NORM and 0.149-0.155 for STTC, CD and HYP; Table 11).

**(c) Where the contrasts match ECG criteria.**
- *HYP.* The top leads are V5, V1 and V6. The Sokolow-Lyon voltage criterion for left ventricular hypertrophy is the S wave in V1 plus the R wave in V5 or V6 [41]. The QRS excess fits this criterion (2.87 [2.64, 3.13] with zero fill and 2.77 [2.49, 3.02] with interpolation). ST and T both had negative excess (ST −0.29 and −0.60, T −1.01 and −1.36, respectively). Occlusion therefore gives no support for interpreting their IG shares as a strain pattern.
- *CD.* V1 is the key lead for distinguishing right from left bundle branch block, and III and aVF are where axis deviations such as left anterior fascicular block appear. The beat profile of CD is the widest (above half-maximum from −20 to +40 ms), which is consistent with prolonged QRS duration. CD also has the largest P share, which is plausible for atrioventricular conduction disturbances. The P-window share is a weak signal, however (E = 0.72).
- *MI.* MI has the strongest QRS concentration (E = 3.99, 58% of positive IG). V1 and V5 have the largest whole-lead shares, followed by aVL and aVF. III-QRS is the third-largest lead-by-window cell. These leads span anterior, lateral and inferior territories. This is consistent with Q waves and QRS changes of established infarction, which are common in PTB-XL. The model uses the ST window little for MI (E = 0.51; share contrast 1.36 and enrichment contrast 1.22 relative to NORM). Only QRS had positive excess (1.53 with zero fill and 1.65 with interpolation), and its time-matched controls barely lowered the logit (0.04 and 0.12). With zero fill, masking ST or T slightly raised the MI logit (raw drops −0.28 and −0.44, respectively). This fits established infarction with Q waves and argues against ST evidence of acute ischemia.
- *NORM.* NORM has the only enriched T window (1.20, with a secondary peak at +260 ms) and its highest shares in V5, aVR and V6. All-beat T masking confirmed the T-wave evidence, with excess drops of 2.25 [2.17, 2.33] for zero fill and 2.88 [2.74, 3.01] for interpolation. This suggests that the model recognizes normality partly by an upright, well-formed T wave in the lateral leads and a normally negative QRS in aVR. Such evidence of normality could be useful for HF screening, where a normal ECG argues against HF [1]. This use requires evaluation in an HF-labelled cohort because PTB-XL has no HF labels.
- *STTC.* This is the weakest agreement. The class is defined by ST and T changes, yet 41% of its positive IG falls in the QRS window, and $E_{\mathrm{ST}}$ = 0.80 and $E_{\mathrm{T}}$ = 0.89 stay below 1. Despite the secondary IG maximum at +190 ms and the ST share contrast of 2.08, masking ST or T in every beat lowered the STTC logit less than a time-matched mask elsewhere (Table 14). QRS alone had positive excess (1.38 with zero fill and 0.98 with interpolation). These results do not support the explanation that IG amplitude coupling hides low-amplitude ST evidence. The model relies mainly on QRS, possibly because QRS changes accompany ST-T changes. This is a possible shortcut and gives STTC the weakest physiological grounding of the five classes.

**(d) Small but significant local effect.** Occluding one 0.5 s window lowered the probability by only 2.8 percentage points on average. A 10 s ECG holds about 12 beats, so the other beats still carry the same information. Stage 11 removed that redundancy by masking QRS in every beat. Its raw drops of 1.57-4.09 with zero fill are in logit units, while the stage 08 drop of 0.028 is in probability units.

**(e) Implications for evidence-grounded reports.** Raw IG maps should not be passed to a language model as "evidence": the QRS would be cited for every class. Evidence statements should be (i) contrastive, relative to NORM or to a matched population, (ii) aggregated over beats and patients, and (iii) accepted only when an occlusion test confirms them. Because strong QRS enrichment also arose without trained weights, a report should cite a region as evidence for a prediction only when the contrast is confirmed by occlusion.

**(f) Reading negative excess.** A circular shift can place a short control mask on another wave, including QRS. Negative excess means that masking the target reduced the logit less than placing the same mask elsewhere in the cycle on average. It does not establish that the wave harms the class prediction. Occluded inputs are out of distribution. Both fills identified the same positive windows within each class and ranked QRS first by excess per unit time in every class. This agreement reduces, but cannot eliminate, concern about the fill.

**(g) Noise and the scale of evidence.** For RQ3, static at 12 dB preserved the ranking of lead-by-window shares more closely than the ranking of individual samples. At 0 dB, bursts drew positive IG into the affected samples. Reports should therefore cite evidence aggregated over windows and confirmed by occlusion. A single heatmap peak can move with the noise.

---

## 5. Conclusion

A standard ResNet1D reached benchmark-level performance on PTB-XL (test macro AUROC 0.925). A patient-weighted audit of its Integrated Gradients attributions on the full validation fold yielded five findings. (1) Local IG evidence is faithful in a weak sense, since the output drop from occluding the top window was 2.3 times as large as the control drop. (2) Every class concentrates attribution on QRS, where zero-baseline IG favours high-amplitude samples. (3) Contrasts between classes reproduce the Sokolow-Lyon leads for hypertrophy and the V1 and inferior-lead pattern of conduction disturbance. (4) Gradient-free occlusion confirmed QRS reliance in every class and T-wave evidence for NORM alone. For STTC, masking ST or T reduced the logit less than the time-matched controls did, leaving QRS as the main source of evidence. (5) Strong QRS enrichment also arose in the fully random network and with amplitude alone. NORM T enrichment and the ST enrichment ratios of STTC, CD and HYP to NORM were larger with trained weights than in either control. Attribution maps are therefore usable as *hypotheses* about model behaviour, and become *evidence* only after contrastive aggregation and perturbation tests. Under static noise at 12 dB, lead-by-window IG shares retained their ranking more closely than individual IG magnitudes.

### Limitations

- **One run, one architecture, one sampling rate.** The classifier was trained once with seed 42, a ResNet1D and 100 Hz signals. At 100 Hz the QRS spans about 8-11 samples. Repeated seeds and 500 Hz data are needed.
- **Labels.** PTB-XL labels are annotations, not confirmed diagnoses, and decision D1 includes likelihood-0 statements.
- **Fixed windows.** The R-relative windows do not delineate waves. They shift relative to the true waves with QRS width, PR interval and heart rate. For wide-QRS CD records, part of the QRS falls into the ST window. Delineation with a validated method (for example on LUDB [42]) would sharpen the atlas.
- **Positive IG only, one baseline.** Negative evidence is not analysed, and other baselines or methods (for example the shift-invariant baseline of [36], or LRP variants [23]) may redistribute attribution.
- **Validation fold.** The atlas uses the validation fold, which also selected the checkpoint and thresholds. This does not leak information into the model, but the atlas describes the model on the fold that tuned it.
- **No HF labels.** PTB-XL has no HF or ejection-fraction labels. The link to HF is indirect.
- **Occlusion.** Masked inputs are out of distribution, and circularly shifted controls can overlap another wave, including QRS. Logit drops are not calibrated across classes.
- **Parameter randomization.** We ran one seeded cascade, with no independent layer resets or repeated cascades. The intervals describe each reference separately.
- **Noise robustness.** We tested synthetic perturbations with one seed per level. Powerline interference and recordings of muscle noise or electrode motion remain untested. IG stability covers 40 clean true-positive pairs per class. Comparisons by PTB-XL annotator noise label are descriptive.

---

## 6. Future Work

1. **Extend the parameter-randomization check.**
   - The cumulative cascade [19] and the model-free amplitude reference ($|x|$) are complete (Section 4.9).
   - Repeat the cascade with other seeds, randomize layers independently and run the same check with other IG baselines.
2. **Robustness (proposal direction 2).** Test recorded noise, including muscle and electrode-motion recordings from the MIT-BIH Noise Stress Test Database. Evaluate powerline interference on ECGs sampled at 500 Hz and compare training with and without noise augmentation.
3. **Better baselines and windows.** Compare the zero baseline with a shift-invariant baseline [36], blurred or median-beat baselines and expected gradients. Replace fixed windows with a delineator validated on LUDB [42].
4. **Statistics.** Five or more seeds, bootstrap intervals for the metrics and DeLong tests between models. Test the classifier on 500 Hz data and on external cohorts (for example the Ningbo/Chapman data).
5. **Toward heart failure.** Fine-tune or probe the encoder on datasets with echocardiography labels, such as the released EchoNext data [3] or MIMIC-IV-ECG linked to echocardiography reports. Report LVEF ≤ 40% detection, and test whether the contrastive atlas transfers (for example MI and HYP evidence as HF substrates).
6. **Evidence-grounded report generation.** Generate reports from structured, verified evidence rather than raw heatmaps. Each candidate statement (lead, window, direction, contrast to NORM) carries its enrichment, its bootstrap interval and its stage 11 occlusion result. Only statements that pass the thresholds go into the template or language model. Evaluate the reports for both clinical correctness and faithfulness, in the spirit of GEM [17], and add a perturbation check of the cited evidence.
7. **Interactive application.** The Streamlit viewer (proposal deliverable 4) shows the selected ECG, class probabilities and thresholds, an optional class IG overlay and available cohort evidence for each window, including occlusion results. A reader study could test whether users distinguish individual heatmap peaks from windows confirmed by occlusion.

---

## References

References [3], [8]-[12], [14]-[17], [22]-[23], [28], [35] and [36] were checked against their journal, arXiv, PubMed or conference records on 2026-11-30 (title, first author, venue, year). "et al." marks co-authors not checked. The other references are standard works cited from their bibliographic records; check them against the publisher before submission.

1. McDonagh TA, Metra M, Adamo M, et al. 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure. *Eur Heart J.* 2021;42(36):3599-3726.
2. Attia ZI, Kapa S, Lopez-Jimenez F, et al. Screening for cardiac contractile dysfunction using an artificial intelligence-enabled electrocardiogram. *Nat Med.* 2019;25:70-74.
3. Poterucha TJ, Elias P, et al. Detecting structural heart disease from electrocardiograms using AI. *Nature.* 2025;644:221-230. doi:10.1038/s41586-025-09227-0.
4. Hannun AY, Rajpurkar P, Haghpanahi M, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nat Med.* 2019;25:65-69.
5. Ribeiro AH, Ribeiro MH, Paixão GMM, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. *Nat Commun.* 2020;11:1760.
6. Wagner P, Strodthoff N, Bousseljot RD, et al. PTB-XL, a large publicly available electrocardiography dataset. *Sci Data.* 2020;7:154.
7. Strodthoff N, Wagner P, Schaeffter T, Samek W. Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE J Biomed Health Inform.* 2021;25(5):1519-1528. Benchmark values from Table II of arXiv:2004.13701.
8. Li J, …, Hong S, et al. An electrocardiogram foundation model built on over 10 million recordings. *NEJM AI.* 2025;2(7). doi:10.1056/AIoa2401033.
9. McKeen K, Masood S, Toma A, Rubin B, Wang B. ECG-FM: an open electrocardiogram foundation model. *JAMIA Open.* 2025;8(5):ooaf122. doi:10.1093/jamiaopen/ooaf122.
10. Coppola E, et al. HuBERT-ECG as a self-supervised foundation model for broad and scalable cardiac applications. *medRxiv.* 2024. doi:10.1101/2024.11.14.24317328.
11. Al-Masud MA, Lopez Alcaraz JM, Strodthoff N. Benchmarking ECG foundational models: a reality check across clinical tasks. *ICLR.* 2026. arXiv:2509.25095.
12. Coppola E, Fiorini S, Liò P, Savardi M, Signoroni A. An ECG foundation model for zero-shot transfer from hospital to point-of-care devices. arXiv:2608.03690. 2026.
13. European Parliament and Council. Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). *Off J Eur Union.* 12 July 2024.
14. Wan Z, et al. MEIT: multi-modal electrocardiogram instruction tuning on large language models for report generation. arXiv:2403.04945. 2024.
15. Zhao Y, et al. ECG-Chat: a large ECG-language model for cardiac disease diagnosis. arXiv:2408.08849. 2024.
16. Liu R, et al. Teach multimodal LLMs to comprehend electrocardiographic images. arXiv:2410.19008. 2024.
17. Lan X, et al. GEM: empowering MLLM for grounded ECG understanding with time series and images. *NeurIPS.* 2025. arXiv:2503.06073.
18. Sundararajan M, Taly A, Yan Q. Axiomatic attribution for deep networks. *Proc ICML.* 2017:3319-3328.
19. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. *NeurIPS.* 2018.
20. Sturmfels P, Lundberg S, Lee SI. Visualizing the impact of feature attribution baselines. *Distill.* 2020. doi:10.23915/distill.00022.
21. Kindermans PJ, Hooker S, Adebayo J, et al. The (un)reliability of saliency methods. In: *Explainable AI: Interpreting, Explaining and Visualizing Deep Learning.* LNCS 11700. Springer; 2019:267-280.
22. Arends et al. Signal or noise? Evaluating commonly used attribution methods for explaining deep neural networks in electrocardiogram classification. *Eur Heart J Digit Health.* 2026;7(3). doi:10.1093/ehjdh/ztag038.
23. Gumpfer N, Guckert M, Sossalla S, Aßmus B, Hannig J. Beyond local inspection: global, guideline-grounded evaluation of post-hoc XAI methods for ECG classification. arXiv:2607.24035. 2026.
24. Ghassemi M, Oakden-Rayner L, Beam AL. The false hope of current approaches to explainable artificial intelligence in health care. *Lancet Digit Health.* 2021;3(11):e745-e750.
25. Doshi-Velez F, Kim B. Towards a rigorous science of interpretable machine learning. arXiv:1702.08608. 2017.
26. Mehari T, Strodthoff N. Self-supervised representation learning from 12-lead ECG data. *Comput Biol Med.* 2022;141:105114.
27. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *Proc CVPR.* 2016:770-778.
28. Filice F, De Rose E, Bartucci S, Calimeri F, Perri S. Looking beyond accuracy: a holistic benchmark of ECG foundation models. arXiv:2601.21830. 2026.
29. Simonyan K, Vedaldi A, Zisserman A. Deep inside convolutional networks: visualising image classification models and saliency maps. *ICLR Workshop.* 2014.
30. Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. *Proc ICCV.* 2017:618-626.
31. Bach S, Binder A, Montavon G, Klauschen F, Müller KR, Samek W. On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance propagation. *PLoS One.* 2015;10(7):e0130140.
32. Zeiler MD, Fergus R. Visualizing and understanding convolutional networks. *ECCV.* 2014:818-833.
33. Hooker S, Erhan D, Kindermans PJ, Kim B. A benchmark for interpretability methods in deep neural networks. *NeurIPS.* 2019.
34. Suh et al. Evaluating feature attribution methods for electrocardiogram. arXiv:2211.12702. 2022.
35. Wagner P, Mehari T, Haverkamp W, Strodthoff N. Explaining deep learning for ECG analysis: building blocks for auditing and knowledge discovery. *Comput Biol Med.* 2024;176:108525. doi:10.1016/j.compbiomed.2024.108525.
36. Getnet Y, Tasissa A, Dargie W. Shift-invariant feature attribution in the application of wireless electrocardiograms. arXiv:2603.20462. 2026.
37. Kokhlikyan N, Miglani V, Martin M, et al. Captum: a unified and generic model interpretability library for PyTorch. arXiv:2009.07896. 2020.
38. Efron B, Tibshirani RJ. *An Introduction to the Bootstrap.* Chapman & Hall; 1993.
39. Wilcoxon F. Individual comparisons by ranking methods. *Biometrics Bull.* 1945;1(6):80-83.
40. Holm S. A simple sequentially rejective multiple test procedure. *Scand J Stat.* 1979;6(2):65-70.
41. Sokolow M, Lyon TP. The ventricular complex in left ventricular hypertrophy as obtained by unipolar precordial and limb leads. *Am Heart J.* 1949;37(2):161-186.
42. Kalyakulina AI, et al. LUDB: a new open-access validation tool for electrocardiogram delineation algorithms. *IEEE Access.* 2020;8:186181-186190.

---

## Appendix

### A. Training history

**Table A1.** Training and validation metrics by epoch.

| Epoch | Train loss | Val loss | Val macro AUROC | Val macro AUPRC | LR |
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

### B. Enrichment, predicted cohort

**Table B1.** Patient-weighted window enrichment in the predicted cohort.

| Class | P | PR | QRS | ST | T | other |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.53 | 0.68 | 3.04 | 0.42 | 1.20 | 0.43 |
| MI | 0.48 | 0.90 | 3.99 | 0.51 | 0.47 | 0.35 |
| STTC | 0.60 | 0.82 | 2.76 | 0.81 | 0.89 | 0.39 |
| CD | 0.75 | 0.69 | 3.47 | 0.82 | 0.50 | 0.41 |
| HYP | 0.70 | 0.61 | 2.54 | 0.96 | 0.91 | 0.51 |

Top leads in the predicted cohort: NORM V5, aVR, V6; MI V5, V1, aVL; STTC V2, V3, V5; CD V1, aVF, III; HYP V5, V1, V6.

### C. Lead shares, true-positive cohort

**Table C1.** Patient-weighted share of positive IG by lead in the true-positive cohort.

| Class | I | II | III | aVR | aVL | aVF | V1 | V2 | V3 | V4 | V5 | V6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | .069 | .100 | .042 | .105 | .051 | .070 | .068 | .101 | .081 | .080 | .129 | .104 |
| MI | .063 | .079 | .087 | .057 | .091 | .091 | .111 | .090 | .069 | .078 | .111 | .074 |
| STTC | .064 | .089 | .061 | .088 | .068 | .077 | .093 | .111 | .088 | .070 | .098 | .093 |
| CD | .059 | .093 | .104 | .060 | .079 | .105 | .136 | .101 | .075 | .050 | .073 | .065 |
| HYP | .060 | .080 | .061 | .071 | .068 | .071 | .121 | .085 | .075 | .070 | .138 | .100 |

### D. Test subgroups (AUROC)

**Table D1.** Test AUROC by sex and age group within each superclass.

| Class | Male | Female | < 40 | 40-59 | 60-79 | ≥ 80 |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0.948 | 0.940 | 0.883 | 0.924 | 0.938 | 0.919 |
| MI | 0.934 | 0.914 | 0.962 | 0.938 | 0.896 | 0.886 |
| STTC | 0.943 | 0.919 | 0.944 | 0.938 | 0.925 | 0.877 |
| CD | 0.932 | 0.908 | 0.855 | 0.910 | 0.921 | 0.928 |
| HYP | 0.900 | 0.909 | 0.969 | 0.904 | 0.907 | 0.821 |

The age bands hold 284, 639, 914 and 321 ECGs. Positives in the youngest band are few (7 MI, 10 HYP).

### E. Reproducibility

Data configuration hash `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b`. Checkpoint SHA256 `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86`. Stage 10 fingerprints are in `xai_atlas/val_summary.json`. Stage 11 ran with commit `6793ad9d6` of branch `develop` on CUDA in float32 (TF32 off). Both fills and five controls covered all 2,267 of 2,267 true-positive pairs (1,865 ECGs, 1,689 patients, none excluded). The maximum absolute difference from the published probability was 3.6 × 10⁻⁴, within the 10⁻³ tolerance.

Stage 12 ran with commit `d9e44162f` of branch `develop` on CUDA in float32 (TF32 and autocast off) and covered the same 2,267 true-positive pairs. The maximum absolute difference from the published probability was 3.6 × 10⁻⁴. The maximum difference between per-pair shares calculated from the stored IG maps and the stage 10 pairs CSV was 0.0.

Stage 13 ran on CUDA in float32 (TF32 off) with stage 13 code identical to commit `775de529d`; `robustness/test_summary.json` does not record a commit. The maximum absolute difference from the published test probability was 5.2 × 10⁻⁴, within the 10⁻³ tolerance.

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

GPU training is not bit-exact across hardware and library versions, so a rerun can differ in the last digits.

### F. Glossary

**Table F1.** Terms used in the attribution and faithfulness analyses.

| Term | Meaning |
| --- | --- |
| Pair | One (ECG, class) combination |
| True-positive pair | Probability ≥ class threshold and label = 1 |
| Share (s) | Fraction of an ECG's positive IG in a lead, window or cell |
| Time share (τ) | Share of the 10 s occupied by a window |
| Enrichment (E) | Patient-mean share ÷ patient-mean time share |
| Share contrast | Ratio of a class's window share to the NORM share |
| Enrichment contrast | Ratio of a class's window enrichment to the NORM enrichment |
| Faithfulness | Agreement between an attribution and the model's actual sensitivity to perturbation |
| Parameter-randomization sanity check | Comparison of IG with stored trained IG as model weights are reset from head to stem |
| Amplitude reference | Absolute value of the z-scored input at each lead and sample, computed without a model |

### G. Data dictionary

**Table G1.** Source metadata and derived fields. The classifier receives the waveform. These fields identify recordings, define targets and cohorts, or support quality and subgroup analyses.

| Column | Type | Meaning | Used for |
| --- | --- | --- | --- |
| `ecg_id` | Numeric identifier | Unique recording ID | Join metadata, waveforms, predictions and explanations. |
| `patient_id` | Numeric identifier | Shared ID for recordings from one patient | Check split isolation and weight atlas estimates by patient. |
| `age` | Numeric, years | Age at recording. The value 300 denotes age over 89. | Describe the cohort and group test results by age. |
| `sex` | Categorical code | Recorded sex (0 male, 1 female) | Describe the cohort and group test results by sex. |
| `height` | Numeric, cm | Recorded height, possibly missing | Assess measurement coverage in the EDA. |
| `weight` | Numeric, kg | Recorded weight, possibly missing | Assess measurement coverage in the EDA. |
| `strat_fold` | Integer | Patient-level fold assigned by PTB-XL | Assign training, validation and test records. |
| `scp_codes` | Text encoding a dictionary | SCP statements and their reported likelihoods | Map diagnostic statements to superclass targets. |
| `filename_lr` | Path string | Relative base path of the 100 Hz recording | Locate the model input waveform. |
| `baseline_drift` | Free text | Note on baseline wander | Flag documented baseline drift. |
| `static_noise` | Free text | Note on static noise | Flag documented static noise. |
| `burst_noise` | Free text | Note on intermittent noise | Flag documented noise bursts. |
| `electrodes_problems` | Free text | Note on electrode problems | Flag documented electrode issues. |
| `NORM`, `MI`, `STTC`, `CD`, `HYP` | Derived binary indicators | Presence of a diagnostic code for each superclass under D1 | Define the multi-label targets. |
| `included` / `exclusion_reason` | Derived boolean / text | D2 sets `included=False` and records `no_superclass` when no diagnostic superclass is present. | Select labelled ECGs and trace exclusions back to the source. |
