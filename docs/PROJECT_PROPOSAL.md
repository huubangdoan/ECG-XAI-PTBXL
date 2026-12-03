# Research Proposal for Two ECG Project Directions on PTB-XL

**Explainable Multi-label ECG Abnormality Classification and ECG Signal Quality Assessment and Robustness Analysis**

| Purpose |
|---|
| Explain how the structure and annotations of PTB-XL support the two research directions. Propose problem definitions, pipelines, models, evaluation metrics, and methodological considerations. |

## Table of contents

1. Executive summary
2. PTB-XL characteristics that motivate the two research directions
3. Problem 1 — Explainable Multi-label ECG Abnormality Classification
4. Problem 2 — ECG Signal Quality Assessment and Robustness Analysis
5. Comparison and options for combining the two directions
6. Implementation recommendations
7. References

| Scope |
|---|
| This report focuses on the two selected problems. The dataset statistics and descriptions inform the research design. Before finalizing the experiments, verify them against the exact PTB-XL release downloaded and check the values in the CSV files. |

## 1. Executive summary

PTB-XL is a 12-lead ECG dataset suited to ECG abnormality classification, signal quality analysis, and model reliability evaluation. The two directions address complementary questions. Which ECG abnormalities can a model identify? How does input signal quality affect predictions and their explanations?

| Overall proposal |
|---|
| Build a multi-label model to predict the 5 PTB-XL diagnostic superclasses. Then evaluate performance and explanations across ECG groups with different quality annotations and on waveforms with controlled added noise. |

| Research direction | Main objective | Output |
|---|---|---|
| Explainable Multi-label ECG Abnormality Classification | Predict multiple ECG abnormality groups and explain the predictions. | NORM, MI, STTC, CD, HYP labels, per-label probabilities, and feature, lead, and time attributions. |
| ECG Signal Quality Assessment | Identify records with quality issues, the type of noise, or both. | Good/flagged quality or multi-label quality issue flags. |
| Robustness Analysis | Measure how noise changes performance, predictions, and attributions. | Performance degradation, prediction stability, and attribution stability. |

### Recommended direction

- Prioritize multi-label ECG classification if the team needs a clearly defined project that aligns directly with the dataset labels.
- Focus on signal quality and robustness if the team wants to investigate AI reliability through a deeper experimental question.
- If time allows, combine the directions into one project. Classify ECG abnormalities, explain predictions, and test whether signal quality degrades performance or the explanations.

## 2. PTB-XL characteristics that motivate the two research directions

### 2.1. Multi-label dataset structure

PTB-XL contains 21,799 ECG records from 18,869 patients. Each record is a 10-second, 12-lead ECG available at 500 Hz and in a downsampled 100 Hz version. One ECG can have several diagnoses, so multi-label classification reflects the label structure more closely than multiclass classification.

| Diagnostic superclass | Meaning | Labeled records* |
|---|---|---|
| NORM | Normal ECG | 9,514 |
| MI | Myocardial Infarction | 5,469 |
| STTC | ST/T Changes | 5,235 |
| CD | Conduction Disturbance | 4,898 |
| HYP | Hypertrophy | 2,649 |

\* Counts come from the PTB-XL paper. The groups overlap, so adding them would overcount unique ECGs.

### 2.2. Raw waveforms and metadata for cross-checking

- Raw signals have 12 leads. A 10-second recording has 5,000 samples per lead at 500 Hz or 1,000 at 100 Hz.
- Metadata includes age, sex, recording information, `scp_codes`, `strat_fold`, and signal quality fields.
- Use `scp_statements.csv` to map SCP-ECG codes by description and group. Avoid hard-coding the mapping from code names.

### 2.3. Available signal quality annotations

The original paper describes `baseline_drift`, `static_noise`, `burst_noise`, and `electrodes_problems`. The reported rates are 7.36%, 14.94%, 2.81%, and 0.14%, respectively. A record can have several issues, so these rates can overlap.

| Annotation field | Meaning | Reported rate |
|---|---|---|
| baseline_drift | Baseline wander or unusual baseline changes | 7.36% |
| static_noise | Static or electrical noise | 14.94% |
| burst_noise | Sudden or intermittent noise | 2.81% |
| electrodes_problems | Electrode-related problems | 0.14% |

| How to interpret 77.01% |
|---|
| About 77.01% of records have none of these quality annotations. Describe those ECGs as records without annotated quality issues. Noise or other issues can still be present. |

### 2.4. Patient-level folds help prevent leakage

PTB-XL provides patient-level `strat_fold` assignments. A common experimental design uses folds 1–8 for training, fold 9 for validation, and fold 10 for testing. Random splitting by ECG record can put the same patient's recordings in both training and test sets.

## 3. Explainable Multi-label ECG Classification and Visualization

| Proposed project title |
|---|
| Explainable Multi-Label Classification of Cardiac Abnormalities Using 12-Lead ECG Signals |

### 3.1. Rationale

The project uses 12-lead ECGs from PTB-XL to develop an ECG abnormality classification system with Explainable AI.

- Classify ECGs into five diagnostic superclasses using ResNet1D.
- Use Integrated Gradients to visualize which parts of the signal have high attribution for each prediction.
- Build an application to display the ECG, classification results, and XAI heatmap.

The project prioritizes practical use and deployment. It uses established models and XAI methods.

### 3.2. Problem definition

| Component | Agreed choice |
|---|---|
| Dataset | PTB-XL 1.0.3. |
| Input | 12-lead ECG, 10 seconds, 100 Hz (12 × 1,000). |
| Output | Five diagnostic superclasses: NORM, MI, STTC, CD, HYP. |
| Task | Multi-label classification. |
| Main model | ResNet1D. |
| XAI method | Integrated Gradients. |
| Data split | Folds 1–8 (train), fold 9 (validation), fold 10 (test). |

An ECG can belong to several classes. Map labels using `scp_codes` and `scp_statements.csv`, and define how to handle records without a diagnostic superclass.

### 3.3. Research questions

**RQ1 — ECG Classification.** How effectively can ResNet1D classify 12-lead ECG signals into five diagnostic superclasses?

Evaluate ResNet1D on these five ECG groups using machine learning metrics.

**RQ2 — Explainable AI Visualization.** Which ECG leads and temporal regions receive high attribution for each predicted class?

Use Integrated Gradients to identify and visualize the leads and time intervals with high attribution for each class.

**RQ3 — Basic XAI Verification.** Do ECG regions highlighted by Integrated Gradients influence the model's predictions when modified in a controlled experiment?

Test whether modifying a region with high attribution changes the model output more than modifying a control region.

### 3.4. Implementation pipeline

| Step | Work | Notes |
|---|---|---|
| 1. Dataset and Label Preparation | Use PTB-XL 1.0.3, map labels to the five diagnostic superclasses, and validate data and labels. | Preserve the patient-level split. Distinguish missing and negative labels under the agreed convention. |
| 2. Signal Preprocessing | Read 100 Hz ECG waveforms with WFDB and check the signal structure. | Normalize using parameters computed on the training set. |
| 3. ResNet1D Model Development | Train a multi-label ResNet1D using BCEWithLogitsLoss and monitor validation. | Save the best checkpoint under the defined criterion. |
| 4. Classification Evaluation | For the five superclasses, evaluate AUROC, AUPRC, F1, precision, and recall. | Analyze correct and incorrect predictions. |
| 5. XAI Implementation and Visualization | Apply Integrated Gradients to the trained ResNet1D. Compute attribution for each class, lead, and time position. | Generate a heatmap and overlay it on the waveform with Matplotlib. |
| 6. Basic XAI Verification | Select a small validation subset. Use an occlusion test on high-attribution regions and equally sized control regions. | Compare changes in prediction scores and describe the limitations of the test. |
| 7. Interactive Visualization | Build a Streamlit app to select an ECG, view 12 leads and five prediction scores, select a class, toggle the heatmap, and zoom into a time interval. | Display the actual ECG with attribution aligned to the corresponding lead and time. |
| 8. Error Analysis and Final Evaluation | Analyze correct predictions, errors, and unusual waveforms. Summarize classifier and XAI results. | Report what the system can do and where it is limited. |

### 3.5. Model and XAI method

**Main model — ResNet1D**

| Component | Choice |
|---|---|
| Model | ResNet1D |
| Input | 12 × 1,000 ECG array |
| Output | 5 logits |
| Inference activation | Sigmoid |
| Loss | BCEWithLogitsLoss |
| Framework | PyTorch |

**Explainable AI — Integrated Gradients**

Use Integrated Gradients to compute the attribution of each ECG sample to the output for a selected class. The method does not require training a second model.

| XAI output |
|---|
| A 12 × 1,000 attribution matrix supports a heatmap by lead and time. It shows regions that the explanation method identifies as influential for the prediction. Attribution does not establish a medical diagnosis. |

### 3.6. Evaluation metrics

**A. Classification performance**

| Metric | Role |
|---|---|
| Macro AUROC | Average the discrimination performance across classes. |
| Macro AUPRC | Evaluate precision–recall performance under label imbalance. |
| Per-class F1-score | Balance precision and recall for each class. |
| Precision | Measure the proportion of positive predictions that agree with dataset labels. |
| Recall | Measure the proportion of positive labels the model identifies. |
| Hamming Loss | Measure the error rate across individual label decisions. |

**B. Basic XAI verification — Occlusion test**

Compare the changes in prediction score after masking a high-attribution region and an equally sized control region. This test checks a basic relationship between attribution and model behavior. It cannot establish the clinical accuracy of the full heatmap.

### 3.7. Risks and considerations

| Risk | Mitigation |
|---|---|
| Data leakage | Keep the test set out of training and tuning. |
| Class imbalance | Evaluate by class and select thresholds on validation. |
| Uncertain labels | Distinguish dataset labels from confirmed medical diagnoses. |
| Signal quality | Flag unusual signals. Assess whether each case is noise before deciding if it should be removed. |
| XAI interpretation | High attribution alone does not establish that a disease sign is present. |
| Baseline dependence | Document the Integrated Gradients baseline. |
| Visualization | Align heatmaps with the leads and time axis, and apply the defined color normalization. |
| Occlusion artifacts | Control waveform modifications and apply them consistently. |

### 3.8. Expected deliverables

| Deliverable | Description |  |
|---|---|---|
| 1. Trained ECG Classification Model | A trained ResNet1D that predicts the five diagnostic superclasses. |  |
| 2. Classification Evaluation Results | AUROC, AUPRC, F1-score, precision, recall, and error analysis. |  |
| 3. XAI Heatmaps | 12-lead ECGs with Integrated Gradients heatmaps for each class and basic occlusion test results. |  |
| 4. Interactive Application | A Streamlit app to select ECGs and view predictions, waveforms, and XAI heatmaps. |  |
| Final deliverables | Model + Metrics + Heatmap + App. |  |
