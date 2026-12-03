# Preparing ECG Data for Classification and Explainable AI

This plan proposes how to turn the PTB-XL exploratory findings into data suitable for modeling. Each step explains the question, method, rationale, and expected result. Cleaning and creation of a training dataset are still pending.

The research direction under consideration uses ECGs for classification and Explainable AI (XAI) to investigate what influences predictions. MIMIC-IV-ECG is the intended primary source. PTB-XL at 500 Hz supports exploration and method development, and LUDB serves as a separate source for validating beat detection and wave delineation. The [EDA report](EDA_FINDINGS.md) describes the findings to date.

The prediction labels, the choice of waveform-only or additional inputs, and each dataset's role in training and evaluation remain open. The examples illustrate decision-making without assuming the team has selected five classes or a specific condition.

## Table of contents

[Preparation workflow](#mach-chuan-bi) · [1. Prediction task](#chuan-bi-1) · [2. Sources and splits](#chuan-bi-2) · [3. Joins](#chuan-bi-3) · [4. Metadata](#chuan-bi-4) · [5. Quality](#chuan-bi-5) · [6. Labels](#chuan-bi-6) · [7. PTB-XL and MIMIC](#chuan-bi-7) · [8. Waveforms](#chuan-bi-8) · [9. Transformations](#chuan-bi-9) · [10. Training parameters](#chuan-bi-10) · [11. Verification](#chuan-bi-11) · [Limitations](#chuan-bi-gioi-han)

<a id="mach-chuan-bi"></a>
## Preparation workflow

Cleaning addresses issues supported by evidence. Integration joins information with the right identity and meaning. Preprocessing transforms data to meet model input requirements. These steps depend on one another. Identify the patient and waveform file for a record before deciding how to process it.

**Define the task → inventory and split the data → join tables → assess quality → define labels → standardize inputs → compare before and after → produce traceable derived data.**

<a id="chuan-bi-1"></a>
## 1. Define the target and the information available at prediction time

A prediction example might be a 10-second ECG or another segment or context. Define one example, what the model predicts, and which research question the prediction addresses. The target could be a single group, several simultaneous codes, or a level of a hierarchy. This choice remains open.

Specify whether inputs consist only of the 12-lead waveform or include information such as age, sex, RR, or P/QRS/T intervals. For each additional variable, document its source, when it was generated, and how often it is available. If a variable only becomes available after the report used to generate the target, including it may expose part of the answer. This is **label leakage**. Automatically measured waveform features are another research option. They do not carry clinical confirmation by default.

A task specification should address at least the following:

| Question | Decision |
| --- | --- |
| Unit | One ECG, one beat, or one patient? |
| Output | Which labels? One or several? What defines positive, negative, and uncertain? |
| Input | Which waveforms? Will the model use metadata or precomputed features? |
| Evaluation | Which development and evaluation splits and metrics? Will the evaluation use ECGs or patients as the unit? |
| XAI | Which predictions, leads, and time intervals will it explain? How will the team test stability and the relationship to the model? |

**Rationale.** Rare signals, pacemaker activity, or unusual beats may help the model predict the target. Define the task before deciding to remove or transform them. **Deliverable.** A specification reviewed by the team that distinguishes resolved decisions from open ones.

<a id="chuan-bi-2"></a>
## 2. Fix sources, identifiers, and splits

Build a manifest with one row per ECG. Include the dataset name and version, source record ID, patient ID within the dataset, waveform path, sampling rate, split, and label source. Use **dataset + ID** as a composite key. Matching numeric IDs from two sources do not establish that the people or ECGs are the same.

For PTB-XL, the analysis used folds 1–8 for training, 9 for validation, and 10 for testing. It found no patient in more than one fold in this release. The authors also recommend this split. Change it only after defining the evaluation question and documenting how the change affects comparability. [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)

For MIMIC-IV-ECG, first inventory the available release and verify the patient and recording keys. Build or use a split suited to the objective for that source. If the goal is to evaluate on unseen people, keep their ECGs in one split each. Check for suspected duplicate waveforms across splits where possible. Distinct IDs alone do not establish that waveforms differ.

**Rationale.** A patient or signal appearing in both training and test can make evaluation optimistic because the model has seen closely related information. **Deliverable.** A versioned manifest, a patient and ECG overlap report, and a decision on how to handle possible duplicates.

<a id="chuan-bi-3"></a>
## 3. Join tables within each source

Join metadata, waveform paths, labels, and quality status using verified keys. Compare row counts, distinct IDs, unmatched rows, and repeated keys before and after each join. A table with multiple rows per ECG can multiply rows. Count unique ECGs independently of the combined row count.

For example, a waveform table has one row for ECG 1, and a lead table has 12 rows for ECG 1. Joining the tables yields 12 rows for one ECG. A beat or fiducial point table also needs the lead, detector, method, position or beat ID, and version. If the model requires an ECG-level feature, define the aggregation and denominator before joining.

In the MIMIC-IV-ECG documentation, `subject_id` identifies the patient and `study_id` identifies the recording. Machine measurements and linked reports come from different sources. Check equivalence before treating either like a PTB-XL annotation. Verify keys and table availability on the actual data before joining. [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/)

**Rationale.** Joining on the wrong ID or multiplying rows can corrupt labels and denominators even when the program runs successfully. **Deliverable.** A linked table traceable to source files and a row and key audit for each join.

<a id="chuan-bi-4"></a>
## 4. Evaluate and handle metadata according to its use

Retain the original value and its status. When deriving a field, save a separate column or table and document the transformation. Treat age `300` as a PTB-XL de-identification value. Missing values, zero, the string `unknown`, and text containing `nan` have different meanings.

Height and weight have substantial missingness. Investigate context for some extreme values. There is insufficient evidence to replace 6 cm with another value or remove the entire record. Missing fields that play no role in input or label definitions do not by themselves invalidate an ECG. For fields the model uses, choose a representation for unknown values after examining coverage by group.

**Rationale.** Blanket rules can discard useful records or fabricate values. **Deliverable.** An issue table, the chosen representation, the number of affected ECGs and people, and a reference back to source values.

<a id="chuan-bi-5"></a>
## 5. Evaluate quality at the file, ECG, lead, and segment levels

Distinguish unreadable files, missing samples, and unknown units or leads from signal characteristics that only warrant inspection. In PTB-XL, ECG 12722 has a V5 lead that stays at 0 for 10 seconds. This evidence concerns **one lead** and does not establish that the entire ECG is unusable.

Missed fiducial points can arise from the signal, morphology, or detector limitations. A missing interval can result from absent or incorrectly ordered fiducial points or ambiguous matching. These states do not establish file corruption. Training percentiles and exploratory thresholds can prioritize cases for inspection before any exclusion threshold is set.

Check whether the model accepts missing leads. Then consider retaining and flagging the record, sending it for review, or excluding it from a specific experiment if it fails minimum input requirements. Avoid reconstructing leads or removing unusual beats automatically. Support each decision with evidence and count the affected records, patients, labels, and sources.

**Rationale.** Overly broad quality rules can discard pathological cases the model needs to learn. **Deliverable.** A status and reason table at the appropriate level, with figures or metrics traceable to the cases flagged for inspection.

<a id="chuan-bi-6"></a>
## 6. Define training labels

In PTB-XL, `scp_codes` records the codes and their likelihood values. `scp_statements.csv` groups codes into diagnostic, form, and rhythm statements and defines a diagnostic hierarchy. An ECG can have multiple codes. A present code with likelihood `0` is not a negative label. An absent code also does not establish a confirmed negative diagnosis. [PTB-XL data definition](https://physionet.org/content/ptb-xl/1.0.3/)

After selecting the target labels, document which source codes contribute to each label and how to handle multiple codes in the same group, likelihood, and ambiguous cases. For binary labels, state what qualifies as negative given the available evidence and which cases cannot be assigned a label. A blanket fill of 0 can conceal these assumptions.

For example, if two diagnostic codes map to the same class, count that class once for the ECG. Other classes can appear in the same ECG. This example leaves the decision on a five-class task open.

**Rationale.** The EDA describes recorded codes. Training requires a testable target definition. **Deliverable.** A versioned mapping, label provenance, counts of positive, negative, and undetermined cases by split, and cases that need review.

<a id="chuan-bi-7"></a>
## 7. Compare PTB-XL and MIMIC before considering integration

Before combining the data, conduct equivalent EDA on MIMIC. Inspect actual files, metadata, leads, sampling rates, duration, reports, missingness, and identifiers. Compare label definitions and origins. PTB-XL supplies SCP codes. MIMIC-IV-ECG supplies waveforms, machine information, and report links under its own structure. Check report availability and access rights on the actual data. [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/1.0/)

For each label or attribute, document both source definitions, evidence of equivalence, differences, and whether a mapping is possible. Retain the original content and require evidence beyond similar names. A shared 500 Hz rate provides partial technical compatibility. Labels, populations, and equipment still need comparison.

The team can keep the datasets separate, develop on one and evaluate on the other, or combine them for training if the objective and evidence support that choice. This decision remains open. LUDB continues to serve as a reference for validating fiducial points in its existing role. Its use does not add disease labels to the classifier dataset.

**Rationale.** Early integration without checking label meaning can produce a large dataset that answers the wrong question. **Deliverable.** A compatibility report, a mapping with provenance, and defined roles for each dataset.

<a id="chuan-bi-8"></a>
## 8. Create a minimal waveform representation

Use each record's header to check lead names and order, sampling rate, sample count, units, gain, baseline, and invalid values. Document the input conventions for lead names, units, array dimensions, and length. If reordering columns, retain a mapping to source order. If converting units, record the formula and verify the results.

For ECG 1 in PTB-XL, the physical array has shape `(5000, 12)`, with time samples × leads. A model may require a different dimension order. Document the conversion while preserving the meaning of each position. This verified example should not become an unchecked assumption for other sources.

Retain the source path, original sample index, and original lead. A minimal input can be the calibrated, unfiltered physical signal. Check each model's requirements before defining the final input.

**Rationale.** Reversing leads or applying calibration twice can make the model and XAI misrepresent the signal. **Deliverable.** A format specification, a header-to-array check, and an example tracing one element to its source.

<a id="chuan-bi-9"></a>
## 9. Test preprocessing transformations against a control

Start with the minimal representation, then test individual transformations such as a justified filter or normalization. Compare raw and transformed signals on representative examples, including unusual rhythms, suspected noise, and recording edges. Document amplitude, shape, changes in regions of interest, conditions of use, parameters, and cases the transformation cannot handle.

The 0.5 Hz high-pass filter used to support P/QRS/T delineation belongs to that analysis branch. The EDA does not establish it as optimal for classification. Normalization by lead or ECG can change amplitude information. If resampling or cropping, document how to map sample positions back to the source time and lead for XAI.

Select approaches using development data and predefined criteria. Adjusting a rule based on test results compromises the independence of that evaluation. Evaluate effects on XAI separately. Classifier accuracy alone cannot establish explanation quality.

**Rationale.** A transformation can reduce noise while removing or changing important characteristics. **Deliverable.** A before-and-after comparison, configuration, checks, and a proposed approach with its rationale.

<a id="chuan-bi-10"></a>
## 10. Fit parameters on training data and apply them consistently

Some preprocessing steps **learn parameters** from data, including training mean and standard deviation, an imputation model, or feature selection rules. Split the data first. Fit these parameters on the training set and apply the fixed values to validation and test. For cross-validation, fit parameters again on the training portion of each fold.

If using augmentation or resampling to balance classes, apply them within training. Keep augmented test examples out of training. Fixed transformations applied per record may not require fitting on the training set. Even then, define them before evaluation and apply the same rules consistently.

Use validation for development choices and test for final evaluation. Disclose that the PTB-XL validation and test sets were examined in the EDA. Consider a separate evaluation source if the objective requires more independent validation. [Data leakage examples — scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html)

**Rationale.** Fitting parameters on every split can leak evaluation data into the model. **Deliverable.** Saved parameters, the scope of data used to fit them, and evidence of correct application to each split.

<a id="chuan-bi-11"></a>
## 11. Verify before and after and export derived data

Compare ECG, patient, lead, label, and missingness counts before and after each rule. Compare changes by split, label group, age and sex, site, or device as appropriate. Count patients and ECGs separately. Explain each exclusion or ineligible case for the task. Include sample counts when reporting small groups.

Check key uniqueness, patient and ECG isolation across splits, label consistency, and input units, dimensions, and finite values against the chosen contract. Rerun on a sample and compare values and hashes as appropriate. Record source IDs, configuration, and code version for derived outputs. Save training-derived rules and values for reuse.

Deliver a manifest, label table, quality status table, and versioned preprocessing components. Decide whether to store derived waveforms or read the originals directly based on size and practical needs. Keep source data intact. Provide an example that traces a model input to the source ECG, lead, and time.

**Rationale.** Complete record counts alone cannot establish label correctness or show that groups are affected equally. **Deliverable.** A verification report with denominators and unresolved cases, and a reproducible data version.

<a id="chuan-bi-gioi-han"></a>
## Limitations and evaluation considerations

| Issue | Current evidence | Decision limitation |
| --- | --- | --- |
| Final task | Classification and XAI are the research directions. The team has yet to select labels and inputs. | A cleaning rule cannot yet be shown to fit every task. |
| ECG 12722, lead V5 | The lead is constant at 0 in the source examined. | Retaining, excluding, or masking depends on the model and validation. The evidence does not support synthesizing a signal. |
| Missing QRS detection or P/QRS/T points | Some leads or beats are ineligible, or the two methods disagree. | This does not establish waveform corruption or make the ECG unusable for a waveform-only classifier. |
| Missing or very small height and weight | The EDA found substantial missingness and some measurements that need review. | Avoid guessing replacement values. Impact depends on whether the field is used. |
| Quality percentiles | Reference values come from training by lead and measurement conditions. | They prioritize review. They are not clinical thresholds or exclusion criteria. |
| Validation and test have been described | The EDA reviewed metadata and selected waveform cases as requested. | Disclose the scope. Selecting rules on the test set would compromise evaluation independence. |
| PTB-XL and MIMIC comparison | Both have a 500 Hz version, and their data and label structures differ. | Explore MIMIC and establish label compatibility before pooling or cross-evaluation. |
| LUDB | Provides expert annotations for detector and fiducial point validation. | Errors measured on LUDB do not establish accuracy for individual PTB-XL or MIMIC ECGs. |
| XAI | Intended to explain classifier outputs. | A highlighted region shows what the explanation method returned under those conditions. It does not establish cause or diagnosis. |

The findings provide evidence for designing rules. A final cleaning and preprocessing pipeline for the project still requires the team to agree on the task, examine MIMIC, and evaluate the effects of each option.
