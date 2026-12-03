# ECG Data Analysis Report Guide

## 7 core components for data analysis

1. **Title and summary.** Include the title, author, date, and a short executive summary of the key findings. Write the summary last.
2. **Introduction and objectives.** State the business problem or question and the goals of the analysis.
3. **Data description.** Describe the source, size, period, variables, and known limitations or quality issues.
4. **Methodology.** Explain cleaning, techniques or models, and assumptions.
5. **Findings and results.** Present the analysis with charts, tables, and statistics.
6. **Discussion and interpretation.** Explain what the results mean, how they answer the objectives, and the caveats.
7. **Conclusions and recommendations.** Present the main findings and suggested actions.
8. **Appendix and references (optional).** Include extra tables, code, the data dictionary, and sources.

## Recommended workflow

### 1. EDA

### 2. Preprocessing and processing

| Step | What to do and report |
|---|---|
| Label processing | Map SCP codes to superclasses. Decide whether to use the likelihood value in `scp_codes` (0 means unknown). Define a rule for records with no superclass. Report how many records each rule removes. |
| Signal checks | Confirm the shape is `(1000, 12)`. Check for NaNs, flat leads with standard deviation near 0, and extreme outliers in each lead's amplitude range. |
| Filtering | Remove baseline wander with a 0.5 Hz high-pass or band-pass filter and show a before-and-after plot. At 100 Hz, 50 Hz power-line noise is at the Nyquist limit, so a notch filter does not help. |
| Normalization | Z-score each lead using statistics from the training folds only. State this in the report to explain how the analysis avoids leakage. |
| Ablation | Train or evaluate on raw signals and on filtered signals, then compare. Use the comparison to assess whether preprocessing helps. |
| Tabular features (optional) | PTB-XL+ (2023) provides ECG features such as heart rate, QRS duration, and QT interval. Use these for tabular analysis without building a feature extractor. |

Heavy filtering removes the same noise that robustness analysis needs to study. Keep an unfiltered copy for that analysis.

### 3. Frequent patterns and association rules

Treat each record as one transaction containing:

- Its SCP codes (diagnostic, form, and rhythm statements).
- An age group (under 40, 40 to 60, 60 to 75, over 75) and sex.
- Any quality flags (`baseline_drift`, `static_noise`, and others).

Use pattern mining to ask:

- Which diagnoses co-occur more often than chance? This supports the multi-label setup.
- Do quality flags cluster with certain diagnoses or age groups? This motivates the robustness analysis.
- Do frequent patterns differ by sex or age group? This provides a basis for examining fairness.

## Responsibilities for two people

Track A covers tabular data (metadata, labels, and PTB-XL+ features). Track B covers signals (waveforms, quality, and preprocessing).

### Step 0 — Shared decisions

- Use `ecg_id` as the join key throughout.
- Agree on how to map SCP codes to superclasses, handle likelihood 0, and handle records without a superclass.
- Use folds 1–8 for training, 9 for validation, and 10 for testing.
- Choose one primary PTB-XL+ feature set from the available algorithms (12SL, Uni-G, ECGDeli). Use a second set only to cross-check.
- Agree on folder layout, file naming, and a shared plot style.
