Person A: tabular track (metadata, labels, PTB-XL+ features)

ID: A1
Task: Build the master table
What to do: One row per ecg_id with superclass labels, fold,
  age, sex, quality flags, and a "no superclass" flag
Output: Shared master table and data dictionary
Depends on: Step 0
────────────────────────────────────────
ID: A2
Task: Metadata EDA
What to do: Record and patient counts, records per patient,
  class counts, labels per record, co-occurrence, label share
  per split, age and sex per class (age 300 means over 89)
Output: Figures, tables, short findings
Depends on: A1
────────────────────────────────────────
ID: A3
Task: Feature data audit
What to do: Load the chosen PTB-XL+ feature set and join on
  ecg_id. Check how many ECGs have features, missing values per
  feature, and units
Output: Feature coverage report and feature dictionary
Depends on: A1
────────────────────────────────────────
ID: A4
Task: Feature EDA
What to do: Distributions overall and per class, implausible
  values (e.g. extreme heart rate), redundant features that are
  highly correlated
Output: Figures and a list of problem features
Depends on: A3
────────────────────────────────────────
ID: A5
Task: Feature cleaning
What to do: Rules for missing values and outliers, plus a short
  list of key features. Compute any fill values from training
  folds only
Output: Cleaned feature table and a cleaning log with counts
Depends on: A4
────────────────────────────────────────
ID: A6
Task: Statistical comparison
What to do: Each superclass vs NORM on key features with a
  non-parametric test, effect size, and multiple-testing
  correction. Check whether age differences between classes
  could explain the results
Output: Results table and interpretation
Depends on: A5
────────────────────────────────────────
ID: A7
Task: Tabular baseline model
What to do: Logistic regression and one tree model on the
  features, using the same split and metrics as ResNet1D (macro
  AUROC, AUPRC, F1), plus feature importance
Output: Baseline scores for the model team
Depends on: A5
────────────────────────────────────────
ID: A8
Task: Pattern mining
What to do: Turn each record into a transaction: SCP codes, age
  group, sex, quality flags, discretised features (e.g. wide
  QRS, tachycardia) and B's signal flags. Mine rules, rank by
  lift, compare men and women and age groups
Output: Top rules table and interpretation
Depends on: A5, B4
────────────────────────────────────────
ID: A9
Task: Write-up
What to do: Chapters on metadata EDA, feature analysis, the
  baseline and pattern mining
Output: Report sections
Depends on: All A tasks
