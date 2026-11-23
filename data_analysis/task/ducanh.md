Person B: signal track (waveforms, quality, preprocessing)

ID: B1
Task: Signal audit
What to do: Check every 100 Hz file opens, then check shape
  (1000 × 12), lead order, missing values, flat leads and
  clipping
Output: Audit report and a list of bad records
Depends on: A1
────────────────────────────────────────
ID: B2
Task: Signal EDA
What to do: Amplitude range per lead, overall and per class,
  plus one example 12-lead plot per class
Output: Figures and findings
Depends on: B1
────────────────────────────────────────
ID: B3
Task: Quality-flag analysis
What to do: Rate of each flag overall, per class and per split;
  how often flags appear together; example plots of each noise
  type. State that "unflagged" does not mean "clean"
Output: Tables, example plots, findings
Depends on: A1
────────────────────────────────────────
ID: B4
Task: Per-record signal stats
What to do: For each ECG compute a noise level, a baseline
  drift level, a flat-lead flag and an amplitude outlier flag.
  Check whether these stats separate flagged from unflagged
  records
Output: Stats table sent to A
Depends on: B1, B3
────────────────────────────────────────
ID: B5
Task: Preprocessing pipeline
What to do: Choose and justify the baseline wander filter,
  normalise each lead with training-fold statistics, and make
  before/after plots
Output: Pipeline description, parameters, figures
Depends on: B1
────────────────────────────────────────
ID: B6
Task: Prepared datasets
What to do: Raw, filtered and normalised versions for train,
  validation and test, all saved consistently, plus a short
  dataset card
Output: Ready datasets for the model team and the ablation
Depends on: B5
────────────────────────────────────────
ID: B7
Task: Cross-check with features
What to do: Compare heart rate (or another simple measure) from
  the signals with the PTB-XL+ value. This is optional but
  makes a good validity check
Output: Agreement plot and a note
Depends on: A3, B1
────────────────────────────────────────
ID: B8
Task: Robustness setup
What to do: Define noise types (baseline wander, static noise,
  burst noise, lead dropout) and levels. Apply them to the test
  set only, with fixed random seeds, and plot examples
Output: Noisy test sets and a noise protocol
Depends on: B6
────────────────────────────────────────
ID: B9
Task: Write-up
What to do: Chapters on signal EDA, quality analysis,
  preprocessing and the robustness setup
  dataset card
Output: Ready datasets for the model team and the ablation
Depends on: B5
────────────────────────────────────────
ID: B7
Task: Cross-check with features
What to do: Compare heart rate (or another simple measure) from
  the signals with the PTB-XL+ value. This is optional but
  makes a good validity check
Output: Agreement plot and a note
Depends on: A3, B1
────────────────────────────────────────
ID: B8
Task: Robustness setup
What to do: Define noise types (baseline wander, static noise,
  burst noise, lead dropout) and levels. Apply them to the test
  set only, with fixed random seeds, and plot examples
Output: Noisy test sets and a noise protocol
Depends on: B6
────────────────────────────────────────
ID: B9
Task: Write-up
What to do: Chapters on signal EDA, quality analysis,
  preprocessing and the robustness setup
Output: Report sections
Depends on: All B tasks