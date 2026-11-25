# ECG Exploratory Data Analysis Findings

This report explains the PTB-XL 1.0.3 findings on metadata, 500 Hz signals, ECG codes, population characteristics, and waveform checks. LUDB 1.0.1 serves as a separate reference for comparing algorithms with expert annotations. The report covers results accepted before the repository restructure. Algorithmic measurements do not establish clinical diagnoses.

An **ECG record** represents one recording. A **patient** may have several records. A **lead** represents one view of the heart's electrical activity. Use these distinctions to interpret the tables and figures.

## Table of contents

[Research direction](#huong-nghien-cuu) · [1. Data](#eda-1) · [2. Metadata](#eda-2) · [3. Column definitions](#eda-3) · [4. Integrity](#eda-4) · [5. Patients and splits](#eda-5) · [6. Labels](#eda-6) · [7. Train](#eda-7) · [8. Validation and test](#eda-8) · [9. Full dataset](#eda-9) · [10. One waveform](#eda-10) · [11. Multiple waveforms](#eda-11) · [12. Quality and LUDB](#eda-12) · [Summary](#eda-summary) · [Appendix](#phu-luc)

<a id="huong-nghien-cuu"></a>
## Research direction and scope

The research explores ECG classification and Explainable AI (XAI) to see what influences predictions. The initial plan uses MIMIC-IV-ECG as the primary source, PTB-XL at 500 Hz for exploration and method development, and LUDB separately to validate beat detection and wave delineation.

This report covers PTB-XL exploration and LUDB algorithm validation. MIMIC-IV-ECG EDA is pending. The final prediction labels, the potential use of metadata or beat-level features, and the training and evaluation roles of the two datasets remain open. The five classes below describe PTB-XL's structure. The team has yet to select the final task.

<a id="eda-1"></a>
## 1. Available ECG data

The analysis uses PTB-XL version 1.0.3. An ECG records changes in electrical potential associated with the heart's electrical activity over time. The dataset contains a metadata table, a code catalog, and signal files, each with a different purpose. [PTB-XL source](https://physionet.org/content/ptb-xl/1.0.3/)

| Component | Role |
| --- | --- |
| `ptbxl_database.csv` | One row describes an ECG recording, patient information, a report, codes, a fold, and paths. |
| `scp_statements.csv` | Looks up definitions and groups for codes in `scp_codes`. |
| `RECORDS` | Lists signal record base names. |
| `records100`, `records500` | Two versions of the same ECGs at 100 and 500 samples per second, respectively. |
| `.hea`, `.dat` | The header describes storage and calibration. The data file contains signal samples in WFDB format. |

The 100 Hz and 500 Hz versions represent the same recording and patient. PTB-XL is the main dataset here, and LUDB is used separately for algorithm validation later. The report contains no MIMIC-IV-ECG analysis.

<a id="eda-2"></a>
## 2. What a metadata row represents

The main table has **21,799 rows and 28 columns**. Each row represents one ECG recording. A patient can have multiple rows. `ecg_id` identifies a recording, and `patient_id` links recordings from the same person. Numeric storage does not change the role of an ID. For example, `ecg_id=1` links to `patient_id=15709`, and its path columns point to both signal versions.

The pandas dtype describes storage in memory. It does not define meaning. For example, `15709.0` is still an ID and `sex=0` is a valid code. Parse `scp_codes` as a string containing a dictionary. `report` holds interpretive text separately from the waveform. [Metadata documentation](https://physionet.org/content/ptb-xl/1.0.3/)

<a id="eda-3"></a>
## 3. How to read the 28 metadata columns

An ECG shows electrical activity. It does not directly measure contraction force. The P wave relates to atrial depolarization, QRS to ventricular depolarization, and T to ventricular repolarization. An electrode is a sensor in contact with the body. A lead is a view of the electrical signal and can involve more than one electrode. [MedlinePlus](https://medlineplus.gov/lab-tests/electrocardiogram/), [MSD Manual](https://www.msdmanuals.com/professional/cardiovascular-disorders/cardiovascular-tests-and-procedures/electrocardiography)

| Column | Meaning and interpretation |
| --- | --- |
| `ecg_id` | ECG ID, distinct from a measurement or pandas row position. |
| `patient_id` | Patient ID, repeated for patients with multiple recordings. |
| `age` | Age in years. The current release uses 300 as a privacy convention. |
| `sex` | PTB-XL codes 0 for male and 1 for female. |
| `height` | Recorded height in cm. A missing value does not mean 0 cm. |
| `weight` | Recorded weight in kg. A missing value does not mean 0 kg. |
| `nurse` | Pseudonymized collector ID. It carries no personnel rating. |
| `site` | Acquisition source code. Differences between codes do not establish causes. |
| `device` | Device description. Preserve original spacing and spelling. |
| `recording_date` | Date and time shifted for privacy. Displayed years across patients cannot establish acquisition trends. |
| `report` | Interpretive report, distinct from the waveform and from a fully confirmed diagnosis. |
| `scp_codes` | String of code and likelihood pairs. A 0 does not automatically indicate a negative label. |
| `heart_axis` | Cardiac electrical axis code, distinct from anatomical position or a directly measured angle. |
| `infarction_stadium1` | Infarction stage extracted from the report under dataset conventions. It does not establish the event's exact timing. |
| `infarction_stadium2` | Additional stage field. It can belong to the same visit. |
| `validated_by` | Pseudonymized reviewer ID. |
| `second_opinion` | Additional opinion flag. `False` is a valid value. |
| `initial_autogenerated_report` | Flag indicating whether the source marks the initial report as automatically generated. |
| `validated_by_human` | Human review flag derived from process metadata. It cannot guarantee every finding is correct. |
| `baseline_drift` | Notes on baseline wander, a slow change in the signal baseline. |
| `static_noise` | Static noise notes. They do not establish mains interference. |
| `burst_noise` | Intermittent noise notes, with no standardized duration measurement in the field. |
| `electrodes_problems` | Electrode issue notes. The impact on individual leads is unspecified. |
| `extra_beats` | Additional beat or premature beat notes. The field is not a simple integer count. |
| `pacemaker` | Pacemaker notes. Preserve uncertainty expressed with question marks. |
| `strat_fold` | Dataset fold from 1 to 10. |
| `filename_lr` | Relative path to the 100 Hz record base name. |
| `filename_hr` | Relative path to the 500 Hz record base name. |

Missing means no information was recorded under the current parsing rules. Noise, premature beats, or pacemaker activity may still be present. The string `unknown`, `nan` inside a text field, whitespace, and a missing entry are distinct. For ages over 89, the authors use a value around 300 for privacy. The true age cannot be recovered from that value. [Complete data dictionary](D:/DA-Project/outputs/refactor/baseline/files/docs/data_dictionary.md)

### Electrical axis, infarction stage, and review status

The **cardiac electrical axis** describes the overall direction of electrical activity. It does not locate the heart anatomically. PTB-XL supplies categorical codes rather than measured angles. The table covers **21,799 ECGs** and counts metadata rows.

| Code | Source meaning | ECGs in this release |
| --- | --- | ---: |
| `MID` | Normal axis group | 7,687 |
| `LAD` | Left axis deviation group | 3,764 |
| `ALAD` | Marked or extreme left axis deviation | 1,382 |
| `RAD` | Right axis deviation group | 221 |
| `ARAD` | Marked or extreme right axis deviation | 122 |
| `AXL` | Horizontal axis | 101 |
| `AXR` | Vertical axis | 51 |
| `SAG` | Sagittal pattern, described by the authors as S1–S2–S3 | 3 |
| `UNK` | Unknown under the coding scheme. Defined but absent from this column in the release. | 0 |
| Missing | No readable value | 8,468 |

`UNK` and a missing entry are distinct. Keep codes categorical and avoid diagnosing from the axis label alone. [PTB-XL axis and stage conventions](https://pmc.ncbi.nlm.nih.gov/articles/PMC7248071/)

**Infarction stage** information comes from reports. The table combines definitions with observed counts for each field. The two fields describe the same ECG and do not establish separate visits.

| Value | Source meaning | `stadium1` ECGs | `stadium2` ECGs |
| --- | --- | ---: | ---: |
| `Stadium I` | Early or acute | 166 | 19 |
| `Stadium I-II` | Transitional acute–subacute | 5 | 0 |
| `Stadium II` | Recent or subacute | 88 | 19 |
| `Stadium II-III` | Transitional subacute–chronic | 943 | 0 |
| `Stadium III` | Old or chronic | 980 | 65 |
| `unknown` | Recorded as unknown or uncertain | 3,430 | 0 |
| Missing | No readable value | 16,187 | 21,696 |

Each column has a denominator of 21,799 ECGs. For example, 51 ECGs have `Stadium III` in both fields on the same row. Stage does not establish exact onset date, severity, or STEMI/NSTEMI classification. `unknown` and missing leave infarction status unresolved.

**Review fields** describe the workflow and provide no accuracy rating. `validated_by` is a pseudonymized ID associated with initial annotation. `second_opinion=True` indicates an additional opinion. `initial_autogenerated_report=True` marks the initial report as machine-generated. A machine-generated report can still receive human review.

Under the verified convention, `validated_by_human=True` when **`validated_by` is present, the initial report lacks the automatic generation flag, or `second_opinion` is set**. The audit found **0/21,799 discrepancies**. True cannot guarantee every finding is correct, and False cannot rule out clinician review.

| `second_opinion` | Machine-generated initial report | Human review flag | ECGs |
| --- | --- | --- | ---: |
| False | False | True | 14,538 |
| False | True | False | 5,743 |
| False | True | True | 963 |
| True | False | True | 448 |
| True | True | True | 107 |

ECG **144** has `pacemaker='ja, pacemaker'`, and ECG **1625** has `'PACE????, nan'`. Keep the uncertainty conveyed by the question marks. The word `nan` inside the string does not make the field missing. These entries preserve what was recorded and do not establish implant status or waveform quality.

<a id="eda-4"></a>
## 4. Consistency between metadata and files

The audit compared metadata, `RECORDS`, and files on disk in both directions. Each sampling-rate version has **21,799 `.hea` files and 21,799 `.dat` files**. Together they have **43,598 base names** and **87,196 files**. The metadata and file list match within the audit scope. The audit found no missing or repeated ECG IDs, fully duplicate metadata rows, or missing or empty required file pairs.

The checksum of `RECORDS` differs from the reference. The catalog was edited to add a line break where two lists meet. Its contents now match the metadata and actual files. A byte-level comparison with the version before the edit is pending. A catalog checksum difference does not establish signal corruption. Existing, nonempty files can still have decoding or quality issues. Later sections examine waveform contents. [Integrity audit](D:/DA-Project/outputs/refactor/baseline/files/docs/metadata_integrity.md)

<a id="eda-5"></a>
## 5. ECGs per patient and split

Of **18,869 patients**, **16,758 have exactly one ECG** and **2,111 have multiple ECGs**. Patients with multiple ECGs contribute 5,041 records. The maximum is 10 records per patient. ECG-level statistics give more weight to patients who contribute more records. Repeated `patient_id` values reflect multiple recordings and do not by themselves indicate duplicates.

| Split | Fold | ECGs | Patients |
| --- | --- | ---: | ---: |
| Train | 1–8 | 17,418 | 15,023 |
| Validation | 9 | 2,183 | 1,942 |
| Test | 10 | 2,198 | 1,904 |

No patient or ECG ID appears across splits, and there are no missing IDs or folds outside 1–10. This validates split assignment by ID. Matching waveforms across different patients remain possible. [Split details](D:/DA-Project/outputs/refactor/baseline/files/docs/patients_and_splits.md)

<a id="eda-6"></a>
## 6. ECG codes and recorded labels in train

`report` contains the interpretation. `scp_codes` stores code and likelihood pairs. `scp_statements.csv` provides descriptions and groups. One ECG can have several codes. Recorded codes are annotations. Training targets require rules that remain undecided here.

There are **71 distinct codes**. Of these, 44 have diagnostic, 19 form, and 12 rhythm designations. `NDT`, `NST_`, `DIG`, and `LNGQT` have both diagnostic and form designations, so 44 + 19 + 12 does not yield 75 unique codes. Diagnostic codes occupy **23 subclasses and 5 classes**. Other codes need not occupy these levels. Diagnostic codes describe findings under dataset conventions. Form codes describe morphology, intervals, or amplitude. Rhythm codes describe rhythm. [PTB-XL conventions](https://physionet.org/content/ptb-xl/1.0.3/)

Likelihood reflects information extracted from report phrasing under source conventions. It is distinct from a calibrated model probability. A present code with likelihood `0` supplies no likelihood estimate. An absent code or a 0 likelihood cannot establish a negative diagnosis. Preserve uncommon values such as 10, 14, 30, and 34 until further evidence supports specific interpretations.

| Class | Description | Train ECGs with a code in the class | Train patients with at least one ECG in the class |
| --- | --- | ---: | ---: |
| NORM | Report describes a normal ECG | 7,596 | 7,109 |
| MI | Infarction or injury codes under the taxonomy | 4,379 | 3,708 |
| STTC | ST and T changes | 4,186 | 3,629 |
| CD | Cardiac conduction disturbances | 3,907 | 3,407 |
| HYP | Chamber hypertrophy, overload, or enlargement under the dataset grouping | 2,119 | 1,893 |

The denominators are 17,418 ECGs and 15,023 train patients. Adding overlapping groups overcounts ECGs. In train, 8,989 ECGs have exactly two codes, 4,005 have three, 554 have one, and six have nine. If two codes map to MI in one ECG, count that ECG once for MI. `SR` denotes sinus rhythm and differs from `NORM`. HYP does not indicate hypertension. AMI denotes **anterior myocardial infarction** and leaves acuity unspecified. [Code dictionary and medical sources](D:/DA-Project/outputs/refactor/baseline/files/docs/label_dictionary.md)

See the [lookup appendix](#phu-luc-71-ma) for the names, groups, and train counts of all 71 codes.

### Subclasses, co-occurrence, and likelihood in train

Map diagnostic codes first to subclasses and then to classes. The table uses **17,418 ECGs from 15,023 train patients** and counts each ECG once per subclass even when several codes map to it. `ecg_pct` uses 17,418 ECGs as its denominator and does not measure population prevalence.

| diagnostic_class | diagnostic_subclass | n_ecg | n_patients | ecg_pct |
| --- | --- | --- | --- | --- |
| CD | CLBBB | 428 | 341 | 2.457 |
| CD | CRBBB | 432 | 370 | 2.48 |
| CD | ILBBB | 62 | 59 | 0.356 |
| CD | IRBBB | 894 | 834 | 5.133 |
| CD | IVCD | 630 | 595 | 3.617 |
| CD | LAFB/LPFB | 1,437 | 1,288 | 8.25 |
| CD | WPW | 64 | 47 | 0.367 |
| CD | _AVB | 658 | 568 | 3.778 |
| HYP | LAO/LAE | 341 | 326 | 1.958 |
| HYP | LVH | 1,708 | 1,511 | 9.806 |
| HYP | RAO/RAE | 79 | 71 | 0.454 |
| HYP | RVH | 102 | 96 | 0.586 |
| HYP | SEHYP | 24 | 24 | 0.138 |
| MI | AMI | 2,466 | 2,118 | 14.158 |
| MI | IMI | 2,618 | 2,214 | 15.03 |
| MI | LMI | 161 | 147 | 0.924 |
| MI | PMI | 13 | 13 | 0.075 |
| NORM | NORM | 7,596 | 7,109 | 43.61 |
| STTC | ISCA | 756 | 691 | 4.34 |
| STTC | ISCI | 318 | 276 | 1.826 |
| STTC | ISC_ | 1,019 | 880 | 5.85 |
| STTC | NST_ | 615 | 580 | 3.531 |
| STTC | STTC | 1,792 | 1,675 | 10.288 |

Subclasses can overlap, so adding rows overcounts ECGs. `AMI` is the anatomical group **anterior myocardial infarction** and does not establish acuity. `PMI` occurs in 13 train ECGs, far fewer than the 2,618 with `IMI`. Consider ECG and patient counts when defining a future task.

The table counts **ECGs with both classes** in train. The diagonal gives the ECG count for each class. For example, 1,434 have CD and MI, and 332 have NORM and CD. Pairs can overlap. Co-occurrence does not establish causation.

| class | CD | HYP | MI | NORM | STTC |
| --- | --- | --- | --- | --- | --- |
| CD | 3,907 | 625 | 1,434 | 332 | 857 |
| HYP | 625 | 2,119 | 650 | 2 | 1,222 |
| MI | 1,434 | 650 | 4,379 | 1 | 1,055 |
| NORM | 332 | 2 | 1 | 7,596 | 24 |
| STTC | 857 | 1,222 | 1,055 | 24 | 4,186 |

ECG **3677** has the original entry `{'NORM': 34.0, 'IVCD': 100.0, 'LVOLT': 0.0, 'SR': 0.0}`. LVOLT and SR are **present** despite likelihood 0 and should not become negative labels. Values 10, 14, 30, and 34 occur in train, for example in ECGs **13569, 16120, 19056, and 3677**, respectively. The source does not fully explain why those cases received those values. Preserve them without rounding or inferring meaning. Likelihood is distinct from a calibrated model probability.

`DIG` describes the digitalis effect and does not establish toxicity. `LNGQT` describes a coded long QT and does not establish a congenital syndrome. `QWAVE` alone cannot establish infarction. `SR` denotes sinus rhythm, while `NORM` means the ECG was described as normal. [Code dictionary and medical sources](../DA-Project/outputs/refactor/baseline/files/docs/label_dictionary.md)

<a id="eda-7"></a>
## 7. Train demographics

This section describes all **17,418 ECGs from 15,023 patients in folds 1–8**. It includes records regardless of labels, signal quality, or measurement availability. [Train demographics analysis](D:/DA-Project/outputs/refactor/baseline/files/docs/demographics.md)

Each ECG contributes one observation. A patient can contribute several, and **1,694 train patients have multiple ECGs**. Age and weight can change between recordings. Selecting the first ECG or averaging per patient would introduce an assumption outside this analysis.

### 7.1. Recorded age

The analysis summarizes ages **0–89** numerically and separates **300** under the PTB-XL privacy convention. A value of 300 does not indicate 300 years or support a replacement with a specific biological age. Different recordings from the same person can show an ordinary age and 300. [PTB-XL convention](https://physionet.org/content/ptb-xl/1.0.3/)

| Recorded age status in train | ECGs | Patients with at least one ECG in the category |
| --- | ---: | ---: |
| 0–89 | 17,201 | 14,832 |
| 300 | 217 | 195 |
| Missing or needs verification | 0 | 0 |

Adding the first two patient counts overcounts people because **4** appear in both. Among **17,201 ECGs** with ordinary ages, the median is **61 years**, the mean is **59.35**, the 25%–75% quartile range is **50–72 years**, and the observed range is **2–89 years**. The median is the middle ordered value. Quartiles divide ordered values into four parts. These statistics do not reveal the actual ages of patients coded 300.

| Age group | ECGs | Share of 17,418 ECGs |
| --- | ---: | ---: |
| Under 18 | 111 | 0.64% |
| 18–39 | 2,168 | 12.45% |
| 40–59 | 5,593 | 32.11% |
| 60–79 | 7,476 | 42.92% |
| 80–89 | 1,853 | 10.64% |
| De-identified age 300 | 217 | 1.25% |

![Train histogram of ordinary recorded ages (from 07_demographics)](figures/train_age_histogram.png)

The histogram groups ages into intervals and counts ECGs in each. A taller bar represents more ECGs. The histogram excludes age 300. Including it would distort the mean. Ages 60–79 account for the most ECGs in these bins. The distribution cannot establish the age structure of the general population.

### 7.2. Sex by ECG and patient

The source documents `sex=0` as male and `sex=1` as female. Code 0 is a valid value. For patient-level counts, group each patient's records. Use the observed code if only one is valid. Set patients with both codes aside for review without choosing the majority code.

| Unit | Male | Female | Total |
| --- | ---: | ---: | ---: |
| ECGs | 9,089 (52.18%) | 8,329 (47.82%) | 17,418 |
| Patients | 7,668 (51.04%) | 7,355 (48.96%) | 15,023 |

![Train sex distribution by ECG and patient (from 07_demographics)](figures/train_sex_by_ecg_and_patient.png)

The two plots use different denominators. The male share is higher by ECG than by patient because record counts vary by person. The table does not explain the underlying reason. No train patient had both valid codes in this audit.

### 7.3. Height, weight, and extreme values

Height is in cm and weight in kg. These statistics use positive finite recorded values, which can still include errors. Q1–Q3 spans the 25th to the 75th percentile.

| Field | ECGs with positive finite values | Median | Q1–Q3 | Minimum–maximum | ECGs with missing values |
| --- | ---: | ---: | ---: | ---: | ---: |
| Height | 5,558 | 166 cm | 160–174 cm | 6–209 cm | 11,860 (68.09%) |
| Weight | 7,237 | 70 kg | 60–80 kg | 5–210 kg | 10,181 (58.45%) |

![Train height and weight distributions and box plots (from 07_demographics)](figures/train_height_weight_distributions.png)

Histograms count ECGs per measurement interval. In a box plot, the center line marks the median and box edges mark Q1 and Q3. Points outside the whiskers under the 1.5 times interquartile range rule **IQR = Q3 − Q1** are statistically unusual and can still be valid. Two train ECGs, 9317 and 9384, record heights of **6 cm**. Review the source and context. The table cannot justify changing them to 160 cm or excluding the records automatically. Interpret pediatric height and weight in the context of age.

### 7.4. Missing measurements and joint availability

| Height and weight availability | Train ECGs | Share of 17,418 ECGs |
| --- | ---: | ---: |
| Both recorded | 5,378 | 30.88% |
| Height recorded, weight missing | 180 | 1.03% |
| Height missing, weight recorded | 1,859 | 10.67% |
| Both missing | 10,001 | 57.42% |

![Train measurement missingness by age and sex (from 07_demographics)](figures/train_measurement_missingness_by_age_and_sex.png)

Read each age-by-sex missingness cell with its ECG count. For males aged 18–39, **866/1,086 ECGs** (79.74%) lack height. For females in the same age range, **860/1,082** (79.48%) lack it. Group differences describe how the data were recorded. They do not explain why a field is missing. A group with no ECGs has an undefined rate, distinct from 0% missing among a group with ECGs.

![Train height versus weight (from 07_demographics)](figures/train_height_weight_scatter.png)

The scatter plot puts height on one axis and weight on the other. Each point is one of **5,378 ECGs from 5,108 patients** with both positive finite measurements. A patient can contribute several points. The figure describes the subset with both measurements and cannot establish causation or representativeness of the full train set.

### Additional train figures

![Train age recording status](figures/train_age_status.png)

Of 17,418 train ECGs, 17,201 have ordinary ages and 217 show age 300. The analysis counts age 300 separately.

![Train height and weight missingness by ECG and patient](figures/train_height_weight_missingness.png)

Height is missing in 11,860/17,418 ECGs and weight in 10,181/17,418. The fields are missing in every ECG for 9,743/15,023 and 8,214/15,023 patients, respectively.

<a id="eda-8"></a>
## 8. Validation and test demographics

Validation uses **fold 9** and test uses **fold 10**. Each split uses the train definitions independently. An ECG with missing weight can still contribute to age statistics. [Validation analysis](D:/DA-Project/outputs/refactor/baseline/files/docs/demographics_validation.md), [test analysis](D:/DA-Project/outputs/refactor/baseline/files/docs/demographics_test.md)

### 8.1. Validation

Validation has **2,183 ECGs from 1,942 patients**, including **189** with multiple ECGs. Age 300 occurs in **42 ECGs from 35 patients**. Among **2,141 ECGs with ordinary ages**, the median is **62**, Q1–Q3 is **49–73**, and the range is **3–89 years**. Ages 60–79 account for **932/2,183 ECGs**, or 42.69%.

By ECG, **1,133/2,183 (51.90%)** are male and **1,050/2,183 (48.10%)** female. By patient, **1,003/1,942 (51.65%)** are male and **939/1,942 (48.35%)** female. No patient had more than one valid sex code.

| Validation measurement | Positive finite values | Median | Q1–Q3 | Minimum–maximum | Missing among 2,183 ECGs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Height | 717 | 167 cm | 160–174 | 80–190 cm | 1,466 (67.16%) |
| Weight | 1,109 | 71 kg | 62–80 | 5–180 kg | 1,074 (49.20%) |

![Validation height and weight distributions (from 08_validation_test_demographics)](figures/validation_height_weight_distributions.png)

In validation, **692 ECGs** have both measurements. **25** have height but lack weight, **417** lack height but have weight, and **1,049** lack both. The analysis retains a weight of 5 kg. Check age, source, and context before treating a small value as an error.

![Validation measurement missingness by age and sex (from 08_validation_test_demographics)](figures/validation_measurement_missingness_by_age_and_sex.png)

Validation includes only **5 ECGs** from females under 18, with height missing in 2. Report the 40% rate with its denominator of 5. The group cannot provide a stable estimate for all girls.

### Additional validation figures

![Validation age recording status](figures/validation_age_status.png)

There are 2,141/2,183 ECGs with ordinary ages. The other 42 show 300 and are excluded from exact age statistics.

![Validation age histogram](figures/validation_age_histogram.png)

The histogram uses 2,141 ECGs with ordinary ages. The median is 62 years, and 932 ECGs are in the 60–79 group.

![Validation sex distribution by ECG and patient](figures/validation_sex_by_ecg_and_patient.png)

Male codes account for 1,133/2,183 ECGs and 1,003/1,942 patients. The charts use different denominators.

![Validation height and weight missingness](figures/validation_height_weight_missingness.png)

Height is missing in 1,466/2,183 ECGs and weight in 1,074/2,183. The patient table examines all ECGs per person.

![Validation height versus weight](figures/validation_height_weight_scatter.png)

The plot uses 692 ECGs from 662 patients with both positive finite measurements. Each point is an ECG, and a person can contribute several.

### 8.2. Test

Test has **2,198 ECGs from 1,904 patients**, including **228** with multiple ECGs. Age 300 occurs in **34 ECGs from 32 patients**. Among **2,164 ECGs with ordinary ages**, the median is **63**, Q1–Q3 is **50–74**, and the range is **4–89 years**. Ages 60–79 account for **933/2,198 ECGs**, or 42.45%.

By ECG, **1,132/2,198 (51.50%)** are male and **1,066/2,198 (48.50%)** female. By patient, **969/1,904 (50.89%)** are male and **935/1,904 (49.11%)** female. No patient had more than one valid sex code.

| Test measurement | Positive finite values | Median | Q1–Q3 | Minimum–maximum | Missing among 2,198 ECGs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Height | 699 | 165 cm | 160–174 | 6–197 cm | 1,499 (68.20%) |
| Weight | 1,075 | 71 kg | 61–81 | 15–250 kg | 1,123 (51.09%) |

![Test height and weight distributions (from 08_validation_test_demographics)](figures/test_height_weight_distributions.png)

The plot retains the observed range, including 6 cm and 250 kg. Review these values before correcting or excluding records. Test has **678 ECGs** with both positive finite measurements. An ECG missing one measurement still contributes to appropriate analyses of the other. Missingness and median values describe recorded data and cannot establish causes or model generalization.

### Additional test figures

![Test age recording status](figures/test_age_status.png)

There are 2,164/2,198 ECGs with ordinary ages. The 34 ECGs coded 300 are counted separately.

![Test age histogram](figures/test_age_histogram.png)

The histogram uses 2,164 ECGs with ordinary ages. The median is 63 years, and 933 ECGs belong to the 60–79 group.

![Test sex distribution by ECG and patient](figures/test_sex_by_ecg_and_patient.png)

Male codes account for 1,132/2,198 ECGs and 969/1,904 patients. The rates have different denominators.

![Test height and weight missingness](figures/test_height_weight_missingness.png)

Height is missing in 1,499/2,198 ECGs and weight in 1,123/2,198. Patient status aggregates each patient's ECGs.

![Test measurement missingness heatmap by age and sex](figures/test_measurement_missingness_by_age_and_sex.png)

Each cell gives the height or weight missingness rate in an age and sex group and shows its ECG count. Read small groups cautiously.

![Test height versus weight](figures/test_height_weight_scatter.png)

The plot contains 678 ECGs from 641 patients with both positive finite measurements and retains extreme values.

### Missingness by patient and combinations of measurements

At the patient level, “available” means the field is recorded in every ECG in scope. “Missing from all” means every ECG lacks it. “Partially missing” means some ECGs have it and some do not. The audit found **0 patients with partial missingness** for height or weight in all three splits. This describes the release and does not explain the missingness.

| Scope | Patients | Height available / missing from all | Weight available / missing from all |
| --- | ---: | ---: | ---: |
| Train | 15,023 | 5,280 / 9,743 | 6,809 / 8,214 |
| Validation | 1,942 | 685 / 1,257 | 1,039 / 903 |
| Test | 1,904 | 662 / 1,242 | 982 / 922 |
| Full dataset | 18,869 | 6,627 / 12,242 | 8,830 / 10,039 |

The following table counts **ECGs** using `isna()` on the source fields. “Available” means a field is recorded. Its value may still be implausible. The combinations sum to the ECG total for each scope.

| Scope | Both available | Height available, weight missing | Height missing, weight available | Both missing | Total ECGs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5,378 | 180 | 1,859 | 10,001 | 17,418 |
| Validation | 692 | 25 | 417 | 1,049 | 2,183 |
| Test | 678 | 21 | 397 | 1,102 | 2,198 |
| Full dataset | 6,748 | 226 | 2,673 | 12,152 | 21,799 |

An ECG missing weight still contributes to age statistics and to the height-only column if it has height. ECG-level and patient-level rates measure different quantities. [Full tables](../DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md)

<a id="eda-9"></a>
## 9. PTB-XL metadata overview

This section computes statistics directly from **21,799 ECGs from 18,869 patients**, without averaging the split-level rates. [Full metadata report](D:/DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md)

### 9.1. Overall data completeness and demographics

Age 300 appears in **293 ECGs from 262 people**. The median ordinary age among **21,506 ECGs** is **61**. The audit found no missing age or sex under its parsing rules. Height is missing in **14,825/21,799 ECGs (68.01%)** and weight in **12,378/21,799 (56.78%)**. **6,748 ECGs** have both positive finite measurements. **12,152** lack both, **226** have height only, and **2,673** have weight only.

![Full dataset missingness across metadata columns (from 09_metadata_overview)](figures/all_metadata_missingness.png)

The plot covers 28 columns. Longer bars indicate a larger share of ECGs where pandas treats the source value as missing. Interpretation depends on the field. Missing weight differs from a missing premature beat note. A blank note does not rule out premature beats. A source string containing `nan`, whitespace, or question marks may still be recorded as a value.

![Full dataset distribution of recorded age (from 09_metadata_overview)](figures/all_age_histogram.png)

The figure uses ECGs from the full table. The median of 61 excludes age 300 and need not represent one age per person. Height and weight have substantial missingness. Read the distributions with their coverage. The available evidence cannot establish that measured patients represent the entire dataset.

### 9.2. Acquisition sources, equipment, and review

The release has **51 site codes** and **11 device strings**. Site `0.0` contributes **8,940/21,799 ECGs (41.01%)**, and device string `CS100    3` occurs in **6,140/21,799 (28.17%)**. Whitespace is part of the original string. Similar strings may identify different devices.

![ECG counts by acquisition site (from 09_metadata_overview)](figures/all_ecg_counts_by_site.png)

The figure shows ECG counts by source group. Larger groups contribute more to the overall statistics. Group size does not establish acquisition quality. A patient may have ECGs from multiple sites or devices, so adding patient counts across groups can overcount distinct people.

There are **16,056/21,799 ECGs** with `validated_by_human=True`. This describes the documentation and review workflow and cannot establish the correctness of every finding. `second_opinion`, `initial_autogenerated_report`, and `validated_by` describe different aspects of that workflow and do not form a composite reliability score.

Dates were shifted per patient for privacy. There are **2,930 consecutive ECG pairs within patients**, including **1 pair** with a 0-day difference. There are **1,316 report strings** that repeat verbatim. A shared date or report wording does not establish waveform equivalence. Displayed years across patients do not establish actual acquisition trends.

### 9.3. Signal notes and report text

`baseline_drift`, `static_noise`, `burst_noise`, and `electrodes_problems` concern acquisition. `extra_beats` concerns additional beats, and `pacemaker` concerns pacemakers. These six fields do not represent six types of noise. Preserve the uncertainty conveyed by question marks. Blank means no content was recorded under these parsing rules and cannot rule out the phenomenon.

In NORM, **769/9,514 ECGs (8.08%)** have content in `baseline_drift`, and **1,278/9,514 (13.43%)** have content in `static_noise`. These counts concern recorded values and do not establish verified waveform noise rates. Patient mix, devices, and annotation practices can affect comparisons.

### 9.4. Recorded labels across the dataset

All **21,799 ECGs** passed the structural check for reading codes. There are **28,992 present ECG–code pairs with likelihood 0**. Grouping codes into classes describes their occurrence in reports. Training targets and confirmed diagnoses require separate definitions.

| Recorded class | ECGs | Patients | Ordinary age median and ECG count | ECGs missing height | ECGs missing weight |
| --- | ---: | ---: | --- | ---: | ---: |
| NORM | 9,514 | 8,896 | 54 years, 9,483 ECGs | 65.80% | 44.67% |
| MI | 5,469 | 4,670 | 67 years, 5,348 ECGs | 74.24% | 71.80% |
| STTC | 5,235 | 4,577 | 67 years, 5,099 ECGs | 63.90% | 61.81% |
| CD | 4,898 | 4,295 | 67 years, 4,756 ECGs | 68.01% | 62.88% |
| HYP | 2,649 | 2,384 | 67 years, 2,593 ECGs | 60.89% | 59.46% |

![Acquisition site shares within each class](figures/all_site_share_by_class.png)

The plot shows ECG shares by site **within each class**. For example, site 0.0 represents 43.7% of MI. The plot displays selected sites only. The source table includes the full list. The plot does not show total ECG counts by class.

Each missingness rate uses the ECG count for its own class. Classes overlap, so adding the five rows overcounts ECGs or people. The lower NORM age median describes ECGs with ordinary recorded ages and cannot establish causes or individual risk.

In MI, **3,407/5,469 ECGs (62.30%)** have male codes, compared with **2,866/4,670 patients (61.37%)**. Patients contribute different numbers of records. NORM has **445 ECGs** that also belong to another class. In particular, **415/9,514 NORM ECGs** also have a CD code. This describes annotations and provides no automatic reason to delete a code or treat classes as mutually exclusive.

The site-by-class table answers two questions. Of **5,469 MI ECGs**, **2,390** are from site `0.0`, or **43.70% of the MI group**. To find **the share of site 0.0 annotated MI**, use **8,940 site ECGs** as the denominator, giving **2,390/8,940 = 26.73%**. These rates share a numerator but answer different questions. Overlapping classes need not add to 100%.

The metadata analysis contains details by code, subclass, class, source, and field. Read large rates for small groups with their counts. These statistics describe data and notes and do not establish causes or model performance. [Metadata analysis appendix](D:/DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md)

### Additional figures for the full dataset

![Full dataset sex distribution by ECG and patient](figures/all_sex_by_ecg_and_patient.png)

Male codes account for 11,354/21,799 ECGs and 9,640/18,869 patients. The denominators are distinct.

![Full dataset height and weight distributions](figures/all_height_weight_distributions.png)

The figure describes 6,974 ECGs with height and 9,421 with weight. The distributions retain extreme measurements.

![Full dataset height and weight missingness](figures/all_height_weight_missingness.png)

Height is missing in 14,825/21,799 ECGs and weight in 12,378/21,799. Patient-level statistics use 18,869 people.

![Full dataset measurement missingness by age and sex](figures/all_measurement_missingness_by_age_and_sex.png)

Measurements are grouped by age and sex. Check the ECG count in each cell to identify small groups.

![Full dataset height versus weight](figures/all_height_weight_scatter.png)

The plot uses 6,748 ECGs from 6,411 patients with both positive finite measurements. Availability of both does not produce a representative random sample.

### Timing, reports, and note combinations

After sorting valid timestamps, there are **2,930 gaps** between consecutive recordings within patients with multiple ECGs. The median is **10.93 days**, the first-to-third quartile range is about **3.04–85.71 days**, the minimum is 0, and the maximum is about 1,707.12 days. A pair at the same time can have different waveforms. Dates were shifted per patient. Use gaps **within the same patient** under the source convention. Do not infer acquisition trends from displayed years across patients.

Among 21,799 ECGs, there are **9,887 distinct `report` strings**. **1,316** appear more than once and **13,228 ECGs** have repeating reports. The text count includes 2 empty reports. Common wording can describe many waveforms. Shared wording does not establish that two signals or patients match.

The six note columns serve different purposes. The first four concern acquisition, `extra_beats` concerns additional beats, and `pacemaker` concerns pacemakers. **303 ECGs** contain both `baseline_drift` and `static_noise` notes, and **50 ECGs** contain both `extra_beats` and `pacemaker` notes. These are counts of **fields with recorded content**, without noise grading or diagnosis confirmation. An ECG can appear in multiple combinations. [Timing, reports, and notes](../DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md)

<a id="eda-10"></a>
## 10. From metadata to one ECG waveform

To see how the data produce a plotted signal, follow **ECG 1**, from patient 15709 in train fold 3. The analysis chose the lowest ECG ID in train, independent of morphology or normality.

### 10.1. From a metadata row to files

Here `filename_hr` is `records500/00000/00001_hr`. This is a relative path without an extension. Resolve it under the PTB-XL root to find two files with the same base name:

- `00001_hr.hea` is the **header** with metadata and instructions for reading the record.
- `00001_hr.dat` contains the digital samples in WFDB format.

The metadata also contains `report` and `scp_codes`. For ECG 1, the original codes are `{'NORM': 100.0, 'LVOLT': 0.0, 'SR': 0.0}`. These are recorded annotations. A value of `0.0` does not make the code a negative label. Reading the waveform cannot independently confirm the codes. [ECG 1 readout](../DA-Project/outputs/refactor/baseline/files/docs/single_waveform.md)

### 10.2. What the header describes

The first header line is `00001_hr 12 500 5000`. It gives the record name, **12 leads**, a sampling rate of **500 Hz**, and **5,000 samples per lead**. Subsequent lines give each lead's name, data file, storage format, units, and calibration. The 12 leads share `00001_hr.dat`, so the record does not require 12 separate `.dat` files.

A **lead** is a view of electrical activity and differs from an electrode. The header lists I, II, III, AVR, AVL, AVF, and V1 through V6. AVR, AVL, and AVF retain the source spelling. Medical literature also uses aVR, aVL, and aVF. [WFDB header format](https://physionet.org/physiotools/wag/header-5.htm)

Each lead has 5,000 samples at 500 samples per second. Duration is `5,000 / 500 = 10 seconds`. The 500 Hz rate describes how densely the data are sampled and does not measure heartbeats per second.

### 10.3. The signal array's two dimensions

WFDB returns an array of physical amplitudes with shape `(5000, 12)`. **Rows are sample times, and columns are leads.** It contains 5,000 × 12 = 60,000 values across 5,000 sample times per lead.

| Indexing | Result | Meaning |
| --- | --- | --- |
| `X[0, :]` | 12 values | All 12 leads at the first sample |
| `X[:, 1]` | 5,000 values | All of lead II, which is column 1 in this header |
| `X[0, 1]` | One value | Lead II amplitude at the first sample, **−0.050 mV** |
| `X[:5, :]` | 5 rows × 12 columns | First five sample times with all leads |

Python indices start at 0. Check the header before assuming column 1 is lead II in another dataset. `float64` and `int64` describe the arrays in memory. `format 16` describes storage in the data file.

### 10.4. From sample index to time

For sample index `k` and sampling rate `fs`, the time relative to the start is **`t = k / fs`**. At 500 Hz, adjacent samples are `1/500` second apart, or **0.002 seconds (2 ms)**.

| Index | Time | Lead II amplitude |
| ---: | ---: | ---: |
| 0 | 0 seconds | −0.050 mV |
| 1 | 0.002 seconds | −0.050 mV |
| 500 | 1 second | 0.010 mV |
| 4,999 | 9.998 seconds | 0.205 mV |

The last sample is at **9.998 seconds** within a **10-second** recording. Indices run from 0 to 4,999. Duration equals sample count times the sampling period. A slice from 0 to just before 1 second contains 500 samples and ends at 0.998 seconds.

### 10.5. Converting file values to mV

The header gives `gain = 1,000` digital units per mV and `baseline = 0` for each lead. The conversion is:

**Amplitude in mV = (digital value − baseline) / gain.**

For lead II, the first sample has digital value −50. Computing `(−50 − 0) / 1,000` gives **−0.050 mV**, matching the WFDB result. Read gain and baseline for each lead from its own header. Other records can use different values. The digital baseline for calibration differs from signal baseline wander over time.

With gain 1,000, one digital step corresponds to 0.001 mV. This describes **representation**, and device accuracy requires separate evidence. In WFDB format 16, digital code −32768 indicates an invalid sample. Exclude it from amplitude conversion.

All **60,000/60,000** values in this record were valid for comparison, with no NaN or Inf. The maximum absolute difference between the conversion and the WFDB physical array was **0 mV**. The initial value and WFDB checksum for each lead also matched the header. These checks confirm reading and calibration for the example. They do not establish physiological quality or diagnosis. [WFDB Python](https://wfdb.readthedocs.io/en/latest/wfdb.html)

### 10.6. Reading the waveform plots

![ECG 1, lead II, first two seconds](figures/ecg_00001_ii_0_2s.png)

**Figure 10.1 — ECG 1, lead II, from 0 to just before 2 seconds.** The orange line connects 1,000 samples. The horizontal axis shows time and the vertical axis amplitude in mV. Two narrow changes around 0.22 and 1.15 seconds give starting points for visual inspection. The plot has no expert wave annotations and cannot establish a diagnosis.

![ECG 1, all 12 leads](figures/ecg_00001_12lead.png)

**Figure 10.2 — ECG 1, all 10 seconds across all 12 leads.** Each panel shows one lead on the same amplitude scale. Some changes at the same time have different directions and sizes across leads. For example, the prominent deflection in I points up, while V2 has a deeper downward component. These are views of one record, rather than 12 patients or 12 independent records. The shared scale helps compare magnitude within the figure without establishing the cause of a shape.

<a id="eda-11"></a>
## 11. Waveform diversity across recordings

The first ECG illustrates the data format. To see more waveform variation, the gallery selects examples separately by split using several criteria. It draws 50 random ECGs without replacement per split using a fixed seed. It then adds examples to cover observed codes, notes, devices, sites, age, sex, and review status. An ECG that meets multiple criteria counts once. The gallery covers the defined metadata characteristics and cannot cover every waveform shape.

| Split | Seed | ECGs in split | Selected distinct ECGs | ECGs plotted | ECGs without plots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 42 | 17,418 | 115 | 115 | 17,303 |
| Validation | 43 | 2,183 | 113 | 113 | 2,070 |
| Test | 44 | 2,198 | 117 | 117 | 2,081 |

The analysis generated plots for every selected ECG in each split, with no reported failures. Plot generation does not imply review. The catalog records each ID, split, and selection reason. Visual anomalies still require evidence before drawing conclusions. [Waveform gallery](../DA-Project/outputs/refactor/baseline/files/docs/waveform_gallery.md)

### 11.1. Comparing two records and their scales

![ECG 146, all 12 leads](figures/ecg_00146_12lead.png)

**Figure 11.1 — Train ECG 146, selected for metadata coverage.** Compared with ECG 1 in Figure 10.2, it has prominent changes with different shapes and amplitudes. The vertical scale is shared within each ECG, and scales can differ between ECGs. Read the mV values before comparing amplitudes. Apparent height on the screen alone can mislead.

The metadata records `IMI`, `ISCLA`, `SEHYP`, and `SR` for ECG 146, with likelihood values in the source table. These codes provided a basis for selecting an example different from ECG 1. The plot does not independently verify them. Comparing leads can identify questions for follow-up. Annotations and clinical methods are still needed for interpretation.

### 11.2. Multiple waveforms from one patient

Test ECGs **3497** and **5816** share `patient_id = 21068` and fold 10. They represent two recordings with different ECG IDs. Their devices are `CS-12` and `AT-60    3`, respectively. The example shows how one person can have multiple recordings from different devices.

![Test ECG 3497, all 12 leads](figures/ecg_03497_12lead.png)

![Test ECG 5816, all 12 leads](figures/ecg_05816_12lead.png)

**Figure 11.2 — Two ECGs from patient 21068.** The ECG names and axes identify the records. Each plot uses its own vertical scale. Use the mV values when comparing amplitudes. Differences in appearance or device do not establish a device effect, a change in the patient's condition, or an acquisition error. Count both recordings under one person in patient-level statistics.

These examples show how multidimensional waveforms trace back to specific records and leads. The next section checks the full scope systematically and distinguishes confirmed technical issues, characteristics that merit review, and estimates from algorithms.

<a id="eda-12"></a>
## 12. Waveform quality, QRS detection, and beat analysis

### Terminology for interpreting the results

PTB-XL includes 21,799 ECGs, or **261,588 ECG–lead pairs** with 12 leads per ECG. LUDB has 200 ECGs and 2,400 ECG–lead pairs, reported separately. These are units included in the audit and do not measure independent heart cycles. The interval tables use the accepted `interval-local-v1` derivation rule.

In the tables, `dataset` identifies the dataset, `split` the partition, `n_ecg` the number of records, `n_patients` the number of patients, and `lead_runs` the count of ECG–lead–method runs. `n_finite` counts finite values. `q25` and `q75` are quartiles. `n_reference` counts reference fiducial points or intervals, and `n_paired` counts eligible error comparisons. Values in `percent` use a 0–100 scale. Agreement, sensitivity, and F1 use 0–1. Check the table and denominator before comparing values.

A **detector** proposes positions of QRS complexes. The analysis compares XQRS and GQRS. An **anchor** aligns a beat window. A detector point may differ from the exact R peak, for example in leads where the complex is mainly negative or has another shape.

**Wave delineation** estimates peaks and boundaries. `onset` is the start, `offset` is the end, and `peak` is the peak. **DWT** uses a discrete wavelet transform to examine several scales. **Prominence** uses peak prominence and search regions. Both return algorithmic estimates. XQRS supplies anchors for both methods on PTB-XL. LUDB additionally uses reference anchors in a separate validation branch.

For example, with QRS onset at sample 1,000 and offset at 1,050 at 500 Hz, the difference is 50 samples, or **50 / 500 = 0.1 seconds = 100 ms**. That duration is meaningful only if the points identify the correct wave and beat and occur in the right order. [WFDB processing](https://wfdb.readthedocs.io/en/latest/processing.html), [NeuroKit2 delineation](https://github.com/neuropsychology/NeuroKit/blob/v0.2.13/neurokit2/ecg/ecg_delineate.py)

### Processed sources and counting units

An **ECG–lead** is one lead in one recording. Each ECG has 12. An **ECG–lead–beat** adds the beat index within that lead. Summing beats over 12 leads does not count independent heart cycles. LUDB's 200 ECGs form a separate set and are excluded from the 21,799 PTB-XL count.

| dataset | split | n_ecg | n_patients | expected_leads |
| --- | --- | --- | --- | --- |
| ptbxl | train | 17418 | 15023 | 209016 |
| ptbxl | validation | 2183 | 1942 | 26196 |
| ptbxl | test | 2198 | 1904 | 26376 |
| ludb | benchmark | 200 | 200 | 2400 |

**Result.** Each split has its own ECG, patient, and expected lead counts. Train uses folds 1–8, validation fold 9, and test fold 10.

**Interpretation.** Use `n_ecg` for ECG-level rates and `expected_leads` for lead-level rates. Use the full dataset counts for the full dataset rate instead of averaging the three split rates.

| dataset | split | stage | n_ecg | n_parts | failed_records | expected_ecg |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | base | 17418 | 175 | 0 | 17418 |
| ptbxl | train | heavy | 17418 | 697 | 0 | 17418 |
| ptbxl | validation | base | 2183 | 22 | 0 | 2183 |
| ptbxl | validation | heavy | 2183 | 88 | 0 | 2183 |
| ptbxl | test | base | 2198 | 22 | 0 | 2198 |
| ptbxl | test | heavy | 2198 | 88 | 0 | 2198 |
| ludb | benchmark | base | 200 | 2 | 0 | 200 |
| ludb | benchmark | heavy | 200 | 8 | 0 | 200 |

**Result.** Both base and heavy stages include all expected IDs, with no `failed_record_ids`. Base covers technical waveform checks and measurements. Heavy covers detectors, beats, and delineation.

**Interpretation.** Batch completion means every in-scope record was attempted. A completed algorithm can return 0 points or be inapplicable.

The original sources are [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) and [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/). The .hea/.dat pairs, metadata, and annotations were kept intact. This report uses accepted outputs only. Observed technical parameters appear below.

| dataset | split | status | fs_hz | n_samples | n_leads | duration_s | n_ecg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ludb | benchmark | complete | 500 | 5000 | 12 | 10 | 200 |
| ptbxl | test | complete | 500 | 5000 | 12 | 10 | 2198 |
| ptbxl | train | complete | 500 | 5000 | 12 | 10 | 17418 |
| ptbxl | validation | complete | 500 | 5000 | 12 | 10 | 2183 |

**Result.** Each row counts all ECGs with the given settings. The count does not rely on inspection of only the first ECG.

**Interpretation.** 500 Hz × 10 s = 5,000 samples per lead. The 12 leads are columns of one recording. A full-length record can still contain unusable leads.

### Inputs for each measurement

| Input branch | Description | Use |
| --- | --- | --- |
| Original digital | Integers decoded from the file | Missing-sample code, constant runs, storage limits, and checksum |
| Original physical | Amplitude after gain and baseline conversion, in mV here | Amplitude, technical quality, original plots, and amplitudes at fiducial points |
| Delineation support | 0.5 Hz high-pass, 5th-order Butterworth, SOS, bidirectional | Fixed DWT/Prominence input and saved shape comparisons |
| Anchor-centered window | Time slice that can touch the record edge | Inspect beat and compare morphology without assuming a full cycle |

**Result.** Quality measurements and original plots use the physical waveform. Delineation uses a filtered branch.

**Interpretation.** **Gain** provides calibration through physical = (digital − digital baseline) / gain. The **digital baseline** differs from signal baseline wander. A **high-pass filter** reduces slow components. **Butterworth** refers to the filter family and **order 5** determines the response slope. **SOS** divides the filter into second-order sections for numerical stability. **Bidirectional** filtering runs forward and backward and can affect the edges. This branch has no 50/60 Hz notch and does not represent a final clean ECG.

### Quality metric definitions

Let x be the finite amplitudes of a lead, N the sample count, mean the arithmetic mean, and median the middle value. **Quantile q_p** is the level at or below which roughly a fraction p of the data fall. **IQR** = q75 − q25. The calculations use finite samples and do not fill missing samples automatically.

| Metric or group | Unit | Calculation | Conditions and limitations |
| --- | --- | --- | --- |
| min / max / ptp | mV | Minimum / maximum / max−min | Requires ≥1 finite sample. Does not distinguish pathology from noise. |
| mean / median / q005…q995 | mV | Mean / middle value / percentiles 0.5…99.5% | Describes offset and distribution without identifying the isoelectric line. |
| std | mV | Square root of sum of (x−mean)²/(N−1) | N≥2. Depends on amplitude and shape. |
| RMS / AC-RMS | mV | Square root of mean(x²) / square root of mean((x−mean)²) | AC-RMS removes the average offset. Neither is an overall quality score. |
| IQR / MAD | mV | q75−q25 / median(\|x−median(x)\|) | Measures spread. MAD here has no normalization factor. |
| skew / kurtosis_pearson | unitless | Distribution asymmetry / peakedness, with SciPy bias correction | Skew needs ≥3 samples and kurtosis ≥4, both nonconstant. Pearson normal reference is about 3. |
| longest_constant_run_s / longest_zero_run_s | s | Longest digital run of equal values / zeros divided by f_s | Valid samples only. Runs ≥0.2 s warrant inspection without establishing signal loss. |
| constant_entire_lead | Boolean | Whole lead is finite and digital values never change | A flat lead differs from a short, low-variation segment. |
| storage_limit_fraction | fraction 0–1 | Share of digital values at −32767 or 32767 in format 16 | −32768 is invalid. Values at storage limits cannot establish device saturation. |
| fraction_observed_minmax | fraction 0–1 | Share of samples at each lead's observed min or max | Observed endpoints differ from storage limits. Normal waveforms also have extrema. |
| max_abs_dx / mean_abs_dx | mV | Max / mean of \|x[k]−x[k−1]\| | Skip missing gaps. A genuine QRS can also change rapidly. |
| max_abs_slope / linear_slope | mV/s | max_abs_dx × f_s / linear slope over time | Describes rapid changes or trends without identifying their cause. |
| window_median_range | mV | Max−min of medians in 1 s windows with 0.5 s steps | Baseline changes and sample composition can both affect the value. |
| burst_ac_rms_ratio | unitless | Max window AC-RMS / median window AC-RMS | Requires a positive denominator. An actual large beat can raise the ratio. |
| nearflat_window_fraction | fraction 0–1 | Share of windows with ptp ≤5 × quantization step | Windows must be finite. This is an exploratory rule, with no exclusion threshold established. |

**Result.** Each metric covers one property. Do not combine them into an overall quality score. See `lead_quality` in the base checkpoints for full ECG–lead data, and `window_quality` and `quality_events` for windows and segments with sample positions.

**Lead relationships.** Pearson correlation measures how two centered series vary together, from −1 to +1. It is undefined for constant leads. High correlation differs from exact equality at every sample. ECG leads share physiology and construction, so strong correlation need not indicate copying. Waveform hashes group exact-match candidates. Compare the signals and check IDs, patients, and folds before calling them duplicates.

### Spectrum and interpretation of the 50 Hz band

A **spectrum** shows how signal variation is distributed over frequencies. **PSD** is power spectral density in mV²/Hz. **Welch** averages spectra across overlapping segments. Here it uses a 4 s Hann window, 50% overlap, per-segment mean subtraction, a one-sided spectrum, and no additional zero padding. A **Hann** window weights samples to reduce segment edge effects. At 500 Hz, **Nyquist** is 250 Hz, the frequency limit under the sampling conditions. The bin width is 0.25 Hz. [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)

**Band power** sums PSD × bin width within the band. The **power fraction** divides band power by total power for f>0. The pipeline includes left edges, excludes right edges, and omits 0 Hz. The 49–51/59–61 Hz bands thus use f<51/f<61. These bands sit within wider bands, so adding all rows need not yield 100%.

| Metric | Unit | Calculation |
| --- | --- | --- |
| power_lt05, power_05_5, power_5_15, power_15_40, power_40_100, power_100_nyquist | mV² | Sum of PSD × df over (0, 0.5), [0.5, 5), [5, 15), [15, 40), [40, 100), and [100, Nyquist] |
| power_49_51, power_59_61, power_5_40, total_ac_power | mV² | 49–51/59–61 bands, the 5–40 band, and all f>0 |
| ratio_* | unitless | power_* / total_ac_power with denominator >0 |
| ratio_5_15_over_5_40 | unitless | power_5_15 / power_5_40 with denominator >0 |
| spectral_entropy | unitless | −Σp log(p)/log(K), where p is power share per bin and K counts bins at f>0 |
| spectral_flatness | unitless | Geometric / arithmetic mean PSD. Set to 0 when a bin is 0 and total power is >0. |
| spectral_centroid_hz / rolloff 95_hz | Hz | Σf×p / first bin where cumulative p≥95% |

![Test ECG 19330, lead III, original-waveform PSD with variation across windows](figures/ecg_19330_iii_power_spectrum.png)

Test ECG 19330, lead III. PSD and variation across windows on the original waveform.

**Result.** Narrow peaks occur near 50 Hz and 150 Hz. This waveform shows rapid oscillations. The 0.5 Hz high-pass filter does not remove these bands.

**Interpretation.** This indicates a periodic component that warrants review. Its source could be mains, muscle, or equipment and remains unconfirmed. A constant lead can have PSD of 0 with undefined entropy or power fractions because the power is not positive. Undefined metrics here do not indicate read failures.

### Technical results by split

| finding | affected_ecg | denominator_ecg | percent |
| --- | --- | --- | --- |
| NaN, Inf, or invalid sample code | 0 | 17418 | 0 |
| Lead constant throughout the recording | 1 | 17418 | 0.0057 |
| Near-flat window | 2 | 17418 | 0.0115 |
| Repeated digital value for ≥0.2 s | 2113 | 17418 | 12.1311 |
| Lead with 0 XQRS detections | 7029 | 17418 | 40.3548 |
| Lead with 0 GQRS detections | 1213 | 17418 | 6.9641 |
| Lead with unmatched detector points at 100 ms | 17409 | 17418 | 99.9483 |
| Lead with fewer than 5 windows for a reference template | 1089 | 17418 | 6.2522 |
| QRS window touching the recording edge | 1793 | 17418 | 10.2939 |
| Ambiguous fiducial point association | 17336 | 17418 | 99.5292 |
| Ordering violation in at least one beat or lead | 17418 | 17418 | 100 |
| Saved library warning | 17396 | 17418 | 99.8737 |

**Result.** For train, each row counts ECGs with at least one lead or beat in that category. Categories can overlap.

**Interpretation.** Adding rows overcounts affected ECGs. An ordering violation at one point does not invalidate every interval in that ECG. Read library warning messages before concluding that the system failed.

| finding | affected_ecg | denominator_ecg | percent |
| --- | --- | --- | --- |
| NaN, Inf, or invalid sample code | 0 | 2183 | 0 |
| Lead constant throughout the recording | 0 | 2183 | 0 |
| Near-flat window | 0 | 2183 | 0 |
| Repeated digital value for ≥0.2 s | 267 | 2183 | 12.2309 |
| Lead with 0 XQRS detections | 878 | 2183 | 40.2199 |
| Lead with 0 GQRS detections | 154 | 2183 | 7.0545 |
| Lead with unmatched detector points at 100 ms | 2182 | 2183 | 99.9542 |
| Lead with fewer than 5 windows for a reference template | 149 | 2183 | 6.8255 |
| QRS window touching the recording edge | 217 | 2183 | 9.9404 |
| Ambiguous fiducial point association | 2173 | 2183 | 99.5419 |
| Ordering violation in at least one beat or lead | 2183 | 2183 | 100 |
| Saved library warning | 2181 | 2183 | 99.9084 |

**Result.** For validation, each row counts ECGs with at least one lead or beat in that category. Categories can overlap.

**Interpretation.** Adding rows overcounts affected ECGs. An ordering violation at one point does not invalidate every interval in that ECG. Read library warning messages before concluding that the system failed.

| finding | affected_ecg | denominator_ecg | percent |
| --- | --- | --- | --- |
| NaN, Inf, or invalid sample code | 0 | 2198 | 0 |
| Lead constant throughout the recording | 0 | 2198 | 0 |
| Near-flat window | 0 | 2198 | 0 |
| Repeated digital value for ≥0.2 s | 273 | 2198 | 12.4204 |
| Lead with 0 XQRS detections | 897 | 2198 | 40.8098 |
| Lead with 0 GQRS detections | 160 | 2198 | 7.2793 |
| Lead with unmatched detector points at 100 ms | 2197 | 2198 | 99.9545 |
| Lead with fewer than 5 windows for a reference template | 151 | 2198 | 6.8699 |
| QRS window touching the recording edge | 240 | 2198 | 10.919 |
| Ambiguous fiducial point association | 2183 | 2198 | 99.3176 |
| Ordering violation in at least one beat or lead | 2197 | 2198 | 99.9545 |
| Saved library warning | 2197 | 2198 | 99.9545 |

**Result.** For test, each row counts ECGs with at least one lead or beat in that category. Categories can overlap.

**Interpretation.** Adding rows overcounts affected ECGs. An ordering violation at one point does not invalidate every interval in that ECG. Read library warning messages before concluding that the system failed.

![Train ECG 12722, all 12 leads on the same mV scale](figures/ecg_12722_12lead_qrs.png)

Train ECG 12722 with all 12 leads on the same mV scale.

**Result.** V5 is flat for the whole record. V4 has a flat segment near the end. Several other leads still show complexes.

**Interpretation.** The audit confirms that V5 has a digital value of 0 throughout the 10 s record and that the hash matches the source. Reading the same file again cannot recover absent information. One flat lead does not justify automatic exclusion of the entire ECG.

| dataset | split | lead | n_leads | n_ptp | median_ptp_mV | median_rms_mV | max_ptp_mV | median_ratio49_51 | median_ratio59_61 | median_spectral_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | I | 17418 | 17418 | 1.096 | 0.1305 | 65.408 | 0.0004 | 0.0002 | 0.6074 |
| ptbxl | train | II | 17418 | 17418 | 1.125 | 0.1332 | 20.505 | 0.0004 | 0.0002 | 0.5964 |
| ptbxl | train | III | 17418 | 17418 | 0.971 | 0.1083 | 35.402 | 0.0008 | 0.0004 | 0.5938 |
| ptbxl | train | AVR | 17418 | 17418 | 1.006 | 0.1224 | 17.681 | 0.0003 | 0.0002 | 0.6053 |
| ptbxl | train | AVL | 17418 | 17418 | 0.879 | 0.0991 | 35.392 | 0.0006 | 0.0003 | 0.6028 |
| ptbxl | train | AVF | 17418 | 17418 | 0.885 | 0.1019 | 17.71 | 0.0007 | 0.0003 | 0.5873 |
| ptbxl | train | V1 | 17418 | 17418 | 1.29 | 0.159 | 20.434 | 0.0002 | 0.0001 | 0.5795 |
| ptbxl | train | V2 | 17418 | 17418 | 2.058 | 0.249 | 46.826 | 0.0002 | 0.0001 | 0.562 |
| ptbxl | train | V3 | 17418 | 17418 | 2.119 | 0.2467 | 47.642 | 0.0003 | 0.0001 | 0.5844 |
| ptbxl | train | V4 | 17418 | 17418 | 2.187 | 0.2396 | 15.104 | 0.0004 | 0.0001 | 0.6219 |
| ptbxl | train | V5 | 17418 | 17418 | 1.89 | 0.2153 | 60.113 | 0.0003 | 0.0001 | 0.6197 |
| ptbxl | train | V6 | 17418 | 17418 | 1.449 | 0.1748 | 47.59 | 0.0002 | 0.0001 | 0.6027 |

**Result.** In train, each row aggregates ECGs for one lead. `n_leads` counts inputs, and `n_ptp` counts leads with computable peak-to-peak amplitude. `median_ptp_mV` and `median_rms_mV` are medians across records. `max_ptp_mV` is the maximum.

**Interpretation.** Power fractions around 49–51/59–61 Hz use a 0–1 scale. Multiply by 100 to express a percentage. A maximum is not a typical value. The table aggregates metrics without averaging waveform samples.

| dataset | split | lead | n_leads | n_ptp | median_ptp_mV | median_rms_mV | max_ptp_mV | median_ratio49_51 | median_ratio59_61 | median_spectral_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | validation | I | 2183 | 2183 | 1.096 | 0.1296 | 31.871 | 0.0005 | 0.0002 | 0.6095 |
| ptbxl | validation | II | 2183 | 2183 | 1.134 | 0.1371 | 31.866 | 0.0005 | 0.0002 | 0.5933 |
| ptbxl | validation | III | 2183 | 2183 | 0.993 | 0.1125 | 8.677 | 0.0009 | 0.0004 | 0.5881 |
| ptbxl | validation | AVR | 2183 | 2183 | 1.017 | 0.1218 | 31.868 | 0.0004 | 0.0002 | 0.6064 |
| ptbxl | validation | AVL | 2183 | 2183 | 0.875 | 0.0995 | 15.937 | 0.0008 | 0.0004 | 0.6025 |
| ptbxl | validation | AVF | 2183 | 2183 | 0.908 | 0.1067 | 15.929 | 0.0007 | 0.0004 | 0.582 |
| ptbxl | validation | V1 | 2183 | 2183 | 1.271 | 0.1566 | 8.396 | 0.0002 | 0.0001 | 0.5784 |
| ptbxl | validation | V2 | 2183 | 2183 | 2.031 | 0.2474 | 11.899 | 0.0002 | 0.0001 | 0.5621 |
| ptbxl | validation | V3 | 2183 | 2183 | 2.136 | 0.2489 | 13.446 | 0.0003 | 0.0001 | 0.5827 |
| ptbxl | validation | V4 | 2183 | 2183 | 2.201 | 0.2397 | 19.963 | 0.0004 | 0.0001 | 0.6199 |
| ptbxl | validation | V5 | 2183 | 2183 | 1.913 | 0.2154 | 10.82 | 0.0003 | 0.0001 | 0.6191 |
| ptbxl | validation | V6 | 2183 | 2183 | 1.507 | 0.1787 | 10.774 | 0.0002 | 0.0001 | 0.6022 |

**Result.** In validation, each row aggregates ECGs for one lead. `n_leads` counts inputs, and `n_ptp` counts leads with computable peak-to-peak amplitude. `median_ptp_mV` and `median_rms_mV` are medians across records. `max_ptp_mV` is the maximum.

**Interpretation.** Power fractions around 49–51/59–61 Hz use a 0–1 scale. Multiply by 100 to express a percentage. A maximum is not a typical value. The table aggregates metrics without averaging waveform samples.

| dataset | split | lead | n_leads | n_ptp | median_ptp_mV | median_rms_mV | max_ptp_mV | median_ratio49_51 | median_ratio59_61 | median_spectral_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | test | I | 2198 | 2198 | 1.103 | 0.1321 | 4.122 | 0.0004 | 0.0002 | 0.6072 |
| ptbxl | test | II | 2198 | 2198 | 1.14 | 0.137 | 5.434 | 0.0005 | 0.0002 | 0.5951 |
| ptbxl | test | III | 2198 | 2198 | 1.0095 | 0.1131 | 6.062 | 0.0008 | 0.0004 | 0.5878 |
| ptbxl | test | AVR | 2198 | 2198 | 1.0155 | 0.1236 | 4.179 | 0.0004 | 0.0002 | 0.6065 |
| ptbxl | test | AVL | 2198 | 2198 | 0.8925 | 0.1019 | 4.189 | 0.0007 | 0.0003 | 0.6004 |
| ptbxl | test | AVF | 2198 | 2198 | 0.8975 | 0.1068 | 5.164 | 0.0007 | 0.0003 | 0.5811 |
| ptbxl | test | V1 | 2198 | 2198 | 1.279 | 0.1572 | 15.382 | 0.0002 | 0.0001 | 0.5804 |
| ptbxl | test | V2 | 2198 | 2198 | 2.058 | 0.251 | 11.158 | 0.0002 | 0.0001 | 0.5616 |
| ptbxl | test | V3 | 2198 | 2198 | 2.1335 | 0.2499 | 13.128 | 0.0003 | 0.0001 | 0.5835 |
| ptbxl | test | V4 | 2198 | 2198 | 2.2025 | 0.2404 | 13.473 | 0.0004 | 0.0001 | 0.623 |
| ptbxl | test | V5 | 2198 | 2198 | 1.911 | 0.2175 | 18.726 | 0.0003 | 0.0001 | 0.6202 |
| ptbxl | test | V6 | 2198 | 2198 | 1.5165 | 0.1842 | 31.878 | 0.0002 | 0.0001 | 0.6003 |

**Result.** In test, each row aggregates ECGs for one lead. `n_leads` counts inputs, and `n_ptp` counts leads with computable peak-to-peak amplitude. `median_ptp_mV` and `median_rms_mV` are medians across records. `max_ptp_mV` is the maximum.

**Interpretation.** Power fractions around 49–51/59–61 Hz use a 0–1 scale. Multiply by 100 to express a percentage. A maximum is not a typical value. The table aggregates metrics without averaging waveform samples.

### QRS detection and agreement between detectors

**One-to-one matching** assigns each point to at most one point from the other detector. **A 100 ms tolerance** sets the maximum gap for matching. It does not define a clinically acceptable error. The pipeline maximizes the number of pairs first and minimizes total timing difference second. It also compares 50/150 ms tolerances and retains original points.

For M matched pairs and N_A/N_B points from each detector, symmetric agreement is A=2 M/(N_A+N_B). If both detectors return no points, A is NA. **Full** covers the entire recording. **Central** excludes 0.5 s at each end. Comparison between leads is a separate analysis. Lead II is shown as an example and is not treated as ground truth.

Both detectors receive the original physical waveform. WFDB applies each detector's internal filtering and adaptation under the saved settings. XQRS adapts within the current record and does not train a classifier on the dataset. GQRS is an older baseline that WFDB no longer develops. Retain original detector positions. Local extrema within ±50 ms only illustrate how a detector point can differ from a waveform peak. Moving points to extrema would change the evaluation. [WFDB processing](https://wfdb.readthedocs.io/en/latest/processing.html)

![Zero-detection rate by ECG, lead, and detector, with separate split and lead denominators and a 0–100% axis](figures/zero_qrs_by_lead_and_detector.png)

Zero-detection rates by ECG, lead, and detector use separate denominators by split and lead and a 0–100% axis.

**Result.** The zero-detection rate varies by lead and detector. All detector calls completed.

**Interpretation.** `complete` means the function ran. It does not guarantee that it found every beat. The ECG label cannot confirm individual beat positions. Do not automatically fill missing XQRS anchors from GQRS.

[Table 1 — QRS detection and agreement between detectors](#bang-chi-tiet-1)

![Median agreement at 100 ms across 12 leads, full and central regions, separately by split](figures/qrs_agreement_full_and_central.png)

Median agreement at 100 ms across 12 leads for full and central regions, separately for each of the three splits.

[Table 2 — QRS detection and agreement between detectors](#bang-chi-tiet-2)

**Result.** The lead II table includes 50/100/150 ms tolerances and full and central regions. `n_finite` counts ECG–lead pairs with defined A. See the `agreement_summary` CSV for other leads.

**Interpretation.** Medians and quartiles use defined values only. High A does not establish that both detectors are correct. Low A does not establish waveform corruption.

![Validation ECG 19811, lead II, waveform with original points from both detectors](figures/ecg_19811_ii_qrs_match.png)

Validation ECG 19811, lead II, shows the same waveform with original points from both detectors.

**Result.** XQRS returns no lead II points for this case, while GQRS returns some. Other leads in the same ECG have detector results.

**Interpretation.** A missed detection does not rule out electrical activity. This example illustrates a limitation and does not justify a detector substitution rule. Use the gallery to inspect all 12 leads for further analysis.

### RR intervals and beat morphology

**RR** is the interval between two consecutive QRS points from one detector. In seconds it equals the sample difference divided by f_s. Estimated instantaneous heart rate is 60/RR in beats per minute (**bpm**). Missed points can lengthen RR, extra points can shorten it, and actual rhythm can also vary. Counting beats within 10 s differs from computing 60/RR because beats can lie near the edges. A 10 s series does not support a full clinical heart rate variability assessment.

**Beat morphology** is the waveform shape around the anchor. The **reference template** takes the median at each sample position and requires ≥5 complete QRS windows. Scoring a beat uses a **leave-one-out** template built from other beats. **Correlation** compares shape after mean removal and L2 normalization. **RMSE** is the root mean squared difference between normalized windows and has no mV unit. The analysis does not warp time.

The QRS window extends from −120 to +160 ms. The wider viewing window extends from −300 to +500 ms and may include an adjacent beat. Count edge contact separately for each type of window.

| dataset | split | algorithm | n_record_leads | n_with_rr | median_of_lead_rr_s | median_of_lead_hr_bpm |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | GQRS | 207412 | 207412 | 0.844 | 71.09 |
| ptbxl | train | XQRS | 198987 | 198987 | 0.843 | 71.2589 |
| ptbxl | validation | GQRS | 25983 | 25983 | 0.842 | 71.2589 |
| ptbxl | validation | XQRS | 24896 | 24896 | 0.84 | 71.4336 |
| ptbxl | test | GQRS | 26150 | 26150 | 0.848 | 70.7882 |
| ptbxl | test | XQRS | 25086 | 25086 | 0.844 | 71.09 |

**Result.** `n_record_leads` counts ECG–lead pairs with at least one RR in the derived table. It excludes leads with no computable RR.

**Interpretation.** This is a median of ECG–lead medians. It does not estimate the population's mean heart rate or weight each patient equally.

![QRS window status, with wide-window edge contact as a separate flag outside the plotted denominator](figures/qrs_morphology_window_coverage.png)

QRS window status. Wide-window edge contact is a separate flag and does not contribute to the plot denominator.

| dataset | split | status | n_windows |
| --- | --- | --- | --- |
| ptbxl | train | complete | 2339102 |
| ptbxl | train | record_boundary | 13268 |
| ptbxl | train | fewer_than_5_complete_windows | 3124 |
| ptbxl | train | view_boundary_true | 120530 |
| ptbxl | validation | complete | 293137 |
| ptbxl | validation | record_boundary | 1598 |
| ptbxl | validation | fewer_than_5_complete_windows | 417 |
| ptbxl | validation | view_boundary_true | 14882 |
| ptbxl | test | complete | 295004 |
| ptbxl | test | record_boundary | 1845 |
| ptbxl | test | fewer_than_5_complete_windows | 434 |
| ptbxl | test | view_boundary_true | 14954 |
| ludb | benchmark | complete | 23799 |
| ludb | benchmark | record_boundary | 496 |
| ludb | benchmark | fewer_than_5_complete_windows | 55 |
| ludb | benchmark | view_boundary_true | 1351 |

**Result.** `complete`, `record_boundary`, and `fewer_than_5_complete_windows` partition the observed QRS windows. `view_boundary_true` flags wide windows and can overlap other groups.

**Interpretation.** Retain ineligible records with their reasons. Leave missing correlation undefined.

![Test ECG 20902, lead V1, raw mV above and mean-centered, L2-normalized support branch below](figures/ecg_20902_v1_beat_morphology.png)

Test ECG 20902, lead V1. Raw mV above. Mean-centered, L2-normalized support branch below.

**Result.** One window differs clearly from the median in polarity and shape. The ECG has a short RR followed by a long RR, and the shape difference appears across several leads.

**Interpretation.** The shape may reflect real variation, a premature beat, or anchor misalignment. The plot cannot identify the cause or justify removing the beat by itself.

### Fiducial points required for P/QRS/T intervals

| Interval | Required endpoints | Related check |
| --- | --- | --- |
| PR | P onset → QRS onset | Associate P with the correct beat before QRS |
| QRS | QRS onset → QRS offset | Endpoints must enclose the associated QRS point |
| QT | QRS onset → T offset | Associate T with the same beat and exclude the following beat |
| P_duration | P onset → P offset | P peak lies inside the endpoints when present |
| T_duration | T onset → T offset | T peak lies inside the endpoints when present |

**Result.** Each interval needs its own endpoints. A missing QRS onset cannot be replaced by the R peak when measuring QT. NeuroKit2 uses `ECG_R_Onsets/Offsets` for QRS boundaries, which cover more than the R wave alone.

**Interpretation.** The general formula is (end_sample−start_sample) × 1,000/f_s. Each interval has its own checks for missing points, ambiguous association, order, and relevant conflicts. A P or T problem need not block QRS if the QRS points pass their checks. Preserve the original point order.

`eligible_estimate` means the structural and association checks permit an estimate. It does not establish physiological accuracy. `unresolved` means a point is missing or uncertain. `rejected_conflict` means a relevant conflict exists. Keep raw points for traceability. DWT requires ≥4 anchors in the validated 0.2.13 branch. Prominence uses ≥3 under the pipeline configuration. Both require ≥4 s and a wholly finite lead. Point amplitudes use original physical values. Baseline-relative amplitudes and `local_PR_baseline` have yet to be verified under the same interval policy. Do not interpret them as clinical ST deviations. The analysis does not calculate QTc or combine the 12 leads into one standard PR/QRS/QT measurement.

DWT interpolates internally at a higher sampling rate. Map final points back to sample indices at the source's 500 Hz. Interpolation alone does not make the original measurement more accurate than the 2 ms sampling interval. An undelineated wave may still exist physiologically. [NeuroKit2 0.2.13 delineation code](https://github.com/neuropsychology/NeuroKit/blob/v0.2.13/neurokit2/ecg/ecg_delineate.py)

[Table 3 — Fiducial points required for P/QRS/T intervals](#bang-chi-tiet-3)

**Result.** Current statuses use each method's own requirements. `n_ecg_with_status` can overlap across statuses.

**Interpretation.** A lead with too few anchors is ineligible, even if the software runs correctly. Rerunning identical settings does not add anchors.

### Interval coverage and remaining gaps

**Coverage** divides the number of rows with finite values by the number of interval rows actually generated for that method. Ineligible leads may contribute no interval rows. Interpret coverage with the status and anchor tables below. It does not describe the proportion of all heartbeats with a measurement.

![Coverage conditional on generated interval rows, distinct from accuracy against expert annotations](figures/pqrst_interval_coverage.png)

Coverage uses generated interval rows. It does not measure accuracy against expert annotations.

| dataset | split | method | path | measure | n_interval_rows | n_finite | n_missing | coverage_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | dwt | automatic | PR | 2353652 | 1417633 | 936019 | 60.2312 |
| ptbxl | train | dwt | automatic | P_duration | 2353652 | 2259533 | 94119 | 96.0012 |
| ptbxl | train | dwt | automatic | QRS | 2353652 | 1783066 | 570586 | 75.7574 |
| ptbxl | train | dwt | automatic | QT | 2353652 | 1641464 | 712188 | 69.7412 |
| ptbxl | train | dwt | automatic | T_duration | 2353652 | 2088926 | 264726 | 88.7525 |
| ptbxl | train | prominence | automatic | PR | 2354483 | 1930041 | 424442 | 81.973 |
| ptbxl | train | prominence | automatic | P_duration | 2354483 | 2328271 | 26212 | 98.8867 |
| ptbxl | train | prominence | automatic | QRS | 2354483 | 1936395 | 418088 | 82.2429 |
| ptbxl | train | prominence | automatic | QT | 2354483 | 1866183 | 488300 | 79.2608 |
| ptbxl | train | prominence | automatic | T_duration | 2354483 | 2260573 | 93910 | 96.0114 |

**Result.** For train, `n_interval_rows`, `n_finite`, and `n_missing` count ECG–lead–beat rows for each method.

**Interpretation.** The analysis retains missing intervals. Compare method rates with the input row counts, which can differ.

| dataset | split | method | path | measure | n_interval_rows | n_finite | n_missing | coverage_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | validation | dwt | automatic | PR | 294896 | 180505 | 114391 | 61.2097 |
| ptbxl | validation | dwt | automatic | P_duration | 294896 | 283908 | 10988 | 96.2739 |
| ptbxl | validation | dwt | automatic | QRS | 294896 | 226428 | 68468 | 76.7823 |
| ptbxl | validation | dwt | automatic | QT | 294896 | 209117 | 85779 | 70.9121 |
| ptbxl | validation | dwt | automatic | T_duration | 294896 | 263201 | 31695 | 89.2521 |
| ptbxl | validation | prominence | automatic | PR | 295028 | 241172 | 53856 | 81.7455 |
| ptbxl | validation | prominence | automatic | P_duration | 295028 | 291817 | 3211 | 98.9116 |
| ptbxl | validation | prominence | automatic | QRS | 295028 | 241487 | 53541 | 81.8522 |
| ptbxl | validation | prominence | automatic | QT | 295028 | 233180 | 61848 | 79.0366 |
| ptbxl | validation | prominence | automatic | T_duration | 295028 | 283655 | 11373 | 96.1451 |

**Result.** For validation, `n_interval_rows`, `n_finite`, and `n_missing` count ECG–lead–beat rows for each method.

**Interpretation.** The analysis retains missing intervals. Compare method rates with the input row counts, which can differ.

| dataset | split | method | path | measure | n_interval_rows | n_finite | n_missing | coverage_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | test | dwt | automatic | PR | 297032 | 181408 | 115624 | 61.0736 |
| ptbxl | test | dwt | automatic | P_duration | 297032 | 285320 | 11712 | 96.057 |
| ptbxl | test | dwt | automatic | QRS | 297032 | 227521 | 69511 | 76.5981 |
| ptbxl | test | dwt | automatic | QT | 297032 | 210355 | 86677 | 70.819 |
| ptbxl | test | dwt | automatic | T_duration | 297032 | 264198 | 32834 | 88.946 |
| ptbxl | test | prominence | automatic | PR | 297176 | 243853 | 53323 | 82.0568 |
| ptbxl | test | prominence | automatic | P_duration | 297176 | 294112 | 3064 | 98.969 |
| ptbxl | test | prominence | automatic | QRS | 297176 | 244077 | 53099 | 82.1321 |
| ptbxl | test | prominence | automatic | QT | 297176 | 235141 | 62035 | 79.1252 |
| ptbxl | test | prominence | automatic | T_duration | 297176 | 284916 | 12260 | 95.8745 |

**Result.** For test, `n_interval_rows`, `n_finite`, and `n_missing` count ECG–lead–beat rows for each method.

**Interpretation.** The analysis retains missing intervals. Compare method rates with the input row counts, which can differ.

| split | xqrs_anchor_windows | anchors_with_at_least_one_interval_output | anchors_with_no_interval_output |
| --- | --- | --- | --- |
| test | 297283 | 297176 | 107 |
| train | 2355494 | 2354483 | 1011 |
| validation | 295152 | 295028 | 124 |

**Result.** Some anchors or windows generate no interval rows. Keep this count separate from negative findings.

**Interpretation.** The method comparison uses anchors with at least one output. The coverage table retains inapplicable states.

[Table 4 — Interval coverage and remaining gaps](#bang-chi-tiet-4)

**Result.** Every PTB-XL ECG has at least one value for each of the five measures when the search can use any lead or beat and either method. In automatic LUDB processing, 3 ECGs have no intervals from either method.

**Interpretation.** One value anywhere in an ECG is a permissive criterion. Values can come from different leads, beats, and methods, and their accuracy remains unconfirmed. This cannot establish full PQRST measurement for every ECG.

The `interval_missing_reasons.csv` records all reason groups by split, method, and interval. Missing mandatory points, ambiguous association, and relevant conflicts remain distinct. Keep missingness counts from the historical audit separate because it did not apply the v1 interval rule.

**Reasons for missing values.** `required_landmark_missing` means a mandatory point is absent. `ambiguous_relevant_mapping` means an association required for the interval is uncertain. `related_landmark_conflict` means a relevant point is in conflict. One row can have several reasons, so counts by reason can exceed the number of missing intervals. The table does not count corrupted ECGs.

[Table 5 — Interval coverage and remaining gaps](#bang-chi-tiet-5)

**Result.** The train table separates method, measure, and each reason. `n_rows` counts interval rows with that reason.

**Interpretation.** This describes missing derived results. It does not establish that the source waveform lacks samples or that the wave was absent physiologically.

[Table 6 — Interval coverage and remaining gaps](#bang-chi-tiet-6)

**Result.** The validation table separates method, measure, and each reason. `n_rows` counts interval rows with that reason.

**Interpretation.** This describes missing derived results. It does not establish that the source waveform lacks samples or that the wave was absent physiologically.

[Table 7 — Interval coverage and remaining gaps](#bang-chi-tiet-7)

**Result.** The test table separates method, measure, and each reason. `n_rows` counts interval rows with that reason.

**Interpretation.** This describes missing derived results. It does not establish that the source waveform lacks samples or that the wave was absent physiologically.

**Methods compared at the same anchor.** `paired` means both methods produced a value. `dwt_only` and `prominence_only` mean only one did. `both_missing` means neither produced a value for a generated row. Compare time positions for points and durations for intervals. These rows do not represent leads that were ineligible for output from either method.

[Table 8 — Interval coverage and remaining gaps](#bang-chi-tiet-8)

**Result.** The table gives separate row counts for point and interval comparisons by split and status.

**Interpretation.** Two values do not establish that both methods are correct. Derived files for part 4 retain differences in milliseconds and individual beat IDs. Use the index at the end of the report to trace them.

### LUDB detector performance against expert annotations

With a reference, **sensitivity** is matched points divided by expert points. **Precision** is matched points divided by automatic points in the scoring region. **F1** = 2 × precision × sensitivity / (precision + sensitivity). Precision differs from classification accuracy. **Micro** aggregates counts before calculating the ratios. **Macro** averages F1 across ECG–lead pairs. These metrics are distinct from detector agreement on PTB-XL.

The scoring region follows the available annotation window for each lead. Points outside it cannot be scored as errors based on missing annotation alone. A reference QRS point can still be useful when one boundary is missing. Missing P or T annotation does not establish a negative.

| lead | category | method | path | measure | tolerance_ms | n_record_lead_runs | n_reference | n_predicted | n_matched | micro_sensitivity | micro_precision | micro_f1 | macro_mean_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | QRS | GQRS | automatic | detection | 50 | 2400 | 21965 | 20996 | 19690 | 0.8964 | 0.9378 | 0.9166 | 0.908 |
| ALL | QRS | GQRS | automatic | detection | 100 | 2400 | 21965 | 20996 | 20923 | 0.9526 | 0.9965 | 0.974 | 0.9657 |
| ALL | QRS | GQRS | automatic | detection | 150 | 2400 | 21965 | 20996 | 20980 | 0.9552 | 0.9992 | 0.9767 | 0.9689 |
| ALL | QRS | XQRS | automatic | detection | 50 | 2400 | 21965 | 20216 | 20044 | 0.9125 | 0.9915 | 0.9504 | 0.9143 |
| ALL | QRS | XQRS | automatic | detection | 100 | 2400 | 21965 | 20216 | 20205 | 0.9199 | 0.9995 | 0.958 | 0.9226 |
| ALL | QRS | XQRS | automatic | detection | 150 | 2400 | 21965 | 20216 | 20210 | 0.9201 | 0.9997 | 0.9583 | 0.9228 |

**Result.** At 100 ms, micro F1 is about 0.9580 for XQRS and 0.9740 for GQRS. At 50 ms, the order reverses, with about 0.9504 for XQRS and 0.9166 for GQRS.

**Interpretation.** Ranking depends on tolerance. These values do not justify changing the primary detector by themselves. Lower-scoring lead and ECG cases remain in the denominator.

![LUDB micro F1 by tolerance and by all 12 leads at 100 ms, on a 0–1 scale](figures/ludb_qrs_micro_f1.png)

LUDB micro F1 by tolerance and across all 12 leads at 100 ms. The axis ranges from 0 to 1.

| lead | category | method | path | measure | tolerance_ms | n_record_lead_runs | n_reference | n_predicted | n_matched | micro_sensitivity | micro_precision | micro_f1 | macro_mean_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| III | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1581 | 1581 | 0.8635 | 1 | 0.9267 | 0.8764 |
| AVF | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1592 | 1592 | 0.8695 | 1 | 0.9302 | 0.8799 |
| III | QRS | GQRS | automatic | detection | 100 | 200 | 1831 | 1644 | 1637 | 0.894 | 0.9957 | 0.9422 | 0.9265 |
| V1 | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1638 | 1638 | 0.8946 | 1 | 0.9444 | 0.8916 |
| AVL | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1641 | 1641 | 0.8962 | 1 | 0.9453 | 0.8897 |
| II | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1661 | 1661 | 0.9072 | 1 | 0.9513 | 0.9115 |

**Result.** These are the 6 lead–detector combinations with the lowest micro F1 at 100 ms, ordered from lowest up. The CSV includes all 24 combinations. XQRS/III scores lowest here.

**Interpretation.** Precision near 1 can coexist with lower sensitivity when the detector misses points. Difficult leads remain in the report.

| status | n_record_leads |
| --- | --- |
| complete | 2368 |
| partial | 32 |

**Result.** An annotation can be `partial` if some boundaries or associations are missing, even when a usable peak remains.

**Interpretation.** A missing annotation does not establish the absence of a wave.

![LUDB 110, lead II, detector points and expert annotations on the same time axis](figures/ludb_110_ii_qrs_match.png)

LUDB 110, lead II, compares detector points and expert annotations on the same time axis.

**Result.** Many expert points mark small complexes. XQRS returns 0 and GQRS only 1 point in this lead. One larger complex stands out.

**Interpretation.** This is a documented miss against expert annotations. It differs from reference-free agreement in PTB-XL. This difficult case cannot establish LUDB's overall error rate.

### LUDB errors for PR, QRS, QT, and other fiducial points

The evaluation has two paths. **automatic** detects QRS with XQRS and then delineates waves. **reference_anchor** uses expert QRS points to isolate remaining delineation errors. Both use the same delineation configuration and support branch.

**Signed error** equals estimate minus reference. A positive value means a longer estimated interval. **Absolute error** ignores sign. **MAE** is the mean absolute error. **Median absolute error** is the middle value, and at **p95**, 95% of absolute errors are at or below that value. `n_paired` is the error denominator, and `n_reference` is the coverage denominator. Missing points still count as missing and contribute no error value.

For example, two errors of +100 and −100 ms average to 0, although each differs by 100 ms. Read coverage, signed error, absolute error, and the upper tail together.

| method | path | measure | n_reference | n_paired | n_reference_missing_prediction | signed_median_ms | abs_median_ms | abs_q95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dwt | automatic | PR | 16779 | 12989 | 3790 | -10 | 28 | 100 |
| dwt | automatic | QRS | 21843 | 17103 | 4740 | 2 | 20 | 110 |
| dwt | automatic | QT | 19537 | 14770 | 4767 | -18 | 38 | 250 |
| dwt | reference_anchor | PR | 16779 | 15533 | 1246 | -6 | 28 | 96 |
| dwt | reference_anchor | QRS | 21843 | 20096 | 1747 | 0 | 16 | 94 |
| dwt | reference_anchor | QT | 19537 | 16817 | 2720 | -18 | 36 | 256.4 |
| prominence | automatic | PR | 16779 | 13315 | 3464 | 4 | 16 | 134 |
| prominence | automatic | QRS | 21843 | 16947 | 4896 | -36 | 36 | 92 |
| prominence | automatic | QT | 19537 | 15100 | 4437 | -6 | 14 | 90 |
| prominence | reference_anchor | PR | 16779 | 16379 | 400 | -2 | 16 | 144 |
| prominence | reference_anchor | QRS | 21843 | 21800 | 43 | -32 | 32 | 74 |
| prominence | reference_anchor | QT | 19537 | 19366 | 171 | -2 | 16 | 92 |

**Result.** Automatic DWT QT matches 14,770/19,537 intervals. Its median absolute error is 38 ms and p95 is 250 ms. Automatic Prominence QT matches 15,100/19,537, with a median of 14 ms and p95 of 90 ms.

**Interpretation.** Errors apply to eligible pairs and do not describe missing intervals. Better QT performance on one measure does not establish better results for every type of point.

![Median absolute error and p95 for PR, QRS, and QT in ms, separately by validation path](figures/ludb_pr_qrs_qt_interval_errors.png)

Median absolute error and p95 for PR, QRS, and QT, in ms. The plot separates the two validation paths.

**Result.** DWT has a long upper tail of QT errors. The signed table shows that Prominence estimates shorter QRS intervals. Expert anchors improve coverage for some measurements while leaving some delineation error.

**Interpretation.** The evidence does not support a simple threshold or one method for every lead and beat. The CSV has peaks, onsets, offsets, P and T durations, and all 12 leads, including poor or missing results.

[Table 9 — LUDB errors for PR, QRS, QT, and other fiducial points](#bang-chi-tiet-9)

### Endpoint comparisons with expert annotations

![LUDB 160, lead AVF, QRS endpoints](figures/ludb_160_avf_qrs_expert_endpoint_zoom.png)

LUDB 160, lead AVF, QRS endpoints.

**Result.** The expert interval is 94 ms, DWT gives 432 ms (+338), and Prominence gives 98 ms (+4). DWT starts near P and ends near T in this window.

**Interpretation.** Two endpoints can support a duration calculation and still belong to the wrong waves. This is a selected high-error case and cannot establish how often that error occurs in LUDB.

![LUDB 66, lead I, PR endpoints](figures/ludb_066_i_pr_expert_endpoint_zoom.png)

LUDB 66, lead I, PR endpoints.

**Result.** The expert interval is 80 ms, DWT gives 454 ms (+374), and Prominence gives 106 ms (+26). DWT places P onset before the expert P region for that beat.

**Interpretation.** Two endpoints can support a duration calculation and still belong to the wrong waves. This is a selected high-error case and cannot establish how often that error occurs in LUDB.

![LUDB 125, lead AVR, QT endpoints](figures/ludb_125_avr_qt_expert_endpoint_zoom.png)

LUDB 125, lead AVR, QT endpoints.

**Result.** The expert interval is 462 ms, DWT gives 614 ms (+152), and Prominence gives 1,378 ms (+916). The Prominence interval extends into the next complex.

**Interpretation.** Two endpoints can support a duration calculation and still belong to the wrong waves. This is a selected high-error case and cannot establish how often that error occurs in LUDB.

### Worked example from waveform to detector points, RR, and intervals

This test example uses ECG 21819, lead V6, selected for large amplitude and local changes. It was not used to tune the detector. Read the waveform and axes before reading detector points and derived values.

![Test ECG 21819, all 12 leads on one mV scale over 10 s](figures/ecg_21819_12lead_qrs.png)

All 12 leads use one mV scale over the full 10 s.

**Result.** V6 shows a jump near 30 mV at the end. The shared scale visually compresses other leads.

**Interpretation.** A line can look flat because the scale is wide. The plot does not establish signal loss in those leads.

![ECG 21819, lead V6, XQRS and GQRS points matched within 100 ms](figures/ecg_21819_v6_qrs_match.png)

V6 with XQRS and GQRS points at 100 ms tolerance.

**Result.** XQRS has a final point near the jump with no matching GQRS point.

**Interpretation.** The unmatched point indicates disagreement. PTB-XL does not supply a beat annotation here to determine which detector is correct.

![ECG 21819, lead V6, RR and 60/RR by detector](figures/ecg_21819_v6_rr_and_heart_rate.png)

RR and 60/RR for each detector.

**Result.** The final XQRS RR falls sharply. The earlier GQRS series is relatively consistent.

**Interpretation.** An extra point near the jump can produce a large increase in estimated instantaneous heart rate without a physiological increase.

![ECG 21819, lead V6, original and support waveforms on one scale](figures/ecg_21819_v6_raw_vs_filtered_waveform.png)

The original waveform and the delineation support branch share a scale.

**Result.** The high-pass branch shows large edge oscillations around the final step.

**Interpretation.** Bidirectional filtering affects edges. The support branch has yet to be adopted as the final cleaning output.

![ECG 21819, lead V6, central PQRST interval window on a local mV scale](figures/ecg_21819_v6_pqrst_intervals.png)

Central recording window on a local mV scale.

**Result.** Small beats are visible in the middle of the recording. The two methods give different boundaries, though QT for the displayed beat is similar.

**Interpretation.** Zooming changes the view while preserving the end of the recording and all source values.

### Lead relationships, possible duplicate waveforms, and visual review scope

**Pearson correlation** measures how two series vary together around their means, from −1 to +1. High correlation differs from exact sample equality. ECG leads are related by construction and physiology. Correlation is undefined for a constant lead because it has no variation. High correlation alone provides no basis to infer copying or discard a lead.

The analysis used physical waveform hashes to group candidates and then verified them. The accepted candidate table identifies no confirmed exact duplicate groups within scope. It cannot exclude **near matches**, transformed versions, or duplicates outside the comparison.

The following table compares automatic findings with the four acquisition note fields. “Finding and note” means a record has at least one automatic finding under the applied rules and at least one acquisition note. “Finding without note” means all four note fields are blank.

| PTB-XL split | Automatic finding and note | Automatic finding without note | Total ECGs |
| --- | ---: | ---: | ---: |
| Train | 3,938 | 13,480 | 17,418 |
| Validation | 544 | 1,639 | 2,183 |
| Test | 528 | 1,670 | 2,198 |

Findings include detector disagreements and other categories beyond noise. The two outcome counts sum to the total comparison inputs in each split. This does not measure the sensitivity or precision of a noise detector. A blank note cannot establish a clean signal, and a recorded note cannot establish that the ECG should be excluded. [Comparison table](../DA-Project/outputs/waveform_quality/report_part6/note_detection.csv)

Processing and visual review covered different scopes. The pre-restructure record shows the assistant reviewed **84 ECG–lead pairs from 82 distinct ECGs**: train 23 pairs/23 ECGs, validation 24/22, test 24/24, and LUDB 13/13. The queue contained 244 ECGs and was not fully reviewed. Plot generation does not imply inspection, and inspecting a sample cannot clinically validate every waveform. [Plot review log](../DA-Project/outputs/waveform_quality/visual_review_part5/result.json)

### Training reference values and comparison with notes

The analysis computes the 0.5% and 99.5% quantiles for each lead and metric on train when at least 200 values are valid. These references prioritize cases for review and do not define diagnostic or exclusion thresholds. The same references apply to validation and test. Metadata notes and algorithmic observations do not provide ground truth for one another. Records without notes may still warrant review.

### Evidence for designing cleaning rules

| Finding | Evidence | Possible impact | Approach to consider | Verification needed |
| --- | --- | --- | --- | --- |
| Substantial height and weight missingness | Height is missing in 14,825 and weight in 12,378/21,799 ECGs | Reduced coverage if the model uses these measurements | Design handling only for fields used in the task | Missingness by group and the effect of each option |
| Age 300 | 293 ECGs use the privacy convention | Cannot represent an exact age | Preserve a separate privacy-coded status | Representation if age becomes an input |
| One constant lead | ECG 12722/V5 stays at digital 0 for 10 s | May fail a model's expectation of 12 usable leads | Inspect at lead level and keep source and status | How the model handles missing leads and the effects on labels and XAI |
| Missing QRS detection or intervals | Some detectors return 0 for a lead, and some points are missing | Limits RR and PQRST features for the affected lead or beat | Record status without automatically excluding the waveform ECG | Cause by case and relevance to the task |
| Large step | ECG 21819/V6 plots and markers in section 12 | May affect detector or filtered branch near the edge | Review the source segment and transformation | Timing, size of the effect, and before-and-after options |
| Disagreement between methods | LUDB examples 160/AVF, 66/I, 125/AVR | A computed interval can still use the wrong endpoints | Keep estimates separate from expert labels | Error by method, lead, and target dataset |
| Multiple codes and likelihood 0 | 28,992 ECG–code pairs with likelihood 0 in PTB-XL, with possible class overlap | Mechanical filtering can lose information or introduce false negative labels | Define mapping against the research objective | Label meaning, report sources, and conventions for negative and unknown labels |
| Two data sources | PTB-XL uses SCP codes. MIMIC has its own report and machine measurement structure. | A common sampling rate does not establish equivalent labels | Explore each dataset and compare definitions | Actual MIMIC data quality and join feasibility |

These are decisions to make from evidence. They do not automatically trigger imputation, filtering, or exclusion. The [data preparation roadmap](DATA_PREPARATION_ROADMAP.md) explains the order, rationale, and verification conditions for each step.

<a id="eda-summary"></a>
## Findings and limitations before choosing preprocessing rules

PTB-XL has 21,799 ECGs from 18,869 patients. One person can appear in several records. The 100 Hz and 500 Hz versions represent the same ECG. The analysis checked the metadata and file pairs. The 500 Hz scan establishes its processing scope and does not establish that every lead is useful or every estimate correct.

Many records lack height and weight. Age 300 is a privacy convention. Very small or large measurements require verification before correction. Recorded codes reflect dataset annotations and do not confirm diagnoses. Multiple codes or classes may appear together.

ECG 12722 has a V5 lead that is constant throughout the record. Short repeated segments, unusual spectra, and detector disagreement need interpretation alongside the waveform and measurement conditions. One prominent feature cannot invalidate a whole ECG. XQRS and GQRS performance on LUDB varies by lead and tolerance. Both DWT and Prominence produce intervals and also show errors or missing points against expert annotations.

These findings inform choices about quality checks and preprocessing, including whether to act at record or lead level, which information to retain, and how to measure effects by group and before and after a change. The observations alone do not establish an imputation, exclusion, or detector replacement rule or confirm any diagnosis.

<a id="phu-luc"></a>
## Appendix — Code lookup and detailed results

<a id="phu-luc-71-ma"></a>
### Lookup for 71 codes and their hierarchy

The English descriptions help interpret the data and preserve the original PTB-XL code names and grouping. A dash means the source assigns no diagnostic class or subclass. The code or group alone cannot confirm a diagnosis for an individual.

| Code | Meaning | Group | Subclass → class | Train ECGs |
| --- | --- | --- | --- | ---: |
| `NDT` | Nondiagnostic T-wave abnormality | diagnostic/form | STTC → STTC | 1,461 |
| `NST_` | Nonspecific ST changes | diagnostic/form | NST_ → STTC | 615 |
| `DIG` | Digitalis effect | diagnostic/form | STTC → STTC | 145 |
| `LNGQT` | Prolonged QT interval | diagnostic/form | STTC → STTC | 94 |
| `NORM` | ECG described as normal | diagnostic | NORM → NORM | 7,596 |
| `IMI` | Inferior myocardial infarction | diagnostic | IMI → MI | 2,143 |
| `ASMI` | Anteroseptal myocardial infarction | diagnostic | AMI → MI | 1,887 |
| `LVH` | Left ventricular hypertrophy | diagnostic | LVH → HYP | 1,708 |
| `LAFB` | Left anterior fascicular block | diagnostic | LAFB/LPFB → CD | 1,298 |
| `ISC_` | Nonspecific myocardial ischemia | diagnostic | ISC_ → STTC | 1,019 |
| `IRBBB` | Incomplete right bundle branch block | diagnostic | IRBBB → CD | 894 |
| `1AVB` | First-degree atrioventricular block | diagnostic | _AVB → CD | 634 |
| `IVCD` | Nonspecific intraventricular conduction disturbance | diagnostic | IVCD → CD | 630 |
| `ISCAL` | Ischemic finding in anterolateral leads | diagnostic | ISCA → STTC | 527 |
| `CRBBB` | Complete right bundle branch block | diagnostic | CRBBB → CD | 432 |
| `CLBBB` | Complete left bundle branch block | diagnostic | CLBBB → CD | 428 |
| `ILMI` | Inferolateral myocardial infarction | diagnostic | IMI → MI | 383 |
| `LAO/LAE` | Left atrial overload or enlargement | diagnostic | LAO/LAE → HYP | 341 |
| `AMI` | Anterior myocardial infarction | diagnostic | AMI → MI | 282 |
| `ALMI` | Anterolateral myocardial infarction | diagnostic | AMI → MI | 232 |
| `ISCIN` | Ischemic finding in inferior leads | diagnostic | ISCI → STTC | 175 |
| `INJAS` | Anteroseptal subendocardial injury finding | diagnostic | AMI → MI | 171 |
| `LMI` | Lateral myocardial infarction | diagnostic | LMI → MI | 161 |
| `ISCIL` | Ischemic finding in inferolateral leads | diagnostic | ISCI → STTC | 143 |
| `LPFB` | Left posterior fascicular block | diagnostic | LAFB/LPFB → CD | 141 |
| `ISCAS` | Ischemic finding in anteroseptal leads | diagnostic | ISCA → STTC | 135 |
| `INJAL` | Anterolateral subendocardial injury finding | diagnostic | AMI → MI | 116 |
| `ISCLA` | Ischemic finding in lateral leads | diagnostic | ISCA → STTC | 113 |
| `RVH` | Right ventricular hypertrophy | diagnostic | RVH → HYP | 102 |
| `ANEUR` | ST–T changes consistent with ventricular aneurysm | diagnostic | STTC → STTC | 84 |
| `RAO/RAE` | Right atrial overload or enlargement | diagnostic | RAO/RAE → HYP | 79 |
| `EL` | Changes suggestive of electrolyte disturbance or drug effect | diagnostic | STTC → STTC | 77 |
| `WPW` | Wolff–Parkinson–White syndrome under the source code | diagnostic | WPW → CD | 64 |
| `ILBBB` | Incomplete left bundle branch block | diagnostic | ILBBB → CD | 62 |
| `IPLMI` | Inferoposterolateral myocardial infarction | diagnostic | IMI → MI | 41 |
| `ISCAN` | Ischemic finding in anterior leads | diagnostic | ISCA → STTC | 35 |
| `IPMI` | Inferoposterior myocardial infarction | diagnostic | IMI → MI | 26 |
| `SEHYP` | Interventricular septal hypertrophy | diagnostic | SEHYP → HYP | 24 |
| `INJIN` | Inferior subendocardial injury finding | diagnostic | IMI → MI | 14 |
| `INJLA` | Lateral subendocardial injury finding | diagnostic | AMI → MI | 13 |
| `PMI` | Posterior myocardial infarction | diagnostic | PMI → MI | 13 |
| `3AVB` | Third-degree atrioventricular block | diagnostic | _AVB → CD | 12 |
| `INJIL` | Inferolateral subendocardial injury finding | diagnostic | IMI → MI | 11 |
| `2AVB` | Second-degree atrioventricular block | diagnostic | _AVB → CD | 12 |
| `ABQRS` | Abnormal QRS complex | form | — | 2,683 |
| `PVC` | Premature ventricular contraction | form | — | 915 |
| `STD_` | Nonspecific ST depression | form | — | 807 |
| `VCLVH` | QRS voltage meets criteria suggestive of left ventricular hypertrophy | form | — | 701 |
| `QWAVE` | Q wave present | form | — | 438 |
| `LOWT` | Low-amplitude T wave | form | — | 350 |
| `NT_` | Nonspecific T-wave changes | form | — | 340 |
| `PAC` | Premature atrial contraction | form | — | 318 |
| `LPR` | Prolonged PR interval | form | — | 272 |
| `INVT` | Inverted T wave | form | — | 235 |
| `LVOLT` | Low QRS voltage in limb and chest leads | form | — | 145 |
| `HVOLT` | High QRS voltage | form | — | 49 |
| `TAB_` | T-wave abnormality | form | — | 28 |
| `STE_` | Nonspecific ST elevation | form | — | 22 |
| `PRC(S)` | Premature complex or beat of unspecified origin | form | — | 8 |
| `SR` | Sinus rhythm | rhythm | — | 13,404 |
| `AFIB` | Atrial fibrillation | rhythm | — | 1,211 |
| `STACH` | Sinus tachycardia | rhythm | — | 661 |
| `SARRH` | Sinus arrhythmia | rhythm | — | 618 |
| `SBRAD` | Sinus bradycardia | rhythm | — | 509 |
| `PACE` | Paced rhythm with reported normal pacemaker function | rhythm | — | 237 |
| `SVARR` | Supraventricular arrhythmia | rhythm | — | 128 |
| `BIGU` | Bigeminy of unspecified origin | rhythm | — | 66 |
| `AFLT` | Atrial flutter | rhythm | — | 59 |
| `SVTAC` | Supraventricular tachycardia | rhythm | — | 21 |
| `PSVT` | Paroxysmal supraventricular tachycardia | rhythm | — | 19 |
| `TRIGU` | Trigeminy of unspecified origin | rhythm | — | 16 |

The counts include train ECGs where the code is present, including likelihood 0, out of 17,418 ECGs. One ECG can contribute to several rows. See the cross-checked code dictionary for complete meanings, examples, limitations, and medical sources. [PTB-XL code dictionary](D:/DA-Project/outputs/refactor/baseline/files/docs/label_dictionary.md)

<a id="bang-chi-tiet-1"></a>
### Table 1 — QRS detection counts by lead and detector

| dataset | split | algorithm | lead | n_lead_runs | zero_qrs | one_to_three_qrs | median_n_qrs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | XQRS | I | 17418 | 593 | 62 | 11 |
| ptbxl | train | GQRS | I | 17418 | 24 | 37 | 10 |
| ptbxl | train | XQRS | II | 17418 | 655 | 71 | 11 |
| ptbxl | train | GQRS | II | 17418 | 34 | 85 | 10 |
| ptbxl | train | XQRS | III | 17418 | 1836 | 235 | 11 |
| ptbxl | train | GQRS | III | 17418 | 282 | 425 | 10 |
| ptbxl | train | XQRS | AVR | 17418 | 707 | 59 | 11 |
| ptbxl | train | GQRS | AVR | 17418 | 31 | 54 | 10 |
| ptbxl | train | XQRS | AVL | 17418 | 2417 | 209 | 11 |
| ptbxl | train | GQRS | AVL | 17418 | 455 | 397 | 10 |
| ptbxl | train | XQRS | AVF | 17418 | 2558 | 215 | 11 |
| ptbxl | train | GQRS | AVF | 17418 | 373 | 429 | 10 |
| ptbxl | train | XQRS | V1 | 17418 | 347 | 42 | 11 |
| ptbxl | train | GQRS | V1 | 17418 | 12 | 40 | 10 |
| ptbxl | train | XQRS | V2 | 17418 | 43 | 9 | 11 |
| ptbxl | train | GQRS | V2 | 17418 | 2 | 6 | 10 |
| ptbxl | train | XQRS | V3 | 17418 | 37 | 11 | 11 |
| ptbxl | train | GQRS | V3 | 17418 | 1 | 6 | 10 |
| ptbxl | train | XQRS | V4 | 17418 | 63 | 8 | 11 |
| ptbxl | train | GQRS | V4 | 17418 | 0 | 5 | 10 |
| ptbxl | train | XQRS | V5 | 17418 | 125 | 21 | 11 |
| ptbxl | train | GQRS | V5 | 17418 | 9 | 6 | 10 |
| ptbxl | train | XQRS | V6 | 17418 | 257 | 36 | 11 |
| ptbxl | train | GQRS | V6 | 17418 | 8 | 17 | 10 |
| ptbxl | validation | XQRS | I | 2183 | 67 | 11 | 11 |
| ptbxl | validation | GQRS | I | 2183 | 0 | 6 | 10 |
| ptbxl | validation | XQRS | II | 2183 | 66 | 9 | 11 |
| ptbxl | validation | GQRS | II | 2183 | 3 | 10 | 10 |
| ptbxl | validation | XQRS | III | 2183 | 245 | 37 | 11 |
| ptbxl | validation | GQRS | III | 2183 | 36 | 57 | 10 |
| ptbxl | validation | XQRS | AVR | 2183 | 89 | 13 | 11 |
| ptbxl | validation | GQRS | AVR | 2183 | 3 | 8 | 10 |
| ptbxl | validation | XQRS | AVL | 2183 | 317 | 21 | 11 |
| ptbxl | validation | GQRS | AVL | 2183 | 57 | 52 | 10 |
| ptbxl | validation | XQRS | AVF | 2183 | 313 | 30 | 11 |
| ptbxl | validation | GQRS | AVF | 2183 | 48 | 62 | 10 |
| ptbxl | validation | XQRS | V1 | 2183 | 60 | 5 | 11 |
| ptbxl | validation | GQRS | V1 | 2183 | 4 | 5 | 10 |
| ptbxl | validation | XQRS | V2 | 2183 | 7 | 0 | 12 |
| ptbxl | validation | GQRS | V2 | 2183 | 1 | 1 | 10 |
| ptbxl | validation | XQRS | V3 | 2183 | 4 | 1 | 12 |
| ptbxl | validation | GQRS | V3 | 2183 | 0 | 1 | 10 |
| ptbxl | validation | XQRS | V4 | 2183 | 10 | 1 | 12 |
| ptbxl | validation | GQRS | V4 | 2183 | 1 | 0 | 10 |
| ptbxl | validation | XQRS | V5 | 2183 | 26 | 2 | 11 |
| ptbxl | validation | GQRS | V5 | 2183 | 1 | 3 | 10 |
| ptbxl | validation | XQRS | V6 | 2183 | 40 | 4 | 11 |
| ptbxl | validation | GQRS | V6 | 2183 | 2 | 3 | 10 |
| ptbxl | test | XQRS | I | 2198 | 87 | 9 | 11 |
| ptbxl | test | GQRS | I | 2198 | 2 | 8 | 10 |
| ptbxl | test | XQRS | II | 2198 | 84 | 12 | 11 |
| ptbxl | test | GQRS | II | 2198 | 2 | 18 | 10 |
| ptbxl | test | XQRS | III | 2198 | 227 | 28 | 11 |
| ptbxl | test | GQRS | III | 2198 | 30 | 62 | 10 |
| ptbxl | test | XQRS | AVR | 2198 | 83 | 7 | 11 |
| ptbxl | test | GQRS | AVR | 2198 | 4 | 5 | 10 |
| ptbxl | test | XQRS | AVL | 2198 | 308 | 32 | 11 |
| ptbxl | test | GQRS | AVL | 2198 | 64 | 56 | 10 |
| ptbxl | test | XQRS | AVF | 2198 | 333 | 20 | 11 |
| ptbxl | test | GQRS | AVF | 2198 | 57 | 60 | 10 |
| ptbxl | test | XQRS | V1 | 2198 | 40 | 3 | 11 |
| ptbxl | test | GQRS | V1 | 2198 | 1 | 5 | 10 |
| ptbxl | test | XQRS | V2 | 2198 | 6 | 2 | 12 |
| ptbxl | test | GQRS | V2 | 2198 | 0 | 0 | 10 |
| ptbxl | test | XQRS | V3 | 2198 | 4 | 5 | 12 |
| ptbxl | test | GQRS | V3 | 2198 | 0 | 0 | 10 |
| ptbxl | test | XQRS | V4 | 2198 | 11 | 1 | 12 |
| ptbxl | test | GQRS | V4 | 2198 | 0 | 1 | 10 |
| ptbxl | test | XQRS | V5 | 2198 | 18 | 2 | 11 |
| ptbxl | test | GQRS | V5 | 2198 | 0 | 1 | 10 |
| ptbxl | test | XQRS | V6 | 2198 | 38 | 6 | 11 |
| ptbxl | test | GQRS | V6 | 2198 | 1 | 3 | 10 |

<a id="bang-chi-tiet-2"></a>
### Table 2 — QRS detector agreement by region and tolerance

| dataset | split | region | tolerance_ms | lead | n_finite | median | q25 | q75 | minimum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | full | 50 | II | 17384 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | train | full | 100 | II | 17384 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | train | full | 150 | II | 17384 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | train | central | 50 | II | 17384 | 0.96 | 0.9412 | 1 | 0 |
| ptbxl | train | central | 100 | II | 17384 | 0.96 | 0.9474 | 1 | 0 |
| ptbxl | train | central | 150 | II | 17384 | 0.96 | 0.9474 | 1 | 0 |
| ptbxl | validation | full | 50 | II | 2180 | 0.9524 | 0.9375 | 0.96 | 0 |
| ptbxl | validation | full | 100 | II | 2180 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | validation | full | 150 | II | 2180 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | validation | central | 50 | II | 2180 | 0.9583 | 0.9466 | 1 | 0 |
| ptbxl | validation | central | 100 | II | 2180 | 0.96 | 0.9474 | 1 | 0 |
| ptbxl | validation | central | 150 | II | 2180 | 0.96 | 0.9474 | 1 | 0 |
| ptbxl | test | full | 50 | II | 2196 | 0.9524 | 0.9333 | 0.9565 | 0 |
| ptbxl | test | full | 100 | II | 2196 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | test | full | 150 | II | 2196 | 0.9524 | 0.9412 | 0.96 | 0 |
| ptbxl | test | central | 50 | II | 2196 | 0.9565 | 0.9412 | 1 | 0 |
| ptbxl | test | central | 100 | II | 2196 | 0.96 | 0.9474 | 1 | 0 |
| ptbxl | test | central | 150 | II | 2196 | 0.96 | 0.9474 | 1 | 0 |

<a id="bang-chi-tiet-3"></a>
### Table 3 — Delineation eligibility by method and status

| dataset | split | stage | method_or_algorithm | path | status | lead_runs | n_ecg_with_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | detector_status | XQRS | automatic | complete | 209016 | 17418 |
| ptbxl | train | detector_status | GQRS | automatic | complete | 209016 | 17418 |
| ptbxl | train | delineation_status | dwt | automatic | complete | 198400 | 17418 |
| ptbxl | train | delineation_status | prominence | automatic | complete | 198677 | 17418 |
| ptbxl | train | delineation_status | dwt | automatic | not_applicable | 10616 | 7558 |
| ptbxl | train | delineation_status | prominence | automatic | not_applicable | 10339 | 7417 |
| ptbxl | validation | detector_status | XQRS | automatic | complete | 26196 | 2183 |
| ptbxl | validation | detector_status | GQRS | automatic | complete | 26196 | 2183 |
| ptbxl | validation | delineation_status | dwt | automatic | complete | 24818 | 2183 |
| ptbxl | validation | delineation_status | prominence | automatic | complete | 24862 | 2183 |
| ptbxl | validation | delineation_status | dwt | automatic | not_applicable | 1378 | 950 |
| ptbxl | validation | delineation_status | prominence | automatic | not_applicable | 1334 | 922 |
| ptbxl | test | detector_status | XQRS | automatic | complete | 26376 | 2198 |
| ptbxl | test | detector_status | GQRS | automatic | complete | 26376 | 2198 |
| ptbxl | test | delineation_status | dwt | automatic | complete | 25010 | 2198 |
| ptbxl | test | delineation_status | prominence | automatic | complete | 25058 | 2198 |
| ptbxl | test | delineation_status | dwt | automatic | not_applicable | 1366 | 967 |
| ptbxl | test | delineation_status | prominence | automatic | not_applicable | 1318 | 941 |
| ludb | benchmark | detector_status | XQRS | automatic | complete | 2400 | 200 |
| ludb | benchmark | detector_status | GQRS | automatic | complete | 2400 | 200 |
| ludb | benchmark | delineation_status | dwt | automatic | complete | 2224 | 197 |
| ludb | benchmark | delineation_status | prominence | automatic | complete | 2229 | 197 |
| ludb | benchmark | delineation_status | dwt | reference_anchor | complete | 2400 | 200 |
| ludb | benchmark | delineation_status | prominence | reference_anchor | complete | 2400 | 200 |
| ludb | benchmark | delineation_status | dwt | automatic | not_applicable | 176 | 44 |
| ludb | benchmark | delineation_status | prominence | automatic | not_applicable | 171 | 42 |

<a id="bang-chi-tiet-4"></a>
### Table 4 — ECGs with interval estimates

| dataset | split | measure | n_ecg | ecg_with_dwt | ecg_with_prominence | ecg_without_either |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | PR | 17418 | 17418 | 17418 | 0 |
| ptbxl | train | QRS | 17418 | 17417 | 17418 | 0 |
| ptbxl | train | QT | 17418 | 17416 | 17418 | 0 |
| ptbxl | train | P_duration | 17418 | 17418 | 17418 | 0 |
| ptbxl | train | T_duration | 17418 | 17418 | 17418 | 0 |
| ptbxl | validation | PR | 2183 | 2183 | 2183 | 0 |
| ptbxl | validation | QRS | 2183 | 2183 | 2183 | 0 |
| ptbxl | validation | QT | 2183 | 2183 | 2182 | 0 |
| ptbxl | validation | P_duration | 2183 | 2183 | 2183 | 0 |
| ptbxl | validation | T_duration | 2183 | 2183 | 2182 | 0 |
| ptbxl | test | PR | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | QRS | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | QT | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | P_duration | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | T_duration | 2198 | 2198 | 2198 | 0 |
| ludb | benchmark | PR | 200 | 197 | 197 | 3 |
| ludb | benchmark | QRS | 200 | 197 | 197 | 3 |
| ludb | benchmark | QT | 200 | 197 | 197 | 3 |
| ludb | benchmark | P_duration | 200 | 197 | 197 | 3 |
| ludb | benchmark | T_duration | 200 | 197 | 197 | 3 |

<a id="bang-chi-tiet-5"></a>
### Table 5 — Train interval missingness reasons

| dataset | split | method | path | measure | reason | n_rows |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | dwt | automatic | PR | related_landmark_conflict | 496533 |
| ptbxl | train | dwt | automatic | PR | required_landmark_missing | 434543 |
| ptbxl | train | dwt | automatic | PR | ambiguous_relevant_mapping | 4943 |
| ptbxl | train | dwt | automatic | QRS | required_landmark_missing | 568876 |
| ptbxl | train | dwt | automatic | QT | required_landmark_missing | 557457 |
| ptbxl | train | dwt | automatic | QT | related_landmark_conflict | 112605 |
| ptbxl | train | dwt | automatic | QT | ambiguous_relevant_mapping | 42126 |
| ptbxl | train | dwt | automatic | P_duration | required_landmark_missing | 90610 |
| ptbxl | train | dwt | automatic | P_duration | ambiguous_relevant_mapping | 3509 |
| ptbxl | train | dwt | automatic | T_duration | required_landmark_missing | 224245 |
| ptbxl | train | dwt | automatic | T_duration | ambiguous_relevant_mapping | 40481 |
| ptbxl | train | prominence | automatic | PR | related_landmark_conflict | 289294 |
| ptbxl | train | prominence | automatic | PR | ambiguous_relevant_mapping | 97545 |
| ptbxl | train | prominence | automatic | PR | zero_duration_unresolved | 36277 |
| ptbxl | train | prominence | automatic | QRS | ambiguous_relevant_mapping | 418087 |
| ptbxl | train | prominence | automatic | QT | ambiguous_relevant_mapping | 418087 |
| ptbxl | train | prominence | automatic | QT | required_landmark_missing | 70197 |
| ptbxl | train | prominence | automatic | P_duration | ambiguous_relevant_mapping | 24851 |
| ptbxl | train | prominence | automatic | T_duration | required_landmark_missing | 93910 |
| ptbxl | train | prominence | automatic | PR | required_landmark_missing | 1294 |
| ptbxl | train | prominence | automatic | P_duration | required_landmark_missing | 1361 |
| ptbxl | train | dwt | automatic | QRS | ambiguous_relevant_mapping | 1710 |
| ptbxl | train | prominence | automatic | PR | endpoint_order_invalid | 32 |
| ptbxl | train | prominence | automatic | QT | related_landmark_conflict | 16 |
| ptbxl | train | prominence | automatic | QRS | required_landmark_missing | 1 |

<a id="bang-chi-tiet-6"></a>
### Table 6 — Validation interval missingness reasons

| dataset | split | method | path | measure | reason | n_rows |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | validation | dwt | automatic | PR | required_landmark_missing | 52373 |
| ptbxl | validation | dwt | automatic | PR | related_landmark_conflict | 61428 |
| ptbxl | validation | dwt | automatic | PR | ambiguous_relevant_mapping | 590 |
| ptbxl | validation | dwt | automatic | QRS | required_landmark_missing | 68313 |
| ptbxl | validation | dwt | automatic | QT | required_landmark_missing | 66953 |
| ptbxl | validation | dwt | automatic | QT | related_landmark_conflict | 13450 |
| ptbxl | validation | dwt | automatic | QT | ambiguous_relevant_mapping | 5376 |
| ptbxl | validation | dwt | automatic | P_duration | required_landmark_missing | 10538 |
| ptbxl | validation | dwt | automatic | P_duration | ambiguous_relevant_mapping | 450 |
| ptbxl | validation | dwt | automatic | T_duration | required_landmark_missing | 26470 |
| ptbxl | validation | dwt | automatic | T_duration | ambiguous_relevant_mapping | 5225 |
| ptbxl | validation | prominence | automatic | PR | related_landmark_conflict | 36542 |
| ptbxl | validation | prominence | automatic | PR | ambiguous_relevant_mapping | 12714 |
| ptbxl | validation | prominence | automatic | PR | zero_duration_unresolved | 4485 |
| ptbxl | validation | prominence | automatic | PR | required_landmark_missing | 111 |
| ptbxl | validation | prominence | automatic | QRS | ambiguous_relevant_mapping | 53541 |
| ptbxl | validation | prominence | automatic | QT | ambiguous_relevant_mapping | 53541 |
| ptbxl | validation | prominence | automatic | QT | required_landmark_missing | 8303 |
| ptbxl | validation | prominence | automatic | P_duration | ambiguous_relevant_mapping | 3092 |
| ptbxl | validation | prominence | automatic | P_duration | required_landmark_missing | 119 |
| ptbxl | validation | prominence | automatic | T_duration | required_landmark_missing | 11373 |
| ptbxl | validation | dwt | automatic | QRS | ambiguous_relevant_mapping | 155 |
| ptbxl | validation | prominence | automatic | PR | endpoint_order_invalid | 4 |
| ptbxl | validation | prominence | automatic | QT | related_landmark_conflict | 4 |

<a id="bang-chi-tiet-7"></a>
### Table 7 — Test interval missingness reasons

| dataset | split | method | path | measure | reason | n_rows |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | test | dwt | automatic | PR | related_landmark_conflict | 62431 |
| ptbxl | test | dwt | automatic | PR | required_landmark_missing | 52616 |
| ptbxl | test | dwt | automatic | PR | ambiguous_relevant_mapping | 577 |
| ptbxl | test | dwt | automatic | QRS | required_landmark_missing | 69312 |
| ptbxl | test | dwt | automatic | QT | required_landmark_missing | 68083 |
| ptbxl | test | dwt | automatic | QT | related_landmark_conflict | 13468 |
| ptbxl | test | dwt | automatic | QT | ambiguous_relevant_mapping | 5126 |
| ptbxl | test | dwt | automatic | P_duration | required_landmark_missing | 11311 |
| ptbxl | test | dwt | automatic | P_duration | ambiguous_relevant_mapping | 401 |
| ptbxl | test | dwt | automatic | T_duration | required_landmark_missing | 27903 |
| ptbxl | test | dwt | automatic | T_duration | ambiguous_relevant_mapping | 4931 |
| ptbxl | test | prominence | automatic | PR | related_landmark_conflict | 37008 |
| ptbxl | test | prominence | automatic | PR | ambiguous_relevant_mapping | 11607 |
| ptbxl | test | prominence | automatic | PR | zero_duration_unresolved | 4572 |
| ptbxl | test | prominence | automatic | QRS | ambiguous_relevant_mapping | 53099 |
| ptbxl | test | prominence | automatic | QT | ambiguous_relevant_mapping | 53099 |
| ptbxl | test | prominence | automatic | QT | required_landmark_missing | 8933 |
| ptbxl | test | prominence | automatic | P_duration | ambiguous_relevant_mapping | 2922 |
| ptbxl | test | prominence | automatic | T_duration | required_landmark_missing | 12260 |
| ptbxl | test | prominence | automatic | PR | required_landmark_missing | 129 |
| ptbxl | test | prominence | automatic | P_duration | required_landmark_missing | 142 |
| ptbxl | test | dwt | automatic | QRS | ambiguous_relevant_mapping | 199 |
| ptbxl | test | prominence | automatic | PR | endpoint_order_invalid | 7 |
| ptbxl | test | prominence | automatic | QT | related_landmark_conflict | 3 |

<a id="bang-chi-tiet-8"></a>
### Table 8 — Paired method coverage for fiducial points and intervals

| split | table | status | rows |
| --- | --- | --- | --- |
| test | interval_method_comparison | both_missing | 85284 |
| test | interval_method_comparison | dwt_only | 98497 |
| test | interval_method_comparison | paired | 1070305 |
| test | interval_method_comparison | prominence_only | 231794 |
| test | landmark_method_comparison | both_missing | 22806 |
| test | landmark_method_comparison | dwt_only | 70333 |
| test | landmark_method_comparison | paired | 2631798 |
| test | landmark_method_comparison | prominence_only | 246823 |
| train | interval_method_comparison | both_missing | 687856 |
| train | interval_method_comparison | dwt_only | 763096 |
| train | interval_method_comparison | paired | 8427526 |
| train | interval_method_comparison | prominence_only | 1893937 |
| train | landmark_method_comparison | both_missing | 176946 |
| train | landmark_method_comparison | dwt_only | 550875 |
| train | landmark_method_comparison | paired | 20799639 |
| train | landmark_method_comparison | prominence_only | 2017370 |
| validation | interval_method_comparison | both_missing | 85783 |
| validation | interval_method_comparison | dwt_only | 98046 |
| validation | interval_method_comparison | paired | 1065113 |
| validation | interval_method_comparison | prominence_only | 226198 |
| validation | landmark_method_comparison | both_missing | 21605 |
| validation | landmark_method_comparison | dwt_only | 69412 |
| validation | landmark_method_comparison | paired | 2618742 |
| validation | landmark_method_comparison | prominence_only | 240521 |

<a id="bang-chi-tiet-9"></a>
### Table 9 — LUDB interval and fiducial point errors

| method | path | measure | n_reference | n_paired | n_reference_missing_prediction | signed_median_ms | abs_median_ms | abs_q95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dwt | automatic | ECG_P_Offsets | 16794 | 16088 | 706 | -24 | 27 | 122 |
| dwt | automatic | ECG_P_Onsets | 16794 | 16080 | 714 | 4 | 20 | 88 |
| dwt | automatic | ECG_P_Peaks | 16795 | 16090 | 705 | 0 | 4 | 102 |
| dwt | automatic | ECG_R_Offsets | 21843 | 19242 | 2601 | -6 | 8 | 48 |
| dwt | automatic | ECG_R_Onsets | 21843 | 17886 | 3957 | -4 | 10 | 126 |
| dwt | automatic | ECG_T_Offsets | 19648 | 17288 | 2360 | -22 | 26 | 260 |
| dwt | automatic | ECG_T_Onsets | 19648 | 17124 | 2524 | 28 | 56 | 160 |
| dwt | automatic | ECG_T_Peaks | 19649 | 17291 | 2358 | -2 | 4 | 204 |
| dwt | reference_anchor | ECG_P_Offsets | 16794 | 16743 | 51 | -30 | 32 | 132 |
| dwt | reference_anchor | ECG_P_Onsets | 16794 | 16732 | 62 | 4 | 22 | 102 |
| dwt | reference_anchor | ECG_P_Peaks | 16795 | 16744 | 51 | 0 | 4 | 112 |
| dwt | reference_anchor | ECG_R_Offsets | 21843 | 20925 | 918 | -4 | 8 | 54 |
| dwt | reference_anchor | ECG_R_Onsets | 21843 | 20955 | 888 | -2 | 8 | 94 |
| dwt | reference_anchor | ECG_T_Offsets | 19648 | 18895 | 753 | -24 | 28 | 270 |
| dwt | reference_anchor | ECG_T_Onsets | 19648 | 18892 | 756 | 26 | 58 | 174 |
| dwt | reference_anchor | ECG_T_Peaks | 19649 | 18898 | 751 | -2 | 4 | 212 |
| prominence | automatic | ECG_P_Offsets | 16794 | 15874 | 920 | 4 | 14 | 142 |
| prominence | automatic | ECG_P_Onsets | 16794 | 16119 | 675 | 10 | 16 | 176 |
| prominence | automatic | ECG_P_Peaks | 16795 | 16120 | 675 | 4 | 6 | 162 |
| prominence | automatic | ECG_R_Offsets | 21843 | 17606 | 4237 | -22 | 22 | 56 |
| prominence | automatic | ECG_R_Onsets | 21843 | 19501 | 2342 | 16 | 16 | 50 |
| prominence | automatic | ECG_T_Offsets | 19648 | 17910 | 1738 | 10 | 14 | 80 |
| prominence | automatic | ECG_T_Onsets | 19648 | 17910 | 1738 | 6 | 18 | 98 |
| prominence | automatic | ECG_T_Peaks | 19649 | 17910 | 1739 | 2 | 4 | 86 |
| prominence | reference_anchor | ECG_P_Offsets | 16794 | 16691 | 103 | 2 | 12 | 126 |
| prominence | reference_anchor | ECG_P_Onsets | 16794 | 16790 | 4 | 6 | 12 | 168 |
| prominence | reference_anchor | ECG_P_Peaks | 16795 | 16791 | 4 | 4 | 6 | 146 |
| prominence | reference_anchor | ECG_R_Offsets | 21843 | 21811 | 32 | -24 | 24 | 58 |
| prominence | reference_anchor | ECG_R_Onsets | 21843 | 21832 | 11 | 10 | 12 | 38 |
| prominence | reference_anchor | ECG_T_Offsets | 19648 | 19515 | 133 | 8 | 14 | 84 |
| prominence | reference_anchor | ECG_T_Onsets | 19648 | 19515 | 133 | 4 | 18 | 98 |
| prominence | reference_anchor | ECG_T_Peaks | 19649 | 19516 | 133 | 2 | 4 | 88 |
| dwt | automatic | P_duration | 16794 | 16079 | 715 | -36 | 36 | 86 |
| dwt | automatic | T_duration | 19648 | 17119 | 2529 | -70 | 72 | 158 |
| dwt | reference_anchor | P_duration | 16794 | 16732 | 62 | -38 | 38 | 88 |
| dwt | reference_anchor | T_duration | 19648 | 18887 | 761 | -72 | 72 | 160 |
| prominence | automatic | P_duration | 16794 | 15874 | 920 | -14 | 16 | 72 |
| prominence | automatic | T_duration | 19648 | 17910 | 1738 | 2 | 20 | 70 |
| prominence | reference_anchor | P_duration | 16794 | 16691 | 103 | -10 | 16 | 72 |
| prominence | reference_anchor | T_duration | 19648 | 19515 | 133 | 2 | 20 | 70 |
