# Member Contributions

In *Explainable Multi-Label ECG Classification on PTB-XL*, we trained a ResNet1D model to classify 100 Hz, 12-lead ECGs across five diagnostic superclasses (NORM, MI, STTC, CD, and HYP). We mapped Integrated Gradients explanations in an attribution atlas and assessed them with window occlusion, a sanity check, and a noise stress test. We presented the evidence in a Streamlit viewer and reported our findings in a paper in English and Vietnamese.

## Team

| No. | Full name | Student ID | Role | Main area | Share |
| --- | --- | --- | --- | --- | --- |
| 1 | Đoàn Hữu Bằng | ITDSIU24005 | Project Manager | Data processing | 20% |
| 2 | Ngô Đức Anh | ITDSIU24003 | Team Lead | ML research | 20% |
| 3 | Trần Nam Anh | ITDSIU23030 | ML Research and Implementation Lead | Main ML research and implementation | 20% |
| 4 | Nguyễn Vũ Thuần | ITDSIU24050 | ML Researcher | ML research | 20% |
| 5 | Lê Hoàng Phúc | ITDSIU24038 | XAI and EDA Researcher | Explainability ideas and exploratory data analysis | 20% |

We agreed on an equal split of 20% per member, for a total of 100%.

## How we shared the work

Each member owned one main area and contributed to every phase. The owner guided the work in that area, worked with teammates, and took responsibility for the result. We met regularly to discuss progress. We reviewed each other's work and made decisions together.

## Individual contributions

### Đoàn Hữu Bằng

**Role:** Project Manager

**Owned area:**

- Planned the project timeline, divided tasks, and tracked progress.
- Built the first PTB-XL preprocessing notebooks on Kaggle and produced the first processed datasets.
- Coordinated work on metadata, diagnostic labels, dataset splits, and signal checks (`scripts/`, `src/ecgxai/data/`).
- Analyzed ECG metadata in `notebooks/01_metadata_eda.ipynb` and documented the findings in `docs/eda/metadata_report.md`.
- Kept the repository structure organized as the team added code and reports.

**Shared work:**

- Helped the team record its data processing decisions in `docs/DATA_DECISIONS.md`.
- Coordinated the team's paper writing and drafted text with the other authors.
- Reviewed teammates' work against the agreed data processing decisions.
- Co-led the preparation of the presentation with Ngô Đức Anh.

### Ngô Đức Anh

**Role:** Team Lead

**Owned area:**

- Led the choice of topic and the preparation of the project proposal (`docs/PROJECT_PROPOSAL.md`).
- Researched PTB-XL benchmark papers and baseline models (`docs/references/`).
- Implemented the first label mapper and data preparation scripts in the early project structure.
- Set the research direction with the team and led its code review and testing practices (`CONTRIBUTING.md`, `tests/`).

**Shared work:**

- Discussed model design choices with the other researchers.
- Helped the team interpret the evaluation results.
- Co-led the preparation of the presentation with Đoàn Hữu Bằng, with contributions from all members.

### Trần Nam Anh

**Role:** ML Research and Implementation Lead

**Owned area:**

- Implemented pipeline stages 00–13, from data download through the noise stress test (`scripts/`, `src/`).
- Designed and trained the ResNet1D model and implemented class-specific threshold selection.
- Implemented Integrated Gradients, the attribution atlas, window occlusion, the sanity check, and the noise stress test.
- Built the Streamlit evidence viewer to show predictions and window evidence for an individual ECG (`app/`).

**Shared work:**

- Wrote substantial portions of the English and Vietnamese paper with the team (`docs/PAPER.md`, `docs/PAPER.vi.md`).
- Set up continuous integration for the team's code (`.github/`).
- Helped teammates use the pipeline in their own areas of work.

### Nguyễn Vũ Thuần

**Role:** ML Researcher

**Owned area:**

- Led the literature review on deep learning for ECG classification and methods for evaluating explanations.
- Compared model architectures and training settings with the team before it chose ResNet1D.
- Led evaluation planning and guided the team's interpretation of per-class metrics and thresholds (`docs/RESULTS.md`).
- Compared the results with published PTB-XL benchmarks (`docs/references/`).

**Shared work:**

- Contributed to discussions about the model design.
- Helped run tests with the implementation team.
- Co-wrote the results and discussion sections of the paper.
- Helped prepare the evaluation findings for the presentation.

### Lê Hoàng Phúc

**Role:** XAI and EDA Researcher

**Owned area:**

- Proposed summarizing attributions by ECG lead and heartbeat window (`scripts/10_attribution_atlas.py`).
- Proposed window occlusion to test whether highlighted windows affected predictions and a sanity check for the explanations.
- Led exploratory data analysis and wrote the findings and data preparation roadmap (`docs/eda/EDA_FINDINGS.md`, `docs/eda/DATA_PREPARATION_ROADMAP.md`).
- Helped design the atlas and viewer layouts so readers could locate evidence by lead and window (`app/`).

**Shared work:**

- Helped check the processed data with the data processing team.
- Contributed the exploratory data analysis sections of the paper.
- Helped present the exploratory findings and explainability methods.

## Contribution matrix

| Project phase | Bằng | Đức Anh | Nam Anh | Thuần | Phúc |
| --- | --- | --- | --- | --- | --- |
| Topic and proposal | Contributor | Lead | Contributor | Contributor | Contributor |
| Literature review | Contributor | Contributor | Contributor | Lead | Contributor |
| Data download and processing | Lead | Contributor | Contributor | Contributor | Contributor |
| Exploratory data analysis | Contributor | Contributor | Contributor | Contributor | Lead |
| Model design and training | Contributor | Contributor | Lead | Contributor | Contributor |
| Evaluation | Contributor | Contributor | Contributor | Lead | Contributor |
| Explainability (XAI) methods | Contributor | Contributor | Contributor | Contributor | Lead |
| Evidence viewer app | Contributor | Contributor | Lead | Contributor | Contributor |
| Testing and code review | Contributor | Lead | Contributor | Contributor | Contributor |
| Paper and report writing | Lead | Contributor | Contributor | Contributor | Contributor |
| Presentation | Lead | Lead | Contributor | Contributor | Contributor |

“Lead” means the member planned the phase and checked its result, and every member contributed to every phase.

## Agreement

All members have read this statement and agree with it.

| Full name | Student ID | Signature | Date |
| --- | --- | --- | --- |
| Đoàn Hữu Bằng | ITDSIU24005 | | |
| Ngô Đức Anh | ITDSIU24003 | | |
| Trần Nam Anh | ITDSIU23030 | | |
| Nguyễn Vũ Thuần | ITDSIU24050 | | |
| Lê Hoàng Phúc | ITDSIU24038 | | |
