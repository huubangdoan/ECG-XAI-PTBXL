# Explainable Multi-Label ECG Classification & Robustness Analysis

## 1. Problem Overview

This project investigates two complementary research directions using the 12-lead PTB-XL ECG dataset (100 Hz, 10-second recordings):

1. **Explainable Multi-Label ECG Abnormality Classification**:
   - Classify 12-lead ECG signals into five diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`) using **ResNet1D**.
   - Explain model decisions across leads and time steps using **Integrated Gradients (XAI)**, verified via controlled **Occlusion Tests**.
   - Provide an interactive **Streamlit dashboard** to inspect raw waveforms, prediction probabilities, and attribution heatmaps.

2. **ECG Signal Quality Assessment & Robustness Analysis**:
   - Analyze existing signal quality annotations (`baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`).
   - Quantify performance degradation, prediction stability, and attribution robustness under real-world quality variations and controlled noise injection.

---

## 2. Project Structure

```text
├── app/               # Interactive dashboard for waveform and XAI heatmap visualization
├── checkpoints/       # Saved model weights and training checkpoints (.pt, .pth)
├── configs/           # YAML configuration files for hyperparameters, paths, and split definitions
├── data/              # Raw dataset (raw/), preprocessed tensors (processed/), and interim data
├── data_analysis/     # Exploratory data analysis (EDA), notebooks, figures, tables , preprocess and process data
├── docs/              # Research reports, benchmark documentation, and reference papers
├── scripts/           # Standalone CLI scripts for data preparation, training, and evaluation
└── src/               # Core modular Python package (data loaders, model, XAI, metrics, utilities)
```
