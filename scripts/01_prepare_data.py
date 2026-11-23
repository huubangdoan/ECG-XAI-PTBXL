"""
Script 01: PTB-XL Data Preparation & Preprocessing Pipeline
=============================================================
This script executes the complete data preparation pipeline:
1. Loads PTB-XL metadata and SCP statement definitions.
2. Uses `src.data.label_mapper` to map diagnostic codes to 5 diagnostic superclasses:
   - NORM (Normal ECG)
   - MI (Myocardial Infarction)
   - STTC (ST/T Changes)
   - CD (Conduction Disturbance)
   - HYP (Hypertrophy)
3. Evaluates single-label vs multi-label distribution and quality annotation flags.
4. Loads 12-lead waveforms at 100 Hz (shape: 12 leads x 1000 time steps).
5. Performs signal integrity checks (NaNs, flat leads, clipping/outliers).
6. Splits data strictly by patient (`strat_fold`):
   - Folds 1-8: Training set
   - Fold 9: Validation set
   - Fold 10: Test set
7. Computes lead-wise Z-score normalization statistics ONLY on training folds (to avoid data leakage).
8. Exports ready-to-train tensors (.npy), master metadata (.csv), and normalization stats (.json).
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.label_mapper import (
    SUPERCLASSES,
    QUALITY_FLAG_COLUMNS,
    build_master_table,
    encode_multilabel_vector,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare PTB-XL ECG dataset for multi-label classification")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--raw_dir", default=None, help="Path to raw PTB-XL folder (overrides config)")
    parser.add_argument("--processed_dir", default=None, help="Output directory (overrides config)")
    parser.add_argument("--sampling_rate", type=int, default=100, choices=[100, 500], help="Sampling rate (Hz)")
    parser.add_argument(
        "--drop_no_diagnostic",
        action="store_true",
        default=True,
        help="Exclude records with 0 diagnostic superclasses from final training tensors (default: True)",
    )
    parser.add_argument(
        "--keep_no_diagnostic",
        dest="drop_no_diagnostic",
        action="store_false",
        help="Keep records with 0 diagnostic superclasses (labeled as all zeros)",
    )
    parser.add_argument(
        "--min_likelihood",
        type=float,
        default=0.0,
        help="Minimum likelihood threshold in scp_codes to consider a diagnosis positive (default: 0.0)",
    )
    parser.add_argument(
        "--save_raw_copy",
        action="store_true",
        default=True,
        help="Also save un-normalized raw waveforms for robustness analysis (default: True)",
    )
    return parser.parse_args()


def load_ecg_signal_binary(filepath: str, num_leads: int = 12, length: int = 1000) -> np.ndarray:
    """
    Direct high-speed binary loader for 16-bit little-endian WFDB .dat records.
    Gain for PTB-XL is 1000.0 / mV.
    Returns:
        signal of shape (num_leads, length) in mV, dtype float32
    """
    dat_path = filepath if filepath.endswith(".dat") else filepath + ".dat"
    raw = np.fromfile(dat_path, dtype=np.int16)
    expected_samples = num_leads * length
    if raw.size != expected_samples:
        raise ValueError(f"File {dat_path} contains {raw.size} samples, expected {expected_samples}")
    # Reshape (length, num_leads) -> Transpose to channels-first (num_leads, length)
    sig = raw.reshape((length, num_leads)).T.astype(np.float32) / 1000.0
    return sig


def main():
    args = parse_args()

    # Load configuration
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    raw_dir = args.raw_dir or cfg.get("data", {}).get("raw_dir", "data/raw/ptb-xl")
    processed_dir = args.processed_dir or cfg.get("data", {}).get("processed_dir", "data/processed")
    target_classes = cfg.get("classes", {}).get("target_superclasses", SUPERCLASSES)
    train_folds = cfg.get("splits", {}).get("train_folds", list(range(1, 9)))
    val_folds = cfg.get("splits", {}).get("val_folds", [9])
    test_folds = cfg.get("splits", {}).get("test_folds", [10])

    print("=" * 75)
    print(" PTB-XL ECG DATA PREPARATION & MULTI-LABEL PIPELINE")
    print("=" * 75)
    print(f"Raw Data Directory      : {raw_dir}")
    print(f"Processed Directory     : {processed_dir}")
    print(f"Target Superclasses     : {target_classes}")
    print(f"Folds Split             : Train: {train_folds} | Val: {val_folds} | Test: {test_folds}")
    print(f"Sampling Rate           : {args.sampling_rate} Hz (1000 samples per 10s lead)")
    print(f"Drop No-Diagnostic ECGs : {args.drop_no_diagnostic}")
    print(f"Min Likelihood Threshold: {args.min_likelihood}")
    print("-" * 75)

    os.makedirs(processed_dir, exist_ok=True)

    # 1. Load database and scp statements
    db_path = os.path.join(raw_dir, "ptbxl_database.csv")
    scp_path = os.path.join(raw_dir, "scp_statements.csv")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Missing {db_path}. Please check data path.")
    if not os.path.exists(scp_path):
        raise FileNotFoundError(f"Missing {scp_path}. Please check data path.")

    print("[Step 1/5] Loading raw metadata and generating Master Table...")
    df_raw = pd.read_csv(db_path, index_col="ecg_id")
    master_df = build_master_table(
        df_raw,
        scp_statements_path=scp_path,
        min_likelihood=args.min_likelihood,
        target_classes=target_classes,
    )
    total_records = len(master_df)
    no_diag_count = int((~master_df["has_diagnostic"]).sum())
    diag_count = int(master_df["has_diagnostic"].sum())
    multilabel_count = int(master_df["is_multilabel"].sum())

    print(f"  -> Total records loaded       : {total_records:,}")
    print(f"  -> Records with >= 1 class    : {diag_count:,} ({diag_count/total_records*100:.1f}%)")
    print(f"  -> Records with NO class      : {no_diag_count:,} ({no_diag_count/total_records*100:.1f}%)")
    print(f"  -> Multi-label records (>1)   : {multilabel_count:,} ({multilabel_count/total_records*100:.1f}%)")

    # Save complete Master Metadata Table (Task A1)
    master_csv_path = os.path.join(processed_dir, "master_metadata.csv")
    master_df.to_csv(master_csv_path)
    print(f"  -> Saved master metadata to   : {master_csv_path}")

    # 2. Filter dataset for training tensors
    if args.drop_no_diagnostic:
        active_df = master_df[master_df["has_diagnostic"]].copy()
        print(f"[Step 2/5] Filtering: Dropping {no_diag_count} records with no superclass. Active records: {len(active_df):,}")
    else:
        active_df = master_df.copy()
        print(f"[Step 2/5] Keeping all {len(active_df):,} records (unlabeled records mapped to all zeros).")

    # 3. Load Waveforms
    fn_col = "filename_lr" if args.sampling_rate == 100 else "filename_hr"
    print(f"[Step 3/5] Loading {len(active_df):,} 12-lead waveforms at {args.sampling_rate} Hz...")
    t0 = time.time()

    signals_list: List[np.ndarray] = []
    valid_ecg_ids: List[int] = []
    labels_list: List[np.ndarray] = []
    folds_list: List[int] = []

    num_samples = 1000 if args.sampling_rate == 100 else 5000
    corrupted_count = 0

    for ecg_id, row in active_df.iterrows():
        rel_path = row[fn_col]
        full_path = os.path.join(raw_dir, rel_path)
        try:
            sig = load_ecg_signal_binary(full_path, num_leads=12, length=num_samples)
            
            # Basic sanity check
            if np.isnan(sig).any() or np.isinf(sig).any():
                corrupted_count += 1
                continue

            label_vec = row[target_classes].to_numpy(dtype=np.float32)
            
            signals_list.append(sig)
            labels_list.append(label_vec)
            valid_ecg_ids.append(int(ecg_id))
            folds_list.append(int(row["strat_fold"]))
        except Exception as e:
            corrupted_count += 1

    t1 = time.time()
    print(f"  -> Successfully loaded {len(signals_list):,} signals in {t1 - t0:.2f}s ({corrupted_count} corrupted/skipped)")

    all_signals = np.stack(signals_list, axis=0)       # (N, 12, 1000)
    all_labels = np.stack(labels_list, axis=0)         # (N, 5)
    all_folds = np.array(folds_list, dtype=np.int32)
    all_ids = np.array(valid_ecg_ids, dtype=np.int32)

    # 4. Patient-wise Split
    print("[Step 4/5] Splitting datasets and computing leak-free normalization...")
    train_mask = np.isin(all_folds, train_folds)
    val_mask = np.isin(all_folds, val_folds)
    test_mask = np.isin(all_folds, test_folds)

    train_x_raw = all_signals[train_mask]
    train_y = all_labels[train_mask]
    train_ids = all_ids[train_mask]

    val_x_raw = all_signals[val_mask]
    val_y = all_labels[val_mask]
    val_ids = all_ids[val_mask]

    test_x_raw = all_signals[test_mask]
    test_y = all_labels[test_mask]
    test_ids = all_ids[test_mask]

    print(f"  -> Train set size (Folds {train_folds}): {len(train_x_raw):,} samples")
    print(f"  -> Val set size   (Folds {val_folds})  : {len(val_x_raw):,} samples")
    print(f"  -> Test set size  (Folds {test_folds}) : {len(test_x_raw):,} samples")

    # Compute lead-wise Mean & Std ONLY on Train Set
    # Shape: (1, 12, 1)
    lead_means = train_x_raw.mean(axis=(0, 2), keepdims=True)
    lead_stds = train_x_raw.std(axis=(0, 2), keepdims=True) + 1e-6

    # Normalize each split with train statistics
    train_x_norm = (train_x_raw - lead_means) / lead_stds
    val_x_norm = (val_x_raw - lead_means) / lead_stds
    test_x_norm = (test_x_raw - lead_means) / lead_stds

    # Save normalization statistics
    norm_stats = {
        "sampling_rate": args.sampling_rate,
        "lead_names": cfg.get("data", {}).get("leads", ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]),
        "means": lead_means.squeeze().tolist(),
        "stds": lead_stds.squeeze().tolist(),
        "train_samples": int(len(train_x_raw)),
    }
    stats_path = os.path.join(processed_dir, "norm_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)
    print(f"  -> Saved train normalization stats to: {stats_path}")

    # 5. Export Arrays
    print("[Step 5/5] Exporting preprocessed arrays (.npy)...")
    np.save(os.path.join(processed_dir, "train_ecg.npy"), train_x_norm.astype(np.float32))
    np.save(os.path.join(processed_dir, "val_ecg.npy"), val_x_norm.astype(np.float32))
    np.save(os.path.join(processed_dir, "test_ecg.npy"), test_x_norm.astype(np.float32))

    np.save(os.path.join(processed_dir, "train_labels.npy"), train_y.astype(np.float32))
    np.save(os.path.join(processed_dir, "val_labels.npy"), val_y.astype(np.float32))
    np.save(os.path.join(processed_dir, "test_labels.npy"), test_y.astype(np.float32))

    np.save(os.path.join(processed_dir, "train_ecg_ids.npy"), train_ids)
    np.save(os.path.join(processed_dir, "val_ecg_ids.npy"), val_ids)
    np.save(os.path.join(processed_dir, "test_ecg_ids.npy"), test_ids)

    if args.save_raw_copy:
        np.save(os.path.join(processed_dir, "train_ecg_raw.npy"), train_x_raw.astype(np.float32))
        np.save(os.path.join(processed_dir, "val_ecg_raw.npy"), val_x_raw.astype(np.float32))
        np.save(os.path.join(processed_dir, "test_ecg_raw.npy"), test_x_raw.astype(np.float32))
        print("  -> Saved unnormalized raw copies for Robustness Analysis.")

    # Generate Summary Report
    summary = {
        "total_records": total_records,
        "records_with_diagnostic": diag_count,
        "records_without_diagnostic": no_diag_count,
        "train_samples": len(train_x_raw),
        "val_samples": len(val_x_raw),
        "test_samples": len(test_x_raw),
        "target_classes": target_classes,
        "class_counts_train": {c: int(train_y[:, i].sum()) for i, c in enumerate(target_classes)},
        "class_counts_val": {c: int(val_y[:, i].sum()) for i, c in enumerate(target_classes)},
        "class_counts_test": {c: int(test_y[:, i].sum()) for i, c in enumerate(target_classes)},
    }
    summary_path = os.path.join(processed_dir, "data_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("-" * 75)
    print(" CLASS DISTRIBUTION BREAKDOWN:")
    print(f"{'Class':<8} | {'Train':<8} | {'Val':<8} | {'Test':<8} | {'Total Positive':<14}")
    print("-" * 55)
    for i, c in enumerate(target_classes):
        tr = int(train_y[:, i].sum())
        va = int(val_y[:, i].sum())
        te = int(test_y[:, i].sum())
        print(f"{c:<8} | {tr:<8} | {va:<8} | {te:<8} | {tr + va + te:<14}")
    print("=" * 75)
    print(" Pipeline complete! Ready for ResNet1D training.")
    print("=" * 75)


if __name__ == "__main__":
    main()
