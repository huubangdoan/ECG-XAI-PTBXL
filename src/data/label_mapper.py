"""
Label Mapper module for PTB-XL ECG dataset.
Maps SCP-ECG diagnostic statements to 5 diagnostic superclasses:
NORM (Normal), MI (Myocardial Infarction), STTC (ST/T Changes),
CD (Conduction Disturbance), HYP (Hypertrophy).
"""

import ast
from typing import Dict, List, Optional, Tuple, Set
import numpy as np
import pandas as pd

# The 5 standard PTB-XL diagnostic superclasses
SUPERCLASSES: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]

# Quality flag fields annotated in PTB-XL
QUALITY_FLAG_COLUMNS: List[str] = [
    "baseline_drift",
    "static_noise",
    "burst_noise",
    "electrodes_problems",
]


def load_scp_statements(scp_statements_path: str) -> pd.DataFrame:
    """Load scp_statements.csv and ensure clean string indexing."""
    df = pd.read_csv(scp_statements_path, index_col=0)
    df.index = df.index.astype(str)
    return df


def get_diagnostic_mappings(
    scp_df: pd.DataFrame,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Extract code-to-superclass and code-to-subclass dictionaries
    for all diagnostic statements (diagnostic == 1).
    """
    diag_mask = scp_df["diagnostic"] == 1
    diag_df = scp_df[diag_mask]

    code_to_super = {
        str(k): str(v)
        for k, v in diag_df["diagnostic_class"].dropna().items()
    }
    code_to_sub = {
        str(k): str(v)
        for k, v in diag_df["diagnostic_subclass"].dropna().items()
    }
    return code_to_super, code_to_sub


def parse_scp_codes(raw_val) -> dict:
    """Safely parse scp_codes string or dict."""
    if isinstance(raw_val, dict):
        return raw_val
    if pd.isna(raw_val) or not str(raw_val).strip():
        return {}
    try:
        parsed = ast.literal_eval(str(raw_val))
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def aggregate_diagnostic_superclasses(
    scp_codes: dict,
    code_to_super: Dict[str, str],
    min_likelihood: float = 0.0,
    target_classes: Optional[List[str]] = None,
) -> List[str]:
    """
    Map an scp_codes dictionary to unique diagnostic superclasses.
    
    Args:
        scp_codes: e.g. {'NORM': 100.0, 'SR': 0.0} or {'IMI': 15.0}
        code_to_super: mapping from SCP code to superclass
        min_likelihood: minimum likelihood threshold (e.g. 0.0 or 1.0)
        target_classes: optional whitelist of superclasses (defaults to SUPERCLASSES)
    
    Returns:
        List of unique superclass strings in deterministic order.
    """
    if target_classes is None:
        target_classes = SUPERCLASSES

    classes_found: Set[str] = set()
    for code, likelihood in scp_codes.items():
        code_str = str(code)
        try:
            prob = float(likelihood)
        except (ValueError, TypeError):
            prob = 0.0

        if prob >= min_likelihood and code_str in code_to_super:
            superclass = code_to_super[code_str]
            if superclass in target_classes:
                classes_found.add(superclass)

    # Return sorted according to SUPERCLASSES canonical order
    return [c for c in target_classes if c in classes_found]


def encode_multilabel_vector(
    superclasses: List[str],
    target_classes: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Convert a list of superclasses to a binary vector of shape (num_classes,).
    """
    if target_classes is None:
        target_classes = SUPERCLASSES

    vec = np.zeros(len(target_classes), dtype=np.float32)
    for c in superclasses:
        if c in target_classes:
            vec[target_classes.index(c)] = 1.0
    return vec


def build_master_table(
    database_df: pd.DataFrame,
    scp_statements_path: str,
    min_likelihood: float = 0.0,
    target_classes: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Build the unified master metadata table for PTB-XL.
    Meets requirements for:
      - Task A1 (Tabular Track: Hữu Bằng)
      - Task B1 (Signal Track: Đức Anh)
      - Model Training and Evaluation Pipeline
    
    Columns produced include:
      - ecg_id, patient_id, age, sex, strat_fold
      - diagnostic_superclasses (list)
      - has_diagnostic (bool)
      - NORM, MI, STTC, CD, HYP (int 0/1)
      - num_superclasses (int)
      - is_multilabel (bool)
      - quality flags and has_quality_flag (bool)
      - filename_lr, filename_hr
    """
    if target_classes is None:
        target_classes = SUPERCLASSES

    df = database_df.copy()
    if "ecg_id" in df.columns:
        df = df.set_index("ecg_id")

    # Load mappings
    scp_df = load_scp_statements(scp_statements_path)
    code_to_super, _ = get_diagnostic_mappings(scp_df)

    # Parse scp_codes column
    parsed_scp = df["scp_codes"].apply(parse_scp_codes)

    # Aggregate superclasses
    superclasses_series = parsed_scp.apply(
        lambda codes: aggregate_diagnostic_superclasses(
            codes, code_to_super, min_likelihood=min_likelihood, target_classes=target_classes
        )
    )
    df["diagnostic_superclasses"] = superclasses_series
    df["has_diagnostic"] = superclasses_series.apply(lambda x: len(x) > 0)
    df["num_superclasses"] = superclasses_series.apply(len)
    df["is_multilabel"] = df["num_superclasses"] > 1

    # Create binary columns for each target superclass
    for cname in target_classes:
        df[cname] = superclasses_series.apply(lambda scs: int(cname in scs))

    # Quality flags check
    available_quality_cols = [c for c in QUALITY_FLAG_COLUMNS if c in df.columns]
    if available_quality_cols:
        # A record has a quality flag if any of these columns is non-null and not empty/false
        df["has_quality_flag"] = df[available_quality_cols].notna().any(axis=1) & (
            df[available_quality_cols] != ""
        ).any(axis=1)
    else:
        df["has_quality_flag"] = False

    return df
