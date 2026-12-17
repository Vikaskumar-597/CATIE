import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from config import DATASET_PATH, FEATURE_COLUMNS, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE


def _minmax(series):
    mn, mx = series.min(), series.max()
    return (series - mn) / (mx - mn) if mx > mn else pd.Series(np.zeros(len(series)), index=series.index)


def convert_unsw_nb15(df):
    """Map UNSW-NB15 raw columns to the eight CATIE feature columns."""
    out = pd.DataFrame(index=df.index)
    # login_anomaly: high packet loss or jitter suggests anomalous session
    out["login_anomaly"] = _minmax(
        pd.to_numeric(df.get("sjit", 0), errors="coerce").fillna(0) +
        pd.to_numeric(df.get("djit", 0), errors="coerce").fillna(0)
    )
    # unusual_time: proxy via connection state (REQ/CLO = incomplete = unusual)
    state = df.get("state", "").astype(str).str.upper()
    out["unusual_time"] = np.where(state.isin(["REQ", "CLO", "ECO", "ECR"]), 1.0, 0.0)
    # device_trust: inverted — high TTL variance = less trusted
    sttl = pd.to_numeric(df.get("sttl", 64), errors="coerce").fillna(64)
    out["device_trust"] = 1.0 - _minmax(sttl)
    # network_risk: normalized rate (high rate = higher risk)
    out["network_risk"] = _minmax(
        pd.to_numeric(df.get("rate", 0), errors="coerce").fillna(0)
    )
    # resource_risk: response body length or destination bytes
    out["resource_risk"] = _minmax(
        pd.to_numeric(df.get("response_body_len", 0), errors="coerce").fillna(0) +
        pd.to_numeric(df.get("dbytes", 0), errors="coerce").fillna(0)
    )
    # behavior_score: packet count asymmetry
    spkts = pd.to_numeric(df.get("spkts", 1), errors="coerce").fillna(1).clip(lower=1)
    dpkts = pd.to_numeric(df.get("dpkts", 0), errors="coerce").fillna(0)
    out["behavior_score"] = _minmax((spkts - dpkts).abs())
    # data_transfer_risk: total bytes transferred
    sbytes = pd.to_numeric(df.get("sbytes", 0), errors="coerce").fillna(0)
    dbytes = pd.to_numeric(df.get("dbytes", 0), errors="coerce").fillna(0)
    out["data_transfer_risk"] = _minmax(sbytes + dbytes)
    # threatiq_score: fused CRS + behavior (mirrors CATIE formula)
    crs = (out["login_anomaly"] + (1 - out["device_trust"]) + out["unusual_time"] +
           out["network_risk"] + out["resource_risk"]) / 5.0
    out["threatiq_score"] = (0.6 * crs + 0.4 * out["behavior_score"]).clip(0, 1)
    # label: UNSW-NB15 uses 0=Normal, 1=Attack
    out[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int).map({0: "Normal", 1: "Attack"})
    return out


def load_dataset(path=DATASET_PATH):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Training dataset not found: {path}\n"
            "Create a labelled CSV using the schema in datasets/README.md."
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    # Auto-convert UNSW-NB15 format if CATIE columns are absent
    if "rate" in df.columns and "spkts" in df.columns and TARGET_COLUMN in df.columns:
        df = convert_unsw_nb15(df)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Training CSV is missing columns: " + ", ".join(missing))
    df = df[required].replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    if len(df) < 10:
        raise ValueError("At least 10 valid labelled rows are required.")
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna()
    if ((df[FEATURE_COLUMNS] < 0) | (df[FEATURE_COLUMNS] > 1)).any().any():
        raise ValueError("All eight feature values must be normalized to the range 0 to 1.")
    return df


def prepare_dataset(df):
    X = df[FEATURE_COLUMNS].astype(float)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET_COLUMN].astype(str))
    if len(encoder.classes_) < 2:
        raise ValueError("Training data must contain at least two classes.")
    return X, y, encoder


def split_dataset(X, y):
    counts = np.bincount(y)
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=stratify)
