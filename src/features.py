"""
Feature engineering for the Byte2Beat CVD datasets.

Handles two modes:
  1. Tabular clinical data  (cardiac_failure / heart_attack CSVs)
  2. ECG time-series rows   (ecg_timeseries CSV)
"""
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis


# ──────────────────────────────────────────────
# Tabular feature preparation
# ──────────────────────────────────────────────

CARDIAC_TARGET = "cardio"
HEART_TARGET   = "heartdisease"   # lower-cased later


def load_cardiac_failure(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare the cardiac_failure_processed.csv dataset.
    Returns (X, y) where y ∈ {0, 1}.
    """
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]

    # Drop id/unnamed columns
    drop_cols = [c for c in df.columns if c in ("unnamed: 0", "id")]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # Basic derived features
    df["bmi"]          = df["weight"] / (df["height"] / 100) ** 2
    df["pulse_pressure"]= df["ap_hi"] - df["ap_lo"]
    df["map"]          = df["ap_lo"] + df["pulse_pressure"] / 3   # mean arterial pressure

    # Age is in days in the original dataset → convert to years
    if df["age"].max() > 365:
        df["age"] = (df["age"] / 365.25).round(1)

    y = df.pop(CARDIAC_TARGET).astype(int)
    X = df.astype(float)
    return X, y


def load_heart_attack(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare heart_processed.csv (already one-hot encoded).
    Returns (X, y) where y ∈ {0, 1}.
    """
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]

    target_col = HEART_TARGET if HEART_TARGET in df.columns else "heartdisease"
    y = df.pop(target_col).astype(int)

    # Drop any unnamed/id columns
    df.drop(columns=[c for c in df.columns if "unnamed" in c], inplace=True, errors="ignore")
    X = df.astype(float)
    return X, y


# ──────────────────────────────────────────────
# ECG time-series feature extraction
# ──────────────────────────────────────────────

def extract_ecg_stats(window: np.ndarray) -> dict:
    """
    Extract lightweight statistical features from a 1-D ECG window.
    (Used when NeuroKit2 is unavailable.)
    """
    f = {}
    f["mean"]     = float(np.mean(window))
    f["std"]      = float(np.std(window))
    f["min"]      = float(np.min(window))
    f["max"]      = float(np.max(window))
    f["range"]    = f["max"] - f["min"]
    f["skew"]     = float(skew(window))
    f["kurtosis"] = float(kurtosis(window))
    f["energy"]   = float(np.sum(window ** 2) / len(window))

    # Zero-crossing rate
    zc = np.where(np.diff(np.sign(window - np.mean(window))))[0]
    f["zcr"] = len(zc) / len(window)

    # Power in first 10 FFT bins
    fft_mag = np.abs(np.fft.rfft(window))
    for i in range(min(10, len(fft_mag))):
        f[f"fft_{i}"] = float(fft_mag[i])

    return f


def load_ecg_timeseries(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the ECG timeseries CSV.
    Expected format: first unnamed column = label (0–4), remaining 187 cols = signal.
    Returns (X, y).
    """
    df = pd.read_csv(path, header=0)

    # The standard Kaggle ECG heartbeat dataset:
    #   col 0 = label, cols 1..187 = signal
    #   OR: unnamed col 0 = index, col 1 = label, cols 2..188 = signal
    # We detect the label column heuristically.

    first_col = df.columns[0]
    second_col = df.columns[1] if len(df.columns) > 1 else None

    def _to_float32(frame):
        """Coerce each column to numeric, replace NaN with 0, return float32 array."""
        return frame.apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)

    # If first col has few unique values ≤ 10 → label
    if df[first_col].nunique() <= 10:
        y = pd.to_numeric(df[first_col], errors='coerce').fillna(0).astype(int).values
        X = _to_float32(df.iloc[:, 1:])
    elif second_col and df[second_col].nunique() <= 10:
        y = pd.to_numeric(df[second_col], errors='coerce').fillna(0).astype(int).values
        X = _to_float32(df.drop(columns=[first_col, second_col]))
    else:
        # Last column is label
        y = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
        X = _to_float32(df.iloc[:, :-1])

    return X, y


def ecg_to_feature_df(X: np.ndarray, y: np.ndarray = None) -> pd.DataFrame:
    """
    Convert ECG signal matrix (N, L) to tabular features for classical ML.
    """
    rows = [extract_ecg_stats(X[i]) for i in range(len(X))]
    df = pd.DataFrame(rows)
    if y is not None:
        df["label"] = y
    return df
