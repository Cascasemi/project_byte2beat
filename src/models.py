"""
Models for the Byte2Beat CVD Detection project.

  TabularModel  – Scikit-learn wrapper for RF / XGBoost on clinical data
  SimpleCNN1D   – 1-D CNN for ECG time-series (reused from arrhythmia-detection)
  ResidualBlock – Optional residual block for deeper ECG CNNs
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ──────────────────────────────────────────────
# Tabular model
# ──────────────────────────────────────────────

class TabularModel:
    """
    Wraps a scikit-learn classifier with a StandardScaler pipeline.
    Supports 'rf' (Random Forest) and 'xgb' (Gradient Boosting as XGB substitute).
    """
    SUPPORTED = ("rf", "xgb")

    def __init__(self, kind: str = "rf", **kwargs):
        assert kind in self.SUPPORTED, f"kind must be one of {self.SUPPORTED}"
        if kind == "rf":
            clf = RandomForestClassifier(
                n_estimators=kwargs.get("n_estimators", 300),
                max_depth=kwargs.get("max_depth", None),
                random_state=kwargs.get("random_state", 42),
                n_jobs=-1,
            )
        else:  # xgb via sklearn GradientBoosting
            try:
                from xgboost import XGBClassifier
                clf = XGBClassifier(
                    n_estimators=kwargs.get("n_estimators", 300),
                    max_depth=kwargs.get("max_depth", 6),
                    learning_rate=kwargs.get("learning_rate", 0.1),
                    use_label_encoder=False,
                    eval_metric="logloss",
                    random_state=kwargs.get("random_state", 42),
                    n_jobs=-1,
                )
            except ImportError:
                print("⚠️  xgboost not found, falling back to GradientBoostingClassifier")
                clf = GradientBoostingClassifier(
                    n_estimators=kwargs.get("n_estimators", 200),
                    max_depth=kwargs.get("max_depth", 5),
                    learning_rate=kwargs.get("learning_rate", 0.1),
                    random_state=kwargs.get("random_state", 42),
                )

        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        self.feature_names: list[str] = []

    def fit(self, X, y, feature_names=None):
        self.feature_names = list(feature_names or (X.columns if hasattr(X, "columns") else []))
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    @property
    def feature_importances_(self):
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            return clf.feature_importances_
        return None


# ──────────────────────────────────────────────
# 1-D CNN for ECG timeseries
# ──────────────────────────────────────────────

class ResidualBlock1D(nn.Module):
    """Residual block for 1D signals."""
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn1   = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn2   = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class SimpleCNN1D(nn.Module):
    """
    Lightweight 1-D CNN for ECG segment classification.
    Input : (batch, 1, signal_length)
    Output: class logits (batch, n_classes)
    """
    def __init__(self, input_len: int, n_classes: int = 2, use_residual: bool = False):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, padding=3)
        self.bn1   = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=7, padding=3)
        self.bn2   = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)

        self.res = ResidualBlock1D(64) if use_residual else nn.Identity()

        self.dropout = nn.Dropout(0.3)
        flat_size = (input_len // 4) * 64
        self.fc1 = nn.Linear(flat_size, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.res(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)
