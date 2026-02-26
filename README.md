# 🫀 Byte2Beat – Cardiovascular Disease Detection
**Hack4Health 2026 | AI for Cardiovascular Disease Challenge**

---

## Problem Statement
Cardiovascular disease (CVD) is the world's leading cause of death. Early, data-driven
risk stratification can enable preventive intervention. This project builds an interpretable
ML pipeline across three real biomedical datasets:

| Dataset | Rows | Features | Task |
|---|---|---|---|
| Cardiac Failure | 70,000 | Age, BP, BMI, cholesterol … | Binary CVD risk |
| Heart Attack | 918 | Clinical + ECG features (pre-encoded) | Binary HD risk |
| ECG Timeseries | ~10,000 | 187-point ECG segments | Normal vs. Abnormal |

---

## Project Structure
```
Byte2Beat/
├── Datasets/
│   ├── Cardiac Failure/cardiac_failure_processed.csv
│   ├── Heart Attack/heart_processed.csv
│   └── ECG Timeseries/ecg_timeseries.csv
├── src/
│   ├── features.py        # Data loading & feature engineering
│   ├── models.py          # TabularModel (RF/XGB) + SimpleCNN1D
│   ├── explainability.py  # SHAPTabularExplainer + GradCAM1D
│   └── evaluation.py      # Metrics helpers
├── scripts/
│   ├── train_tabular.py   # Train RF/XGB on cardiac & heart datasets
│   └── train_ecg.py       # Train 1-D CNN on ECG timeseries
├── notebooks/
│   └── CVD_Detection.ipynb  # Full EDA + ML pipeline notebook
├── app/
│   └── streamlit_app.py   # Interactive Streamlit dashboard
├── out/                   # Saved models (auto-created)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models
```bash
# Cardiac failure (Random Forest)
python scripts/train_tabular.py --dataset cardiac --out out/cardiac_rf.joblib

# Heart attack (Random Forest)
python scripts/train_tabular.py --dataset heart --out out/heart_rf.joblib

# ECG timeseries (1-D CNN)
python scripts/train_ecg.py --epochs 20 --out out/ecg_cnn.pth
```

### 3. Run the Streamlit app
```bash
streamlit run app/streamlit_app.py
```

### 4. Or run the notebook
Open `notebooks/CVD_Detection.ipynb` in Jupyter / Google Colab.  
For Colab: update `REPO_ROOT` in cell 2 to point to your Drive folder.

---

## Methods

### Tabular Datasets (Cardiac Failure + Heart Attack)
- **Feature Engineering**: BMI, pulse pressure, mean arterial pressure derived from raw measurements
- **Model**: Random Forest (300 trees) / XGBoost — both via a `StandardScaler → Classifier` sklearn pipeline
- **Validation**: Stratified 80/20 split + 5-fold cross-validation
- **Explainability**: SHAP TreeExplainer (mean |SHAP|) + built-in RF feature importances

### ECG Timeseries
- **Labels**: Multi-class (0=Normal, 1=Supraventricular, 2=Ventricular, 3=Fusion, 4=Unknown) → binarised (Normal vs. Abnormal)
- **Model**: `SimpleCNN1D` — two Conv1D + BatchNorm + MaxPool blocks + residual option + FC head
- **Training**: Adam + ReduceLROnPlateau + class-weighted CrossEntropyLoss
- **Explainability**: Grad-CAM overlaid on ECG signal

---

## Evaluation Metrics
Accuracy · F1 · Precision · Recall · ROC-AUC · Confusion Matrix

---

## Reproducibility
```python
import random, numpy as np, torch
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
```
Full `requirements.txt` pinned to minor versions.

---

## AI Disclosure
GitHub Copilot was used to accelerate code writing and documentation.
All research framing, model selection, evaluation design, and interpretation
were performed by the team.

---

## References
- Kaggle ECG Heartbeat Categorisation Dataset (MIT-BIH + PTB)
- Cardiovascular Disease dataset (Kaggle / UCI)
- Heart Failure Prediction dataset (fedesoriano, Kaggle 2021)
- Selvaraju et al. "Grad-CAM" (ICCV 2017)
- Lundberg & Lee "A Unified Approach to Interpreting Model Predictions" (NeurIPS 2017)
