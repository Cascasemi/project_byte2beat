"""
Byte2Beat – CVD Detection Streamlit App
Adapted from the arrhythmia-detection app.

Run from the Byte2Beat folder:
  streamlit run app/streamlit_app.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import streamlit as st
import numpy as np
import pandas as pd
import torch
import plotly.graph_objs as go
import plotly.express as px
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report

from src.models import SimpleCNN1D
from src.features import load_cardiac_failure, load_heart_attack, load_ecg_timeseries
from src.explainability import SHAPTabularExplainer, GradCAM1D

# ─── Paths ───────────────────────────────────────────────────────────────────
APP_DIR   = os.path.dirname(__file__)
ROOT      = os.path.abspath(os.path.join(APP_DIR, ".."))
OUT_DIR   = os.path.join(ROOT, "out")
DATA_DIR  = os.path.join(ROOT, "Datasets")

CARDIAC_MODEL_PATH = os.path.join(OUT_DIR, "cardiac_rf.joblib")
HEART_MODEL_PATH   = os.path.join(OUT_DIR, "heart_rf.joblib")
ECG_MODEL_PATH     = os.path.join(OUT_DIR, "ecg_cnn.pth")

CARDIAC_DATA_PATH  = os.path.join(DATA_DIR, "Cardiac Failure", "cardiac_failure_processed.csv")
HEART_DATA_PATH    = os.path.join(DATA_DIR, "Heart Attack",    "heart_processed.csv")
ECG_DATA_PATH      = os.path.join(DATA_DIR, "ECG Timeseries",  "ecg_timeseries.csv")

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Byte2Beat – CVD Detection",
    page_icon="🫀",
    layout="wide",
)

st.title("🫀 Byte2Beat – Cardiovascular Disease Detection")
st.markdown(
    "AI-powered risk detection across three CVD datasets.  \n"
    "Built for the **Hack4Health** hackathon."
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")
prob_threshold     = st.sidebar.slider("Risk threshold", 0.0, 1.0, 0.5, 0.05)
show_shap          = st.sidebar.checkbox("Show SHAP feature importance", value=True)
show_gradcam       = st.sidebar.checkbox("Show Grad-CAM (ECG)", value=True)

dataset_tab = st.sidebar.radio(
    "Dataset",
    ["Cardiac Failure", "Heart Attack", "ECG Timeseries"],
)

# ─── Loaders ─────────────────────────────────────────────────────────────────

@st.cache_resource
def load_tabular_model(path, label):
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_resource
def load_ecg_model():
    if not os.path.exists(ECG_MODEL_PATH):
        return None, None
    ckpt = torch.load(ECG_MODEL_PATH, map_location="cpu")
    input_len = ckpt.get("input_len", 187)
    n_classes = ckpt.get("n_classes", 2)
    model = SimpleCNN1D(input_len=input_len, n_classes=n_classes, use_residual=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, input_len

@st.cache_data
def load_cardiac_data():
    return load_cardiac_failure(CARDIAC_DATA_PATH)

@st.cache_data
def load_heart_data():
    return load_heart_attack(HEART_DATA_PATH)

@st.cache_data
def load_ecg_data():
    X, y = load_ecg_timeseries(ECG_DATA_PATH)
    y_bin = (y != 0).astype(int)
    return X, y_bin

# ─── Helper: ROC & confusion plots ───────────────────────────────────────────

def plot_roc(y_true, y_prob, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                             name=f"AUC = {auc:.3f}", line=dict(color="#E91E63", width=2)))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                             line=dict(dash="dash", color="gray"), showlegend=False))
    fig.update_layout(title=title, xaxis_title="FPR", yaxis_title="TPR",
                      height=350, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def plot_confusion(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred)
    fig = px.imshow(
        cm, text_auto=True, color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
        x=labels, y=labels,
    )
    fig.update_layout(title="Confusion Matrix", height=350,
                      margin=dict(l=20, r=20, t=40, b=20))
    return fig


def metrics_card(title, metrics: dict):
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        col.metric(label=k, value=f"{v:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# CARDIAC FAILURE TAB
# ═══════════════════════════════════════════════════════════════════════════════
if dataset_tab == "Cardiac Failure":
    st.header("❤️ Cardiac Failure – Clinical Risk Prediction")

    bundle = load_tabular_model(CARDIAC_MODEL_PATH, "Cardiac")
    model_trained = bundle is not None

    if not model_trained:
        st.warning(
            "No trained model found.  \n"
            "Run: `python scripts/train_tabular.py --dataset cardiac --out out/cardiac_rf.joblib`"
        )
    else:
        model = bundle["model"]
        feature_names = bundle["feature_names"]
        target_names  = bundle.get("target_names", ("Healthy", "CVD"))

    # ── Single-patient risk score ──
    st.subheader("🔎 Single-Patient Risk Assessment")
    with st.form("cardiac_form"):
        c1, c2, c3 = st.columns(3)
        age_yr  = c1.number_input("Age (years)", 18, 100, 45)
        gender  = c1.selectbox("Gender", [1, 2], format_func=lambda x: "Female" if x==1 else "Male")
        height  = c2.number_input("Height (cm)", 100, 220, 165)
        weight  = c2.number_input("Weight (kg)", 30, 200, 70)
        ap_hi   = c3.number_input("Systolic BP (mmHg)", 60, 250, 120)
        ap_lo   = c3.number_input("Diastolic BP (mmHg)", 40, 180, 80)
        c4, c5, c6 = st.columns(3)
        chol    = c4.selectbox("Cholesterol", [1,2,3], format_func=lambda x: ["Normal","Above normal","Well above normal"][x-1])
        gluc    = c4.selectbox("Glucose", [1,2,3], format_func=lambda x: ["Normal","Above normal","Well above normal"][x-1])
        smoke   = c5.checkbox("Smoker")
        alco    = c5.checkbox("Alcohol use")
        active  = c6.checkbox("Physically active")
        submitted = st.form_submit_button("🔮 Predict Risk")

    if submitted and model_trained:
        bmi = weight / (height / 100) ** 2
        pp  = ap_hi - ap_lo
        map_ = ap_lo + pp / 3
        row = pd.DataFrame([{
            "age": age_yr, "gender": gender, "height": height, "weight": weight,
            "ap_hi": ap_hi, "ap_lo": ap_lo, "cholesterol": chol, "gluc": gluc,
            "smoke": int(smoke), "alco": int(alco), "active": int(active),
            "bmi": bmi, "pulse_pressure": pp, "map": map_,
        }])
        row = row[feature_names]
        prob = model.predict_proba(row)[0, 1]
        pred = int(prob >= prob_threshold)

        color = "🔴" if pred else "🟢"
        st.markdown(
            f"### {color} Predicted: **{target_names[pred]}**  |  Risk score: **{prob:.1%}**"
        )
        st.progress(float(prob))

    # ── Dataset evaluation ──
    st.subheader("📊 Dataset Evaluation")
    if st.button("Run evaluation on held-out test set") and model_trained:
        with st.spinner("Loading data and evaluating …"):
            X, y = load_cardiac_data()
            from sklearn.model_selection import train_test_split
            _, X_te, _, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=42, stratify=y)
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_te, y_prob)
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            metrics_card("Cardiac RF", {
                "Accuracy": accuracy_score(y_te, y_pred),
                "F1":       f1_score(y_te, y_pred),
                "ROC-AUC": auc,
                "Precision": precision_score(y_te, y_pred, zero_division=0),
                "Recall":   recall_score(y_te, y_pred, zero_division=0),
            })

        col_roc, col_cm = st.columns(2)
        with col_roc:
            st.plotly_chart(plot_roc(y_te, y_prob, "ROC Curve – Cardiac"), use_container_width=True)
        with col_cm:
            st.plotly_chart(plot_confusion(y_te, y_pred, list(target_names)), use_container_width=True)

    # ── SHAP ──
    if show_shap and model_trained:
        st.subheader("🔍 Feature Importance (Random Forest)")
        fi = model.feature_importances_
        if fi is not None:
            fi_df = pd.DataFrame({"Feature": feature_names, "Importance": fi})\
                      .sort_values("Importance", ascending=False).head(12)
            fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                         title="Top Feature Importances", color="Importance",
                         color_continuous_scale="Viridis")
            fig.update_layout(height=400, yaxis={"categoryorder": "total ascending"},
                              margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HEART ATTACK TAB
# ═══════════════════════════════════════════════════════════════════════════════
elif dataset_tab == "Heart Attack":
    st.header("🫀 Heart Attack – Clinical Risk Prediction")

    bundle = load_tabular_model(HEART_MODEL_PATH, "Heart")
    model_trained = bundle is not None

    if not model_trained:
        st.warning(
            "No trained model found.  \n"
            "Run: `python scripts/train_tabular.py --dataset heart --out out/heart_rf.joblib`"
        )
    else:
        model = bundle["model"]
        feature_names = bundle["feature_names"]
        target_names  = bundle.get("target_names", ("No Disease", "Heart Disease"))

    st.subheader("📊 Dataset Evaluation")
    if st.button("Run evaluation on held-out test set") and model_trained:
        with st.spinner("Evaluating …"):
            X, y = load_heart_data()
            from sklearn.model_selection import train_test_split
            _, X_te, _, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=42, stratify=y)
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)[:, 1]
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            metrics_card("Heart RF", {
                "Accuracy": accuracy_score(y_te, y_pred),
                "F1":       f1_score(y_te, y_pred),
                "ROC-AUC": roc_auc_score(y_te, y_prob),
                "Precision": precision_score(y_te, y_pred, zero_division=0),
                "Recall":   recall_score(y_te, y_pred, zero_division=0),
            })
        col_roc, col_cm = st.columns(2)
        with col_roc:
            st.plotly_chart(plot_roc(y_te, y_prob, "ROC Curve – Heart Attack"), use_container_width=True)
        with col_cm:
            st.plotly_chart(plot_confusion(y_te, y_pred, list(target_names)), use_container_width=True)

    if show_shap and model_trained:
        st.subheader("🔍 Feature Importance")
        fi = model.feature_importances_
        if fi is not None:
            fi_df = pd.DataFrame({"Feature": feature_names, "Importance": fi})\
                      .sort_values("Importance", ascending=False).head(12)
            fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                         title="Top Feature Importances – Heart Attack", color="Importance",
                         color_continuous_scale="Oranges")
            fig.update_layout(height=400, yaxis={"categoryorder": "total ascending"},
                              margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ECG TIMESERIES TAB
# ═══════════════════════════════════════════════════════════════════════════════
elif dataset_tab == "ECG Timeseries":
    st.header("📈 ECG Timeseries – Deep Learning (1-D CNN)")

    cnn_model, input_len = load_ecg_model()
    model_trained = cnn_model is not None

    if not model_trained:
        st.warning(
            "No trained CNN found.  \n"
            "Run: `python scripts/train_ecg.py --epochs 20 --out out/ecg_cnn.pth`"
        )

    st.subheader("Upload an ECG CSV for Prediction")
    uploaded = st.file_uploader(
        "Upload a CSV with one row per ECG segment (187 signal values, optional label col)",
        type=["csv"],
    )

    if uploaded is not None and model_trained:
        df_up = pd.read_csv(uploaded, header=None)
        st.write(f"Shape: {df_up.shape}")

        # Detect & strip label column if present
        if df_up.shape[1] == input_len + 1:
            y_up_true = df_up.iloc[:, -1].values
            X_up = df_up.iloc[:, :input_len].values.astype(np.float32)
        else:
            y_up_true = None
            X_up = df_up.values.astype(np.float32)

        X_t = torch.tensor(X_up).unsqueeze(1)  # (N, 1, L)
        with torch.no_grad():
            logits = cnn_model(X_t)
            probs  = torch.softmax(logits, dim=1).numpy()

        preds = (probs[:, 1] >= prob_threshold).astype(int)

        results_df = pd.DataFrame({
            "Sample": range(len(preds)),
            "Risk_Score": probs[:, 1].round(4),
            "Prediction": ["Abnormal ⚠️" if p else "Normal ✅" for p in preds],
        })
        if y_up_true is not None:
            results_df["True_Label"] = y_up_true

        st.dataframe(results_df, use_container_width=True)

        # Distribution of risk scores
        fig = px.histogram(results_df, x="Risk_Score", nbins=30,
                           title="Risk Score Distribution", color_discrete_sequence=["#E91E63"])
        st.plotly_chart(fig, use_container_width=True)

        # Grad-CAM on first sample
        if show_gradcam:
            st.subheader("🔦 Grad-CAM – First Sample")
            from src.explainability import GradCAM1D
            gradcam = GradCAM1D(cnn_model, cnn_model.conv2)
            sample_t = X_t[0:1]
            cam, pr = gradcam.generate(sample_t)

            from scipy.ndimage import zoom
            signal = X_up[0]
            cam_up = zoom(cam, input_len / len(cam))

            fig = go.Figure()
            fig.add_trace(go.Scatter(y=signal, mode="lines", name="ECG Signal",
                                     line=dict(color="steelblue", width=1)))
            fig.add_trace(go.Scatter(
                y=cam_up * (signal.max() - signal.min()) + signal.min(),
                mode="lines", fill="tozeroy",
                name="Grad-CAM", line=dict(color="red", width=0.5),
                fillcolor="rgba(255,0,0,0.25)",
            ))
            fig.update_layout(title=f"Grad-CAM | Normal={pr[0]:.3f}, Abnormal={pr[1]:.3f}",
                              height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

    # Dataset-level evaluation with existing test data
    st.subheader("📊 Evaluate pre-loaded ECG data")
    n_eval = st.slider("Samples to evaluate", 100, 2000, 500)
    if st.button("Evaluate CNN on ECG test samples") and model_trained:
        with st.spinner("Running evaluation …"):
            X_ecg, y_ecg = load_ecg_data()
            idx = np.random.choice(len(X_ecg), min(n_eval, len(X_ecg)), replace=False)
            X_s = torch.tensor(X_ecg[idx]).unsqueeze(1)
            y_s = y_ecg[idx]

            with torch.no_grad():
                logits = cnn_model(X_s)
                probs  = torch.softmax(logits, dim=1).numpy()

            preds = (probs[:, 1] >= prob_threshold).astype(int)
            from sklearn.metrics import accuracy_score, f1_score
            acc = accuracy_score(y_s, preds)
            f1  = f1_score(y_s, preds, zero_division=0)
            try:
                auc = roc_auc_score(y_s, probs[:, 1])
            except Exception:
                auc = float("nan")

            st.metric("Accuracy", f"{acc:.4f}")
            st.metric("F1 Score", f"{f1:.4f}")
            st.metric("ROC-AUC",  f"{auc:.4f}")

        col_roc, col_cm = st.columns(2)
        with col_roc:
            try:
                st.plotly_chart(plot_roc(y_s, probs[:, 1], "ROC Curve – ECG CNN"),
                                use_container_width=True)
            except Exception:
                st.info("ROC not available (single-class sample).")
        with col_cm:
            st.plotly_chart(plot_confusion(y_s, preds, ["Normal", "Abnormal"]),
                            use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Byte2Beat | Hack4Health 2026 | "
    "AI tools used for code acceleration (GitHub Copilot). "
    "All analysis and interpretation by the team."
)
