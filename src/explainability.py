"""
Explainability tools for Byte2Beat CVD models.

  SHAPTabularExplainer  – SHAP for tree-based tabular models
  GradCAM1D             – Grad-CAM for SimpleCNN1D (ported from arrhythmia-detection)
"""
import numpy as np
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────
# SHAP for tabular models
# ──────────────────────────────────────────────

class SHAPTabularExplainer:
    """
    Wraps shap.TreeExplainer for Random Forest / XGBoost pipelines.
    """
    def __init__(self, model, feature_names: list[str]):
        self.feature_names = feature_names
        try:
            import shap
            clf = model.pipeline.named_steps["clf"]
            self.explainer = shap.TreeExplainer(clf)
            self._available = True
        except Exception as e:
            print(f"⚠️  SHAP unavailable: {e}")
            self._available = False

    @property
    def available(self):
        return self._available

    def shap_values(self, X):
        """Return SHAP values for X (array or DataFrame)."""
        if not self._available:
            return None
        import shap
        scaler = None
        try:
            from sklearn.pipeline import Pipeline
            if hasattr(X, "values"):
                X_arr = X.values
            else:
                X_arr = np.array(X)
            # Apply scaler if present
            X_scaled = X_arr  # TreeExplainer works on raw or scaled depending on clf
        except Exception:
            X_arr = np.array(X)
            X_scaled = X_arr

        return self.explainer.shap_values(X_scaled)

    def feature_importance_df(self, X):
        """Return mean |SHAP value| per feature as a sorted DataFrame."""
        import pandas as pd
        sv = self.shap_values(X)
        if sv is None:
            return None
        if isinstance(sv, list):
            sv = sv[1]          # class-1 for binary
        mean_abs = np.abs(sv).mean(axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "importance": mean_abs})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


# ──────────────────────────────────────────────
# Grad-CAM for 1-D CNN (reused architecture)
# ──────────────────────────────────────────────

class GradCAM1D:
    """
    Gradient-weighted Class Activation Mapping for SimpleCNN1D.
    Reference: Selvaraju et al. "Grad-CAM" (ICCV 2017)
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients  = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, target_class=None):
        """
        Args:
            input_tensor: (1, 1, L) single sample
            target_class: int or None (uses argmax)
        Returns:
            cam:  (L,) numpy array normalised to [0, 1]
            probs: (n_classes,) predicted probabilities
        """
        self.model.eval()
        output = self.model(input_tensor)
        probs  = F.softmax(output, dim=1)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward()

        grads = self.gradients[0]       # (C, L)
        acts  = self.activations[0]     # (C, L)
        weights = grads.mean(dim=1, keepdim=True)   # (C, 1)

        cam = F.relu((weights * acts).sum(dim=0))   # (L,)
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy(), probs.detach().cpu().numpy()[0]
