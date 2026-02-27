"""
Explainability Layer — aegis_omni/explainability/shap_explainer.py

Uses SHAP + Featherless AI to provide:
  1. Feature importance timeline (what drove the risk score up)
  2. Counterfactual reasoning (what would reduce risk)
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Feature names for the full input vector (must match TemporalAligner)
ALL_FEATURE_NAMES = (
    # Vitals (8)
    ["hr", "map", "spo2", "rr", "temp", "sbp", "dbp", "cvp"] +
    # Labs (32)
    [
        "lactate", "creatinine", "wbc", "hemoglobin", "platelets",
        "sodium", "potassium", "bicarbonate", "bun", "glucose",
        "alt", "ast", "bilirubin", "troponin", "procalcitonin",
        "fibrinogen", "d_dimer", "ferritin", "crp", "inr",
        "pao2", "paco2", "ph", "base_excess", "hco3",
        "albumin", "calcium", "magnesium", "phosphate", "chloride",
        "urine_output", "fluid_balance",
    ] +
    # Medications (16)
    [
        "norepinephrine", "vasopressin", "epinephrine", "dopamine",
        "phenylephrine", "dobutamine", "milrinone", "hydrocortisone",
        "propofol", "midazolam", "fentanyl", "morphine",
        "vancomycin", "piperacillin", "meropenem", "cefepime",
    ]
)  # 56 tabular features + signal features handled separately

NORMAL_RANGES = {
    "hr":           (60, 100),
    "map":          (65, 100),
    "spo2":         (95, 100),
    "rr":           (12, 20),
    "temp":         (36.5, 37.5),
    "sbp":          (90, 140),
    "dbp":          (60, 90),
    "lactate":      (0.5, 2.0),
    "creatinine":   (0.6, 1.2),
    "wbc":          (4.0, 11.0),
    "troponin":     (0.0, 0.04),
    "procalcitonin":(0.0, 0.1),
    "ph":           (7.35, 7.45),
    "pao2":         (80, 100),
    "map":          (65, 100),
}


class SHAPExplainer:
    """
    SHAP-based explainability for the Aegis model.
    Falls back to gradient-based saliency if SHAP is unavailable.
    """

    def __init__(self, model, device: str = "cpu"):
        self.model = model
        self.device = device
        self._explainer = None
        self._background = None
        self._shap_available = self._try_init_shap()

    def _try_init_shap(self) -> bool:
        try:
            import shap
            logger.info("SHAP library available — using DeepExplainer")
            return True
        except ImportError:
            logger.warning("SHAP not installed — using gradient saliency fallback")
            return False

    def set_background_data(self, background_states: List):
        """Set background dataset for SHAP baseline (N representative patients)."""
        self._background = background_states
        if self._shap_available:
            self._init_deep_explainer()

    def _init_deep_explainer(self):
        try:
            import shap
            # Convert background to tensors
            bg_tensors = self._states_to_tabular(self._background)
            self._explainer = shap.GradientExplainer(
                (self.model, self.model.lab_encoder),
                bg_tensors,
            )
        except Exception as e:
            logger.error(f"SHAP init failed: {e}")
            self._shap_available = False

    def top_features(self, state, n: int = 5) -> List[Dict]:
        """
        Compute top N important features for a given patient state.
        Returns list of {"name", "value", "direction", "importance"} dicts.
        """
        try:
            if self._shap_available and self._explainer:
                return self._shap_features(state, n)
            else:
                return self._heuristic_features(state, n)
        except Exception as e:
            logger.error(f"Feature importance failed: {e}")
            return self._heuristic_features(state, n)

    def _shap_features(self, state, n: int) -> List[Dict]:
        """SHAP-based feature attribution."""
        import shap
        import torch

        tabular = self._state_to_tabular_tensor(state)
        shap_values = self._explainer.shap_values(tabular)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Class 1 (risk)

        importances = np.abs(shap_values[0])
        top_idx = np.argsort(importances)[::-1][:n]

        tabular_names = ALL_FEATURE_NAMES
        values = np.concatenate([state.vital_values, state.lab_values, state.medication_dose])

        result = []
        for i in top_idx:
            if i >= len(tabular_names):
                continue
            name = tabular_names[i]
            val = float(values[i]) if i < len(values) else 0.0
            direction = self._classify_direction(name, val)
            result.append({
                "name": name,
                "value": val,
                "direction": direction,
                "importance": float(importances[i]),
                "shap_value": float(shap_values[0][i]),
            })
        return result

    def _heuristic_features(self, state, n: int) -> List[Dict]:
        """
        Heuristic importance: deviation from normal range.
        Used when SHAP is unavailable.
        """
        vital_names = ["hr", "map", "spo2", "rr", "temp", "sbp", "dbp", "cvp"]
        lab_names = ALL_FEATURE_NAMES[8:40]

        all_vals = np.concatenate([state.vital_values, state.lab_values])
        all_names = vital_names + lab_names

        scored = []
        for i, (name, val) in enumerate(zip(all_names, all_vals)):
            if val == 0.0 or not np.isfinite(val):
                continue
            norm = NORMAL_RANGES.get(name)
            if norm:
                lo, hi = norm
                deviation = max(0, lo - val) + max(0, val - hi)
                relative = deviation / (hi - lo + 1e-6)
            else:
                relative = 0.1  # Unknown — assign low importance
            scored.append((name, val, relative))

        scored.sort(key=lambda x: x[2], reverse=True)

        return [
            {
                "name": name,
                "value": val,
                "direction": self._classify_direction(name, val),
                "importance": min(1.0, score),
                "shap_value": None,
            }
            for name, val, score in scored[:n]
        ]

    def _classify_direction(self, name: str, value: float) -> str:
        """Classify if value is above (↑) or below (↓) normal."""
        norm = NORMAL_RANGES.get(name)
        if norm is None:
            return "→"
        lo, hi = norm
        if value < lo:
            return "↓"
        if value > hi:
            return "↑"
        return "→"

    def _state_to_tabular_tensor(self, state):
        import torch
        tabular = np.concatenate([state.vital_values, state.lab_values, state.medication_dose])
        return torch.tensor(tabular, dtype=torch.float32).unsqueeze(0)

    def _states_to_tabular(self, states: List):
        import torch
        tensors = [self._state_to_tabular_tensor(s) for s in states]
        return torch.cat(tensors, dim=0)

    def generate_feature_timeline(
        self,
        risk_history: List[float],
        feature_history: List[List[Dict]],
        timestamps: List[float],
    ) -> Dict:
        """
        Generate a timeline showing which features were important at each timestep.
        Used for the ICU dashboard trend visualization.
        """
        timeline = []
        for ts, risk, features in zip(timestamps, risk_history, feature_history):
            timeline.append({
                "timestamp": ts,
                "risk": risk,
                "top_features": features[:3],
            })
        return {"timeline": timeline, "num_points": len(timeline)}
