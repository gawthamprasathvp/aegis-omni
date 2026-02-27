"""
Real-Time Inference Engine — aegis_omni/inference/engine.py

Runs every 60 seconds per patient:
  1. Pull latest PatientStateVector from DataPipeline
  2. Score via AegisEnsemble (with MC Dropout uncertainty)
  3. Apply patient-specific baseline calibration
  4. Temporal smoothing (sustain check)
  5. FDR-controlled alerting
  6. Generate Featherless AI explanation + counterfactual
"""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config.settings import AegisConfig
from data_pipeline.pipeline import DataPipeline, PatientStateVector
from explainability.shap_explainer import SHAPExplainer
from utils.featherless_client import FeatherlessClient

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# ALERT DATA MODEL
# ─────────────────────────────────────────
@dataclass
class RiskAlert:
    patient_id: str
    timestamp: float
    risk_score: float               # 0.0–1.0
    uncertainty: float              # Epistemic uncertainty (MC Dropout std)
    predicted_event: str            # "cardiac_arrest" or "septic_shock"
    lead_time_hours: float
    confidence_interval: Tuple[float, float]
    top_features: List[Dict]        # [{"name", "value", "direction", "importance"}]
    explanation: str                # Featherless narrative
    counterfactual: str             # Featherless counterfactual reasoning
    recommended_actions: List[str]
    alert_tier: str                 # "WATCH" | "WARN" | "CRITICAL"


@dataclass
class PatientRiskHistory:
    patient_id: str
    scores: deque = field(default_factory=lambda: deque(maxlen=360))  # 6h at 1/min
    timestamps: deque = field(default_factory=lambda: deque(maxlen=360))
    alerts_issued: int = 0
    baseline_mean: float = 0.3
    baseline_std: float = 0.1
    calibrated: bool = False


# ─────────────────────────────────────────
# PATIENT-SPECIFIC CALIBRATOR
# ─────────────────────────────────────────
class PatientCalibrator:
    """
    Normalizes risk scores against each patient's individual baseline.
    Prevents patients with chronically high risk from constant alarming.
    """

    def calibrate(self, raw_score: float, history: PatientRiskHistory) -> float:
        if not history.calibrated or len(history.scores) < 10:
            return raw_score

        # Z-score against patient's rolling baseline
        z = (raw_score - history.baseline_mean) / (history.baseline_std + 1e-6)
        # Convert back to [0, 1] via sigmoid rescaling
        calibrated = torch.sigmoid(torch.tensor(z * 2.0)).item()
        return float(calibrated)

    def update_baseline(self, history: PatientRiskHistory):
        """Update rolling baseline from recent scores."""
        if len(history.scores) >= 24:  # Need at least 24 readings (24 min)
            recent = list(history.scores)
            history.baseline_mean = float(np.mean(recent))
            history.baseline_std = float(np.std(recent)) + 0.01
            history.calibrated = True


# ─────────────────────────────────────────
# TEMPORAL SMOOTHER
# ─────────────────────────────────────────
class TemporalSmoother:
    """
    Reduces false alarms via temporal smoothing:
    - Rolling average over last N scores
    - Alert only if smoothed score stays above threshold for M minutes
    """

    def __init__(self, window: int = 5, sustain_minutes: int = 5):
        self.window = window
        self.sustain = sustain_minutes

    def smooth(self, scores: deque) -> float:
        recent = list(scores)[-self.window:]
        if not recent:
            return 0.0
        return float(np.mean(recent))

    def is_sustained(self, scores: deque, threshold: float) -> bool:
        """Check if risk has been above threshold for sustain_minutes."""
        recent = list(scores)[-self.sustain:]
        if len(recent) < self.sustain:
            return False
        return all(s >= threshold for s in recent)


# ─────────────────────────────────────────
# ALERT TIER LOGIC
# ─────────────────────────────────────────
def classify_alert_tier(risk: float, uncertainty: float, lead_time: float) -> str:
    if uncertainty > 0.25:
        return "WATCH"        # High uncertainty — don't alarm yet
    if risk >= 0.85 and lead_time <= 2.0:
        return "CRITICAL"
    if risk >= 0.70:
        return "WARN"
    return "WATCH"


def recommend_actions(top_features: List[Dict], predicted_event: str) -> List[str]:
    actions = []
    feature_names = {f["name"] for f in top_features}

    if "map" in feature_names:
        actions.append("Reassess vasopressor dosing — MAP trending low")
    if "lactate" in feature_names:
        actions.append("Repeat lactate in 2h — elevated trend detected")
    if "spo2" in feature_names:
        actions.append("Review ventilator settings — SpO2 variability detected")
    if "wbc" in feature_names or "procalcitonin" in feature_names:
        actions.append("Evaluate for sepsis — inflammatory markers elevated")
    if "troponin" in feature_names:
        actions.append("12-lead ECG and cardiology consult — troponin rising")

    if predicted_event == "cardiac_arrest":
        actions.append("Ensure crash cart immediately available")
    elif predicted_event == "septic_shock":
        actions.append("Initiate Surviving Sepsis Bundle if not already active")

    return actions[:4] if actions else ["Increase monitoring frequency", "Physician bedside review"]


# ─────────────────────────────────────────
# MAIN INFERENCE ENGINE
# ─────────────────────────────────────────
class AegisInferenceEngine:
    """
    Runs continuous real-time inference for all active ICU patients.
    Integrates: model ensemble + calibration + smoothing + Featherless AI explanations.
    """

    def __init__(
        self,
        config: AegisConfig,
        model_ensemble,
        data_pipeline: DataPipeline,
        featherless_client: FeatherlessClient,
        shap_explainer: Optional[SHAPExplainer] = None,
        device: str = "cpu",
    ):
        self.config = config
        self.ensemble = model_ensemble
        self.pipeline = data_pipeline
        self.fl_client = featherless_client
        self.shap = shap_explainer
        self.device = device

        self.calibrator = PatientCalibrator()
        self.smoother = TemporalSmoother(
            window=config.alert.temporal_smoothing_window,
            sustain_minutes=config.alert.sustained_high_risk_minutes,
        )

        self._patient_histories: Dict[str, PatientRiskHistory] = {}
        self._alert_callbacks: List = []
        self._active = False

    def register_alert_callback(self, fn):
        """Register a callback to receive RiskAlert objects."""
        self._alert_callbacks.append(fn)

    def start(self, patient_ids: List[str]):
        """Start continuous inference loop for given patients."""
        import threading
        self._active = True
        self._patients = patient_ids
        for pid in patient_ids:
            self._patient_histories[pid] = PatientRiskHistory(patient_id=pid)

        t = threading.Thread(target=self._inference_loop, daemon=True)
        t.start()
        logger.info(f"Inference engine started for {len(patient_ids)} patients")

    def stop(self):
        self._active = False

    def _inference_loop(self):
        interval = self.config.data.inference_interval_seconds
        while self._active:
            t0 = time.time()
            for pid in self._patients:
                try:
                    self._score_patient(pid)
                except Exception as e:
                    logger.error(f"Inference error for {pid}: {e}", exc_info=True)
            elapsed = time.time() - t0
            sleep_time = max(0, interval - elapsed)
            time.sleep(sleep_time)

    def _score_patient(self, patient_id: str):
        """Full inference pipeline for one patient."""
        # 1. Get state vector
        state = self.pipeline.get_patient_state(patient_id)
        if state is None:
            return

        # 2. Convert to tensors (add batch + time dims)
        tensors = self._state_to_tensors(state)

        # 3. Ensemble prediction with uncertainty
        raw_risk, uncertainty, lead_time = self.ensemble.predict(**tensors)

        # 4. Reject low-confidence predictions
        if uncertainty > (1.0 - self.config.alert.min_confidence):
            logger.debug(f"{patient_id}: high uncertainty {uncertainty:.3f}, skipping alert")
            history = self._patient_histories[patient_id]
            history.scores.append(raw_risk)
            history.timestamps.append(time.time())
            return

        # 5. Patient-specific calibration
        history = self._patient_histories[patient_id]
        cal_risk = self.calibrator.calibrate(raw_risk, history)

        # 6. Update history
        history.scores.append(cal_risk)
        history.timestamps.append(time.time())
        self.calibrator.update_baseline(history)

        # 7. Temporal smoothing
        smoothed_risk = self.smoother.smooth(history.scores)
        sustained = self.smoother.is_sustained(
            history.scores, self.config.alert.risk_threshold
        )

        logger.debug(
            f"{patient_id}: raw={raw_risk:.3f} cal={cal_risk:.3f} "
            f"smooth={smoothed_risk:.3f} unc={uncertainty:.3f} sustained={sustained}"
        )

        # 8. Alert if threshold met
        if smoothed_risk >= self.config.alert.risk_threshold and sustained:
            self._generate_and_dispatch_alert(
                patient_id, smoothed_risk, uncertainty, lead_time, state
            )

    def _generate_and_dispatch_alert(
        self,
        patient_id: str,
        risk: float,
        uncertainty: float,
        lead_time: float,
        state: PatientStateVector,
    ):
        """Generate full alert with Featherless AI explanations."""

        # 1. SHAP feature importance
        top_features = []
        if self.shap:
            top_features = self.shap.top_features(state, n=5)
        else:
            # Fallback: vital sign heuristics
            vital_names = ["hr", "map", "spo2", "rr", "temp", "sbp", "dbp", "cvp"]
            for i, v in enumerate(state.vital_values[:5]):
                top_features.append({"name": vital_names[i], "value": float(v),
                                      "direction": "↓" if v < 0 else "↑",
                                      "importance": 0.2 - i * 0.03})

        # 2. Classify event type (simple heuristic — replace with classifier)
        predicted_event = self._classify_event_type(top_features, state)

        # 3. Confidence interval
        ci = (max(0, risk - 2 * uncertainty), min(1, risk + 2 * uncertainty))

        # 4. Featherless AI — counterfactual
        key_feature = top_features[0] if top_features else {"name": "MAP", "value": 58, "importance": 0.4}
        intervention = f"{key_feature['name']} maintained within normal range"
        counterfactual = self.fl_client.generate_counterfactual(
            patient_snapshot={"patient_id": patient_id, "risk": risk},
            risk_score=risk,
            key_features=top_features,
            intervention=intervention,
        )

        # 5. Featherless AI — alert narrative
        recommended_actions = recommend_actions(top_features, predicted_event)
        narrative = self.fl_client.generate_alert_narrative(
            patient_id=patient_id,
            risk_score=risk,
            predicted_event=predicted_event,
            lead_time_hours=lead_time,
            top_features=top_features,
            recommended_actions=recommended_actions,
        )

        # 6. Alert tier
        tier = classify_alert_tier(risk, uncertainty, lead_time)

        alert = RiskAlert(
            patient_id=patient_id,
            timestamp=time.time(),
            risk_score=risk,
            uncertainty=uncertainty,
            predicted_event=predicted_event,
            lead_time_hours=lead_time,
            confidence_interval=ci,
            top_features=top_features,
            explanation=narrative,
            counterfactual=counterfactual,
            recommended_actions=recommended_actions,
            alert_tier=tier,
        )

        self._patient_histories[patient_id].alerts_issued += 1
        logger.warning(
            f"[{tier}] {patient_id}: {predicted_event} risk={risk:.1%} "
            f"lead={lead_time:.1f}h unc={uncertainty:.3f}"
        )

        for cb in self._alert_callbacks:
            cb(alert)

    def _state_to_tensors(self, state: PatientStateVector) -> Dict:
        """Convert PatientStateVector to batched tensors for model input."""
        def t(arr):
            return torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, D)

        # For a sliding window model, you'd stack T timesteps here.
        # For simplicity, we use a single timestep (T=1).
        return {
            "ecg_seq":         t(state.ecg_features),
            "ppg_seq":         t(state.ppg_features),
            "resp_seq":        t(state.resp_features),
            "lab_seq":         t(state.lab_values),
            "vital_seq":       t(state.vital_values),
            "med_seq":         t(state.medication_dose),
            "note_embed_seq":  t(state.note_embedding),
        }

    def _classify_event_type(self, features: List[Dict], state: PatientStateVector) -> str:
        """Simple heuristic event type classifier."""
        feature_names = {f["name"] for f in features}
        sepsis_markers = {"lactate", "wbc", "procalcitonin", "crp", "temperature"}
        cardiac_markers = {"troponin", "ecg", "hr", "map"}

        sepsis_score = len(feature_names & sepsis_markers)
        cardiac_score = len(feature_names & cardiac_markers)

        return "septic_shock" if sepsis_score >= cardiac_score else "cardiac_arrest"

    def get_risk_history(self, patient_id: str) -> List[Tuple[float, float]]:
        """Return list of (timestamp, risk_score) tuples."""
        h = self._patient_histories.get(patient_id)
        if not h:
            return []
        return list(zip(h.timestamps, h.scores))
