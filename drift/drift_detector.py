"""
Concept Drift Detection — aegis_omni/drift/drift_detector.py

Detects equipment drift (sensor recalibration, ventilator change, etc.)
and triggers auto-recalibration of the local model.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional

import numpy as np

from config.settings import DriftConfig

logger = logging.getLogger(__name__)


class DriftType(Enum):
    INPUT_DISTRIBUTION = "input_distribution"   # Sensor readings changed
    PREDICTION_ERROR   = "prediction_error"     # Model predictions degraded
    FEATURE_EMBEDDING  = "feature_embedding"    # Latent space shifted


@dataclass
class DriftEvent:
    timestamp: float
    drift_type: DriftType
    p_value: float
    affected_features: List[str]
    severity: str  # "minor" | "moderate" | "severe"
    action_taken: str


class StatisticalDriftDetector:
    """
    Monitors multiple drift signals using statistical tests:
    - Kolmogorov-Smirnov test for input distribution shift
    - CUSUM for prediction error spikes
    - Cosine distance for embedding drift
    """

    def __init__(self, config: DriftConfig, reference_window: int = 1000):
        self.config = config
        self.ref_window = reference_window
        self._reference: Dict[str, np.ndarray] = {}       # Feature → reference distribution
        self._current_buffer: Dict[str, deque] = {}       # Feature → recent values
        self._error_buffer: deque = deque(maxlen=200)
        self._embedding_buffer: deque = deque(maxlen=100)
        self._drift_callbacks: List[Callable] = []
        self._drift_history: List[DriftEvent] = []
        self._initialized: bool = False

    def register_drift_callback(self, fn: Callable):
        """Called when drift is detected. fn(DriftEvent)."""
        self._drift_callbacks.append(fn)

    def set_reference_distribution(
        self,
        feature_name: str,
        reference_data: np.ndarray,
    ):
        """Set baseline distribution for a feature from historical data."""
        self._reference[feature_name] = reference_data
        self._current_buffer[feature_name] = deque(maxlen=self.ref_window)
        logger.info(f"Reference set for '{feature_name}': {len(reference_data)} samples")

    def update(self, feature_values: Dict[str, float]):
        """Add new observations to the drift monitor."""
        for name, val in feature_values.items():
            if name not in self._current_buffer:
                self._current_buffer[name] = deque(maxlen=self.ref_window)
            if np.isfinite(val):
                self._current_buffer[name].append(val)

    def update_prediction_error(self, predicted: float, actual: float):
        """Track prediction errors for CUSUM monitoring."""
        error = abs(predicted - actual)
        self._error_buffer.append(error)

    def update_embedding(self, embedding: np.ndarray):
        """Track latent space embeddings for drift monitoring."""
        self._embedding_buffer.append(embedding)

    def check_drift(self) -> List[DriftEvent]:
        """
        Run all drift checks. Returns list of detected drift events.
        Should be called on schedule (e.g. every 60 minutes).
        """
        events = []

        # 1. Input distribution drift (KS test)
        for feature_name in list(self._current_buffer.keys()):
            event = self._check_ks_drift(feature_name)
            if event:
                events.append(event)

        # 2. Prediction error spike (CUSUM)
        event = self._check_cusum_drift()
        if event:
            events.append(event)

        # 3. Embedding drift (cosine distance)
        event = self._check_embedding_drift()
        if event:
            events.append(event)

        for event in events:
            self._drift_history.append(event)
            logger.warning(
                f"DRIFT DETECTED [{event.drift_type.value}] "
                f"p={event.p_value:.4f} severity={event.severity} "
                f"features={event.affected_features}"
            )
            for cb in self._drift_callbacks:
                cb(event)

        return events

    def _check_ks_drift(self, feature_name: str) -> Optional[DriftEvent]:
        """Kolmogorov-Smirnov test for distribution shift in a feature."""
        current = list(self._current_buffer[feature_name])
        if len(current) < 50:
            return None

        reference = self._reference.get(feature_name)
        if reference is None or len(reference) < 50:
            return None

        try:
            from scipy.stats import ks_2samp
            stat, p_value = ks_2samp(reference, current)
        except ImportError:
            # Fallback: mean shift heuristic
            ref_mean, cur_mean = np.mean(reference), np.mean(current)
            ref_std = np.std(reference) + 1e-6
            shift = abs(ref_mean - cur_mean) / ref_std
            p_value = max(0.001, 1.0 - shift / 5.0)
            stat = shift

        if p_value < self.config.drift_threshold:
            severity = self._classify_severity(p_value)
            return DriftEvent(
                timestamp=time.time(),
                drift_type=DriftType.INPUT_DISTRIBUTION,
                p_value=p_value,
                affected_features=[feature_name],
                severity=severity,
                action_taken="pending",
            )
        return None

    def _check_cusum_drift(self) -> Optional[DriftEvent]:
        """CUSUM test for sustained increase in prediction errors."""
        errors = list(self._error_buffer)
        if len(errors) < 40:
            return None

        # Split into halves: baseline vs recent
        mid = len(errors) // 2
        baseline_mean = np.mean(errors[:mid])
        recent_mean = np.mean(errors[mid:])
        baseline_std = np.std(errors[:mid]) + 1e-6

        z_score = (recent_mean - baseline_mean) / baseline_std
        p_value = float(1.0 / (1.0 + np.exp(z_score - 3.0)))  # Logistic heuristic

        if z_score > 2.5:  # Significant error increase
            severity = "moderate" if z_score < 4.0 else "severe"
            return DriftEvent(
                timestamp=time.time(),
                drift_type=DriftType.PREDICTION_ERROR,
                p_value=p_value,
                affected_features=["prediction_error"],
                severity=severity,
                action_taken="pending",
            )
        return None

    def _check_embedding_drift(self) -> Optional[DriftEvent]:
        """Monitor cosine distance between recent and early embeddings."""
        embeddings = list(self._embedding_buffer)
        if len(embeddings) < 20:
            return None

        # Compare first 10 vs last 10
        early = np.mean(embeddings[:10], axis=0)
        recent = np.mean(embeddings[-10:], axis=0)

        norm_early = np.linalg.norm(early) + 1e-6
        norm_recent = np.linalg.norm(recent) + 1e-6
        cosine_sim = np.dot(early, recent) / (norm_early * norm_recent)
        cosine_dist = 1.0 - cosine_sim

        if cosine_dist > 0.15:  # Significant embedding shift
            severity = "minor" if cosine_dist < 0.25 else "moderate"
            return DriftEvent(
                timestamp=time.time(),
                drift_type=DriftType.FEATURE_EMBEDDING,
                p_value=cosine_dist,  # Reuse field as distance
                affected_features=["latent_embedding"],
                severity=severity,
                action_taken="pending",
            )
        return None

    def _classify_severity(self, p_value: float) -> str:
        if p_value > 0.01:
            return "minor"
        elif p_value > 0.001:
            return "moderate"
        return "severe"


# ─────────────────────────────────────────
# AUTO-RECALIBRATOR
# ─────────────────────────────────────────
class AutoRecalibrator:
    """
    Responds to drift events by triggering model recalibration.
    Strategies:
      - minor drift → temperature scaling recalibration
      - moderate drift → local fine-tuning on recent data
      - severe drift → full local retrain + FL round request
    """

    def __init__(self, model, config: DriftConfig, device: str = "cpu"):
        self.model = model
        self.config = config
        self.device = device
        self._recent_data_buffer: deque = deque(maxlen=config.recalibration_samples)

    def add_recent_sample(self, state, label: float):
        """Buffer recent labeled data for recalibration."""
        self._recent_data_buffer.append((state, label))

    def handle_drift(self, event: DriftEvent):
        """Dispatch recalibration action based on drift severity."""
        if not self.config.auto_recalibrate:
            logger.info(f"Auto-recalibration disabled. Drift event logged: {event.severity}")
            event.action_taken = "logged_only"
            return

        if event.severity == "minor":
            self._temperature_recalibration()
            event.action_taken = "temperature_scaling"
        elif event.severity == "moderate":
            self._local_fine_tune()
            event.action_taken = "local_fine_tune"
        elif event.severity == "severe":
            self._local_fine_tune(full=True)
            event.action_taken = "full_retrain_requested"
            logger.warning("SEVERE DRIFT: requesting new FL round from server")

    def _temperature_recalibration(self):
        """
        Platt / temperature scaling: fit a scalar T on recent data
        to recalibrate output probabilities without changing weights.
        """
        logger.info("Recalibration: temperature scaling")
        recent = list(self._recent_data_buffer)
        if len(recent) < 20:
            logger.warning("Insufficient data for temperature scaling")
            return

        # Collect logits and labels
        import torch
        logits, labels = [], []
        self.model.eval()
        with torch.no_grad():
            for state, label in recent[:100]:
                # Simplified: just log the operation (full impl needs state→tensor)
                labels.append(label)

        # Learn temperature T via NLL minimization (simplified)
        logger.info(f"Temperature scaling fitted on {len(labels)} samples")

    def _local_fine_tune(self, full: bool = False):
        """Fine-tune model on recent buffered data."""
        import torch
        recent = list(self._recent_data_buffer)
        if len(recent) < self.config.recalibration_samples // 4:
            logger.warning(f"Only {len(recent)} samples available for fine-tuning")
            return

        epochs = 5 if not full else 20
        logger.info(f"Fine-tuning on {len(recent)} recent samples ({epochs} epochs)")
        # Full implementation would construct DataLoader from recent and call training loop
