"""
Project Aegis-Omni — Central Configuration
Featherless AI is used as the LLM inference backend for:
  - Clinical note embeddings (ClinicalBERT-class models)
  - Counterfactual explanation generation
  - Alert narrative synthesis
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


# ─────────────────────────────────────────
# FEATHERLESS AI CONFIG
# ─────────────────────────────────────────
@dataclass
class FeatherlessConfig:
    """
    Featherless AI provides serverless inference for open-source models.
    We use it for:
      1. Clinical text embedding  (e.g. medicalai/ClinicalBERT)
      2. Counterfactual reasoning (e.g. mistralai/Mistral-7B-Instruct-v0.3)
      3. Alert narrative generation
    """
    api_key: str = os.getenv("FEATHERLESS_API_KEY", "rc_b9e738f41cf4bd6166fc59c56afa66ab424150add39b641d2709cf88959bd2d2")
    base_url: str = "https://api.featherless.ai/v1"

    # Model IDs available on Featherless
    clinical_embed_model: str = "emilyalsentzer/Bio_ClinicalBERT"
    reasoning_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    summarization_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    max_tokens: int = 512
    temperature: float = 0.2        # Low temp for clinical precision
    timeout_seconds: int = 30


# ─────────────────────────────────────────
# DATA PIPELINE CONFIG
# ─────────────────────────────────────────
@dataclass
class DataConfig:
    # Signal sampling
    ecg_sample_rate: int = 500          # Hz
    ppg_sample_rate: int = 125          # Hz
    resp_sample_rate: int = 125         # Hz
    target_sample_rate: int = 125       # Resampled common rate

    # Window sizes
    signal_window_seconds: int = 30     # 30s context window
    prediction_horizon_hours: int = 6   # Predict 6h ahead
    inference_interval_seconds: int = 60  # Re-score every 60s

    # Missing data
    max_gap_impute_minutes: int = 15    # Impute gaps up to 15 min
    missing_lab_strategy: str = "carry_forward"  # or "mean", "zero"

    # Kafka / MQTT
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topics: List[str] = field(default_factory=lambda: [
        "ecg_stream", "ppg_stream", "resp_stream",
        "vitals_stream", "lab_stream", "notes_stream"
    ])
    mqtt_broker: str = "localhost:1883"
    fhir_base_url: str = "http://localhost:8080/fhir/R4"


# ─────────────────────────────────────────
# MODEL CONFIG
# ─────────────────────────────────────────
@dataclass
class ModelConfig:
    # Signal encoder (local CNN/Transformer)
    ecg_cnn_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    ecg_kernel_sizes: List[int] = field(default_factory=lambda: [7, 5, 3])
    ecg_embed_dim: int = 128

    # Lab encoder
    lab_features: int = 32             # Number of lab value types
    lab_embed_dim: int = 64

    # Text encoder — uses Featherless AI
    text_embed_dim: int = 768          # ClinicalBERT output

    # Fusion Transformer
    fusion_d_model: int = 256
    fusion_nhead: int = 8
    fusion_layers: int = 4
    fusion_dropout: float = 0.1
    fusion_max_seq_len: int = 360      # 6h at 1-min intervals

    # Output head
    num_risk_classes: int = 2          # Critical / Not Critical
    calibrate_with_temperature: bool = True

    # Ensemble
    num_ensemble_models: int = 3
    ensemble_strategy: str = "weighted_avg"  # or "majority_vote"


# ─────────────────────────────────────────
# FEDERATED LEARNING CONFIG
# ─────────────────────────────────────────
@dataclass
class FederatedConfig:
    framework: str = "flower"           # "flower" or "tensorflow_federated"
    num_rounds: int = 100
    min_clients_per_round: int = 3
    fraction_fit: float = 0.5

    # Privacy
    differential_privacy: bool = True
    dp_noise_multiplier: float = 1.1
    dp_max_grad_norm: float = 1.0

    # Byzantine robustness
    aggregation_strategy: str = "krum"  # "krum", "median", "fedavg"
    byzantine_fraction: float = 0.2

    # Server
    server_address: str = "0.0.0.0:8080"


# ─────────────────────────────────────────
# ALERT / FDR CONFIG
# ─────────────────────────────────────────
@dataclass
class AlertConfig:
    risk_threshold: float = 0.65        # Initial alert threshold
    sustained_high_risk_minutes: int = 5  # Must be high for 5+ min
    target_fdr: float = 0.05           # < 5% false discovery rate
    temporal_smoothing_window: int = 5  # Rolling average over N scores
    min_confidence: float = 0.70        # Reject low-confidence predictions
    patient_baseline_lookback_hours: int = 24  # Calibrate to last 24h


# ─────────────────────────────────────────
# DRIFT DETECTION CONFIG
# ─────────────────────────────────────────
@dataclass
class DriftConfig:
    method: str = "evidently"           # or "river"
    check_interval_minutes: int = 60
    drift_threshold: float = 0.05       # p-value threshold
    auto_recalibrate: bool = True
    recalibration_samples: int = 500


# ─────────────────────────────────────────
# MASTER CONFIG
# ─────────────────────────────────────────
@dataclass
class AegisConfig:
    featherless: FeatherlessConfig = field(default_factory=FeatherlessConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)

    hospital_id: str = "HOSPITAL_001"
    log_level: str = "INFO"
    device: str = "cuda"                # "cuda" or "cpu"


# Singleton
config = AegisConfig()
