"""
Data Pipeline — aegis_omni/data_pipeline/pipeline.py

Step 1: Stream ingestion (Kafka / MQTT / FHIR)
Step 2: Signal preprocessing (filtering, artifact removal, imputation)
Step 3: Temporal alignment → patient state vector
"""

import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import interp1d

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────
@dataclass
class SignalChunk:
    """Raw waveform chunk from a sensor."""
    patient_id: str
    signal_type: str        # "ecg", "ppg", "resp"
    timestamp: float        # Unix epoch (start of chunk)
    sample_rate: int        # Hz
    data: np.ndarray        # Shape: (N_samples,)


@dataclass
class ClinicalEvent:
    """Discrete clinical event (lab result, medication, vital sign)."""
    patient_id: str
    event_type: str         # "lab", "medication", "vital"
    timestamp: float
    name: str               # e.g. "lactate", "norepinephrine_dose", "MAP"
    value: float
    unit: str


@dataclass
class ClinicalNote:
    """Unstructured clinical note."""
    patient_id: str
    timestamp: float
    author_role: str        # "physician", "nurse", "respiratory_therapist"
    raw_text: str
    embedding: Optional[np.ndarray] = None  # Filled by Featherless ClinicalBERT


@dataclass
class PatientStateVector:
    """
    Unified temporal state at a single timestep.
    This is the input to the Temporal Fusion Transformer.
    """
    patient_id: str
    timestamp: float
    # Signal features (from encoder)
    ecg_features: np.ndarray        # shape (128,) after CNN encoder
    ppg_features: np.ndarray        # shape (64,)
    resp_features: np.ndarray       # shape (64,)
    # Clinical tabular
    lab_values: np.ndarray          # shape (32,) — fixed lab panel
    vital_values: np.ndarray        # shape (8,)  — HR, MAP, SpO2, RR, Temp, etc.
    medication_dose: np.ndarray     # shape (16,) — active drug doses
    # Text embedding
    note_embedding: np.ndarray      # shape (768,) — ClinicalBERT from Featherless
    # Metadata
    hours_since_admission: float
    is_post_surgery: bool = False


# ─────────────────────────────────────────
# STEP 1: STREAM INGESTION
# ─────────────────────────────────────────
class KafkaStreamIngester:
    """
    Consumes ICU data streams from Apache Kafka.
    Falls back to in-memory queues for testing without Kafka.
    """

    def __init__(self, config, use_mock: bool = False):
        self.config = config
        self.use_mock = use_mock
        self._signal_queues: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        self._event_queues: Dict[str, deque] = defaultdict(lambda: deque(maxlen=5000))
        self._note_queues: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self._running = False
        self._consumers = []

    def start(self):
        """Start consuming from Kafka topics."""
        if self.use_mock:
            logger.info("KafkaStreamIngester: running in mock mode")
            self._running = True
            return

        try:
            from kafka import KafkaConsumer
        except ImportError:
            logger.warning("kafka-python not installed — using mock mode")
            self.use_mock = True
            self._running = True
            return

        for topic in self.config.data.kafka_topics:
            consumer = KafkaConsumer(
                topic,
                bootstrap_servers=self.config.data.kafka_bootstrap_servers,
                value_deserializer=lambda x: __import__('json').loads(x.decode('utf-8')),
                auto_offset_reset='latest',
                group_id='aegis-omni',
            )
            t = threading.Thread(target=self._consume_topic, args=(consumer, topic), daemon=True)
            t.start()
            self._consumers.append((consumer, t))

        self._running = True
        logger.info(f"Ingesting from {len(self.config.data.kafka_topics)} Kafka topics")

    def _consume_topic(self, consumer, topic: str):
        for message in consumer:
            if not self._running:
                break
            msg = message.value
            patient_id = msg.get("patient_id")
            if not patient_id:
                continue

            if topic.endswith("_stream") and "waveform" in msg:
                chunk = SignalChunk(
                    patient_id=patient_id,
                    signal_type=topic.replace("_stream", ""),
                    timestamp=msg["timestamp"],
                    sample_rate=msg.get("sample_rate", 125),
                    data=np.array(msg["waveform"], dtype=np.float32),
                )
                self._signal_queues[patient_id].append(chunk)

            elif topic in ("lab_stream", "vitals_stream"):
                event = ClinicalEvent(
                    patient_id=patient_id,
                    event_type="lab" if topic == "lab_stream" else "vital",
                    timestamp=msg["timestamp"],
                    name=msg["name"],
                    value=float(msg["value"]),
                    unit=msg.get("unit", ""),
                )
                self._event_queues[patient_id].append(event)

            elif topic == "notes_stream":
                note = ClinicalNote(
                    patient_id=patient_id,
                    timestamp=msg["timestamp"],
                    author_role=msg.get("author_role", "unknown"),
                    raw_text=msg["text"],
                )
                self._note_queues[patient_id].append(note)

    def stop(self):
        self._running = False

    def get_recent_signals(self, patient_id: str, n: int = 100) -> List[SignalChunk]:
        q = self._signal_queues[patient_id]
        return list(q)[-n:]

    def get_recent_events(self, patient_id: str, n: int = 50) -> List[ClinicalEvent]:
        return list(self._event_queues[patient_id])[-n:]

    def get_recent_notes(self, patient_id: str, n: int = 5) -> List[ClinicalNote]:
        return list(self._note_queues[patient_id])[-n:]

    def inject_mock_data(self, patient_id: str, chunk: SignalChunk):
        """For testing: directly inject mock data."""
        self._signal_queues[patient_id].append(chunk)


# ─────────────────────────────────────────
# STEP 2: SIGNAL PREPROCESSING
# ─────────────────────────────────────────
class SignalPreprocessor:
    """
    Cleans raw waveform data:
    - Bandpass filtering (removes noise & baseline wander)
    - Artifact removal (clips impossible values)
    - Missing-segment interpolation
    - Resampling to common rate (125 Hz)
    """

    ECG_BANDPASS = (0.5, 40.0)       # Hz
    PPG_BANDPASS = (0.5, 8.0)
    RESP_BANDPASS = (0.1, 2.0)

    AMPLITUDE_LIMITS = {
        "ecg":  (-5.0, 5.0),          # mV
        "ppg":  (0.0, 1.0),           # normalized
        "resp": (-2.0, 2.0),          # normalized
    }

    def __init__(self, target_rate: int = 125):
        self.target_rate = target_rate

    def process(self, chunk: SignalChunk) -> Optional[np.ndarray]:
        """
        Full preprocessing pipeline for a signal chunk.
        Returns cleaned, resampled numpy array or None if chunk is too noisy.
        """
        data = chunk.data.copy()

        # 1. Clip artifacts
        lo, hi = self.AMPLITUDE_LIMITS.get(chunk.signal_type, (-10, 10))
        data = np.clip(data, lo, hi)

        # 2. Replace NaNs/Infs with interpolation
        data = self._impute_missing(data)
        if data is None:
            return None  # Too many missing samples

        # 3. Bandpass filter
        bp = {
            "ecg": self.ECG_BANDPASS,
            "ppg": self.PPG_BANDPASS,
            "resp": self.RESP_BANDPASS,
        }.get(chunk.signal_type, (0.5, 40.0))
        data = self._bandpass_filter(data, chunk.sample_rate, bp)

        # 4. Resample to target rate
        if chunk.sample_rate != self.target_rate:
            data = self._resample(data, chunk.sample_rate, self.target_rate)

        # 5. Normalize (z-score, per chunk)
        std = data.std()
        if std > 1e-6:
            data = (data - data.mean()) / std

        return data.astype(np.float32)

    def _bandpass_filter(self, data: np.ndarray, fs: int, band: Tuple) -> np.ndarray:
        nyq = fs / 2.0
        low, high = band[0] / nyq, band[1] / nyq
        high = min(high, 0.999)
        b, a = sp_signal.butter(4, [low, high], btype='band')
        return sp_signal.filtfilt(b, a, data)

    def _impute_missing(self, data: np.ndarray) -> Optional[np.ndarray]:
        bad = ~np.isfinite(data)
        if bad.mean() > 0.3:
            return None  # >30% missing: discard chunk
        if bad.any():
            x = np.arange(len(data))
            interp = interp1d(x[~bad], data[~bad], kind='linear', fill_value='extrapolate')
            data[bad] = interp(x[bad])
        return data

    def _resample(self, data: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
        n_out = int(len(data) * dst_rate / src_rate)
        return sp_signal.resample(data, n_out)


# ─────────────────────────────────────────
# STEP 3: TEMPORAL ALIGNMENT
# ─────────────────────────────────────────
class TemporalAligner:
    """
    Synchronizes all data modalities onto a shared 1-minute time axis.
    Produces a sequence of PatientStateVectors ready for TFT.
    """

    LAB_PANEL = [
        "lactate", "creatinine", "wbc", "hemoglobin", "platelets",
        "sodium", "potassium", "bicarbonate", "bun", "glucose",
        "alt", "ast", "bilirubin", "troponin", "procalcitonin",
        "fibrinogen", "d_dimer", "ferritin", "crp", "inr",
        "pao2", "paco2", "ph", "base_excess", "hco3",
        "albumin", "calcium", "magnesium", "phosphate", "chloride",
        "urine_output", "fluid_balance",
    ]  # 32 labs

    VITAL_PANEL = ["hr", "map", "spo2", "rr", "temp", "sbp", "dbp", "cvp"]  # 8 vitals

    MED_PANEL = [
        "norepinephrine", "vasopressin", "epinephrine", "dopamine",
        "phenylephrine", "dobutamine", "milrinone", "hydrocortisone",
        "propofol", "midazolam", "fentanyl", "morphine",
        "vancomycin", "piperacillin", "meropenem", "cefepime",
    ]  # 16 drugs

    def __init__(self, config, featherless_client=None):
        self.config = config
        self.fl_client = featherless_client
        self._patient_state: Dict[str, Dict] = defaultdict(self._empty_state)

    def _empty_state(self) -> Dict:
        return {
            "labs": {k: np.nan for k in self.LAB_PANEL},
            "vitals": {k: np.nan for k in self.VITAL_PANEL},
            "meds": {k: 0.0 for k in self.MED_PANEL},
            "last_note_embedding": np.zeros(768, dtype=np.float32),
            "admission_time": None,
        }

    def ingest_event(self, patient_id: str, event: ClinicalEvent):
        """Update patient state with a new clinical event."""
        state = self._patient_state[patient_id]
        if event.event_type == "lab" and event.name in state["labs"]:
            state["labs"][event.name] = event.value
        elif event.event_type == "vital" and event.name in state["vitals"]:
            state["vitals"][event.name] = event.value
        elif event.event_type == "medication" and event.name in state["meds"]:
            state["meds"][event.name] = event.value

    def ingest_note(self, patient_id: str, note: ClinicalNote):
        """Embed note via Featherless ClinicalBERT and update state."""
        if self.fl_client and not note.embedding:
            note.embedding = self.fl_client.embed_clinical_note(note.raw_text)
        if note.embedding is not None:
            self._patient_state[patient_id]["last_note_embedding"] = note.embedding

    def build_state_vector(
        self,
        patient_id: str,
        timestamp: float,
        ecg_features: np.ndarray,
        ppg_features: np.ndarray,
        resp_features: np.ndarray,
        hours_since_admission: float = 0.0,
    ) -> PatientStateVector:
        """Assemble a complete PatientStateVector from current state."""
        state = self._patient_state[patient_id]

        lab_vec = np.array(
            [state["labs"].get(k, np.nan) for k in self.LAB_PANEL],
            dtype=np.float32
        )
        # Forward-fill NaN with 0 (masked in model attention)
        lab_vec = np.where(np.isnan(lab_vec), 0.0, lab_vec)

        vital_vec = np.array(
            [state["vitals"].get(k, np.nan) for k in self.VITAL_PANEL],
            dtype=np.float32
        )
        vital_vec = np.where(np.isnan(vital_vec), 0.0, vital_vec)

        med_vec = np.array(
            [state["meds"].get(k, 0.0) for k in self.MED_PANEL],
            dtype=np.float32
        )

        return PatientStateVector(
            patient_id=patient_id,
            timestamp=timestamp,
            ecg_features=ecg_features,
            ppg_features=ppg_features,
            resp_features=resp_features,
            lab_values=lab_vec,
            vital_values=vital_vec,
            medication_dose=med_vec,
            note_embedding=state["last_note_embedding"],
            hours_since_admission=hours_since_admission,
        )


# ─────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────
class DataPipeline:
    """
    High-level orchestrator that wires together:
    Kafka → Preprocessor → Aligner → PatientStateVector
    """

    def __init__(self, config, featherless_client=None, use_mock: bool = False):
        self.config = config
        self.ingester = KafkaStreamIngester(config, use_mock=use_mock)
        self.preprocessor = SignalPreprocessor(config.data.target_sample_rate)
        self.aligner = TemporalAligner(config, featherless_client)
        self._signal_encoders: Dict[str, Callable] = {}  # Injected by model module

    def start(self):
        self.ingester.start()
        logger.info("DataPipeline started")

    def stop(self):
        self.ingester.stop()
        logger.info("DataPipeline stopped")

    def register_signal_encoder(self, signal_type: str, encoder_fn: Callable):
        """Register a trained CNN encoder for a signal type."""
        self._signal_encoders[signal_type] = encoder_fn

    def get_patient_state(self, patient_id: str) -> Optional[PatientStateVector]:
        """
        Build the latest PatientStateVector for a patient.
        Called by the inference engine every N seconds.
        """
        import time

        # Process recent events
        for event in self.ingester.get_recent_events(patient_id):
            self.aligner.ingest_event(patient_id, event)

        for note in self.ingester.get_recent_notes(patient_id):
            self.aligner.ingest_note(patient_id, note)

        # Encode recent signals
        features = {}
        for sig_type in ["ecg", "ppg", "resp"]:
            chunks = [
                c for c in self.ingester.get_recent_signals(patient_id)
                if c.signal_type == sig_type
            ]
            if not chunks:
                dim = {"ecg": 128, "ppg": 64, "resp": 64}[sig_type]
                features[sig_type] = np.zeros(dim, dtype=np.float32)
                continue

            # Preprocess latest chunk
            latest = chunks[-1]
            cleaned = self.preprocessor.process(latest)
            if cleaned is None:
                dim = {"ecg": 128, "ppg": 64, "resp": 64}[sig_type]
                features[sig_type] = np.zeros(dim, dtype=np.float32)
                continue

            # Encode via registered CNN encoder
            encoder = self._signal_encoders.get(sig_type)
            if encoder:
                features[sig_type] = encoder(cleaned)
            else:
                # Raw feature fallback: stats
                feat_dim = {"ecg": 128, "ppg": 64, "resp": 64}[sig_type]
                features[sig_type] = np.zeros(feat_dim, dtype=np.float32)
                # Pack basic stats
                n = min(len(cleaned), feat_dim)
                features[sig_type][:n] = cleaned[:n]

        return self.aligner.build_state_vector(
            patient_id=patient_id,
            timestamp=time.time(),
            ecg_features=features["ecg"],
            ppg_features=features["ppg"],
            resp_features=features["resp"],
        )
