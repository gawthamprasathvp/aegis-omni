"""
Project Aegis-Omni — Main Entry Point
aegis_omni/main.py

Wires together:
  1. Featherless AI client (clinical NLP)
  2. Data pipeline (Kafka → preprocessing → temporal alignment)
  3. Multi-modal fusion model + ensemble
  4. Real-time inference engine
  5. Drift detection + auto-recalibration
  6. Federated learning client

Usage:
  # Run inference server (hospital node)
  python main.py --mode inference --hospital-id HOSP_001

  # Run FL client (join training round)
  python main.py --mode federated --hospital-id HOSP_001

  # Run health check
  python main.py --mode health-check
"""

import argparse
import logging
import sys
import time
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("aegis_omni.main")


def build_system(hospital_id: str, use_mock: bool = False):
    """Instantiate and wire all system components."""
    from config.settings import AegisConfig
    from utils.featherless_client import FeatherlessClient
    from data_pipeline.pipeline import DataPipeline
    from models.fusion_model import AegisOmniModel, AegisEnsemble, ModelConfig
    from inference.engine import AegisInferenceEngine
    from explainability.shap_explainer import SHAPExplainer
    from drift.drift_detector import StatisticalDriftDetector, AutoRecalibrator

    # ── Config ──
    config = AegisConfig(hospital_id=hospital_id)

    # ── Featherless AI ──
    fl_client = FeatherlessClient(config.featherless)
    health = fl_client.health_check()
    logger.info(f"Featherless AI health: {health}")

    # ── Data Pipeline ──
    pipeline = DataPipeline(config, featherless_client=fl_client, use_mock=use_mock)
    pipeline.start()

    # ── Model Ensemble (N=3) ──
    models = []
    for i in range(config.model.num_ensemble_models):
        m = AegisOmniModel(config.model)
        # In production: load weights from checkpoint
        # m.load_state_dict(torch.load(f"checkpoints/model_{i}.pt"))
        m.eval()
        models.append(m)

    ensemble = AegisEnsemble(models)

    # ── SHAP Explainer ──
    shap = SHAPExplainer(models[0], device=config.device)

    # ── Drift Detector ──
    drift_detector = StatisticalDriftDetector(config.drift)
    recalibrator = AutoRecalibrator(models[0], config.drift, config.device)
    drift_detector.register_drift_callback(recalibrator.handle_drift)

    # ── Inference Engine ──
    engine = AegisInferenceEngine(
        config=config,
        model_ensemble=ensemble,
        data_pipeline=pipeline,
        featherless_client=fl_client,
        shap_explainer=shap,
        device=config.device,
    )

    return {
        "config": config,
        "featherless": fl_client,
        "pipeline": pipeline,
        "ensemble": ensemble,
        "engine": engine,
        "drift_detector": drift_detector,
        "recalibrator": recalibrator,
    }


def run_inference_server(hospital_id: str, patient_ids: List[str], use_mock: bool = False):
    """Run the real-time inference server."""
    logger.info(f"Starting Aegis-Omni inference server | Hospital: {hospital_id}")
    system = build_system(hospital_id, use_mock=use_mock)

    engine = system["engine"]

    # Register alert handler
    def on_alert(alert):
        print("\n" + "═" * 60)
        print(f"🚨 [{alert.alert_tier}] PATIENT {alert.patient_id}")
        print(f"   Event:       {alert.predicted_event}")
        print(f"   Risk:        {alert.risk_score:.1%} (±{alert.uncertainty:.2f})")
        print(f"   Lead time:   {alert.lead_time_hours:.1f} hours")
        print(f"   CI:          [{alert.confidence_interval[0]:.1%}, {alert.confidence_interval[1]:.1%}]")
        print(f"\n   EXPLANATION:\n   {alert.explanation}")
        print(f"\n   COUNTERFACTUAL:\n   {alert.counterfactual}")
        print(f"\n   ACTIONS:")
        for action in alert.recommended_actions:
            print(f"   → {action}")
        print("═" * 60 + "\n")

    engine.register_alert_callback(on_alert)
    engine.start(patient_ids)

    # Schedule drift checks
    drift_check_interval = system["config"].drift.check_interval_minutes * 60
    last_drift_check = time.time()

    logger.info(f"Monitoring {len(patient_ids)} patients | Drift check every {drift_check_interval//60}min")

    try:
        while True:
            time.sleep(10)
            if time.time() - last_drift_check > drift_check_interval:
                events = system["drift_detector"].check_drift()
                if events:
                    logger.warning(f"Drift events: {[e.severity for e in events]}")
                last_drift_check = time.time()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        engine.stop()
        system["pipeline"].stop()


def run_federated_client(hospital_id: str):
    """Run federated learning client to join a training round."""
    logger.info(f"Starting FL client | Hospital: {hospital_id}")
    system = build_system(hospital_id, use_mock=True)

    from federated.fl_components import AegisFlowerClient
    from torch.utils.data import DataLoader, TensorDataset
    import torch

    # Mock data loaders (replace with real hospital data)
    dummy_X = torch.randn(100, 56)
    dummy_y = torch.randint(0, 2, (100,)).float()
    loader = DataLoader(TensorDataset(dummy_X, dummy_y), batch_size=16, shuffle=True)

    fl_client = AegisFlowerClient(
        config=system["config"].federated,
        model=system["ensemble"].models[0],
        train_loader=loader,
        val_loader=loader,
        hospital_id=hospital_id,
        device=system["config"].device,
    )
    fl_client.start()


def run_health_check():
    """Verify all system dependencies and connections."""
    print("\n" + "═" * 50)
    print("  Project Aegis-Omni — Health Check")
    print("═" * 50)

    checks = {}

    # Featherless AI
    try:
        from utils.featherless_client import FeatherlessClient
        from config.settings import FeatherlessConfig
        client = FeatherlessClient(FeatherlessConfig())
        result = client.health_check()
        checks["Featherless AI"] = "✓ " + result.get("status", "unknown")
    except Exception as e:
        checks["Featherless AI"] = f"✗ {e}"

    # PyTorch
    try:
        import torch
        checks["PyTorch"] = f"✓ {torch.__version__}"
    except ImportError:
        checks["PyTorch"] = "✗ not installed"

    # scipy
    try:
        import scipy
        checks["SciPy"] = f"✓ {scipy.__version__}"
    except ImportError:
        checks["SciPy"] = "✗ not installed"

    # Kafka
    try:
        import kafka
        checks["kafka-python"] = "✓ available"
    except ImportError:
        checks["kafka-python"] = "✗ not installed (pip install kafka-python)"

    # Flower
    try:
        import flwr
        checks["Flower (FL)"] = f"✓ {flwr.__version__}"
    except ImportError:
        checks["Flower (FL)"] = "✗ not installed (pip install flwr)"

    # SHAP
    try:
        import shap
        checks["SHAP"] = "✓ available"
    except ImportError:
        checks["SHAP"] = "✗ not installed (pip install shap)"

    for name, status in checks.items():
        print(f"  {name:<25} {status}")

    print("═" * 50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Aegis-Omni — Critical Care AI")
    parser.add_argument("--mode", choices=["inference", "federated", "health-check"],
                        default="health-check")
    parser.add_argument("--hospital-id", default="HOSPITAL_001")
    parser.add_argument("--patients", nargs="+", default=["P001", "P002", "P003"],
                        help="Patient IDs to monitor")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock data (no Kafka required)")
    args = parser.parse_args()

    if args.mode == "health-check":
        run_health_check()
    elif args.mode == "inference":
        run_inference_server(args.hospital_id, args.patients, use_mock=args.mock)
    elif args.mode == "federated":
        run_federated_client(args.hospital_id)
