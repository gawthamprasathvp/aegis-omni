"""
Federated Learning — aegis_omni/federated/fl_server.py + fl_client.py

Uses Flower (flwr) framework for privacy-preserving multi-hospital training.
- Differential privacy noise on gradients
- Krum Byzantine-robust aggregation
- Secure weight-only sharing (no raw patient data leaves hospital)
"""

import logging
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.settings import FederatedConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# DIFFERENTIAL PRIVACY NOISE INJECTOR
# ─────────────────────────────────────────
class DifferentialPrivacyClipper:
    """
    Clips gradients and injects calibrated Gaussian noise for ε-δ DP.
    Implements the DP-SGD mechanism (Abadi et al. 2016).
    """

    def __init__(self, noise_multiplier: float, max_grad_norm: float):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm

    def clip_and_noise(self, model: nn.Module) -> None:
        """Apply to model gradients in-place after backward()."""
        total_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.max_grad_norm
        )
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * self.noise_multiplier * self.max_grad_norm
                param.grad += noise

        logger.debug(f"DP: grad_norm={total_norm:.4f}, noise_scale={self.noise_multiplier * self.max_grad_norm:.4f}")


# ─────────────────────────────────────────
# BYZANTINE-ROBUST AGGREGATION (KRUM)
# ─────────────────────────────────────────
def krum_aggregate(
    weight_updates: List[List[np.ndarray]],
    byzantine_fraction: float = 0.2,
) -> List[np.ndarray]:
    """
    Krum aggregation: selects the update most similar to its neighbors.
    Robust against up to f Byzantine clients where f < n/2.

    Args:
        weight_updates: List of weight arrays per client
        byzantine_fraction: Assumed fraction of malicious clients

    Returns:
        Aggregated weights
    """
    n = len(weight_updates)
    f = int(n * byzantine_fraction)
    k = n - f - 2  # Number of neighbors to consider

    if k < 1 or n < 3:
        # Not enough clients for Krum — fall back to federated averaging
        logger.warning("Too few clients for Krum — using FedAvg")
        return fedavg(weight_updates)

    # Flatten each client's weights to a single vector
    flat_updates = []
    for update in weight_updates:
        flat = np.concatenate([w.flatten() for w in update])
        flat_updates.append(flat)

    # Compute pairwise L2 distances
    n_clients = len(flat_updates)
    scores = np.zeros(n_clients)
    for i in range(n_clients):
        distances = []
        for j in range(n_clients):
            if i != j:
                dist = np.linalg.norm(flat_updates[i] - flat_updates[j]) ** 2
                distances.append(dist)
        distances.sort()
        scores[i] = sum(distances[:k])

    # Select client with minimum score (most central)
    best_client = int(np.argmin(scores))
    logger.info(f"Krum: selected client {best_client} (score={scores[best_client]:.4f})")
    return weight_updates[best_client]


def fedavg(weight_updates: List[List[np.ndarray]]) -> List[np.ndarray]:
    """Standard federated averaging."""
    n = len(weight_updates)
    averaged = []
    for layer_idx in range(len(weight_updates[0])):
        layer_avg = sum(w[layer_idx] for w in weight_updates) / n
        averaged.append(layer_avg)
    return averaged


# ─────────────────────────────────────────
# FLOWER FL SERVER
# ─────────────────────────────────────────
class AegisFlowerServer:
    """
    Federated learning server using Flower.
    Coordinates training rounds across hospital nodes.
    """

    def __init__(self, config: FederatedConfig, initial_model_params: List[np.ndarray]):
        self.config = config
        self.global_params = initial_model_params
        self.round_num = 0
        self._round_updates: List[Tuple[int, List[np.ndarray]]] = []

    def start(self):
        """Start the Flower server (requires flwr installed)."""
        try:
            import flwr as fl
        except ImportError:
            logger.error("Flower not installed. Run: pip install flwr")
            return

        strategy = self._build_strategy()
        fl.server.start_server(
            server_address=self.config.server_address,
            config=fl.server.ServerConfig(num_rounds=self.config.num_rounds),
            strategy=strategy,
        )

    def _build_strategy(self):
        """Build Flower strategy with Byzantine robustness."""
        try:
            import flwr as fl

            class AegisStrategy(fl.server.strategy.FedAvg):
                def __init__(self, fl_config: FederatedConfig, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.fl_config = fl_config

                def aggregate_fit(self, server_round, results, failures):
                    # Extract weights
                    updates = [
                        [np.array(v) for v in parameters_to_ndarrays(result.parameters)]
                        for _, result in results
                    ]

                    if self.fl_config.aggregation_strategy == "krum":
                        aggregated = krum_aggregate(updates, self.fl_config.byzantine_fraction)
                    else:
                        aggregated = fedavg(updates)

                    logger.info(f"Round {server_round}: aggregated {len(updates)} clients via {self.fl_config.aggregation_strategy}")
                    return ndarrays_to_parameters(aggregated), {}

            from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
            return AegisStrategy(
                fl_config=self.config,
                min_fit_clients=self.config.min_clients_per_round,
                min_evaluate_clients=2,
                min_available_clients=self.config.min_clients_per_round,
                fraction_fit=self.config.fraction_fit,
            )
        except Exception as e:
            logger.error(f"Failed to build Flower strategy: {e}")
            return None


# ─────────────────────────────────────────
# FLOWER FL CLIENT (runs at each hospital)
# ─────────────────────────────────────────
class AegisFlowerClient:
    """
    Hospital-side federated learning client.
    Trains the model locally on hospital data, applies DP noise, sends updates.
    """

    def __init__(
        self,
        config: FederatedConfig,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        hospital_id: str,
        device: str = "cpu",
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.hospital_id = hospital_id
        self.device = device
        self.dp = DifferentialPrivacyClipper(
            config.dp_noise_multiplier, config.dp_max_grad_norm
        ) if config.differential_privacy else None

    def start(self, server_address: Optional[str] = None):
        """Connect to FL server and start training."""
        try:
            import flwr as fl
        except ImportError:
            logger.error("Flower not installed. Run: pip install flwr")
            return

        addr = server_address or self.config.server_address
        fl.client.start_numpy_client(
            server_address=addr,
            client=self._build_flower_client(),
        )

    def _build_flower_client(self):
        """Build a Flower NumPy client wrapping local training."""
        try:
            import flwr as fl
            from flwr.common import NDArrays, Scalar

            hospital_id = self.hospital_id
            model = self.model
            train_loader = self.train_loader
            val_loader = self.val_loader
            dp = self.dp
            device = self.device

            class HospitalClient(fl.client.NumPyClient):
                def get_parameters(self, config) -> NDArrays:
                    return [val.cpu().numpy() for _, val in model.state_dict().items()]

                def set_parameters(self, parameters: NDArrays):
                    params_dict = zip(model.state_dict().keys(), parameters)
                    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
                    model.load_state_dict(state_dict, strict=True)

                def fit(self, parameters: NDArrays, config) -> Tuple[NDArrays, int, Dict]:
                    self.set_parameters(parameters)
                    loss = _train_one_round(model, train_loader, dp, device)
                    logger.info(f"[{hospital_id}] FL round loss: {loss:.4f}")
                    return self.get_parameters(config={}), len(train_loader.dataset), {"loss": loss}

                def evaluate(self, parameters: NDArrays, config) -> Tuple[float, int, Dict]:
                    self.set_parameters(parameters)
                    loss, auroc = _evaluate(model, val_loader, device)
                    return loss, len(val_loader.dataset), {"auroc": auroc}

            return HospitalClient()

        except Exception as e:
            logger.error(f"Failed to build Flower client: {e}")
            return None


# ─────────────────────────────────────────
# LOCAL TRAINING / EVAL HELPERS
# ─────────────────────────────────────────
def _train_one_round(
    model: nn.Module,
    loader: DataLoader,
    dp_clipper: Optional[DifferentialPrivacyClipper],
    device: str,
    lr: float = 1e-4,
    epochs: int = 1,
) -> float:
    """Train model for one federated round. Returns mean loss."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCELoss()

    total_loss = 0.0
    n_batches = 0

    for epoch in range(epochs):
        for batch in loader:
            optimizer.zero_grad()
            inputs, labels = batch
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.float().to(device)

            risk_prob, _ = model(**inputs)
            loss = criterion(risk_prob, labels)
            loss.backward()

            if dp_clipper:
                dp_clipper.clip_and_noise(model)

            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def _evaluate(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    """Evaluate model. Returns (loss, AUROC)."""
    model.eval()
    criterion = nn.BCELoss()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n = 0

    with torch.no_grad():
        for batch in loader:
            inputs, labels = batch
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.float().to(device)
            risk_prob, _ = model(**inputs)
            loss = criterion(risk_prob, labels)
            total_loss += loss.item()
            all_preds.extend(risk_prob.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            n += 1

    # AUROC
    try:
        from sklearn.metrics import roc_auc_score
        auroc = roc_auc_score(all_labels, all_preds)
    except Exception:
        auroc = 0.0

    return total_loss / max(n, 1), auroc
