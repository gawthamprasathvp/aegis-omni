"""
Multi-Modal Temporal Fusion Model — aegis_omni/models/fusion_model.py

Architecture:
  ECGEncoder (1D CNN)
  → LabEncoder (MLP)
  → TextProjection (Linear, receives Featherless ClinicalBERT embeddings)
  → TemporalFusionTransformer
  → RiskPredictionHead
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.settings import ModelConfig


# ─────────────────────────────────────────
# 1. SIGNAL ENCODER (1D CNN)
# ─────────────────────────────────────────
class SignalEncoder(nn.Module):
    """
    1D CNN for encoding raw physiological waveforms (ECG, PPG, Resp).
    Expects input shape: (batch, 1, sequence_length)
    Outputs feature vector of shape: (batch, embed_dim)
    """

    def __init__(self, embed_dim: int, channels: List[int], kernel_sizes: List[int]):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch, ks in zip(channels, kernel_sizes):
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding=ks // 2),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.1),
            ])
            in_ch = out_ch

        self.cnn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(channels[-1], embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len) or (batch, 1, seq_len)
        returns: (batch, embed_dim)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.cnn(x)             # (batch, channels[-1], reduced_len)
        x = self.pool(x).squeeze(-1)  # (batch, channels[-1])
        return self.proj(x)          # (batch, embed_dim)


# ─────────────────────────────────────────
# 2. LAB / VITAL ENCODER (MLP)
# ─────────────────────────────────────────
class ClinicalTabularEncoder(nn.Module):
    """
    Encodes lab values, vitals, and medication doses.
    Handles missing values via learned masking.
    """

    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: int = 128):
        super().__init__()
        # Learned missing value tokens
        self.missing_token = nn.Parameter(torch.zeros(input_dim))

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (batch, input_dim) — zeros where missing
        mask: (batch, input_dim) — 1 where valid, 0 where missing
        returns: (batch, embed_dim)
        """
        if mask is not None:
            # Replace missing entries with learned token
            x = x * mask + self.missing_token.unsqueeze(0) * (1 - mask)
        return self.encoder(x)


# ─────────────────────────────────────────
# 3. TEXT PROJECTION (Featherless → model dim)
# ─────────────────────────────────────────
class TextProjection(nn.Module):
    """
    Projects ClinicalBERT embeddings (768-dim, from Featherless AI)
    down to the model's fusion dimension.
    """

    def __init__(self, bert_dim: int = 768, embed_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(bert_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 768) — ClinicalBERT embedding from Featherless
        returns: (batch, embed_dim)
        """
        return self.proj(x)


# ─────────────────────────────────────────
# 4. POSITIONAL ENCODING
# ─────────────────────────────────────────
class TemporalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding + learnable time embedding."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

        # Learnable time-of-day embedding
        self.hour_embed = nn.Embedding(24, d_model)

    def forward(self, x: torch.Tensor, hours: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        hours: (batch,) int tensor — hour of day
        """
        x = x + self.pe[:, :x.size(1)]
        if hours is not None:
            hour_enc = self.hour_embed(hours % 24).unsqueeze(1)  # (batch, 1, d_model)
            x = x + hour_enc
        return x


# ─────────────────────────────────────────
# 5. TEMPORAL FUSION TRANSFORMER
# ─────────────────────────────────────────
class TemporalFusionTransformer(nn.Module):
    """
    Cross-modal temporal attention.
    Fuses the sequence of patient state embeddings across all modalities.
    """

    def __init__(self, d_model: int, nhead: int, num_layers: int,
                 max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.pos_enc = TemporalPositionalEncoding(d_model, max_seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        hours: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        src_key_padding_mask: (batch, seq_len) — True for padding positions
        returns: (batch, seq_len, d_model)
        """
        x = self.pos_enc(x, hours)
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        return self.output_norm(x)


# ─────────────────────────────────────────
# 6. RISK PREDICTION HEAD
# ─────────────────────────────────────────
class RiskPredictionHead(nn.Module):
    """
    Predicts:
    - risk_prob: P(critical event within 6h)
    - uncertainty: epistemic uncertainty (MC Dropout)
    - lead_time_est: estimated hours to event
    """

    def __init__(self, d_model: int, dropout: float = 0.2):
        super().__init__()
        self.attention_pool = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model))

        self.risk_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.lead_time_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Softplus(),  # Positive output
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len, d_model)
        returns: risk_logit (batch, 1), lead_time_hours (batch, 1)
        """
        batch = x.size(0)
        query = self.pool_query.expand(batch, -1, -1)  # (batch, 1, d_model)
        pooled, _ = self.attention_pool(query, x, x)   # (batch, 1, d_model)
        pooled = pooled.squeeze(1)                      # (batch, d_model)

        risk_logit = self.risk_head(pooled)             # (batch, 1)
        lead_time = self.lead_time_head(pooled) * 6.0   # Scale to ~6h range

        return risk_logit, lead_time


# ─────────────────────────────────────────
# 7. FULL AEGIS MODEL
# ─────────────────────────────────────────
class AegisOmniModel(nn.Module):
    """
    Full multi-modal fusion model for Project Aegis-Omni.

    Input per timestep:
      - ecg_signal: (batch, ecg_len)
      - ppg_signal: (batch, ppg_len)
      - resp_signal: (batch, resp_len)
      - lab_values:  (batch, 32)
      - vital_values: (batch, 8)
      - med_doses:   (batch, 16)
      - note_embed:  (batch, 768) — from Featherless ClinicalBERT

    These are stacked as a sequence: (batch, T, d_model)
    where T = number of timesteps in the sliding window

    Output:
      - risk_prob: (batch,) — P(critical event in 6h)
      - lead_time_hours: (batch,) — estimated time to event
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D = cfg.fusion_d_model

        # Modality encoders
        self.ecg_encoder = SignalEncoder(D, cfg.ecg_cnn_channels, cfg.ecg_kernel_sizes)
        self.ppg_encoder = SignalEncoder(D // 2, [32, 64], [5, 3])
        self.resp_encoder = SignalEncoder(D // 2, [32, 64], [5, 3])

        # Tabular
        lab_in = cfg.lab_features
        self.lab_encoder = ClinicalTabularEncoder(lab_in, D)
        self.vital_encoder = ClinicalTabularEncoder(8, D // 2)
        self.med_encoder = ClinicalTabularEncoder(16, D // 2)

        # Text (Featherless ClinicalBERT output)
        self.text_proj = TextProjection(cfg.text_embed_dim, D)

        # Learned modality type embeddings
        # 0=ecg, 1=ppg, 2=resp, 3=lab, 4=vital, 5=med, 6=text
        self.modality_embed = nn.Embedding(7, D)

        # Fusion projections (bring all to D)
        self.ppg_proj = nn.Linear(D // 2, D)
        self.resp_proj = nn.Linear(D // 2, D)
        self.vital_proj = nn.Linear(D // 2, D)
        self.med_proj = nn.Linear(D // 2, D)

        # Temporal Fusion Transformer
        self.tft = TemporalFusionTransformer(
            d_model=D,
            nhead=cfg.fusion_nhead,
            num_layers=cfg.fusion_layers,
            max_seq_len=cfg.fusion_max_seq_len,
            dropout=cfg.fusion_dropout,
        )

        # Output
        self.head = RiskPredictionHead(D, dropout=cfg.fusion_dropout)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        ecg_seq: torch.Tensor,       # (B, T, ecg_len)
        ppg_seq: torch.Tensor,       # (B, T, ppg_len)
        resp_seq: torch.Tensor,      # (B, T, resp_len)
        lab_seq: torch.Tensor,       # (B, T, 32)
        vital_seq: torch.Tensor,     # (B, T, 8)
        med_seq: torch.Tensor,       # (B, T, 16)
        note_embed_seq: torch.Tensor,# (B, T, 768) — Featherless embeddings
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        B, T = ecg_seq.shape[:2]
        D = self.ecg_encoder.proj.out_features

        # ── Encode each modality across time ──
        def encode_over_time(encoder, seq, proj_fn=None):
            # seq: (B, T, feat_dim)
            flat = seq.reshape(B * T, seq.shape[-1])  # (B*T, feat_dim)
            enc = encoder(flat)                         # (B*T, D')
            if proj_fn:
                enc = proj_fn(enc)
            return enc.reshape(B, T, -1)                # (B, T, D)

        ecg_enc   = encode_over_time(self.ecg_encoder, ecg_seq)
        ppg_enc   = encode_over_time(self.ppg_encoder, ppg_seq, self.ppg_proj)
        resp_enc  = encode_over_time(self.resp_encoder, resp_seq, self.resp_proj)
        lab_enc   = encode_over_time(self.lab_encoder, lab_seq)
        vital_enc = encode_over_time(self.vital_encoder, vital_seq, self.vital_proj)
        med_enc   = encode_over_time(self.med_encoder, med_seq, self.med_proj)

        # Text: note_embed_seq already (B, T, 768)
        flat_text = note_embed_seq.reshape(B * T, 768)
        text_enc = self.text_proj(flat_text).reshape(B, T, -1)

        # ── Add modality type embeddings ──
        ids = torch.arange(7, device=ecg_seq.device)
        mod_emb = self.modality_embed(ids)  # (7, D)
        modalities = [ecg_enc, ppg_enc, resp_enc, lab_enc, vital_enc, med_enc, text_enc]
        for i in range(7):
            modalities[i] = modalities[i] + mod_emb[i].unsqueeze(0).unsqueeze(0)

        # ── Interleave modalities: shape (B, T*7, D) ──
        fused = torch.stack(modalities, dim=2)   # (B, T, 7, D)
        fused = fused.reshape(B, T * 7, -1)      # (B, T*7, D)

        # ── Temporal Fusion Transformer ──
        transformed = self.tft(fused, src_key_padding_mask=src_mask)

        # ── Risk head ──
        risk_logit, lead_time = self.head(transformed)  # (B, 1), (B, 1)
        risk_prob = torch.sigmoid(risk_logit).squeeze(-1)  # (B,)
        lead_time = lead_time.squeeze(-1)                   # (B,)

        return risk_prob, lead_time

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        *args,
        mc_samples: int = 20,
        **kwargs,
    ) -> Tuple[float, float, float]:
        """
        Monte Carlo Dropout uncertainty estimation.
        Returns: (mean_risk, std_risk, lead_time_hours)
        """
        self.train()  # Enable dropout
        risks, lead_times = [], []
        for _ in range(mc_samples):
            r, lt = self(*args, **kwargs)
            risks.append(r.cpu().numpy())
            lead_times.append(lt.cpu().numpy())
        self.eval()

        risks = np.stack(risks)
        return float(risks.mean()), float(risks.std()), float(np.stack(lead_times).mean())


# ─────────────────────────────────────────
# ENSEMBLE WRAPPER
# ─────────────────────────────────────────
class AegisEnsemble:
    """
    Ensemble of N AegisOmniModel instances for low false-alarm prediction.
    Uses weighted averaging. Models may be trained on different data splits.
    """

    def __init__(self, models: List[AegisOmniModel], weights: Optional[List[float]] = None):
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)

    @torch.no_grad()
    def predict(self, *args, **kwargs) -> Tuple[float, float, float]:
        """Returns (weighted_mean_risk, uncertainty, lead_time)."""
        all_risks, all_lt = [], []
        for model in self.models:
            model.eval()
            r, lt = model(*args, **kwargs)
            all_risks.append(r.cpu().item())
            all_lt.append(lt.cpu().item())

        weighted_risk = sum(w * r for w, r in zip(self.weights, all_risks))
        uncertainty = float(np.std(all_risks))
        weighted_lt = sum(w * lt for w, lt in zip(self.weights, all_lt))

        return weighted_risk, uncertainty, weighted_lt
