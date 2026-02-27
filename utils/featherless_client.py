"""
Featherless AI Client — aegis_omni/utils/featherless_client.py

Wraps the Featherless AI OpenAI-compatible API for:
  1. Clinical text embeddings  (ClinicalBERT via /v1/embeddings)
  2. Counterfactual reasoning  (Mistral-7B via /v1/chat/completions)
  3. Alert narrative generation
"""

import json
import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

from config.settings import FeatherlessConfig

logger = logging.getLogger(__name__)


class FeatherlessClient:
    """
    HTTP client for Featherless AI (OpenAI-compatible endpoint).
    Featherless provides serverless access to hundreds of open-source models
    with no GPU management overhead — ideal for hospital edge deployments.
    """

    def __init__(self, config: FeatherlessConfig):
        self.cfg = config
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        })
        self._embedding_cache: Dict[str, np.ndarray] = {}

    # ─────────────────────────────────────────
    # 1. CLINICAL TEXT EMBEDDING
    # ─────────────────────────────────────────
    def embed_clinical_note(
        self,
        text: str,
        use_cache: bool = True
    ) -> np.ndarray:
        """
        Embed a clinical note using ClinicalBERT via Featherless AI.
        Returns a 768-dim vector.

        Args:
            text: Raw clinical note text (doctor note, nursing report)
            use_cache: Cache embeddings to avoid redundant API calls

        Returns:
            np.ndarray of shape (768,)
        """
        cache_key = hash(text)
        if use_cache and cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        payload = {
            "model": self.cfg.clinical_embed_model,
            "input": text[:8192],  # Truncate to model context
        }

        try:
            resp = self.session.post(
                f"{self.cfg.base_url}/embeddings",
                json=payload,
                timeout=self.cfg.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            embedding = np.array(data["data"][0]["embedding"], dtype=np.float32)

            if use_cache:
                self._embedding_cache[cache_key] = embedding

            logger.debug(f"Embedded note ({len(text)} chars) → {embedding.shape}")
            return embedding

        except requests.RequestException as e:
            logger.error(f"Featherless embedding failed: {e}")
            # Fallback: zero vector (model will learn to ignore)
            return np.zeros(768, dtype=np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed multiple notes. Returns shape (N, 768)."""
        return np.stack([self.embed_clinical_note(t) for t in texts])

    # ─────────────────────────────────────────
    # 2. COUNTERFACTUAL REASONING
    # ─────────────────────────────────────────
    def generate_counterfactual(
        self,
        patient_snapshot: Dict,
        risk_score: float,
        key_features: List[Dict],
        intervention: str,
    ) -> str:
        """
        Ask the LLM: "If [intervention] had occurred, would risk change?"

        Args:
            patient_snapshot: Current patient state dict
            risk_score: Current predicted risk (0.0–1.0)
            key_features: Top SHAP features [{"name": "MAP", "value": 58, "importance": 0.3}]
            intervention: e.g. "MAP > 65 mmHg maintained"

        Returns:
            str: Clinical reasoning string
        """
        features_str = "\n".join(
            f"  - {f['name']}: {f['value']} (SHAP importance: {f['importance']:.2f})"
            for f in key_features[:5]
        )

        prompt = f"""You are a critical care AI assistant. Analyze this ICU scenario.

CURRENT PATIENT STATE:
- Risk Score: {risk_score:.1%} (critical event predicted in ~6 hours)
- Key contributing factors:
{features_str}

COUNTERFACTUAL QUESTION:
If "{intervention}" had been maintained, how would the risk change?

Respond in 2-3 sentences. Be specific, use clinical reasoning, cite the relevant features.
Format: "If [intervention], the risk score would [increase/decrease] by approximately X% because [mechanism]."
"""

        return self._chat_completion(prompt, max_tokens=200)

    # ─────────────────────────────────────────
    # 3. ALERT NARRATIVE GENERATION
    # ─────────────────────────────────────────
    def generate_alert_narrative(
        self,
        patient_id: str,
        risk_score: float,
        predicted_event: str,
        lead_time_hours: float,
        top_features: List[Dict],
        recommended_actions: List[str],
    ) -> str:
        """
        Generate a clinician-facing alert narrative.

        Returns:
            Concise clinical alert text for ICU dashboard display.
        """
        features_str = ", ".join(
            f"{f['name']} ({f['direction']})" for f in top_features[:4]
        )
        actions_str = "; ".join(recommended_actions[:3])

        prompt = f"""Generate a brief ICU alert for the bedside team.

Patient ID: {patient_id}
Predicted Event: {predicted_event}
Risk Score: {risk_score:.1%}
Estimated Lead Time: {lead_time_hours:.1f} hours
Driving Factors: {features_str}
Recommended Actions: {actions_str}

Write a 2-3 sentence clinical alert. Be direct, actionable, avoid jargon.
Start with "ALERT:" and the predicted event.
"""

        return self._chat_completion(prompt, max_tokens=150)

    # ─────────────────────────────────────────
    # 4. SUMMARIZE TREND FOR HANDOFF
    # ─────────────────────────────────────────
    def summarize_patient_trend(
        self,
        risk_history: List[Tuple[float, float]],  # [(timestamp, risk_score)]
        recent_notes: List[str],
    ) -> str:
        """
        Summarize a patient's deterioration trend for shift handoff.
        """
        trend_str = " → ".join(f"{r:.0%}" for _, r in risk_history[-6:])
        notes_combined = " | ".join(n[:200] for n in recent_notes[-3:])

        prompt = f"""Summarize this ICU patient's deterioration trend for shift handoff.

Risk trajectory (last 6 readings): {trend_str}
Recent clinical notes excerpt: {notes_combined}

Write a 3-sentence handoff summary. Include trend direction, key clinical events, and current concern level.
"""
        return self._chat_completion(prompt, max_tokens=200)

    # ─────────────────────────────────────────
    # INTERNAL: CHAT COMPLETION
    # ─────────────────────────────────────────
    def _chat_completion(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        retries: int = 2,
    ) -> str:
        """Call Featherless /v1/chat/completions with retry logic."""
        payload = {
            "model": self.cfg.reasoning_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
        }

        for attempt in range(retries + 1):
            try:
                resp = self.session.post(
                    f"{self.cfg.base_url}/chat/completions",
                    json=payload,
                    timeout=self.cfg.timeout_seconds,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            except requests.RequestException as e:
                if attempt < retries:
                    wait = 2 ** attempt
                    logger.warning(f"Featherless request failed (attempt {attempt+1}), retry in {wait}s: {e}")
                    time.sleep(wait)
                else:
                    logger.error(f"Featherless chat failed after {retries+1} attempts: {e}")
                    return "[Featherless AI unavailable — manual review required]"

    # ─────────────────────────────────────────
    # HEALTH CHECK
    # ─────────────────────────────────────────
    def health_check(self) -> Dict:
        """Verify Featherless API connectivity and available models."""
        try:
            resp = self.session.get(
                f"{self.cfg.base_url}/models",
                timeout=10,
            )
            resp.raise_for_status()
            models = resp.json().get("data", [])
            model_ids = [m["id"] for m in models]
            return {
                "status": "ok",
                "models_available": len(model_ids),
                "clinical_bert_available": self.cfg.clinical_embed_model in model_ids,
                "reasoning_model_available": self.cfg.reasoning_model in model_ids,
            }
        except Exception as e:
            return {"status": "error", "detail": str(e)}
