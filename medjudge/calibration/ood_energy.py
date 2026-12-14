"""Temperature-independent free-energy OOD gate (logsumexp(logits)) for Tier 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel
from scipy.special import logsumexp


def compute_energy_score(logits: np.ndarray) -> np.ndarray:
    """Return temperature-independent ID score logsumexp(logits); higher = more in-distribution."""
    arr = np.asarray(logits, dtype=np.float64)
    return np.asarray(logsumexp(arr, axis=-1), dtype=np.float64)


def compute_neg_entropy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Return negative predictive entropy -H(p); higher = lower uncertainty / more ID."""
    arr = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    p = exp / np.sum(exp, axis=-1, keepdims=True)
    return np.asarray(np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1), dtype=np.float64)


class EnergyOodGate(BaseModel):
    """Pre-threshold OOD gate flagging inputs below an ID calibration energy quantile."""

    cutoff_score: float
    quantile: float = 0.05
    n_fit: int = 0
    id_score_median: float | None = None
    id_score_iqr: float | None = None
    neg_entropy_cutoff: float | None = None
    temperature_for_entropy: float = 1.0
    version: str = "0.3.0"

    @classmethod
    def fit(
        cls,
        id_logits: np.ndarray,
        *,
        quantile: float = 0.05,
        use_neg_entropy: bool = False,
        temperature: float = 1.0,
    ) -> EnergyOodGate:
        """Fit OOD cutoff at the lower quantile of ID calibration energy scores."""
        arr = np.asarray(id_logits, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("id_logits must be a non-empty 2D array (N, C)")
        scores = compute_energy_score(arr)
        cutoff = float(np.quantile(scores, quantile))
        q25, q50, q75 = np.quantile(scores, [0.25, 0.50, 0.75])
        neg_ent_cut: float | None = None
        if use_neg_entropy:
            neg_ent = compute_neg_entropy(arr, temperature=temperature)
            neg_ent_cut = float(np.quantile(neg_ent, quantile))
        return cls(
            cutoff_score=float(cutoff),
            quantile=float(quantile),
            n_fit=int(arr.shape[0]),
            id_score_median=float(q50),
            id_score_iqr=float(q75 - q25),
            neg_entropy_cutoff=float(neg_ent_cut) if neg_ent_cut is not None else None,
            temperature_for_entropy=float(temperature),
        )

    def score(self, logits_1d: np.ndarray | list[float]) -> float:
        """Return scalar energy score logsumexp(logits) for a single item."""
        return float(compute_energy_score(np.asarray(logits_1d, dtype=np.float64)))

    def is_ood(self, logits_1d: np.ndarray | list[float]) -> tuple[bool, float]:
        """Return (is_ood, energy_score); triggers when score < cutoff_score."""
        arr = np.asarray(logits_1d, dtype=np.float64)
        sc = float(compute_energy_score(arr))
        if sc < self.cutoff_score:
            return True, sc
        if self.neg_entropy_cutoff is not None:
            ne = float(compute_neg_entropy(arr, temperature=self.temperature_for_entropy))
            if ne < self.neg_entropy_cutoff:
                return True, sc
        return False, sc

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EnergyOodGate:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
