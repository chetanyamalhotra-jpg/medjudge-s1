"""Vector calibration (per-class scale + bias) and prior-shift adjustment (zero PyTorch)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize

from medjudge.tier1.calibration import softmax


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    row_idx = np.arange(len(labels))
    clipped = np.clip(probs[row_idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


class VectorCalibrator(BaseModel):
    """Per-class affine logit calibrator: z_cal = w * logits + b (+ optional prior_shift_bias)."""

    weights: list[float]
    bias: list[float]
    prior_shift_bias: list[float] | None = None
    l2_reg: float = 1e-2
    mode: Literal["vector", "temp_bias", "bias_only"] = "vector"
    version: str = "0.3.0"
    n_fit: int = 0
    fit_nll_before: float | None = None
    fit_nll_after: float | None = None

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply calibrated scale and bias to 1D (C,) or 2D (N, C) logits."""
        arr = np.asarray(logits, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        b = np.asarray(self.bias, dtype=np.float64)
        out = arr * w + b
        if self.prior_shift_bias is not None:
            out = out + np.asarray(self.prior_shift_bias, dtype=np.float64)
        return out

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated softmax probabilities for 1D or 2D logits."""
        return softmax(self.transform_logits(logits))

    def with_prior_shift_bias(self, prior_shift_bias: list[float] | None) -> VectorCalibrator:
        """Return a copy with updated prior-shift bias adjustment."""
        return self.model_copy(
            update={"prior_shift_bias": list(prior_shift_bias) if prior_shift_bias else None}
        )

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VectorCalibrator:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def fit(
        cls,
        logits: np.ndarray,
        labels: np.ndarray,
        *,
        l2_reg: float = 1e-2,
        mode: Literal["vector", "temp_bias"] = "vector",
    ) -> VectorCalibrator:
        """Fit regularized vector scaling (or scalar temperature + class bias) via L-BFGS-B."""
        x = np.asarray(logits, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if x.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("logits must be non-empty (N, C) matching labels (N,)")
        n_classes = x.shape[1]
        nll_before = _nll(softmax(x), y)
        row_idx = np.arange(x.shape[0])

        if mode == "temp_bias":
            # params: [scale, b_0..b_{C-1}]
            x0 = np.concatenate([[1.0], np.zeros(n_classes, dtype=np.float64)])
            bounds = [(0.05, 10.0)] + [(-5.0, 5.0)] * n_classes

            def obj_tb(params: np.ndarray) -> float:
                scale = params[0]
                b = params[1:]
                z = x * scale + b
                z -= np.max(z, axis=1, keepdims=True)
                log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
                nll_val = -float(np.mean(log_p[row_idx, y]))
                reg = float(l2_reg) * ((scale - 1.0) ** 2 + float(np.sum(b * b)))
                return nll_val + reg

            res = minimize(obj_tb, x0=x0, method="L-BFGS-B", bounds=bounds)
            weights = [float(res.x[0])] * n_classes
            bias = [float(v) for v in res.x[1:]]
        else:
            # params: [w_0..w_{C-1}, b_0..b_{C-1}]
            x0 = np.concatenate([np.ones(n_classes), np.zeros(n_classes)])
            bounds = [(0.05, 10.0)] * n_classes + [(-5.0, 5.0)] * n_classes

            def obj_vec(params: np.ndarray) -> float:
                w = params[:n_classes]
                b = params[n_classes:]
                z = x * w + b
                z -= np.max(z, axis=1, keepdims=True)
                log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
                nll_val = -float(np.mean(log_p[row_idx, y]))
                reg = float(l2_reg) * (float(np.sum((w - 1.0) ** 2)) + float(np.sum(b * b)))
                return nll_val + reg

            res = minimize(obj_vec, x0=x0, method="L-BFGS-B", bounds=bounds)
            weights = [float(v) for v in res.x[:n_classes]]
            bias = [float(v) for v in res.x[n_classes:]]

        cal = cls(
            weights=weights,
            bias=bias,
            l2_reg=float(l2_reg),
            mode=mode,
            n_fit=int(x.shape[0]),
            fit_nll_before=round(nll_before, 6),
        )
        nll_after = _nll(cal.predict_proba(x), y)
        return cal.model_copy(update={"fit_nll_after": round(nll_after, 6)})

    @classmethod
    def fit_bias_only(
        cls,
        logits: np.ndarray,
        labels: np.ndarray,
        *,
        l2_reg: float = 1e-2,
    ) -> VectorCalibrator:
        """Fit class-bias-only adjustment (w=1) for prior-shift correction."""
        x = np.asarray(logits, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if x.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("logits must be non-empty (N, C) matching labels (N,)")
        n_classes = x.shape[1]
        nll_before = _nll(softmax(x), y)
        row_idx = np.arange(x.shape[0])

        def obj(b: np.ndarray) -> float:
            z = x + b
            z -= np.max(z, axis=1, keepdims=True)
            log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
            return -float(np.mean(log_p[row_idx, y])) + float(l2_reg) * float(np.sum(b * b))

        res = minimize(obj, x0=np.zeros(n_classes), method="L-BFGS-B", bounds=[(-5.0, 5.0)] * n_classes)
        cal = cls(
            weights=[1.0] * n_classes,
            bias=[float(v) for v in res.x],
            l2_reg=float(l2_reg),
            mode="bias_only",
            n_fit=int(x.shape[0]),
            fit_nll_before=round(nll_before, 6),
        )
        return cal.model_copy(update={"fit_nll_after": round(_nll(cal.predict_proba(x), y), 6)})


def fit_prior_shift_bias(
    source_priors: np.ndarray | list[float],
    target_priors: np.ndarray | list[float],
    *,
    eps: float = 1e-4,
) -> list[float]:
    """Compute centered log-odds prior-shift adjustment log(target / source)."""
    src = np.clip(np.asarray(source_priors, dtype=np.float64), eps, 1.0)
    tgt = np.clip(np.asarray(target_priors, dtype=np.float64), eps, 1.0)
    src = src / np.sum(src)
    tgt = tgt / np.sum(tgt)
    delta = np.log(tgt / src)
    delta = delta - np.mean(delta)
    return [float(v) for v in delta]
