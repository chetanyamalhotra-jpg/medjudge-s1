"""Penultimate-embedding Mahalanobis and Hybrid OOD gates (pure NumPy/SciPy, zero PyTorch)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from scipy.linalg import pinvh

_WORD_RE = re.compile(r"[a-z0-9]+")


def _structural_features(reference_context: str, candidate_response: str) -> np.ndarray:
    ref_words = _WORD_RE.findall(reference_context.lower())
    cand_words = _WORD_RE.findall(candidate_response.lower())
    has_ref = 1.0 if len(ref_words) > 0 else 0.0
    ref_log_len = float(np.log1p(len(ref_words)))
    if ref_words and cand_words:
        s_ref = set(ref_words)
        s_cand = set(cand_words)
        # Candidate-coverage overlap prevents false OOD flags on long RCT references paired with short claims.
        overlap = len(s_ref & s_cand) / max(1, len(s_cand))
    else:
        overlap = 0.0
    return np.array([has_ref, ref_log_len, overlap], dtype=np.float64)


class MahalanobisOodGate(BaseModel):
    """Class-conditional Mahalanobis distance OOD gate over pooled penultimate embeddings."""

    centroids: list[list[float]]
    precision_matrix: list[list[float]]
    cutoff_distance: float
    quantile: float = 0.95
    shrinkage: float = 0.25
    n_fit: int = 0
    dim: int = 0
    version: str = "0.3.1"

    @classmethod
    def _fit_params(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        classes: list[int],
        shrinkage: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_samples, dim = x.shape
        centroids_arr = np.zeros((len(classes), dim), dtype=np.float64)
        residuals = np.zeros_like(x)
        for c_idx, cls_val in enumerate(classes):
            mask = y == cls_val
            mu = np.mean(x[mask], axis=0)
            centroids_arr[c_idx] = mu
            residuals[mask] = x[mask] - mu
        denom = max(1, n_samples - len(classes))
        sigma = (residuals.T @ residuals) / float(denom)
        iso_scale = float(np.trace(sigma)) / max(1, dim)
        if iso_scale <= 0.0:
            iso_scale = 1e-6
        sigma_reg = (1.0 - float(shrinkage)) * sigma + float(shrinkage) * iso_scale * np.eye(dim)
        sigma_reg = sigma_reg + 1e-6 * np.eye(dim)
        prec = pinvh(sigma_reg)
        return centroids_arr, prec

    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        *,
        quantile: float = 0.95,
        shrinkage: float = 0.25,
        use_oof_cutoff: bool = True,
    ) -> MahalanobisOodGate:
        """Fit class centroids, shrinkage-regularized precision, and OOF distance quantile cutoff."""
        x = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if x.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("embeddings must be non-empty (N, D) matching labels (N,)")
        if not (0.0 <= shrinkage <= 1.0):
            raise ValueError("shrinkage must be in [0, 1]")

        n_samples, dim = x.shape
        classes = sorted(set(int(v) for v in y))
        centroids_arr, prec = cls._fit_params(x, y, classes, float(shrinkage))

        gate = cls(
            centroids=centroids_arr.tolist(),
            precision_matrix=prec.tolist(),
            cutoff_distance=0.0,
            quantile=float(quantile),
            shrinkage=float(shrinkage),
            n_fit=int(n_samples),
            dim=int(dim),
        )

        min_class_count = min(int(np.sum(y == c)) for c in classes)
        if use_oof_cutoff and n_samples >= 50 and min_class_count >= 5:
            n_folds = 5
            fold_ids = np.zeros(n_samples, dtype=np.int64)
            for cls_val in classes:
                cls_idx = np.flatnonzero(y == cls_val)
                for pos, idx in enumerate(cls_idx):
                    fold_ids[idx] = pos % n_folds
            oof_dists = np.zeros(n_samples, dtype=np.float64)
            for f in range(n_folds):
                tr_mask = fold_ids != f
                va_mask = fold_ids == f
                f_cent, f_prec = cls._fit_params(x[tr_mask], y[tr_mask], classes, float(shrinkage))
                f_gate = cls(
                    centroids=f_cent.tolist(),
                    precision_matrix=f_prec.tolist(),
                    cutoff_distance=0.0,
                    quantile=float(quantile),
                    shrinkage=float(shrinkage),
                    n_fit=int(np.sum(tr_mask)),
                    dim=int(dim),
                )
                oof_dists[va_mask] = f_gate.score_distances_batch(x[va_mask])
            cutoff = float(np.quantile(oof_dists, quantile))
        else:
            id_dists = gate.score_distances_batch(x)
            cutoff = float(np.quantile(id_dists, quantile))
        return gate.model_copy(update={"cutoff_distance": cutoff})

    def score_distances_batch(self, embeddings: np.ndarray | list[list[float]]) -> np.ndarray:
        """Compute minimum squared Mahalanobis distance across class centroids for (N, D)."""
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        mus = np.asarray(self.centroids, dtype=np.float64)
        prec = np.asarray(self.precision_matrix, dtype=np.float64)
        # (C, N, D)
        dists = np.zeros((x.shape[0], mus.shape[0]), dtype=np.float64)
        for c_idx in range(mus.shape[0]):
            diff = x - mus[c_idx]
            dists[:, c_idx] = np.sum((diff @ prec) * diff, axis=1)
        return np.min(dists, axis=1)

    def score_distance(self, embedding_1d: np.ndarray | list[float]) -> float:
        """Return scalar minimum squared Mahalanobis distance (lower = more ID)."""
        return float(self.score_distances_batch(np.asarray(embedding_1d, dtype=np.float64))[0])

    def score_id(self, embedding_1d: np.ndarray | list[float]) -> float:
        """Return negative Mahalanobis distance (higher = more in-distribution)."""
        return -self.score_distance(embedding_1d)

    def is_ood(self, embedding_1d: np.ndarray | list[float]) -> tuple[bool, float]:
        """Return (is_ood, id_score=-distance); triggers when distance > cutoff_distance."""
        dist = self.score_distance(embedding_1d)
        return bool(dist > self.cutoff_distance), float(-dist)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MahalanobisOodGate:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class HybridOodGate(BaseModel):
    """Combines Mahalanobis penultimate-embedding distance with structural & verbatim-copy OOD checks."""

    mahalanobis: MahalanobisOodGate
    struct_mean: list[float]
    struct_std: list[float]
    min_jaccard: float = 0.05
    max_copy_jaccard: float = 0.85
    max_copy_substring_ratio: float = 0.85
    require_reference: bool = True
    max_combined_z: float = 3.5
    version: str = "0.3.1"

    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        reference_texts: list[str],
        candidate_texts: list[str],
        *,
        quantile: float = 0.95,
        shrinkage: float = 0.25,
        min_jaccard: float = 0.05,
        require_reference: bool = True,
        use_oof_cutoff: bool = True,
    ) -> HybridOodGate:
        maha = MahalanobisOodGate.fit(
            embeddings,
            labels,
            quantile=quantile,
            shrinkage=shrinkage,
            use_oof_cutoff=use_oof_cutoff,
        )
        feats = np.vstack(
            [
                _structural_features(ref, cand)
                for ref, cand in zip(reference_texts, candidate_texts, strict=True)
            ]
        )
        mean = np.mean(feats, axis=0)
        std = np.maximum(np.std(feats, axis=0), 1e-3)
        return cls(
            mahalanobis=maha,
            struct_mean=mean.tolist(),
            struct_std=std.tolist(),
            min_jaccard=float(min_jaccard),
            require_reference=bool(require_reference),
        )

    def _is_verbatim_copy(self, reference_context: str, candidate_response: str) -> bool:
        ref_words = _WORD_RE.findall(reference_context.lower())
        cand_words = _WORD_RE.findall(candidate_response.lower())
        if len(ref_words) < 5 or len(cand_words) < 5:
            return False
        s_ref = set(ref_words)
        s_cand = set(cand_words)
        jaccard = len(s_ref & s_cand) / max(1, len(s_ref | s_cand))
        if jaccard >= self.max_copy_jaccard:
            return True
        norm_ref = " ".join(ref_words)
        norm_cand = " ".join(cand_words)
        if norm_cand in norm_ref and (len(norm_cand) / max(1, len(norm_ref))) >= self.max_copy_substring_ratio:
            return True
        if norm_ref in norm_cand and (len(norm_ref) / max(1, len(norm_cand))) >= self.max_copy_substring_ratio:
            return True
        return False

    def score_id(
        self,
        embedding_1d: np.ndarray | list[float],
        reference_context: str,
        candidate_response: str,
    ) -> float:
        """Higher = more ID; penalizes empty reference, verbatim copy, and low overlap alongside Mahalanobis."""
        maha_dist = self.mahalanobis.score_distance(embedding_1d)
        sf = _structural_features(reference_context, candidate_response)
        if self.require_reference and sf[0] < 0.5:
            return -1e6
        if self._is_verbatim_copy(reference_context, candidate_response):
            return -1e6
        overlap_penalty = max(0.0, self.min_jaccard - sf[2]) * 100.0
        return float(-maha_dist - overlap_penalty)

    def check_ood(
        self,
        embedding_1d: np.ndarray | list[float],
        reference_context: str = "",
        candidate_response: str = "",
    ) -> tuple[bool, float, str | None]:
        """Return (is_ood, id_score, reason_or_None) distinguishing verbatim-copy & empty-ref guards."""
        sf = _structural_features(reference_context, candidate_response)
        if self.require_reference and sf[0] < 0.5:
            return True, -1e6, "empty_reference_ood_guard"
        if self._is_verbatim_copy(reference_context, candidate_response):
            return True, -1e6, "verbatim_copy_ood_guard"
        if sf[2] < self.min_jaccard:
            return True, self.score_id(embedding_1d, reference_context, candidate_response), "low_overlap_ood_guard"
        is_maha_ood, id_sc = self.mahalanobis.is_ood(embedding_1d)
        return is_maha_ood, id_sc, ("ood_mahalanobis_gate" if is_maha_ood else None)

    def is_ood(
        self,
        embedding_1d: np.ndarray | list[float],
        reference_context: str = "",
        candidate_response: str = "",
        *_args: Any,
    ) -> tuple[bool, float]:
        is_flagged, score, _ = self.check_ood(embedding_1d, reference_context, candidate_response)
        return is_flagged, score
