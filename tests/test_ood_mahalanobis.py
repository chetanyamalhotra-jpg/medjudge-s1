"""Offline unit tests for MahalanobisOodGate, HybridOodGate, and dual-output ONNX."""

from __future__ import annotations

import numpy as np

from medjudge.audit.adapters import AuditItem, WindowedOnnxAdapter
from medjudge.calibration import HybridOodGate, MahalanobisOodGate


class _StubTok:
    pad_token_id = 0

    def count_tokens(self, text: str, text_pair: str | None = None) -> int:
        return len(text.split()) + (len(text_pair.split()) if text_pair else 0) + 2


class _DualOutputClassifier:
    onnx_model_path = "dual.onnx"
    has_pooled_embedding = True

    def __init__(self, logits: list[float], embedding: list[float]) -> None:
        self.tokenizer = _StubTok()
        self.manifest = type("M", (), {"temperature": 1.0})()
        self._logits = logits
        self._emb = embedding

    def predict_logits_and_embeddings_batch(
        self, pairs: list[tuple[str, str]], *, max_length: int = 256
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(pairs)
        return (
            np.tile(np.array([self._logits], dtype=np.float64), (n, 1)),
            np.tile(np.array([self._emb], dtype=np.float64), (n, 1)),
        )


def test_mahalanobis_ood_gate_fit_shrinkage_and_separation(tmp_path) -> None:
    rng = np.random.default_rng(42)
    # 30 samples in 16 dims (D < N, plus test shrinkage stability)
    emb_pass = rng.normal(loc=2.0, scale=0.25, size=(15, 16))
    emb_fail = rng.normal(loc=-2.0, scale=0.25, size=(15, 16))
    embs = np.vstack([emb_pass, emb_fail])
    labels = np.array([0] * 15 + [1] * 15, dtype=np.int64)

    gate = MahalanobisOodGate.fit(embs, labels, quantile=0.95, shrinkage=0.1)
    assert gate.dim == 16
    assert gate.n_fit == 30

    id_pt = np.full(16, 2.0)
    ood_pt = np.full(16, 8.0)
    assert gate.score_distance(id_pt) < gate.score_distance(ood_pt)
    assert gate.is_ood(id_pt)[0] is False
    assert gate.is_ood(ood_pt)[0] is True

    saved = tmp_path / "maha.json"
    gate.save(saved)
    loaded = MahalanobisOodGate.load(saved)
    assert loaded.cutoff_distance == gate.cutoff_distance


def test_hybrid_ood_gate_with_dual_output_windowed_adapter() -> None:
    rng = np.random.default_rng(9)
    embs = np.vstack(
        [
            rng.normal(loc=1.5, scale=0.2, size=(20, 8)),
            rng.normal(loc=-1.5, scale=0.2, size=(20, 8)),
        ]
    )
    labels = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    refs = ["Drug A lowered mortality vs placebo."] * 40
    cands = ["Drug A lowered mortality."] * 40
    hybrid = HybridOodGate.fit(embs, labels, refs, cands, quantile=0.95, shrinkage=0.1)

    # Even with confident PASS logits & ID-like embedding, missing reference must trigger OOD
    clf = _DualOutputClassifier([6.0, -2.0, -2.0], [1.5] * 8)
    adapter = WindowedOnnxAdapter(clf, tau_pass=0.90, tau_fail=0.90, ood_gate=hybrid)
    preds = adapter.predict_batch(
        [
            AuditItem(item_id="no_ref", reference_context="", candidate_response="Patient has fever."),
            AuditItem(
                item_id="id_ok",
                reference_context="Drug A lowered mortality vs placebo.",
                candidate_response="Drug A lowered mortality.",
            ),
        ]
    )
    assert preds[0].route_state == "escalated_ood"
    assert preds[0].escalation_reason == "empty_reference_ood_guard"
    assert preds[1].route_state == "local_accepted"


def test_verbatim_copy_ood_guard_triggers_on_self_reference() -> None:
    rng = np.random.default_rng(11)
    embs = np.vstack(
        [
            rng.normal(loc=1.5, scale=0.2, size=(20, 8)),
            rng.normal(loc=-1.5, scale=0.2, size=(20, 8)),
        ]
    )
    labels = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    refs = ["In 400 adults, Drug A lowered 28-day mortality compared with Drug B."] * 40
    cands = ["Drug A lowered mortality."] * 40
    hybrid = HybridOodGate.fit(embs, labels, refs, cands, quantile=0.95, shrinkage=0.1)

    note = "A 64-year-old male presents with acute chest pain radiating to the left arm and diaphoresis."
    is_ood, _score, reason = hybrid.check_ood([1.5] * 8, note, note)
    assert is_ood is True
    assert reason == "verbatim_copy_ood_guard"

    clf = _DualOutputClassifier([6.0, -2.0, -2.0], [1.5] * 8)
    adapter = WindowedOnnxAdapter(clf, tau_pass=0.90, tau_fail=0.90, ood_gate=hybrid)
    preds = adapter.predict_batch(
        [AuditItem(item_id="medec_self", reference_context=note, candidate_response=note)]
    )
    assert preds[0].route_state == "escalated_ood"
    assert preds[0].escalation_reason == "verbatim_copy_ood_guard"
    assert preds[0].routed_verdict == "ESCALATE"


def test_long_reference_short_claim_id_pair_passes_and_oof_cutoff_controls_fpr() -> None:
    rng = np.random.default_rng(123)
    n_per_class = 35
    embs = np.vstack(
        [
            rng.normal(loc=2.0, scale=0.35, size=(n_per_class, 16)),
            rng.normal(loc=-2.0, scale=0.35, size=(n_per_class, 16)),
        ]
    )
    labels = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)
    long_ref = (" ".join(f"token{i}" for i in range(2500))) + " Drug A reduced 28-day mortality compared with Drug B."
    short_claim = "Drug A reduced mortality compared with Drug B."
    hybrid = HybridOodGate.fit(
        embs,
        labels,
        [long_ref] * (2 * n_per_class),
        [short_claim] * (2 * n_per_class),
        quantile=0.95,
        shrinkage=0.25,
        use_oof_cutoff=True,
    )
    # Candidate-coverage overlap must NOT false-trigger low_overlap_ood_guard on 2,500+ word RCT references
    is_ood, _, reason = hybrid.check_ood([2.0] * 16, long_ref, short_claim)
    assert is_ood is False
    assert reason is None

    # Distant OOD embedding must still be flagged
    is_ood_far, _, reason_far = hybrid.check_ood([10.0] * 16, long_ref, short_claim)
    assert is_ood_far is True
    assert reason_far == "ood_mahalanobis_gate"

    # Unseen ID test batch should have controlled FPR (<= 0.15)
    unseen_id = rng.normal(loc=2.0, scale=0.35, size=(100, 16))
    fpr = sum(1 for v in unseen_id if hybrid.check_ood(v, long_ref, short_claim)[0]) / len(unseen_id)
    assert fpr <= 0.15

