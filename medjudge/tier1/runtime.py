"""Pure CPU ONNX Runtime inference for Tier 1 MedJudge-S1 (ZERO PyTorch imports)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import onnxruntime as ort

from medjudge.schemas.models import (
    ClinicalArtifact,
    EvalTier,
    EvidenceSpan,
    GradeDecision,
    RubricCriterion,
    SufficiencyManifest,
    Verdict,
)
from medjudge.slicers.pinned_header import SlicedInput
from medjudge.tier1.calibration import CalibrationManifest, apply_temperature

LABEL_ORDER: tuple[Verdict, Verdict, Verdict] = (
    Verdict.PASS,
    Verdict.FAIL,
    Verdict.UNKNOWN,
)


class TokenizerProtocol(Protocol):
    """Minimal tokenizer protocol satisfied by tokenizers.Tokenizer or test stubs."""

    def encode_to_arrays(
        self, text: str, max_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        ...


class Tier1ClassifierProtocol(Protocol):
    """Interface expected by EvaluationRouter for Tier 1 inference."""

    def predict(
        self,
        criterion: RubricCriterion,
        artifact: ClinicalArtifact,
        sliced_input: SlicedInput,
    ) -> GradeDecision:
        ...


class HFTokenizerAdapter:
    """Thin wrapper around HuggingFace `tokenizers.Tokenizer` (zero PyTorch)."""

    def __init__(self, tokenizer_json_path: str | Path) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json_path))
        self._tok.no_padding()
        pad_id = self._tok.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = self._tok.token_to_id("<pad>")
        self.pad_token_id: int = int(pad_id) if pad_id is not None else 0

    def encode_to_arrays(
        self, text: str, max_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        self._tok.enable_truncation(max_length=max_length)
        enc = self._tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        return ids, mask

    def encode_pair_to_arrays(
        self, premise: str, hypothesis: str, max_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        self._tok.enable_truncation(max_length=max_length, strategy="only_first")
        enc = self._tok.encode(premise, hypothesis)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        return ids, mask

    def count_tokens(self, text: str, text_pair: str | None = None) -> int:
        self._tok.no_truncation()
        enc = self._tok.encode(text, text_pair) if text_pair is not None else self._tok.encode(text)
        return len(enc.ids)

    def encode_pairs_batch_to_arrays(
        self, pairs: Sequence[tuple[str, str]], max_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch-encode (premise, hypothesis) pairs with dynamic padding to max_seq_len <= max_length."""
        if not pairs:
            return (
                np.zeros((0, 0), dtype=np.int64),
                np.zeros((0, 0), dtype=np.int64),
            )
        self._tok.enable_truncation(max_length=max_length, strategy="only_first")
        self._tok.no_padding()
        encodings = [self._tok.encode(p, h) for p, h in pairs]
        max_seq = max(len(e.ids) for e in encodings)
        batch_ids = np.full((len(encodings), max_seq), self.pad_token_id, dtype=np.int64)
        batch_mask = np.zeros((len(encodings), max_seq), dtype=np.int64)
        for row_idx, enc in enumerate(encodings):
            seq_len = len(enc.ids)
            batch_ids[row_idx, :seq_len] = enc.ids
            batch_mask[row_idx, :seq_len] = enc.attention_mask
        return batch_ids, batch_mask


def _resolve_onnx_providers(device: Literal["auto", "cpu", "cuda", "dml"]) -> list[Any]:
    avail = set(ort.get_available_providers())
    cuda_entry: tuple[str, dict[str, Any]] = (
        "CUDAExecutionProvider",
        {
            "device_id": 0,
            "gpu_mem_limit": 2 * 1024**3,
            "arena_extend_strategy": "kSameAsRequested",
        },
    )
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" in avail:
            return [cuda_entry, "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if device == "dml":
        if "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    # device == "auto"
    order: list[Any] = []
    if "CUDAExecutionProvider" in avail:
        order.append(cuda_entry)
    if "DmlExecutionProvider" in avail:
        order.append("DmlExecutionProvider")
    order.append("CPUExecutionProvider")
    return order


class Tier1ONNXClassifier:
    """ONNX Runtime classifier with post-quantization temperature scaling."""

    def __init__(
        self,
        onnx_model_path: str | Path,
        tokenizer: TokenizerProtocol | str | Path,
        calibration_manifest: CalibrationManifest | str | Path | None = None,
        max_length: int = 1024,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        device: Literal["auto", "cpu", "cuda", "dml"] = "cpu",
    ) -> None:
        self.onnx_model_path = Path(onnx_model_path)
        self.max_length = max_length
        self.last_raw_logits: list[float] | None = None
        self.last_pooled_embedding: list[float] | None = None

        sess_opts = ort.SessionOptions()
        if intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_num_threads
        if inter_op_num_threads > 0:
            sess_opts.inter_op_num_threads = inter_op_num_threads
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = _resolve_onnx_providers(device)
        self.configured_providers = providers
        self.session = ort.InferenceSession(
            str(self.onnx_model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_providers: list[str] = list(self.session.get_providers())
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.has_pooled_embedding: bool = (
            len(self.output_names) >= 2 or "pooled_embedding" in self.output_names
        )

        if isinstance(tokenizer, (str, Path)):
            self.tokenizer: TokenizerProtocol = HFTokenizerAdapter(tokenizer)
        else:
            self.tokenizer = tokenizer

        if calibration_manifest is None:
            default_manifest = Path(__file__).resolve().parent / "calibration_manifest.json"
            self.manifest = (
                CalibrationManifest.load(default_manifest)
                if default_manifest.exists()
                else CalibrationManifest()
            )
        elif isinstance(calibration_manifest, (str, Path)):
            self.manifest = CalibrationManifest.load(calibration_manifest)
        else:
            self.manifest = calibration_manifest

    def count_input_tokens(
        self,
        criterion: RubricCriterion,
        artifact: ClinicalArtifact,
        sliced_input: SlicedInput,
    ) -> int | None:
        """Return exact untruncated token count for the Tier 1 input, if supported by tokenizer."""
        count_fn = getattr(self.tokenizer, "count_tokens", None)
        if not callable(count_fn):
            return None
        if (
            criterion.task_type == "paper_qa"
            and artifact.reference_context
            and artifact.candidate_response
        ):
            return int(count_fn(artifact.reference_context, artifact.candidate_response))
        return int(count_fn(sliced_input.formatted_text))

    def predict_logits(self, text: str, text_pair: str | None = None) -> np.ndarray:
        """Run CPU ONNX Runtime forward pass and return raw (3,) logits."""
        pair_fn = getattr(self.tokenizer, "encode_pair_to_arrays", None)
        if text_pair is not None and callable(pair_fn):
            input_ids, attention_mask = pair_fn(text, text_pair, self.max_length)
        else:
            input_ids, attention_mask = self.tokenizer.encode_to_arrays(text, self.max_length)
        feeds: dict[str, Any] = {}
        if "input_ids" in self.input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = attention_mask
        # Support simplified ONNX graphs that expect a single float/int input tensor
        if not feeds and len(self.input_names) == 1:
            feeds[self.input_names[0]] = input_ids

        outputs = self.session.run(None, feeds)
        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim == 2:
            logits = logits[0]
        if self.has_pooled_embedding and len(outputs) >= 2:
            emb = np.asarray(outputs[1], dtype=np.float64)
            if emb.ndim == 2:
                emb = emb[0]
            self.last_pooled_embedding = [float(x) for x in emb]
        else:
            self.last_pooled_embedding = None
        return logits

    def predict_logits_and_embeddings_batch(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        max_length: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run a single batched ONNX pass returning (logits, pooled_embeddings_or_None)."""
        if not pairs:
            return np.zeros((0, 3), dtype=np.float64), None
        eff_max_len = int(max_length or self.max_length)
        batch_fn = getattr(self.tokenizer, "encode_pairs_batch_to_arrays", None)
        if callable(batch_fn):
            input_ids, attention_mask = batch_fn(pairs, eff_max_len)
        else:
            rows_ids: list[np.ndarray] = []
            rows_mask: list[np.ndarray] = []
            pair_fn = getattr(self.tokenizer, "encode_pair_to_arrays", None)
            for p, h in pairs:
                if callable(pair_fn):
                    i_arr, m_arr = pair_fn(p, h, eff_max_len)
                else:
                    i_arr, m_arr = self.tokenizer.encode_to_arrays(f"{p}\n{h}", eff_max_len)
                rows_ids.append(i_arr[0])
                rows_mask.append(m_arr[0])
            max_seq = max(r.shape[0] for r in rows_ids)
            pad_id = int(getattr(self.tokenizer, "pad_token_id", 0))
            input_ids = np.full((len(pairs), max_seq), pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(pairs), max_seq), dtype=np.int64)
            for idx, (r_i, r_m) in enumerate(zip(rows_ids, rows_mask, strict=True)):
                input_ids[idx, : r_i.shape[0]] = r_i
                attention_mask[idx, : r_m.shape[0]] = r_m

        feeds: dict[str, Any] = {}
        if "input_ids" in self.input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = attention_mask
        if not feeds and len(self.input_names) == 1:
            feeds[self.input_names[0]] = input_ids

        outputs = self.session.run(None, feeds)
        logits = np.asarray(outputs[0], dtype=np.float64)
        embs = np.asarray(outputs[1], dtype=np.float64) if (self.has_pooled_embedding and len(outputs) >= 2) else None
        return logits, embs

    def predict_logits_batch(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        max_length: int | None = None,
    ) -> np.ndarray:
        """Run a single batched ONNX forward pass over (premise, hypothesis) pairs."""
        logits, _ = self.predict_logits_and_embeddings_batch(pairs, max_length=max_length)
        return logits

    def predict(
        self,
        criterion: RubricCriterion,
        artifact: ClinicalArtifact,
        sliced_input: SlicedInput,
    ) -> GradeDecision:
        """Classify a sliced input and emit calibrated tri-state probabilities."""
        t0 = time.perf_counter()
        sufficiency: SufficiencyManifest = sliced_input.sufficiency

        if (
            criterion.task_type == "paper_qa"
            and artifact.reference_context
            and artifact.candidate_response
            and callable(getattr(self.tokenizer, "encode_pair_to_arrays", None))
        ):
            logits = self.predict_logits(artifact.reference_context, artifact.candidate_response)
        else:
            logits = self.predict_logits(sliced_input.formatted_text)
        self.last_raw_logits = [float(x) for x in logits]
        probs_arr = apply_temperature(logits, self.manifest.temperature)
        probs = {
            "PASS": float(probs_arr[0]),
            "FAIL": float(probs_arr[1]),
            "UNKNOWN": float(probs_arr[2]),
        }

        # Missing context is NEVER PASS -> force UNKNOWN.
        if not sufficiency.sufficient:
            verdict = Verdict.UNKNOWN
            confidence = probs["UNKNOWN"]
            rationale = (
                f"Forced UNKNOWN due to insufficient context: {', '.join(sufficiency.missing_context)}"
            )
        else:
            best_idx = int(np.argmax(probs_arr))
            verdict = LABEL_ORDER[best_idx]
            confidence = float(probs_arr[best_idx])
            rationale = (
                f"Tier 1 CPU ONNX predicted {verdict.value} "
                f"(p={confidence:.4f}, T*={self.manifest.temperature:.3f})."
            )

        spans: list[EvidenceSpan] = []
        if artifact.candidate_response:
            snippet = artifact.candidate_response[:160]
            spans.append(
                EvidenceSpan(
                    text=snippet,
                    start_char=0,
                    end_char=len(snippet),
                    source="candidate_response",
                )
            )

        elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        return GradeDecision(
            criterion_id=criterion.id,
            criterion_version=criterion.version,
            criterion_sha256=criterion.sha256,
            verdict=verdict,
            probabilities=probs,
            calibrated_confidence=confidence,
            tier_used=EvalTier.TIER1_LOCAL_ONNX,
            evidence_spans=spans,
            sufficiency=sufficiency,
            latency_ms=elapsed_ms,
            rationale=rationale,
        )
