"""Step 4: Validate penultimate-embedding Mahalanobis & Hybrid OOD gates on windowed EI vs MEDEC-MS.

Strictly non-confirmatory: fits on d_t_g2 (n=1,002), evaluates on d_val_g2 EI (n=200) vs.
MEDEC-MS (n=200) under empty_reference and self_reference OOD modes.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from medjudge.audit.adapters import AuditItem
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.audit.shortcuts import _auroc_boot
from medjudge.calibration.ood_energy import EnergyOodGate, compute_energy_score
from medjudge.calibration.ood_mahalanobis import HybridOodGate, MahalanobisOodGate
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window
from scripts.benchmark_v03_shootout import (
    _LABEL_INT,
    BEST_LORA_DIR,
    D_T_G2_PATH,
    STAGE1_BASE_DIR,
    TOKENIZER_PATH,
    _load_g2_items,
    _load_medec_subset,
    _load_stratified_val_ei,
)

OUT_PATH = Path("artifacts/v03_dev/ood_mahalanobis_dev.json")


def _extract_windowed_logits_and_embeddings(
    model: Any,
    tokenizer: Any,
    items: Sequence[AuditItem],
    *,
    max_pair_tokens: int = 384,
    top_k: int = 4,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    import torch  # noqa: PLC0415

    model.eval()
    device = next(model.parameters()).device

    item_counts: list[int] = []
    all_pairs: list[tuple[str, str]] = []
    for it in items:
        cand = it.candidate_response or it.clinical_note
        claims = decompose_clinical_claims(cand, max_claims=6)
        if not claims:
            item_counts.append(1)
            all_pairs.append((it.reference_context, cand))
            continue
        item_counts.append(len(claims))
        for cl in claims:
            win = retrieve_evidence_window(
                it.reference_context,
                cl.text,
                tokenizer,
                top_k=top_k,
                max_pair_tokens=max_pair_tokens,
                claim_id=cl.claim_id,
            )
            all_pairs.append((win.window_text, cl.text))

    logits_chunks: list[np.ndarray] = []
    embs_chunks: list[np.ndarray] = []
    captured: list[Any] = []

    def _hook(_mod: Any, mod_inputs: tuple[Any, ...]) -> None:
        captured.append(mod_inputs[0].detach())

    hook_handle = model.classifier.register_forward_pre_hook(_hook) if hasattr(model, "classifier") else None
    try:
        with torch.inference_mode():
            for start in range(0, len(all_pairs), batch_size):
                chunk = all_pairs[start : start + batch_size]
                enc = tokenizer(
                    [p[0] for p in chunk],
                    [p[1] for p in chunk],
                    padding=True,
                    truncation=True,
                    max_length=max_pair_tokens,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                captured.clear()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**enc)
                logits_chunks.append(out.logits.float().cpu().numpy())
                if captured:
                    embs_chunks.append(captured[0].float().cpu().numpy())
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    raw_logits = np.vstack(logits_chunks)
    raw_embs = np.vstack(embs_chunks)

    # Aggregate to item-level via mean over claims
    item_logits: list[np.ndarray] = []
    item_embs: list[np.ndarray] = []
    cur = 0
    for cnt in item_counts:
        item_logits.append(np.mean(raw_logits[cur : cur + cnt], axis=0))
        item_embs.append(np.mean(raw_embs[cur : cur + cnt], axis=0))
        cur += cnt
    return np.vstack(item_logits), np.vstack(item_embs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Mahalanobis & Hybrid OOD gate")
    parser.add_argument("--max-pair-tokens", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    tok_cpu = HFTokenizerAdapter(TOKENIZER_PATH)
    d_t_items = _load_g2_items(D_T_G2_PATH)
    d_t_y = np.array([_LABEL_INT[it.label] for it in d_t_items if it.label is not None], dtype=np.int64)
    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    medec_empty = _load_medec_subset(n_target=200)
    medec_self = [
        it.model_copy(update={"reference_context": it.candidate_response})
        for it in medec_empty
    ]

    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_tok = AutoTokenizer.from_pretrained(str(STAGE1_BASE_DIR))
    base_mod = AutoModelForSequenceClassification.from_pretrained(
        str(STAGE1_BASE_DIR), torch_dtype=torch.bfloat16
    )
    gpu_mod = PeftModel.from_pretrained(base_mod, str(BEST_LORA_DIR)).merge_and_unload().to(device)

    dt_lg, dt_emb = _extract_windowed_logits_and_embeddings(
        gpu_mod, base_tok, d_t_items, max_pair_tokens=args.max_pair_tokens, top_k=args.top_k
    )
    ei_lg, ei_emb = _extract_windowed_logits_and_embeddings(
        gpu_mod, base_tok, val_ei, max_pair_tokens=args.max_pair_tokens, top_k=args.top_k
    )
    med_e_lg, med_e_emb = _extract_windowed_logits_and_embeddings(
        gpu_mod, base_tok, medec_empty, max_pair_tokens=args.max_pair_tokens, top_k=args.top_k
    )
    med_s_lg, med_s_emb = _extract_windowed_logits_and_embeddings(
        gpu_mod, base_tok, medec_self, max_pair_tokens=args.max_pair_tokens, top_k=args.top_k
    )

    del gpu_mod, base_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    energy_gate = EnergyOodGate.fit(dt_lg, quantile=0.05)
    maha_gate = MahalanobisOodGate.fit(dt_emb, d_t_y, quantile=0.95, shrinkage=0.1)
    hybrid_gate = HybridOodGate.fit(
        dt_emb,
        d_t_y,
        [it.reference_context for it in d_t_items],
        [it.candidate_response for it in d_t_items],
        quantile=0.95,
        shrinkage=0.1,
    )

    def _eval_mode(name: str, ood_items: Sequence[AuditItem], ood_lg: np.ndarray, ood_emb: np.ndarray) -> dict[str, Any]:
        id_en = compute_energy_score(ei_lg)
        ood_en = compute_energy_score(ood_lg)

        id_mh = np.array([maha_gate.score_id(e) for e in ei_emb], dtype=np.float64)
        ood_mh = np.array([maha_gate.score_id(e) for e in ood_emb], dtype=np.float64)

        id_hy = np.array(
            [
                hybrid_gate.score_id(e, it.reference_context, it.candidate_response)
                for e, it in zip(ei_emb, val_ei, strict=True)
            ],
            dtype=np.float64,
        )
        ood_hy = np.array(
            [
                hybrid_gate.score_id(e, it.reference_context, it.candidate_response)
                for e, it in zip(ood_emb, ood_items, strict=True)
            ],
            dtype=np.float64,
        )

        en_flag = sum(1 for lg in ood_lg if energy_gate.is_ood(lg)[0]) / len(ood_lg)
        mh_flag = sum(1 for e in ood_emb if maha_gate.is_ood(e)[0]) / len(ood_emb)
        hy_flag = sum(
            1
            for e, it in zip(ood_emb, ood_items, strict=True)
            if hybrid_gate.is_ood(e, it.reference_context, it.candidate_response)[0]
        ) / len(ood_emb)

        return {
            "ood_mode": name,
            "n_id": len(val_ei),
            "n_ood": len(ood_items),
            "energy_score": {
                "auroc": _auroc_boot(id_en, ood_en, 42, 1000),
                "flagged_rate_at_q05": round(en_flag, 4),
            },
            "mahalanobis": {
                "auroc": _auroc_boot(id_mh, ood_mh, 42, 1000),
                "flagged_rate_at_q05": round(mh_flag, 4),
            },
            "hybrid": {
                "auroc": _auroc_boot(id_hy, ood_hy, 42, 1000),
                "flagged_rate_at_q05": round(hy_flag, 4),
            },
        }

    report = {
        "phase": "v0.3.0_phase3a_ood_mahalanobis_dev",
        "non_confirmatory_only": True,
        "window_config": {"max_pair_tokens": args.max_pair_tokens, "top_k": args.top_k},
        "embedding_dim": int(dt_emb.shape[1]),
        "n_fit_d_t_g2": int(len(d_t_items)),
        "comparisons": {
            "medec_empty_reference": _eval_mode("empty_reference", medec_empty, med_e_lg, med_e_emb),
            "medec_self_reference": _eval_mode("self_reference", medec_self, med_s_lg, med_s_emb),
        },
    }
    assert_public_safe_report(report)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    em = report["comparisons"]["medec_empty_reference"]
    sm = report["comparisons"]["medec_self_reference"]
    print(
        f"Saved {OUT_PATH}; "
        f"empty_ref: energy={em['energy_score']['auroc']['auroc']} maha={em['mahalanobis']['auroc']['auroc']} hybrid={em['hybrid']['auroc']['auroc']} | "
        f"self_ref: energy={sm['energy_score']['auroc']['auroc']} maha={sm['mahalanobis']['auroc']['auroc']} hybrid={sm['hybrid']['auroc']['auroc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
