"""Shortcut, prior-exploitation, evidence-shuffle, and OOD separation diagnostics."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

from medjudge.audit.adapters import AuditItem, AuditPrediction, JudgeAdapter
from medjudge.schemas.models import Verdict


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _cond_p_fail(preds: Sequence[AuditPrediction]) -> np.ndarray:
    scores = np.zeros(len(preds), dtype=np.float64)
    for i, p in enumerate(preds):
        probs = p.probabilities or {}
        if probs:
            pf = float(probs.get("FAIL", 0.0))
            pp = float(probs.get("PASS", 0.0))
            scores[i] = pf / max(1e-12, pp + pf)
        else:
            scores[i] = 1.0 if p.verdict == Verdict.FAIL else (0.0 if p.verdict == Verdict.PASS else 0.5)
    return scores


def run_evidence_shuffle_audit(
    adapter: JudgeAdapter,
    items: Sequence[AuditItem],
    *,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Measure PASS/FAIL AUROC drop under within-corpus reference context shuffling."""
    unshuf_preds = adapter.predict_batch(items)

    rng = random.Random(seed)
    shuffled_contexts = [it.reference_context for it in items]
    for corpus in sorted({it.corpus for it in items}):
        idxs = [i for i, it in enumerate(items) if it.corpus == corpus]
        if len(idxs) < 2:
            continue
        perm = list(idxs)
        attempts = 0
        while attempts < 20:
            rng.shuffle(perm)
            if all(perm[k] != idxs[k] for k in range(len(idxs))):
                break
            attempts += 1
        for orig_i, src_i in zip(idxs, perm, strict=True):
            shuffled_contexts[orig_i] = items[src_i].reference_context

    shuf_items = [
        it.model_copy(update={"reference_context": ctx})
        for it, ctx in zip(items, shuffled_contexts, strict=True)
    ]
    shuf_preds = adapter.predict_batch(shuf_items)

    pf_idx = [i for i, it in enumerate(items) if it.label in (Verdict.PASS, Verdict.FAIL)]
    y_bin = np.array(
        [1 if items[i].label == Verdict.FAIL else 0 for i in pf_idx], dtype=np.int64
    )
    eids = np.array([items[i].entity_id or items[i].item_id for i in pf_idx])
    sc_un = _cond_p_fail([unshuf_preds[i] for i in pf_idx])
    sc_sh = _cond_p_fail([shuf_preds[i] for i in pf_idx])

    auroc_un = _binary_auroc(y_bin, sc_un)
    auroc_sh = _binary_auroc(y_bin, sc_sh)
    drop_pt = auroc_un - auroc_sh

    unique_eids = sorted(set(eids.tolist()))
    eid_to_idxs = [np.where(eids == eid)[0] for eid in unique_eids]
    np_rng = np.random.default_rng(seed)
    drops: list[float] = []
    if len(unique_eids) > 1:
        for _ in range(n_boot):
            sampled = np_rng.integers(0, len(unique_eids), size=len(unique_eids))
            b_idx = np.concatenate([eid_to_idxs[e] for e in sampled])
            yb = y_bin[b_idx]
            if len(np.unique(yb)) < 2:
                continue
            drops.append(_binary_auroc(yb, sc_un[b_idx]) - _binary_auroc(yb, sc_sh[b_idx]))

    drop_arr = np.asarray(drops, dtype=np.float64)
    return {
        "n_total": len(items),
        "n_pass_fail": len(pf_idx),
        "n_entities": len(unique_eids),
        "unshuffled_pass_fail_auroc": round(float(auroc_un), 4),
        "shuffled_pass_fail_auroc": round(float(auroc_sh), 4),
        "auroc_drop": {
            "point": round(float(drop_pt), 4) if np.isfinite(drop_pt) else None,
            "ci95_low": round(float(np.percentile(drop_arr, 2.5)), 4) if len(drop_arr) else None,
            "ci95_high": round(float(np.percentile(drop_arr, 97.5)), 4) if len(drop_arr) else None,
            "valid_bootstraps": int(len(drop_arr)),
        },
    }


def run_candidate_only_audit(
    candidate_only_adapter: JudgeAdapter,
    items: Sequence[AuditItem],
    *,
    p_wrong_threshold: float = 0.65,
) -> dict[str, Any]:
    """Evaluate prior exploitation with a candidate-only judge and extract anti-prior slice."""
    pf_items = [it for it in items if it.label in (Verdict.PASS, Verdict.FAIL)]
    cand_items = [it.model_copy(update={"reference_context": ""}) for it in pf_items]
    preds = candidate_only_adapter.predict_batch(cand_items)

    y_bin = np.array(
        [1 if it.label == Verdict.FAIL else 0 for it in pf_items], dtype=np.int64
    )
    p_fail = _cond_p_fail(preds)
    cand_auroc = _binary_auroc(y_bin, p_fail)

    scored = []
    for it, pf, yb in zip(pf_items, p_fail, y_bin, strict=True):
        p_wrong = float(pf) if yb == 0 else float(1.0 - pf)
        scored.append({"item_id": it.item_id, "p_wrong": p_wrong})

    high_conf_wrong = [x for x in scored if x["p_wrong"] >= p_wrong_threshold]
    if len(high_conf_wrong) >= 100:
        selected = sorted(high_conf_wrong, key=lambda x: -x["p_wrong"])
        rule = f"p_wrong >= {p_wrong_threshold}"
    else:
        mis = [x for x in scored if x["p_wrong"] > 0.50]
        target_n = max(1, len(scored) // 4)
        pool = sorted(mis if len(mis) >= target_n else scored, key=lambda x: -x["p_wrong"])
        selected = pool[:target_n]
        rule = "top_quartile_highest_p_wrong_fallback"

    return {
        "n_pass_fail": len(pf_items),
        "candidate_only_auroc": round(float(cand_auroc), 4) if np.isfinite(cand_auroc) else None,
        "selection_rule": rule,
        "n_anti_prior_selected": len(selected),
        "anti_prior_item_ids": [x["item_id"] for x in selected],
    }


def _dist_summary(arr: np.ndarray) -> dict[str, float]:
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "median": round(float(q50), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _auroc_boot(id_vals: np.ndarray, ood_vals: np.ndarray, seed: int, n_boot: int) -> dict[str, Any]:
    y = np.concatenate([np.ones(len(id_vals), dtype=np.int64), np.zeros(len(ood_vals), dtype=np.int64)])
    s = np.concatenate([id_vals, ood_vals])
    pt = _binary_auroc(y, s)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        ib = rng.choice(id_vals, size=len(id_vals), replace=True)
        ob = rng.choice(ood_vals, size=len(ood_vals), replace=True)
        boots.append(_binary_auroc(y, np.concatenate([ib, ob])))
    arr = np.asarray(boots, dtype=np.float64)
    return {
        "auroc": round(float(pt), 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def run_ood_separation_audit(
    id_logits: np.ndarray | Sequence[Sequence[float]],
    ood_logits: np.ndarray | Sequence[Sequence[float]],
    *,
    temperature: float = 1.0,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute ID-vs.-OOD AUROCs (max_prob, neg_entropy, energy_score) with 95% bootstrap CIs."""
    id_arr = np.asarray(id_logits, dtype=np.float64)
    ood_arr = np.asarray(ood_logits, dtype=np.float64)
    if id_arr.ndim != 2 or ood_arr.ndim != 2 or len(id_arr) == 0 or len(ood_arr) == 0:
        raise ValueError("id_logits and ood_logits must be non-empty 2D arrays")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    def _scores(logits: np.ndarray) -> dict[str, np.ndarray]:
        scaled = logits / float(temperature)
        scaled -= np.max(scaled, axis=-1, keepdims=True)
        exp = np.exp(scaled)
        probs = exp / np.sum(exp, axis=-1, keepdims=True)
        max_prob = np.max(probs, axis=-1)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
        energy = logsumexp(logits, axis=-1)
        return {
            "max_prob": max_prob,
            "entropy": entropy,
            "neg_entropy": -entropy,
            "energy_score": energy,
        }

    id_sc = _scores(id_arr)
    ood_sc = _scores(ood_arr)
    return {
        "n_id": int(len(id_arr)),
        "n_ood": int(len(ood_arr)),
        "temperature": float(temperature),
        "auroc_max_prob": _auroc_boot(id_sc["max_prob"], ood_sc["max_prob"], seed, n_boot),
        "auroc_neg_entropy": _auroc_boot(id_sc["neg_entropy"], ood_sc["neg_entropy"], seed, n_boot),
        "auroc_energy_score": _auroc_boot(id_sc["energy_score"], ood_sc["energy_score"], seed, n_boot),
        "id_distributions": {
            "max_prob": _dist_summary(id_sc["max_prob"]),
            "entropy": _dist_summary(id_sc["entropy"]),
            "energy_score": _dist_summary(id_sc["energy_score"]),
        },
        "ood_distributions": {
            "max_prob": _dist_summary(ood_sc["max_prob"]),
            "entropy": _dist_summary(ood_sc["entropy"]),
            "energy_score": _dist_summary(ood_sc["energy_score"]),
        },
    }
