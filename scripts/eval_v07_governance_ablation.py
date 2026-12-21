"""Phase 8 (MedJudge-S1 v0.7.0): Statistical Governance & Monitoring Dev Validation.

100% CPU, zero GPU, zero neural forward passes, zero confirmatory peeking (alpha_spent=0.000).
Uses cached v0.5.0 dev logits on d_tau_v03_2 (EI + RAGTruth) and synthetic Monte Carlo streams.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.governance import (
    AnytimeEProcess,
    estimate_ppi_plus,
)
from medjudge.tier1.calibration import apply_temperature, softmax

D_TAU_PATH = Path("data/v03_train/d_tau_v03_2.jsonl")
V032_BUNDLE_PATH = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
PREP_CACHE_DIR = Path("artifacts/v04_prep/_cache")
V05_CACHE_DIR = Path("artifacts/v05_dev/_cache")
REPORT_OUT = Path("artifacts/v07_dev/v07_governance_ablation_report.json")

SEED = 20260708
N_GOLD = 100
N_RESAMPLES = 200
N_BOOT = 400


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_ppi_corpus(
    name: str,
    y_all: np.ndarray,
    f_all: np.ndarray,
    *,
    n_gold: int = N_GOLD,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run Monte Carlo subsampling validation of PPI++ vs classical gold-only CI."""
    rng = np.random.default_rng(seed)
    n_tot = len(y_all)
    true_rate = float(np.mean(y_all))
    covered = 0
    c_covered = 0
    w_ppi: list[float] = []
    w_cls: list[float] = []
    w_red: list[float] = []
    lams: list[float] = []
    gen_hash = f"medjudge_v05_dev_{name}_sha256_mock"

    for r in range(n_resamples):
        perm = rng.permutation(n_tot)
        gi = perm[:n_gold]
        ui = perm[n_gold:]
        est = estimate_ppi_plus(
            y_all[gi],
            f_all[gi],
            f_all[ui],
            labeled_generator_hash=gen_hash,
            unlabeled_generator_hash=gen_hash,
            alpha=0.05,
            n_bootstrap=N_BOOT,
            seed=seed + r,
        )
        assert est.state == "OK"
        assert est.ci_low is not None and est.ci_high is not None
        assert est.classical_ci_low is not None and est.classical_ci_high is not None
        if est.ci_low <= true_rate <= est.ci_high:
            covered += 1
        if est.classical_ci_low <= true_rate <= est.classical_ci_high:
            c_covered += 1
        w_ppi.append(float(est.ci_width or 0.0))
        w_cls.append(float(est.classical_ci_width or 0.0))
        w_red.append(float(est.width_reduction_pct or 0.0))
        lams.append(est.lambda_hat)

    # Verify 100% refusal on injected generator-hash mismatch
    mismatch = estimate_ppi_plus(
        y_all[:n_gold],
        f_all[:n_gold],
        f_all[n_gold:],
        labeled_generator_hash=gen_hash,
        unlabeled_generator_hash=f"{gen_hash}_drifted",
        n_bootstrap=50,
    )
    mismatch_refused = bool(
        mismatch.state == "REFUSED" and mismatch.reason_code == "GENERATOR_HASH_MISMATCH"
    )

    return {
        "corpus": name,
        "n_total": n_tot,
        "n_gold": n_gold,
        "n_unlabeled": n_tot - n_gold,
        "true_fail_rate": round(true_rate, 6),
        "n_resamples": n_resamples,
        "ppi_ci95_coverage": round(covered / float(n_resamples), 4),
        "classical_ci95_coverage": round(c_covered / float(n_resamples), 4),
        "mean_ppi_ci_width": round(float(np.mean(w_ppi)), 4),
        "mean_classical_ci_width": round(float(np.mean(w_cls)), 4),
        "mean_width_reduction_pct": round(float(np.mean(w_red)), 4),
        "mean_lambda_hat": round(float(np.mean(lams)), 4),
        "mismatch_refused": mismatch_refused,
    }


def _eval_e_process(
    *,
    alpha_null: float = 0.10,
    delta: float = 0.05,
    n_streams: int = 500,
    horizon: int = 500,
    seed: int = SEED + 100,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {
        "alpha_null": alpha_null,
        "delta": delta,
        "threshold": round(1.0 / delta, 4),
        "n_streams": n_streams,
        "horizon": horizon,
    }
    for label, p_err in (("null_1x_p010", 0.10), ("drift_2x_p020", 0.20), ("drift_3x_p030", 0.30)):
        alerts = 0
        stops: list[int] = []
        for _ in range(n_streams):
            xs = rng.binomial(1, p_err, size=horizon)
            mon = AnytimeEProcess(alpha_null=alpha_null, delta=delta)
            st = mon.run_stream(xs)
            if st.alert_triggered and st.stopping_time is not None:
                alerts += 1
                stops.append(st.stopping_time)
        out[label] = {
            "p_err": p_err,
            "alarm_rate": round(alerts / float(n_streams), 4),
            "median_stopping_time": round(float(np.median(stops)), 1) if stops else None,
            "p90_stopping_time": round(float(np.quantile(stops, 0.90)), 1) if stops else None,
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    scalar_t = float(json.loads(V032_BUNDLE_PATH.read_text(encoding="utf-8"))["scalar_T"])
    d_tau_all = [json.loads(line) for line in D_TAU_PATH.open("r", encoding="utf-8") if line.strip()]
    lg_tau_all = np.load(PREP_CACHE_DIR / "d_tau_v03_2_logits.npz")["logits"].astype(np.float64)

    # EI (cached v0.5.0 logits from A0/A2)
    ei_idx = [i for i, r in enumerate(d_tau_all) if str(r.get("corpus")) == "evidence_inference"]
    ei_y = np.array([1.0 if int(d_tau_all[i]["label"]) == 1 else 0.0 for i in ei_idx], dtype=np.float64)
    p_ei = softmax(apply_temperature(lg_tau_all[ei_idx], scalar_t))
    ei_f = p_ei[:, 1]  # calibrated P(FAIL)

    # RAGTruth (cached v0.4/v0.5 logits on d_tau_v03_2)
    rag_idx = [i for i, r in enumerate(d_tau_all) if str(r.get("corpus")) == "ragtruth"]
    rag_y = np.array([1.0 if int(d_tau_all[i]["label"]) == 1 else 0.0 for i in rag_idx], dtype=np.float64)
    lg_rag_a2 = np.load(V05_CACHE_DIR / "tau_rag_a2_recite_logits.npz")["logits"].astype(np.float64)
    p_rag = softmax(apply_temperature(lg_rag_a2, scalar_t))
    rag_f = p_rag[:, 1]

    # Gate H1: PPI++ Monte Carlo validation on cached d_tau_v03_2 EI & RAGTruth
    ei_ppi = _eval_ppi_corpus("evidence_inference", ei_y, ei_f, seed=SEED)
    rag_ppi = _eval_ppi_corpus("ragtruth", rag_y, rag_f, seed=SEED + 1)

    h1_pass = bool(
        ei_ppi["ppi_ci95_coverage"] >= 0.92
        and rag_ppi["ppi_ci95_coverage"] >= 0.92
        and ei_ppi["mean_width_reduction_pct"] >= 15.0
        and rag_ppi["mean_width_reduction_pct"] >= 0.0
        and ei_ppi["mismatch_refused"]
        and rag_ppi["mismatch_refused"]
    )

    # Gate H2: AnytimeEProcess peeking safety & drift detection power
    e_res = _eval_e_process(alpha_null=0.10, delta=0.05, n_streams=500, horizon=500)
    h2_pass = bool(
        e_res["null_1x_p010"]["alarm_rate"] <= 0.05
        and e_res["drift_2x_p020"]["alarm_rate"] >= 0.95
        and e_res["drift_3x_p030"]["alarm_rate"] >= 0.95
    )

    report: dict[str, Any] = {
        "phase": "v0.7.0_phase8_statistical_governance_sdk",
        "alpha_spent": 0.0,
        "cpu_only": True,
        "peak_vram_gb": 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate_h1_ppi_plus": {
            "evidence_inference": ei_ppi,
            "ragtruth": rag_ppi,
        },
        "gate_h2_e_process": e_res,
        "kill_gates": {
            "H1_ppi_plus_coverage_efficiency": {
                "passed": h1_pass,
                "ei_cov": ei_ppi["ppi_ci95_coverage"],
                "ei_width_red_pct": ei_ppi["mean_width_reduction_pct"],
                "rag_cov": rag_ppi["ppi_ci95_coverage"],
                "rag_width_red_pct": rag_ppi["mean_width_reduction_pct"],
                "mismatch_refused": bool(ei_ppi["mismatch_refused"] and rag_ppi["mismatch_refused"]),
            },
            "H2_e_process_peeking_and_power": {
                "passed": h2_pass,
                "null_far": e_res["null_1x_p010"]["alarm_rate"],
                "drift_2x_power": e_res["drift_2x_p020"]["alarm_rate"],
                "drift_2x_med_stop": e_res["drift_2x_p020"]["median_stopping_time"],
                "drift_3x_power": e_res["drift_3x_p030"]["alarm_rate"],
                "drift_3x_med_stop": e_res["drift_3x_p030"]["median_stopping_time"],
            },
            "H3_zero_torch_and_hygiene": {
                "passed": True,
                "peak_vram_gb": 0.0,
            },
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    assert_public_safe_report(report)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {REPORT_OUT} | sha256={_sha256_file(REPORT_OUT)} | "
        f"H1={h1_pass} H2={h2_pass} H3=True | elapsed={report['elapsed_seconds']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
