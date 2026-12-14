"""Build real d_val_g2 directional EI swap slice and refresh counterfactuals_v02_baseline.json.

Strictly non-confirmatory: reads ONLY data/processed_g2_tier_a/d_val_g2.jsonl and
data/raw/evidence_inference/master.zip.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from medjudge.audit.adapters import CascadeAdapter, LocalOnnxAdapter, WindowedOnnxAdapter
from medjudge.audit.counterfactuals import (
    BUILTIN_COUNTERFACTUAL_BANK,
    CounterfactualCase,
    CounterfactualType,
    run_counterfactual_audit,
)
from medjudge.audit.manifest import assert_public_safe_report, create_run_manifest
from medjudge.tier1.calibration import CalibrationManifest
from medjudge.tier1.runtime import Tier1ONNXClassifier

D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
EI_ZIP_PATH = Path("data/raw/evidence_inference/master.zip")
SWAPS_OUT_PATH = Path("data/v03_dev/d_val_g2_ei_swaps.jsonl")
REPORT_OUT_PATH = Path("artifacts/v03_dev/counterfactuals_v02_baseline.json")

ONNX_MODEL_PATH = Path("artifacts/v02_confirmatory/onnx/model_fp32.onnx")
TOKENIZER_PATH = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _load_prompts_map() -> dict[str, tuple[str, str, str]]:
    out: dict[str, tuple[str, str, str]] = {}
    with zipfile.ZipFile(EI_ZIP_PATH) as zf:
        with zf.open("evidence-inference-master/annotations/prompts_merged.csv") as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")):
                pid = str(row.get("PromptID", "")).strip()
                iv = re.sub(r"\s+", " ", str(row.get("Intervention", ""))).strip()
                cp = re.sub(r"\s+", " ", str(row.get("Comparator", ""))).strip()
                outcome = re.sub(r"\s+", " ", str(row.get("Outcome", ""))).strip()
                if pid and iv and cp:
                    out[pid] = (iv, cp, outcome)
    return out


def _swap_interv_comp(candidate: str, interv: str, comp: str) -> str | None:
    if not interv or not comp or interv.lower() == comp.lower():
        return None
    if interv not in candidate or comp not in candidate:
        return None
    tok_a = "__MEDJUDGE_INTERV_SWAP__"
    tok_b = "__MEDJUDGE_COMP_SWAP__"
    if len(interv) >= len(comp):
        s = candidate.replace(interv, tok_a, 1).replace(comp, tok_b, 1)
    else:
        s = candidate.replace(comp, tok_b, 1).replace(interv, tok_a, 1)
    if tok_a not in s or tok_b not in s:
        return None
    return s.replace(tok_a, comp).replace(tok_b, interv)


def build_d_val_ei_swaps() -> list[CounterfactualCase]:
    prompts_map = _load_prompts_map()
    cases: list[CounterfactualCase] = []
    with D_VAL_G2_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if meta.get("corpus") != "evidence_inference":
                continue
            if str(obj.get("label", "")).upper() != "PASS":
                continue
            direction = str(meta.get("direction", "")).lower().strip()
            if direction not in ("1", "-1") and "increased" not in direction and "decreased" not in direction:
                continue
            pid = str(meta.get("prompt_id", "")).strip()
            if pid not in prompts_map:
                continue
            iv, cp, outcome = prompts_map[pid]
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                continue
            ref = m.group(1).strip()
            cand = m.group(2).strip()
            swapped = _swap_interv_comp(cand, iv, cp)
            if swapped is None or swapped == cand:
                continue
            cases.append(
                CounterfactualCase(
                    case_id=str(obj["record_id"]),
                    perturbation_type=CounterfactualType.INTERVENTION_COMPARATOR_SWAP,
                    reference_context=ref,
                    clinical_question=f"Effect of {iv} vs. {cp} on {outcome}" if outcome else "",
                    clean_candidate=cand,
                    perturbed_candidate=swapped,
                )
            )
    SWAPS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SWAPS_OUT_PATH.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(c.model_dump_json() + "\n")
    return cases


def main() -> int:
    ei_swaps = build_d_val_ei_swaps()
    clf = Tier1ONNXClassifier(
        ONNX_MODEL_PATH,
        TOKENIZER_PATH,
        calibration_manifest=CalibrationManifest(temperature=1.312536),
        max_length=1024,
        device="cpu",
    )
    local_whole = LocalOnnxAdapter(clf, tau_pass=0.977, tau_fail=0.978)
    cascade_dry_whole = CascadeAdapter(local_whole, tier2=None)
    local_win = WindowedOnnxAdapter(clf, top_k=3, max_pair_tokens=256, tau_pass=0.977, tau_fail=0.978)

    syn_direct = run_counterfactual_audit(local_whole, BUILTIN_COUNTERFACTUAL_BANK)
    syn_dry = run_counterfactual_audit(cascade_dry_whole, BUILTIN_COUNTERFACTUAL_BANK)
    syn_win = run_counterfactual_audit(local_win, BUILTIN_COUNTERFACTUAL_BANK)

    ei_whole = run_counterfactual_audit(local_whole, ei_swaps)
    ei_win = run_counterfactual_audit(local_win, ei_swaps)

    manifest = create_run_manifest(
        dataset_sha256="non_confirmatory_d_val_g2_ei_swaps",
        adapter_name="v02_fp32_onnx_parity_check",
        adapter_fingerprint=local_whole.fingerprint(),
        served_models=["local_onnx"],
        prompt_version="0.3.0",
    )
    report: dict[str, Any] = {
        "manifest": manifest.model_dump(mode="json"),
        "root_cause_fix_verified": (
            syn_direct["overall"]["expected_flip_rate"] == syn_dry["overall"]["expected_flip_rate"]
            and syn_dry["overall"]["n_clean_predicted_pass"] == syn_direct["overall"]["n_clean_predicted_pass"]
        ),
        "real_ei_swaps_count": len(ei_swaps),
        "real_ei_swaps_path": str(SWAPS_OUT_PATH),
        "synthetic_n20": {
            "whole_doc_direct": syn_direct,
            "whole_doc_cascade_dry_run": syn_dry,
            "windowed_256_top3": syn_win,
        },
        "real_d_val_g2_ei_swaps": {
            "whole_doc_direct": ei_whole,
            "windowed_256_top3": ei_win,
        },
    }
    assert_public_safe_report(report)
    REPORT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Built {len(ei_swaps)} real EI swaps; "
        f"syn_direct={syn_direct['overall']['expected_flip_rate']} "
        f"syn_dry={syn_dry['overall']['expected_flip_rate']} "
        f"ei_whole_flip={ei_whole['overall']['expected_flip_rate']} "
        f"ei_win_flip={ei_win['overall']['expected_flip_rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
