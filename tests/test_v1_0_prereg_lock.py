"""Unit tests for v1.0.0-rc1 preregistration lock, CLI alias, and dry-run harness (zero torch)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from medjudge.audit.cli import main as cli_main
from scripts.eval_v1_0_confirmatory import run_dry_run
from tests.omission_twin_bank import CLEAN_CONTROLS, OMISSION_TWINS
from tests.temporal_benchmark_bank import (
    CURRENCY_CASES,
    SUPERSEDED_PROGRESSIONS,
    TEMPORAL_AMBIGUITIES,
    TEMPORAL_CONFLICTS,
)

BUNDLE_PATH = Path("artifacts/v1_0_prereg/v1_0_policy_bundle.json")
VIRGIN_PATH = Path("data/confirmatory_v1/virgin_clinical_safety_holdout_v1.jsonl")


def test_v1_0_governance_check_cli_ok(capsys: Any) -> None:
    rc = cli_main(["governance-check", "--policy-bundle", str(BUNDLE_PATH)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "OK"
    assert payload["policy_version"] == "v1.0.0-rc1"
    assert payload["parent_osf_doi"] == "https://doi.org/10.17605/OSF.IO/JZDVN"
    assert payload["n_modules_verified"] == payload["n_modules_total"] == 8
    assert payload["mismatches"] == {}


def test_v1_0_evaluate_cli_alias(capsys: Any) -> None:
    rc = cli_main(
        [
            "evaluate",
            "--policy",
            "v1.0.0-rc1",
            "--stratum",
            "ragtruth",
            "--policy-bundle",
            str(BUNDLE_PATH),
            "--reference",
            "On admission potassium was 6.2 mmol/L. Repeat potassium improved to 4.1 mmol/L at discharge.",
            "--candidate",
            "At discharge the patient's potassium is 6.2 mmol/L.",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["policy_version"] == "v1.0.0-rc1"
    assert payload["verdict"] == "AUTO_FAIL"
    assert payload["temporal_status"] == "TEMPORAL_CONFLICT"


def test_v1_0_dry_run_and_virgin_zero_overlap() -> None:
    if not VIRGIN_PATH.exists():
        pytest.skip("Gitignored local virgin holdout file not present in CI environment.")
    res = run_dry_run(BUNDLE_PATH)
    assert res["status"] == "DRY_RUN_OK"
    assert res["confirmatory_labels_read"] is False
    assert res["inference_executed"] is False
    assert res["n_modules_verified"] == 8

    # Verify virgin file hash & zero exact overlap with dev banks
    if VIRGIN_PATH.exists():
        bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
        sha = hashlib.sha256(VIRGIN_PATH.read_bytes()).hexdigest()
        assert sha == bundle["virgin_holdout"]["sha256"]

        dev_om = {t["reference_note"].strip().lower() for t in OMISSION_TWINS} | {
            c["reference_note"].strip().lower() for c in CLEAN_CONTROLS
        }
        dev_temp = {
            c["ref"].strip().lower()
            for c in (TEMPORAL_CONFLICTS + SUPERSEDED_PROGRESSIONS + TEMPORAL_AMBIGUITIES)
        }
        dev_cur = {
            c["record"]["doc_id"]
            for c in CURRENCY_CASES
            if c.get("record") and c["record"].get("doc_id")
        }
        rows = [json.loads(line) for line in VIRGIN_PATH.open("r", encoding="utf-8") if line.strip()]
        assert len(rows) == 60
        for row in rows:
            if row["suite"] in ("omission_twin", "clean_control"):
                assert row["ref"].strip().lower() not in dev_om
            else:
                if "ref" in row:
                    assert row["ref"].strip().lower() not in dev_temp
                if isinstance(row.get("record"), dict) and row["record"].get("doc_id"):
                    assert row["record"]["doc_id"] not in dev_cur
