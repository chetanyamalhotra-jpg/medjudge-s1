"""Automated cross-split entity-leakage, manifest reconciliation, and license quarantine test."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = PROCESSED_DIR / "ingestion_manifest.json"
HOLDOUT_MEDEC_PATH = Path("data/holdout/medec_ms_test.jsonl")
HOLDOUT_HB_HARD_PATH = Path("data/holdout/healthbench_hard.jsonl")
HOLDOUT_HB_PRO_PATH = Path("data/holdout/healthbench_professional_tagged.jsonl")
SPLIT_NAMES = ("d_train", "d_val", "d_t", "d_tau")

PROCESSED_V2_DIR = Path("data/processed_v2")
MANIFEST_V2_PATH = PROCESSED_V2_DIR / "ingestion_manifest_v2.json"
SPLIT_V2_NAMES = ("d_train_v2", "d_val_v2", "d_t_v2", "d_tau_v2")
PROCESSED_G2_DIR = Path("data/processed_g2")
MANIFEST_G2_PATH = PROCESSED_G2_DIR / "ingestion_manifest_g2.json"
SPLIT_G2_NAMES = ("d_train_g2", "d_val_g2", "d_t_g2", "d_tau_g2")
PROCESSED_G2_TIER_A_DIR = Path("data/processed_g2_tier_a")
MANIFEST_G2_TIER_A_PATH = PROCESSED_G2_TIER_A_DIR / "ingestion_manifest_g2_tier_a.json"
CONFIRMATORY_G2_TIER_A_PATH = Path("data/holdout/g2_tier_a_confirmatory_test.jsonl")
SPLIT_G2_TIER_A_NAMES = (
    "d_train_g2",
    "d_val_g2",
    "d_t_g2",
    "d_tau_g2",
    "g2_tier_a_confirmatory_test",
)
TIER_A_PMC_LICENSES = frozenset({"CC0", "CC BY", "PD"})
_CANDIDATE_RE = re.compile(r"\[CANDIDATE_RESPONSE\]\n(.*)\Z", flags=re.DOTALL)

FORBIDDEN_DATASETS = {
    "medcalc-bench",
    "medr-bench",
    "medec-uw",
    "meddialog",
    "medexqa",
    "mimic-iv",
    "healthbench-hard",
    "healthbench-professional",
    "medec-ms-test",
}


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_cross_split_entity_leakage_manifest_and_quarantine() -> None:
    if not PROCESSED_DIR.exists() or not MANIFEST_PATH.exists():
        pytest.skip("data/processed artifacts not present on disk")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    splits_meta = manifest["splits_with_unknown"]

    entity_sets: dict[str, set[str]] = {}
    text_ids_by_split: dict[str, set[str]] = {}
    total_records = 0
    total_pass_fail = 0
    total_unknown = 0

    for split_name in SPLIT_NAMES:
        split_path = PROCESSED_DIR / f"{split_name}.jsonl"
        assert split_path.exists(), f"Missing split file: {split_path}"
        rows = _load_jsonl(split_path)
        expected = splits_meta[split_name]

        assert len(rows) == expected["count"], f"{split_name} count mismatch"
        entities = {str(r["entity_id"]) for r in rows}
        assert len(entities) == expected["unique_entities"], f"{split_name} unique_entities mismatch"

        by_label = dict(Counter(str(r["label"]) for r in rows))
        assert by_label == expected["by_label"], f"{split_name} label counts mismatch"

        by_dataset = dict(Counter(str(r["dataset_name"]) for r in rows))
        assert by_dataset == expected["by_dataset"], f"{split_name} dataset counts mismatch"

        for r in rows:
            ds_name = str(r["dataset_name"]).strip().lower()
            assert ds_name not in FORBIDDEN_DATASETS, f"Forbidden dataset '{ds_name}' in {split_name}"
            eid = str(r["entity_id"]).lower()
            assert "medec-uw" not in eid and not eid.startswith("uw-"), (
                f"MEDEC-UW identifier leaked into {split_name}: {eid}"
            )
            tid = str(r.get("metadata", {}).get("text_id", "")).lower()
            if tid:
                assert not tid.startswith("uw-") and "medec-uw" not in tid, (
                    f"MEDEC-UW text_id leaked into {split_name}: {tid}"
                )

        entity_sets[split_name] = entities
        text_ids_by_split[split_name] = {
            str(r["metadata"]["text_id"])
            for r in rows
            if isinstance(r.get("metadata"), dict) and r["metadata"].get("text_id")
        }
        total_records += len(rows)
        total_pass_fail += by_label.get("PASS", 0) + by_label.get("FAIL", 0)
        total_unknown += by_label.get("UNKNOWN", 0)

    # Reconcile 23,145 PASS/FAIL + 1,161 synthetic UNKNOWN = 24,306 total
    assert total_pass_fail == manifest["retained_after_dedup"] == 23145
    assert total_unknown == 1161
    assert total_records == 24306

    # Assert zero entity_id overlap across all split pairs
    for i, s1 in enumerate(SPLIT_NAMES):
        for s2 in SPLIT_NAMES[i + 1 :]:
            overlap = entity_sets[s1] & entity_sets[s2]
            assert not overlap, f"Entity leakage between {s1} and {s2}: {list(overlap)[:5]}"

    # Assert zero overlap with sealed MEDEC-MS Test holdout if present on disk
    if HOLDOUT_MEDEC_PATH.exists():
        holdout_rows = _load_jsonl(HOLDOUT_MEDEC_PATH)
        assert len(holdout_rows) == manifest["sealed_holdout_medec_ms_test_count"]
        holdout_tids = {str(r["text_id"]) for r in holdout_rows}
        holdout_eids = {f"medec-ms:{tid}" for tid in holdout_tids}
        for split_name in SPLIT_NAMES:
            assert entity_sets[split_name].isdisjoint(holdout_eids)
            assert text_ids_by_split[split_name].isdisjoint(holdout_tids)


def test_v02_cross_split_entity_leakage_manifest_and_holdouts() -> None:
    if not PROCESSED_V2_DIR.exists() or not MANIFEST_V2_PATH.exists():
        pytest.skip("data/processed_v2 artifacts not present on disk")

    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    splits_meta = manifest["splits"]

    all_ids_by_split: dict[str, set[str]] = {}
    total_records = 0
    total_pass = 0
    total_fail = 0
    total_unknown = 0
    global_by_domain: dict[str, Counter[str]] = defaultdict(Counter)

    for split_name in SPLIT_V2_NAMES:
        split_path = PROCESSED_V2_DIR / f"{split_name}.jsonl"
        assert split_path.exists(), f"Missing v0.2 split file: {split_path}"
        rows = _load_jsonl(split_path)
        expected = splits_meta[split_name]

        assert len(rows) == expected["count"], f"{split_name} count mismatch"
        entities = {str(r["entity_id"]) for r in rows}
        assert len(entities) == expected["unique_entities"]

        donors: set[str] = set()
        by_domain: dict[str, Counter[str]] = defaultdict(Counter)
        mh_by_entity: dict[str, dict[str, str]] = defaultdict(dict)

        for r in rows:
            ds_name = str(r["dataset_name"]).strip().lower()
            assert ds_name not in FORBIDDEN_DATASETS, f"Forbidden dataset '{ds_name}' in {split_name}"
            eid = str(r["entity_id"])
            assert "medec-uw" not in eid.lower() and not eid.lower().startswith("uw-")

            meta = r.get("metadata") or {}
            if isinstance(meta, dict):
                raw_d = str(meta.get("donor_entity_id", ""))
                for tok in raw_d.split(","):
                    if tok.strip():
                        donors.add(tok.strip())
                dom = str(meta.get("domain", "unknown"))
                lbl = str(r["label"])
                by_domain[dom][lbl] += 1
                by_domain[dom]["total"] += 1
                global_by_domain[dom][lbl] += 1
                global_by_domain[dom]["total"] += 1

                if ds_name == "medhallu":
                    cand_match = _CANDIDATE_RE.search(str(r["text"]))
                    assert cand_match is not None
                    mh_by_entity[eid][lbl] = cand_match.group(1)
                    if lbl == "FAIL":
                        assert meta.get("fail_mode") == "contradiction_flip", (
                            f"MedHallu FAIL must use contradiction_flip, got {meta.get('fail_mode')}"
                        )
                        assert meta.get("donor_entity_id", "") == "", (
                            f"MedHallu FAIL must have zero donor swaps: {eid}"
                        )

        # Every MedHallu anchor must have identical candidate answer across PASS and FAIL
        for eid, pair_cands in mh_by_entity.items():
            assert "PASS" in pair_cands and "FAIL" in pair_cands, (
                f"Incomplete symmetric pair for {eid} in {split_name}"
            )
            assert pair_cands["PASS"] == pair_cands["FAIL"], (
                f"Candidate mismatch between PASS and FAIL for {eid}"
            )

        by_label = dict(Counter(str(r["label"]) for r in rows))
        assert by_label == expected["by_label"]
        assert (
            by_label.get("PASS", 0) + by_label.get("FAIL", 0) + by_label.get("UNKNOWN", 0)
            == len(rows)
        )
        assert dict(Counter(str(r["dataset_name"]) for r in rows)) == expected["by_dataset"]
        for dom, exp_dom in expected["by_domain"].items():
            assert dict(by_domain[dom]) == exp_dom

        all_ids_by_split[split_name] = entities | donors
        total_records += len(rows)
        total_pass += by_label.get("PASS", 0)
        total_fail += by_label.get("FAIL", 0)
        total_unknown += by_label.get("UNKNOWN", 0)

    assert total_pass + total_fail + total_unknown == total_records == manifest["totals"]["count"]
    for dom, exp_dom in manifest["totals"]["by_domain"].items():
        assert dict(global_by_domain[dom]) == exp_dom

    # Assert 0 (entity_id | donor_entity_id) overlap across all split pairs
    for i, s1 in enumerate(SPLIT_V2_NAMES):
        for s2 in SPLIT_V2_NAMES[i + 1 :]:
            overlap = all_ids_by_split[s1] & all_ids_by_split[s2]
            assert not overlap, f"v0.2 leakage between {s1} and {s2}: {list(overlap)[:5]}"

    # Assert 0 overlap against all sealed holdouts
    holdout_eids: set[str] = set()
    if HOLDOUT_MEDEC_PATH.exists():
        holdout_eids.update(f"medec-ms:{r['text_id']}" for r in _load_jsonl(HOLDOUT_MEDEC_PATH))
    if HOLDOUT_HB_HARD_PATH.exists():
        holdout_eids.update(f"healthbench:{r['prompt_id']}" for r in _load_jsonl(HOLDOUT_HB_HARD_PATH))
    if HOLDOUT_HB_PRO_PATH.exists():
        holdout_eids.update(f"healthbench:{r['prompt_id']}" for r in _load_jsonl(HOLDOUT_HB_PRO_PATH))

    for split_name, ids in all_ids_by_split.items():
        assert ids.isdisjoint(holdout_eids), f"Holdout leaked into {split_name}"

    nat_path = PROCESSED_V2_DIR / "d_val_hb_natural.jsonl"
    assert nat_path.exists(), f"Missing natural HealthBench validation split: {nat_path}"
    nat_rows = _load_jsonl(nat_path)
    nat_expected = manifest["d_val_hb_natural"]
    assert len(nat_rows) == nat_expected["count"]
    nat_eids = {str(r["entity_id"]) for r in nat_rows}
    assert len(nat_eids) == nat_expected["unique_entities"]
    for other in ("d_train_v2", "d_t_v2", "d_tau_v2"):
        assert nat_eids.isdisjoint(all_ids_by_split[other]), (
            f"d_val_hb_natural leaked into {other}"
        )
    assert nat_eids.isdisjoint(holdout_eids), "Holdout leaked into d_val_hb_natural"


def test_g2_cross_split_entity_leakage_and_quarantine() -> None:
    from medjudge.training.license_quarantine import (  # noqa: PLC0415
        DatasetQuarantineError,
        LicenseTier,
        assert_dataset_allowed,
    )

    assert assert_dataset_allowed("evidence-inference", purpose="train") == LicenseTier.TIER_A_PERMISSIVE
    assert assert_dataset_allowed("ragtruth", purpose="train") == LicenseTier.TIER_A_PERMISSIVE
    assert assert_dataset_allowed("wanli", purpose="train") == LicenseTier.TIER_A_PERMISSIVE
    for forbidden_nc in ("scifact", "healthver", "bionli", "snli", "anli", "fever", "multi-nli"):
        with pytest.raises(DatasetQuarantineError):
            assert_dataset_allowed(forbidden_nc, purpose="train")

    if not PROCESSED_G2_DIR.exists() or not MANIFEST_G2_PATH.exists():
        pytest.skip("data/processed_g2 artifacts not present on disk")

    manifest = json.loads(MANIFEST_G2_PATH.read_text(encoding="utf-8"))
    splits_meta = manifest["splits"]
    all_ids_by_split: dict[str, set[str]] = {}
    total_records = 0

    for split_name in SPLIT_G2_NAMES:
        split_path = PROCESSED_G2_DIR / f"{split_name}.jsonl"
        assert split_path.exists(), f"Missing g2 split file: {split_path}"
        rows = _load_jsonl(split_path)
        expected = splits_meta[split_name]
        assert len(rows) == expected["count"]

        entities = {str(r["entity_id"]) for r in rows}
        assert len(entities) == expected["unique_entities"]

        donors: set[str] = set()
        ei_dir_counts: dict[str, Counter[str]] = {"PASS": Counter(), "FAIL": Counter()}
        by_corpus: dict[str, Counter[str]] = defaultdict(Counter)

        for r in rows:
            ds_name = str(r["dataset_name"]).strip().lower()
            assert ds_name in {"evidence-inference", "ragtruth"}
            assert_dataset_allowed(ds_name, purpose="train")
            meta = r.get("metadata") or {}
            assert isinstance(meta, dict)
            corpus = str(meta.get("corpus", ""))
            lbl = str(r["label"])
            by_corpus[corpus][lbl] += 1
            by_corpus[corpus]["total"] += 1

            donor = str(meta.get("donor_entity_id", "")).strip()
            if donor:
                donors.add(donor)
            if corpus == "evidence_inference" and lbl in ("PASS", "FAIL"):
                ei_dir_counts[lbl][str(meta.get("direction", ""))] += 1

        assert dict(ei_dir_counts["PASS"]) == dict(ei_dir_counts["FAIL"]), (
            f"EI directional imbalance in {split_name}: {ei_dir_counts}"
        )
        assert dict(Counter(str(r["label"]) for r in rows)) == expected["by_label"]
        assert dict(Counter(str(r["dataset_name"]) for r in rows)) == expected["by_dataset"]
        for corpus, exp_c in expected["by_corpus"].items():
            assert dict(by_corpus[corpus]) == exp_c

        all_ids_by_split[split_name] = entities | donors
        total_records += len(rows)

    assert total_records == manifest["totals"]["count"]
    for i, s1 in enumerate(SPLIT_G2_NAMES):
        for s2 in SPLIT_G2_NAMES[i + 1 :]:
            overlap = all_ids_by_split[s1] & all_ids_by_split[s2]
            assert not overlap, f"g2 leakage between {s1} and {s2}: {list(overlap)[:5]}"


def test_g2_tier_a_cross_split_entity_leakage_and_license_audit() -> None:
    if not PROCESSED_G2_TIER_A_DIR.exists() or not MANIFEST_G2_TIER_A_PATH.exists():
        pytest.skip("data/processed_g2_tier_a artifacts not present on disk")

    manifest = json.loads(MANIFEST_G2_TIER_A_PATH.read_text(encoding="utf-8"))
    splits_meta = manifest["splits"]
    expected_sha256 = manifest["split_sha256"]
    retracted_pmcids = {str(x) for x in manifest["pmc_license_breakdown"]["retracted_pmcids"]}

    orig_pool_ids: set[str] = set()
    if PROCESSED_G2_DIR.exists():
        for pool_name in ("d_t_g2", "d_tau_g2"):
            orig_pool_ids.update(
                str(r["record_id"]) for r in _load_jsonl(PROCESSED_G2_DIR / f"{pool_name}.jsonl")
            )

    all_ids_by_split: dict[str, set[str]] = {}
    total_records = 0

    for split_name in SPLIT_G2_TIER_A_NAMES:
        split_path = (
            CONFIRMATORY_G2_TIER_A_PATH
            if split_name == "g2_tier_a_confirmatory_test"
            else PROCESSED_G2_TIER_A_DIR / f"{split_name}.jsonl"
        )
        assert split_path.exists(), f"Missing g2_tier_a split file: {split_path}"

        actual_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
        assert actual_sha == expected_sha256[f"{split_name}.jsonl"], (
            f"SHA-256 mismatch for {split_name}.jsonl"
        )

        rows = _load_jsonl(split_path)
        expected = splits_meta[split_name]
        assert len(rows) == expected["count"]

        entities = {str(r["entity_id"]) for r in rows}
        assert len(entities) == expected["unique_entities"]

        donors: set[str] = set()
        by_corpus: dict[str, Counter[str]] = defaultdict(Counter)
        tier_a_ids: set[str] = set()

        for r in rows:
            tier_a_ids.add(str(r["record_id"]))
            ds_name = str(r["dataset_name"]).strip().lower()
            assert ds_name in {"evidence-inference", "ragtruth"}
            meta = r.get("metadata") or {}
            assert isinstance(meta, dict)
            corpus = str(meta.get("corpus", ""))
            lbl = str(r["label"])
            by_corpus[corpus][lbl] += 1
            by_corpus[corpus]["total"] += 1

            donor = str(meta.get("donor_entity_id", "")).strip()
            if donor:
                donors.add(donor)
                assert donor in entities, f"Donor {donor} not in retained entities of {split_name}"

            if corpus == "evidence_inference":
                pmcid = str(meta.get("pmcid", "")).strip()
                donor_pmcid = donor.removeprefix("ei:PMC").strip() if donor else ""
                assert pmcid not in retracted_pmcids, (
                    f"Retracted PMCID {pmcid} present in {split_name}"
                )
                if donor_pmcid:
                    assert donor_pmcid not in retracted_pmcids, (
                        f"Retracted donor PMCID {donor_pmcid} present in {split_name}"
                    )
                assert meta.get("pmc_license") in TIER_A_PMC_LICENSES, (
                    f"Non-Tier-A PMC license in {split_name}: {meta.get('pmc_license')}"
                )
                assert meta.get("pmc_license_tier") == "TIER_A_PERMISSIVE"
                if donor:
                    assert meta.get("donor_pmc_license") in TIER_A_PMC_LICENSES, (
                        f"Non-Tier-A donor PMC license in {split_name}: {meta.get('donor_pmc_license')}"
                    )

        assert by_corpus["evidence_inference"]["PASS"] == by_corpus["evidence_inference"]["FAIL"], (
            f"EI PASS/FAIL count mismatch in {split_name}"
        )
        assert dict(Counter(str(r["label"]) for r in rows)) == expected["by_label"]
        assert dict(Counter(str(r["dataset_name"]) for r in rows)) == expected["by_dataset"]
        for corpus, exp_c in expected["by_corpus"].items():
            assert dict(by_corpus[corpus]) == exp_c

        if PROCESSED_G2_DIR.exists():
            if split_name in ("d_train_g2", "d_val_g2"):
                orig_rows = _load_jsonl(PROCESSED_G2_DIR / f"{split_name}.jsonl")
                orig_ids = {str(r["record_id"]) for r in orig_rows}
                assert tier_a_ids.issubset(orig_ids), (
                    f"Rows in {split_name} did not originate from processed_g2/{split_name}"
                )
                orig_rt = sum(
                    1 for r in orig_rows if (r.get("metadata") or {}).get("corpus") == "ragtruth"
                )
                assert by_corpus["ragtruth"]["total"] == orig_rt, (
                    f"RAGTruth count altered in {split_name}"
                )
            else:
                assert tier_a_ids.issubset(orig_pool_ids), (
                    f"Rows in {split_name} did not originate from processed_g2 d_t_g2+d_tau_g2 pool"
                )

        all_ids_by_split[split_name] = entities | donors
        total_records += len(rows)

    assert total_records == manifest["totals"]["count"]
    for i, s1 in enumerate(SPLIT_G2_TIER_A_NAMES):
        for s2 in SPLIT_G2_TIER_A_NAMES[i + 1 :]:
            overlap = all_ids_by_split[s1] & all_ids_by_split[s2]
            assert not overlap, f"g2_tier_a leakage between {s1} and {s2}: {list(overlap)[:5]}"

    holdout_eids: set[str] = set()
    if HOLDOUT_MEDEC_PATH.exists():
        holdout_eids.update(f"medec-ms:{r['text_id']}" for r in _load_jsonl(HOLDOUT_MEDEC_PATH))
    if HOLDOUT_HB_HARD_PATH.exists():
        holdout_eids.update(f"healthbench:{r['prompt_id']}" for r in _load_jsonl(HOLDOUT_HB_HARD_PATH))
    if HOLDOUT_HB_PRO_PATH.exists():
        holdout_eids.update(f"healthbench:{r['prompt_id']}" for r in _load_jsonl(HOLDOUT_HB_PRO_PATH))

    for split_name, ids in all_ids_by_split.items():
        assert ids.isdisjoint(holdout_eids), f"Holdout leaked into g2_tier_a {split_name}"
