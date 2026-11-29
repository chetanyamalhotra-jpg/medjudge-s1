"""Build strictly disjoint v0.2 training, validation, calibration, and threshold splits."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from medjudge.schemas.models import Verdict
from medjudge.training.grounding_pairs import (
    RawMedHalluItem,
    generate_four_way_grounding_splits,
    load_raw_medhallu_items,
)
from medjudge.training.license_quarantine import (
    DatasetRecord,
    assert_dataset_allowed,
    deduplicate_minhash_lsh,
    scan_for_phi,
)
from scripts.ingest_healthbench_meta import (
    HOLDOUT_HARD_PATH,
    HOLDOUT_PRO_PATH,
    ingest_healthbench_meta_splits,
)

PROCESSED_V2_DIR = Path("data/processed_v2")
HOLDOUT_MEDEC_PATH = Path("data/holdout/medec_ms_test.jsonl")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, records: list[DatasetRecord]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def _donor_ids(records: list[DatasetRecord]) -> set[str]:
    donors: set[str] = set()
    for rec in records:
        raw_d = rec.metadata.get("donor_entity_id", "")
        for tok in raw_d.split(","):
            if tok.strip():
                donors.add(tok.strip())
    return donors


def _dedup_and_filter_raw_medhallu(
    items: list[RawMedHalluItem],
) -> tuple[list[RawMedHalluItem], int, int, dict[str, int]]:
    phi_dropped = 0
    phi_hit_types: Counter[str] = Counter()
    phi_clean: list[RawMedHalluItem] = []

    for item in items:
        combined = f"{item.question}\n{item.knowledge}\n{item.ground_truth}"
        hits = scan_for_phi(combined)
        if hits:
            phi_dropped += 1
            phi_hit_types.update(hits)
            continue
        phi_clean.append(item)

    temp_records = [
        DatasetRecord(
            record_id=item.entity_id,
            dataset_name="medhallu",
            entity_id=item.entity_id,
            text=f"{item.question}\n{item.knowledge}",
            label=Verdict.PASS,
        )
        for item in phi_clean
    ]
    deduped = deduplicate_minhash_lsh(
        temp_records, jaccard_threshold=0.70, allow_same_entity_pairs=False
    )
    kept_ids = {r.entity_id for r in deduped}
    dedup_clean = [item for item in phi_clean if item.entity_id in kept_ids]
    dedup_dropped = len(phi_clean) - len(dedup_clean)
    return dedup_clean, phi_dropped, dedup_dropped, dict(phi_hit_types)


def _split_summary(records: list[DatasetRecord]) -> dict[str, Any]:
    by_label = dict(Counter(r.label.value for r in records))
    by_dataset = dict(Counter(r.dataset_name for r in records))
    by_domain_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        dom = rec.metadata.get("domain", "unknown")
        by_domain_counts[dom][rec.label.value] += 1
        by_domain_counts[dom]["total"] += 1

    by_domain: dict[str, dict[str, int]] = {}
    for dom in sorted(by_domain_counts.keys()):
        cnt = by_domain_counts[dom]
        p_n = int(cnt.get("PASS", 0))
        f_n = int(cnt.get("FAIL", 0))
        u_n = int(cnt.get("UNKNOWN", 0))
        tot = int(cnt.get("total", 0))
        assert p_n + f_n + u_n == tot, f"Domain reconciliation failed for {dom}"
        by_domain[dom] = {"PASS": p_n, "FAIL": f_n, "UNKNOWN": u_n, "total": tot}

    assert (
        by_label.get("PASS", 0) + by_label.get("FAIL", 0) + by_label.get("UNKNOWN", 0)
        == len(records)
    )
    return {
        "count": len(records),
        "unique_entities": len({r.entity_id for r in records}),
        "unique_donors": len(_donor_ids(records)),
        "by_label": by_label,
        "by_dataset": by_dataset,
        "by_domain": by_domain,
    }


def main() -> int:
    PROCESSED_V2_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Symmetric MedHallu Grounding
    assert_dataset_allowed("medhallu", purpose="train")
    raw_medhallu = load_raw_medhallu_items()
    clean_medhallu, mh_phi_dropped, mh_dedup_dropped, mh_phi_hits = _dedup_and_filter_raw_medhallu(
        raw_medhallu
    )
    mh_splits = generate_four_way_grounding_splits(
        clean_medhallu,
        ratios=(0.70, 0.10, 0.10, 0.10),
        seed=42,
        unknown_rate=0.25,
    )

    # 2. HealthBench oss_meta_eval (s2_hedging_uncertainty + s3_context_seeking)
    hb_splits, d_val_hb_natural, hb_summary = ingest_healthbench_meta_splits(
        ratios=(0.60, 0.20, 0.10, 0.10),
        seed=42,
        unknown_rate=0.25,
    )

    split_names = ("d_train_v2", "d_val_v2", "d_t_v2", "d_tau_v2")
    merged_splits: dict[str, list[DatasetRecord]] = {}
    for idx, (sname, mh_part, hb_part) in enumerate(
        zip(
            split_names,
            (mh_splits.d_train, mh_splits.d_val, mh_splits.d_t, mh_splits.d_tau),
            (hb_splits.d_train, hb_splits.d_val, hb_splits.d_t, hb_splits.d_tau),
            strict=True,
        )
    ):
        combined = list(mh_part) + list(hb_part)
        for rec in combined:
            assert_dataset_allowed(rec.dataset_name, purpose="train")
            hits = scan_for_phi(rec.text)
            assert not hits, f"PHI detected in merged record {rec.record_id}: {hits}"
        rng = random.Random(42 + idx)
        rng.shuffle(combined)
        merged_splits[sname] = combined

    # 3. Verify 0 overlap of (entity_id | donor_entity_id) across all 6 split pairs
    all_ids_by_split = {
        sname: ({r.entity_id for r in recs} | _donor_ids(recs))
        for sname, recs in merged_splits.items()
    }
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = all_ids_by_split[s1] & all_ids_by_split[s2]
            assert not overlap, f"Cross-split entity/donor overlap {s1}<->{s2}: {list(overlap)[:5]}"

    # 4. Verify 0 overlap against all sealed holdouts
    hard_rows = _load_jsonl(HOLDOUT_HARD_PATH)
    pro_rows = _load_jsonl(HOLDOUT_PRO_PATH)
    hb_holdout_eids = {f"healthbench:{r['prompt_id']}" for r in (hard_rows + pro_rows)}
    medec_rows = _load_jsonl(HOLDOUT_MEDEC_PATH) if HOLDOUT_MEDEC_PATH.exists() else []
    medec_holdout_eids = {f"medec-ms:{r['text_id']}" for r in medec_rows}

    for sname, ids in all_ids_by_split.items():
        assert ids.isdisjoint(hb_holdout_eids), f"HealthBench holdout leaked into {sname}"
        assert ids.isdisjoint(medec_holdout_eids), f"MEDEC holdout leaked into {sname}"

    for sname in split_names:
        _write_jsonl(PROCESSED_V2_DIR / f"{sname}.jsonl", merged_splits[sname])

    # Validate & write unpaired natural HealthBench validation set (d_val_hb_natural.jsonl)
    for rec in d_val_hb_natural:
        assert_dataset_allowed(rec.dataset_name, purpose="train")
        assert not scan_for_phi(rec.text)
    nat_eids = {r.entity_id for r in d_val_hb_natural}
    for other in ("d_train_v2", "d_t_v2", "d_tau_v2"):
        assert nat_eids.isdisjoint(all_ids_by_split[other]), (
            f"d_val_hb_natural leaked into {other}"
        )
    assert nat_eids.isdisjoint(hb_holdout_eids)
    assert nat_eids.isdisjoint(medec_holdout_eids)
    _write_jsonl(PROCESSED_V2_DIR / "d_val_hb_natural.jsonl", d_val_hb_natural)

    all_records = [r for sname in split_names for r in merged_splits[sname]]
    totals = _split_summary(all_records)
    manifest: dict[str, Any] = {
        "version": "0.2.0",
        "medhallu_ingestion": {
            "raw_count": len(raw_medhallu),
            "phi_dropped": mh_phi_dropped,
            "phi_hit_types": mh_phi_hits,
            "dedup_dropped": mh_dedup_dropped,
            "retained_after_dedup": len(clean_medhallu),
        },
        "healthbench_ingestion": hb_summary,
        "sealed_holdouts": {
            "medec_ms_test": len(medec_rows),
            "healthbench_hard": len(hard_rows),
            "healthbench_professional_tagged": len(pro_rows),
        },
        "d_val_hb_natural": _split_summary(d_val_hb_natural),
        "splits": {sname: _split_summary(merged_splits[sname]) for sname in split_names},
        "totals": totals,
    }
    (PROCESSED_V2_DIR / "ingestion_manifest_v2.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
