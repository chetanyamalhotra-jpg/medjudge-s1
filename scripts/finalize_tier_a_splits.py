"""Remove retracted PMCIDs from Tier A splits and seal untouched confirmatory test holdout."""

from __future__ import annotations

import hashlib
import json
import os
import random
import stat
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TIER_A_DIR = Path("data/processed_g2_tier_a")
MANIFEST_PATH = TIER_A_DIR / "ingestion_manifest_g2_tier_a.json"
CONFIRMATORY_PATH = Path("data/holdout/g2_tier_a_confirmatory_test.jsonl")

POOL_SPLIT_NAMES = ("d_t_g2", "d_tau_g2")
ALL_SPLIT_NAMES = (
    "d_train_g2",
    "d_val_g2",
    "d_t_g2",
    "d_tau_g2",
    "g2_tier_a_confirmatory_test",
)
TARGET_COUNTS = {
    "d_t_g2": 1000,
    "d_tau_g2": 1000,
    "g2_tier_a_confirmatory_test": 1493,
}
SEED = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, readonly: bool = False) -> None:
    if path.exists() and not os.access(path, os.W_OK):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if readonly:
        os.chmod(path, stat.S_IREAD)


def _filter_retracted(
    rows: list[dict[str, Any]], retracted_pmcids: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for row in rows:
        meta = row.get("metadata") or {}
        if meta.get("corpus") == "evidence_inference":
            pmcid = str(meta.get("pmcid", "")).strip()
            donor_pmcid = str(meta.get("donor_entity_id", "")).removeprefix("ei:PMC").strip()
            if pmcid in retracted_pmcids or (donor_pmcid and donor_pmcid in retracted_pmcids):
                dropped.append(row)
                continue
        kept.append(row)
    return kept, dropped


def _build_connected_components(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    adj: dict[str, set[str]] = defaultdict(set)
    rows_by_eid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        eid = str(row["entity_id"])
        rows_by_eid[eid].append(row)
        donor = str((row.get("metadata") or {}).get("donor_entity_id", "")).strip()
        if donor:
            adj[eid].add(donor)
            adj[donor].add(eid)

    seen: set[str] = set()
    components: list[list[dict[str, Any]]] = []
    for eid in sorted(rows_by_eid.keys()):
        if eid in seen:
            continue
        stack = [eid]
        comp_eids: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp_eids.add(cur)
            stack.extend(adj[cur] - seen)
        comp_rows = [r for ce in sorted(comp_eids) for r in rows_by_eid.get(ce, [])]
        if comp_rows:
            components.append(comp_rows)
    return components


def _partition_pool(
    pool_rows: list[dict[str, Any]], seed: int = SEED
) -> dict[str, list[dict[str, Any]]]:
    """Partition connected entity/donor components into d_t_g2 (~1000), d_tau_g2 (~1000), confirmatory (~1493)."""
    components = _build_connected_components(pool_rows)
    ei_comps = [c for c in components if (c[0].get("metadata") or {}).get("corpus") == "evidence_inference"]
    rt_comps = [c for c in components if (c[0].get("metadata") or {}).get("corpus") != "evidence_inference"]

    total_pool = len(pool_rows)
    fracs = {
        k: TARGET_COUNTS[k] / max(total_pool, 1)
        for k in ("d_t_g2", "d_tau_g2", "g2_tier_a_confirmatory_test")
    }
    rng = random.Random(seed)
    assigned: dict[str, list[dict[str, Any]]] = {
        "d_t_g2": [],
        "d_tau_g2": [],
        "g2_tier_a_confirmatory_test": [],
    }

    for group_comps in (ei_comps, rt_comps):
        group_total = sum(len(c) for c in group_comps)
        group_targets = {k: group_total * fracs[k] for k in assigned}
        group_counts = {k: 0 for k in assigned}

        # Deterministic shuffle then assign largest components first within slight jitter
        shuffled = list(group_comps)
        rng.shuffle(shuffled)
        shuffled.sort(key=len, reverse=True)
        for comp in shuffled:
            best_bucket = max(
                assigned.keys(),
                key=lambda k: (group_targets[k] - group_counts[k], -group_counts[k]),
            )
            assigned[best_bucket].extend(comp)
            group_counts[best_bucket] += len(comp)

    for _bucket, rows in assigned.items():
        rng.shuffle(rows)
    return assigned


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    entities = {str(r["entity_id"]) for r in rows}
    donors = {
        str((r.get("metadata") or {}).get("donor_entity_id", "")).strip()
        for r in rows
        if (r.get("metadata") or {}).get("donor_entity_id")
    }
    ei_pmcids_retained = {
        str((r.get("metadata") or {}).get("pmcid", "")).strip()
        for r in rows
        if (r.get("metadata") or {}).get("corpus") == "evidence_inference"
    }
    by_corpus: dict[str, dict[str, int]] = {}
    for corpus in ("evidence_inference", "ragtruth"):
        sub = [r for r in rows if (r.get("metadata") or {}).get("corpus") == corpus]
        c = Counter(str(r["label"]) for r in sub)
        by_corpus[corpus] = {
            "PASS": c.get("PASS", 0),
            "FAIL": c.get("FAIL", 0),
            "UNKNOWN": c.get("UNKNOWN", 0),
            "total": len(sub),
        }

    dir_counts: dict[str, dict[str, int]] = {"PASS": {}, "FAIL": {}}
    for lbl in ("PASS", "FAIL"):
        dc = Counter(
            str((r.get("metadata") or {}).get("direction", ""))
            for r in rows
            if (r.get("metadata") or {}).get("corpus") == "evidence_inference"
            and str(r["label"]) == lbl
        )
        dir_counts[lbl] = {k: int(dc.get(k, 0)) for k in ("-1", "0", "1")}

    max_dir_share_delta_pp = 0.0
    for lbl_k in ("-1", "0", "1"):
        p_tot = max(sum(dir_counts["PASS"].values()), 1)
        f_tot = max(sum(dir_counts["FAIL"].values()), 1)
        delta_pp = abs(dir_counts["PASS"][lbl_k] / p_tot - dir_counts["FAIL"][lbl_k] / f_tot) * 100.0
        max_dir_share_delta_pp = max(max_dir_share_delta_pp, delta_pp)

    return {
        "count": len(rows),
        "unique_entities": len(entities),
        "unique_donors": len(donors),
        "ei_unique_pmcids_retained": len(ei_pmcids_retained),
        "by_label": dict(Counter(str(r["label"]) for r in rows)),
        "by_dataset": dict(Counter(str(r["dataset_name"]) for r in rows)),
        "by_corpus": by_corpus,
        "ei_direction_counts": dir_counts,
        "ei_max_direction_share_delta_pp": round(max_dir_share_delta_pp, 4),
    }


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    retracted_pmcids = {str(x).strip() for x in manifest["pmc_license_breakdown"]["retracted_pmcids"]}

    retracted_dropped_summary: dict[str, int] = {}
    retracted_pmcids_found: set[str] = set()

    # 1. Remove any retracted PMCIDs from d_train_g2 and d_val_g2
    cleaned_splits: dict[str, list[dict[str, Any]]] = {}
    for sname in ("d_train_g2", "d_val_g2"):
        rows = _iter_jsonl(TIER_A_DIR / f"{sname}.jsonl")
        kept, dropped = _filter_retracted(rows, retracted_pmcids)
        retracted_dropped_summary[sname] = len(dropped)
        for dr in dropped:
            m = dr.get("metadata") or {}
            if str(m.get("pmcid", "")) in retracted_pmcids:
                retracted_pmcids_found.add(str(m.get("pmcid")))
            dp = str(m.get("donor_entity_id", "")).removeprefix("ei:PMC").strip()
            if dp in retracted_pmcids:
                retracted_pmcids_found.add(dp)
        _write_jsonl(TIER_A_DIR / f"{sname}.jsonl", kept, readonly=False)
        cleaned_splits[sname] = kept

    # 2. Clean & repartition untouched d_t_g2 + d_tau_g2 pool
    pool_raw: list[dict[str, Any]] = []
    for sname in POOL_SPLIT_NAMES:
        rows = _iter_jsonl(TIER_A_DIR / f"{sname}.jsonl")
        kept, dropped = _filter_retracted(rows, retracted_pmcids)
        retracted_dropped_summary[sname] = len(dropped)
        pool_raw.extend(kept)

    partitioned = _partition_pool(pool_raw, seed=SEED)
    for bucket, b_rows in partitioned.items():
        cleaned_splits[bucket] = b_rows
        if bucket == "g2_tier_a_confirmatory_test":
            _write_jsonl(CONFIRMATORY_PATH, b_rows, readonly=True)
        else:
            _write_jsonl(TIER_A_DIR / f"{bucket}.jsonl", b_rows, readonly=False)

    # 3. Verify zero entity/donor overlap across all 5 splits
    ids_by_split: dict[str, set[str]] = {}
    for sname, srows in cleaned_splits.items():
        eids = {str(r["entity_id"]) for r in srows}
        donors = {
            str((r.get("metadata") or {}).get("donor_entity_id", "")).strip()
            for r in srows
            if (r.get("metadata") or {}).get("donor_entity_id")
        }
        assert donors.issubset(eids), f"Orphan donor in {sname}"
        ids_by_split[sname] = eids | donors
    for i, s1 in enumerate(ALL_SPLIT_NAMES):
        for s2 in ALL_SPLIT_NAMES[i + 1 :]:
            ov = ids_by_split[s1] & ids_by_split[s2]
            assert not ov, f"Overlap between {s1} and {s2}: {list(ov)[:5]}"

    # 4. Update manifest + compute final SHA-256 hashes
    split_paths = {
        "d_train_g2.jsonl": TIER_A_DIR / "d_train_g2.jsonl",
        "d_val_g2.jsonl": TIER_A_DIR / "d_val_g2.jsonl",
        "d_t_g2.jsonl": TIER_A_DIR / "d_t_g2.jsonl",
        "d_tau_g2.jsonl": TIER_A_DIR / "d_tau_g2.jsonl",
        "g2_tier_a_confirmatory_test.jsonl": CONFIRMATORY_PATH,
    }
    split_sha256 = {key: _sha256_file(path) for key, path in split_paths.items()}

    all_rows = [r for sname in ALL_SPLIT_NAMES for r in cleaned_splits[sname]]
    manifest["version"] = "0.2.0-g2-tier-a-osf-locked"
    manifest["retraction_cleanup"] = {
        "checked_retracted_pmcids": sorted(retracted_pmcids),
        "retracted_pmcids_found_and_removed": sorted(retracted_pmcids_found),
        "rows_dropped_by_split": retracted_dropped_summary,
        "total_retracted_rows_dropped": sum(retracted_dropped_summary.values()),
    }
    manifest["confirmatory_holdout_path"] = str(CONFIRMATORY_PATH.as_posix())
    manifest["splits"] = {sname: _summarize_split(cleaned_splits[sname]) for sname in ALL_SPLIT_NAMES}
    manifest["totals"] = _summarize_split(all_rows)
    manifest["split_sha256"] = split_sha256

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    all_hashes = {
        **split_sha256,
        "ingestion_manifest_g2_tier_a.json": _sha256_file(MANIFEST_PATH),
    }

    out = {
        "retraction_cleanup": manifest["retraction_cleanup"],
        "splits": manifest["splits"],
        "totals": manifest["totals"],
        "locked_sha256": all_hashes,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
