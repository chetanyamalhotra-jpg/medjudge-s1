"""Audit PMC Open Access licenses on Evidence Inference 2.0 and export strict Tier A splits."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Ensure project root is importable when invoked as `python scripts/filter_ei_pmc_licenses.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails  # noqa: E402
from scripts.eval_g2_comparison import (  # noqa: E402
    _G2_TEXT_RE,
    ANTI_PRIOR_JSON,
    LABEL_MAP,
    MODERNBERT_WANLI_ADAPTER,
    MODERNBERT_WANLI_STAGE1,
    SEED,
    SPAN_SIDECAR,
    _predict_medjudge_logits,
    _score_subset,
    _shuffle_within_corpus,
)

SOURCE_DIR = Path("data/processed_g2")
OUT_DIR = Path("data/processed_g2_tier_a")
SPLIT_NAMES = ("d_train_g2", "d_val_g2", "d_t_g2", "d_tau_g2")
CACHE_PATH = Path("artifacts/v02_prep/ei_pmc_license_lookup_cache.json")
AUDIT_REPORT_PATH = Path("artifacts/v02_prep/pmc_license_audit_report.json")

S3_BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

ESEARCH_FILTERS: tuple[tuple[str, str], ...] = (
    ("open_access", "open access[filter]"),
    ("cc0", "cc0 license[filter]"),
    ("cc_by", "cc by license[filter]"),
    ("cc_by_sa", "cc by-sa license[filter]"),
    ("cc_by_nd", "cc by-nd license[filter]"),
    ("cc_by_nc", "cc by-nc license[filter]"),
    ("cc_by_nc_sa", "cc by-nc-sa license[filter]"),
    ("cc_by_nc_nd", "cc by-nc-nd license[filter]"),
)
RESTRICTED_ESEARCH_KEYS = ("cc_by_sa", "cc_by_nd", "cc_by_nc", "cc_by_nc_sa", "cc_by_nc_nd")
TIER_A_LICENSES = frozenset({"CC0", "CC BY", "PD"})
_S3_VERSION_KEY_RE = re.compile(r"<Key>(metadata/PMC\d+\.(\d+)\.json)</Key>")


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


def _collect_ei_pmcids(splits_data: dict[str, list[dict[str, Any]]]) -> list[str]:
    pmcids: set[str] = set()
    for rows in splits_data.values():
        for row in rows:
            meta = row.get("metadata") or {}
            if meta.get("corpus") == "evidence_inference":
                pmcid = str(meta.get("pmcid", "")).strip()
                if pmcid:
                    pmcids.add(pmcid)
                donor = str(meta.get("donor_entity_id", "")).strip()
                if donor.startswith("ei:PMC"):
                    pmcids.add(donor.removeprefix("ei:PMC"))
    return sorted(pmcids, key=lambda x: int(x))


def _http_get_with_retries(
    client: httpx.Client, url: str, attempts: int = 4
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = client.get(url)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                time.sleep(0.5 * (2**attempt))
                continue
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"GET failed after {attempts} attempts for {url}: {last_exc}")


def _http_post_with_retries(
    client: httpx.Client, url: str, data: dict[str, Any], attempts: int = 5
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = client.post(url, data=data)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                time.sleep(1.0 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(1.0 * (2**attempt))
    raise RuntimeError(f"POST failed after {attempts} attempts for {url}: {last_exc}")


def _fetch_s3_one(pmcid: str, client: httpx.Client) -> tuple[str, dict[str, Any]]:
    url_v1 = f"{S3_BASE_URL}/metadata/PMC{pmcid}.1.json"
    try:
        resp = _http_get_with_retries(client, url_v1)
        if resp.status_code == 404:
            list_url = f"{S3_BASE_URL}/?list-type=2&prefix=metadata/PMC{pmcid}.&max-keys=10"
            list_resp = _http_get_with_retries(client, list_url)
            if list_resp.status_code == 200:
                matches = _S3_VERSION_KEY_RE.findall(list_resp.text)
                if matches:
                    best_key, _ = max(matches, key=lambda pair: int(pair[1]))
                    resp = _http_get_with_retries(client, f"{S3_BASE_URL}/{best_key}")
        if resp.status_code == 404:
            return pmcid, {
                "in_pmc_oa_s3": False,
                "is_pmc_openaccess": False,
                "license_code": None,
                "is_retracted": False,
                "version": None,
                "pmid": None,
                "doi": None,
                "error": None,
            }
        resp.raise_for_status()
        payload = resp.json()
        return pmcid, {
            "in_pmc_oa_s3": True,
            "is_pmc_openaccess": bool(payload.get("is_pmc_openaccess", False)),
            "license_code": payload.get("license_code"),
            "is_retracted": bool(payload.get("is_retracted", False)),
            "version": payload.get("version"),
            "pmid": payload.get("pmid"),
            "doi": payload.get("doi"),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return pmcid, {
            "in_pmc_oa_s3": False,
            "is_pmc_openaccess": False,
            "license_code": None,
            "is_retracted": False,
            "version": None,
            "pmid": None,
            "doi": None,
            "error": str(exc),
        }


def _fetch_all_s3_metadata(pmcids: list[str]) -> tuple[dict[str, dict[str, Any]], int]:
    results: dict[str, dict[str, Any]] = {}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    with httpx.Client(follow_redirects=True, timeout=20.0, limits=limits) as client:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_fetch_s3_one, pid, client) for pid in pmcids]
            for fut in as_completed(futs):
                pid, rec = fut.result()
                results[pid] = rec
    errors = sum(1 for r in results.values() if r.get("error"))
    return results, errors


def _query_esearch_filters(
    pmcids: list[str], chunk_size: int = 150, delay_s: float = 0.42
) -> dict[str, set[str]]:
    hits: dict[str, set[str]] = {key: set() for key, _ in ESEARCH_FILTERS}
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        for i in range(0, len(pmcids), chunk_size):
            batch = pmcids[i : i + chunk_size]
            uid_clause = " OR ".join(f"{pid}[uid]" for pid in batch)
            for key, filt in ESEARCH_FILTERS:
                term = f"({uid_clause}) AND {filt}"
                resp = _http_post_with_retries(
                    client,
                    ESEARCH_URL,
                    data={"db": "pmc", "term": term, "retmode": "json", "retmax": "500"},
                )
                payload = resp.json().get("esearchresult", {})
                for uid in payload.get("idlist", []):
                    hits[key].add(str(uid).removeprefix("PMC").strip())
                time.sleep(delay_s)
    return hits


def _fetch_efetch_licenses(
    pmcids: list[str], batch_size: int = 50, delay_s: float = 0.42
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if not pmcids:
        return out
    xlink_href = "{http://www.w3.org/1999/xlink}href"
    with httpx.Client(follow_redirects=True, timeout=35.0) as client:
        for i in range(0, len(pmcids), batch_size):
            batch = [f"PMC{pid}" for pid in pmcids[i : i + batch_size]]
            resp = _http_post_with_retries(
                client,
                EFETCH_URL,
                data={"db": "pmc", "id": ",".join(batch), "retmode": "xml"},
            )
            root = ET.fromstring(resp.text)
            for art in root.findall(".//article"):
                pmcid_raw = next(
                    (
                        str(x.text).strip()
                        for x in art.findall(".//article-id")
                        if x.attrib.get("pub-id-type") in ("pmc", "pmcid") and x.text
                    ),
                    None,
                )
                if not pmcid_raw:
                    continue
                pmcid = pmcid_raw.removeprefix("PMC").strip()
                lic_entries: list[dict[str, Any]] = []
                for lic in art.findall(".//license"):
                    lic_entries.append(
                        {
                            "license_type": lic.attrib.get("license-type"),
                            "href": lic.attrib.get(xlink_href),
                            "text": re.sub(r"\s+", " ", "".join(lic.itertext())).strip()[:240],
                        }
                    )
                out[pmcid] = lic_entries
            time.sleep(delay_s)
    return out


def _normalize_license_code(raw: str | None) -> str:
    if raw is None:
        return "NO_CC_CODE"
    norm = re.sub(r"[\s_]+", " ", str(raw).strip().upper()).replace("BY - ", "BY-")
    norm = re.sub(r"BY\s*-\s*", "BY-", norm)
    if not norm or norm in ("NONE", "NULL", "NO-CC CODE", "NO CC CODE"):
        return "NO_CC_CODE"
    if re.fullmatch(r"CC\s*0(?:\s+\d+\.\d+)?", norm):
        return "CC0"
    if re.fullmatch(r"CC\s+BY(?:\s+\d+\.\d+)?", norm):
        return "CC BY"
    if norm in ("PD", "PUBLIC DOMAIN", "CC PUBLICDOMAIN", "CC0 / PUBLIC DOMAIN"):
        return "PD"
    for suffix in ("BY-NC-SA", "BY-NC-ND", "BY-NC", "BY-SA", "BY-ND"):
        if suffix in norm:
            return f"CC {suffix}"
    return f"OTHER:{norm}"


def _parse_efetch_tier_a(lic_entries: list[dict[str, Any]]) -> str | None:
    if not lic_entries:
        return None
    for entry in lic_entries:
        href = str(entry.get("href") or "").lower()
        text = str(entry.get("text") or "").lower()
        ltype = str(entry.get("license_type") or "").lower()
        combined = f"{href} {ltype} {text}"
        if any(tag in combined for tag in ("by-nc", "by-sa", "by-nd", "noncommercial", "non-commercial", "no derivatives", "sharealike")):
            return None
        if "creativecommons.org/publicdomain/zero" in href or "cc0" in combined:
            return "CC0"
        if "publicdomain/mark" in href or "public domain" in combined:
            return "PD"
        if re.search(r"creativecommons\.org/licenses/by/\d+\.\d+", href):
            return "CC BY"
    return None


def _classify_pmcids(
    pmcids: list[str],
    s3_meta: dict[str, dict[str, Any]],
    esearch_hits: dict[str, set[str]],
    efetch_map: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    classified: dict[str, dict[str, Any]] = {}
    for pid in pmcids:
        s3 = s3_meta.get(pid, {})
        in_s3 = bool(s3.get("in_pmc_oa_s3"))
        is_s3_oa = bool(s3.get("is_pmc_openaccess"))
        in_esearch_oa = pid in esearch_hits["open_access"]
        raw_code = s3.get("license_code")
        norm_code = _normalize_license_code(raw_code) if in_s3 else "NOT_IN_PMC_OA"

        es_flags = [key for key, id_set in esearch_hits.items() if pid in id_set]
        restricted_es = [k for k in RESTRICTED_ESEARCH_KEYS if k in es_flags]
        es_tier_a = [k for k in ("cc0", "cc_by") if k in es_flags]
        efetch_entries = efetch_map.get(pid)

        retain = False
        normalized_bucket = norm_code
        discrepancy_reason: str | None = None

        if not in_s3 or not is_s3_oa:
            normalized_bucket = "NOT_IN_PMC_OA"
            if in_esearch_oa or es_tier_a:
                discrepancy_reason = "esearch_oa_or_cc_without_s3_oa"
        elif restricted_es or norm_code in {"CC BY-NC", "CC BY-NC-SA", "CC BY-NC-ND", "CC BY-SA", "CC BY-ND"}:
            # Restricted license overrides permissive checks cleanly
            if norm_code not in {"CC BY-NC", "CC BY-NC-SA", "CC BY-NC-ND", "CC BY-SA", "CC BY-ND"}:
                discrepancy_reason = f"s3={norm_code}_vs_esearch={restricted_es}"
                normalized_bucket = f"CONFLICT_RESTRICTED({norm_code})"
        elif norm_code == "NO_CC_CODE":
            normalized_bucket = "CUSTOM_OR_NO_CC"
            if es_tier_a:
                discrepancy_reason = f"s3=NO_CC_CODE_vs_esearch={es_tier_a}"
        elif norm_code in ("CC0", "CC BY"):
            expected_es = "cc0" if norm_code == "CC0" else "cc_by"
            if in_esearch_oa and expected_es in es_flags:
                retain = True
            else:
                ef_parsed = _parse_efetch_tier_a(efetch_entries or [])
                if in_esearch_oa and ef_parsed == norm_code:
                    retain = True
                else:
                    discrepancy_reason = (
                        f"s3={norm_code}_unconfirmed_by_esearch_or_efetch(in_oa={in_esearch_oa},es={es_flags})"
                    )
                    normalized_bucket = f"UNCONFIRMED({norm_code})"
        elif norm_code == "PD":
            ef_parsed = _parse_efetch_tier_a(efetch_entries or [])
            if in_esearch_oa and ef_parsed in ("PD", "CC0"):
                retain = True
            else:
                discrepancy_reason = f"s3=PD_unconfirmed_by_efetch(in_oa={in_esearch_oa},ef={ef_parsed})"
                normalized_bucket = "UNCONFIRMED(PD)"
        else:
            normalized_bucket = f"CUSTOM_OR_OTHER({norm_code})"
            if es_tier_a:
                discrepancy_reason = f"s3={norm_code}_vs_esearch={es_tier_a}"

        classified[pid] = {
            "pmcid": pid,
            "retain_tier_a": retain,
            "tier": "TIER_A_PERMISSIVE" if retain else "EXCLUDED",
            "normalized_license": normalized_bucket,
            "s3_in_pmc_oa": in_s3,
            "s3_is_pmc_openaccess": is_s3_oa,
            "s3_raw_license_code": raw_code,
            "s3_is_retracted": bool(s3.get("is_retracted", False)),
            "s3_version": s3.get("version"),
            "pmid": s3.get("pmid"),
            "doi": s3.get("doi"),
            "esearch_flags": es_flags,
            "efetch_checked": efetch_entries is not None,
            "efetch_licenses": efetch_entries,
            "discrepancy": discrepancy_reason,
        }
    return classified


def _build_audit_lookup(pmcids: list[str], refresh_cache: bool) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if CACHE_PATH.exists() and not refresh_cache:
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        cached_records = cached.get("records", {})
        if all(pid in cached_records for pid in pmcids):
            records = {pid: cached_records[pid] for pid in pmcids}
            return records, cached.get("meta", {"loaded_from_cache": True})

    print(f"Fetching NCBI PMC OA S3 metadata for {len(pmcids)} unique PMCIDs...")
    s3_meta, s3_errors = _fetch_all_s3_metadata(pmcids)
    err_rate = s3_errors / max(len(pmcids), 1)
    if err_rate > 0.05:
        raise RuntimeError(f"S3 metadata lookup error rate too high: {s3_errors}/{len(pmcids)} ({err_rate:.2%})")

    print("Querying NCBI E-utilities esearch.fcgi across 8 PMC license filters...")
    esearch_hits = _query_esearch_filters(pmcids)

    # Identify discrepancies or PD codes to inspect with efetch XML
    need_efetch: list[str] = []
    for pid in pmcids:
        s3 = s3_meta.get(pid, {})
        in_s3 = bool(s3.get("in_pmc_oa_s3")) and bool(s3.get("is_pmc_openaccess"))
        norm_code = _normalize_license_code(s3.get("license_code")) if in_s3 else "NOT_IN_PMC_OA"
        in_es_oa = pid in esearch_hits["open_access"]
        es_tier_a = {k for k in ("cc0", "cc_by") if pid in esearch_hits[k]}
        es_restr = {k for k in RESTRICTED_ESEARCH_KEYS if pid in esearch_hits[k]}
        if norm_code == "PD":
            need_efetch.append(pid)
        elif norm_code == "CC0" and (not in_es_oa or "cc0" not in es_tier_a or es_restr):
            need_efetch.append(pid)
        elif norm_code == "CC BY" and (not in_es_oa or "cc_by" not in es_tier_a or es_restr):
            need_efetch.append(pid)
        elif norm_code not in ("CC0", "CC BY", "PD") and es_tier_a:
            need_efetch.append(pid)

    print(f"Running efetch.fcgi XML verification on {len(need_efetch)} borderline/discrepancy PMCIDs...")
    efetch_map = _fetch_efetch_licenses(need_efetch)
    records = _classify_pmcids(pmcids, s3_meta, esearch_hits, efetch_map)

    meta = {
        "loaded_from_cache": False,
        "total_pmcids": len(pmcids),
        "s3_lookup_errors": s3_errors,
        "efetch_reconciled_count": len(need_efetch),
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps({"meta": meta, "records": records}, indent=2), encoding="utf-8")
    return records, meta


def _summarize_filtered_split(
    rows: list[dict[str, Any]],
    *,
    ei_pmcids_before: int,
    dropped_primary: int,
    dropped_donor: int,
) -> dict[str, Any]:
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
        "by_label": dict(Counter(str(r["label"]) for r in rows)),
        "by_dataset": dict(Counter(str(r["dataset_name"]) for r in rows)),
        "by_corpus": by_corpus,
        "ei_unique_pmcids_before": ei_pmcids_before,
        "ei_unique_pmcids_retained": len(ei_pmcids_retained),
        "ei_rows_dropped_primary_license": dropped_primary,
        "ei_rows_dropped_donor_license": dropped_donor,
        "ei_direction_counts": dir_counts,
        "ei_max_direction_share_delta_pp": round(max_dir_share_delta_pp, 4),
    }


def _export_tier_a_splits(
    splits_data: dict[str, list[dict[str, Any]]],
    classified: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, str]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    retained_pmcids = {pid for pid, rec in classified.items() if rec["retain_tier_a"]}

    filtered_splits: dict[str, list[dict[str, Any]]] = {}
    split_summaries: dict[str, Any] = {}
    split_sha256: dict[str, str] = {}
    all_kept_rows: list[dict[str, Any]] = []
    total_dropped_primary = 0
    total_dropped_donor = 0

    for sname in SPLIT_NAMES:
        in_rows = splits_data[sname]
        before_pmcids = {
            str((r.get("metadata") or {}).get("pmcid", "")).strip()
            for r in in_rows
            if (r.get("metadata") or {}).get("corpus") == "evidence_inference"
        }
        kept_rows: list[dict[str, Any]] = []
        dropped_primary = 0
        dropped_donor = 0

        for row in in_rows:
            meta = dict(row.get("metadata") or {})
            corpus = meta.get("corpus")
            if corpus == "evidence_inference":
                pmcid = str(meta.get("pmcid", "")).strip()
                if pmcid not in retained_pmcids:
                    dropped_primary += 1
                    continue
                donor = str(meta.get("donor_entity_id", "")).strip()
                if donor:
                    donor_pmcid = donor.removeprefix("ei:PMC").strip()
                    if donor_pmcid not in retained_pmcids:
                        dropped_donor += 1
                        continue
                    meta["donor_pmc_license"] = classified[donor_pmcid]["normalized_license"]
                meta["pmc_license"] = classified[pmcid]["normalized_license"]
                meta["pmc_license_tier"] = "TIER_A_PERMISSIVE"
                new_row = {**row, "metadata": meta}
                kept_rows.append(new_row)
            else:
                kept_rows.append(row)

        out_path = OUT_DIR / f"{sname}.jsonl"
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in kept_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        split_sha256[f"{sname}.jsonl"] = _sha256_file(out_path)
        filtered_splits[sname] = kept_rows
        split_summaries[sname] = _summarize_filtered_split(
            kept_rows,
            ei_pmcids_before=len(before_pmcids),
            dropped_primary=dropped_primary,
            dropped_donor=dropped_donor,
        )
        total_dropped_primary += dropped_primary
        total_dropped_donor += dropped_donor
        all_kept_rows.extend(kept_rows)

    license_bucket_counts = Counter(rec["normalized_license"] for rec in classified.values())
    discrepancies = [
        {
            "pmcid": rec["pmcid"],
            "normalized_license": rec["normalized_license"],
            "s3_raw_license_code": rec["s3_raw_license_code"],
            "esearch_flags": rec["esearch_flags"],
            "discrepancy": rec["discrepancy"],
            "retain_tier_a": rec["retain_tier_a"],
        }
        for rec in classified.values()
        if rec["discrepancy"] is not None
    ]
    retracted = [rec["pmcid"] for rec in classified.values() if rec["s3_is_retracted"]]

    pmc_breakdown = {
        "total_unique_ei_pmcids": len(classified),
        "retained_tier_a_pmcids": len(retained_pmcids),
        "excluded_pmcids": len(classified) - len(retained_pmcids),
        "retained_pct": round(100.0 * len(retained_pmcids) / max(len(classified), 1), 2),
        "by_license_bucket": dict(sorted(license_bucket_counts.items())),
        "retracted_pmcids_count": len(retracted),
        "retracted_pmcids": retracted,
        "discrepancies_count": len(discrepancies),
        "discrepancies": discrepancies,
    }

    totals = _summarize_filtered_split(
        all_kept_rows,
        ei_pmcids_before=len(classified),
        dropped_primary=total_dropped_primary,
        dropped_donor=total_dropped_donor,
    )

    manifest = {
        "version": "0.2.0-g2-tier-a",
        "source_dir": str(SOURCE_DIR.as_posix()),
        "tier_a_license_policy": (
            "PMC Open Access Subset: CC0, CC BY, or PD only; all CC BY-NC*, CC BY-SA*, "
            "CC BY-ND*, custom/no-CC, and non-OA articles excluded (including UNKNOWN rows with excluded donors)"
        ),
        "corpora": {
            "evidence-inference": {
                "source": "jayded/evidence-inference",
                "annotations_license": "MIT",
                "abstracts_license": "PMC Open Access Subset (CC0 / CC BY / PD only)",
            },
            "ragtruth": {
                "source": "wandb/RAGTruth-processed",
                "license": "MIT",
            },
        },
        "pmc_license_breakdown": pmc_breakdown,
        "splits": split_summaries,
        "totals": totals,
        "split_sha256": split_sha256,
    }
    manifest_path = OUT_DIR / "ingestion_manifest_g2_tier_a.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    all_hashes = {**split_sha256, "ingestion_manifest_g2_tier_a.json": _sha256_file(manifest_path)}
    return manifest, filtered_splits, all_hashes


def _run_filtered_val_eval(val_rows_raw: list[dict[str, Any]]) -> dict[str, Any]:
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_rows: list[dict[str, Any]] = []
    for obj in val_rows_raw:
        m = _G2_TEXT_RE.search(str(obj["text"]))
        if not m:
            raise ValueError(f"Unexpected g2 row: {obj.get('record_id')}")
        meta = obj.get("metadata") or {}
        lbl = str(obj["label"])
        val_rows.append(
            {
                "record_id": str(obj["record_id"]),
                "corpus": str(meta.get("corpus", "unknown")),
                "prompt_id": str(meta.get("prompt_id", "")),
                "direction": str(meta.get("direction", "")),
                "knowledge": m.group(1).strip(),
                "candidate": m.group(2).strip(),
                "label_str": lbl,
                "label": LABEL_MAP[lbl],
            }
        )

    span_map = json.loads(SPAN_SIDECAR.read_text(encoding="utf-8")) if SPAN_SIDECAR.exists() else {}
    ap_data = json.loads(ANTI_PRIOR_JSON.read_text(encoding="utf-8"))
    anti_prior_ids = {str(x) for x in ap_data["selected_record_ids"]}

    tokenizer = AutoTokenizer.from_pretrained(MODERNBERT_WANLI_STAGE1)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODERNBERT_WANLI_STAGE1,
        num_labels=3,
        attn_implementation="sdpa",
        dtype=dtype,
    )
    model = PeftModel.from_pretrained(base_model, str(MODERNBERT_WANLI_ADAPTER)).to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    premises = [r["knowledge"] for r in val_rows]
    hyps = [r["candidate"] for r in val_rows]
    labels = np.array([r["label"] for r in val_rows], dtype=int)
    val_logits = _predict_medjudge_logits(model, tokenizer, premises, hyps, device, max_length=1024)

    ei_mask = np.array([r["corpus"] == "evidence_inference" for r in val_rows], dtype=bool)
    ei_stats = _score_subset(val_logits[ei_mask], labels[ei_mask])

    ap_mask = np.array([r["record_id"] in anti_prior_ids for r in val_rows], dtype=bool)
    ap_stats = _score_subset(val_logits[ap_mask], labels[ap_mask])

    rt_mask = np.array([r["corpus"] == "ragtruth" for r in val_rows], dtype=bool)
    rt_1024_mask = np.array(
        [
            r["corpus"] == "ragtruth"
            and bool(span_map.get(r["record_id"], {}).get("span_survives_1024", True))
            for r in val_rows
        ],
        dtype=bool,
    )
    rt_stats = {
        "all": _score_subset(val_logits[rt_mask], labels[rt_mask]),
        "span_survives_1024": _score_subset(val_logits[rt_1024_mask], labels[rt_1024_mask]),
    }

    shuf_premises = _shuffle_within_corpus(val_rows, seed=SEED)
    shuf_logits = _predict_medjudge_logits(model, tokenizer, shuf_premises, hyps, device, max_length=1024)
    shuf_ei = _score_subset(shuf_logits[ei_mask], labels[ei_mask])
    ei_shuffle = {
        "unshuffled": ei_stats,
        "shuffled": shuf_ei,
        "auroc_drop": round(
            float(ei_stats["pass_fail_auroc"] or 0.0) - float(shuf_ei["pass_fail_auroc"] or 0.0),
            4,
        ),
        "macro_f1_drop_pp": round(
            float(ei_stats["pass_fail_macro_f1"] or 0.0) * 100
            - float(shuf_ei["pass_fail_macro_f1"] or 0.0) * 100,
            2,
        ),
        "unknown_f1_drop_pp": round(
            ei_stats["unknown_f1"] * 100 - shuf_ei["unknown_f1"] * 100,
            2,
        ),
    }

    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "checkpoint": f"{MODERNBERT_WANLI_STAGE1} + {MODERNBERT_WANLI_ADAPTER.as_posix()}",
        "eval_split": str((OUT_DIR / "d_val_g2.jsonl").as_posix()),
        "eval_peak_alloc_gb": peak_alloc,
        "evidence_inference": ei_stats,
        "ei_anti_prior": ap_stats,
        "evidence_shuffle_ablation_ei": ei_shuffle,
        "ragtruth": rt_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    cli_args = parser.parse_args()

    splits_data = {sname: _iter_jsonl(SOURCE_DIR / f"{sname}.jsonl") for sname in SPLIT_NAMES}
    pmcids = _collect_ei_pmcids(splits_data)
    classified, lookup_meta = _build_audit_lookup(pmcids, refresh_cache=cli_args.refresh_cache)

    manifest, filtered_splits, sha256_hashes = _export_tier_a_splits(splits_data, classified)

    val_eval: dict[str, Any] = {"skipped": True}
    if not cli_args.skip_eval:
        val_eval = _run_filtered_val_eval(filtered_splits["d_val_g2"])

    report = {
        "lookup_meta": lookup_meta,
        "pmc_license_breakdown": manifest["pmc_license_breakdown"],
        "splits": manifest["splits"],
        "totals": manifest["totals"],
        "sha256": sha256_hashes,
        "filtered_val_sanity_eval": val_eval,
    }
    AUDIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
