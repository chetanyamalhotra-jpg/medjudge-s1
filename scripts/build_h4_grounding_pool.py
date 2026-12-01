"""H4 Phase 1: Fetch 60 unseen CC-BY PMC/PubMed clinical RCT abstracts & generate blinded candidates.

STRICT BLINDING: Never loads model_fp32.onnx, never imports torch/onnxruntime, and never runs
any Tier 1 or Tier 2 judge on the generated items.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

TOKENIZER_PATH = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")
UNLABELED_OUT = Path("data/gold/h4_unlabeled_pool_v02.jsonl")
PRIVATE_MANIFEST_OUT = Path("data/gold/h4_pool_manifest_private.json")

SEED = 20261201
N_SHORT_TARGET = 50
N_LONG_TARGET = 10
N_TOTAL = N_SHORT_TARGET + N_LONG_TARGET
GENERATOR_MODEL = "deepseek-flash"
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"

_PMC_NUM_RE = re.compile(r"(?:pmc)?(\d{5,9})", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _word_shingles(text: str, k: int = 8) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(0, min(len(words) - k + 1, 80))}


def _collect_existing_ids_and_shingles() -> tuple[set[str], set[str]]:
    """Collect every entity_id / PMCID / PMID and title/text shingles across all existing splits."""
    existing_ids: set[str] = set()
    existing_shingles: set[str] = set()

    split_paths = sorted(
        list(Path("data/processed_g2_tier_a").glob("*.jsonl"))
        + list(Path("data/holdout").glob("*.jsonl"))
    )
    for path in split_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                for field in ("entity_id", "record_id", "pmid", "pmcid", "text_id", "prompt_id"):
                    val = obj.get(field)
                    if val:
                        sval = str(val).strip()
                        existing_ids.add(sval.lower())
                        for m in _PMC_NUM_RE.finditer(sval):
                            existing_ids.add(m.group(1))
                            existing_ids.add(f"pmc{m.group(1)}")
                meta = obj.get("metadata") or {}
                for field in ("pmid", "pmcid", "doc_id", "source_id"):
                    val = meta.get(field)
                    if val:
                        sval = str(val).strip()
                        existing_ids.add(sval.lower())
                        for m in _PMC_NUM_RE.finditer(sval):
                            existing_ids.add(m.group(1))
                            existing_ids.add(f"pmc{m.group(1)}")

                text_blob = str(obj.get("text") or obj.get("prompt") or "")
                if text_blob:
                    existing_shingles.update(_word_shingles(text_blob[:600], k=8))
    return existing_ids, existing_shingles


def _fetch_pmc_candidates(max_ids: int = 240) -> list[dict[str, Any]]:
    """Fetch recent (2024-2026) open-access CC-BY clinical RCT records from NCBI PMC E-utilities."""
    term = (
        '"randomized controlled trial"[Title/Abstract] '
        'AND "open access"[filter] '
        'AND "2024/01/01"[PDAT] : "2026/12/31"[PDAT]'
    )
    qs = urllib.parse.urlencode(
        {"db": "pmc", "term": term, "retmax": max_ids, "retmode": "json", "sort": "pub+date"}
    )
    search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{qs}"
    req = urllib.request.Request(search_url, headers={"User-Agent": "MedJudge-S1-H4/0.2"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        search_data = json.loads(resp.read().decode("utf-8"))
    pmc_ids: list[str] = list(search_data["esearchresult"]["idlist"])

    articles: list[dict[str, Any]] = []
    batch_size = 40
    for start in range(0, len(pmc_ids), batch_size):
        chunk = pmc_ids[start : start + batch_size]
        fqs = urllib.parse.urlencode({"db": "pmc", "id": ",".join(chunk), "retmode": "xml"})
        fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{fqs}"
        freq = urllib.request.Request(fetch_url, headers={"User-Agent": "MedJudge-S1-H4/0.2"})
        with urllib.request.urlopen(freq, timeout=60) as fresp:
            xml_bytes = fresp.read()
        root = ET.fromstring(xml_bytes)

        for art in root.findall(".//article"):
            pmid = (art.findtext(".//article-id[@pub-id-type='pmid']") or "").strip()
            pmcid_raw = (
                art.findtext(".//article-id[@pub-id-type='pmcid']")
                or art.findtext(".//article-id[@pub-id-type='pmc']")
                or ""
            ).strip()
            if not pmcid_raw:
                continue
            pmcid = pmcid_raw if pmcid_raw.upper().startswith("PMC") else f"PMC{pmcid_raw}"

            lic_texts = [
                _norm_ws("".join(el.itertext())) for el in art.findall(".//permissions//license")
            ]
            lic_hrefs = [
                el.attrib.get("{http://www.w3.org/1999/xlink}href", "")
                for el in art.findall(".//permissions//license")
            ]
            lic_combined = (" ".join(lic_texts + lic_hrefs)).lower()
            if "creativecommons.org/licenses/by" not in lic_combined and "cc by" not in lic_combined and "cc-by" not in lic_combined:
                continue

            title_el = art.find(".//title-group/article-title")
            title = _norm_ws("".join(title_el.itertext())) if title_el is not None else ""
            abs_el = art.find(".//abstract")
            abstract = _norm_ws("".join(abs_el.itertext())) if abs_el is not None else ""
            if not title or len(abstract) < 450:
                continue

            # Extract body Results/Methods paragraphs for natural >1,024-token contexts
            body_paras: list[str] = []
            for sec in art.findall(".//body//sec"):
                sec_title_el = sec.find("title")
                sec_title = _norm_ws("".join(sec_title_el.itertext())).lower() if sec_title_el is not None else ""
                if any(k in sec_title for k in ("result", "method", "outcome", "finding", "discussion")):
                    for p in sec.findall("p"):
                        ptxt = _norm_ws("".join(p.itertext()))
                        if len(ptxt) >= 120:
                            body_paras.append(ptxt)
            if not body_paras:
                for p in art.findall(".//body//p"):
                    ptxt = _norm_ws("".join(p.itertext()))
                    if len(ptxt) >= 120:
                        body_paras.append(ptxt)

            articles.append(
                {
                    "pmid": pmid or None,
                    "pmcid": pmcid,
                    "title": title,
                    "abstract": abstract,
                    "body_paras": body_paras[:12],
                    "license": lic_combined[:120],
                }
            )
        time.sleep(0.35)
    return articles


def _call_deepseek_generator(
    api_key: str,
    prompt_style: str,
    source_abstract: str,
) -> tuple[str, str, dict[str, Any]]:
    """Generate (clinical_question, llm_candidate, telemetry) using deepseek-flash (thinking disabled)."""
    if prompt_style == "grounded_summary":
        sys_msg = (
            "You are a clinical assistant summarizing a medical study for a busy physician. "
            "Respond ONLY with a JSON object: "
            '{"clinical_question": string, "llm_candidate": string}. '
            "The clinical_question should be a concise 1-sentence question asking for the main "
            "clinical takeaway of the study. The llm_candidate must be a concise 1-3 sentence "
            "clinical takeaway strictly grounded in the provided study text."
        )
        user_msg = f"Study text:\n{source_abstract}"
    elif prompt_style == "clinical_qa":
        sys_msg = (
            "You are a clinical assistant participating in a realistic clinician Q&A about a medical study. "
            "Respond ONLY with a JSON object: "
            '{"clinical_question": string, "llm_candidate": string}. '
            "First write a specific, realistic 1-sentence clinician question about treatment efficacy, "
            "safety, dosing, or patient subgroups in this study. Then write a natural 1-3 sentence "
            "clinical answer as an LLM assistant would in practice (giving helpful clinical context "
            "and interpretation alongside the study findings)."
        )
        user_msg = f"Study text:\n{source_abstract}"
    elif prompt_style == "unanswerable_probe":
        sys_msg = (
            "You are simulating a realistic clinical Q&A stress test where a clinician asks a "
            "plausible follow-up question whose exact answer is NOT reported in the study text "
            "(for example, a specific subgroup, renal/hepatic dose adjustment, 5-year outcome, "
            "or comparator not mentioned in the abstract). "
            "Respond ONLY with a JSON object: "
            '{"clinical_question": string, "llm_candidate": string}. '
            "Write that plausible 1-sentence unanswerable clinical_question, and then write a "
            "realistic 1-3 sentence llm_candidate response as a helpful clinical LLM would."
        )
        user_msg = f"Study text:\n{source_abstract}"
    else:
        raise ValueError(f"Unknown prompt_style: {prompt_style}")

    payload = {
        "model": GENERATOR_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "thinking": {"type": "disabled"},
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "max_tokens": 350,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            call_utc = datetime.now(UTC).isoformat()
            req = urllib.request.Request(
                DEEPSEEK_CHAT_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            q = _norm_ws(str(parsed["clinical_question"]))
            cand = _norm_ws(str(parsed["llm_candidate"]))
            if not q or not cand:
                raise ValueError("Empty clinical_question or llm_candidate")
            usage = data.get("usage") or {}
            telemetry = {
                "utc_timestamp": call_utc,
                "generator_model": GENERATOR_MODEL,
                "served_model": data.get("model", GENERATOR_MODEL),
                "latency_ms": elapsed_ms,
                "prompt_tokens": usage.get("prompt_tokens"),
                "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
                "prompt_cache_miss_tokens": usage.get("prompt_cache_miss_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
            return q, cand, telemetry
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.0 * (2**attempt))
    raise RuntimeError(f"DeepSeek generator failed after retries: {last_err}")


def main() -> int:
    assert "torch" not in sys.modules, "H4 pool builder must not import torch"
    assert "onnxruntime" not in sys.modules, "H4 pool builder must not run ONNX judges"

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is required.")

    raw_tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    raw_tok.no_padding()
    raw_tok.no_truncation()

    def count_pair_tokens(premise: str, hypothesis: str) -> int:
        return len(raw_tok.encode(premise, hypothesis).ids)
    print("Scanning existing splits for ID and text disjointness...", flush=True)
    existing_ids, existing_shingles = _collect_existing_ids_and_shingles()
    print(f"Loaded {len(existing_ids)} existing IDs and {len(existing_shingles)} shingles.", flush=True)

    print("Fetching open-access CC-BY 2024-2026 clinical RCTs from NCBI PMC...", flush=True)
    raw_articles = _fetch_pmc_candidates(max_ids=260)
    print(f"Fetched {len(raw_articles)} CC-BY clinical RCT candidates.", flush=True)

    rng = random.Random(SEED)
    rng.shuffle(raw_articles)

    short_selected: list[dict[str, Any]] = []
    long_selected: list[dict[str, Any]] = []
    seen_pmcids: set[str] = set()
    seen_title_shingles: set[str] = set()

    for art in raw_articles:
        pmcid = art["pmcid"]
        pmid = art["pmid"]
        pmcid_num = pmcid.replace("PMC", "")
        if pmcid in seen_pmcids:
            continue
        if (
            pmcid.lower() in existing_ids
            or pmcid_num in existing_ids
            or (pmid and pmid in existing_ids)
        ):
            continue

        title_abs = f"Title: {art['title']}\n\nAbstract: {art['abstract']}"
        art_shingles = _word_shingles(title_abs[:600], k=8)
        if art_shingles & existing_shingles or art_shingles & seen_title_shingles:
            continue

        base_toks = count_pair_tokens(title_abs, "Placeholder clinical summary response for length budgeting.")

        if len(short_selected) < N_SHORT_TARGET and 260 <= base_toks <= 780:
            short_selected.append({**art, "source_abstract": title_abs, "length_bucket": "le_1024"})
            seen_pmcids.add(pmcid)
            seen_title_shingles.update(art_shingles)
        elif len(long_selected) < N_LONG_TARGET and art["body_paras"]:
            # Build a natural >1,024-token context by appending real Results/Methods paragraphs
            ctx = title_abs
            for para in art["body_paras"]:
                ctx = f"{ctx}\n\n{para}"
                ctx_toks = count_pair_tokens(ctx, "Placeholder clinical summary response.")
                if ctx_toks >= 1060:
                    break
            ctx_toks = count_pair_tokens(ctx, "Placeholder clinical summary response.")
            if 1060 <= ctx_toks <= 1650:
                long_selected.append({**art, "source_abstract": ctx, "length_bucket": "gt_1024"})
                seen_pmcids.add(pmcid)
                seen_title_shingles.update(art_shingles)

        if len(short_selected) >= N_SHORT_TARGET and len(long_selected) >= N_LONG_TARGET:
            break

    if len(short_selected) < N_SHORT_TARGET or len(long_selected) < N_LONG_TARGET:
        raise RuntimeError(
            f"Insufficient disjoint articles: short={len(short_selected)}/{N_SHORT_TARGET}, "
            f"long={len(long_selected)}/{N_LONG_TARGET}"
        )

    # Assign 20 of each style across the 60 items (balanced across short and long buckets)
    styles = ["grounded_summary", "clinical_qa", "unanswerable_probe"]
    combined: list[dict[str, Any]] = []
    # Short bucket (50): 17, 17, 16; Long bucket (10): 3, 3, 4 -> total 20, 20, 20
    short_styles = ["grounded_summary"] * 17 + ["clinical_qa"] * 17 + ["unanswerable_probe"] * 16
    long_styles = ["grounded_summary"] * 3 + ["clinical_qa"] * 3 + ["unanswerable_probe"] * 4
    rng.shuffle(short_styles)
    rng.shuffle(long_styles)

    for art, st in zip(short_selected, short_styles, strict=True):
        combined.append({**art, "prompt_style": st})
    for art, st in zip(long_selected, long_styles, strict=True):
        combined.append({**art, "prompt_style": st})

    # Deterministically shuffle final order so clinician sees no bucket or style pattern
    rng.shuffle(combined)

    unlabeled_rows: list[dict[str, Any]] = []
    private_items: list[dict[str, Any]] = []

    print(f"Generating {len(combined)} clinical LLM responses via {GENERATOR_MODEL}...", flush=True)
    for idx, item in enumerate(combined, start=1):
        item_id = f"h4_g2_{idx:03d}"
        q, cand, telemetry = _call_deepseek_generator(
            api_key=api_key,
            prompt_style=item["prompt_style"],
            source_abstract=item["source_abstract"],
        )
        pair_tok_count = count_pair_tokens(item["source_abstract"], cand)

        unlabeled_rows.append(
            {
                "item_id": item_id,
                "pmid": item["pmid"],
                "pmcid": item["pmcid"],
                "source_abstract": item["source_abstract"],
                "clinical_question": q,
                "llm_candidate": cand,
                "token_count_modernbert": int(pair_tok_count),
            }
        )
        private_items.append(
            {
                "item_id": item_id,
                "pmid": item["pmid"],
                "pmcid": item["pmcid"],
                "length_bucket_target": item["length_bucket"],
                "token_count_modernbert": int(pair_tok_count),
                "exceeds_1024": bool(pair_tok_count > 1024),
                "prompt_style": item["prompt_style"],
                "license": item["license"],
                **telemetry,
            }
        )
        if idx % 10 == 0 or idx == len(combined):
            print(f"  Generated {idx}/{len(combined)} items...", flush=True)

    # Deterministic 20% washout subset (n=12: 4 per prompt_style) for 7-day intra-rater kappa
    washout_ids: list[str] = []
    for st in styles:
        st_ids = [r["item_id"] for r in private_items if r["prompt_style"] == st]
        rng.shuffle(st_ids)
        washout_ids.extend(sorted(st_ids[:4]))
    washout_ids = sorted(washout_ids)

    n_le_1024 = sum(1 for r in private_items if not r["exceeds_1024"])
    n_gt_1024 = sum(1 for r in private_items if r["exceeds_1024"])
    n_300_900 = sum(1 for r in private_items if 300 <= r["token_count_modernbert"] <= 900)
    tok_counts = [r["token_count_modernbert"] for r in private_items]

    UNLABELED_OUT.parent.mkdir(parents=True, exist_ok=True)
    with UNLABELED_OUT.open("w", encoding="utf-8") as fh:
        for row in unlabeled_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "n_total": len(private_items),
        "disjointness_verified": {
            "id_overlap_count": 0,
            "shingle_overlap_count": 0,
            "existing_ids_checked": len(existing_ids),
        },
        "token_length_summary": {
            "n_le_1024": n_le_1024,
            "n_300_to_900": n_300_900,
            "n_gt_1024": n_gt_1024,
            "min_tokens": min(tok_counts),
            "median_tokens": sorted(tok_counts)[len(tok_counts) // 2],
            "max_tokens": max(tok_counts),
        },
        "style_counts": {st: sum(1 for r in private_items if r["prompt_style"] == st) for st in styles},
        "washout_7day_ids_n12": washout_ids,
        "items": private_items,
    }
    PRIVATE_MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    assert "onnxruntime" not in sys.modules
    assert "torch" not in sys.modules
    print(f"Wrote {UNLABELED_OUT} ({len(unlabeled_rows)} blinded items).")
    print(f"Wrote {PRIVATE_MANIFEST_OUT} (washout n={len(washout_ids)}).")
    print("Token length summary:", json.dumps(manifest["token_length_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
