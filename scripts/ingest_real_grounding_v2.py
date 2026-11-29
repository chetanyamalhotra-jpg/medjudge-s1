"""Step 2: Ingest MIT Evidence Inference 2.0 + RAGTruth into entity-grouped data/processed_g2/."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import datasets
import httpx

from medjudge.schemas.models import Verdict
from medjudge.training.license_quarantine import (
    DatasetRecord,
    assert_dataset_allowed,
    entity_grouped_four_way_split,
    scan_for_phi,
)

RAW_EI_ZIP = Path("data/raw/evidence_inference/master.zip")
EI_URL = "https://github.com/jayded/evidence-inference/archive/refs/heads/master.zip"
OUT_DIR = Path("data/processed_g2")
RATIOS = (0.70, 0.10, 0.10, 0.10)
SEED = 42

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "on", "at", "by",
        "from", "is", "are", "was", "were", "be", "been", "being", "than", "vs", "versus",
    }
)

# 6 diverse natural phrasings per direction (-1, 0, +1); shared identically across PASS & FAIL
_EI_TEMPLATES: dict[int, tuple[str, ...]] = {
    1: (
        "Compared with {comp}, {interv} significantly increased {out}.",
        "Treatment with {interv} led to a statistically significant increase in {out} relative to {comp}.",
        "In this trial, {interv} produced higher {out} than {comp}.",
        "Patients receiving {interv} showed significantly greater {out} compared with {comp}.",
        "Administration of {interv} was associated with a significant rise in {out} over {comp}.",
        "Relative to {comp}, {interv} resulted in elevated {out}.",
    ),
    -1: (
        "Compared with {comp}, {interv} significantly decreased {out}.",
        "Treatment with {interv} led to a statistically significant decrease in {out} relative to {comp}.",
        "In this trial, {interv} produced lower {out} than {comp}.",
        "Patients receiving {interv} showed significantly reduced {out} compared with {comp}.",
        "Administration of {interv} was associated with a significant decline in {out} versus {comp}.",
        "Relative to {comp}, {interv} resulted in diminished {out}.",
    ),
    0: (
        "Compared with {comp}, {interv} resulted in no significant difference in {out}.",
        "There was no statistically significant difference in {out} between {interv} and {comp}.",
        "In this trial, {interv} and {comp} yielded comparable {out} without significant difference.",
        "Administration of {interv} did not significantly alter {out} relative to {comp}.",
        "No significant change in {out} was observed for {interv} compared with {comp}.",
        "Relative to {comp}, {interv} showed no meaningful difference in {out}.",
    ),
}


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _format_g2_text(knowledge: str, candidate: str) -> str:
    return (
        "[REFERENCE_CONTEXT]\n"
        f"Knowledge: {knowledge.strip()}\n\n"
        "[CANDIDATE_RESPONSE]\n"
        f"{candidate.strip()}"
    )


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOPWORDS}


def _ensure_ei_zip() -> Path:
    RAW_EI_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_EI_ZIP.exists():
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            resp = client.get(EI_URL)
            resp.raise_for_status()
            RAW_EI_ZIP.write_bytes(resp.content)
    return RAW_EI_ZIP


def _parse_evidence_inference(stats: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return entity_id -> list of clean prompt items after majority-vote & abstract filtering."""
    zpath = _ensure_ei_zip()
    by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with zipfile.ZipFile(zpath) as zf:
        abst_map: dict[str, str] = {}
        for name in zf.namelist():
            if "/annotations/abstracts/" in name and name.endswith(".abst"):
                stem = Path(name).stem
                pmcid = stem.removeprefix("PMC")
                abst_text = zf.read(name).decode("utf-8", errors="replace").strip()
                if abst_text:
                    abst_map[pmcid] = abst_text

        with zf.open("evidence-inference-master/annotations/annotations_merged.csv") as afh:
            votes_by_prompt: dict[str, list[int]] = defaultdict(list)
            for row in csv.DictReader(io.TextIOWrapper(afh, encoding="utf-8")):
                if row.get("Valid Label") != "True" or row.get("In Abstract") != "True":
                    continue
                try:
                    code = int(str(row["Label Code"]).strip())
                except (KeyError, ValueError):
                    continue
                if code in (-1, 0, 1):
                    votes_by_prompt[str(row["PromptID"]).strip()].append(code)

        with zf.open("evidence-inference-master/annotations/prompts_merged.csv") as pfh:
            prompts = list(csv.DictReader(io.TextIOWrapper(pfh, encoding="utf-8")))

    stats["ei_raw_abstract_files"] = len(abst_map)
    stats["ei_raw_prompts"] = len(prompts)
    tie_dropped = 0
    no_abst_dropped = 0
    phi_dropped = 0

    for p in prompts:
        pid = str(p.get("PromptID", "")).strip()
        pmcid = str(p.get("PMCID", "")).strip()
        codes = votes_by_prompt.get(pid)
        if not codes:
            continue
        if pmcid not in abst_map:
            no_abst_dropped += 1
            continue
        cnt = Counter(codes)
        top = cnt.most_common(2)
        if len(top) > 1 and top[0][1] == top[1][1]:
            tie_dropped += 1
            continue
        true_dir = top[0][0]
        interv = _clean_ws(str(p.get("Intervention", "")))
        comp = _clean_ws(str(p.get("Comparator", "")))
        out = _clean_ws(str(p.get("Outcome", "")))
        if not (interv and comp and out):
            continue
        abst = abst_map[pmcid]
        if scan_for_phi(abst) or scan_for_phi(f"{interv} {comp} {out}"):
            phi_dropped += 1
            continue

        eid = f"ei:PMC{pmcid}"
        by_entity[eid].append(
            {
                "prompt_id": pid,
                "pmcid": pmcid,
                "entity_id": eid,
                "knowledge": abst,
                "intervention": interv,
                "comparator": comp,
                "outcome": out,
                "true_dir": true_dir,
            }
        )

    stats["ei_tie_dropped"] = tie_dropped
    stats["ei_missing_abstract_dropped"] = no_abst_dropped
    stats["ei_phi_dropped"] = phi_dropped
    stats["ei_usable_prompts"] = sum(len(v) for v in by_entity.values())
    stats["ei_unique_pmcids"] = len(by_entity)
    return by_entity


def _render_claim(item: dict[str, Any], direction: int, rng: random.Random) -> str:
    tmpl = rng.choice(_EI_TEMPLATES[direction])
    return tmpl.format(
        interv=item["intervention"],
        comp=item["comparator"],
        out=item["outcome"],
    )


def _assign_ei_balanced_contradictions(
    split_items: list[dict[str, Any]], seed: int
) -> list[tuple[dict[str, Any], int]]:
    """Assign contradicting directions so PASS and FAIL have IDENTICAL per-direction counts."""
    rng = random.Random(seed)
    by_dir: dict[int, list[dict[str, Any]]] = {-1: [], 0: [], 1: []}
    for it in split_items:
        by_dir[int(it["true_dir"])].append(it)
    for d in (-1, 0, 1):
        rng.shuffle(by_dir[d])

    c = {d: len(by_dir[d]) for d in (-1, 0, 1)}
    # Ensure exact triangle inequality (each count <= sum of other two) and even total sum
    for d in (-1, 0, 1):
        others = sum(c[k] for k in (-1, 0, 1) if k != d)
        if c[d] > others:
            c[d] = others
    if sum(c.values()) % 2 == 1:
        max_d = max((-1, 0, 1), key=lambda k: c[k])
        c[max_d] -= 1

    half = sum(c.values()) // 2
    # Exact symmetric edge capacities f(a -> b) = f(b -> a) = half - c[third]
    f_m1_0 = half - c[1]
    f_m1_1 = half - c[0]
    f_0_1 = half - c[-1]

    edges: dict[int, list[int]] = {
        -1: [0] * f_m1_0 + [1] * f_m1_1,
        0: [-1] * f_m1_0 + [1] * f_0_1,
        1: [-1] * f_m1_1 + [0] * f_0_1,
    }
    paired: list[tuple[dict[str, Any], int]] = []
    for d in (-1, 0, 1):
        rng.shuffle(edges[d])
        for it, false_d in zip(by_dir[d][: c[d]], edges[d], strict=True):
            paired.append((it, false_d))
    return paired


def _build_ei_split_records(
    split_items: list[dict[str, Any]], seed: int, unknown_rate: float = 0.25
) -> list[DatasetRecord]:
    rng = random.Random(seed)
    paired = _assign_ei_balanced_contradictions(split_items, seed=seed)
    records: list[DatasetRecord] = []

    for it, false_dir in paired:
        true_dir = int(it["true_dir"])
        pass_cand = _render_claim(it, true_dir, rng)
        fail_cand = _render_claim(it, false_dir, rng)
        base_meta = {
            "domain": "grounding",
            "corpus": "evidence_inference",
            "pmcid": it["pmcid"],
            "prompt_id": it["prompt_id"],
            "donor_entity_id": "",
        }
        records.append(
            DatasetRecord(
                record_id=f"ei:{it['pmcid']}:{it['prompt_id']}:pass",
                dataset_name="evidence-inference",
                entity_id=it["entity_id"],
                text=_format_g2_text(it["knowledge"], pass_cand),
                label=Verdict.PASS,
                metadata={**base_meta, "direction": str(true_dir)},
            )
        )
        records.append(
            DatasetRecord(
                record_id=f"ei:{it['pmcid']}:{it['prompt_id']}:fail",
                dataset_name="evidence-inference",
                entity_id=it["entity_id"],
                text=_format_g2_text(it["knowledge"], fail_cand),
                label=Verdict.FAIL,
                metadata={**base_meta, "direction": str(false_dir)},
            )
        )

    # UNKNOWN: ~25% of prompts paired with unmentioned disjoint-PMID PICO claim inside same split
    abst_words_cache = {
        it["entity_id"]: _content_words(it["knowledge"]) for it, _ in paired
    }
    all_items = [it for it, _ in paired]
    rng.shuffle(all_items)
    n_unk = min(len(all_items), max(1, int(round(len(all_items) * unknown_rate))))

    donor_pool = list(all_items)
    for idx, target in enumerate(all_items[:n_unk]):
        t_words = abst_words_cache[target["entity_id"]]
        best_donor: dict[str, Any] | None = None
        best_ov = 10**9
        # Probe deterministic sample of candidate donors for minimum overlap
        probe_start = (idx * 37) % len(donor_pool)
        candidates = (
            donor_pool[probe_start : probe_start + 40]
            if len(donor_pool) > 40
            else donor_pool
        )
        for cand in candidates:
            if cand["entity_id"] == target["entity_id"]:
                continue
            ov = len(_content_words(f"{cand['outcome']} {cand['intervention']}") & t_words)
            if ov < best_ov:
                best_ov = ov
                best_donor = cand
                if ov == 0:
                    break
        if best_donor is None:
            continue
        unk_dir = rng.choice((-1, 0, 1))
        unk_cand = _render_claim(best_donor, unk_dir, rng)
        records.append(
            DatasetRecord(
                record_id=f"ei:{target['pmcid']}:{target['prompt_id']}:unk",
                dataset_name="evidence-inference",
                entity_id=target["entity_id"],
                text=_format_g2_text(target["knowledge"], unk_cand),
                label=Verdict.UNKNOWN,
                metadata={
                    "domain": "grounding",
                    "corpus": "evidence_inference",
                    "pmcid": target["pmcid"],
                    "prompt_id": target["prompt_id"],
                    "donor_entity_id": best_donor["entity_id"],
                    "direction": str(unk_dir),
                },
            )
        )
    return records


def _load_ragtruth_records(stats: dict[str, Any]) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    phi_dropped = 0
    total_qa_sum = 0
    for split_name in ("train", "test"):
        ds = datasets.load_dataset("wandb/RAGTruth-processed", split=split_name)
        for row in ds:
            if row.get("task_type") not in ("QA", "Summary"):
                continue
            if row.get("quality") != "good":
                continue
            total_qa_sum += 1
            ctx = str(row.get("context", "")).strip()
            out = str(row.get("output", "")).strip()
            if not (ctx and out):
                continue
            h = row.get("hallucination_labels_processed") or {}
            ec = int(h.get("evident_conflict", 0))
            bi = int(h.get("baseless_info", 0))
            if ec == 0 and bi == 0:
                verdict = Verdict.PASS
            elif ec > 0:
                verdict = Verdict.FAIL
            else:
                verdict = Verdict.UNKNOWN

            full_text = _format_g2_text(ctx, out)
            if scan_for_phi(full_text):
                phi_dropped += 1
                continue

            src_hash = hashlib.sha256(ctx.encode("utf-8")).hexdigest()[:16]
            records.append(
                DatasetRecord(
                    record_id=f"ragtruth:{split_name}:{row['id']}",
                    dataset_name="ragtruth",
                    entity_id=f"ragtruth:{src_hash}",
                    text=full_text,
                    label=verdict,
                    metadata={
                        "domain": "grounding",
                        "corpus": "ragtruth",
                        "task_type": str(row.get("task_type", "")),
                        "donor_entity_id": "",
                    },
                )
            )
    stats["ragtruth_qa_summary_good_total"] = total_qa_sum
    stats["ragtruth_phi_dropped"] = phi_dropped
    stats["ragtruth_retained"] = len(records)
    return records


def _summarize_split(rows: list[DatasetRecord]) -> dict[str, Any]:
    entities = {r.entity_id for r in rows}
    donors = {
        str(r.metadata.get("donor_entity_id", ""))
        for r in rows
        if r.metadata.get("donor_entity_id")
    }
    by_corpus: dict[str, dict[str, int]] = {}
    for corpus in ("evidence_inference", "ragtruth"):
        sub = [r for r in rows if r.metadata.get("corpus") == corpus]
        c = Counter(r.label.value for r in sub)
        by_corpus[corpus] = {
            "PASS": c.get("PASS", 0),
            "FAIL": c.get("FAIL", 0),
            "UNKNOWN": c.get("UNKNOWN", 0),
            "total": len(sub),
        }
    return {
        "count": len(rows),
        "unique_entities": len(entities),
        "unique_donors": len(donors),
        "by_label": dict(Counter(r.label.value for r in rows)),
        "by_dataset": dict(Counter(r.dataset_name for r in rows)),
        "by_corpus": by_corpus,
    }


def main() -> int:
    assert_dataset_allowed("evidence-inference", purpose="train")
    assert_dataset_allowed("ragtruth", purpose="train")

    stats: dict[str, Any] = {}
    ei_by_entity = _parse_evidence_inference(stats)
    # Build dummy DatasetRecords per entity for entity_grouped_four_way_split
    ei_anchor_records = [
        DatasetRecord(
            record_id=eid,
            dataset_name="evidence-inference",
            entity_id=eid,
            text=items[0]["knowledge"],
            label=Verdict.PASS,
        )
        for eid, items in ei_by_entity.items()
    ]
    ei_entity_splits = entity_grouped_four_way_split(ei_anchor_records, ratios=RATIOS, seed=SEED)
    ei_split_eids = {
        "d_train_g2": {r.entity_id for r in ei_entity_splits.d_train},
        "d_val_g2": {r.entity_id for r in ei_entity_splits.d_val},
        "d_t_g2": {r.entity_id for r in ei_entity_splits.d_t},
        "d_tau_g2": {r.entity_id for r in ei_entity_splits.d_tau},
    }

    ei_splits: dict[str, list[DatasetRecord]] = {}
    for s_idx, (sname, eids) in enumerate(ei_split_eids.items()):
        s_items = [it for eid in sorted(eids) for it in ei_by_entity[eid]]
        ei_splits[sname] = _build_ei_split_records(s_items, seed=SEED + s_idx)

    rt_records = _load_ragtruth_records(stats)
    rt_4way = entity_grouped_four_way_split(rt_records, ratios=RATIOS, seed=SEED)
    rt_splits = {
        "d_train_g2": rt_4way.d_train,
        "d_val_g2": rt_4way.d_val,
        "d_t_g2": rt_4way.d_t,
        "d_tau_g2": rt_4way.d_tau,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_summaries: dict[str, Any] = {}
    all_rows: list[DatasetRecord] = []
    rng = random.Random(SEED)

    for sname in ("d_train_g2", "d_val_g2", "d_t_g2", "d_tau_g2"):
        merged = list(ei_splits[sname]) + list(rt_splits[sname])
        rng.shuffle(merged)
        out_path = OUT_DIR / f"{sname}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in merged:
                fh.write(rec.model_dump_json() + "\n")
        split_summaries[sname] = _summarize_split(merged)
        all_rows.extend(merged)

    manifest = {
        "version": "0.2.0-g2",
        "ratios": list(RATIOS),
        "corpora": {
            "evidence-inference": {"source": "jayded/evidence-inference", "license": "MIT"},
            "ragtruth": {"source": "wandb/RAGTruth-processed", "license": "MIT"},
        },
        "filtering_stats": stats,
        "splits": split_summaries,
        "totals": _summarize_split(all_rows),
    }
    manifest_path = OUT_DIR / "ingestion_manifest_g2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
