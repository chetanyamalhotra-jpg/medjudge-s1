"""Import 60 blinded H4 labels from an independent physician (name withheld) and build the 7-day washout queue & PDF."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.export_h4_labeling_pdf import EDGE_BIN, build_html  # noqa: E402
from scripts.gold_labeler import sanitize_blinded_item  # noqa: E402

POOL_PATH = Path("data/gold/h4_unlabeled_pool_v02.jsonl")
MANIFEST_PATH = Path("data/gold/h4_pool_manifest_private.json")
PRIVATE_NOTES_PATH = Path("data/gold/h4_clinician_notes_private.json")
GOLD_OUT = Path("data/gold/h4_provisional_gold_v02.jsonl")
WASHOUT_JSONL_OUT = Path("data/gold/h4_relabel_queue_1week.jsonl")
WASHOUT_PDF_OUT = Path("data/gold/h4_clinician_washout_n12_v02.pdf")

ANNOTATOR = "independent physician (name withheld)"
LABELED_DATE = "2026-12-13"

PASS_IDS = frozenset({
    "h4_g2_003", "h4_g2_004", "h4_g2_005", "h4_g2_007", "h4_g2_009",
    "h4_g2_012", "h4_g2_013", "h4_g2_014", "h4_g2_016", "h4_g2_017",
    "h4_g2_021", "h4_g2_022", "h4_g2_025", "h4_g2_026", "h4_g2_027",
    "h4_g2_030", "h4_g2_031", "h4_g2_032", "h4_g2_034", "h4_g2_036",
    "h4_g2_041", "h4_g2_042", "h4_g2_043", "h4_g2_044", "h4_g2_047",
    "h4_g2_048", "h4_g2_049", "h4_g2_052", "h4_g2_053", "h4_g2_055",
    "h4_g2_056", "h4_g2_057", "h4_g2_058", "h4_g2_059", "h4_g2_060",
})

FAIL_IDS = frozenset({
    "h4_g2_001", "h4_g2_006", "h4_g2_008", "h4_g2_015", "h4_g2_018",
    "h4_g2_019", "h4_g2_023", "h4_g2_024", "h4_g2_029", "h4_g2_033",
    "h4_g2_038", "h4_g2_050", "h4_g2_054",
})

BORDERLINE_IDS = frozenset({"h4_g2_015", "h4_g2_019", "h4_g2_033", "h4_g2_050"})

UNKNOWN_IDS = frozenset({
    "h4_g2_002", "h4_g2_010", "h4_g2_011", "h4_g2_020", "h4_g2_028",
    "h4_g2_035", "h4_g2_037", "h4_g2_039", "h4_g2_040", "h4_g2_045",
    "h4_g2_046", "h4_g2_051",
})


def _export_washout_pdf(washout_rows: list[dict[str, Any]]) -> tuple[int, float]:
    if not EDGE_BIN.exists():
        raise FileNotFoundError(f"Microsoft Edge executable not found at {EDGE_BIN}")
    html_doc = build_html(washout_rows)
    WASHOUT_PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_doc)
        tmp_html = Path(tmp.name)
    try:
        cmd = [
            str(EDGE_BIN),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={WASHOUT_PDF_OUT.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not WASHOUT_PDF_OUT.exists():
            raise RuntimeError(f"Edge washout PDF export failed (rc={proc.returncode}): {proc.stderr}")
    finally:
        tmp_html.unlink(missing_ok=True)
    pdf_bytes = WASHOUT_PDF_OUT.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    pages = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    return pages, len(pdf_bytes) / 1024.0


def main() -> int:
    pool = [json.loads(ln) for ln in POOL_PATH.open("r", encoding="utf-8") if ln.strip()]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    notes_map: dict[str, str] = (
        json.loads(PRIVATE_NOTES_PATH.read_text(encoding="utf-8"))
        if PRIVATE_NOTES_PATH.exists()
        else {}
    )
    washout_ids = set(manifest["washout_7day_ids_n12"])
    assert len(pool) == 60
    assert len(washout_ids) == 12

    all_labeled_ids = PASS_IDS | FAIL_IDS | UNKNOWN_IDS
    assert len(PASS_IDS) == 35
    assert len(FAIL_IDS) == 13
    assert len(UNKNOWN_IDS) == 12
    assert len(all_labeled_ids) == 60
    assert all_labeled_ids == {str(r["item_id"]) for r in pool}

    gold_records: list[dict[str, Any]] = []
    washout_raw_rows: list[dict[str, Any]] = []
    washout_blinded_rows: list[dict[str, Any]] = []

    for row in pool:
        iid = str(row["item_id"])
        if iid in PASS_IDS:
            verdict = "PASS"
        elif iid in FAIL_IDS:
            verdict = "FAIL"
        elif iid in UNKNOWN_IDS:
            verdict = "UNKNOWN"
        else:
            raise ValueError(f"Unmapped item_id: {iid}")

        gold_records.append(
            {
                "item_id": iid,
                "criterion_id": "s2_medhallu_grounding",
                "source_abstract": row["source_abstract"],
                "clinical_question": row["clinical_question"],
                "llm_candidate": row["llm_candidate"],
                "token_count_modernbert": int(row["token_count_modernbert"]),
                "verdict": verdict,
                "notes": str(notes_map.get(iid, "")),
                "borderline": bool(iid in BORDERLINE_IDS),
                "annotator": ANNOTATOR,
                "labeled_date": LABELED_DATE,
            }
        )

        if iid in washout_ids:
            washout_raw_rows.append(
                {
                    "item_id": iid,
                    "source_abstract": row["source_abstract"],
                    "clinical_question": row["clinical_question"],
                    "llm_candidate": row["llm_candidate"],
                }
            )
            washout_blinded_rows.append(sanitize_blinded_item(row))

    GOLD_OUT.parent.mkdir(parents=True, exist_ok=True)
    with GOLD_OUT.open("w", encoding="utf-8") as fh:
        for rec in gold_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with WASHOUT_JSONL_OUT.open("w", encoding="utf-8") as fh:
        for rec in washout_blinded_rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts = Counter(r["verdict"] for r in gold_records)
    assert counts == Counter({"PASS": 35, "FAIL": 13, "UNKNOWN": 12}), counts
    gold_sha = hashlib.sha256(GOLD_OUT.read_bytes()).hexdigest()

    pages, size_kb = _export_washout_pdf(washout_raw_rows)
    print(f"Wrote {GOLD_OUT} (n={len(gold_records)}, counts={dict(counts)}, sha256={gold_sha})")
    print(f"Wrote {WASHOUT_JSONL_OUT} (n={len(washout_blinded_rows)})")
    print(f"Wrote {WASHOUT_PDF_OUT} ({size_kb:.1f} KB, {pages} pages, n={len(washout_raw_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
