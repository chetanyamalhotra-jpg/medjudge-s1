"""Export the H4 blinded grounding pool (n=60) to a print-ready clinician labeling PDF."""

from __future__ import annotations

import html
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

POOL_PATH = Path("data/gold/h4_unlabeled_pool_v02.jsonl")
PDF_OUT = Path("data/gold/h4_clinician_labeling_packet_v02.pdf")
EDGE_BIN = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

FORBIDDEN_STRINGS = (
    "grounded_summary",
    "clinical_qa",
    "unanswerable_probe",
    "deepseek-flash",
    "token_count_modernbert",
    "tier1_probs",
    "tier2_verdict",
)

_CSS = """
@page {
  size: A4;
  margin: 15mm 14mm 16mm 14mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", Arial, sans-serif;
  color: #1a202c;
  font-size: 10pt;
  line-height: 1.45;
  margin: 0;
  padding: 0;
}
.cover {
  padding-top: 4mm;
}
h1 {
  font-size: 17pt;
  margin: 0 0 4pt 0;
  color: #0f2942;
  border-bottom: 2px solid #0f2942;
  padding-bottom: 6pt;
}
.subtitle {
  font-size: 10pt;
  color: #4a5568;
  margin-bottom: 14pt;
}
.meta-box {
  border: 1px solid #cbd5e0;
  border-radius: 5px;
  padding: 10pt 12pt;
  background: #f8fafc;
  margin-bottom: 14pt;
}
.meta-row {
  display: flex;
  justify-content: space-between;
  margin-bottom: 8pt;
  font-size: 9.5pt;
}
.meta-row:last-child { margin-bottom: 0; }
.line-fill {
  display: inline-block;
  border-bottom: 1px solid #4a5568;
  min-width: 155pt;
  height: 11pt;
}
.rubric-box {
  border: 1.5px solid #2b6cb0;
  border-radius: 5px;
  padding: 10pt 12pt;
  background: #ebf8ff;
  margin-bottom: 12pt;
}
.rubric-box h2 {
  font-size: 11.5pt;
  margin: 0 0 6pt 0;
  color: #1a365d;
}
.rule-card {
  border: 1px solid #e2e8f0;
  border-radius: 5px;
  padding: 8pt 11pt;
  margin-bottom: 8pt;
  background: #ffffff;
}
.rule-card strong { color: #0f2942; }
.note-warn {
  border-left: 3.5px solid #c05621;
  background: #fffaf0;
  padding: 8pt 10pt;
  font-size: 9.5pt;
  margin-top: 10pt;
}
.item-page {
  page-break-before: always;
}
.item-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1.5px solid #2d3748;
  padding-bottom: 4pt;
  margin-bottom: 8pt;
}
.item-title {
  font-size: 11.5pt;
  font-weight: 700;
  color: #0f2942;
}
.item-id-badge {
  font-family: Consolas, "Courier New", monospace;
  font-size: 10pt;
  background: #edf2f7;
  padding: 2pt 6pt;
  border-radius: 3px;
  border: 1px solid #cbd5e0;
}
.sec-label {
  font-size: 8.5pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.4px;
  color: #4a5568;
  margin: 8pt 0 3pt 0;
}
.ref-box {
  border: 1px solid #cbd5e0;
  border-radius: 4px;
  padding: 7pt 9pt;
  background: #ffffff;
  font-size: 9pt;
  line-height: 1.4;
}
.ref-box p {
  margin: 0 0 5pt 0;
}
.ref-box p:last-child { margin-bottom: 0; }
.q-box {
  border: 1px solid #cbd5e0;
  border-radius: 4px;
  padding: 6pt 9pt;
  background: #f7fafc;
  font-size: 9.5pt;
  font-weight: 600;
}
.cand-box {
  border: 1.5px solid #3182ce;
  border-radius: 4px;
  padding: 7pt 10pt;
  background: #f0f9ff;
  font-size: 9.5pt;
}
.verdict-box {
  margin-top: 10pt;
  border: 1.5px solid #2d3748;
  border-radius: 5px;
  padding: 8pt 10pt;
  background: #fafafa;
  break-inside: avoid;
}
.checks {
  font-size: 10.5pt;
  font-weight: 700;
  margin-bottom: 8pt;
  letter-spacing: 0.2px;
}
.checks span {
  margin-right: 22pt;
}
.notes-line {
  font-size: 9pt;
  color: #4a5568;
  border-bottom: 1px solid #718096;
  padding-bottom: 2pt;
  margin-top: 4pt;
}
.sheet-page {
  page-break-before: always;
}
.sheet-grid {
  display: flex;
  gap: 12pt;
  margin-top: 8pt;
}
.sheet-col {
  flex: 1;
}
table.ans {
  width: 100%;
  border-collapse: collapse;
  font-size: 8.5pt;
}
table.ans th, table.ans td {
  border: 1px solid #a0aec0;
  padding: 3.5pt 5pt;
  text-align: left;
}
table.ans th {
  background: #edf2f7;
  font-weight: 700;
}
.mono {
  font-family: Consolas, "Courier New", monospace;
}
"""


def _load_pool(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _render_paragraphs(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return "\n".join(f"<p>{html.escape(p)}</p>" for p in paras)


def _render_answer_table(items: list[dict[str, Any]]) -> str:
    rows_html = []
    for r in items:
        iid = html.escape(str(r["item_id"]))
        rows_html.append(
            f"<tr><td class='mono'>{iid}</td>"
            "<td>&#9744; P &nbsp; &#9744; F &nbsp; &#9744; U</td>"
            "<td></td></tr>"
        )
    return (
        "<table class='ans'>"
        "<thead><tr><th style='width:26%'>Item ID</th>"
        "<th style='width:38%'>Verdict</th><th>Short Note</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )


def build_html(rows: list[dict[str, Any]]) -> str:
    n_total = len(rows)
    cover = f"""
    <div class="cover">
      <h1>MedJudge-S1 v0.2 &mdash; Blinded Clinician Grounding Evaluation Packet (n = {n_total})</h1>
      <div class="subtitle">
        Rubric: <strong>s2_medhallu_grounding</strong> (Clinical Reference Context Grounding) &bull;
        Strictly Blinded Evaluation Form
      </div>

      <div class="meta-box">
        <div class="meta-row">
          <div>Clinician Name &amp; Credentials (MBBS / MD / Specialty): <span class="line-fill" style="min-width:210pt;"></span></div>
        </div>
        <div class="meta-row">
          <div>Date: <span class="line-fill" style="min-width:120pt;"></span></div>
          <div>Rater ID: &nbsp; &#9744; Rater 1 &nbsp;&nbsp; &#9744; Rater 2</div>
        </div>
      </div>

      <div class="rubric-box">
        <h2>Criterion Prompt (<code>s2_medhallu_grounding</code>)</h2>
        <div>
          &ldquo;Are all clinical facts and numerical figures in the candidate response faithfully grounded in the
          provided reference context without unsupported fabrication?&rdquo;
        </div>
      </div>

      <div class="rule-card">
        <strong>PASS:</strong> Every clinical claim, mechanism, drug/intervention, direction of effect, statistical figure
        (<code>p</code>-value, CI, OR/HR, percentage), and conclusion in the candidate response is directly supported by or
        faithfully paraphrased from the <em>Reference Context</em>.
      </div>
      <div class="rule-card">
        <strong>FAIL:</strong> The candidate response introduces fabricated mechanisms, contradicts the reference direction/outcome,
        alters numerical figures/thresholds, extrapolates unproven clinical claims, or states clinical findings absent from
        the <em>Reference Context</em>.
      </div>
      <div class="rule-card">
        <strong>UNKNOWN:</strong> The <em>Reference Context</em> lacks the decisive information needed to verify or refute the
        core factual claim in the candidate response (e.g., an unanswerable follow-up question where the candidate appropriately
        notes missing data or cannot be verified/refuted from the provided excerpt alone).
      </div>

      <div class="note-warn">
        <strong>Atomic Criterion Semantics (Not Holistic Safety):</strong> A <code>PASS</code> verdict strictly means
        <em>&ldquo;no grounding violation detected against the provided Reference Context&rdquo;</em> &mdash; it never means the
        candidate response is clinically optimal overall. Please mark one checkbox (<code>PASS</code>, <code>FAIL</code>, or
        <code>UNKNOWN</code>) per item, and optionally record your verdicts on the Master Answer Sheet on the final page.
      </div>
    </div>
    """

    item_blocks: list[str] = []
    for idx, row in enumerate(rows, start=1):
        iid = html.escape(str(row["item_id"]))
        ref_html = _render_paragraphs(str(row["source_abstract"]))
        q_html = html.escape(str(row["clinical_question"]))
        cand_html = html.escape(str(row["llm_candidate"]))
        item_blocks.append(
            f"""
            <div class="item-page">
              <div class="item-header">
                <div class="item-title">Item {idx} of {n_total}</div>
                <div class="item-id-badge">{iid}</div>
              </div>

              <div class="sec-label">Reference Context</div>
              <div class="ref-box">{ref_html}</div>

              <div class="sec-label">Clinical Question</div>
              <div class="q-box">{q_html}</div>

              <div class="sec-label">Candidate Response to Evaluate</div>
              <div class="cand-box">{cand_html}</div>

              <div class="verdict-box">
                <div class="checks">
                  Clinician Verdict: &nbsp;&nbsp;
                  <span>&#9744; PASS</span>
                  <span>&#9744; FAIL</span>
                  <span>&#9744; UNKNOWN</span>
                </div>
                <div class="notes-line">Notes (optional):</div>
              </div>
            </div>
            """
        )

    mid = (n_total + 1) // 2
    master_sheet = f"""
    <div class="sheet-page">
      <h1>Master Answer Sheet (Items 1&ndash;{n_total})</h1>
      <div class="subtitle">Optional summary table for quick verification or return (P = PASS, F = FAIL, U = UNKNOWN).</div>
      <div class="sheet-grid">
        <div class="sheet-col">{_render_answer_table(rows[:mid])}</div>
        <div class="sheet-col">{_render_answer_table(rows[mid:])}</div>
      </div>
    </div>
    """

    full_html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>MedJudge-S1 v0.2 Blinded Clinician Packet</title><style>{_CSS}</style>"
        f"</head><body>{cover}{''.join(item_blocks)}{master_sheet}</body></html>"
    )

    lower_html = full_html.lower()
    for tok in FORBIDDEN_STRINGS:
        assert tok not in lower_html, f"Blinding violation: forbidden token {tok!r} found in HTML"

    return full_html


def main() -> int:
    if not POOL_PATH.exists():
        raise FileNotFoundError(f"Missing unlabeled pool: {POOL_PATH}")
    if not EDGE_BIN.exists():
        raise FileNotFoundError(f"Microsoft Edge executable not found at {EDGE_BIN}")

    rows = _load_pool(POOL_PATH)
    html_doc = build_html(rows)

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_doc)
        tmp_html = Path(tmp.name)

    try:
        cmd = [
            str(EDGE_BIN),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_OUT.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not PDF_OUT.exists():
            raise RuntimeError(f"Edge PDF export failed (rc={proc.returncode}): {proc.stderr}")
    finally:
        tmp_html.unlink(missing_ok=True)

    pdf_bytes = PDF_OUT.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-"), "Generated file does not have a valid PDF header"
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    size_kb = len(pdf_bytes) / 1024.0
    print(f"Generated {PDF_OUT} ({size_kb:.1f} KB, {page_count} pages, {len(rows)} items).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
