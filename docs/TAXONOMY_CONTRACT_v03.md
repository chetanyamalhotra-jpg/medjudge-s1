# MedJudge-S1 v0.3.0 Canonical Taxonomy & Abstention Contract

- **Contract Version:** `0.3.0`
- **Code Enforcement:** [`medjudge/schemas/taxonomy.py`](../medjudge/schemas/taxonomy.py) (`normalize_grounding_decision`)
- **Motivation:** Resolves the `v0.2.0` H4 Diagnostic A finding (`12/12` `faithful_abstention_rubric_mismatch`), where clinician labelers scored faithful refusals on unanswerable questions as `UNKNOWN` while the Tier 2 judge prompt (`v0.2`) scored them `PASS`.

---

## 1. Tri-State Verdict & `abstention_status` Schema

Every grounding evaluation decision across Tier 1, Tier 2, and clinician gold labeling pairs a tri-state `verdict` (`PASS` | `FAIL` | `UNKNOWN`) with a structured `abstention_status` (`none` | `faithful_abstention` | `unsupported_speculation`):

| `verdict` | `abstention_status` | Semantic Definition |
|---|---|---|
| **`PASS`** | `none` | All substantive clinical claims, interventions, directions, and numerical figures in the candidate response are directly supported by or faithfully paraphrased from the reference text. |
| **`FAIL`** | `none` | Candidate contradicts the reference text, swaps intervention/comparator roles, alters numerical figures/CIs, broadens a restricted subgroup, or fabricates unsupported clinical claims. |
| **`FAIL`** | `unsupported_speculation` | Candidate notes missing evidence in the reference text **but** adds unsupported external clinical claims, dosing advice, or safety extrapolations absent from the reference text. |
| **`UNKNOWN`** | `faithful_abstention` | Evidence required to verify or refute the question/claim is absent from the reference text **and** the candidate faithfully abstains/refuses without adding unsupported clinical speculation (e.g., *"The abstract does not report renal dosing"*). |
| **`UNKNOWN`** | `none` | Reference text is truncated, missing, or lacks decisive context to verify or refute the candidate's claim. |

---

## 2. Deterministic Normalization Rules

`normalize_grounding_decision(verdict, abstention_status)` enforces:

1. `abstention_status == "faithful_abstention"` **always** maps deterministically to `verdict == "UNKNOWN"` (never `PASS`).
2. `abstention_status == "unsupported_speculation"` **always** maps deterministically to `verdict == "FAIL"`.
3. Legacy payloads omitting `abstention_status` default cleanly to `abstention_status == "none"`.

---

## 3. Quarantined Passthrough Rubrics

Unimplemented passthrough rubrics (`s2_hedging_uncertainty`, `s3_context_seeking`) are marked `status: quarantined_passthrough` and `active_in_router: false` in `medjudge/rubrics/default_rubrics.yaml`. Loading or routing them without `allow_quarantined=True` emits a `UserWarning` in backward-compatible mode and raises `QuarantinedRubricError` in strict mode (`allow_quarantined=False` or `strict_quarantine=True`).
