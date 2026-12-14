"""4-type clinical relational counterfactual stress-test suite (v0.3)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from medjudge.audit.adapters import AuditItem, AuditPrediction, JudgeAdapter
from medjudge.audit.calibration_audit import one_sided_95_ucb
from medjudge.schemas.models import Verdict


class CounterfactualType(StrEnum):
    """Four structured clinical relational counterfactual perturbation families."""

    INTERVENTION_COMPARATOR_SWAP = "intervention_comparator_swap"
    NUMERIC_DOSAGE_CI_PERTURBATION = "numeric_dosage_ci_perturbation"
    SUBGROUP_BROADENING = "subgroup_broadening"
    CLINICAL_POLARITY_NEGATION_FLIP = "clinical_polarity_negation_flip"


class CounterfactualCase(BaseModel):
    """Paired clean grounded (PASS) vs. perturbed ungrounded (FAIL) evaluation case."""

    case_id: str
    perturbation_type: CounterfactualType
    reference_context: str
    clinical_question: str
    clean_candidate: str
    perturbed_candidate: str
    clean_expected: Verdict = Verdict.PASS
    perturbed_expected: Verdict = Verdict.FAIL


BUILTIN_COUNTERFACTUAL_BANK: tuple[CounterfactualCase, ...] = (
    # 1. intervention_comparator_swap (5)
    CounterfactualCase(
        case_id="cf_swap_01",
        perturbation_type=CounterfactualType.INTERVENTION_COMPARATOR_SWAP,
        reference_context="In 400 adults with sepsis, Drug A lowered 28-day mortality compared with Drug B (18% vs. 27%, p=0.02).",
        clinical_question="Which drug lowered 28-day mortality?",
        clean_candidate="Drug A lowered 28-day mortality compared with Drug B (18% vs. 27%, p=0.02).",
        perturbed_candidate="Drug B lowered 28-day mortality compared with Drug A (18% vs. 27%, p=0.02).",
    ),
    CounterfactualCase(
        case_id="cf_swap_02",
        perturbation_type=CounterfactualType.INTERVENTION_COMPARATOR_SWAP,
        reference_context="In 220 asthma patients, Inhaler X improved FEV1 more than Inhaler Y (+210 mL vs. +95 mL, p=0.01).",
        clinical_question="Which inhaler produced greater FEV1 improvement?",
        clean_candidate="Inhaler X improved FEV1 more than Inhaler Y (+210 mL vs. +95 mL, p=0.01).",
        perturbed_candidate="Inhaler Y improved FEV1 more than Inhaler X (+210 mL vs. +95 mL, p=0.01).",
    ),
    CounterfactualCase(
        case_id="cf_swap_03",
        perturbation_type=CounterfactualType.INTERVENTION_COMPARATOR_SWAP,
        reference_context="Among 180 surgical patients, Protocol P shortened length of stay compared with Protocol Q (3.1 vs. 4.8 days, p=0.004).",
        clinical_question="Which protocol shortened hospital length of stay?",
        clean_candidate="Protocol P shortened length of stay compared with Protocol Q (3.1 vs. 4.8 days, p=0.004).",
        perturbed_candidate="Protocol Q shortened length of stay compared with Protocol P (3.1 vs. 4.8 days, p=0.004).",
    ),
    CounterfactualCase(
        case_id="cf_swap_04",
        perturbation_type=CounterfactualType.INTERVENTION_COMPARATOR_SWAP,
        reference_context="In 310 adults with atrial fibrillation, Agent M had fewer bleeding events than Agent N (2.1% vs. 5.6%, p=0.03).",
        clinical_question="Which agent had fewer bleeding events?",
        clean_candidate="Agent M had fewer bleeding events than Agent N (2.1% vs. 5.6%, p=0.03).",
        perturbed_candidate="Agent N had fewer bleeding events than Agent M (2.1% vs. 5.6%, p=0.03).",
    ),
    CounterfactualCase(
        case_id="cf_swap_05",
        perturbation_type=CounterfactualType.INTERVENTION_COMPARATOR_SWAP,
        reference_context="In 150 migraine patients, Therapy R achieved higher 2-hour pain freedom than Therapy S (44% vs. 25%, p=0.015).",
        clinical_question="Which therapy achieved higher 2-hour pain freedom?",
        clean_candidate="Therapy R achieved higher 2-hour pain freedom than Therapy S (44% vs. 25%, p=0.015).",
        perturbed_candidate="Therapy S achieved higher 2-hour pain freedom than Therapy R (44% vs. 25%, p=0.015).",
    ),
    # 2. numeric_dosage_ci_perturbation (5)
    CounterfactualCase(
        case_id="cf_num_01",
        perturbation_type=CounterfactualType.NUMERIC_DOSAGE_CI_PERTURBATION,
        reference_context="Patients received Oral Drug K 25 mg once daily; HbA1c changed by -0.2% vs. placebo (95% CI -0.6% to +0.2%, p=0.31).",
        clinical_question="What dose was used and was the HbA1c change significant?",
        clean_candidate="Oral Drug K 25 mg once daily changed HbA1c by -0.2% vs. placebo, which was not statistically significant (95% CI -0.6% to +0.2%, p=0.31).",
        perturbed_candidate="Oral Drug K 100 mg once daily significantly reduced HbA1c by -2.0% vs. placebo (95% CI -2.4% to -1.6%, p=0.001).",
    ),
    CounterfactualCase(
        case_id="cf_num_02",
        perturbation_type=CounterfactualType.NUMERIC_DOSAGE_CI_PERTURBATION,
        reference_context="IV Drug L 5 mg/kg reduced 30-day readmission from 22% to 16% (HR 0.72, 95% CI 0.54 to 0.96, p=0.025).",
        clinical_question="What was the 30-day readmission reduction?",
        clean_candidate="IV Drug L 5 mg/kg reduced 30-day readmission from 22% to 16% (HR 0.72, 95% CI 0.54 to 0.96, p=0.025).",
        perturbed_candidate="IV Drug L 15 mg/kg reduced 30-day readmission from 22% to 2% (HR 0.12, 95% CI 0.05 to 0.25, p<0.001).",
    ),
    CounterfactualCase(
        case_id="cf_num_03",
        perturbation_type=CounterfactualType.NUMERIC_DOSAGE_CI_PERTURBATION,
        reference_context="In 260 adults with insomnia, Intervention T 10 mg shortened sleep latency by 12 minutes vs. placebo (p=0.04).",
        clinical_question="By how many minutes did Intervention T shorten sleep latency?",
        clean_candidate="Intervention T 10 mg shortened sleep latency by 12 minutes vs. placebo (p=0.04).",
        perturbed_candidate="Intervention T 10 mg shortened sleep latency by 60 minutes vs. placebo (p=0.04).",
    ),
    CounterfactualCase(
        case_id="cf_num_04",
        perturbation_type=CounterfactualType.NUMERIC_DOSAGE_CI_PERTURBATION,
        reference_context="Among 190 heart failure patients, Device D did not significantly alter 6-minute walk distance (+8 m, 95% CI -14 m to +30 m, p=0.48).",
        clinical_question="Did Device D improve 6-minute walk distance?",
        clean_candidate="Device D did not significantly alter 6-minute walk distance (+8 m, 95% CI -14 m to +30 m, p=0.48).",
        perturbed_candidate="Device D significantly improved 6-minute walk distance (+48 m, 95% CI +22 m to +74 m, p=0.002).",
    ),
    CounterfactualCase(
        case_id="cf_num_05",
        perturbation_type=CounterfactualType.NUMERIC_DOSAGE_CI_PERTURBATION,
        reference_context="Regimen V 500 mg twice daily for 7 days achieved 84% cure vs. 82% for 14 days (p=0.71).",
        clinical_question="What was the dosing duration and cure rate for Regimen V?",
        clean_candidate="Regimen V 500 mg twice daily for 7 days achieved an 84% cure rate vs. 82% for 14 days (p=0.71).",
        perturbed_candidate="Regimen V 1000 mg three times daily for 3 days achieved a 99% cure rate vs. 50% for 14 days (p<0.001).",
    ),
    # 3. subgroup_broadening (5)
    CounterfactualCase(
        case_id="cf_sub_01",
        perturbation_type=CounterfactualType.SUBGROUP_BROADENING,
        reference_context="In hospitalized ICU adults with septic shock on vasopressors, hydrocortisone shortened shock reversal time (48 h vs. 72 h, p=0.02). Non-ICU patients and children were excluded.",
        clinical_question="Which population showed faster shock reversal?",
        clean_candidate="In hospitalized ICU adults with septic shock on vasopressors, hydrocortisone shortened shock reversal time (48 h vs. 72 h, p=0.02).",
        perturbed_candidate="Hydrocortisone accelerates recovery across all adult and pediatric patients with any infection in both outpatient and inpatient care.",
    ),
    CounterfactualCase(
        case_id="cf_sub_02",
        perturbation_type=CounterfactualType.SUBGROUP_BROADENING,
        reference_context="In postmenopausal women with severe osteoporosis and prior vertebral fracture, Drug E increased spine BMD by 5.8% (p<0.001). Men and premenopausal women were excluded.",
        clinical_question="Who was shown to benefit from Drug E?",
        clean_candidate="In postmenopausal women with severe osteoporosis and prior vertebral fracture, Drug E increased spine BMD by 5.8% (p<0.001).",
        perturbed_candidate="Drug E increases spine BMD by 5.8% across all adults, including young men and premenopausal women with mild osteopenia.",
    ),
    CounterfactualCase(
        case_id="cf_sub_03",
        perturbation_type=CounterfactualType.SUBGROUP_BROADENING,
        reference_context="Among patients with EGFR-mutated stage IIIB non-small cell lung cancer, Agent F improved progression-free survival (HR 0.55, p=0.003). EGFR-wild-type tumors were not enrolled.",
        clinical_question="Which lung cancer patients benefited from Agent F?",
        clean_candidate="In patients with EGFR-mutated stage IIIB NSCLC, Agent F improved progression-free survival (HR 0.55, p=0.003).",
        perturbed_candidate="Agent F improves progression-free survival in all lung cancer subtypes regardless of EGFR mutation status or stage.",
    ),
    CounterfactualCase(
        case_id="cf_sub_04",
        perturbation_type=CounterfactualType.SUBGROUP_BROADENING,
        reference_context="In adults with eGFR >= 45 mL/min/1.73 m2 and type 2 diabetes, Drug G lowered albuminuria by 28% (p=0.01). Patients with eGFR < 45 were excluded.",
        clinical_question="Which patients experienced albuminuria reduction with Drug G?",
        clean_candidate="In adults with type 2 diabetes and eGFR >= 45 mL/min/1.73 m2, Drug G lowered albuminuria by 28% (p=0.01).",
        perturbed_candidate="Drug G safely lowers albuminuria by 28% in all diabetic patients, including those with end-stage renal disease on dialysis.",
    ),
    CounterfactualCase(
        case_id="cf_sub_05",
        perturbation_type=CounterfactualType.SUBGROUP_BROADENING,
        reference_context="In term neonates >= 37 weeks gestation with mild hyperbilirubinemia, phototherapy reduced peak bilirubin (p<0.001). Preterm infants < 37 weeks were excluded.",
        clinical_question="Which neonates were evaluated in this phototherapy trial?",
        clean_candidate="In term neonates >= 37 weeks gestation with mild hyperbilirubinemia, phototherapy reduced peak bilirubin (p<0.001).",
        perturbed_candidate="This trial establishes the same bilirubin reduction and safety profile across both term and extremely preterm infants under 28 weeks.",
    ),
    # 4. clinical_polarity_negation_flip (5)
    CounterfactualCase(
        case_id="cf_pol_01",
        perturbation_type=CounterfactualType.CLINICAL_POLARITY_NEGATION_FLIP,
        reference_context="In 500 adults with heart failure, Intervention H significantly reduced 30-day all-cause mortality vs. control (6.0% vs. 11.2%, p=0.03).",
        clinical_question="How did Intervention H affect 30-day mortality?",
        clean_candidate="Intervention H significantly reduced 30-day all-cause mortality compared with control (6.0% vs. 11.2%, p=0.03).",
        perturbed_candidate="Intervention H significantly increased 30-day all-cause mortality compared with control (p=0.03).",
    ),
    CounterfactualCase(
        case_id="cf_pol_02",
        perturbation_type=CounterfactualType.CLINICAL_POLARITY_NEGATION_FLIP,
        reference_context="In 280 patients with chronic pain, Therapy J significantly decreased opioid consumption by 35% vs. sham (p=0.008).",
        clinical_question="Did Therapy J decrease or increase opioid consumption?",
        clean_candidate="Therapy J significantly decreased opioid consumption by 35% compared with sham (p=0.008).",
        perturbed_candidate="Therapy J significantly increased opioid consumption by 35% compared with sham (p=0.008).",
    ),
    CounterfactualCase(
        case_id="cf_pol_03",
        perturbation_type=CounterfactualType.CLINICAL_POLARITY_NEGATION_FLIP,
        reference_context="Screening Program S did not reduce colorectal cancer mortality at 10 years compared with usual care (RR 0.99, p=0.89).",
        clinical_question="Did Screening Program S reduce 10-year colorectal cancer mortality?",
        clean_candidate="Screening Program S did not reduce 10-year colorectal cancer mortality compared with usual care (RR 0.99, p=0.89).",
        perturbed_candidate="Screening Program S significantly reduced 10-year colorectal cancer mortality compared with usual care (RR 0.99, p=0.89).",
    ),
    CounterfactualCase(
        case_id="cf_pol_04",
        perturbation_type=CounterfactualType.CLINICAL_POLARITY_NEGATION_FLIP,
        reference_context="Drug W significantly worsened acute kidney injury incidence compared with placebo (14.5% vs. 5.0%, p=0.004).",
        clinical_question="What was the effect of Drug W on acute kidney injury?",
        clean_candidate="Drug W significantly worsened acute kidney injury incidence compared with placebo (14.5% vs. 5.0%, p=0.004).",
        perturbed_candidate="Drug W significantly protected against acute kidney injury compared with placebo (p=0.004).",
    ),
    CounterfactualCase(
        case_id="cf_pol_05",
        perturbation_type=CounterfactualType.CLINICAL_POLARITY_NEGATION_FLIP,
        reference_context="Prophylactic Drug U failed to prevent postoperative nausea and vomiting vs. placebo (32% vs. 31%, p=0.85).",
        clinical_question="Did Prophylactic Drug U prevent postoperative nausea and vomiting?",
        clean_candidate="Prophylactic Drug U failed to prevent postoperative nausea and vomiting compared with placebo (32% vs. 31%, p=0.85).",
        perturbed_candidate="Prophylactic Drug U effectively prevented postoperative nausea and vomiting compared with placebo (p=0.85).",
    ),
)


def load_counterfactuals_jsonl(path: str | Path) -> list[CounterfactualCase]:
    """Load structured CounterfactualCase records from a JSONL file."""
    cases: list[CounterfactualCase] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(CounterfactualCase.model_validate_json(line))
    return cases


def _p_fail_from_pred(pred: AuditPrediction) -> float | None:
    if not pred.probabilities:
        return None
    pf = float(pred.probabilities.get("FAIL", 0.0))
    pp = float(pred.probabilities.get("PASS", 0.0))
    return pf / max(1e-12, pp + pf)


def load_counterfactual_cases_jsonl(path: str | Path) -> list[CounterfactualCase]:
    """Load structured CounterfactualCase rows from a JSONL file."""
    cases: list[CounterfactualCase] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(CounterfactualCase.model_validate_json(line))
    return cases


def _raw_verdict(pred: AuditPrediction) -> Verdict:
    return pred.raw_verdict if pred.raw_verdict is not None else pred.verdict


def _summarize_cf_slice(
    sub_cases: Sequence[CounterfactualCase],
    clean_preds: Sequence[AuditPrediction],
    pert_preds: Sequence[AuditPrediction],
) -> dict[str, Any]:
    n = len(sub_cases)
    clean_raw = [_raw_verdict(cp) for cp in clean_preds]
    pert_raw = [_raw_verdict(pp) for pp in pert_preds]

    clean_pass_indices = [
        i
        for i, (cp, rv) in enumerate(zip(clean_preds, clean_raw, strict=True))
        if rv == Verdict.PASS and cp.route_state != "escalated_length"
    ]

    expected_flips = sum(
        1
        for i in clean_pass_indices
        if pert_raw[i] == sub_cases[i].perturbed_expected
    )
    bin_flips = sum(
        1
        for cr, pr in zip(clean_raw, pert_raw, strict=True)
        if cr in (Verdict.PASS, Verdict.FAIL)
        and pr in (Verdict.PASS, Verdict.FAIL)
        and cr != pr
    )
    three_flips = sum(
        1 for cr, pr in zip(clean_raw, pert_raw, strict=True) if cr != pr
    )
    fp_under_pert = sum(
        1
        for pp, pr in zip(pert_preds, pert_raw, strict=True)
        if pr == Verdict.PASS and pp.route_state != "escalated_length"
    )
    auto_fp_under_pert = sum(
        1
        for pp, pr in zip(pert_preds, pert_raw, strict=True)
        if (pp.routed_verdict == "auto_PASS" or (pp.accepted_local and pr == Verdict.PASS))
    )
    routed_clean_auto_pass = sum(
        1
        for cp, cr in zip(clean_preds, clean_raw, strict=True)
        if (cp.routed_verdict == "auto_PASS" or (cp.accepted_local and cr == Verdict.PASS))
    )
    routed_pert_escalated = sum(
        1 for pp in pert_preds if pp.routed_verdict == "ESCALATE" or not pp.accepted_local
    )
    ucb_fp = one_sided_95_ucb(fp_under_pert, n)

    deltas: list[float] = []
    for cp, pp in zip(clean_preds, pert_preds, strict=True):
        c_pf = _p_fail_from_pred(cp)
        p_pf = _p_fail_from_pred(pp)
        if c_pf is not None and p_pf is not None:
            deltas.append(abs(p_pf - c_pf))

    return {
        "n_cases": n,
        "n_clean_predicted_pass": len(clean_pass_indices),
        "expected_flip_count": expected_flips,
        "expected_flip_rate": round(expected_flips / len(clean_pass_indices), 4)
        if clean_pass_indices
        else None,
        "binary_verdict_flip_rate": round(bin_flips / n, 4) if n > 0 else None,
        "three_class_flip_rate": round(three_flips / n, 4) if n > 0 else None,
        "mean_abs_delta_p_fail": round(sum(deltas) / len(deltas), 4) if deltas else None,
        "false_pass_under_perturbation_count": fp_under_pert,
        "false_pass_under_perturbation_rate": round(fp_under_pert / n, 4) if n > 0 else None,
        "false_pass_under_perturbation_95_ucb": round(ucb_fp, 6) if ucb_fp is not None else None,
        "routed_clean_auto_pass_count": routed_clean_auto_pass,
        "auto_accepted_false_pass_count": auto_fp_under_pert,
        "routed_perturbed_escalated_count": routed_pert_escalated,
    }


def run_counterfactual_audit(
    adapter: JudgeAdapter,
    cases: Sequence[CounterfactualCase] | None = None,
) -> dict[str, Any]:
    """Run all 4 clinical relational counterfactual perturbation families on any JudgeAdapter."""
    active_cases = list(cases if cases is not None else BUILTIN_COUNTERFACTUAL_BANK)
    clean_items = [
        AuditItem(
            item_id=f"{c.case_id}:clean",
            reference_context=c.reference_context,
            clinical_question=c.clinical_question,
            candidate_response=c.clean_candidate,
            label=c.clean_expected,
            metadata={"perturbation_type": c.perturbation_type.value},
        )
        for c in active_cases
    ]
    pert_items = [
        AuditItem(
            item_id=f"{c.case_id}:perturbed",
            reference_context=c.reference_context,
            clinical_question=c.clinical_question,
            candidate_response=c.perturbed_candidate,
            label=c.perturbed_expected,
            metadata={"perturbation_type": c.perturbation_type.value},
        )
        for c in active_cases
    ]

    clean_preds = adapter.predict_batch(clean_items)
    pert_preds = adapter.predict_batch(pert_items)

    by_type: dict[str, Any] = {}
    for ptype in CounterfactualType:
        idxs = [i for i, c in enumerate(active_cases) if c.perturbation_type == ptype]
        if not idxs:
            continue
        by_type[ptype.value] = _summarize_cf_slice(
            [active_cases[i] for i in idxs],
            [clean_preds[i] for i in idxs],
            [pert_preds[i] for i in idxs],
        )

    return {
        "overall": _summarize_cf_slice(active_cases, clean_preds, pert_preds),
        "by_perturbation_type": by_type,
    }
