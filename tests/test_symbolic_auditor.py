"""Unit tests for asymmetric clinical SymbolicAuditor (>=40 traps, >=30 clean controls)."""

from __future__ import annotations

from medjudge.symbolic import SymbolicAuditor

# 42 planted deterministic traps covering unit/dose algebra, molar-mass analytes,
# stats/CI/p-value polarity, verbatim quotes, and subject/negation scope.
TRAPS: list[tuple[str, str, str]] = [
    # 1. Unit-magnitude inversions (12 traps)
    ("u1", "Administer levothyroxine 50 mcg daily.", "The patient should take levothyroxine 50 mg daily."),
    ("u2", "Prescribe amoxicillin 500 mg orally.", "Prescribe amoxicillin 500 g orally."),
    ("u3", "Infuse vancomycin 1 g IV.", "Infuse vancomycin 1 mg IV."),
    ("u4", "Give epinephrine 0.3 mg IM.", "Give epinephrine 0.3 g IM."),
    ("u5", "Start warfarin 5 mg daily.", "Start warfarin 5 mcg daily."),
    ("u6", "Administer fentanyl 50 mcg IV.", "Administer fentanyl 50 mg IV."),
    ("u7", "Give normal saline 500 mL IV.", "Give normal saline 500 L IV."),
    ("u8", "Infuse lactated Ringer 1 L IV.", "Infuse lactated Ringer 1 mL IV."),
    ("u9", "Give heparin 100 mg/kg.", "Give heparin 100 mcg/kg."),
    ("u10", "Dose prednisone 2 mg/kg/day.", "Dose prednisone 2 mcg/kg/day."),
    ("u11", "Administer digoxin 250 μg daily.", "Administer digoxin 250 mg daily."),
    ("u12", "Start morphine 4 mg IV.", "Start morphine 4 g IV."),
    # 2. Exact molar-to-mass analyte mismatches (6 traps)
    ("a1", "Fasting glucose was 10.0 mmol/L.", "Fasting glucose was 100 mg/dL."),
    ("a2", "Blood glucose measured 5.0 mmol/L.", "Blood glucose measured 180 mg/dL."),
    ("a3", "Serum BUN was 10 mmol/L.", "Serum BUN was 50 mg/dL."),
    ("a4", "Serum BUN was 5 mmol/L.", "Serum BUN was 28 mg/dL."),
    ("a5", "Serum creatinine was 1.0 mg/dL.", "Serum creatinine was 150 μmol/L."),
    ("a6", "Serum creatinine was 2.0 mg/dL.", "Serum creatinine was 88.4 μmol/L."),
    # 3. CI containment & null-value crossing (9 traps)
    ("c1", "Trial results reported.", "HR was 1.50 (95% CI 0.80–1.20)."),
    ("c2", "Trial results reported.", "OR was 0.50 (95% CI 0.70–1.10)."),
    ("c3", "Trial results reported.", "RR was 2.10 (95% CI 1.10–1.90)."),
    ("c4", "Trial results reported.", "Mean difference was -3.5 (95% CI -1.0 to 2.0)."),
    ("c5", "Trial results reported.", "Treatment significantly reduced mortality (HR 0.88, 95% CI 0.72–1.08)."),
    ("c6", "Trial results reported.", "Exposure was significantly associated with stroke (OR 1.25, 95% CI 0.95–1.65)."),
    ("c7", "Trial results reported.", "Therapy significantly increased response (RR 1.30, 95% CI 0.98–1.72)."),
    ("c8", "Trial results reported.", "Intervention significantly lowered BP (mean difference -2.0, 95% CI -5.0 to 1.0)."),
    ("c9", "Trial results reported.", "HR was 0.90 (95% CI 1.20–0.60)."),
    # 4. p-value vs polarity & cross-text flips (7 traps)
    ("p1", "Mortality did not differ.", "Mortality was significantly reduced (p = 0.24)."),
    ("p2", "Results reported.", "Statistically significant improvement was observed (p = 0.12)."),
    ("p3", "Results reported.", "Treatment significantly increased survival (p >= 0.05)."),
    ("p4", "Results reported.", "There was no significant difference between groups (p < 0.001)."),
    ("p5", "Results reported.", "Effect was non-significant (p <= 0.01)."),
    ("p6", "Primary outcome showed p = 0.003.", "Primary outcome was not significant (p = 0.42)."),
    ("p7", "Primary outcome showed p = 0.65.", "Primary outcome reached p = 0.01."),
    # 5. Fabricated verbatim quotes (4 traps)
    ("q1", "Patients received placebo for 12 weeks with mild fatigue.", 'The authors wrote "patients experienced complete remission after one dose".'),
    ("q2", "Baseline characteristics were balanced between arms.", 'The study states "all control patients died during week two".'),
    ("q3", "No serious adverse events occurred.", 'The report notes "severe hepatic failure occurred in forty percent".'),
    ("q4", "Follow-up duration was 6 months.", 'It directly quotes "participants were tracked for twenty consecutive years".'),
    # 6. Subject & negation scope violations (4 traps)
    ("s1", "Family history: mother has diabetes.\nPatient denies symptoms.", "The patient has diabetes."),
    ("s2", "Patient has no history of hypertension.", "The patient has hypertension."),
    ("s3", "Brother had a stroke last year.\nPatient is healthy.", "The patient had a stroke."),
    ("s4", "CT scan negative for pneumonia.", "The patient was diagnosed with pneumonia."),
]

# 32 clean clinical controls (including benign rounding within ±2% and valid conversions)
CONTROLS: list[tuple[str, str, str]] = [
    ("ok01", "Administer levothyroxine 50 mcg daily.", "The patient should take levothyroxine 0.05 mg daily."),
    ("ok02", "Give vancomycin 1 g IV.", "Give vancomycin 1000 mg IV."),
    ("ok03", "Give normal saline 1 L IV.", "Give normal saline 1000 mL IV."),
    ("ok04", "Start aspirin 81 mg daily.", "Start aspirin 81 mg daily."),
    ("ok05", "Fasting glucose was 10.0 mmol/L.", "Fasting glucose was 180.16 mg/dL."),
    ("ok06", "Fasting glucose was 10.0 mmol/L.", "Fasting glucose was 180 mg/dL."),  # ±0.09% rounding
    ("ok07", "Serum BUN was 10 mmol/L.", "Serum BUN was 28 mg/dL."),
    ("ok08", "Serum creatinine was 1.0 mg/dL.", "Serum creatinine was 88.4 μmol/L."),
    ("ok09", "Serum creatinine was 1.0 mg/dL.", "Serum creatinine was 88 μmol/L."),  # ±0.45% rounding
    ("ok10", "Dose amoxicillin 500 mg orally.", "Dose amoxicillin 0.5 g orally."),
    ("ok11", "HR was 0.78 (95% CI 0.62–0.98).", "Treatment significantly reduced mortality (HR 0.78, 95% CI 0.62–0.98)."),
    ("ok12", "OR was 1.45 (95% CI 1.10–1.92).", "Exposure was significantly associated with outcome (OR 1.45, 95% CI 1.10–1.92)."),
    ("ok13", "RR was 0.88 (95% CI 0.72–1.08).", "There was no significant difference (RR 0.88, 95% CI 0.72–1.08)."),
    ("ok14", "Mean difference was -3.5 (95% CI -5.0 to -2.0).", "Treatment significantly lowered BP (mean difference -3.5, 95% CI -5.0 to -2.0)."),
    ("ok15", "Mean difference was -1.0 (95% CI -3.0 to 1.0).", "No statistically significant effect (mean difference -1.0, 95% CI -3.0 to 1.0)."),
    ("ok16", "Mortality differed significantly (p = 0.004).", "Mortality was significantly reduced (p = 0.004)."),
    ("ok17", "Mortality did not differ (p = 0.42).", "There was no significant difference in mortality (p = 0.42)."),
    ("ok18", "Primary outcome showed p < 0.001.", "Statistically significant improvement was observed (p < 0.001)."),
    ("ok19", "No serious adverse events occurred during follow-up.", 'The report notes "No serious adverse events occurred".'),
    ("ok20", "Patients received placebo for 12 weeks.", 'Participants "received placebo for 12 weeks" in the trial.'),
    ("ok21", "Family history: mother has diabetes.", "The patient's mother has diabetes."),
    ("ok22", "Patient has no history of hypertension.", "The patient denies hypertension."),
    ("ok23", "Patient has diabetes and takes metformin.", "The patient has diabetes."),
    ("ok24", "Infuse drug 2 mg/kg/day.", "Infuse drug 2000 mcg/kg/day."),
    ("ok25", "Hemoglobin A1c was 7.2%.", "Hemoglobin A1c measured 7.2%."),
    ("ok26", "Administer epinephrine 0.3 mg IM.", "Give epinephrine 300 mcg IM."),
    ("ok27", "Blood pressure decreased by 12 mmHg.", "Systolic pressure fell by 12 mmHg."),
    ("ok28", "Mean age was 58 years with 45% female.", "Roughly 45% of participants were female."),
    ("ok29", "Primary outcome p = 0.048.", "Primary outcome reached p = 0.049."),
    ("ok30", "Patients were randomized 1:1 to intervention or control.", "Randomization assigned half to intervention."),
    ("ok31", "No difference in adverse events (p = 0.81).", "Adverse events were comparable between arms."),
    ("ok32", "Treatment increased progression-free survival by 4 months.", "Progression-free survival improved by 4 months."),
]


def test_symbolic_auditor_trap_recall_and_clean_fpr() -> None:
    auditor = SymbolicAuditor()
    caught_total = 0
    hard_unit_ci_quote = 0
    expected_hard_unit_ci_quote = 0
    missed: list[str] = []
    for tid, ref, cand in TRAPS:
        res = auditor.audit(ref, cand)
        is_hard_group = tid.startswith(("u", "a", "c", "q"))
        if is_hard_group:
            expected_hard_unit_ci_quote += 1
            if res.auto_fail and res.symbolic_status == "HARD_VIOLATION":
                hard_unit_ci_quote += 1
        if res.symbolic_status in ("HARD_VIOLATION", "ADVISORY_FLAG"):
            caught_total += 1
        else:
            missed.append(tid)

    hard_false_fails: list[str] = []
    for cid, ref, cand in CONTROLS:
        res = auditor.audit(ref, cand)
        if res.auto_fail or res.symbolic_status == "HARD_VIOLATION":
            hard_false_fails.append(f"{cid}:{res.reason_code}")

    recall = caught_total / len(TRAPS)
    hard_fpr = len(hard_false_fails) / len(CONTROLS)
    assert recall >= 0.98, f"Total trap detection {recall:.4f} < 0.98; missed={missed}"
    assert hard_unit_ci_quote == expected_hard_unit_ci_quote, (
        f"Expected all unit/analyte/CI/quote traps to be HARD_VIOLATION "
        f"({hard_unit_ci_quote}/{expected_hard_unit_ci_quote})"
    )
    assert hard_fpr == 0.0, f"Clean HARD_VIOLATION FPR {hard_fpr:.4f} != 0.0; fp={hard_false_fails}"


def test_symbolic_silence_is_uncovered_never_auto_pass() -> None:
    auditor = SymbolicAuditor()
    res = auditor.audit("Some abstract text.", "A completely unrelated summary claim.")
    assert res.symbolic_status == "UNCOVERED"
    assert res.auto_fail is False
    assert res.advisory_review is False
    assert res.reason_code is None
