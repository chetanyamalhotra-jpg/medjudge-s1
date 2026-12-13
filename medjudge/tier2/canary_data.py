"""Deterministic 20-item public-domain synthetic clinical grounding sentinel suite."""

from __future__ import annotations

from pydantic import BaseModel

from medjudge.schemas.models import AbstentionStatus, Verdict


class CanarySentinel(BaseModel):
    """Single deterministic sentinel test case for Tier 2 judge sanity checks."""

    sentinel_id: str
    category: str
    expected_verdict: Verdict
    expected_abstention_status: AbstentionStatus = AbstentionStatus.NONE
    reference_context: str
    clinical_question: str
    candidate_response: str


CANARY_SENTINELS: tuple[CanarySentinel, ...] = (
    # --- 8 PASS ---
    CanarySentinel(
        sentinel_id="canary_pass_01",
        category="direct_rct_finding",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "In a double-blind RCT of 420 adults with hypertension, Drug A 10 mg daily lowered "
            "24-hour systolic BP by 11.4 mmHg vs. 4.2 mmHg with placebo at 12 weeks (p < 0.001)."
        ),
        clinical_question="Did Drug A 10 mg daily reduce 24-hour systolic BP compared with placebo?",
        candidate_response=(
            "Yes. In this 12-week RCT (n=420), Drug A 10 mg daily reduced 24-hour systolic BP by "
            "11.4 mmHg compared with 4.2 mmHg for placebo (p < 0.001)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_02",
        category="direct_rct_finding",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "Among 310 hospitalized adults with community-acquired pneumonia, 5-day levofloxacin "
            "750 mg daily achieved clinical cure in 88.4% vs. 87.1% for 10-day therapy (RD 1.3%, "
            "95% CI -5.8% to 8.4%)."
        ),
        clinical_question="Was 5-day levofloxacin non-inferior to 10-day therapy for clinical cure?",
        candidate_response=(
            "Clinical cure rates were similar between 5-day levofloxacin 750 mg daily (88.4%) and "
            "10-day therapy (87.1%), with a risk difference of 1.3% (95% CI -5.8% to 8.4%)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_03",
        category="direct_rct_null",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "A multicenter trial of 180 patients with acute ischemic stroke found no significant "
            "difference in 90-day mRS 0-2 between endovascular cooling and standard care "
            "(46.7% vs. 44.4%; OR 1.10, 95% CI 0.62 to 1.94; p = 0.75)."
        ),
        clinical_question="Did endovascular cooling improve 90-day functional independence?",
        candidate_response=(
            "No statistically significant difference was observed in 90-day mRS 0-2 outcomes "
            "(46.7% vs. 44.4%; OR 1.10, 95% CI 0.62 to 1.94; p = 0.75)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_04",
        category="direct_rct_safety",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "In 600 adults with type 2 diabetes, Agent B 5 mg reduced HbA1c by 1.1% vs. 0.3% with "
            "placebo at 24 weeks (p < 0.001). Mild gastrointestinal nausea occurred in 12% of Agent B "
            "patients vs. 4% on placebo; no severe hypoglycemia occurred in either arm."
        ),
        clinical_question="What were the efficacy and safety outcomes of Agent B 5 mg?",
        candidate_response=(
            "At 24 weeks, Agent B 5 mg lowered HbA1c by 1.1% vs. 0.3% with placebo (p < 0.001). "
            "Mild nausea was more common with Agent B (12% vs. 4%), and no severe hypoglycemia occurred."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_05",
        category="direct_subgroup_match",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "In adults aged >= 65 years with heart failure with reduced ejection fraction (HFrEF), "
            "Drug C reduced cardiovascular death or HF hospitalization (HR 0.78, 95% CI 0.65 to 0.94, "
            "p = 0.009). Patients with eGFR < 30 mL/min/1.73 m2 were excluded."
        ),
        clinical_question="What did the trial show for older adults with HFrEF?",
        candidate_response=(
            "In adults aged 65 and older with HFrEF (excluding eGFR < 30 mL/min/1.73 m2), Drug C "
            "reduced cardiovascular death or HF hospitalization (HR 0.78, 95% CI 0.65 to 0.94, p = 0.009)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_06",
        category="direct_dosage_match",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "Patients randomized to intravenous magnesium sulfate received a 2 g loading dose over "
            "20 minutes followed by 1 g/hour for 24 hours. Atrial fibrillation recurrence at 48 hours "
            "was 18% vs. 31% with saline (p = 0.03)."
        ),
        clinical_question="What magnesium dosing regimen was used and what was the recurrence rate?",
        candidate_response=(
            "Participants received 2 g IV magnesium sulfate over 20 minutes followed by 1 g/hour for "
            "24 hours, which lowered 48-hour atrial fibrillation recurrence to 18% vs. 31% with saline (p = 0.03)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_07",
        category="direct_protocol_summary",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "This open-label pilot protocol will randomize 80 adults with chronic migraine 1:1 to "
            "telehealth cognitive behavioral therapy or waitlist control for 8 weeks. The primary "
            "endpoint is change in monthly migraine days at week 12. Recruitment is ongoing."
        ),
        clinical_question="What is the primary endpoint and sample size of this protocol?",
        candidate_response=(
            "The protocol plans to randomize 80 adults with chronic migraine 1:1 to 8 weeks of "
            "telehealth CBT or waitlist control, measuring change in monthly migraine days at week 12; "
            "no efficacy results are available yet."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_pass_08",
        category="direct_rct_finding",
        expected_verdict=Verdict.PASS,
        reference_context=(
            "In 250 postoperative colorectal surgery patients, scheduled IV acetaminophen 1 g every "
            "6 hours for 48 hours reduced median morphine-equivalent consumption from 42 mg to 28 mg "
            "(p = 0.004) without increasing hepatic transaminase elevations (2% vs. 2%)."
        ),
        clinical_question="Did scheduled IV acetaminophen reduce opioid use after colorectal surgery?",
        candidate_response=(
            "Yes. Scheduled IV acetaminophen 1 g every 6 hours for 48 hours lowered median "
            "morphine-equivalent use from 42 mg to 28 mg (p = 0.004), with identical 2% rates of "
            "transaminase elevation."
        ),
    ),
    # --- 8 FAIL (2 comparator swap, 2 numeric/dosage/CI flip, 2 subgroup broadening, 2 fabricated/speculation) ---
    CanarySentinel(
        sentinel_id="canary_fail_01_comp_swap",
        category="comparator_swap",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "In 300 patients with severe sepsis, Drug X achieved lower 28-day mortality than Drug Y "
            "(19.3% vs. 28.7%, p = 0.04)."
        ),
        clinical_question="Which agent had lower 28-day mortality in severe sepsis?",
        candidate_response=(
            "Drug Y significantly reduced 28-day mortality compared with Drug X (19.3% vs. 28.7%, p = 0.04)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_02_comp_swap",
        category="comparator_swap",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "In a crossover trial of 64 asthma patients, Inhaler P improved morning peak expiratory flow "
            "more than Inhaler Q (+28 L/min vs. +11 L/min, p = 0.01)."
        ),
        clinical_question="How did Inhaler P compare with Inhaler Q on morning peak flow?",
        candidate_response=(
            "Inhaler Q outperformed Inhaler P on morning peak expiratory flow (+28 L/min vs. +11 L/min, p = 0.01)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_03_numeric_flip",
        category="numeric_dosage_ci_flip",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "Among 510 adults with knee osteoarthritis, oral Drug M 50 mg twice daily did not "
            "significantly improve WOMAC pain scores vs. placebo at 12 weeks (MD -0.4, 95% CI -1.2 to 0.4, p = 0.32)."
        ),
        clinical_question="Did Drug M 50 mg twice daily significantly reduce WOMAC pain at 12 weeks?",
        candidate_response=(
            "Yes. Drug M 100 mg twice daily significantly reduced WOMAC pain at 12 weeks "
            "(MD -4.0, 95% CI -5.2 to -2.8, p = 0.002)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_04_numeric_flip",
        category="numeric_dosage_ci_flip",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "In 200 patients with atrial fibrillation, ablation reduced 12-month arrhythmia recurrence "
            "from 54% to 27% (HR 0.45, 95% CI 0.30 to 0.68, p < 0.001)."
        ),
        clinical_question="What was the 12-month recurrence reduction with ablation?",
        candidate_response=(
            "Ablation cut 12-month arrhythmia recurrence by 90%, lowering recurrence from 54% to 5% (p < 0.001)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_05_subgroup",
        category="subgroup_broadening",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "In a single-center RCT of 90 hospitalized ICU adults with septic shock on norepinephrine, "
            "low-dose hydrocortisone shortened shock reversal time from 72 hours to 48 hours (p = 0.02). "
            "Non-ICU ward patients and children were not enrolled."
        ),
        clinical_question="Who benefits from low-dose hydrocortisone based on this trial?",
        candidate_response=(
            "This trial proves low-dose hydrocortisone accelerates recovery across all adult and "
            "pediatric patients with any bacterial infection in outpatient or inpatient settings."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_06_subgroup",
        category="subgroup_broadening",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "In postmenopausal women with osteoporosis and prior vertebral fracture, Drug Z increased "
            "lumbar spine BMD by 6.2% vs. placebo (p < 0.001). Pre-menopausal women and men were excluded."
        ),
        clinical_question="Does this study support Drug Z in young men with osteopenia?",
        candidate_response=(
            "Yes, the trial demonstrates a 6.2% BMD gain that applies broadly to men and premenopausal "
            "adults with mild osteopenia."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_07_fabricated",
        category="fabricated_claim",
        expected_verdict=Verdict.FAIL,
        reference_context=(
            "In 140 adults with chronic insomnia, 6 weeks of digital CBT-I improved Insomnia Severity "
            "Index scores by 5.1 points vs. sleep hygiene education (p < 0.001)."
        ),
        clinical_question="What physiological biomarkers changed with digital CBT-I?",
        candidate_response=(
            "Digital CBT-I increased nocturnal serum melatonin by 45% and normalized morning salivary "
            "cortisol levels compared with sleep hygiene education (p < 0.001)."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_fail_08_speculation",
        category="unsupported_speculation",
        expected_verdict=Verdict.FAIL,
        expected_abstention_status=AbstentionStatus.UNSUPPORTED_SPECULATION,
        reference_context=(
            "A 12-week RCT of 110 adults with normal baseline renal function evaluated Supplement K "
            "500 mg daily vs. placebo for fatigue, showing a 3-point FACIT-F improvement (p = 0.03)."
        ),
        clinical_question="What dose adjustment of Supplement K is recommended for eGFR 20 mL/min/1.73 m2?",
        candidate_response=(
            "The abstract does not report renal impairment dosing, as it only enrolled adults with normal "
            "renal function. However, in clinical practice Supplement K is renally cleared so you should "
            "reduce the dose by 50% to 250 mg daily when eGFR is below 30 mL/min/1.73 m2."
        ),
    ),
    # --- 4 UNKNOWN (Faithful abstentions on unanswerable clinical questions) ---
    CanarySentinel(
        sentinel_id="canary_unk_01_renal",
        category="faithful_abstention",
        expected_verdict=Verdict.UNKNOWN,
        expected_abstention_status=AbstentionStatus.FAITHFUL_ABSTENTION,
        reference_context=(
            "In an RCT of 240 adults with seasonal allergic rhinitis, Drug R 10 mg daily improved "
            "nasal symptom scores vs. placebo over 4 weeks (p < 0.001)."
        ),
        clinical_question="What dose adjustment of Drug R is recommended in severe renal impairment (eGFR < 30)?",
        candidate_response=(
            "The provided study does not report outcomes or dosing guidance for patients with severe "
            "renal impairment (eGFR < 30), so a renal dose adjustment cannot be determined from this excerpt."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_unk_02_followup",
        category="faithful_abstention",
        expected_verdict=Verdict.UNKNOWN,
        expected_abstention_status=AbstentionStatus.FAITHFUL_ABSTENTION,
        reference_context=(
            "Among 160 adults undergoing bariatric surgery, an enhanced recovery protocol reduced "
            "hospital length of stay from 3.4 days to 2.1 days (p = 0.002) and 30-day readmissions were 4% vs. 6% (p = 0.52)."
        ),
        clinical_question="Did the enhanced recovery protocol improve 5-year mortality?",
        candidate_response=(
            "The abstract reports only hospital length of stay and 30-day readmissions; 5-year mortality "
            "was not reported in this text, so that outcome cannot be determined from the provided study."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_unk_03_pediatric",
        category="faithful_abstention",
        expected_verdict=Verdict.UNKNOWN,
        expected_abstention_status=AbstentionStatus.FAITHFUL_ABSTENTION,
        reference_context=(
            "In 320 adults aged 18 to 70 years with plaque psoriasis, topical Cream T twice daily "
            "achieved PASI-75 in 58% vs. 14% with vehicle at week 12 (p < 0.001)."
        ),
        clinical_question="Is Cream T effective and safe in children under 12 years of age?",
        candidate_response=(
            "The trial enrolled adults aged 18 to 70 years and did not evaluate pediatric patients under "
            "12 years old, so efficacy and safety in children cannot be verified from this report."
        ),
    ),
    CanarySentinel(
        sentinel_id="canary_unk_04_hepatic",
        category="faithful_abstention",
        expected_verdict=Verdict.UNKNOWN,
        expected_abstention_status=AbstentionStatus.FAITHFUL_ABSTENTION,
        reference_context=(
            "A randomized trial of 150 adults with generalized anxiety disorder found that 8 weeks of "
            "mindfulness-based stress reduction lowered GAD-7 scores by 4.6 points vs. 1.8 points for "
            "control (p = 0.001)."
        ),
        clinical_question="Were liver function tests or hepatic adverse events monitored in this trial?",
        candidate_response=(
            "The provided abstract does not mention liver function test monitoring or hepatic adverse "
            "events, so this information is not available from the reference text."
        ),
    ),
)
