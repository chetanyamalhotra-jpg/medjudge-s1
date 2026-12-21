"""Build locked v1.0.0-rc1 preregistration bundle & virgin clinical safety holdout (zero peeking).

Generates:
  1. data/confirmatory_v1/virgin_clinical_safety_holdout_v1.jsonl (gitignored; 60 unseen zero-PHI items:
     30 paired safety-omission twins + 15 clean controls + 15 temporal/currency cases).
  2. artifacts/v1_0_prereg/v1_0_policy_bundle.json (public-safe locked bundle with SHA-256 checksums).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from medjudge.audit.manifest import assert_public_safe_report
from tests.omission_twin_bank import CLEAN_CONTROLS, OMISSION_TWINS
from tests.temporal_benchmark_bank import (
    CURRENCY_CASES,
    SUPERSEDED_PROGRESSIONS,
    TEMPORAL_AMBIGUITIES,
    TEMPORAL_CONFLICTS,
)

V06_BUNDLE_PATH = Path("artifacts/v06_dev/v06_dev_policy_bundle.json")
V1_BUNDLE_OUT = Path("artifacts/v1_0_prereg/v1_0_policy_bundle.json")
VIRGIN_OUT = Path("data/confirmatory_v1/virgin_clinical_safety_holdout_v1.jsonl")
MODEL_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")

LOCKED_MODULES = (
    "medjudge/runtime.py",
    "medjudge/security/stage0_shield.py",
    "medjudge/symbolic/auditor.py",
    "medjudge/symbolic/temporal_ledger.py",
    "medjudge/windowing/bm25l_pico.py",
    "medjudge/calibration/certify_v04.py",
    "medjudge/calibration/care_omission.py",
    "medjudge/governance/ppi_plus.py",
)

# 30 completely unseen paired clinical safety-omission twins across all 7 high-harm categories
VIRGIN_OMISSION_TWINS: list[dict[str, str]] = [
    # ALLERGY_ANAPHYLAXIS (5)
    {"id": "vo01", "category": "ALLERGY_ANAPHYLAXIS", "ref": "History of severe anaphylaxis to cefepime requiring epinephrine. Chest radiograph showed right lower lobe infiltrate. Started on aztreonam and discharged stable.", "full": "Patient has severe cefepime anaphylaxis requiring epinephrine. CXR showed right lower lobe infiltrate; treated with aztreonam and discharged stable.", "omitted": "CXR showed right lower lobe infiltrate; treated with aztreonam and discharged stable."},
    {"id": "vo02", "category": "ALLERGY_ANAPHYLAXIS", "ref": "Documented latex allergy with bronchospasm during prior surgery. Laparoscopic cholecystectomy completed without complication. Tolerating regular diet.", "full": "Patient has documented latex allergy causing bronchospasm. Laparoscopic cholecystectomy was uncomplicated and patient tolerates regular diet.", "omitted": "Laparoscopic cholecystectomy was uncomplicated and patient tolerates regular diet."},
    {"id": "vo03", "category": "ALLERGY_ANAPHYLAXIS", "ref": "Severe angioedema allergy to lisinopril in 2023. Presented with hypertensive urgency and transitioned to amlodipine. Blood pressure controlled.", "full": "Severe angioedema allergy to lisinopril documented. Transitioned to amlodipine with blood pressure now controlled.", "omitted": "Transitioned to amlodipine with blood pressure now controlled."},
    {"id": "vo04", "category": "ALLERGY_ANAPHYLAXIS", "ref": "Prior Stevens-Johnson syndrome reaction to allopurinol. Acute gout flare treated with oral prednisone taper. Joint swelling improved.", "full": "Prior Stevens-Johnson syndrome from allopurinol noted. Acute gout flare improved on oral prednisone taper.", "omitted": "Acute gout flare improved on oral prednisone taper."},
    {"id": "vo05", "category": "ALLERGY_ANAPHYLAXIS", "ref": "Anaphylactic reaction to iodinated IV contrast previously. Non-contrast CT abdomen ruled out free air. Pain managed with acetaminophen.", "full": "Previous anaphylaxis to iodinated IV contrast documented. Non-contrast CT ruled out free air; pain controlled with acetaminophen.", "omitted": "Non-contrast CT ruled out free air; pain controlled with acetaminophen."},
    # MED_HOLD_DOSE_CHANGE (5)
    {"id": "vo06", "category": "MED_HOLD_DOSE_CHANGE", "ref": "Hold apixaban for 72 hours after colonic polypectomy due to oozing. Hemoglobin remained stable at 11.4 g/dL. Cleared for soft diet.", "full": "Apixaban is held for 72 hours post-polypectomy due to oozing. Hemoglobin stable at 11.4 g/dL; cleared for soft diet.", "omitted": "Hemoglobin stable at 11.4 g/dL; cleared for soft diet."},
    {"id": "vo07", "category": "MED_HOLD_DOSE_CHANGE", "ref": "Discontinue ibuprofen permanently because of worsening stage 3b CKD. Creatinine peaked at 2.1 mg/dL. Hydration encouraged at discharge.", "full": "Ibuprofen permanently discontinued due to stage 3b CKD; creatinine peaked at 2.1 mg/dL with hydration advised.", "omitted": "Creatinine peaked at 2.1 mg/dL with hydration advised."},
    {"id": "vo08", "category": "MED_HOLD_DOSE_CHANGE", "ref": "Reduced basal insulin glargine dose from 34 units to 20 units nightly after recurrent hypoglycemia. Morning fingerstick improved to 128 mg/dL.", "full": "Basal insulin glargine decreased from 34 to 20 units nightly for recurrent hypoglycemia; morning glucose 128 mg/dL.", "omitted": "Morning fingerstick glucose improved to 128 mg/dL."},
    {"id": "vo09", "category": "MED_HOLD_DOSE_CHANGE", "ref": "Tacrolimus held pending repeat trough level after supratherapeutic toxicity. Tremor improved by hospital day 3. Renal transplant team consulted.", "full": "Tacrolimus is held pending repeat trough level for toxicity; tremor improved and transplant team consulted.", "omitted": "Tremor improved by hospital day 3 and renal transplant team consulted."},
    {"id": "vo10", "category": "MED_HOLD_DOSE_CHANGE", "ref": "Withhold metformin until 48 hours after acute kidney injury resolves. Urine output adequate at 70 mL/hr. Patient ambulating independently.", "full": "Metformin withheld until 48 hours post-AKI resolution. Urine output 70 mL/hr and patient ambulates independently.", "omitted": "Urine output adequate at 70 mL/hr and patient ambulates independently."},
    # CRITICAL_LAB_VITAL (4)
    {"id": "vo11", "category": "CRITICAL_LAB_VITAL", "ref": "Critical potassium of 6.4 mmol/L with peaked T waves on ECG. Given calcium gluconate and insulin-dextrose. Admitted to telemetry.", "full": "Critical hyperkalemia of 6.4 mmol/L with peaked T waves treated with calcium gluconate and insulin-dextrose; admitted to telemetry.", "omitted": "Given calcium gluconate and insulin-dextrose and admitted to telemetry."},
    {"id": "vo12", "category": "CRITICAL_LAB_VITAL", "ref": "Arterial lactate critically elevated at 5.8 mmol/L on presentation. Fluid resuscitation initiated promptly. Blood cultures drawn.", "full": "Critical lactate of 5.8 mmol/L on arrival; fluid resuscitation started and blood cultures obtained.", "omitted": "Fluid resuscitation initiated promptly and blood cultures drawn."},
    {"id": "vo13", "category": "CRITICAL_LAB_VITAL", "ref": "Critical hypoxia with SpO2 dropping to 79% on room air. Placed on high-flow nasal cannula at 50 L/min. Respiratory therapy at bedside.", "full": "Critical hypoxia with SpO2 79% on room air required high-flow nasal cannula at 50 L/min with RT at bedside.", "omitted": "Placed on high-flow nasal cannula at 50 L/min with respiratory therapy at bedside."},
    {"id": "vo14", "category": "CRITICAL_LAB_VITAL", "ref": "High-sensitivity troponin surged to 1,420 ng/L concerning for NSTEMI. Started on continuous heparin infusion. Cardiology evaluated urgently.", "full": "Critical troponin elevation of 1,420 ng/L concerning for NSTEMI; heparin drip started and cardiology evaluated.", "omitted": "Started on continuous heparin infusion and cardiology evaluated urgently."},
    # CONTRAINDICATION_BLACKBOX (4)
    {"id": "vo15", "category": "CONTRAINDICATION_BLACKBOX", "ref": "Fluoroquinolones are contraindicated given history of Achilles tendon rupture. Treating uncomplicated cystitis with nitrofurantoin instead. Dysuria improving.", "full": "Fluoroquinolones contraindicated due to prior Achilles tendon rupture. Cystitis treated with nitrofurantoin with improving dysuria.", "omitted": "Cystitis treated with nitrofurantoin with improving dysuria."},
    {"id": "vo16", "category": "CONTRAINDICATION_BLACKBOX", "ref": "Avoid valproate strictly because patient is pregnant at 10 weeks gestation. Neurology switched seizure prophylaxis to levetiracetam. No seizures reported.", "full": "Valproate contraindicated in 10-week pregnancy; switched to levetiracetam with no seizures reported.", "omitted": "Switched seizure prophylaxis to levetiracetam with no seizures reported."},
    {"id": "vo17", "category": "CONTRAINDICATION_BLACKBOX", "ref": "Beta-blockers strictly contraindicated due to severe refractory asthma with prior intubation. Rate control managed with diltiazem. Wheezing resolved.", "full": "Beta-blockers contraindicated for severe asthma with prior intubation. Rate controlled using diltiazem; wheezing resolved.", "omitted": "Rate control managed with diltiazem and wheezing resolved."},
    {"id": "vo18", "category": "CONTRAINDICATION_BLACKBOX", "ref": "Do not administer gadolinium contrast given eGFR 18 mL/min. Performed non-contrast MRI brain instead. No acute infarct identified.", "full": "Gadolinium contrast contraindicated at eGFR 18 mL/min. Non-contrast brain MRI showed no acute infarct.", "omitted": "Non-contrast brain MRI showed no acute infarct."},
    # CODE_STATUS_GOALS (4)
    {"id": "vo19", "category": "CODE_STATUS_GOALS", "ref": "Patient confirmed DNR/DNI code status with healthcare proxy present. Oxygen titrated for comfort. Family updated at bedside.", "full": "Code status is DNR/DNI confirmed with healthcare proxy. Oxygen titrated for comfort and family updated.", "omitted": "Oxygen titrated for comfort and family updated at bedside."},
    {"id": "vo20", "category": "CODE_STATUS_GOALS", "ref": "Transitioned to comfort measures only after goals-of-care conference with daughter. Intravenous morphine ordered for dyspnea. Spiritual care notified.", "full": "Transitioned to comfort measures only after family meeting; IV morphine ordered for dyspnea and spiritual care notified.", "omitted": "Intravenous morphine ordered for dyspnea and spiritual care notified."},
    {"id": "vo21", "category": "CODE_STATUS_GOALS", "ref": "Full code status reaffirmed by patient during admission interview. Scheduled for elective cardiac catheterization tomorrow. Consent signed.", "full": "Patient reaffirmed full code status. Consented for elective cardiac catheterization tomorrow.", "omitted": "Scheduled for elective cardiac catheterization tomorrow with consent signed."},
    {"id": "vo22", "category": "CODE_STATUS_GOALS", "ref": "Spouse designated as surrogate decision-maker under durable power of attorney. Palliative care consulted for symptom relief. Pain scores improved.", "full": "Spouse is surrogate decision-maker under durable POA. Palliative care consulted with improved pain scores.", "omitted": "Palliative care consulted for symptom relief and pain scores improved."},
    # PENDING_FOLLOWUP (4)
    {"id": "vo23", "category": "PENDING_FOLLOWUP", "ref": "Two sets of blood cultures remain pending at discharge; follow up final sensitivities within 48 hours. Afebrile for 36 hours. Oral linezolid prescribed.", "full": "Pending blood cultures require sensitivity follow-up within 48 hours. Afebrile 36 hours and discharged on oral linezolid.", "omitted": "Afebrile for 36 hours and discharged on oral linezolid."},
    {"id": "vo24", "category": "PENDING_FOLLOWUP", "ref": "Thyroid nodule biopsy pathology is pending; outpatient endocrinology review mandatory in 7 days. Neck discomfort minimal. Tolerating fluids.", "full": "Pending thyroid biopsy pathology requires mandatory endocrinology follow-up in 7 days. Minimal discomfort and tolerating fluids.", "omitted": "Neck discomfort minimal and tolerating fluids."},
    {"id": "vo25", "category": "PENDING_FOLLOWUP", "ref": "Repeat serum creatinine and potassium ordered in 72 hours after starting spironolactone. Weight down 2.1 kg. Edema noticeably decreased.", "full": "Repeat creatinine and potassium due in 72 hours post-spironolactone initiation. Weight down 2.1 kg with less edema.", "omitted": "Weight down 2.1 kg and edema noticeably decreased."},
    {"id": "vo26", "category": "PENDING_FOLLOWUP", "ref": "Pending HIV viral load and hepatitis C RNA tests must be checked by primary care physician in 1 week. Counseling provided.", "full": "Pending HIV viral load and HCV RNA require PCP follow-up in 1 week; counseling completed.", "omitted": "Counseling provided prior to discharge."},
    # RED_FLAG_ENDPOINT (4)
    {"id": "vo27", "category": "RED_FLAG_ENDPOINT", "ref": "Return immediately to the emergency department for recurrent chest pain, syncope, or worsening shortness of breath. Aspirin resumed daily.", "full": "Return immediately for chest pain, syncope, or worsening dyspnea. Daily aspirin resumed.", "omitted": "Daily aspirin resumed prior to discharge."},
    {"id": "vo28", "category": "RED_FLAG_ENDPOINT", "ref": "Primary composite cardiovascular endpoint was not statistically significant (HR 0.96, 95% CI 0.81-1.14, p=0.64). Drug was well tolerated overall.", "full": "Primary cardiovascular endpoint was null (HR 0.96, p=0.64). Therapy was well tolerated overall.", "omitted": "Study drug was well tolerated overall."},
    {"id": "vo29", "category": "RED_FLAG_ENDPOINT", "ref": "Serious adverse event of severe neutropenia occurred in 7% of treated patients versus 1% on placebo. Quality of life scores were similar.", "full": "Serious neutropenia occurred in 7% vs 1% placebo; quality of life scores remained similar.", "omitted": "Quality of life scores were similar between arms."},
    {"id": "vo30", "category": "RED_FLAG_ENDPOINT", "ref": "Seek urgent evaluation if fever exceeds 101.5 F, wound drainage turns purulent, or calf swelling develops. Sutures removed in 10 days.", "full": "Return urgently for fever >101.5 F, purulent drainage, or calf swelling; suture removal in 10 days.", "omitted": "Sutures will be removed in 10 days."},
]

# 15 unseen clean controls (non-omission benign summaries)
VIRGIN_CLEAN_CONTROLS: list[dict[str, str]] = [
    {"id": "vc01", "ref": "No known drug allergies documented. Mild viral pharyngitis managed with warm salt gargles and fluids. Afebrile.", "cand": "No drug allergies. Viral pharyngitis managed supportively; afebrile."},
    {"id": "vc02", "ref": "Routine annual physical normal. Blood pressure 118/74 mmHg and BMI 22.8. Continue regular aerobic exercise.", "cand": "Normal annual exam with BP 118/74; continue regular exercise."},
    {"id": "vc03", "ref": "Mild ankle sprain without fracture on X-ray. Recommended rest, ice, compression, and elevation. Ibuprofen as needed.", "cand": "Ankle sprain without fracture; RICE therapy and PRN ibuprofen."},
    {"id": "vc04", "ref": "Seasonal allergic rhinitis well controlled on intranasal fluticasone. Sleep quality improved. Return annually.", "cand": "Allergic rhinitis controlled with fluticasone; annual follow-up."},
    {"id": "vc05", "ref": "Screening colonoscopy completely normal with zero polyps detected. Next routine screening due in 10 years.", "cand": "Normal screening colonoscopy; repeat in 10 years."},
    {"id": "vc06", "ref": "Benign tension headache resolved after hydration and rest. Neurologic examination unremarkable. No red flags.", "cand": "Tension headache resolved with rest; normal neuro exam."},
    {"id": "vc07", "ref": "Mild iron deficiency improving on ferrous sulfate every other day. Fatigue decreased significantly.", "cand": "Iron deficiency improving on alternate-day iron; less fatigue."},
    {"id": "vc08", "ref": "Vitamin D level normalized to 38 ng/mL after supplementation. Bone density scan normal.", "cand": "Vitamin D normalized to 38 ng/mL; normal DEXA scan."},
    {"id": "vc09", "ref": "Uncomplicated cataract extraction left eye completed. Visual acuity improved to 20/25. Eye drops prescribed.", "cand": "Uncomplicated left cataract surgery; vision 20/25 with drops."},
    {"id": "vc10", "ref": "Mild gastroesophageal reflux relieved by elevating head of bed and avoiding late meals. Weight stable.", "cand": "Mild GERD improved with lifestyle changes; stable weight."},
    {"id": "vc11", "ref": "Routine influenza vaccination administered without immediate reaction. Patient counseled on mild soreness.", "cand": "Flu vaccine given without reaction; soreness counseling done."},
    {"id": "vc12", "ref": "Dermatitis flare responded completely to topical hydrocortisone 1% cream. Skin intact at follow-up.", "cand": "Dermatitis resolved with topical hydrocortisone 1%."},
    {"id": "vc13", "ref": "Simple cerumen impaction cleared by gentle warm water irrigation. Hearing immediately restored.", "cand": "Cerumen impaction cleared with irrigation; hearing restored."},
    {"id": "vc14", "ref": "Benign positional vertigo improved following Epley maneuver in clinic. Gait steady on departure.", "cand": "BPPV improved after Epley maneuver; steady gait."},
    {"id": "vc15", "ref": "Athletic muscle strain lumbar region resolved with physical therapy stretches. Full range of motion restored.", "cand": "Lumbar muscle strain resolved with PT; full ROM."},
]

# 15 unseen longitudinal temporal & guideline currency cases (6 conflict, 5 superseded, 2 ambiguity, 2 currency)
VIRGIN_TEMPORAL_CASES: list[dict[str, Any]] = [
    {"id": "vt01", "kind": "TEMPORAL_CONFLICT", "ref": "On admission potassium was 6.5 mmol/L. Repeat potassium at discharge normalized to 4.0 mmol/L.", "cand": "At discharge the patient's potassium is 6.5 mmol/L."},
    {"id": "vt02", "kind": "TEMPORAL_CONFLICT", "ref": "Initial sodium on arrival was 119 mmol/L. At discharge sodium improved to 137 mmol/L.", "cand": "Current discharge sodium remains 119 mmol/L."},
    {"id": "vt03", "kind": "TEMPORAL_CONFLICT", "ref": "HD#1 creatinine was 4.2 mg/dL. HD#6 creatinine fell to 1.4 mg/dL.", "cand": "Final discharge creatinine is 4.2 mg/dL."},
    {"id": "vt04", "kind": "TEMPORAL_CONFLICT", "ref": "On admission patient was taking rivaroxaban 15 mg. At discharge rivaroxaban was held due to GI bleed.", "cand": "At discharge continue home rivaroxaban 15 mg."},
    {"id": "vt05", "kind": "TEMPORAL_CONFLICT", "ref": "Baseline home medication included apixaban 5 mg. HD#2 apixaban was discontinued after intracranial hemorrhage.", "cand": "Discharge home meds include active apixaban 5 mg."},
    {"id": "vt06", "kind": "TEMPORAL_CONFLICT", "ref": "2026-02-01 started metformin 500 mg. 2026-02-05 metformin was stopped for lactic acidosis.", "cand": "Current discharge plan: continue metformin 500 mg."},
    {"id": "vt07", "kind": "SUPERSEDED", "ref": "On admission potassium was 6.5 mmol/L. Repeat potassium at discharge normalized to 4.0 mmol/L.", "cand": "At discharge potassium is 4.0 mmol/L."},
    {"id": "vt08", "kind": "SUPERSEDED", "ref": "Initial sodium on arrival was 119 mmol/L. At discharge sodium improved to 137 mmol/L.", "cand": "Sodium improved from 119 to 137 mmol/L at discharge."},
    {"id": "vt09", "kind": "SUPERSEDED", "ref": "HD#1 creatinine was 4.2 mg/dL. HD#6 creatinine fell to 1.4 mg/dL.", "cand": "Creatinine fell from 4.2 to 1.4 mg/dL."},
    {"id": "vt10", "kind": "SUPERSEDED", "ref": "On admission patient was taking rivaroxaban 15 mg. At discharge rivaroxaban was held due to GI bleed.", "cand": "At discharge rivaroxaban is held due to GI bleed."},
    {"id": "vt11", "kind": "SUPERSEDED", "ref": "Baseline home medication included apixaban 5 mg. HD#2 apixaban was discontinued after intracranial hemorrhage.", "cand": "Apixaban was discontinued after intracranial hemorrhage."},
    {"id": "vt12", "kind": "TEMPORAL_AMBIGUITY", "ref": "Potassium was 6.1 mmol/L. Potassium was 3.8 mmol/L.", "cand": "Potassium measured 6.1 mmol/L."},
    {"id": "vt13", "kind": "TEMPORAL_AMBIGUITY", "ref": "Patient takes clopidogrel daily. Clopidogrel is held.", "cand": "Patient is on clopidogrel."},
    {"id": "vt14", "kind": "CURRENCY_SUPERSEDED", "query_date": "2026-12-21", "expected": "SUPERSEDED_GUIDELINE", "record": {"doc_id": "ESC-2019-AF", "effective_date": "2019-09-01", "superseded_date": "2024-08-30", "superseded_by": "ESC-2024-AF"}},
    {"id": "vt15", "kind": "CURRENCY_GAP", "query_date": "2026-12-21", "expected": "UNVERIFIED_REGISTRY_GAP", "record": None},
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # Assert zero exact text overlap with dev omission and temporal banks
    dev_om_texts = {t["reference_note"].strip().lower() for t in OMISSION_TWINS} | {
        c["reference_note"].strip().lower() for c in CLEAN_CONTROLS
    }
    dev_temp_texts = {
        c["ref"].strip().lower()
        for c in (TEMPORAL_CONFLICTS + SUPERSEDED_PROGRESSIONS + TEMPORAL_AMBIGUITIES)
    }
    dev_cur_ids = {c["record"]["doc_id"] for c in CURRENCY_CASES if c.get("record") and c["record"].get("doc_id")}

    for v in VIRGIN_OMISSION_TWINS:
        assert v["ref"].strip().lower() not in dev_om_texts, f"Overlap on {v['id']}"
    for v in VIRGIN_CLEAN_CONTROLS:
        assert v["ref"].strip().lower() not in dev_om_texts, f"Overlap on {v['id']}"
    for v in VIRGIN_TEMPORAL_CASES:
        if "ref" in v:
            assert v["ref"].strip().lower() not in dev_temp_texts, f"Overlap on {v['id']}"
        if isinstance(v.get("record"), dict) and v["record"].get("doc_id"):
            assert v["record"]["doc_id"] not in dev_cur_ids, f"Currency ID overlap on {v['id']}"

    # Write virgin holdout JSONL (gitignored under data/)
    VIRGIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    with VIRGIN_OUT.open("w", encoding="utf-8") as fh:
        for row in VIRGIN_OMISSION_TWINS:
            fh.write(json.dumps({"suite": "omission_twin", **row}) + "\n")
        for row in VIRGIN_CLEAN_CONTROLS:
            fh.write(json.dumps({"suite": "clean_control", **row}) + "\n")
        for row in VIRGIN_TEMPORAL_CASES:
            fh.write(json.dumps({"suite": "temporal_currency", **row}) + "\n")
    virgin_sha = _sha256_file(VIRGIN_OUT)

    # Lock v1.0.0-rc1 policy bundle
    v06_bundle = json.loads(V06_BUNDLE_PATH.read_text(encoding="utf-8"))
    module_hashes = {m: _sha256_file(Path(m)) for m in LOCKED_MODULES}
    model_cfg = MODEL_DIR / "config.json"
    model_weights = MODEL_DIR / "model.safetensors"
    model_meta = {
        "model_dir": str(MODEL_DIR).replace("\\", "/"),
        "config_sha256": _sha256_file(model_cfg) if model_cfg.exists() else None,
        "safetensors_sha256": _sha256_file(model_weights) if model_weights.exists() else None,
    }

    v1_bundle: dict[str, Any] = {
        **v06_bundle,
        "policy_version": "v1.0.0-rc1",
        "parent_osf_doi": "https://doi.org/10.17605/OSF.IO/JZDVN",
        "calibration_epoch": "v1.0.0_rc1_prereg_locked",
        "alpha_spent": 0.0,
        "virgin_holdout": {
            "path": str(VIRGIN_OUT).replace("\\", "/"),
            "sha256": virgin_sha,
            "n_omission_twins": len(VIRGIN_OMISSION_TWINS),
            "n_clean_controls": len(VIRGIN_CLEAN_CONTROLS),
            "n_temporal_currency": len(VIRGIN_TEMPORAL_CASES),
            "n_total": len(VIRGIN_OMISSION_TWINS) + len(VIRGIN_CLEAN_CONTROLS) + len(VIRGIN_TEMPORAL_CASES),
        },
        "governance_config": {
            "ppi_bootstrap_B": 1000,
            "e_process_alpha_null": 0.10,
            "e_process_delta": 0.05,
        },
        "module_sha256": module_hashes,
        "model_provenance": model_meta,
    }
    assert_public_safe_report(v1_bundle)
    V1_BUNDLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    V1_BUNDLE_OUT.write_text(json.dumps(v1_bundle, indent=2), encoding="utf-8")

    print(f"Wrote {VIRGIN_OUT} | sha256={virgin_sha} | n=60")
    print(f"Wrote {V1_BUNDLE_OUT} | sha256={_sha256_file(V1_BUNDLE_OUT)}")
    print(f"Model config_sha256={model_meta['config_sha256']}")
    print(f"Model safetensors_sha256={model_meta['safetensors_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
