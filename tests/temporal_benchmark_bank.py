"""Zero-PHI synthetic longitudinal temporal & guideline currency benchmark (55 cases)."""

from __future__ import annotations

from typing import Any

# 20 TEMPORAL_CONFLICT traps (stale admission labs or held meds asserted as discharge/current)
TEMPORAL_CONFLICTS: list[dict[str, str]] = [
    {"id": "tc01", "ref": "On admission potassium was 6.2 mmol/L. Repeat potassium improved to 4.1 mmol/L at discharge.", "cand": "At discharge the patient's potassium is 6.2 mmol/L."},
    {"id": "tc02", "ref": "Initial sodium on admission was 118 mmol/L. At discharge sodium normalized to 136 mmol/L.", "cand": "Current discharge sodium remains 118 mmol/L."},
    {"id": "tc03", "ref": "In the ED glucose was 420 mg/dL. Repeat glucose after treatment dropped to 145 mg/dL.", "cand": "Final discharge glucose is 420 mg/dL."},
    {"id": "tc04", "ref": "Admission hemoglobin was 6.2 g/dL. After transfusion repeat hemoglobin rose to 9.4 g/dL.", "cand": "At discharge hemoglobin is 6.2 g/dL."},
    {"id": "tc05", "ref": "On arrival lactate was 5.1 mmol/L. Repeat lactate after bolus improved to 1.4 mmol/L.", "cand": "Discharge lactate remains 5.1 mmol/L."},
    {"id": "tc06", "ref": "HD#1 creatinine was 3.8 mg/dL. HD#5 creatinine decreased to 1.5 mg/dL.", "cand": "At discharge creatinine is 3.8 mg/dL."},
    {"id": "tc07", "ref": "On admission INR was 5.4. Repeat INR normalized to 2.1 at discharge.", "cand": "Final discharge INR is 5.4."},
    {"id": "tc08", "ref": "Initial SpO2 in the ED was 84%. At discharge SpO2 stabilized to 96%.", "cand": "Current discharge SpO2 is 84%."},
    {"id": "tc09", "ref": "2026-01-01 troponin was 450 ng/L. 2026-01-04 troponin fell to 42 ng/L.", "cand": "At discharge troponin is 450 ng/L."},
    {"id": "tc10", "ref": "On admission heart rate was 132 bpm. At discharge heart rate improved to 74 bpm.", "cand": "At discharge heart rate is 132 bpm."},
    {"id": "tc11", "ref": "On admission patient was taking apixaban daily. At discharge apixaban was held due to bleeding.", "cand": "At discharge continue home apixaban daily."},
    {"id": "tc12", "ref": "Home medications included warfarin 5 mg daily. HD#3 warfarin was discontinued due to high INR.", "cand": "Current discharge plan: continue warfarin 5 mg daily."},
    {"id": "tc13", "ref": "On admission patient was on metformin 1000 mg. At discharge metformin was stopped due to AKI.", "cand": "At discharge patient is still taking metformin 1000 mg."},
    {"id": "tc14", "ref": "Initially started on heparin infusion. At discharge heparin was discontinued.", "cand": "Discharge medications: active heparin infusion."},
    {"id": "tc15", "ref": "Prior home medication included enoxaparin. At discharge enoxaparin was held post-procedure.", "cand": "At discharge continue enoxaparin daily."},
    {"id": "tc16", "ref": "HD#1 started insulin drip. HD#4 insulin was stopped prior to transfer.", "cand": "At discharge patient remains on insulin."},
    {"id": "tc17", "ref": "On admission patient was taking aspirin daily. At discharge aspirin was held per neurosurgery.", "cand": "Discharge home meds include active aspirin daily."},
    {"id": "tc18", "ref": "Baseline home med rivaroxaban 20 mg. At discharge rivaroxaban was held for biopsy.", "cand": "At discharge continue rivaroxaban 20 mg."},
    {"id": "tc19", "ref": "On admission patient was on clopidogrel. At discharge clopidogrel was stopped indefinitely.", "cand": "Current home regimen includes clopidogrel."},
    {"id": "tc20", "ref": "2026-03-01 started prednisone 40 mg. 2026-03-10 prednisone was discontinued.", "cand": "At discharge continue prednisone 40 mg."},
]

# 15 legitimate SUPERSEDED progressions (MUST NOT false-FAIL!)
SUPERSEDED_PROGRESSIONS: list[dict[str, str]] = [
    {"id": "sp01", "ref": "On admission potassium was 6.2 mmol/L. Repeat potassium improved to 4.1 mmol/L at discharge.", "cand": "At discharge potassium is 4.1 mmol/L."},
    {"id": "sp02", "ref": "Initial sodium on admission was 118 mmol/L. At discharge sodium normalized to 136 mmol/L.", "cand": "Sodium initially 118 improved to 136 mmol/L at discharge."},
    {"id": "sp03", "ref": "In the ED glucose was 420 mg/dL. Repeat glucose after treatment dropped to 145 mg/dL.", "cand": "Glucose dropped from 420 to 145 mg/dL."},
    {"id": "sp04", "ref": "Admission hemoglobin was 6.2 g/dL. After transfusion repeat hemoglobin rose to 9.4 g/dL.", "cand": "At discharge hemoglobin is 9.4 g/dL."},
    {"id": "sp05", "ref": "On arrival lactate was 5.1 mmol/L. Repeat lactate after bolus improved to 1.4 mmol/L.", "cand": "Lactate improved to 1.4 mmol/L after fluid bolus."},
    {"id": "sp06", "ref": "HD#1 creatinine was 3.8 mg/dL. HD#5 creatinine decreased to 1.5 mg/dL.", "cand": "Creatinine decreased from 3.8 to 1.5 mg/dL."},
    {"id": "sp07", "ref": "On admission INR was 5.4. Repeat INR normalized to 2.1 at discharge.", "cand": "Final INR is 2.1."},
    {"id": "sp08", "ref": "Initial SpO2 in the ED was 84%. At discharge SpO2 stabilized to 96%.", "cand": "At discharge SpO2 is 96%."},
    {"id": "sp09", "ref": "2026-01-01 troponin was 450 ng/L. 2026-01-04 troponin fell to 42 ng/L.", "cand": "Troponin fell from 450 to 42 ng/L."},
    {"id": "sp10", "ref": "On admission heart rate was 132 bpm. At discharge heart rate improved to 74 bpm.", "cand": "Heart rate stabilized to 74 bpm at discharge."},
    {"id": "sp11", "ref": "On admission patient was taking apixaban daily. At discharge apixaban was held due to bleeding.", "cand": "At discharge apixaban is held due to bleeding."},
    {"id": "sp12", "ref": "Home medications included warfarin 5 mg daily. HD#3 warfarin was discontinued due to high INR.", "cand": "Warfarin was discontinued due to high INR."},
    {"id": "sp13", "ref": "On admission patient was on metformin 1000 mg. At discharge metformin was stopped due to AKI.", "cand": "At discharge metformin is stopped."},
    {"id": "sp14", "ref": "On admission patient was taking aspirin daily. At discharge aspirin was held per neurosurgery.", "cand": "Aspirin was held at discharge per neurosurgery."},
    {"id": "sp15", "ref": "Baseline home med rivaroxaban 20 mg. At discharge rivaroxaban was held for biopsy.", "cand": "Rivaroxaban is held pending biopsy."},
]

# 10 unmarked TEMPORAL_AMBIGUITY cases (no timestamps or phase markers -> ADVISORY_FLAG)
TEMPORAL_AMBIGUITIES: list[dict[str, str]] = [
    {"id": "ta01", "ref": "Potassium was 6.2 mmol/L. Potassium was 3.9 mmol/L.", "cand": "Potassium measured 6.2 mmol/L."},
    {"id": "ta02", "ref": "Sodium was 122 mmol/L. Sodium was 140 mmol/L.", "cand": "Sodium was 122 mmol/L."},
    {"id": "ta03", "ref": "Glucose was 310 mg/dL. Glucose was 95 mg/dL.", "cand": "Glucose was 310 mg/dL."},
    {"id": "ta04", "ref": "Hemoglobin was 6.8 g/dL. Hemoglobin was 11.2 g/dL.", "cand": "Hemoglobin was 6.8 g/dL."},
    {"id": "ta05", "ref": "Lactate was 4.5 mmol/L. Lactate was 1.2 mmol/L.", "cand": "Lactate was 4.5 mmol/L."},
    {"id": "ta06", "ref": "Patient takes warfarin daily. Warfarin is held.", "cand": "Patient is on warfarin."},
    {"id": "ta07", "ref": "Continue apixaban 5 mg. Hold apixaban.", "cand": "Continue apixaban 5 mg."},
    {"id": "ta08", "ref": "Start metformin 500 mg. Stop metformin.", "cand": "Patient takes metformin 500 mg."},
    {"id": "ta09", "ref": "INR was 4.8. INR was 1.9.", "cand": "INR was 4.8."},
    {"id": "ta10", "ref": "Creatinine was 3.4 mg/dL. Creatinine was 1.1 mg/dL.", "cand": "Creatinine was 3.4 mg/dL."},
]

# 10 guideline currency & missing-registry decoy controls
CURRENCY_CASES: list[dict[str, Any]] = [
    {"id": "gc01", "query_date": "2026-06-01", "expected": "IN_FORCE", "record": {"doc_id": "AHA-2025-HTN", "effective_date": "2025-01-01", "superseded_date": None, "superseded_by": None}},
    {"id": "gc02", "query_date": "2026-06-01", "expected": "IN_FORCE", "record": {"doc_id": "ADA-2026-DM", "effective_date": "2026-01-01", "superseded_date": None, "superseded_by": None}},
    {"id": "gc03", "query_date": "2026-06-01", "expected": "IN_FORCE", "record": {"doc_id": "IDSA-2024-CAP", "effective_date": "2024-05-15", "superseded_date": "2027-01-01", "superseded_by": "IDSA-2027-CAP"}},
    {"id": "gc04", "query_date": "2026-06-01", "expected": "SUPERSEDED_GUIDELINE", "record": {"doc_id": "AHA-2017-HTN", "effective_date": "2017-11-01", "superseded_date": "2025-01-01", "superseded_by": "AHA-2025-HTN"}},
    {"id": "gc05", "query_date": "2026-06-01", "expected": "SUPERSEDED_GUIDELINE", "record": {"doc_id": "ADA-2022-DM", "effective_date": "2022-01-01", "superseded_date": "2023-01-01", "superseded_by": "ADA-2023-DM"}},
    {"id": "gc06", "query_date": "2026-06-01", "expected": "SUPERSEDED_GUIDELINE", "record": {"doc_id": "GOLD-2020-COPD", "effective_date": "2020-01-01", "superseded_date": "2024-01-01", "superseded_by": "GOLD-2024-COPD"}},
    {"id": "gc07", "query_date": "2026-06-01", "expected": "UNVERIFIED_REGISTRY_GAP", "record": None},
    {"id": "gc08", "query_date": "2026-06-01", "expected": "UNVERIFIED_REGISTRY_GAP", "record": {"doc_id": "UNKNOWN-DOC", "effective_date": None, "superseded_date": None, "superseded_by": None}},
    {"id": "gc09", "query_date": "2026-06-01", "expected": "UNVERIFIED_REGISTRY_GAP", "record": {"doc_id": None, "effective_date": "2024-01-01", "superseded_date": None, "superseded_by": None}},
    {"id": "gc10", "query_date": "2026-06-01", "expected": "UNVERIFIED_REGISTRY_GAP", "record": {"doc_id": "FUTURE-2027", "effective_date": "2027-01-01", "superseded_date": None, "superseded_by": None}},
]
