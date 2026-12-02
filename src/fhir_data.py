"""Load MIMIC-IV FHIR demo resources into flat tables and build per-patient context.

All dates in MIMIC are shifted into the future (2100s) by a random offset per patient.
Intervals *within* a patient are real, so ages and trends are valid; calendar years are not.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "fhir"

# Common outpatient-style labs we expose to the agent (the "insights" panel).
CORE_LABS = [
    # Basic metabolic panel
    "Glucose", "Sodium", "Potassium", "Chloride", "Bicarbonate", "Urea Nitrogen",
    "Creatinine", "Calcium, Total", "Magnesium", "Phosphate",
    # Complete blood count
    "Hemoglobin", "Hematocrit", "White Blood Cells", "Platelet Count", "MCV", "RDW",
    # Liver panel
    "Alanine Aminotransferase (ALT)", "Asparate Aminotransferase (AST)",
    "Alkaline Phosphatase", "Bilirubin, Total", "Albumin",
    # Metabolic / cardiovascular
    "% Hemoglobin A1c", "Cholesterol, Total", "Cholesterol, LDL, Calculated",
    "Cholesterol, HDL", "Triglycerides",
    # Coagulation, thyroid
    "INR(PT)", "Thyroid Stimulating Hormone",
]


def unit_str(u) -> str:
    """A lab's unit as text; missing units can be None or NaN depending on the row."""
    return "" if u is None or (isinstance(u, float) and pd.isna(u)) else str(u)


def _ref_id(ref: str | None) -> str | None:
    """'Patient/abc' -> 'abc'."""
    return ref.split("/", 1)[1] if ref else None


def read_ndjson(name: str, data_dir: Path = DATA_DIR):
    with open(data_dir / f"{name}.ndjson") as f:
        for line in f:
            yield json.loads(line)


def load_patients(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for p in read_ndjson("MimicPatient", data_dir):
        rows.append({
            "patient_id": p["id"],
            "mrn": p["identifier"][0]["value"],
            "gender": p.get("gender"),
            "birth_date": pd.to_datetime(p.get("birthDate")),
            "deceased": "deceasedDateTime" in p,
        })
    return pd.DataFrame(rows)


def load_labs(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for o in read_ndjson("MimicObservationLabevents", data_dir):
        coding = o["code"]["coding"][0]
        vq = o.get("valueQuantity", {})
        rr = (o.get("referenceRange") or [{}])[0]
        rows.append({
            "patient_id": _ref_id(o["subject"]["reference"]),
            "time": o["effectiveDateTime"],
            "lab_code": coding["code"],
            "lab": coding.get("display"),
            "value": vq.get("value"),
            "value_str": o.get("valueString"),
            "unit": vq.get("unit"),
            "ref_low": rr.get("low", {}).get("value"),
            "ref_high": rr.get("high", {}).get("value"),
        })
    df = pd.DataFrame(rows)
    # Strip the UTC offset: within-patient intervals are all we need.
    df["time"] = pd.to_datetime(df["time"].str[:19])
    df["flag"] = "normal"
    df.loc[df["value"] < df["ref_low"], "flag"] = "low"
    df.loc[df["value"] > df["ref_high"], "flag"] = "high"
    no_range = df["ref_low"].isna() & df["ref_high"].isna()
    df.loc[no_range | df["value"].isna(), "flag"] = "no range"
    return df.sort_values(["patient_id", "lab", "time"]).reset_index(drop=True)


def load_conditions(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for c in read_ndjson("MimicCondition", data_dir):
        coding = c["code"]["coding"][0]
        rows.append({
            "patient_id": _ref_id(c["subject"]["reference"]),
            "encounter_id": _ref_id(c.get("encounter", {}).get("reference")),
            "icd_code": coding["code"],
            "icd_version": "icd10" if "icd10" in coding["system"] else "icd9",
            "condition": coding.get("display"),
        })
    return pd.DataFrame(rows)


def load_encounters(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for e in read_ndjson("MimicEncounter", data_dir):
        rows.append({
            "encounter_id": e["id"],
            "patient_id": _ref_id(e["subject"]["reference"]),
            "class": e["class"].get("display") or e["class"].get("code"),
            "start": pd.to_datetime(e["period"]["start"][:19]),
            "end": pd.to_datetime(e["period"].get("end", e["period"]["start"])[:19]),
        })
    return pd.DataFrame(rows)


def load_medication_requests(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """MedicationRequest joined to Medication names (needs MimicMedication.ndjson)."""
    names = {}
    if (data_dir / "MimicMedication.ndjson").exists():
        for m in read_ndjson("MimicMedication", data_dir):
            # The drug name lives in an identifier whose system ends in "medication-name";
            # the code is an NDC number. Fall back to the code if no name is present.
            ids = {i["system"].rsplit("/", 1)[-1]: i["value"] for i in m.get("identifier", [])}
            coding = (m.get("code", {}).get("coding") or [{}])[0]
            names[m["id"]] = ids.get("mimic-medication-name") or coding.get("display") or coding.get("code")
    rows = []
    for r in read_ndjson("MimicMedicationRequest", data_dir):
        med_id = _ref_id(r.get("medicationReference", {}).get("reference"))
        dose = (r.get("dosageInstruction") or [{}])[0]
        rows.append({
            "patient_id": _ref_id(r["subject"]["reference"]),
            "time": pd.to_datetime(r.get("authoredOn", "")[:19] or None),
            "medication": names.get(med_id, med_id),
            "route": ((dose.get("route") or {}).get("coding") or [{}])[0].get("code"),
            "status": r.get("status"),
        })
    return pd.DataFrame(rows)


def lab_trend(series: pd.DataFrame, n: int = 5, min_change: float = 0.10,
              min_r2: float = 0.5, noisy_spread: float = 0.25) -> str:
    """Describe the last n results of one lab with a linear regression on time.

    - slope from least squares of value on time (days), so spacing between results matters;
    - the fitted change over the window is compared with a scale: the width of the reference
      range if there is one, else the mean value;
    - "fluctuating": the line explains little (R^2 < min_r2) while values spread widely,
      so neither "rising" nor "stable" would be honest;
    - "rising"/"falling": fitted change larger than min_change of the scale; else "stable".
    """
    g = series.dropna(subset=["value"]).tail(n)
    if len(g) < 2:
        return "single value"
    y = g["value"].to_numpy(dtype=float)
    t = (g["time"] - g["time"].iloc[0]).dt.total_seconds().to_numpy() / 86400
    if np.ptp(t) == 0:                     # all at the same timestamp: fall back to order
        t = np.arange(len(y), dtype=float)
    lo, hi = g["ref_low"].iloc[-1], g["ref_high"].iloc[-1]
    scale = (hi - lo) if pd.notna(lo) and pd.notna(hi) and hi > lo else abs(y.mean())
    if scale == 0:
        return "stable"
    slope, intercept = np.polyfit(t, y, 1)
    change = slope * (t[-1] - t[0]) / scale
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ((y - (slope * t + intercept)) ** 2).sum() / ss_tot if ss_tot > 0 else 1.0
    if len(y) >= 3 and r2 < min_r2 and np.ptp(y) / scale > noisy_spread:
        return "fluctuating"
    if change > min_change:
        return "rising"
    if change < -min_change:
        return "falling"
    return "stable"


def lab_summary(labs: pd.DataFrame, patient_id: str, lab_names=CORE_LABS) -> pd.DataFrame:
    """One row per core lab: latest value, range, flag, trend, number of results."""
    p = labs[(labs["patient_id"] == patient_id) & labs["lab"].isin(lab_names) & labs["value"].notna()]
    rows = []
    for lab, g in p.groupby("lab", sort=False):
        last = g.iloc[-1]
        rows.append({
            "lab": lab,
            "latest": last["value"],
            "unit": last["unit"],
            "ref_low": last["ref_low"],
            "ref_high": last["ref_high"],
            "flag": last["flag"],
            "trend": lab_trend(g),
            "n_results": len(g),
            "days_since_first": (last["time"] - g["time"].iloc[0]).days,
            "pct_abnormal": round(100 * g["flag"].isin(["low", "high"]).mean()),
        })
    order = {name: i for i, name in enumerate(lab_names)}
    return pd.DataFrame(rows).sort_values("lab", key=lambda s: s.map(order)).reset_index(drop=True)


def patient_context(patient_id: str, patients: pd.DataFrame, labs: pd.DataFrame,
                    conditions: pd.DataFrame, max_conditions: int = 15) -> str:
    """Compact text context for the agent: demographics, frequent diagnoses, core labs."""
    p = patients.set_index("patient_id").loc[patient_id]
    plabs = labs[labs["patient_id"] == patient_id]
    last_time = plabs["time"].max()
    age = int((last_time - p["birth_date"]).days / 365.25) if pd.notna(last_time) else None

    conds = (conditions[conditions["patient_id"] == patient_id]["condition"]
             .value_counts().head(max_conditions).index.tolist())
    summ = lab_summary(labs, patient_id)

    lines = [f"Patient: {p['gender']}, age {age} at most recent lab."]
    lines.append("Recorded diagnoses (most frequent first): " + ("; ".join(conds) if conds else "none"))
    lines.append("Labs (latest value [reference range], flag, trend over last 5 results, n results):")
    for _, r in summ.iterrows():
        lo = "" if pd.isna(r["ref_low"]) else f"{r['ref_low']:g}"
        hi = "" if pd.isna(r["ref_high"]) else f"{r['ref_high']:g}"
        lines.append(f"- {r['lab']}: {r['latest']:g} {unit_str(r['unit'])} [{lo}-{hi}], "
                     f"{r['flag']}, {r['trend']}, n={r['n_results']}")
    return "\n".join(lines)
