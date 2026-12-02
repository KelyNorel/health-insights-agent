"""Deterministic tools: pick the labs a question is about, and fetch their recent values.

We route with a keyword map instead of letting the model call tools: a ~0.5B model is unreliable
at tool calling, and a transparent router is easy to test. The LLM only writes the answer.
"""
from __future__ import annotations

import re

import pandas as pd

from .fhir_data import CORE_LABS, lab_summary, unit_str

# Everyday words -> core labs. Checked in order; a question can match several topics.
TOPICS = {
    r"\ba1c\b|hba1c|hemoglobin a1c": ["% Hemoglobin A1c"],
    r"sugar|glucose|diabet": ["Glucose", "% Hemoglobin A1c"],
    r"kidney|renal|creatinine|\bbun\b|urea": ["Creatinine", "Urea Nitrogen"],
    r"liver|\balt\b|\bast\b|bilirubin|alkaline": ["Alanine Aminotransferase (ALT)", "Asparate Aminotransferase (AST)",
                                                  "Alkaline Phosphatase", "Bilirubin, Total"],
    r"cholesterol|lipid|\bldl\b|\bhdl\b|triglycer": ["Cholesterol, Total", "Cholesterol, LDL, Calculated",
                                                    "Cholesterol, HDL", "Triglycerides"],
    r"anemi|hemoglobin(?! a1c)|iron|tired|fatigue|hematocrit": ["Hemoglobin", "Hematocrit", "MCV", "RDW"],
    r"infection|white (blood )?cell|\bwbc\b|immune": ["White Blood Cells"],
    r"platelet|bleed|bruis|clot|\binr\b": ["Platelet Count", "INR(PT)"],
    r"electrolyte|sodium|potassium|chloride|bicarb|salt": ["Sodium", "Potassium", "Chloride", "Bicarbonate"],
    r"calcium|magnesium|phosph|bone": ["Calcium, Total", "Magnesium", "Phosphate"],
    r"thyroid|\btsh\b": ["Thyroid Stimulating Hormone"],
    r"albumin|protein|nutrition": ["Albumin"],
}

# Mentions of a lab by its own name (e.g. "my potassium") also count.
_NAME_PATTERNS = {lab: re.compile(r"\b" + re.escape(lab.split(" (")[0].split(",")[0].lower().lstrip("% ")) + r"\b")
                  for lab in CORE_LABS}
# "hemoglobin" alone must not fire on "hemoglobin A1c"
_NAME_PATTERNS["Hemoglobin"] = re.compile(r"\bhemoglobin\b(?! a1c)")


def requested_labs(question: str) -> list[str]:
    """All core labs the question asks about, whether or not the patient has them."""
    return route(question)


def route(question: str, available: set[str] | None = None) -> list[str]:
    """Return the core labs a question is about, in CORE_LABS order. Empty list = no topic matched."""
    q = question.lower()
    hits: set[str] = set()
    for pattern, labs in TOPICS.items():
        if re.search(pattern, q):
            hits.update(labs)
    for lab, pat in _NAME_PATTERNS.items():
        if pat.search(q):
            hits.add(lab)
    if available is not None:
        hits &= available
    return [lab for lab in CORE_LABS if lab in hits]


def lab_history(labs: pd.DataFrame, patient_id: str, lab: str, n: int = 5) -> list[dict]:
    """Last n results of one lab, with days relative to the most recent result."""
    g = labs[(labs["patient_id"] == patient_id) & (labs["lab"] == lab) & labs["value"].notna()].tail(n)
    if g.empty:
        return []
    last_time = g["time"].iloc[-1]
    return [{"days_ago": int((last_time - t).days), "value": v, "flag": f}
            for t, v, f in zip(g["time"], g["value"], g["flag"])]


def overview_labs(summary: pd.DataFrame, k: int = 6) -> list[str]:
    """For broad questions ('how are my labs?'): abnormal labs first, then the most measured."""
    abn = summary[summary["flag"].isin(["low", "high"])]["lab"].tolist()
    rest = summary.sort_values("n_results", ascending=False)["lab"].tolist()
    picked = abn + [lab for lab in rest if lab not in abn]
    return picked[:k]


def lab_block(labs: pd.DataFrame, patient_id: str, selected: list[str]) -> str:
    """Text block with summary + recent values for the selected labs."""
    summ = lab_summary(labs, patient_id).set_index("lab")
    lines = []
    for lab in selected:
        if lab not in summ.index:
            continue
        r = summ.loc[lab]
        lo = "" if pd.isna(r["ref_low"]) else f"{r['ref_low']:g}"
        hi = "" if pd.isna(r["ref_high"]) else f"{r['ref_high']:g}"
        hist = lab_history(labs, patient_id, lab)
        # Only the last result is "latest"; same-day earlier results read "0d ago".
        recent = ", ".join(f"{h['value']:g} (latest)" if i == len(hist) - 1 else f"{h['value']:g} ({h['days_ago']}d ago)"
                           for i, h in enumerate(hist))
        lines.append(f"- {lab}: latest {r['latest']:g} {unit_str(r['unit'])}, reference range {lo}-{hi}, "
                     f"flag {r['flag']}, trend {r['trend']}. Recent values: {recent}.")
    return "\n".join(lines) if lines else "No results for these labs."
