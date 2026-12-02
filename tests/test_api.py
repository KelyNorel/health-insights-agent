import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import create_app


def tiny_data():
    patients = pd.DataFrame({"patient_id": ["p1"], "gender": ["female"], "birth_date": [pd.Timestamp("2050-01-01")]})
    t = pd.to_datetime(["2100-01-01", "2100-02-01", "2100-03-01"])
    labs = pd.DataFrame({"patient_id": "p1", "time": t, "lab": "Glucose", "value": [150.0, 180.0, 210.0],
                         "value_str": None, "unit": "mg/dL", "ref_low": 70.0, "ref_high": 100.0, "flag": "high"})
    conditions = pd.DataFrame({"patient_id": [], "condition": []})
    return patients, labs, conditions


def test_facts_backend_end_to_end():
    client = TestClient(create_app(*tiny_data(), backend="facts"))
    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/ask", json={"patient_id": "p1", "question": "How is my blood sugar?"}).json()
    assert r["plan"] == "labs" and r["labs"] == ["Glucose"]
    assert "210 mg/dL, above the reference range of 70-100" in r["answer"]
    assert "% Hemoglobin A1c" in r["not_in_records"] and "don't see any % Hemoglobin A1c" in r["answer"]
    assert "clinician" in r["answer"]

    r = client.post("/ask", json={"patient_id": "p1", "question": "Is my cholesterol high?"}).json()
    assert r["plan"] == "no_data"

    mem = client.get("/patients/p1/memory").json()
    assert len(mem["history"]) == 2
    client.delete("/patients/p1/memory")
    assert client.get("/patients/p1/memory").json()["history"] == []


def test_unknown_patient_and_validation():
    client = TestClient(create_app(*tiny_data(), backend="facts"))
    assert client.post("/ask", json={"patient_id": "nope", "question": "hi"}).status_code == 404
    assert client.post("/ask", json={"patient_id": "p1", "question": ""}).status_code == 422


def test_model_backend_uses_injected_llm():
    calls = []
    def fake_llm(messages, **kw):
        calls.append(messages)
        return "fake answer"
    client = TestClient(create_app(*tiny_data(), backend="sonnet", llm=fake_llm))
    r = client.post("/ask", json={"patient_id": "p1", "question": "How is my blood sugar?"}).json()
    assert r["answer"] == "fake answer" and len(calls) == 1
