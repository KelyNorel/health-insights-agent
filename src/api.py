"""HTTP service for the agent.

Run locally:   uvicorn src.api:app --reload
Backend:       HIA_BACKEND = facts (default, no model) | haiku | sonnet | qwen
Memory:        HIA_MEMORY_DB = path to the SQLite file (default data/memory.db)
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import HealthInsightsAgent
from .memory import MemoryStore


class AskRequest(BaseModel):
    patient_id: str
    question: str = Field(min_length=1, max_length=1000)


class AskResponse(BaseModel):
    patient_id: str
    answer: str
    plan: str
    labs: list[str]
    not_in_records: list[str]
    new_preferences: dict
    backend: str


def make_llm(backend: str):
    if backend == "facts":
        return None
    if backend in ("haiku", "sonnet"):
        from .llm import ClaudeLLM
        return ClaudeLLM(f"claude-{backend}-5-5")
    if backend == "qwen":
        from .llm import HFChatLLM
        return HFChatLLM(os.environ.get("HIA_QWEN", "Qwen/Qwen2.5-0.5B-Instruct"),
                         adapter_path=os.environ.get("HIA_ADAPTER"))
    raise ValueError(f"unknown backend: {backend}")


def create_app(patients: pd.DataFrame, labs: pd.DataFrame, conditions: pd.DataFrame,
               backend: str = "facts", llm=None, memory: MemoryStore | None = None,
               memory_llm=None) -> FastAPI:
    agent = HealthInsightsAgent(llm if llm is not None else make_llm(backend), patients, labs, conditions,
                                memory=memory or MemoryStore(), memory_llm=memory_llm,
                                mode="facts" if backend == "facts" else "model")
    known = set(patients["patient_id"])
    api = FastAPI(title="Health Insights Agent", version="0.1.0",
                  description="Explains a patient's own lab results. Demo on de-identified MIMIC-IV data; not medical advice.")

    def check_patient(pid: str):
        if pid not in known:
            raise HTTPException(status_code=404, detail="unknown patient_id")

    @api.get("/health")
    def health():
        return {"status": "ok", "backend": backend, "patients": len(known)}

    @api.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        check_patient(req.patient_id)
        plan = agent.plan(req.patient_id, req.question)
        turn = agent.answer(req.patient_id, req.question)
        return AskResponse(patient_id=req.patient_id, answer=turn.answer, plan=plan["kind"], labs=turn.labs,
                           not_in_records=plan["missing"], new_preferences=turn.new_preferences, backend=backend)

    @api.get("/patients/{patient_id}/memory")
    def get_memory(patient_id: str):
        check_patient(patient_id)
        return {"preferences": agent.memory.preferences(patient_id),
                "history": agent.memory.history(patient_id, n=20)}

    @api.delete("/patients/{patient_id}/memory")
    def clear_memory(patient_id: str):
        check_patient(patient_id)
        agent.memory.clear(patient_id)
        return {"cleared": patient_id}

    return api


def _app_from_env() -> FastAPI:
    from .fhir_data import load_conditions, load_labs, load_patients
    backend = os.environ.get("HIA_BACKEND", "facts")
    root = Path(__file__).resolve().parents[1]
    memory = MemoryStore(os.environ.get("HIA_MEMORY_DB", str(root / "data" / "memory.db")))
    return create_app(load_patients(), load_labs(), load_conditions(), backend=backend, memory=memory)


def __getattr__(name):
    # `uvicorn src.api:app` loads data on first access, so importing this module (tests) stays cheap
    if name == "app":
        return _app_from_env()
    raise AttributeError(name)
