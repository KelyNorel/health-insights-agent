"""The health-insights agent: route -> fetch labs -> read memory -> generate -> remember."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .fhir_data import lab_summary
from .facts_first import fact_sentences
from .memory import MemoryStore, extract_preferences
from .tools import lab_block, overview_labs, requested_labs, route

SYSTEM_PROMPT = """You are a health insights assistant inside a telehealth app. You explain a patient's own lab results to them.

Rules:
1. Use only the numbers in PATIENT DATA. Never invent a value, date or reference range.
2. Say whether each value is within its reference range, and describe its trend as given in PATIENT DATA:
   rising, falling, stable, or fluctuating (going up and down with no clear direction).
3. If a lab has no reference range, say so; do not call it normal or abnormal.
4. Do not diagnose, and do not tell the user to start, stop or change any medication.
5. If a value is out of range, suggest discussing it with their clinician.
6. Adapt to what you know about the user (WHAT WE KNOW). If they asked for plain language, avoid jargon.
   If we already explained a lab before, build on that instead of repeating the basics.
7. Be concise: at most about 150 words.
8. If PATIENT DATA lists a lab under "Not in records", tell the user there is no result for it. Never guess it."""


# A question with no lab topic is an overview only if it is about labs/results/health at all.
OVERVIEW_WORDS = re.compile(r"\b(labs?|results?|tests?|blood ?work|numbers|values|overall|health|abnormal|"
                            r"anything (wrong|off|unusual)|how am i|checkup|check-up|report)\b", re.I)
OUT_OF_SCOPE_ANSWER = ("I can only help with questions about your own lab results, for example "
                       "\"How is my blood sugar?\" or \"How are my labs overall?\"")


@dataclass
class Turn:
    patient_id: str
    question: str
    labs: list[str]
    messages: list[dict]
    answer: str
    new_preferences: dict = field(default_factory=dict)


class HealthInsightsAgent:
    def __init__(self, llm, patients: pd.DataFrame, labs: pd.DataFrame, conditions: pd.DataFrame,
                 memory: MemoryStore | None = None, memory_llm=None, system_prompt: str = SYSTEM_PROMPT,
                 mode: str = "model"):
        if mode not in ("model", "facts"):
            raise ValueError("mode must be 'model' or 'facts'")
        self.mode = mode                      # "facts": code writes the answer, no LLM (notebook 06)
        self.llm = llm
        self.memory_llm = memory_llm          # model used to extract preferences; None = skip
        self.patients = patients.set_index("patient_id")
        self.labs, self.conditions = labs, conditions
        self.memory = memory or MemoryStore()
        self.system_prompt = system_prompt

    def header(self, patient_id: str) -> str:
        p = self.patients.loc[patient_id]
        last = self.labs.loc[self.labs["patient_id"] == patient_id, "time"].max()
        age = int((last - p["birth_date"]).days / 365.25)
        conds = (self.conditions[self.conditions["patient_id"] == patient_id]["condition"]
                 .value_counts().head(8).index.tolist())
        return f"{p['gender']}, age {age}. Recorded diagnoses: {'; '.join(conds) or 'none'}."

    def plan(self, patient_id: str, question: str) -> dict:
        """Decide what the question is about and what we can actually answer from the records.

        kind = "out_of_scope" not about labs at all -> fixed answer, no model
               "overview"  about labs in general -> show abnormal labs first
               "labs"      some asked-for labs exist (missing ones are listed explicitly)
               "no_data"   labs were asked for but the patient has none of them
        """
        summ = lab_summary(self.labs, patient_id)
        asked = requested_labs(question)
        found = [lab for lab in asked if lab in set(summ["lab"])]
        missing = [lab for lab in asked if lab not in found]
        if not asked:
            if not OVERVIEW_WORDS.search(question):
                return {"kind": "out_of_scope", "selected": [], "missing": []}
            return {"kind": "overview", "selected": overview_labs(summ), "missing": []}
        if not found:
            return {"kind": "no_data", "selected": [], "missing": missing}
        return {"kind": "labs", "selected": found, "missing": missing}

    def build_messages(self, patient_id: str, question: str) -> tuple[list[dict], list[str]]:
        plan = self.plan(patient_id, question)
        selected = plan["selected"]
        block = lab_block(self.labs, patient_id, selected)
        if plan["missing"]:
            block += "\nNot in records (no results at all for this patient): " + ", ".join(plan["missing"])
        user = (f"PATIENT DATA\n{self.header(patient_id)}\nLabs:\n{block}\n\n"
                f"WHAT WE KNOW\n{self.memory.render(patient_id)}\n\n"
                f"QUESTION\n{question}")
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}], selected

    def answer(self, patient_id: str, question: str, remember: bool = True, **gen_kw) -> Turn:
        new_prefs = {}
        if remember and self.memory_llm is not None:
            new_prefs = extract_preferences(question, self.memory_llm)
            for k, v in new_prefs.items():
                self.memory.set_preference(patient_id, k, v)
        plan = self.plan(patient_id, question)
        messages, selected = self.build_messages(patient_id, question)
        if plan["kind"] == "out_of_scope":
            text = OUT_OF_SCOPE_ANSWER
        elif plan["kind"] == "no_data":
            # Nothing to explain: answer without the model, so there is nothing to hallucinate.
            text = no_data_answer(plan["missing"])
        elif self.mode == "facts":
            text = fact_sentences(self.labs, patient_id, selected, plan["missing"])
        else:
            text = self.llm(messages, **gen_kw)
        if remember:
            self.memory.log_turn(patient_id, question, selected, text)
        return Turn(patient_id, question, selected, messages, text, new_prefs)


# How missing labs are named to the user (the raw MIMIC names read badly in a sentence).
PLAIN_NAMES = {
    "Cholesterol, Total": "total cholesterol", "Cholesterol, LDL, Calculated": "LDL cholesterol",
    "Cholesterol, HDL": "HDL cholesterol", "Triglycerides": "triglycerides",
    "Thyroid Stimulating Hormone": "thyroid (TSH)", "% Hemoglobin A1c": "hemoglobin A1c", "INR(PT)": "INR",
}


def plain_list(labs: list[str]) -> str:
    names = [PLAIN_NAMES.get(lab, lab.lower()) for lab in labs]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def no_data_answer(missing: list[str]) -> str:
    return (f"I don't see any {plain_list(missing)} results in your records, so I can't tell you anything about them. "
            "If you've had these tests elsewhere, or would like them ordered, please ask your clinician.")
