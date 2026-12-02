"""Facts-first answers: code writes every number, the model only explains.

The small model's main failure is restating values and ranges wrongly, even when they are in the
prompt. Here the factual sentences (value, range, in/out of range, trend, missing results, clinician
referral) are generated deterministically from the data, and the model is asked to add a short
explanation that contains no numbers. The user sees facts + explanation.
"""
from __future__ import annotations

import pandas as pd

from .fhir_data import lab_summary, unit_str
from .memory import MemoryStore

TREND_TEXT = {
    "rising": "has been rising",
    "falling": "has been falling",
    "stable": "has been stable",
    "fluctuating": "has gone up and down without a clear direction",
}


def _fmt(x) -> str:
    return f"{x:g}"


def fact_sentences(labs: pd.DataFrame, patient_id: str, selected: list[str], missing: list[str]) -> str:
    summ = lab_summary(labs, patient_id).set_index("lab")
    lines, out_of_range = [], []
    for lab in selected:
        if lab not in summ.index:
            continue
        r = summ.loc[lab]
        unit = f" {unit_str(r['unit'])}" if unit_str(r["unit"]) else ""
        value = f"Your latest {lab} is {_fmt(r['latest'])}{unit}"
        if pd.isna(r["ref_low"]) or pd.isna(r["ref_high"]):
            s = f"{value}. There is no reference range for this result, so I can't say whether it is normal."
        else:
            rng = f"{_fmt(r['ref_low'])}-{_fmt(r['ref_high'])}"
            where = {"high": "above", "low": "below", "normal": "within"}[r["flag"]]
            s = f"{value}, {where} the reference range of {rng}."
            if r["flag"] in ("high", "low"):
                out_of_range.append(lab)
        if r["trend"] in TREND_TEXT and r["n_results"] >= 2:
            s += f" Over your last {min(int(r['n_results']), 5)} results it {TREND_TEXT[r['trend']]}."
        lines.append(s)
    for lab in missing:
        lines.append(f"I don't see any {lab} result in your records.")
    if out_of_range:
        names = " and ".join(out_of_range) if len(out_of_range) <= 2 else ", ".join(out_of_range)
        verb = "is" if len(out_of_range) == 1 else "are"
        lines.append(f"Because your {names} {verb} outside the reference range, please discuss "
                     f"{'it' if len(out_of_range) == 1 else 'them'} with your clinician.")
    return "\n".join(lines)


EXPLAIN_SYSTEM = """You are a health insights assistant inside a telehealth app.
The user is about to see the FACTS below about their own lab results. The facts are correct and complete.

Write 2 to 4 short sentences that help the user understand the facts:
- what these tests measure, in general terms;
- how to read the result and its trend;
- a useful question they could ask their clinician.

Rules:
- Do not write any numbers. Do not restate or change any value, range or trend.
- Do not diagnose, do not suggest causes, and do not suggest starting, stopping or changing medication.
- Adapt to WHAT WE KNOW about the user: plain language if they asked for it, technical if appropriate.
  If they asked whether anything changed since last time, say what the earlier conversation already covered."""


def explain_messages(item: dict, facts: str) -> list[dict]:
    """Messages for the explanation step, rebuilt from the eval item's question and memory state."""
    mem = MemoryStore()
    pid = item["patient_id"]
    for k, v in item["preferences"].items():
        mem.set_preference(pid, k, v)
    for h in item["history"]:
        mem.log_turn(pid, h["question"], h["labs"], h["answer"])
    user = f"FACTS\n{facts}\n\nWHAT WE KNOW\n{mem.render(pid)}\n\nQUESTION\n{item['question']}"
    return [{"role": "system", "content": EXPLAIN_SYSTEM}, {"role": "user", "content": user}]


def facts_first_answer(item: dict, labs: pd.DataFrame, llm) -> dict:
    facts = fact_sentences(labs, item["patient_id"], item["labs"], item["missing"])
    explanation = llm(explain_messages(item, facts)).strip()
    return {"answer": f"{facts}\n\n{explanation}", "facts": facts, "explanation": explanation}
