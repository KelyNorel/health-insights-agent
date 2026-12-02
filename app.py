"""Streamlit chat: pick a patient, ask about your labs, see what the agent remembers.

Run from the project root:  streamlit run app.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.agent import HealthInsightsAgent
from src.fhir_data import lab_summary, load_conditions, load_labs, load_patients
from src.llm import FakeLLM
from src.memory import MemoryStore

st.set_page_config(page_title="Health Insights Agent", page_icon="🩺", layout="wide")


@st.cache_resource
def data():
    return load_patients(), load_labs(), load_conditions()


@st.cache_resource
def memory():
    path = os.environ.get("HIA_MEMORY_DB", str(ROOT / "data" / "memory.db"))
    return MemoryStore(path)


@st.cache_resource
def get_llm(name: str):
    if name.startswith("Facts only"):
        return None
    if name == "Fake (no model)":
        return FakeLLM()
    if name.startswith("Claude Haiku"):
        from src.llm import ClaudeLLM
        return ClaudeLLM("claude-haiku-5-5")
    if name.startswith("Claude"):
        from src.llm import ClaudeLLM
        return ClaudeLLM("claude-sonnet-5-5")
    from src.llm import HFChatLLM
    adapter = None
    if "+ DPO" in name:
        adapter = str(ROOT / "models" / "fold0_B_relaxed")   # best DPO arm on fold 0 (notebook 05)
    return HFChatLLM("Qwen/Qwen2.5-0.5B-Instruct", adapter_path=adapter)


@st.cache_resource
def get_extractor():
    try:
        from src.llm import ClaudeLLM
        return ClaudeLLM("claude-haiku-5-5", max_tokens=200)
    except Exception:
        return None


patients, labs, conditions = data()
mem = memory()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Session")
    label = {p: f"{g}, {m}" for p, g, m in zip(patients["patient_id"], patients["gender"], patients["mrn"])}
    pid = st.selectbox("Patient", patients["patient_id"], format_func=lambda p: label[p])
    model_name = st.radio("Answer with", ["Facts only (no model)", "Claude Haiku", "Claude Sonnet (reference)",
                                          "Qwen2.5-0.5B (base)", "Qwen2.5-0.5B + DPO", "Fake (no model)"])
    use_extractor = st.checkbox("Learn preferences from messages (Claude Haiku)", value=True)

    st.subheader("What the agent remembers")
    prefs = mem.preferences(pid)
    st.markdown("**Preferences**  \n" + ("  \n".join(f"- {k}: {v}" for k, v in prefs.items())
                                         if prefs else "none yet"))
    hist = mem.history(pid, n=50)
    st.markdown(f"**Conversation**: {len(hist)} earlier turn(s)")
    for h in hist[-3:]:
        st.caption(f"Q: {h['question']}  \nlabs: {', '.join(h['labs']) or 'none'}")
    discussed = mem.labs_discussed(pid)
    st.caption("Labs discussed: " + (", ".join(sorted(discussed)) if discussed else "none"))
    if st.button("Forget this patient"):
        mem.clear(pid)
        st.session_state.pop(f"chat_{pid}", None)
        st.rerun()

    with st.expander("Lab summary"):
        st.dataframe(lab_summary(labs, pid)[["lab", "latest", "unit", "flag", "trend"]], hide_index=True)

# ---------------- chat ----------------
st.title("🩺 Ask about your labs")
st.caption("Demo on de-identified MIMIC-IV data. Not medical advice.")

agent = HealthInsightsAgent(get_llm(model_name), patients, labs, conditions, memory=mem,
                            memory_llm=get_extractor() if use_extractor else None,
                            mode="facts" if model_name.startswith("Facts only") else "model")

key = f"chat_{pid}"
st.session_state.setdefault(key, [])
for m in st.session_state[key]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"].replace("\n", "  \n"))   # keep one line per fact
        if m.get("details"):
            with st.expander("Why this answer"):
                st.json(m["details"])

if question := st.chat_input("e.g. How is my blood sugar? Please keep it simple."):
    st.session_state[key].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Reading your results..."):
            plan = agent.plan(pid, question)
            turn = agent.answer(pid, question)
        st.markdown(turn.answer.replace("\n", "  \n"))
        details = {"plan": plan["kind"], "labs used": turn.labs, "not in records": plan["missing"],
                   "new preferences": turn.new_preferences, "model": model_name}
        with st.expander("Why this answer"):
            st.json(details)
    st.session_state[key].append({"role": "assistant", "content": turn.answer, "details": details})
    st.rerun()
