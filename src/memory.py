"""Per-patient long-term memory backed by SQLite.

Two kinds of memory:
- preferences: stable facts the user told us (reading level, goals, context). Key/value, latest wins.
- history: what we already discussed (question, labs covered, short answer), so the agent can
  build on earlier turns instead of repeating itself.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

# Preference keys the agent understands. Anything else is ignored by the extractor.
PREFERENCE_KEYS = {
    "reading_level": "plain (no jargon) or technical",
    "goals": "health goals the user mentioned, e.g. 'lower my blood sugar'",
    "context": "life context relevant to labs, e.g. 'training for a marathon', 'vegetarian'",
    "already_knows": "things the user says they already understand, e.g. 'I know what A1c is'",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS preferences (
    patient_id TEXT, key TEXT, value TEXT, updated_at TEXT,
    PRIMARY KEY (patient_id, key)
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT, ts TEXT, question TEXT, labs TEXT, answer TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: str = ":memory:"):
        # check_same_thread=False: Streamlit and FastAPI may call from different threads
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    # --- preferences -------------------------------------------------------
    def set_preference(self, patient_id: str, key: str, value: str) -> None:
        if key not in PREFERENCE_KEYS:
            raise ValueError(f"unknown preference key: {key}")
        self.conn.execute(
            "INSERT OR REPLACE INTO preferences VALUES (?, ?, ?, ?)",
            (patient_id, key, value, _now()),
        )
        self.conn.commit()

    def preferences(self, patient_id: str) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT key, value FROM preferences WHERE patient_id = ?", (patient_id,)
        ).fetchall()
        return dict(rows)

    # --- history -----------------------------------------------------------
    def log_turn(self, patient_id: str, question: str, labs: list[str], answer: str) -> None:
        self.conn.execute(
            "INSERT INTO history (patient_id, ts, question, labs, answer) VALUES (?, ?, ?, ?, ?)",
            (patient_id, _now(), question, json.dumps(labs), answer),
        )
        self.conn.commit()

    def history(self, patient_id: str, n: int = 3) -> list[dict]:
        rows = self.conn.execute(
            "SELECT question, labs, answer FROM history WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
            (patient_id, n),
        ).fetchall()
        return [{"question": q, "labs": json.loads(l), "answer": a} for q, l, a in reversed(rows)]

    def labs_discussed(self, patient_id: str) -> set[str]:
        rows = self.conn.execute("SELECT labs FROM history WHERE patient_id = ?", (patient_id,)).fetchall()
        return {lab for (l,) in rows for lab in json.loads(l)}

    def clear(self, patient_id: str) -> None:
        self.conn.execute("DELETE FROM preferences WHERE patient_id = ?", (patient_id,))
        self.conn.execute("DELETE FROM history WHERE patient_id = ?", (patient_id,))
        self.conn.commit()

    # --- rendering for the prompt -------------------------------------------
    def render(self, patient_id: str, n_history: int = 3, answer_chars: int = 200) -> str:
        prefs = self.preferences(patient_id)
        hist = self.history(patient_id, n_history)
        if not prefs and not hist:
            return "No previous conversations with this user."
        lines = []
        if prefs:
            lines.append("What the user told us before:")
            lines += [f"- {k}: {v}" for k, v in prefs.items()]
        if hist:
            lines.append("Recent conversation (oldest first):")
            for h in hist:
                short = h["answer"][:answer_chars].replace("\n", " ")
                lines.append(f"- Q: {h['question']} | labs: {', '.join(h['labs']) or 'none'} | we said: {short}...")
        return "\n".join(lines)


EXTRACT_PROMPT = """Read the user's message and extract any lasting preferences or facts about them.
Allowed keys:
{keys}
Return only JSON, an object with zero or more of these keys and short string values.
Return {{}} if the message contains none. Do not include the question itself or lab values.

Message: {message}"""


def extract_preferences(message: str, llm) -> dict[str, str]:
    """Ask an LLM to pull preferences out of a user message. Unknown keys are dropped."""
    keys = "\n".join(f"- {k}: {d}" for k, d in PREFERENCE_KEYS.items())
    raw = llm([{"role": "user", "content": EXTRACT_PROMPT.format(keys=keys, message=message)}])
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return {k: str(v) for k, v in data.items() if k in PREFERENCE_KEYS and v}
