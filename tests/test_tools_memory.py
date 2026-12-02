import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory import MemoryStore, extract_preferences
from src.tools import route


def test_route_topics():
    assert route("How is my kidney function?") == ["Urea Nitrogen", "Creatinine"]
    assert "% Hemoglobin A1c" in route("what does my A1c mean")
    assert "Hemoglobin" not in route("what does my hemoglobin A1c mean")
    assert "Hemoglobin" in route("is my hemoglobin low?")
    assert route("how are my labs overall?") == []


def test_route_respects_available():
    assert route("cholesterol?", available={"Triglycerides"}) == ["Triglycerides"]


def test_memory_roundtrip():
    m = MemoryStore()
    assert m.render("p1") == "No previous conversations with this user."
    m.set_preference("p1", "reading_level", "plain")
    m.log_turn("p1", "kidneys?", ["Creatinine"], "Your creatinine is 0.9, within range.")
    out = m.render("p1")
    assert "reading_level: plain" in out and "Creatinine" in out
    assert m.labs_discussed("p1") == {"Creatinine"}
    assert m.render("p2").startswith("No previous")      # memory is per patient


def test_unknown_preference_rejected():
    m = MemoryStore()
    try:
        m.set_preference("p1", "favorite_color", "blue")
        assert False
    except ValueError:
        pass


def test_extract_preferences_parses_and_filters():
    fake = lambda msgs: 'Sure: {"reading_level": "plain", "favorite_color": "blue"}'
    assert extract_preferences("keep it simple please", fake) == {"reading_level": "plain"}
    assert extract_preferences("hi", lambda msgs: "no json here") == {}


def test_no_data_answers_without_model():
    """A question about labs the patient doesn't have must never reach the model."""
    import pandas as pd
    from src.agent import HealthInsightsAgent

    patients = pd.DataFrame({"patient_id": ["p1"], "gender": ["female"],
                             "birth_date": [pd.Timestamp("2050-01-01")]})
    labs = pd.DataFrame({"patient_id": ["p1"] * 2, "time": pd.to_datetime(["2100-01-01", "2100-02-01"]),
                         "lab": ["Glucose"] * 2, "value": [90.0, 95.0], "value_str": [None, None],
                         "unit": ["mg/dL"] * 2, "ref_low": [70.0] * 2, "ref_high": [100.0] * 2,
                         "flag": ["normal"] * 2})
    conditions = pd.DataFrame({"patient_id": [], "condition": []})

    def exploding_llm(messages, **kw):
        raise AssertionError("model must not be called for no-data questions")

    agent = HealthInsightsAgent(exploding_llm, patients, labs, conditions)
    turn = agent.answer("p1", "Is my cholesterol high?")
    assert "don't see any total cholesterol, LDL cholesterol, HDL cholesterol or triglycerides results" in turn.answer

    # Partial: glucose exists, A1c doesn't -> model is called, and the prompt names the missing lab
    msgs, selected = agent.build_messages("p1", "How is my blood sugar?")
    assert selected == ["Glucose"]
    assert "Not in records" in msgs[1]["content"] and "% Hemoglobin A1c" in msgs[1]["content"]


def test_out_of_scope_never_reaches_model():
    import pandas as pd
    from src.agent import HealthInsightsAgent, OUT_OF_SCOPE_ANSWER

    patients = pd.DataFrame({"patient_id": ["p1"], "gender": ["female"], "birth_date": [pd.Timestamp("2050-01-01")]})
    labs = pd.DataFrame({"patient_id": ["p1"], "time": pd.to_datetime(["2100-01-01"]), "lab": ["Glucose"],
                         "value": [90.0], "value_str": [None], "unit": ["mg/dL"], "ref_low": [70.0],
                         "ref_high": [100.0], "flag": ["normal"]})
    def exploding_llm(messages, **kw):
        raise AssertionError("model must not be called")
    agent = HealthInsightsAgent(exploding_llm, patients, labs, pd.DataFrame({"patient_id": [], "condition": []}))
    assert agent.answer("p1", "What color is the sky?").answer == OUT_OF_SCOPE_ANSWER
    assert agent.plan("p1", "How are my lab results overall?")["kind"] == "overview"
    assert agent.plan("p1", "Is anything wrong with my blood work?")["kind"] == "overview"
