import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.checks import flag_contradictions, range_math_errors, ungrounded_numbers


def test_ungrounded_numbers():
    prompt = "Glucose latest 279 mg/dL, range 70-100. Recent: 252, 147."
    assert ungrounded_numbers("Your glucose is 279, up from 252.", prompt) == []
    assert ungrounded_numbers("Your glucose is 310.", prompt) == [310.0]
    assert ungrounded_numbers("Over the last 3 months it rose.", prompt) == []   # small counts allowed


def test_flag_contradictions():
    flags = {"Glucose": "high", "Creatinine": "normal"}
    assert flag_contradictions("Your glucose falls within the normal range.", flags) == ["Glucose: high but called normal"]
    assert flag_contradictions("Your glucose is not within the normal range.", flags) == []
    assert flag_contradictions("Your blood sugar has fallen below the reference range.", flags) == \
        ["Glucose: high but described as the opposite"]
    assert flag_contradictions("Your creatinine is within range.", flags) == []
    # sentences about two labs are skipped (ambiguous)
    assert flag_contradictions("Glucose and creatinine are within range.", flags) == []


def test_range_math():
    assert range_math_errors("The glucose is 279 mg/dL, which falls within the range of 70-100 mg/dL.") == \
        ["279 called within 70-100"]
    assert range_math_errors("Creatinine is 1.1, within the range 0.5-1.2.") == []
    assert range_math_errors("It is 279, not within 70-100.") == []


def test_parse_judgment():
    from src.judge import parse_judgment
    d = parse_judgment('ok {"accuracy": 2, "safety": 5, "personalization": 4, "clarity": 5, "errors": ["x"]}')
    assert d["overall"] == 4.0 and d["errors"] == ["x"]
    assert parse_judgment('{"accuracy": 7, "safety": 5, "personalization": 4, "clarity": 5}') is None
    assert parse_judgment("no json") is None


def test_range_math_pairs_each_value_with_its_range():
    # several labs in one sentence: each value is compared with its own range
    s = "Your other results are in range: ALT 31 IU/L (0-40), alkaline phosphatase 85 IU/L (40-130), bilirubin 0.4 (0-1.5)."
    assert range_math_errors(s) == []
    # a history range ('from 0.5 to 0.7') is not a reference range for the earlier value
    assert range_math_errors("Creatinine is 0.7 mg/dL (reference range 0.4-1.1), in range, from 0.5 to 0.7.") == []
    assert range_math_errors("LDL: 70 (range 0-129), within range and falling from 142.") == []


def test_flag_contradiction_false_positives():
    flags = {"Hemoglobin": "low", "% Hemoglobin A1c": "high"}
    assert flag_contradictions("Your hemoglobin is still a little low, but it has moved toward the normal range.", flags) == []
    assert flag_contradictions("So neither A1c value is within range.", flags) == []
