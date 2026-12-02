import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fhir_data import lab_trend


def series(values, days=None, lo=0.0, hi=10.0):
    days = days if days is not None else list(range(len(values)))
    return pd.DataFrame({"value": values, "time": pd.to_datetime("2100-01-01") + pd.to_timedelta(days, unit="D"),
                         "ref_low": lo, "ref_high": hi})


def test_basic_directions():
    assert lab_trend(series([1, 2, 3, 4, 5])) == "rising"
    assert lab_trend(series([5, 4, 3, 2, 1])) == "falling"
    assert lab_trend(series([5, 5.1, 4.9, 5, 5.05])) == "stable"
    assert lab_trend(series([5])) == "single value"


def test_endpoints_do_not_decide():
    # first and last are equal, but the series clearly rose in between and stayed: not "stable" by endpoints
    assert lab_trend(series([1, 4, 5, 6, 1])) == "fluctuating"
    # INR-like: up then partly down; the regression still says rising
    assert lab_trend(series([1.1, 1.5, 3.3, 5.2, 3.0], lo=0.9, hi=1.1)) == "rising"


def test_noisy_series_is_fluctuating():
    assert lab_trend(series([252, 147, 111, 333, 279], lo=70, hi=100)) == "fluctuating"


def test_unit_str_handles_missing():
    from src.fhir_data import unit_str
    assert unit_str(None) == "" and unit_str(float("nan")) == "" and unit_str("mg/dL") == "mg/dL"
