import pytest

from src.predict import predict_failure


def test_prediction_returns_expected_fields():
    sample = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0
    }

    result = predict_failure(sample)

    assert "failure_prediction" in result
    assert "failure_probability" in result
    assert "risk_level" in result
    assert "threshold_used" in result


def test_prediction_probability_is_valid():
    sample = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0
    }

    result = predict_failure(sample)

    assert 0 <= result["failure_probability"] <= 1


def test_prediction_uses_configured_threshold():
    sample = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0
    }

    result = predict_failure(sample, threshold=0.6)

    assert result["threshold_used"] == 0.6