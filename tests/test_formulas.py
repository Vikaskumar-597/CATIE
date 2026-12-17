import pandas as pd
from formula_engine import calculate_context_risk, calculate_behavior_deviation
from threatiq import calculate_threatiq


def test_context_risk_range():
    row = pd.Series({"login_anomaly": 1.0, "device_trust": 0.0,
                     "unusual_time": 1.0, "network_risk": 1.0,
                     "resource_risk": 1.0})
    assert calculate_context_risk(row) == 1.0


def test_behavior_deviation_constant_values():
    z, bounded, mean, std = calculate_behavior_deviation([0.5, 0.5, 0.5])
    assert list(z) == [0.0, 0.0, 0.0]
    assert list(bounded) == [0.0, 0.0, 0.0]
    assert mean == 0.5 and std == 0.0


def test_threatiq_output_range():
    frame = pd.DataFrame({
        "login_anomaly": [0.0, 1.0], "unusual_time": [0.0, 1.0],
        "device_trust": [1.0, 0.0], "network_risk": [0.0, 1.0],
        "resource_risk": [0.0, 1.0], "behavior_score": [0.0, 1.0],
        "data_transfer_risk": [0.0, 1.0],
    })
    result = calculate_threatiq(frame)
    assert result["threatiq_score"].between(0, 1).all()
