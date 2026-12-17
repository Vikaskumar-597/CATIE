import pandas as pd
from formula_engine import calculate_context_risk


def generate_context(features):
    """Build the six CATIE context groups from extracted event features."""
    contexts = []
    for _, row in features.iterrows():
        contexts.append({
            "user": {"login_anomaly": float(row["login_anomaly"]),
                     "behavior_score": float(row["behavior_score"])},
            "device": {"device_trust": float(row["device_trust"])},
            "time": {"unusual_time": float(row["unusual_time"])},
            "network": {"network_risk": float(row["network_risk"])},
            "resource": {"resource_risk": float(row["resource_risk"])},
            "behavior": {"behavior_score": float(row["behavior_score"]),
                         "data_transfer_risk": float(row["data_transfer_risk"])},
        })
    return contexts


def add_context_features(features, contexts):
    result = features.copy()
    result["context_risk"] = [calculate_context_risk(row) for _, row in features.iterrows()]
    return result
