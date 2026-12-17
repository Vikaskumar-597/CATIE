"""CATIE mathematical definitions and reusable formula calculations.

All risk inputs are normalized to [0, 1]. ThreatIQ is a risk indicator,
not a calibrated probability of attack.
"""
import numpy as np
import pandas as pd

# Equal weights for the five context-risk indicators. Device trust is inverted
# because a lower trust value represents greater risk.
CONTEXT_WEIGHTS = {
    "login_anomaly": 1.0,
    "device_untrust": 1.0,
    "unusual_time": 1.0,
    "network_risk": 1.0,
    "resource_risk": 1.0,
}

FORMULAS = [
    ("1. Context Risk Score (CRS)",
     r"CRS = (sum(w_i * r_i)) / (sum(w_i))",
     "Weighted average of available contextual risk indicators."),
    ("2. Behavioral deviation (Z-score)",
     r"Z = (X - mu) / sigma",
     "Measures how far the observed behavior is from the uploaded-log baseline."),
    ("3. Bounded behavioral risk",
     r"B_c = min(1, abs(Z) / k)",
     "Converts deviation magnitude to a value between 0 and 1."),
    ("4. ThreatIQ adaptive fusion",
     r"T = alpha * CRS + beta * B_c; alpha + beta = 1",
     "Combines contextual risk and behavioral risk."),
    ("5. ThreatIQ Vector (TQV)",
     r"TQV = [L_a, U_t, D_t, N_r, R_r, B_s, D_r, T_s]",
     "Eight normalized values supplied to the classifier."),
    ("6. FT-Transformer classification",
     r"y_hat = f_theta(TQV)",
     "Maps the ThreatIQ Vector to a predicted class."),
    ("7. Softmax class probability",
     r"P(y=k|TQV) = exp(z_k) / sum_j(exp(z_j))",
     "Converts model logits into class confidence scores."),
    ("8. SHAP additive explanation",
     r"f(x) = phi_0 + sum_i(phi_i)",
     "Represents a model output as a baseline plus feature contributions."),
]


def calculate_context_risk(row):
    """CRS = sum(w_i*r_i)/sum(w_i), using the available context fields."""
    risk_values = {
        "login_anomaly": float(row["login_anomaly"]),
        "device_untrust": 1.0 - float(row["device_trust"]),
        "unusual_time": float(row["unusual_time"]),
        "network_risk": float(row["network_risk"]),
        "resource_risk": float(row["resource_risk"]),
    }
    numerator = sum(CONTEXT_WEIGHTS[name] * value for name, value in risk_values.items())
    denominator = sum(CONTEXT_WEIGHTS[name] for name in risk_values)
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def calculate_behavior_deviation(values, k=3.0):
    """Return per-event Z and bounded risk using the current file as baseline.

    This is an upload-level baseline, not a long-term per-user profile.
    If the file has insufficient variation, Z and bounded risk are zero.
    """
    values = np.asarray(values, dtype=float)
    mu = float(np.mean(values)) if len(values) else 0.0
    sigma = float(np.std(values, ddof=0)) if len(values) else 0.0
    if sigma <= 1e-12:
        z_scores = np.zeros(len(values), dtype=float)
    else:
        z_scores = (values - mu) / sigma
    bounded = np.minimum(1.0, np.abs(z_scores) / float(k)) if k > 0 else np.zeros(len(values))
    return z_scores, bounded, mu, sigma


def build_tqv(features, threatiq_scores):
    """Create the eight-dimensional CATIE ThreatIQ Vector."""
    return pd.DataFrame({
        "login_anomaly": features["login_anomaly"].astype(float),
        "unusual_time": features["unusual_time"].astype(float),
        "device_trust": features["device_trust"].astype(float),
        "network_risk": features["network_risk"].astype(float),
        "resource_risk": features["resource_risk"].astype(float),
        "behavior_score": features["behavior_score"].astype(float),
        "data_transfer_risk": features["data_transfer_risk"].astype(float),
        "threatiq_score": pd.Series(threatiq_scores, index=features.index).astype(float),
    }, index=features.index)
