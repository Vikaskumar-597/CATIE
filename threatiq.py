import pandas as pd
from config import ALPHA, BETA
from formula_engine import calculate_context_risk, calculate_behavior_deviation
from utils import clamp


def calculate_threatiq(features):
    """Calculate CRS, Z-score, bounded behavior risk and ThreatIQ fusion.

    CRS = sum(w_i*r_i)/sum(w_i)
    Z = (X-mu)/sigma
    B_c = min(1, abs(Z)/k)
    T = alpha*CRS + beta*B_c
    """
    if abs((ALPHA + BETA) - 1.0) > 1e-9 or ALPHA < 0 or BETA < 0:
        raise ValueError("ThreatIQ weights must be non-negative and sum to 1.")

    behavior_values = features["behavior_score"].astype(float).to_numpy()
    z_scores, bounded_behavior, behavior_mean, behavior_std = calculate_behavior_deviation(
        behavior_values, k=3.0
    )
    rows = []
    for position, (_, row) in enumerate(features.iterrows()):
        context_risk = calculate_context_risk(row)
        behavior_risk = float(bounded_behavior[position])
        score = clamp(ALPHA * context_risk + BETA * behavior_risk)
        rows.append({
            "context_risk": context_risk,
            "behavior_z_score": float(z_scores[position]),
            "behavior_mean": behavior_mean,
            "behavior_std": behavior_std,
            "behavior_risk": behavior_risk,
            "threatiq_score": score,
        })
    return pd.DataFrame(rows, index=features.index)
