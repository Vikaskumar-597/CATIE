def build_investigation(row, prediction, confidence, explanation, explanation_method):
    score = float(row["threatiq_score"])
    if score >= 0.70:
        risk = "High"
        action = "Prioritize investigation; verify the account, device and source network."
    elif score >= 0.40:
        risk = "Medium"
        action = "Review the event and correlate it with nearby authentication and network logs."
    else:
        risk = "Low"
        action = "Continue monitoring and retain the event for correlation."

    top_features = [
        {"feature": str(name), "contribution": float(value)}
        for name, value in explanation[:5]
    ]
    return {
        "classification": str(prediction),
        "confidence": float(confidence),
        "risk_level": risk,
        "threatiq_score": score,
        "context_risk": float(row["context_risk"]),
        "behavior_risk": float(row["behavior_risk"]),
        "explanation_method": explanation_method,
        "top_features": top_features,
        "finding": (
            f"The classifier predicted '{prediction}'. "
            f"The CATIE ThreatIQ risk indicator is {score:.3f} ({risk})."
        ),
        "recommended_action": action,
    }
