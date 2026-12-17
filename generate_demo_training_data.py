"""Create synthetic rows ONLY to smoke-test the training pipeline.

These labels are generated from a simple rule. They are not real observations,
not a validated dataset, and must never be used to report project accuracy.
"""
import os
import numpy as np
import pandas as pd
from config import DATASET_DIR, FEATURE_COLUMNS


def main():
    rng = np.random.default_rng(42)
    n = 600
    data = {
        "login_anomaly": rng.random(n),
        "unusual_time": rng.integers(0, 2, n).astype(float),
        "device_trust": rng.random(n),
        "network_risk": rng.random(n),
        "resource_risk": rng.random(n),
        "behavior_score": rng.random(n),
        "data_transfer_risk": rng.random(n),
    }
    frame = pd.DataFrame(data)
    device_untrust = 1.0 - frame["device_trust"]
    crs = (frame["login_anomaly"] + device_untrust + frame["unusual_time"] +
           frame["network_risk"] + frame["resource_risk"]) / 5.0
    behavior_risk = frame["behavior_score"]
    frame["threatiq_score"] = 0.6 * crs + 0.4 * behavior_risk
    # Synthetic labels are intentionally rule-derived to exercise the code only.
    frame["label"] = np.where(frame["threatiq_score"] >= 0.48, "Attack", "Normal")
    path = os.path.join(DATASET_DIR, "demo_training_data.csv")
    frame[FEATURE_COLUMNS + ["label"]].to_csv(path, index=False)
    print(f"Created {path} with {n} synthetic rows.")
    print("DEMO ONLY: labels are rule-generated. Do not use these results as real accuracy evidence.")


if __name__ == "__main__":
    main()
