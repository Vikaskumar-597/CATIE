import re
import pandas as pd
from preprocessing import extract_text_fields

IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")
BYTES_RE = re.compile(r"\b(\d+)\s*(?:bytes|byte|B)\b", re.I)

FAILED_TERMS = ("failed", "failure", "invalid password", "authentication error",
                "login denied", "access denied", "unauthorized")
SUCCESS_TERMS = ("accepted", "login successful", "authentication success",
                 "logged in", "session opened")

ATTACK_PATTERNS = {
    "Brute Force":        ("failed", "login failed", "invalid password", "authentication error", "login denied"),
    "Privilege Escalation": ("privilege escalation", "admin access", "sudo", "root access", "escalat"),
    "Data Exfiltration":  ("data transfer", "bytes", "exfil", "upload", "ftp", "sftp"),
    "Suspicious Network": ("suspicious ip", "malicious ip", "blacklisted", "tor", "proxy"),
    "Unauthorized Access":("unauthorized", "access denied", "forbidden", "permission denied"),
    "Unknown Device":     ("unknown device", "untrusted device", "new device"),
    "Lateral Movement":   ("lateral", "remote login", "rdp", "ssh", "smb"),
    "Normal Activity":    ("login successful", "accepted", "session opened", "logged in"),
}

def detect_attack_type(text):
    lower = text.lower()
    for attack, terms in ATTACK_PATTERNS.items():
        if attack == "Normal Activity":
            continue
        if any(term in lower for term in terms):
            return attack
    if any(term in lower for term in ATTACK_PATTERNS["Normal Activity"]):
        return "Normal Activity"
    return "Unknown"

def _count_terms(text, terms):
    lower = text.lower()
    return sum(lower.count(term) for term in terms)

def extract_features(df):
    """
    Converts each uploaded event into the canonical CATIE feature schema.
    Heuristic text-derived features are indicators, not ground-truth labels.
    """
    texts = extract_text_fields(df)
    rows = []

    for text in texts:
        lower = text.lower()
        failed = _count_terms(text, FAILED_TERMS)
        successful = _count_terms(text, SUCCESS_TERMS)
        ips = IP_RE.findall(text)
        times = TIME_RE.findall(text)
        byte_values = [int(x) for x in BYTES_RE.findall(text)]

        # Conservative event-level indicators. Values are normalized to [0, 1].
        login_anomaly = min(1.0, failed / 5.0)
        unusual_time = 1.0 if any(
            int(h) < 6 or int(h) >= 22 for h, _, _ in times
        ) else 0.0
        device_trust = 0.0 if any(
            term in lower for term in ("unknown device", "untrusted device", "new device")
        ) else 0.5
        network_risk = 0.8 if any(
            term in lower for term in ("tor", "malicious ip", "blacklisted", "suspicious ip")
        ) else (0.3 if len(set(ips)) > 1 else 0.0)
        resource_risk = 0.8 if any(
            term in lower for term in ("privilege escalation", "sensitive file", "admin access")
        ) else (0.3 if "access" in lower else 0.0)
        behavior_score = min(1.0, failed / max(1, failed + successful))
        transfer = max(byte_values, default=0)
        data_transfer_risk = min(1.0, transfer / 10_000_000.0)
        rows.append({
            "login_anomaly": login_anomaly,
            "unusual_time": unusual_time,
            "device_trust": device_trust,
            "network_risk": network_risk,
            "resource_risk": resource_risk,
            "behavior_score": behavior_score,
            "data_transfer_risk": data_transfer_risk,
            "attack_type": detect_attack_type(text),
        })

    return pd.DataFrame(rows)
