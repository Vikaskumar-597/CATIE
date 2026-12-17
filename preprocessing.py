import os
import re
import pandas as pd
from config import INPUT_DIR

TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\b"
)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

def load_log_file(source):
    """Load an uploaded Streamlit file object or a filesystem path."""
    name = getattr(source, "name", str(source))
    ext = os.path.splitext(name)[1].lower()

    if ext == ".csv":
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
    elif ext in (".log", ".txt"):
        if hasattr(source, "read"):
            raw = source.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
        else:
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        df = pd.DataFrame({"raw_log": lines})
    else:
        raise ValueError("Supported input formats are .log, .txt and .csv")

    if df.empty:
        raise ValueError("The uploaded log file contains no records.")

    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.drop_duplicates().reset_index(drop=True)
    return df

def normalize_log_records(df):
    """Basic safe cleanup; preserves raw log text for downstream parsing."""
    result = df.copy()
    result = result.replace(r"^\s*$", pd.NA, regex=True)
    result = result.dropna(how="all").reset_index(drop=True)
    if "raw_log" in result.columns:
        result["raw_log"] = result["raw_log"].astype(str).str.strip()
    return result

def extract_text_fields(df):
    texts = []
    for _, row in df.iterrows():
        texts.append(" ".join(str(v) for v in row.values if pd.notna(v)))
    return texts
