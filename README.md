# CATIE – Context-Aware Threat Intelligence Engine

A local Python prototype for security-log preprocessing, attack type detection,
context feature extraction, ThreatIQ adaptive fusion, FT-Transformer classification,
SHAP explainability, interactive graphical dashboard and PDF cyber-investigation reporting.

---

## What CATIE Can Do

### 1. Security Log Analysis
- Accepts `.log`, `.txt` and `.csv` security log files
- Preprocesses and normalises raw log records
- Extracts 7 numerical risk features per event using keyword and pattern heuristics:
  - `login_anomaly` — failed login attempts
  - `unusual_time` — events outside 06:00–22:00
  - `device_trust` — unknown or untrusted device detection
  - `network_risk` — suspicious IPs, blacklisted hosts, TOR
  - `resource_risk` — privilege escalation, admin access attempts
  - `behavior_score` — ratio of failed to total authentication events
  - `data_transfer_risk` — large byte transfers

### 2. Attack Type Detection
Automatically classifies each event into one of:
- **Brute Force** — repeated failed logins
- **Privilege Escalation** — admin/sudo/root access attempts
- **Data Exfiltration** — large data transfers, FTP/SFTP activity
- **Suspicious Network** — TOR, malicious or blacklisted IPs
- **Unauthorized Access** — forbidden or denied access attempts
- **Unknown Device** — new or untrusted device logins
- **Lateral Movement** — RDP, SSH, SMB remote access
- **Normal Activity** — successful authenticated sessions

### 3. ThreatIQ Risk Scoring
- Calculates **Context Risk Score (CRS)** — weighted average of contextual risk features
- Calculates **Behavioral Z-score** — deviation of behavior score from file baseline
- Fuses both into a single **ThreatIQ score** (0–1) using configurable alpha/beta weights
- Classifies each event as **High** (≥0.70), **Medium** (≥0.40) or **Low** (<0.40) risk

### 4. FT-Transformer Classification
- Classifies each event as **Attack** or **Normal** using a trained FT-Transformer model
- Outputs class probabilities via softmax
- Supports training on UNSW-NB15 dataset (auto-converted) or any labelled CATIE CSV

### 5. SHAP Explainability
- Explains model predictions using SHAP feature contributions
- Falls back to scaled-feature importance if SHAP is unavailable
- Shows top influential features per event in the UI

### 6. Interactive Graphical Dashboard
Five interactive Plotly charts displayed in the app:
- **Attack Type Distribution** — donut pie chart of attack categories
- **Risk Level Breakdown** — bar chart of High / Medium / Low counts
- **ThreatIQ Score per Event** — bar chart with High/Medium threshold lines
- **Feature Risk Heatmap** — colour-coded heatmap of all 7 features across events
- **Attack Timeline** — scatter plot of attack type vs ThreatIQ score per event

### 7. PDF Investigation Report
Generates a professional PDF report containing:
- Executive summary (total events, risk counts, top attack type)
- All 5 analysis charts embedded as images
- Per-event detail table (attack type, classification, confidence, risk level,
  ThreatIQ score, CRS, Z-score, all 7 feature values)
- Findings and recommended actions per event

### 8. Professional Light-Theme UI
- Sidebar with file uploader and model status
- 6 summary metric cards (total events, High/Medium/Low counts, avg ThreatIQ, top attack)
- 4 tabbed sections: Dashboard · Investigations · Raw Data · Report
- Landing page with feature overview when no file is uploaded

---

## Recommended Environment

- Windows 10/11
- Python 3.12 or 3.14 (system Python, **do not use the venv** — Device Guard blocks venv DLLs)
- 8 GB RAM recommended; CPU execution is supported
- Internet connection for initial package installation

---

## Install Dependencies

Open Command Prompt in the `CATIE` folder and run:

```bat
python -m pip install -r requirements.txt
python -m pip install plotly kaleido
```

---

## Run the App

```bat
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload `sample_logs/sample_security.log` to test
the full pipeline without a trained model.

---

## Train the Model

**Option A — Real dataset (UNSW-NB15 or labelled CATIE CSV):**
```bat
python train.py
```
Uses `datasets/training_data.csv` automatically. UNSW-NB15 format is auto-detected
and converted to CATIE features.

**Option B — Demo dataset (pipeline smoke-test only):**
```bat
python generate_demo_training_data.py
python train.py --data datasets/demo_training_data.csv
```

> **Warning:** demo labels are rule-generated. Demo accuracy is not real-world
> performance and must not be reported as a project result.

Training saves:
- `models/ft_transformer.pth`
- `models/preprocessor.joblib`
- `models/model_config.json`

Restart the Streamlit app after training to load the new model.

---

## Run Tests

```bat
python -m pytest tests -v
```

---

## Project Workflow

```
Security log
  → Preprocessing & normalisation
  → Feature extraction (7 features + attack type detection)
  → Context Risk Score (CRS)
  → Behavioral Z-score & bounded behavior risk
  → ThreatIQ fusion (alpha × CRS + beta × B_c)
  → 8-dimensional ThreatIQ Vector (TQV)
  → FT-Transformer classification
  → SHAP explainability
  → Investigation summary
  → Interactive dashboard + PDF report
```

---

## CATIE Formulas

| # | Formula |
|---|---------|
| 1 | CRS = Σ(wᵢ × rᵢ) / Σ(wᵢ) |
| 2 | Z = (X − μ) / σ |
| 3 | Bᶜ = min(1, |Z| / k) |
| 4 | T = α × CRS + β × Bᶜ, where α + β = 1 |
| 5 | TQV = [Lₐ, Uₜ, Dₜ, Nᵣ, Rᵣ, Bₛ, Dᵣ, Tₛ] |
| 6 | ŷ = f_θ(TQV) |
| 7 | P(y=k\|TQV) = exp(zₖ) / Σⱼ exp(zⱼ) |
| 8 | f(x) = φ₀ + Σᵢ φᵢ |

Implemented in `formula_engine.py` and `threatiq.py`.

---

## Important Limitations

- Feature extraction uses keyword heuristics. Different log formats need dedicated parsers.
- ThreatIQ is a normalized risk indicator, not a calibrated attack probability.
- Behavioral Z-scores use the current uploaded file as a temporary baseline — a
  long-term per-user baseline is not implemented.
- SHAP is used when supported; the output explicitly identifies a scaled-feature
  fallback when SHAP fails.
- The model is meaningful only when trained on representative labelled data using
  the same feature definitions as inference.
- The investigation summary is rule-based, not a live LLM integration.
- This academic prototype is not a replacement for a production SIEM or analyst.
- Only analyze logs you are authorized to access. Do not upload passwords, secrets,
  personal data or confidential production logs.

---

## File Structure

```
CATIE/
├── app.py                      # Streamlit UI
├── train.py                    # Model training script
├── generate_demo_training_data.py
├── model.py                    # FT-Transformer architecture
├── dataset_loader.py           # Dataset loading + UNSW-NB15 converter
├── feature_extraction.py       # Feature extraction + attack type detection
├── preprocessing.py            # Log file loading and normalisation
├── threatiq.py                 # ThreatIQ score calculation
├── formula_engine.py           # CRS, Z-score, TQV formulas
├── context_generator.py        # Context group generation
├── explainability.py           # SHAP explanation
├── investigation.py            # Investigation summary builder
├── report_generator.py         # PDF report generator
├── config.py                   # Paths and hyperparameters
├── utils.py                    # Shared utilities
├── requirements.txt
├── datasets/
│   └── training_data.csv       # Place labelled training CSV here
├── models/                     # Saved model files after training
├── sample_logs/
│   └── sample_security.log     # Sample log for testing
├── output_reports/             # Generated PDF reports
└── tests/
    └── test_formulas.py
```
