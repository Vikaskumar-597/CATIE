import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import plotly.express as px
import plotly.graph_objects as go

from config import MODEL_PATH, PREPROCESSOR_PATH, CONFIG_PATH, FEATURE_COLUMNS
from preprocessing import load_log_file, normalize_log_records
from feature_extraction import extract_features
from context_generator import generate_context
from threatiq import calculate_threatiq
from formula_engine import build_tqv
from model import FTTransformer
from explainability import explain_prediction
from investigation import build_investigation
from report_generator import generate_pdf_report

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="CATIE", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
[data-testid="stAppViewContainer"] { background: #f4f6fb; }
[data-testid="stSidebar"]          { background: #ffffff; border-right: 1px solid #e0e4ef; }
[data-testid="stHeader"]           { background: transparent; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #e0e4ef;
    border-radius: 10px;
    padding: 16px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
}
[data-testid="stMetricValue"]  { color: #1a56db; font-size: 1.8rem !important; }
[data-testid="stMetricLabel"]  { color: #6b7280; font-size: 0.85rem !important; }

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #e0e4ef; border-radius: 8px; }

/* Expander */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e0e4ef;
    border-radius: 8px;
    margin-bottom: 8px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}

/* Tabs */
[data-testid="stTabs"] button {
    color: #6b7280;
    font-weight: 600;
    font-size: 0.9rem;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #1a56db;
    border-bottom: 2px solid #1a56db;
}

/* Buttons */
[data-testid="stButton"] > button {
    background: #1a56db;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 10px 24px;
    font-weight: 600;
    width: 100%;
}
[data-testid="stButton"] > button:hover { background: #1e429f; }

/* Download button */
[data-testid="stDownloadButton"] > button {
    background: #0e9f6e;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 10px 24px;
    font-weight: 600;
    width: 100%;
}
[data-testid="stDownloadButton"] > button:hover { background: #057a55; }

/* Risk badges */
.badge-high   { background:#e74c3c; color:white; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }
.badge-medium { background:#f39c12; color:white; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }
.badge-low    { background:#2ecc71; color:white; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }

/* Section divider */
.section-divider { border-top: 1px solid #e0e4ef; margin: 20px 0; }

/* Info box */
.info-box {
    background: #eff6ff;
    border-left: 4px solid #1a56db;
    border-radius: 4px;
    padding: 12px 16px;
    color: #1e3a5f;
    font-size: 0.88rem;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

CHART_THEME = dict(
    paper_bgcolor="#ffffff", plot_bgcolor="#f9fafb",
    font=dict(color="#374151", size=12),
    margin=dict(t=45, b=30, l=30, r=20),
)
COLOR_MAP = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}
FEATURE_COLS = ["login_anomaly", "unusual_time", "device_trust",
                "network_risk", "resource_risk", "behavior_score", "data_transfer_risk"]


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.markdown("## 🛡️ CATIE")
    st.markdown("<p style='color:#6b7280;font-size:0.8rem;'>Context-Aware Threat Intelligence Engine</p>",
                unsafe_allow_html=True)
    st.markdown("<hr style='border-color:#e0e4ef'>", unsafe_allow_html=True)

    uploaded = st.file_uploader("📂 Upload Security Log",
                                type=["log", "txt", "csv"],
                                help="Supported: .log, .txt, .csv")

    st.markdown("<hr style='border-color:#e0e4ef'>", unsafe_allow_html=True)
    st.markdown("**Model Status**")

    @st.cache_resource
    def load_trained_artifacts():
        if not all(os.path.exists(p) for p in [MODEL_PATH, PREPROCESSOR_PATH, CONFIG_PATH]):
            return None
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        saved = joblib.load(PREPROCESSOR_PATH)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = FTTransformer(
            input_dim=cfg["input_dim"], num_classes=cfg["num_classes"],
            d_token=cfg["d_token"], n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"], dropout=cfg["dropout"]
        ).to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        return model, saved, cfg, device

    artifacts = load_trained_artifacts()
    if artifacts is not None:
        _, _, cfg, _ = artifacts
        st.success("✅ Model loaded")
        st.markdown(f"<p style='color:#6b7280;font-size:0.78rem;'>Classes: {', '.join(cfg['classes'])}<br>"
                    f"Test accuracy: {cfg.get('test_accuracy', 0):.2%}</p>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Model not trained")
        st.markdown("<p style='color:#6b7280;font-size:0.78rem;'>Run: python train.py</p>",
                    unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#e0e4ef'>", unsafe_allow_html=True)
    st.markdown("<p style='color:#6b7280;font-size:0.75rem;'>Only analyze logs you are authorized to access.</p>",
                unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding:8px 0 20px 0'>
  <h1 style='color:#1e3a5f;margin:0;font-size:2rem;'>
    🛡️ CATIE <span style='color:#1a56db;font-size:1rem;font-weight:400;'>
    — Context-Aware Threat Intelligence Engine</span>
  </h1>
  <p style='color:#6b7280;margin:4px 0 0 0;font-size:0.9rem;'>
    Security-log preprocessing · ThreatIQ fusion · FT-Transformer classification · SHAP explainability
  </p>
</div>
""", unsafe_allow_html=True)

if uploaded is None:
    # Landing state
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;'>
      <div style='font-size:4rem;'>📁</div>
      <h2 style='color:#1e3a5f;'>Upload a Security Log to Begin</h2>
      <p style='color:#6b7280;max-width:500px;margin:0 auto;'>
        Upload a <b>.log</b>, <b>.txt</b> or <b>.csv</b> file using the sidebar panel.
        CATIE will extract features, calculate ThreatIQ scores, classify events and
        generate a full investigation report.
      </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "🔍", "Feature Extraction", "Parses login anomalies, network risk, device trust and more from raw log text."),
        (c2, "⚡", "ThreatIQ Fusion", "Combines context risk (CRS) and behavioral deviation into a single normalized score."),
        (c3, "📄", "PDF Report", "Generates a full investigation report with charts, findings and recommended actions."),
    ]:
        col.markdown(f"""
        <div style='background:#ffffff;border:1px solid #e0e4ef;border-radius:10px;padding:20px;text-align:center;box-shadow:0 2px 6px rgba(0,0,0,0.06);'>
          <div style='font-size:2rem;'>{icon}</div>
          <h4 style='color:#1e3a5f;margin:8px 0 4px 0;'>{title}</h4>
          <p style='color:#6b7280;font-size:0.83rem;margin:0;'>{desc}</p>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# ── Analysis ──────────────────────────────────────────────────────────────────
try:
    if st.session_state.get("last_uploaded") != uploaded.name:
        st.session_state["pdf_bytes"] = None
        st.session_state["last_uploaded"] = uploaded.name

    with st.spinner("Analysing log file..."):
        records  = normalize_log_records(load_log_file(uploaded))
        features = extract_features(records)
        contexts = generate_context(features)
        risk     = calculate_threatiq(features)
        tqv      = build_tqv(features, risk["threatiq_score"])

    # Build investigations
    investigations = []
    for idx in range(len(tqv)):
        combined = tqv.iloc[idx].copy()
        for col in ["context_risk", "behavior_z_score", "behavior_mean",
                    "behavior_std", "behavior_risk"]:
            combined[col] = risk.iloc[idx][col]
        if artifacts is not None:
            mdl, saved, cfg, device = artifacts
            scaler  = saved["scaler"]
            encoder = saved["label_encoder"]
            scaled  = scaler.transform(tqv.iloc[[idx]][FEATURE_COLUMNS]).astype(np.float32)
            with torch.no_grad():
                logits = mdl(torch.tensor(scaled, dtype=torch.float32, device=device))
                probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
            class_idx  = int(np.argmax(probs))
            prediction = encoder.inverse_transform([class_idx])[0]
            explanation, method = explain_prediction(mdl, scaled, FEATURE_COLUMNS, device)
            inv = build_investigation(combined, prediction, float(probs[class_idx]), explanation, method)
        else:
            inv = build_investigation(combined, "Not classified", 0.0, [], "Model not trained")
        inv["behavior_z_score"] = float(risk.iloc[idx]["behavior_z_score"])
        inv["attack_type"]      = features.iloc[idx].get("attack_type", "Unknown")
        investigations.append(inv)

    # ── Summary metric cards ──────────────────────────────────────────────────
    total  = len(investigations)
    high   = sum(1 for i in investigations if i["risk_level"] == "High")
    medium = sum(1 for i in investigations if i["risk_level"] == "Medium")
    low    = sum(1 for i in investigations if i["risk_level"] == "Low")
    avg_tiq = np.mean([i["threatiq_score"] for i in investigations])
    attack_series = pd.Series([i["attack_type"] for i in investigations])
    top_attack = attack_series.value_counts().idxmax()

    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("📋 Total Events",   total)
    m2.metric("🔴 High Risk",      high)
    m3.metric("🟡 Medium Risk",    medium)
    m4.metric("🟢 Low Risk",       low)
    m5.metric("⚡ Avg ThreatIQ",   f"{avg_tiq:.3f}")
    m6.metric("🎯 Top Attack",     top_attack)
    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Dashboard", "🔎 Investigations", "📋 Raw Data", "📄 Report"
    ])

    attack_types    = [i["attack_type"] for i in investigations]
    threatiq_scores = [i["threatiq_score"] for i in investigations]
    risk_levels     = [i["risk_level"] for i in investigations]
    event_labels    = [f"E{i+1}" for i in range(total)]

    # ── TAB 1: Dashboard ──────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Threat Analysis Dashboard")

        c1, c2 = st.columns(2)
        with c1:
            ac = pd.Series(attack_types).value_counts().reset_index()
            ac.columns = ["Attack Type", "Count"]
            fig1 = px.pie(ac, names="Attack Type", values="Count",
                          title="Attack Type Distribution",
                          color_discrete_sequence=px.colors.qualitative.Set2,
                          hole=0.4)
            fig1.update_traces(textposition="inside", textinfo="percent+label")
            fig1.update_layout(**CHART_THEME)
            st.plotly_chart(fig1, use_container_width=True, key="chart_pie")

        with c2:
            rc = pd.Series(risk_levels).value_counts().reset_index()
            rc.columns = ["Risk Level", "Count"]
            fig2 = px.bar(rc, x="Risk Level", y="Count",
                          title="Risk Level Breakdown",
                          color="Risk Level", color_discrete_map=COLOR_MAP,
                          text="Count")
            fig2.update_traces(textposition="outside")
            fig2.update_layout(showlegend=False, **CHART_THEME)
            st.plotly_chart(fig2, use_container_width=True, key="chart_risk_bar")

        score_colors = [COLOR_MAP.get(r, "#1a56db") for r in risk_levels]
        fig3 = go.Figure(go.Bar(
            x=event_labels, y=threatiq_scores,
            marker_color=score_colors,
            text=[f"{s:.3f}" for s in threatiq_scores],
            textposition="outside"
        ))
        fig3.add_hline(y=0.70, line_dash="dash", line_color="#e74c3c",
                       annotation_text="High (0.70)", annotation_font_color="#e74c3c")
        fig3.add_hline(y=0.40, line_dash="dash", line_color="#f39c12",
                       annotation_text="Medium (0.40)", annotation_font_color="#f39c12")
        fig3.update_layout(title="ThreatIQ Score per Event",
                           xaxis_title="Event", yaxis_title="ThreatIQ Score",
                           yaxis_range=[0, 1.2], **CHART_THEME)
        st.plotly_chart(fig3, use_container_width=True, key="chart_threatiq")

        hm = features[FEATURE_COLS].copy()
        hm.index = event_labels
        fig4 = px.imshow(hm.T, aspect="auto", color_continuous_scale="RdYlGn_r",
                         title="Feature Risk Heatmap",
                         labels={"x": "Event", "y": "Feature", "color": "Risk"})
        fig4.update_layout(**CHART_THEME)
        st.plotly_chart(fig4, use_container_width=True, key="chart_heatmap")

        tl = pd.DataFrame({"Event": event_labels, "Attack Type": attack_types,
                            "ThreatIQ": threatiq_scores, "Risk": risk_levels})
        fig5 = px.scatter(tl, x="Event", y="ThreatIQ", color="Attack Type",
                          size="ThreatIQ", symbol="Risk",
                          title="Attack Timeline — ThreatIQ Score by Event",
                          size_max=28,
                          color_discrete_sequence=px.colors.qualitative.Vivid)
        fig5.update_layout(yaxis_range=[0, 1.2], **CHART_THEME)
        st.plotly_chart(fig5, use_container_width=True, key="chart_timeline")

    # ── TAB 2: Investigations ─────────────────────────────────────────────────
    with tab2:
        st.markdown("### Event Investigation Results")
        for i, item in enumerate(investigations, start=1):
            risk_color = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}.get(
                item["risk_level"], "#1a56db")
            badge_cls = f"badge-{item['risk_level'].lower()}"
            with st.expander(
                f"Event {i} · {item['attack_type']} · {item['classification']}",
                expanded=(item["risk_level"] == "High")
            ):
                st.markdown(
                    f"<span class='{badge_cls}'>{item['risk_level']} Risk</span>&nbsp;&nbsp;"
                    f"<span style='color:#8b949e;font-size:0.85rem;'>ThreatIQ: "
                    f"<b style='color:{risk_color};'>{item['threatiq_score']:.3f}</b></span>",
                    unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Context Risk (CRS)", f"{item['context_risk']:.3f}")
                col_b.metric("Behavior Z-score",   f"{item['behavior_z_score']:.3f}")
                col_c.metric("Confidence",          f"{item['confidence']:.1%}")

                st.markdown(f"""
                <div class='info-box'>
                  <b>Finding:</b> {item['finding']}<br><br>
                  <b>Recommended Action:</b> {item['recommended_action']}
                </div>
                """, unsafe_allow_html=True)

                if item["top_features"]:
                    feat_df = pd.DataFrame(item["top_features"])
                    feat_df.columns = ["Feature", "Contribution"]
                    feat_df = feat_df.sort_values("Contribution", ascending=True)
                    fig_feat = px.bar(feat_df, x="Contribution", y="Feature",
                                      orientation="h", title="Top Feature Contributions",
                                      color="Contribution",
                                      color_continuous_scale="Blues")
                    fig_feat.update_layout(height=250, **CHART_THEME,
                                           coloraxis_showscale=False)
                    st.plotly_chart(fig_feat, use_container_width=True,
                                    key=f"chart_feat_{i}")

                if item.get("explanation_method"):
                    st.markdown(f"<p style='color:#8b949e;font-size:0.78rem;'>"
                                f"Explanation method: {item['explanation_method']}</p>",
                                unsafe_allow_html=True)

    # ── TAB 3: Raw Data ───────────────────────────────────────────────────────
    with tab3:
        st.markdown("### Preprocessed Log Events")
        st.dataframe(records, use_container_width=True, height=250)

        st.markdown("### Extracted Features & ThreatIQ Scores")
        risk_view = pd.concat([
            features[FEATURE_COLS + ["attack_type"]],
            risk[["context_risk", "behavior_z_score", "behavior_risk", "threatiq_score"]]
        ], axis=1)
        st.dataframe(risk_view.style.background_gradient(
            subset=["threatiq_score", "context_risk", "behavior_risk"],
            cmap="RdYlGn_r"), use_container_width=True)
        st.caption("⚠️ Behavior Z-scores use the current uploaded file as a temporary baseline.")

    # ── TAB 4: Report ─────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### PDF Investigation Report")
        st.markdown("""
        <div class='info-box'>
          The PDF report includes an executive summary, all 5 analysis charts,
          per-event feature values, classifications, risk levels and recommended actions.
        </div>
        """, unsafe_allow_html=True)

        if st.button("🖨️ Generate PDF Report", use_container_width=True):
            with st.spinner("Building report..."):
                try:
                    path = generate_pdf_report(investigations, uploaded.name, features=features)
                    with open(path, "rb") as f:
                        st.session_state["pdf_bytes"] = f.read()
                    st.session_state["pdf_name"] = os.path.basename(path)
                    st.success("✅ Report generated successfully!")
                except Exception as pdf_exc:
                    st.error(f"PDF generation failed: {pdf_exc}")

        if st.session_state.get("pdf_bytes"):
            st.download_button(
                "⬇️ Download PDF Report",
                data=st.session_state["pdf_bytes"],
                file_name=st.session_state["pdf_name"],
                mime="application/pdf",
                use_container_width=True,
            )

except Exception as exc:
    st.error(f"Analysis failed: {exc}")
    st.exception(exc)
