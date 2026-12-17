import io
import os
from xml.sax.saxutils import escape
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                 Spacer, Table, TableStyle)
from config import OUTPUT_DIR
from utils import current_timestamp

COLOR_MAP = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}
FEATURE_COLS = ["login_anomaly", "unusual_time", "device_trust",
                "network_risk", "resource_risk", "behavior_score", "data_transfer_risk"]


def _fig_to_image(fig, width=170, height=90):
    buf = io.BytesIO(fig.to_image(format="png", width=width * 4, height=height * 4, scale=1))
    return Image(buf, width=width * mm, height=height * mm)


def _build_charts(investigations, features):
    attack_types = [inv.get("attack_type", "Unknown") for inv in investigations]
    threatiq_scores = [inv["threatiq_score"] for inv in investigations]
    risk_levels = [inv["risk_level"] for inv in investigations]
    event_labels = [f"E{i+1}" for i in range(len(investigations))]

    # 1. Attack type pie
    ac = pd.Series(attack_types).value_counts().reset_index()
    ac.columns = ["Attack Type", "Count"]
    fig1 = px.pie(ac, names="Attack Type", values="Count",
                  title="Attack Type Distribution",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig1.update_traces(textposition="inside", textinfo="percent+label")
    fig1.update_layout(margin=dict(t=40, b=10, l=10, r=10))

    # 2. Risk level bar
    rc = pd.Series(risk_levels).value_counts().reset_index()
    rc.columns = ["Risk Level", "Count"]
    fig2 = px.bar(rc, x="Risk Level", y="Count", title="Risk Level Breakdown",
                  color="Risk Level", color_discrete_map=COLOR_MAP)
    fig2.update_layout(showlegend=False, margin=dict(t=40, b=10, l=10, r=10))

    # 3. ThreatIQ per event
    score_colors = [COLOR_MAP.get(r, "#3498db") for r in risk_levels]
    fig3 = go.Figure(go.Bar(
        x=event_labels, y=threatiq_scores,
        marker_color=score_colors,
        text=[f"{s:.3f}" for s in threatiq_scores],
        textposition="outside"
    ))
    fig3.add_hline(y=0.70, line_dash="dash", line_color="red",
                   annotation_text="High (0.70)")
    fig3.add_hline(y=0.40, line_dash="dash", line_color="orange",
                   annotation_text="Medium (0.40)")
    fig3.update_layout(title="ThreatIQ Score per Event",
                       xaxis_title="Event", yaxis_title="Score",
                       yaxis_range=[0, 1.15],
                       margin=dict(t=40, b=10, l=10, r=10))

    # 4. Feature heatmap
    hm = features[FEATURE_COLS].copy()
    hm.index = event_labels
    fig4 = px.imshow(hm.T, aspect="auto", color_continuous_scale="RdYlGn_r",
                     title="Feature Risk Heatmap",
                     labels={"x": "Event", "y": "Feature", "color": "Risk"})
    fig4.update_layout(margin=dict(t=40, b=10, l=10, r=10))

    # 5. Timeline scatter
    tl = pd.DataFrame({"Event": event_labels, "Attack Type": attack_types,
                        "ThreatIQ": threatiq_scores})
    fig5 = px.scatter(tl, x="Event", y="ThreatIQ", color="Attack Type",
                      size="ThreatIQ", title="Attack Timeline with ThreatIQ Score",
                      size_max=30)
    fig5.update_layout(yaxis_range=[0, 1.15], margin=dict(t=40, b=10, l=10, r=10))

    return fig1, fig2, fig3, fig4, fig5


def generate_pdf_report(investigations, source_name="uploaded_log", features=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = os.path.basename(source_name).replace(" ", "_")
    output_path = os.path.join(OUTPUT_DIR, f"CATIE_Report_{safe_name}.pdf")
    styles = getSampleStyleSheet()

    story = [
        Paragraph("CATIE Cyber Investigation Report", styles["Title"]),
        Paragraph("Context-Aware Threat Intelligence Engine", styles["Heading2"]),
        Paragraph(f"Generated: {current_timestamp()}", styles["Normal"]),
        Paragraph(f"Source: {escape(source_name)}", styles["Normal"]),
        Spacer(1, 4 * mm),
        Paragraph(
            "ThreatIQ is a normalized risk indicator, not a calibrated probability of attack. "
            "Behavioral deviation is calculated relative to the events in this uploaded file.",
            styles["BodyText"]),
        Spacer(1, 4 * mm),
    ]

    # Summary table
    total = len(investigations)
    high = sum(1 for i in investigations if i["risk_level"] == "High")
    medium = sum(1 for i in investigations if i["risk_level"] == "Medium")
    low = sum(1 for i in investigations if i["risk_level"] == "Low")
    attack_counts = pd.Series([i.get("attack_type", "Unknown") for i in investigations]).value_counts()

    story.append(Paragraph("Executive Summary", styles["Heading1"]))
    summary_data = [
        ["Metric", "Value"],
        ["Total events analysed", str(total)],
        ["High risk events", str(high)],
        ["Medium risk events", str(medium)],
        ["Low risk events", str(low)],
        ["Unique attack types detected", str(attack_counts.nunique())],
        ["Most frequent attack type", str(attack_counts.idxmax()) if total else "N/A"],
    ]
    summary_table = Table(summary_data, colWidths=[90 * mm, 73 * mm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
    ]))
    story.extend([summary_table, Spacer(1, 6 * mm)])

    # Charts
    if features is not None and total > 0:
        story.append(Paragraph("Threat Analysis Charts", styles["Heading1"]))
        try:
            fig1, fig2, fig3, fig4, fig5 = _build_charts(investigations, features)
            col_w = 83 * mm
            chart_table = Table(
                [[_fig_to_image(fig1, 83, 80), _fig_to_image(fig2, 83, 80)],
                 [_fig_to_image(fig3, 170, 85), ""],
                 [_fig_to_image(fig4, 170, 85), ""],
                 [_fig_to_image(fig5, 170, 85), ""]],
                colWidths=[col_w, col_w]
            )
            chart_table.setStyle(TableStyle([
                ("SPAN", (0, 1), (1, 1)),
                ("SPAN", (0, 2), (1, 2)),
                ("SPAN", (0, 3), (1, 3)),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
            ]))
            story.extend([chart_table, Spacer(1, 6 * mm)])
        except Exception:
            story.append(Paragraph("Charts could not be rendered in this environment.", styles["BodyText"]))

    # Per-event details
    story.extend([PageBreak(), Paragraph("Detailed Event Analysis", styles["Heading1"])])
    for index, item in enumerate(investigations, start=1):
        story.append(Paragraph(f"Event {index} — {escape(str(item.get('attack_type', 'Unknown')))}",
                                styles["Heading2"]))
        data = [
            ["Field", "Value"],
            ["Attack Type", str(item.get("attack_type", "Unknown"))],
            ["Classification", str(item.get("classification", "Not classified"))],
            ["Confidence", f'{float(item.get("confidence", 0.0)):.3f}'],
            ["Risk Level", str(item.get("risk_level", "Unknown"))],
            ["ThreatIQ Score", f'{float(item.get("threatiq_score", 0.0)):.3f}'],
            ["Context Risk (CRS)", f'{float(item.get("context_risk", 0.0)):.3f}'],
            ["Behavior Z-score", f'{float(item.get("behavior_z_score", 0.0)):.3f}'],
            ["Behavior Risk", f'{float(item.get("behavior_risk", 0.0)):.3f}'],
            ["Explanation Method", str(item.get("explanation_method", "Not available"))],
        ]
        # Add feature values if available
        if features is not None:
            row = features.iloc[index - 1]
            for col in FEATURE_COLS:
                data.append([col.replace("_", " ").title(), f"{float(row[col]):.4f}"])

        table = Table(data, colWidths=[75 * mm, 88 * mm])
        risk_color = colors.HexColor(
            "#e74c3c" if item.get("risk_level") == "High" else
            "#f39c12" if item.get("risk_level") == "Medium" else "#2ecc71"
        )
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (-1, 1), risk_color),
            ("TEXTCOLOR", (0, 1), (-1, 1), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.extend([table, Spacer(1, 3 * mm)])
        story.append(Paragraph(escape(str(item.get("finding", ""))), styles["BodyText"]))
        story.append(Paragraph(
            "<b>Recommended Action:</b> " + escape(str(item.get("recommended_action", ""))),
            styles["BodyText"]))
        top_features = item.get("top_features", [])
        if top_features:
            story.append(Paragraph("<b>Top Influential Features:</b>", styles["BodyText"]))
            for feat in top_features:
                story.append(Paragraph(
                    f'&nbsp;&nbsp;• {escape(str(feat["feature"]))}: {float(feat["contribution"]):.4f}',
                    styles["BodyText"]))
        story.append(Spacer(1, 8 * mm))

    SimpleDocTemplate(output_path, pagesize=A4,
                      rightMargin=18 * mm, leftMargin=18 * mm,
                      topMargin=18 * mm, bottomMargin=18 * mm).build(story)
    return output_path
