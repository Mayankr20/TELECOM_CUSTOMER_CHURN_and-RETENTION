"""
Telecom Customer Churn Prevention & Retention Dashboard
Run: streamlit run dashboard.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Churn Prevention & Retention Engine",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0ea5e9 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 10px 40px rgba(14, 165, 233, 0.25);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        opacity: 0.88;
        font-size: 0.95rem;
    }

    .kpi-card {
        background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0.5rem 0 0.75rem 0;
    }

    .action-badge {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    div[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stSlider label,
    div[data-testid="stSidebar"] .stMultiSelect label {
        color: #94a3b8 !important;
    }

    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""",
    unsafe_allow_html=True,
)

BASE = Path(__file__).resolve().parent


@st.cache_data
def load_risk_table():
    path = BASE / "risk_table.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df


@st.cache_data
def load_enhanced_data():
    path = BASE / "Telco_Churn_Enhanced.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_shap_importance():
    path = BASE / "shap_importance.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def kpi_html(label, value, sub=""):
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
<div class="main-header">
    <h1>Telecom Customer Churn Prevention &amp; Retention Engine</h1>
    <p>Stacked ensemble · SMOTE · Ridge / Lasso / Elastic Net · LIME + SHAP · Retention actions</p>
</div>
""",
    unsafe_allow_html=True,
)

risk = load_risk_table()
raw = load_enhanced_data()
shap_imp = load_shap_importance()

# -----------------------------------------------------------------------------
# Sidebar filters
# -----------------------------------------------------------------------------
st.sidebar.markdown("### Filters")
st.sidebar.markdown("---")

min_score = 0.5
max_score = 1.0
if not risk.empty and "risk_score" in risk.columns:
    min_score = float(risk["risk_score"].min())
    max_score = float(risk["risk_score"].max())

score_range = st.sidebar.slider(
    "Risk score range",
    min_value=0.0,
    max_value=1.0,
    value=(max(min_score, 0.7), max_score),
    step=0.01,
)

contracts = sorted(risk["Contract"].dropna().unique().tolist()) if not risk.empty and "Contract" in risk.columns else []
selected_contracts = st.sidebar.multiselect(
    "Contract type",
    options=contracts,
    default=contracts,
)

actions = (
    sorted(risk["suggested_action"].dropna().unique().tolist())
    if not risk.empty and "suggested_action" in risk.columns
    else []
)
selected_actions = st.sidebar.multiselect(
    "Suggested action",
    options=actions,
    default=actions,
)

search_id = st.sidebar.text_input("Search Customer ID", placeholder="e.g. 9611-CTWIH")

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**Model stack**
- Logistic Regression
- Ridge (L2) · Lasso (L1) · Elastic Net
- Decision Tree · Random Forest
- Stacked Ensemble + SMOTE
- LIME explanations
"""
)

# -----------------------------------------------------------------------------
# Filter data
# -----------------------------------------------------------------------------
filtered = risk.copy()
if not filtered.empty:
    if "risk_score" in filtered.columns:
        filtered = filtered[
            (filtered["risk_score"] >= score_range[0])
            & (filtered["risk_score"] <= score_range[1])
        ]
    if selected_contracts and "Contract" in filtered.columns:
        filtered = filtered[filtered["Contract"].isin(selected_contracts)]
    if selected_actions and "suggested_action" in filtered.columns:
        filtered = filtered[filtered["suggested_action"].isin(selected_actions)]
    if search_id.strip() and "customerID" in filtered.columns:
        filtered = filtered[
            filtered["customerID"].astype(str).str.contains(search_id.strip(), case=False)
        ]

# -----------------------------------------------------------------------------
# KPIs
# -----------------------------------------------------------------------------
total_customers = len(raw) if not raw.empty else "—"
churn_rate = f"{(raw['Churn'] == 'Yes').mean() * 100:.1f}%" if not raw.empty and "Churn" in raw.columns else "26.5%"
at_risk_count = len(risk) if not risk.empty else 0
high_risk = int((risk["risk_score"] >= 0.9).sum()) if not risk.empty else 0
avg_score = f"{risk['risk_score'].mean():.3f}" if not risk.empty else "—"

c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(kpi_html("Total customers", f"{total_customers:,}" if isinstance(total_customers, int) else total_customers, "Full base"), unsafe_allow_html=True)
c2.markdown(kpi_html("Churn rate", churn_rate, "Historical"), unsafe_allow_html=True)
c3.markdown(kpi_html("At-risk (LIME)", f"{at_risk_count:,}", "Above threshold"), unsafe_allow_html=True)
c4.markdown(kpi_html("Critical (≥0.90)", f"{high_risk:,}", "Immediate action"), unsafe_allow_html=True)
c5.markdown(kpi_html("Avg risk score", avg_score, "At-risk cohort"), unsafe_allow_html=True)

st.markdown("")

# -----------------------------------------------------------------------------
# Charts row
# -----------------------------------------------------------------------------
left, right = st.columns([1.15, 1])

with left:
    st.markdown('<div class="section-title">Risk score distribution</div>', unsafe_allow_html=True)
    if not risk.empty:
        fig = px.histogram(
            risk,
            x="risk_score",
            nbins=25,
            color_discrete_sequence=["#0ea5e9"],
        )
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(248,250,252,1)",
            xaxis_title="Risk score",
            yaxis_title="Customers",
            bargap=0.08,
        )
        fig.update_xaxes(gridcolor="#e2e8f0")
        fig.update_yaxes(gridcolor="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("risk_table.csv not found. Run the notebook first.")

with right:
    st.markdown('<div class="section-title">Suggested actions mix</div>', unsafe_allow_html=True)
    if not risk.empty and "suggested_action" in risk.columns:
        action_counts = risk["suggested_action"].value_counts().reset_index()
        action_counts.columns = ["action", "count"]
        fig2 = px.pie(
            action_counts,
            names="action",
            values="count",
            hole=0.55,
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig2.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0.5, xanchor="center"),
            showlegend=True,
        )
        fig2.update_traces(textposition="inside", textinfo="percent")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No action data available.")

# -----------------------------------------------------------------------------
# Contract vs risk
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">Contract type vs average risk</div>', unsafe_allow_html=True)
if not risk.empty and "Contract" in risk.columns:
    by_contract = (
        risk.groupby("Contract", as_index=False)["risk_score"]
        .mean()
        .sort_values("risk_score", ascending=False)
    )
    fig3 = px.bar(
        by_contract,
        x="Contract",
        y="risk_score",
        color="risk_score",
        color_continuous_scale="Teal",
        text=by_contract["risk_score"].round(3),
    )
    fig3.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,1)",
        coloraxis_showscale=False,
        xaxis_title="",
        yaxis_title="Avg risk score",
    )
    fig3.update_traces(textposition="outside")
    st.plotly_chart(fig3, use_container_width=True)

# -----------------------------------------------------------------------------
# SHAP global importance
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">SHAP – Global feature importance</div>', unsafe_allow_html=True)
if not shap_imp.empty and {"feature", "mean_abs_shap"}.issubset(shap_imp.columns):
    top_shap = shap_imp.head(15).sort_values("mean_abs_shap", ascending=True)
    fig_shap = px.bar(
        top_shap,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_abs_shap",
        color_continuous_scale="Blues",
        text=top_shap["mean_abs_shap"].round(4),
    )
    fig_shap.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,1)",
        coloraxis_showscale=False,
        xaxis_title="Mean |SHAP value|",
        yaxis_title="",
    )
    st.plotly_chart(fig_shap, use_container_width=True)
    bar_png = BASE / "shap_summary_bar.png"
    bee_png = BASE / "shap_summary_beeswarm.png"
    img_cols = st.columns(2)
    if bar_png.exists():
        img_cols[0].image(str(bar_png), caption="SHAP bar summary (from notebook)")
    if bee_png.exists():
        img_cols[1].image(str(bee_png), caption="SHAP beeswarm (from notebook)")
else:
    st.info(
        "SHAP not generated yet. Notebook me **Section 10 (SHAP)** run karo — "
        "`shap_importance.csv` banne ke baad yahan chart aa jayega."
    )

# -----------------------------------------------------------------------------
# At-risk table with LIME drivers
# -----------------------------------------------------------------------------
st.markdown(
    f'<div class="section-title">At-risk customers with LIME top-3 drivers '
    f'<span style="color:#64748b;font-weight:500;font-size:0.9rem;">'
    f'({len(filtered)} shown)</span></div>',
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No customers match the current filters.")
else:
    display_cols = [
        c
        for c in [
            "customerID",
            "Contract",
            "risk_score",
            "driver1",
            "w1",
            "driver2",
            "w2",
            "driver3",
            "w3",
            "suggested_action",
        ]
        if c in filtered.columns
    ]
    show = filtered[display_cols].sort_values("risk_score", ascending=False)

    st.dataframe(
        show,
        use_container_width=True,
        height=420,
        column_config={
            "customerID": st.column_config.TextColumn("Customer ID", width="medium"),
            "Contract": st.column_config.TextColumn("Contract"),
            "risk_score": st.column_config.ProgressColumn(
                "Risk score",
                min_value=0,
                max_value=1,
                format="%.3f",
            ),
            "driver1": st.column_config.TextColumn("LIME driver 1", width="large"),
            "w1": st.column_config.NumberColumn("Weight 1", format="%.3f"),
            "driver2": st.column_config.TextColumn("LIME driver 2", width="large"),
            "w2": st.column_config.NumberColumn("Weight 2", format="%.3f"),
            "driver3": st.column_config.TextColumn("LIME driver 3", width="large"),
            "w3": st.column_config.NumberColumn("Weight 3", format="%.3f"),
            "suggested_action": st.column_config.TextColumn("Suggested action", width="large"),
        },
    )

    csv_bytes = show.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered risk table (CSV)",
        data=csv_bytes,
        file_name="filtered_risk_table.csv",
        mime="text/csv",
    )

# -----------------------------------------------------------------------------
# Customer detail panel
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">Customer detail</div>', unsafe_allow_html=True)

if not filtered.empty and "customerID" in filtered.columns:
    pick = st.selectbox(
        "Select a customer",
        options=filtered.sort_values("risk_score", ascending=False)["customerID"].tolist(),
    )
    row = filtered[filtered["customerID"] == pick].iloc[0]

    d1, d2, d3 = st.columns(3)
    d1.metric("Risk score", f"{row['risk_score']:.3f}")
    d2.metric("Contract", str(row.get("Contract", "—")))
    d3.metric("Action", str(row.get("suggested_action", "—")))

    drivers = []
    for i in (1, 2, 3):
        dcol, wcol = f"driver{i}", f"w{i}"
        if dcol in row.index and pd.notna(row[dcol]) and str(row[dcol]) != "-":
            drivers.append({"Driver": str(row[dcol]), "Weight": float(row[wcol]) if wcol in row.index else 0.0})

    if drivers:
        ddf = pd.DataFrame(drivers)
        fig4 = px.bar(
            ddf,
            x="Weight",
            y="Driver",
            orientation="h",
            color="Weight",
            color_continuous_scale="Reds",
            text=ddf["Weight"].round(3),
        )
        fig4.update_layout(
            margin=dict(l=10, r=10, t=20, b=10),
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(248,250,252,1)",
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed"),
            title=f"LIME top drivers — {pick}",
        )
        st.plotly_chart(fig4, use_container_width=True)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Project 5 · Syllabus: Logistic Regression · Decision Trees · Random Forests & Stacking · LIME & SHAP · "
    "SMOTE + Ridge / Lasso / Elastic Net for performance"
)
