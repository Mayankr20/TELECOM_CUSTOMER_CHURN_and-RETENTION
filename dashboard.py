"""
Telecom Customer Churn Prevention & Retention Dashboard
Simple · Clear sections · Presentation-ready
Run: streamlit run dashboard.py
"""

from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Churn Prevention Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent

# -----------------------------------------------------------------------------
# Styling + light motion
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .block-container {
        animation: fadeIn 0.4s ease-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .hero {
        background: linear-gradient(120deg, #0f172a, #1e3a5f, #0ea5e9);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 28px rgba(14, 165, 233, 0.22);
    }
    .hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
    }
    .hero p {
        margin: 0.3rem 0 0 0;
        opacity: 0.9;
        font-size: 0.92rem;
    }

    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0f172a;
        margin: 1.1rem 0 0.6rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 2px solid #e2e8f0;
    }

    .kpi-box {
        background: linear-gradient(145deg, #f8fafc, #ffffff);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
        height: 100%;
        transition: transform 0.2s ease;
    }
    .kpi-box:hover {
        transform: translateY(-3px);
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-top: 0.15rem;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    div[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    div[data-testid="stSidebar"] label {
        color: #94a3b8 !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data loaders
# -----------------------------------------------------------------------------
@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    path = BASE / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


risk = load_csv("risk_table.csv")
raw = load_csv("Telco_Churn_Enhanced.csv")
shap_imp = load_csv("shap_importance.csv")


def kpi(label: str, value: str, sub: str = "") -> str:
    return f"""
    <div class="kpi-box">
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
<div class="hero">
    <h1>📡 Churn Prevention & Retention Engine</h1>
    <p>Stacked Ensemble · SMOTE · LIME · SHAP · Actionable Retention</p>
</div>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar filters
# -----------------------------------------------------------------------------
st.sidebar.markdown("### 🔎 Filters")
st.sidebar.markdown("---")

if not risk.empty and "risk_score" in risk.columns:
    score_range = st.sidebar.slider(
        "Risk score range",
        min_value=0.0,
        max_value=1.0,
        value=(0.70, 1.0),
        step=0.01,
    )
else:
    score_range = (0.7, 1.0)

contracts = (
    sorted(risk["Contract"].dropna().unique().tolist())
    if (not risk.empty and "Contract" in risk.columns)
    else []
)
selected_contracts = st.sidebar.multiselect(
    "Contract type",
    options=contracts,
    default=contracts,
)

actions = (
    sorted(risk["suggested_action"].dropna().unique().tolist())
    if (not risk.empty and "suggested_action" in risk.columns)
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
**Models used**
- Logistic / Ridge / Lasso / Elastic Net
- Decision Tree · Random Forest
- **Stacked Ensemble + SMOTE**
- LIME (local) · SHAP (global)
"""
)

# -----------------------------------------------------------------------------
# Apply filters (safe)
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
            filtered["customerID"].astype(str).str.contains(
                search_id.strip(), case=False, na=False
            )
        ]

# -----------------------------------------------------------------------------
# 1. Overview KPIs
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">1. Overview</div>', unsafe_allow_html=True)

total_customers = len(raw) if not raw.empty else "—"
churn_rate = (
    f"{(raw['Churn'] == 'Yes').mean() * 100:.1f}%"
    if (not raw.empty and "Churn" in raw.columns)
    else "26.5%"
)
at_risk_count = len(risk) if not risk.empty else 0
high_risk = (
    int((risk["risk_score"] >= 0.9).sum())
    if (not risk.empty and "risk_score" in risk.columns)
    else 0
)
avg_score = (
    f"{risk['risk_score'].mean():.3f}"
    if (not risk.empty and "risk_score" in risk.columns)
    else "—"
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(
    kpi("Total Customers", f"{total_customers:,}" if isinstance(total_customers, int) else str(total_customers), "Full base"),
    unsafe_allow_html=True,
)
k2.markdown(kpi("Churn Rate", churn_rate, "Historical"), unsafe_allow_html=True)
k3.markdown(kpi("At-Risk", f"{at_risk_count:,}", "Above threshold"), unsafe_allow_html=True)
k4.markdown(kpi("Critical (≥0.90)", f"{high_risk:,}", "Urgent"), unsafe_allow_html=True)
k5.markdown(kpi("Avg Risk Score", avg_score, "At-risk group"), unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Risk distribution & actions
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="section-title">2. Risk Distribution & Recommended Actions</div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)

with left:
    st.markdown("**Risk score distribution**")
    if not risk.empty and "risk_score" in risk.columns:
        fig = px.histogram(
            risk, x="risk_score", nbins=25, color_discrete_sequence=["#0ea5e9"]
        )
        fig.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f8fafc",
            xaxis_title="Risk score",
            yaxis_title="Customers",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run the notebook to generate `risk_table.csv`.")

with right:
    st.markdown("**Suggested actions mix**")
    if not risk.empty and "suggested_action" in risk.columns:
        action_counts = risk["suggested_action"].value_counts().reset_index()
        action_counts.columns = ["action", "count"]
        fig2 = px.pie(
            action_counts,
            names="action",
            values="count",
            hole=0.5,
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig2.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"),
        )
        fig2.update_traces(textposition="inside", textinfo="percent")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No action data available.")

# -----------------------------------------------------------------------------
# 3. Contract vs risk
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="section-title">3. Contract Type vs Average Risk</div>',
    unsafe_allow_html=True,
)

if not risk.empty and "Contract" in risk.columns and "risk_score" in risk.columns:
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
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        coloraxis_showscale=False,
        xaxis_title="",
        yaxis_title="Avg risk score",
    )
    fig3.update_traces(textposition="outside")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Contract data not available.")

# -----------------------------------------------------------------------------
# 4. SHAP global importance
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="section-title">4. SHAP – What Drives Churn Globally?</div>',
    unsafe_allow_html=True,
)

if (
    not shap_imp.empty
    and "feature" in shap_imp.columns
    and "mean_abs_shap" in shap_imp.columns
):
    top_shap = shap_imp.head(12).sort_values("mean_abs_shap", ascending=True)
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
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        coloraxis_showscale=False,
        xaxis_title="Mean |SHAP|",
        yaxis_title="",
    )
    st.plotly_chart(fig_shap, use_container_width=True)

    bar_png = BASE / "shap_summary_bar.png"
    bee_png = BASE / "shap_summary_beeswarm.png"
    img1, img2 = st.columns(2)
    if bar_png.exists():
        img1.image(str(bar_png), caption="SHAP Bar (from notebook)")
    if bee_png.exists():
        img2.image(str(bee_png), caption="SHAP Beeswarm (from notebook)")
else:
    st.info("Run Section 10 (SHAP) in the notebook to generate `shap_importance.csv`.")

# -----------------------------------------------------------------------------
# 5. At-risk table
# -----------------------------------------------------------------------------
st.markdown(
    f'<div class="section-title">5. At-Risk Customers + LIME Drivers '
    f'<span style="color:#64748b;font-weight:500;font-size:0.85rem;">'
    f'({len(filtered)} shown)</span></div>',
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No customers match the current filters. Adjust sidebar filters.")
else:
    preferred = [
        "customerID", "Contract", "risk_score",
        "driver1", "w1", "driver2", "w2", "driver3", "w3",
        "suggested_action",
    ]
    display_cols = [c for c in preferred if c in filtered.columns]
    show = filtered[display_cols].sort_values(
        "risk_score", ascending=False
    ) if "risk_score" in display_cols else filtered[display_cols]

    st.dataframe(
        show,
        use_container_width=True,
        height=380,
        column_config={
            "customerID": st.column_config.TextColumn("Customer ID"),
            "Contract": st.column_config.TextColumn("Contract"),
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "driver1": st.column_config.TextColumn("LIME Driver 1", width="large"),
            "w1": st.column_config.NumberColumn("W1", format="%.3f"),
            "driver2": st.column_config.TextColumn("LIME Driver 2", width="large"),
            "w2": st.column_config.NumberColumn("W2", format="%.3f"),
            "driver3": st.column_config.TextColumn("LIME Driver 3", width="large"),
            "w3": st.column_config.NumberColumn("W3", format="%.3f"),
            "suggested_action": st.column_config.TextColumn("Suggested Action", width="large"),
        },
    )

    st.download_button(
        "⬇️ Download filtered table (CSV)",
        data=show.to_csv(index=False).encode("utf-8"),
        file_name="filtered_risk_table.csv",
        mime="text/csv",
    )

# -----------------------------------------------------------------------------
# 6. Customer deep-dive
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">6. Customer Deep-Dive</div>', unsafe_allow_html=True)

if not filtered.empty and "customerID" in filtered.columns:
    options = (
        filtered.sort_values("risk_score", ascending=False)["customerID"].tolist()
        if "risk_score" in filtered.columns
        else filtered["customerID"].tolist()
    )
    pick = st.selectbox("Select a customer", options=options)

    row = filtered[filtered["customerID"] == pick].iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Risk Score",
        f"{float(row['risk_score']):.3f}" if "risk_score" in row.index else "—",
    )
    m2.metric("Contract", str(row["Contract"]) if "Contract" in row.index else "—")
    m3.metric(
        "Recommended Action",
        str(row["suggested_action"]) if "suggested_action" in row.index else "—",
    )

    drivers = []
    for i in (1, 2, 3):
        dcol, wcol = f"driver{i}", f"w{i}"
        if dcol in row.index and pd.notna(row[dcol]) and str(row[dcol]) != "-":
            weight = float(row[wcol]) if wcol in row.index and pd.notna(row[wcol]) else 0.0
            drivers.append({"Driver": str(row[dcol]), "Weight": weight})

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
            height=240,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f8fafc",
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed"),
            title=f"Top LIME drivers — {pick}",
        )
        st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("Adjust filters so at least one customer is available.")

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Project · Logistic Regression · Decision Trees · Random Forest & Stacking · "
    "SMOTE · Ridge / Lasso / Elastic Net · LIME & SHAP"
)
