"""
Telecom Customer Churn Prevention & Retention Dashboard
Classic · Simple · Presentation-ready
Run: streamlit run dashboard.py
"""

from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Churn Prevention Dashboard",
    page_icon="📡",
    layout="wide",
)

BASE = Path(__file__).resolve().parent

# Simple classic styling
st.markdown(
    """
<style>
    .main-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 0.95rem;
        color: #555;
        margin-bottom: 1.2rem;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a1a1a;
        border-bottom: 2px solid #333;
        padding-bottom: 0.3rem;
        margin: 1.3rem 0 0.8rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(name):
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

# -----------------------------------------------------------------------------
# Title
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">Telecom Customer Churn Prevention & Retention Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Stacked Ensemble · SMOTE · LIME · SHAP</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
st.sidebar.header("Filters")

if not risk.empty and "risk_score" in risk.columns:
    score_range = st.sidebar.slider("Risk score range", 0.0, 1.0, (0.70, 1.0), 0.01)
else:
    score_range = (0.7, 1.0)

contracts = (
    sorted(risk["Contract"].dropna().unique().tolist())
    if (not risk.empty and "Contract" in risk.columns) else []
)
selected_contracts = st.sidebar.multiselect("Contract type", contracts, default=contracts)

actions = (
    sorted(risk["suggested_action"].dropna().unique().tolist())
    if (not risk.empty and "suggested_action" in risk.columns) else []
)
selected_actions = st.sidebar.multiselect("Suggested action", actions, default=actions)

search_id = st.sidebar.text_input("Search Customer ID")

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**Models**
- Logistic / Ridge / Lasso / Elastic Net  
- Decision Tree · Random Forest  
- Stacked Ensemble + SMOTE  
- LIME · SHAP  
"""
)

# -----------------------------------------------------------------------------
# Filter data
# -----------------------------------------------------------------------------
filtered = risk.copy()
if not filtered.empty:
    if "risk_score" in filtered.columns:
        filtered = filtered[
            (filtered["risk_score"] >= score_range[0]) &
            (filtered["risk_score"] <= score_range[1])
        ]
    if selected_contracts and "Contract" in filtered.columns:
        filtered = filtered[filtered["Contract"].isin(selected_contracts)]
    if selected_actions and "suggested_action" in filtered.columns:
        filtered = filtered[filtered["suggested_action"].isin(selected_actions)]
    if search_id.strip() and "customerID" in filtered.columns:
        filtered = filtered[
            filtered["customerID"].astype(str).str.contains(search_id.strip(), case=False, na=False)
        ]

# -----------------------------------------------------------------------------
# 1. Overview
# -----------------------------------------------------------------------------
st.markdown('<div class="section-header">1. Overview</div>', unsafe_allow_html=True)

total_customers = len(raw) if not raw.empty else "—"
churn_rate = (
    f"{(raw['Churn'] == 'Yes').mean() * 100:.1f}%"
    if (not raw.empty and "Churn" in raw.columns) else "26.5%"
)
at_risk_count = len(risk) if not risk.empty else 0
high_risk = int((risk["risk_score"] >= 0.9).sum()) if (not risk.empty and "risk_score" in risk.columns) else 0
avg_score = f"{risk['risk_score'].mean():.3f}" if (not risk.empty and "risk_score" in risk.columns) else "—"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Customers", f"{total_customers:,}" if isinstance(total_customers, int) else total_customers)
c2.metric("Churn Rate", churn_rate)
c3.metric("At-Risk", f"{at_risk_count:,}")
c4.metric("Critical (≥0.90)", f"{high_risk:,}")
c5.metric("Avg Risk Score", avg_score)

# -----------------------------------------------------------------------------
# 2. Risk & Actions
# -----------------------------------------------------------------------------
st.markdown('<div class="section-header">2. Risk Distribution & Actions</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Risk Score Distribution**")
    if not risk.empty and "risk_score" in risk.columns:
        fig = px.histogram(risk, x="risk_score", nbins=25)
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=20),
                          xaxis_title="Risk Score", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run notebook to generate risk_table.csv")

with col2:
    st.markdown("**Suggested Actions**")
    if not risk.empty and "suggested_action" in risk.columns:
        counts = risk["suggested_action"].value_counts().reset_index()
        counts.columns = ["Action", "Count"]
        fig2 = px.pie(counts, names="Action", values="Count", hole=0.4)
        fig2.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No action data")

# -----------------------------------------------------------------------------
# 3. Contract vs Risk
# -----------------------------------------------------------------------------
st.markdown('<div class="section-header">3. Contract Type vs Average Risk</div>', unsafe_allow_html=True)

if not risk.empty and "Contract" in risk.columns and "risk_score" in risk.columns:
    by_c = risk.groupby("Contract", as_index=False)["risk_score"].mean().sort_values("risk_score", ascending=False)
    fig3 = px.bar(by_c, x="Contract", y="risk_score", text=by_c["risk_score"].round(3))
    fig3.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=20),
                        xaxis_title="", yaxis_title="Avg Risk Score")
    fig3.update_traces(textposition="outside")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Contract data not available")

# -----------------------------------------------------------------------------
# 4. SHAP
# -----------------------------------------------------------------------------
st.markdown('<div class="section-header">4. SHAP – Global Feature Importance</div>', unsafe_allow_html=True)

if not shap_imp.empty and "feature" in shap_imp.columns and "mean_abs_shap" in shap_imp.columns:
    top = shap_imp.head(12).sort_values("mean_abs_shap", ascending=True)
    fig4 = px.bar(top, x="mean_abs_shap", y="feature", orientation="h",
                  text=top["mean_abs_shap"].round(4))
    fig4.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20),
                        xaxis_title="Mean |SHAP|", yaxis_title="")
    st.plotly_chart(fig4, use_container_width=True)

    p1, p2 = st.columns(2)
    bar_png = BASE / "shap_summary_bar.png"
    bee_png = BASE / "shap_summary_beeswarm.png"
    if bar_png.exists():
        p1.image(str(bar_png), caption="SHAP Bar Plot")
    if bee_png.exists():
        p2.image(str(bee_png), caption="SHAP Beeswarm Plot")
else:
    st.info("Run SHAP section in notebook to generate shap_importance.csv")

# -----------------------------------------------------------------------------
# 5. At-risk table
# -----------------------------------------------------------------------------
st.markdown(
    f'<div class="section-header">5. At-Risk Customers with LIME Drivers ({len(filtered)} shown)</div>',
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No customers match the current filters.")
else:
    cols = [c for c in [
        "customerID", "Contract", "risk_score",
        "driver1", "w1", "driver2", "w2", "driver3", "w3",
        "suggested_action"
    ] if c in filtered.columns]

    show = filtered[cols].sort_values("risk_score", ascending=False) if "risk_score" in cols else filtered[cols]

    st.dataframe(show, use_container_width=True, height=360)

    st.download_button(
        "Download CSV",
        data=show.to_csv(index=False).encode("utf-8"),
        file_name="filtered_risk_table.csv",
        mime="text/csv",
    )

# -----------------------------------------------------------------------------
# 6. Customer detail
# -----------------------------------------------------------------------------
st.markdown('<div class="section-header">6. Customer Detail</div>', unsafe_allow_html=True)

if not filtered.empty and "customerID" in filtered.columns:
    options = (
        filtered.sort_values("risk_score", ascending=False)["customerID"].tolist()
        if "risk_score" in filtered.columns else filtered["customerID"].tolist()
    )
    pick = st.selectbox("Select Customer", options)
    row = filtered[filtered["customerID"] == pick].iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Risk Score", f"{float(row['risk_score']):.3f}" if "risk_score" in row.index else "—")
    m2.metric("Contract", str(row["Contract"]) if "Contract" in row.index else "—")
    m3.metric("Action", str(row["suggested_action"]) if "suggested_action" in row.index else "—")

    drivers = []
    for i in (1, 2, 3):
        d, w = f"driver{i}", f"w{i}"
        if d in row.index and pd.notna(row[d]) and str(row[d]) != "-":
            weight = float(row[w]) if w in row.index and pd.notna(row[w]) else 0.0
            drivers.append({"Driver": str(row[d]), "Weight": weight})

    if drivers:
        ddf = pd.DataFrame(drivers)
        fig5 = px.bar(ddf, x="Weight", y="Driver", orientation="h",
                      text=ddf["Weight"].round(3))
        fig5.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=20),
                           yaxis=dict(autorange="reversed"),
                           title=f"LIME Drivers — {pick}")
        st.plotly_chart(fig5, use_container_width=True)
else:
    st.info("No customer available for detail view.")

st.markdown("---")
st.caption("Logistic Regression · Decision Trees · Random Forest & Stacking · SMOTE · Ridge/Lasso/Elastic Net · LIME & SHAP")
