"""
Telecom Customer Churn Prevention & Retention Dashboard
Separated tabs · Smooth motion · Classic & clear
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
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent

# -----------------------------------------------------------------------------
# Motion + classic styling
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Page fade */
    .block-container {
        animation: pageIn 0.5s ease-out;
    }
    @keyframes pageIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Title */
    .main-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #111;
        margin-bottom: 0.15rem;
        animation: slideDown 0.55s ease-out;
    }
    .sub-title {
        font-size: 0.95rem;
        color: #555;
        margin-bottom: 1rem;
        animation: slideDown 0.7s ease-out;
    }
    @keyframes slideDown {
        from { opacity: 0; transform: translateY(-10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Section headers inside tabs */
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        color: #111;
        border-bottom: 2px solid #222;
        padding-bottom: 0.35rem;
        margin: 0.4rem 0 1rem 0;
        animation: fadeSlide 0.45s ease-out;
    }
    @keyframes fadeSlide {
        from { opacity: 0; transform: translateX(-8px); }
        to   { opacity: 1; transform: translateX(0); }
    }

    /* Metric cards motion */
    div[data-testid="stMetric"] {
        background: #fafafa;
        border: 1px solid #e5e5e5;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #e5e5e5;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.15rem;
        font-weight: 600;
        background: #f3f3f3;
        transition: background 0.25s ease, transform 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #e8e8e8;
        transform: translateY(-2px);
    }
    .stTabs [aria-selected="true"] {
        background: #111 !important;
        color: white !important;
    }

    /* Dataframe soft entrance */
    .stDataFrame {
        animation: fadeSlide 0.5s ease-out;
    }

    /* Sidebar */
    div[data-testid="stSidebar"] {
        background: #111;
    }
    div[data-testid="stSidebar"] * {
        color: #eee !important;
    }
    div[data-testid="stSidebar"] label {
        color: #aaa !important;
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
st.markdown('<div class="sub-title">Stacked Ensemble · SMOTE · LIME · SHAP · Retention Actions</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Sidebar filters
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
# Filter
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
# SEPARATED TABS (each feature on its own screen)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Overview",
    "2. Risk & Actions",
    "3. Contract Analysis",
    "4. SHAP Insights",
    "5. At-Risk Table",
    "6. Customer Detail",
])

# ========================= TAB 1: OVERVIEW =========================
with tab1:
    st.markdown('<div class="section-header">Overview</div>', unsafe_allow_html=True)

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

    st.markdown("---")
    st.markdown("**What this project covers**")
    st.markdown(
        """
        - Class imbalance handled with **SMOTE**
        - Base models: Logistic Regression, Ridge, Lasso, Elastic Net, Decision Tree, Random Forest
        - Final model: **Stacked Ensemble**
        - Explainability: **LIME** (customer-level) and **SHAP** (global)
        - Output: risk score + top drivers + suggested retention action
        """
    )

# ========================= TAB 2: RISK & ACTIONS =========================
with tab2:
    st.markdown('<div class="section-header">Risk Distribution & Recommended Actions</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Risk Score Distribution**")
        if not risk.empty and "risk_score" in risk.columns:
            fig = px.histogram(risk, x="risk_score", nbins=25, color_discrete_sequence=["#333"])
            fig.update_layout(
                height=320, margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="Risk Score", yaxis_title="Customers",
                transition_duration=400,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run notebook to generate risk_table.csv")

    with col2:
        st.markdown("**Suggested Actions Mix**")
        if not risk.empty and "suggested_action" in risk.columns:
            counts = risk["suggested_action"].value_counts().reset_index()
            counts.columns = ["Action", "Count"]
            fig2 = px.pie(counts, names="Action", values="Count", hole=0.45)
            fig2.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=20))
            fig2.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No action data available")

# ========================= TAB 3: CONTRACT =========================
with tab3:
    st.markdown('<div class="section-header">Contract Type vs Average Risk</div>', unsafe_allow_html=True)

    if not risk.empty and "Contract" in risk.columns and "risk_score" in risk.columns:
        by_c = (
            risk.groupby("Contract", as_index=False)["risk_score"]
            .mean()
            .sort_values("risk_score", ascending=False)
        )
        fig3 = px.bar(
            by_c, x="Contract", y="risk_score",
            text=by_c["risk_score"].round(3),
            color="risk_score",
            color_continuous_scale="Greys",
        )
        fig3.update_layout(
            height=340, margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="", yaxis_title="Avg Risk Score",
            coloraxis_showscale=False,
            transition_duration=400,
        )
        fig3.update_traces(textposition="outside")
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("**Insight:** Month-to-month contracts usually show higher average risk than longer contracts.")
    else:
        st.info("Contract data not available")

# ========================= TAB 4: SHAP =========================
with tab4:
    st.markdown('<div class="section-header">SHAP – Global Feature Importance</div>', unsafe_allow_html=True)

    if not shap_imp.empty and "feature" in shap_imp.columns and "mean_abs_shap" in shap_imp.columns:
        top = shap_imp.head(12).sort_values("mean_abs_shap", ascending=True)
        fig4 = px.bar(
            top, x="mean_abs_shap", y="feature", orientation="h",
            text=top["mean_abs_shap"].round(4),
            color="mean_abs_shap",
            color_continuous_scale="Greys",
        )
        fig4.update_layout(
            height=400, margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Mean |SHAP value|", yaxis_title="",
            coloraxis_showscale=False,
            transition_duration=400,
        )
        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("**Notebook SHAP plots**")
        p1, p2 = st.columns(2)
        bar_png = BASE / "shap_summary_bar.png"
        bee_png = BASE / "shap_summary_beeswarm.png"
        if bar_png.exists():
            p1.image(str(bar_png), caption="SHAP Bar Plot")
        if bee_png.exists():
            p2.image(str(bee_png), caption="SHAP Beeswarm Plot")
        if not bar_png.exists() and not bee_png.exists():
            st.caption("Optional: place shap_summary_bar.png / shap_summary_beeswarm.png in the same folder.")
    else:
        st.info("Run SHAP section in notebook to generate shap_importance.csv")

# ========================= TAB 5: AT-RISK TABLE =========================
with tab5:
    st.markdown(
        f'<div class="section-header">At-Risk Customers + LIME Drivers ({len(filtered)} shown)</div>',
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

        show = (
            filtered[cols].sort_values("risk_score", ascending=False)
            if "risk_score" in cols else filtered[cols]
        )

        st.dataframe(show, use_container_width=True, height=400)

        st.download_button(
            "Download filtered CSV",
            data=show.to_csv(index=False).encode("utf-8"),
            file_name="filtered_risk_table.csv",
            mime="text/csv",
        )

# ========================= TAB 6: CUSTOMER DETAIL =========================
with tab6:
    st.markdown('<div class="section-header">Customer Detail</div>', unsafe_allow_html=True)

    if not filtered.empty and "customerID" in filtered.columns:
        options = (
            filtered.sort_values("risk_score", ascending=False)["customerID"].tolist()
            if "risk_score" in filtered.columns
            else filtered["customerID"].tolist()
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
            fig5 = px.bar(
                ddf, x="Weight", y="Driver", orientation="h",
                text=ddf["Weight"].round(3),
                color="Weight",
                color_continuous_scale="Reds",
            )
            fig5.update_layout(
                height=260, margin=dict(l=20, r=20, t=40, b=20),
                yaxis=dict(autorange="reversed"),
                coloraxis_showscale=False,
                title=f"LIME Top Drivers — {pick}",
                transition_duration=400,
            )
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.info("No LIME drivers found for this customer.")
    else:
        st.info("No customer available. Adjust filters in the sidebar.")

st.markdown("---")
st.caption("Logistic Regression · Decision Trees · Random Forest & Stacking · SMOTE · Ridge/Lasso/Elastic Net · LIME & SHAP")
