"""
Telecom Customer Churn Prevention & Retention Dashboard
Separated tabs · Motion · Stylish buttons · Light-mode safe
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
# Light-mode safe styling + motion + stylish buttons
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Page entrance */
    .block-container {
        animation: pageIn 0.45s ease-out;
    }
    @keyframes pageIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Title */
    .main-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.15rem;
        animation: slideDown 0.5s ease-out;
    }
    .sub-title {
        font-size: 0.95rem;
        color: #6b7280;
        margin-bottom: 1rem;
        animation: slideDown 0.65s ease-out;
    }
    @keyframes slideDown {
        from { opacity: 0; transform: translateY(-8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Section header */
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        color: #111827;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 0.35rem;
        margin: 0.3rem 0 1rem 0;
        animation: fadeSlide 0.4s ease-out;
    }
    @keyframes fadeSlide {
        from { opacity: 0; transform: translateX(-6px); }
        to   { opacity: 1; transform: translateX(0); }
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 0.8rem 0.95rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 18px rgba(0,0,0,0.08);
    }
    div[data-testid="stMetric"] label {
        color: #6b7280 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #111827 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #e5e7eb;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        color: #374151 !important;
        background: #f3f4f6;
        border: 1px solid #e5e7eb;
        border-bottom: none;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #e5e7eb;
        transform: translateY(-2px);
    }
    .stTabs [aria-selected="true"] {
        background: #111827 !important;
        color: #ffffff !important;
        border-color: #111827 !important;
    }

    /* Stylish primary buttons */
    .stDownloadButton > button,
    div[data-testid="stDownloadButton"] button,
    .stButton > button {
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.25rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
        box-shadow: 0 4px 12px rgba(17, 24, 39, 0.2) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
    }
    .stDownloadButton > button:hover,
    div[data-testid="stDownloadButton"] button:hover,
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 18px rgba(17, 24, 39, 0.28) !important;
        filter: brightness(1.08);
        color: #ffffff !important;
    }
    .stDownloadButton > button:active,
    div[data-testid="stDownloadButton"] button:active,
    .stButton > button:active {
        transform: translateY(0) !important;
        box-shadow: 0 2px 8px rgba(17, 24, 39, 0.18) !important;
    }

    /* Selectbox / inputs stay readable in light mode */
    .stSelectbox label, .stMultiSelect label, .stSlider label, .stTextInput label {
        color: #374151 !important;
        font-weight: 500;
    }

    /* Sidebar - soft dark but readable controls */
    section[data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #1f2937;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #e5e7eb !important;
    }
    section[data-testid="stSidebar"] label {
        color: #9ca3af !important;
    }
    /* Keep input fields readable */
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #1f2937 !important;
        color: #f9fafb !important;
        border-color: #374151 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="tag"] {
        background-color: #374151 !important;
        color: #f9fafb !important;
    }

    /* Dataframe */
    .stDataFrame {
        animation: fadeSlide 0.45s ease-out;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        overflow: hidden;
    }

    /* Divider */
    hr {
        margin: 1.2rem 0;
        border: none;
        border-top: 1px solid #e5e7eb;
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
st.markdown(
    '<div class="main-title">Telecom Customer Churn Prevention & Retention Engine</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Stacked Ensemble · SMOTE · LIME · SHAP · Retention Actions</div>',
    unsafe_allow_html=True,
)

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
    if (not risk.empty and "Contract" in risk.columns)
    else []
)
selected_contracts = st.sidebar.multiselect("Contract type", contracts, default=contracts)

actions = (
    sorted(risk["suggested_action"].dropna().unique().tolist())
    if (not risk.empty and "suggested_action" in risk.columns)
    else []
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
            (filtered["risk_score"] >= score_range[0])
            & (filtered["risk_score"] <= score_range[1])
        ]
    if selected_contracts and "Contract" in filtered.columns:
        filtered = filtered[filtered["Contract"].isin(selected_contracts)]
    if selected_actions and "suggested_action" in filtered.columns:
        filtered = filtered[filtered["suggested_action"].isin(selected_actions)]
    if search_id.strip() and "customerID" in filtered.columns:
        filtered = filtered[
            filtered["customerID"]
            .astype(str)
            .str.contains(search_id.strip(), case=False, na=False)
        ]

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Overview",
        "2. Risk & Actions",
        "3. Contract Analysis",
        "4. SHAP Insights",
        "5. At-Risk Table",
        "6. Customer Detail",
    ]
)

# TAB 1
with tab1:
    st.markdown('<div class="section-header">Overview</div>', unsafe_allow_html=True)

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

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Total Customers",
        f"{total_customers:,}" if isinstance(total_customers, int) else total_customers,
    )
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

# TAB 2
with tab2:
    st.markdown(
        '<div class="section-header">Risk Distribution & Recommended Actions</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Risk Score Distribution**")
        if not risk.empty and "risk_score" in risk.columns:
            fig = px.histogram(
                risk, x="risk_score", nbins=25, color_discrete_sequence=["#374151"]
            )
            fig.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="Risk Score",
                yaxis_title="Customers",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#f9fafb",
                font=dict(color="#111827"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run notebook to generate risk_table.csv")

    with col2:
        st.markdown("**Suggested Actions Mix**")
        if not risk.empty and "suggested_action" in risk.columns:
            counts = risk["suggested_action"].value_counts().reset_index()
            counts.columns = ["Action", "Count"]
            fig2 = px.pie(
                counts,
                names="Action",
                values="Count",
                hole=0.45,
                color_discrete_sequence=px.colors.sequential.Greys_r,
            )
            fig2.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#111827"),
            )
            fig2.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No action data available")

# TAB 3
with tab3:
    st.markdown(
        '<div class="section-header">Contract Type vs Average Risk</div>',
        unsafe_allow_html=True,
    )

    if not risk.empty and "Contract" in risk.columns and "risk_score" in risk.columns:
        by_c = (
            risk.groupby("Contract", as_index=False)["risk_score"]
            .mean()
            .sort_values("risk_score", ascending=False)
        )
        fig3 = px.bar(
            by_c,
            x="Contract",
            y="risk_score",
            text=by_c["risk_score"].round(3),
            color="risk_score",
            color_continuous_scale="Greys",
        )
        fig3.update_layout(
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="",
            yaxis_title="Avg Risk Score",
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f9fafb",
            font=dict(color="#111827"),
        )
        fig3.update_traces(textposition="outside")
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown(
            "**Insight:** Month-to-month contracts usually show higher average risk."
        )
    else:
        st.info("Contract data not available")

# TAB 4
with tab4:
    st.markdown(
        '<div class="section-header">SHAP – Global Feature Importance</div>',
        unsafe_allow_html=True,
    )

    if (
        not shap_imp.empty
        and "feature" in shap_imp.columns
        and "mean_abs_shap" in shap_imp.columns
    ):
        top = shap_imp.head(12).sort_values("mean_abs_shap", ascending=True)
        fig4 = px.bar(
            top,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            text=top["mean_abs_shap"].round(4),
            color="mean_abs_shap",
            color_continuous_scale="Greys",
        )
        fig4.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Mean |SHAP value|",
            yaxis_title="",
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f9fafb",
            font=dict(color="#111827"),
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
            st.caption(
                "Optional: place shap_summary_bar.png / shap_summary_beeswarm.png beside this file."
            )
    else:
        st.info("Run SHAP section in notebook to generate shap_importance.csv")

# TAB 5
with tab5:
    st.markdown(
        f'<div class="section-header">At-Risk Customers + LIME Drivers ({len(filtered)} shown)</div>',
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.warning("No customers match the current filters.")
    else:
        cols = [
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
        show = (
            filtered[cols].sort_values("risk_score", ascending=False)
            if "risk_score" in cols
            else filtered[cols]
        )

        st.dataframe(show, use_container_width=True, height=400)

        st.download_button(
            label="⬇ Download filtered CSV",
            data=show.to_csv(index=False).encode("utf-8"),
            file_name="filtered_risk_table.csv",
            mime="text/csv",
        )

# TAB 6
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
        m1.metric(
            "Risk Score",
            f"{float(row['risk_score']):.3f}" if "risk_score" in row.index else "—",
        )
        m2.metric("Contract", str(row["Contract"]) if "Contract" in row.index else "—")
        m3.metric(
            "Action",
            str(row["suggested_action"]) if "suggested_action" in row.index else "—",
        )

        drivers = []
        for i in (1, 2, 3):
            d, w = f"driver{i}", f"w{i}"
            if d in row.index and pd.notna(row[d]) and str(row[d]) != "-":
                weight = (
                    float(row[w]) if w in row.index and pd.notna(row[w]) else 0.0
                )
                drivers.append({"Driver": str(row[d]), "Weight": weight})

        if drivers:
            ddf = pd.DataFrame(drivers)
            fig5 = px.bar(
                ddf,
                x="Weight",
                y="Driver",
                orientation="h",
                text=ddf["Weight"].round(3),
                color="Weight",
                color_continuous_scale="Reds",
            )
            fig5.update_layout(
                height=260,
                margin=dict(l=20, r=20, t=40, b=20),
                yaxis=dict(autorange="reversed"),
                coloraxis_showscale=False,
                title=f"LIME Top Drivers — {pick}",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#f9fafb",
                font=dict(color="#111827"),
            )
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.info("No LIME drivers found for this customer.")
    else:
        st.info("No customer available. Adjust filters in the sidebar.")

st.markdown("---")
st.caption(
    "Logistic Regression · Decision Trees · Random Forest & Stacking · SMOTE · Ridge/Lasso/Elastic Net · LIME & SHAP"
)
