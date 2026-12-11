import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="ChurnPulse — Customer Churn & Retention",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- ChurnPulse Light Pastel UI Styling ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
    }

    .stApp {
        background-color: #f4f7fb;
        color: #172239;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hide default Streamlit header/footer clutter while keeping deploy/menu usable */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    .cp-topbar {
        background: #ffffff;
        border: 1px solid #e4eaf3;
        border-radius: 20px;
        padding: 14px 22px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        margin-bottom: 22px;
        box-shadow: 0 3px 8px rgba(36, 54, 86, 0.03);
    }

    .cp-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 21px;
        font-weight: 800;
        letter-spacing: -0.04em;
        color: #172239;
    }

    .cp-brand-badge {
        width: 36px;
        height: 36px;
        border-radius: 11px;
        background: #2864cc;
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 17px;
        font-weight: 800;
        box-shadow: 0 3px 7px rgba(40, 100, 204, 0.25);
    }

    .cp-brand span {
        color: #2864cc;
    }

    .cp-pill-badge {
        background: #eaf2ff;
        color: #245bb1;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }

    .cp-eyebrow {
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #2b60ac;
        margin-bottom: 6px;
    }

    .cp-title {
        font-size: 36px;
        font-weight: 800;
        letter-spacing: -0.045em;
        line-height: 1.15;
        color: #172239;
        margin: 0;
    }

    .cp-subtitle {
        color: #53637b;
        font-size: 14px;
        margin-top: 6px;
    }

    .cp-card {
        background: #ffffff;
        border: 1px solid #e4eaf3;
        border-radius: 20px;
        padding: 20px 22px;
        box-shadow: 0 3px 8px rgba(36, 54, 86, 0.03);
        margin-bottom: 14px;
    }

    .cp-kpi-blue {
        background: linear-gradient(135deg, #eff6ff 0%, #e2edff 100%);
        border: 1px solid #dceafa;
        border-radius: 20px;
        padding: 20px 22px;
        margin-bottom: 14px;
    }

    .cp-kpi-mint {
        background: linear-gradient(135deg, #e9faf3 0%, #d9f3e9 100%);
        border: 1px solid #d4efe7;
        border-radius: 20px;
        padding: 20px 22px;
        margin-bottom: 14px;
    }

    .cp-kpi-label {
        font-size: 14px;
        font-weight: 700;
        color: #2b405c;
        margin-bottom: 10px;
    }

    .cp-kpi-value {
        font-size: 32px;
        font-weight: 800;
        letter-spacing: -0.045em;
        color: #142137;
        line-height: 1.1;
    }

    .cp-kpi-sub {
        margin-top: 10px;
        font-size: 13px;
        color: #53637b;
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }

    .cp-chip-green {
        background: #dbf4e9;
        color: #137153;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }

    .cp-chip-red {
        background: #fff0ed;
        color: #a84133;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }

    .cp-chip-amber {
        background: #fff3dc;
        color: #895609;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }

    .cp-card-title {
        font-size: 17px;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #172239;
        margin: 0;
    }

    .cp-card-sub {
        font-size: 13px;
        color: #53637b;
        margin-top: 3px;
    }

    .cp-big-stat {
        font-size: 38px;
        font-weight: 800;
        letter-spacing: -0.05em;
        line-height: 1.05;
        margin-top: 14px;
    }

    .cp-bar-track {
        height: 12px;
        width: 100%;
        background: #f0f5fb;
        border-radius: 999px;
        overflow: hidden;
        display: flex;
        margin-top: 16px;
        margin-bottom: 14px;
    }

    .cp-seg-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 11px 0;
        border-bottom: 1px solid #edf1f6;
        gap: 12px;
    }

    .cp-seg-row:last-child {
        border-bottom: none;
    }

    .cp-footer {
        margin-top: 24px;
        padding-top: 14px;
        border-top: 1px solid #e4eaf3;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        color: #53637b;
        font-size: 13px;
    }

    /* Radio buttons styled like clean pills */
    div[role="radiogroup"] {
        flex-wrap: wrap;
        gap: 6px;
    }

    .stButton > button {
        border-radius: 999px;
        font-weight: 600;
        border: 1px solid #e1e7f0;
    }

    .stDownloadButton > button {
        border-radius: 999px;
        font-weight: 600;
        background-color: #234e96;
        color: #ffffff;
        border: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _generate_fallback_telco(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contracts = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n,
        p=[0.55, 0.24, 0.21],
    )
    internet = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n,
        p=[0.44, 0.34, 0.22],
    )
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n,
        p=[0.34, 0.19, 0.23, 0.24],
    )
    tenure = np.clip(rng.integers(1, 73, size=n), 1, 72)
    monthly = np.round(
        np.where(internet == "No", rng.uniform(19, 28, n), rng.uniform(35, 115, n))
        + np.where(contracts == "Month-to-month", 8.0, -4.0),
        2,
    )
    total = np.round(monthly * tenure, 2)
    security = rng.choice(["Yes", "No"], size=n, p=[0.35, 0.65])
    support = rng.choice(["Yes", "No"], size=n, p=[0.37, 0.63])
    paperless = rng.choice(["Yes", "No"], size=n, p=[0.60, 0.40])

    logits = (
        -1.35
        + np.where(contracts == "Month-to-month", 1.15, np.where(contracts == "One year", -0.25, -1.10))
        + np.where(internet == "Fiber optic", 0.55, -0.20)
        + np.where(payment == "Electronic check", 0.42, -0.10)
        + np.where(security == "No", 0.30, -0.35)
        + np.where(support == "No", 0.25, -0.30)
        - 0.025 * tenure
        + 0.006 * (monthly - 65)
    )
    probs = 1 / (1 + np.exp(-logits))
    churn = np.where(rng.random(n) < probs, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": [f"CUST-{10000 + i}" for i in range(n)],
            "Contract": contracts,
            "InternetService": internet,
            "PaymentMethod": payment,
            "OnlineSecurity": security,
            "TechSupport": support,
            "PaperlessBilling": paperless,
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": churn,
        }
    )


@st.cache_data(show_spinner=False)
def load_telco_data() -> tuple[pd.DataFrame, str]:
    local_candidates = [
        "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "Telco-Customer-Churn.csv",
        "data/Telco-Customer-Churn.csv",
    ]
    for path in local_candidates:
        try:
            df = pd.read_csv(path)
            return df, f"Local CSV ({path})"
        except Exception:
            continue

    url = "https://raw.githubusercontent.com/blastchar/telco-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    try:
        df = pd.read_csv(url)
        return df, "Telco Customer Churn Dataset"
    except Exception:
        return _generate_fallback_telco(), "Simulated Telco Dataset (Fallback)"


@st.cache_resource(show_spinner=False)
def train_churn_model(raw_df: pd.DataFrame):
    df = raw_df.copy()
    if "customerID" not in df.columns:
        df["customerID"] = [f"CUST-{1000 + i}" for i in range(len(df))]

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(1)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(65.0)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    for col in ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport", "PaperlessBilling"]:
        if col not in df.columns:
            df[col] = "No"
        df[col] = df[col].fillna("Unknown").astype(str)

    y = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport", "PaperlessBilling"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    clf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )

    X = df[num_cols + cat_cols]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf.fit(X_train, y_train)

    test_probs = clf.predict_proba(X_test)[:, 1]
    roc_auc = float(roc_auc_score(y_test, test_probs))
    acc = float(accuracy_score(y_test, (test_probs >= 0.5).astype(int)))

    df["churn_prob"] = clf.predict_proba(X)[:, 1]
    df["churn_pct"] = (df["churn_prob"] * 100).round(1)
    df["risk_tier"] = np.where(
        df["churn_prob"] >= 0.60,
        "High risk",
        np.where(df["churn_prob"] >= 0.35, "Medium risk", "Low risk"),
    )
    df["retention_action"] = np.where(
        df["Contract"] == "Month-to-month",
        "Offer 1-yr contract discount",
        np.where(
            df["InternetService"] == "Fiber optic",
            "Priority support + speed check",
            "Loyalty bundle / bill credit",
        ),
    )

    # Extract top positive & negative feature drivers
    ohe_names = list(clf.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols))
    feature_names = num_cols + ohe_names
    coefs = clf.named_steps["model"].coef_[0]
    drivers_df = pd.DataFrame({"feature": feature_names, "weight": coefs}).sort_values("weight", ascending=False)

    return clf, df, roc_auc, acc, drivers_df


def build_gauge(rate_pct: float) -> go.Figure:
    clamped = float(np.clip(rate_pct, 0.0, 50.0))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clamped,
            number={"suffix": "%", "font": {"size": 36, "color": "#172239", "family": "Manrope"}},
            gauge={
                "axis": {"range": [0, 50], "tickwidth": 1, "tickcolor": "#94a3b8", "dtick": 10},
                "bar": {"color": "#2864cc", "thickness": 0.26},
                "bgcolor": "#f4f7fb",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 15], "color": "#d9f3e9"},
                    {"range": [15, 30], "color": "#fff3dc"},
                    {"range": [30, 50], "color": "#ffe4e0"},
                ],
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=24, r=24, t=28, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Manrope", "color": "#53637b"},
    )
    return fig


raw_df, data_source = load_telco_data()
model, scored_df, roc_auc, acc, drivers_df = train_churn_model(raw_df)

# --- Top Bar ---
st.markdown(
    f"""
    <div class="cp-topbar">
        <div class="cp-brand">
            <div class="cp-brand-badge">~</div>
            <div>Churn<span>Pulse</span></div>
        </div>
        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
            <span class="cp-pill-badge">Logistic Regression · ROC-AUC {roc_auc:.3f}</span>
            <span class="cp-pill-badge" style="background:#e9faf3; color:#137153;">{data_source}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Navigation & Filters ---
nav_col, filter_col1, filter_col2, dl_col = st.columns([2.2, 1.2, 1.2, 1.1])

with nav_col:
    view = st.radio(
        "Dashboard views",
        ["Overview", "Churn Simulator", "High-Risk List", "Model Insights"],
        horizontal=True,
        label_visibility="collapsed",
    )

with filter_col1:
    contract_options = ["All contracts"] + sorted(scored_df["Contract"].unique().tolist())
    selected_contract = st.selectbox("Contract filter", contract_options, label_visibility="collapsed")

with filter_col2:
    risk_options = ["All risk tiers", "High risk", "Medium risk", "Low risk"]
    selected_risk = st.selectbox("Risk filter", risk_options, label_visibility="collapsed")

filtered_df = scored_df.copy()
if selected_contract != "All contracts":
    filtered_df = filtered_df[filtered_df["Contract"] == selected_contract]
if selected_risk != "All risk tiers":
    filtered_df = filtered_df[filtered_df["risk_tier"] == selected_risk]

if filtered_df.empty:
    filtered_df = scored_df.copy()
    st.info("No rows matched that filter combination—showing all customers.")

total_customers = len(filtered_df)
avg_churn_rate = float(filtered_df["churn_prob"].mean() * 100)
retention_rate = 100.0 - avg_churn_rate
rev_at_risk = float((filtered_df["MonthlyCharges"] * filtered_df["churn_prob"]).sum())
expected_churners = int(round(float(filtered_df["churn_prob"].sum())))
retained_customers = max(0, total_customers - expected_churners)

with dl_col:
    high_risk_export = filtered_df.sort_values("churn_prob", ascending=False)[
        ["customerID", "Contract", "InternetService", "tenure", "MonthlyCharges", "churn_pct", "risk_tier", "retention_action"]
    ]
    csv_bytes = high_risk_export.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export CSV",
        data=csv_bytes,
        file_name="churnpulse-high-risk-customers.csv",
        mime="text/csv",
        use_container_width=True,
    )

# --- Page Header ---
titles = {
    "Overview": ("Retention Overview", "Real Telco churn scoring, contract/service drivers, and retention exposure."),
    "Churn Simulator": ("Churn Simulator", "Adjust customer attributes or retention campaign lift to estimate real model outcomes."),
    "High-Risk List": ("High-Risk List", "Customers ranked by predicted churn probability with targeted retention actions."),
    "Model Insights": ("Model Insights", "Logistic Regression feature weights and model evaluation metrics on Telco data."),
}
page_title, page_sub = titles[view]

st.markdown(
    f"""
    <div style="margin-bottom: 18px;">
        <div class="cp-eyebrow">● RETENTION INTELLIGENCE</div>
        <h1 class="cp-title">{page_title}</h1>
        <div class="cp-subtitle">{page_sub}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ================= VIEW 1: OVERVIEW =================
if view == "Overview":
    c1, c2, c3 = st.columns([1.05, 1.45, 1.05])

    with c1:
        st.markdown(
            f"""
            <div class="cp-kpi-blue">
                <div class="cp-kpi-label">Total Customers</div>
                <div class="cp-kpi-value">{total_customers:,}</div>
                <div class="cp-kpi-sub">
                    <span class="cp-chip-green">↑ {retained_customers:,} retained</span>
                    <span>est. active base</span>
                </div>
            </div>
            <div class="cp-kpi-mint">
                <div class="cp-kpi-label">Monthly Revenue at Risk</div>
                <div class="cp-kpi-value">${rev_at_risk:,.0f}</div>
                <div class="cp-kpi-sub">
                    <span class="cp-chip-red">↓ {expected_churners:,} at risk</span>
                    <span>expected monthly churn</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        ret_share = (retained_customers / max(1, total_customers)) * 100
        st.markdown(
            f"""
            <div class="cp-card">
                <div class="cp-card-title">Customer Retention vs. Expected Churn</div>
                <div class="cp-card-sub">Model-estimated customer distribution for current filter</div>
                <div class="cp-big-stat" style="color:#172239;">{retained_customers:,} <span class="cp-chip-green">+{retention_rate:.1f}% retention</span></div>
                <div class="cp-bar-track">
                    <div style="width:{ret_share:.1f}%; background: linear-gradient(90deg, #8fd3c7, #5b8ee6);"></div>
                    <div style="width:{100 - ret_share:.1f}%; background: #ffd4c9;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:13px; color:#53637b;">
                    <span>● Expected Retained: <b>{retained_customers:,}</b></span>
                    <span>● Expected Churners: <b>{expected_churners:,}</b></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        badge_class = "cp-chip-red" if avg_churn_rate >= 30 else ("cp-chip-amber" if avg_churn_rate >= 15 else "cp-chip-green")
        badge_text = "High risk" if avg_churn_rate >= 30 else ("Moderate risk" if avg_churn_rate >= 15 else "Low risk")
        st.markdown(
            f"""
            <div class="cp-card" style="text-align:center;">
                <div style="display:flex; justify-content:space-between; align-items:center; text-align:left;">
                    <div>
                        <div class="cp-card-title">Churn Risk Gauge</div>
                        <div class="cp-card-sub">Mean predicted churn probability</div>
                    </div>
                    <span class="{badge_class}">{badge_text}</span>
                </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_gauge(avg_churn_rate), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    # Bottom row: Contract churn chart + High-risk segment breakdown
    b1, b2 = st.columns([1.45, 1.0])

    with b1:
        st.markdown(
            """
            <div class="cp-card">
                <div class="cp-card-title">Churn Rate by Contract &amp; Internet Service</div>
                <div class="cp-card-sub">Average predicted churn (%) across contract types</div>
            """,
            unsafe_allow_html=True,
        )
        contract_summary = (
            filtered_df.groupby("Contract", as_index=False)
            .agg(avg_churn=("churn_pct", "mean"), count=("customerID", "count"))
            .sort_values("avg_churn", ascending=False)
        )
        bar_fig = go.Figure(
            go.Bar(
                x=contract_summary["Contract"],
                y=contract_summary["avg_churn"],
                text=[f"{v:.1f}% ({c})" for v, c in zip(contract_summary["avg_churn"], contract_summary["count"])],
                textposition="outside",
                marker_color=["#5b8ee6", "#8abaff", "#9de4cf"][: len(contract_summary)],
            )
        )
        bar_fig.update_layout(
            height=270,
            margin=dict(l=12, r=12, t=24, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            yaxis=dict(title="Avg Churn (%)", gridcolor="#eef2f7", range=[0, max(55, contract_summary["avg_churn"].max() + 12)]),
            xaxis=dict(title=""),
            font={"family": "Manrope", "color": "#53637b"},
        )
        st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with b2:
        st.markdown(
            """
            <div class="cp-card">
                <div class="cp-card-title">Top Risk Segments</div>
                <div class="cp-card-sub">Highest-risk customer cohorts in current view</div>
            """,
            unsafe_allow_html=True,
        )
        seg_grp = (
            filtered_df.groupby(["Contract", "InternetService"], as_index=False)
            .agg(
                customers=("customerID", "count"),
                churn_rate=("churn_pct", "mean"),
                mrr_risk=("MonthlyCharges", lambda s: float((s * filtered_df.loc[s.index, "churn_prob"]).sum())),
            )
            .sort_values("churn_rate", ascending=False)
            .head(4)
        )
        for _, row in seg_grp.iterrows():
            chip = "cp-chip-red" if row["churn_rate"] >= 35 else ("cp-chip-amber" if row["churn_rate"] >= 20 else "cp-chip-green")
            st.markdown(
                f"""
                <div class="cp-seg-row">
                    <div>
                        <div style="font-weight:700; font-size:14px;">{row['Contract']} · {row['InternetService']}</div>
                        <div style="font-size:12px; color:#53637b;">{int(row['customers']):,} customers · ${row['mrr_risk']:,.0f}/mo at risk</div>
                    </div>
                    <span class="{chip}">{row['churn_rate']:.1f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


# ================= VIEW 2: CHURN SIMULATOR =================
elif view == "Churn Simulator":
    sim_left, sim_right = st.columns([1.1, 1.1])

    with sim_left:
        st.markdown('<div class="cp-card"><div class="cp-card-title">Single Customer Profile Inputs</div><div class="cp-card-sub">Adjust attributes to run live Logistic Regression scoring</div></div>', unsafe_allow_html=True)
        sim_contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        sim_internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        sim_payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        sim_tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=6)
        sim_monthly = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=85.0, step=1.0)
        sim_security = st.selectbox("Online Security", ["No", "Yes"])
        sim_support = st.selectbox("Tech Support", ["No", "Yes"])
        sim_paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        customer_input = pd.DataFrame(
            [
                {
                    "tenure": sim_tenure,
                    "MonthlyCharges": sim_monthly,
                    "TotalCharges": sim_tenure * sim_monthly,
                    "Contract": sim_contract,
                    "InternetService": sim_internet,
                    "PaymentMethod": sim_payment,
                    "OnlineSecurity": sim_security,
                    "TechSupport": sim_support,
                    "PaperlessBilling": sim_paperless,
                }
            ]
        )
        pred_prob = float(model.predict_proba(customer_input)[0, 1])
        pred_pct = pred_prob * 100.0

    with sim_right:
        st.markdown(
            f"""
            <div class="cp-card">
                <div class="cp-card-title">Predicted Churn Score</div>
                <div class="cp-card-sub">Real-time output from trained Logistic Regression model</div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_gauge(pred_pct), use_container_width=True, config={"displayModeBar": False})

        campaign_lift = st.slider("Retention Campaign Effectiveness (%)", min_value=0, max_value=80, value=25, step=5)
        post_campaign_pct = max(0.0, pred_pct * (1.0 - campaign_lift / 100.0))
        protected_monthly = sim_monthly * pred_prob * (campaign_lift / 100.0)

        m1, m2, m3 = st.columns(3)
        m1.metric("Raw Churn Risk", f"{pred_pct:.1f}%")
        m2.metric("After Campaign", f"{post_campaign_pct:.1f}%", delta=f"-{pred_pct - post_campaign_pct:.1f} pts", delta_color="inverse")
        m3.metric("Monthly Rev Saved", f"${protected_monthly:.2f}")

        st.markdown("</div>", unsafe_allow_html=True)


# ================= VIEW 3: HIGH-RISK LIST =================
elif view == "High-Risk List":
    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-card-title">Prioritized At-Risk Customers</div>
            <div class="cp-card-sub">Sorted by highest predicted churn probability</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    display_cols = [
        "customerID",
        "Contract",
        "InternetService",
        "tenure",
        "MonthlyCharges",
        "churn_pct",
        "risk_tier",
        "retention_action",
    ]
    st.dataframe(
        filtered_df.sort_values("churn_prob", ascending=False)[display_cols].head(100),
        use_container_width=True,
        hide_index=True,
    )


# ================= VIEW 4: MODEL INSIGHTS =================
elif view == "Model Insights":
    k1, k2, k3 = st.columns(3)
    k1.metric("Test ROC-AUC", f"{roc_auc:.3f}")
    k2.metric("Test Accuracy", f"{acc * 100:.1f}%")
    k3.metric("Training Rows", f"{len(scored_df):,}")

    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-card-title">Top Feature Drivers (Logistic Regression Coefficients)</div>
            <div class="cp-card-sub">Positive weights increase churn likelihood; negative weights support retention</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    top_pos = drivers_df.head(6)
    top_neg = drivers_df.tail(6).sort_values("weight", ascending=True)
    combined_drivers = pd.concat([top_pos, top_neg], ignore_index=True)

    drv_fig = go.Figure(
        go.Bar(
            x=combined_drivers["weight"],
            y=combined_drivers["feature"],
            orientation="h",
            marker_color=["#ee9f90" if w > 0 else "#8fd3c7" for w in combined_drivers["weight"]],
        )
    )
    drv_fig.update_layout(
        height=360,
        margin=dict(l=16, r=16, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Log-Odds Weight", gridcolor="#eef2f7"),
        yaxis=dict(autorange="reversed"),
        font={"family": "Manrope", "color": "#53637b"},
    )
    st.plotly_chart(drv_fig, use_container_width=True, config={"displayModeBar": False})

# --- Footer ---
st.markdown(
    f"""
    <div class="cp-footer">
        <span>ChurnPulse · Real ML Scoring (Logistic Regression)</span>
        <span>Source: {data_source}</span>
    </div>
    """,
    unsafe_allow_html=True,
)