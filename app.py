"""Streamlit serving application for the Employee Attrition MLOps Pipeline.

Features:
- Live employee attrition inference with class probability visualization & risk gauge.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata, lineage, and tournament benchmark inspector.
- Real-time statistical data drift monitoring dashboard.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from src.monitor_drift import analyze_drift, get_feature_columns, log_inference
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
FALLBACK_MODEL_PATH = BASE_DIR / "model.pkl"
SELECTION_PATH = BASE_DIR / "reports" / "model_selection.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
X_TEST_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Employee Attrition (1).csv"
LOG_PATH = BASE_DIR / "logs" / "inference_logs.csv"

st.set_page_config(
    page_title="Employee Attrition MLOps Portal",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; color: #172b4d; }
    header[data-testid="stHeader"] { background: rgba(244,247,251,.96) !important; }

    [data-testid="stSidebar"] {
        background: #102a43;
        border-right: 1px solid #dce5ef;
    }
    [data-testid="stSidebar"] * { color: #edf4fb !important; }
    /* Sidebar metric cards use a light surface, so force dark, readable text.
       The !important rules also override Streamlit's nested metric typography. */
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        background: #ffffff !important;
        border: 1px solid #d8e3ee !important;
        border-radius: 12px !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetric"] label,
    [data-testid="stSidebar"] [data-testid="stMetricLabel"],
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] p,
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] div {
        color: #52677d !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"],
    [data-testid="stSidebar"] [data-testid="stMetricValue"] div,
    [data-testid="stSidebar"] [data-testid="stMetricValue"] span {
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
        font-weight: 800 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] p,
    [data-testid="stSidebar"] [data-testid="stAlert"] span { color: #17324d !important; }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label, .stApp li,
    [data-testid="stMarkdownContainer"] { color: #172b4d; }

    [data-testid="stMetric"] {
        background: #fff; border: 1px solid #e1e8f0; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 4px 14px rgba(16,36,58,.05);
    }
    [data-testid="stMetricLabel"] p { color: #61758b !important; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #102a43 !important; font-weight: 800; }

    .hero-banner {
        background: linear-gradient(115deg,#102a43 0%,#155e75 58%,#0f766e 100%);
        border-radius: 18px; padding: 1.8rem 2.1rem; margin-bottom: 1.35rem;
        border: 1px solid rgba(255,255,255,.25);
        box-shadow: 0 12px 30px rgba(16,42,67,.13);
    }
    .hero-badge {
        display: inline-block; background: rgba(255,255,255,.13);
        border: 1px solid rgba(255,255,255,.28); color: #d7f7f2 !important;
        font-size: .72rem; font-weight: 700; letter-spacing: .08em;
        text-transform: uppercase; padding: 5px 12px; border-radius: 999px;
        margin-bottom: .7rem;
    }
    .hero-title { font-size: 2rem; font-weight: 800; margin: 0; color: #fff !important; }
    .hero-sub { font-size: .95rem; color: #e0f2f1 !important; margin: .45rem 0 0; }

    .glass-kpi {
        background: #fff; border: 1px solid #e1e8f0; border-radius: 15px;
        padding: 1.05rem 1.2rem; box-shadow: 0 5px 18px rgba(16,36,58,.06);
        min-height: 122px; transition: transform .18s ease, box-shadow .18s ease;
    }
    .glass-kpi:hover { transform: translateY(-2px); box-shadow: 0 9px 22px rgba(16,36,58,.10); }
    .kpi-top { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:.35rem; }
    .kpi-title { font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:#61758b !important; }
    .kpi-num { font-size:1.35rem; font-weight:800; color:#102a43 !important; line-height:1.25; overflow-wrap:break-word; }
    .kpi-tag { display:inline-block; margin-top:.4rem; font-size:.72rem; font-weight:700; color:#0f766e !important; background:#e3f5f1; padding:3px 9px; border-radius:999px; }

    .verdict-high { background:#fff1f0; border:1px solid #fecaca; border-left:5px solid #dc2626; border-radius:14px; padding:1.25rem; }
    .verdict-low { background:#eaf8f3; border:1px solid #a7e3cf; border-left:5px solid #0f9f79; border-radius:14px; padding:1.25rem; }
    .verdict-high h3, .verdict-high p { color:#7f1d1d !important; }
    .verdict-low h3, .verdict-low p { color:#065f46 !important; }

    .stTabs [data-baseweb="tab-list"] { gap:8px; background:#e9eff6; padding:6px; border-radius:12px; border:1px solid #dce5ef; }
    .stTabs [data-baseweb="tab"] { border-radius:9px; padding:8px 15px; font-weight:700; color:#52677d !important; }
    .stTabs [aria-selected="true"] { background:#fff !important; color:#0f766e !important; box-shadow:0 2px 7px rgba(16,36,58,.08); }

    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
    div[data-baseweb="input"] input, div[data-baseweb="base-input"] input,
    textarea {
        background:#fff !important; color:#172b4d !important; border-color:#cbd8e5 !important;
    }
    div[data-baseweb="select"] svg { fill:#52677d !important; }
    ul[data-baseweb="menu"] { background:#fff !important; border:1px solid #dce5ef !important; }
    ul[data-baseweb="menu"] li { color:#172b4d !important; }
    ul[data-baseweb="menu"] li:hover { background:#e9f4f5 !important; }

    [data-testid="stExpander"] summary { background:#edf3f8; color:#17324d !important; border-radius:10px; }
    [data-testid="stExpander"] summary span, [data-testid="stExpander"] summary p { color:#17324d !important; }
    [data-testid="stExpanderDetails"] p, [data-testid="stExpanderDetails"] span { color:#334e68 !important; }

    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        background:linear-gradient(135deg,#0f766e 0%,#155e75 100%) !important;
        color:#fff !important; border:0 !important; border-radius:10px;
        padding:.68rem 1.35rem; font-weight:800;
    }
    div.stButton > button[kind="secondary"] { border:1px solid #cbd8e5; color:#155e75; border-radius:10px; }
    [data-testid="stDataFrame"] { border:1px solid #dce5ef; border-radius:10px; overflow:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plotly(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(color="#334e68", size=13),
        title=dict(font=dict(color="#102a43", size=17)),
        legend=dict(font=dict(color="#334e68", size=13)),
        xaxis=dict(
            title_font=dict(color="#334e68", size=13),
            tickfont=dict(color="#52677d", size=12),
            gridcolor="rgba(148, 163, 184, 0.28)",
        ),
        yaxis=dict(
            title_font=dict(color="#334e68", size=13),
            tickfont=dict(color="#52677d", size=12),
            gridcolor="rgba(148, 163, 184, 0.28)",
        ),
    )
    return fig


def pretty_label(pred_val) -> str:
    if isinstance(pred_val, (int, np.integer)):
        return "Left" if int(pred_val) == 1 else "Stayed"
    s = str(pred_val).strip()
    if s in {"1", "Left"}:
        return "Left"
    if s in {"0", "Stayed"}:
        return "Stayed"
    return s.title()


@st.cache_resource
def load_champion_model():
    for path in (MODEL_PATH, FALLBACK_MODEL_PATH):
        if path.exists():
            return joblib.load(path), path
    return None, None


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


@st.cache_data
def load_reference_data():
    full_df = None
    for candidate in (TRAIN_PATH, RAW_DATA_PATH):
        if candidate.exists():
            df = pd.read_csv(candidate)
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
            if "employee_id" in df.columns:
                df = df.drop(columns=["employee_id"])
            full_df = df
            break

    if X_TEST_PATH.exists():
        feat_df = pd.read_csv(X_TEST_PATH)
        feat_df.columns = feat_df.columns.str.strip().str.lower().str.replace(" ", "_")
        if "employee_id" in feat_df.columns:
            feat_df = feat_df.drop(columns=["employee_id"])
    elif full_df is not None:
        feat_df = full_df.drop(columns=["attrition"], errors="ignore")
    else:
        feat_df = None

    return full_df, feat_df


def load_logs_safe(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


model, active_model_path = load_champion_model()
selection, metrics = load_reports()
full_df, feat_df = load_reference_data()
log_df = load_logs_safe(LOG_PATH)

# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🎯 Attrition MLOps")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Val Acc", f"{crit.get('validation_accuracy_pct', 0.0):.1f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics and "accuracy" in metrics:
                st.metric("Test Acc", f"{metrics.get('accuracy', 0.0) * 100:.1f}%")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.3f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria tournament rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to generate reports.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    st.metric("Logged Inferences", len(log_df))
    if MONITORING_AVAILABLE:
        st.success("Drift Guard: Active")
    else:
        st.warning("Drift Guard: `src/monitor_drift.py` missing")

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# -----------------------------------------------------------------------------
# Hero Header & KPI Row
# -----------------------------------------------------------------------------
champion_name = (
    selection.get("champion", {}).get("display_name")
    if selection and "champion" in selection
    else (type(model.named_steps["Model"]).__name__ if model and hasattr(model, "named_steps") else "Champion Model")
)

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">⚡ DVC • MLFLOW • OPTUNA PRODUCTION PIPELINE</div>
        <h1 class="hero-title">Employee Attrition Intelligence Portal</h1>
        <p class="hero-sub">
            Real-time employee retention risk scoring, model lineage & benchmark inspection, and statistical data drift monitoring.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None or feat_df is None:
    st.error(
        f"Champion model or processed features not found (`{MODEL_PATH}`). "
        "Please run `dvc repro` to build the pipeline artifacts."
    )
    st.stop()

test_acc = metrics.get("accuracy") if metrics else None
f1_macro = metrics.get("f1_macro") if metrics else None
pred_ms = metrics.get("champion_prediction_time_ms") if metrics else None

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="glass-kpi">
            <div class="kpi-top"><span class="kpi-title">Champion Model</span><span>🏆</span></div>
            <div class="kpi-num">{champion_name}</div>
            <span class="kpi-tag">{active_model_path.name if active_model_path else "model.pkl"}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    acc_txt = f"{test_acc * 100:.2f}%" if test_acc is not None else "Ready"
    f1_txt = f"Macro F1: {f1_macro:.3f}" if f1_macro is not None else "Stratified CV"
    st.markdown(
        f"""
        <div class="glass-kpi">
            <div class="kpi-top"><span class="kpi-title">Test Accuracy</span><span>🎯</span></div>
            <div class="kpi-num">{acc_txt}</div>
            <span class="kpi-tag">{f1_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    lat_txt = f"{pred_ms:.2f} ms" if pred_ms is not None else "< 5.0 ms"
    st.markdown(
        f"""
        <div class="glass-kpi">
            <div class="kpi-top"><span class="kpi-title">Inference Latency</span><span>⚡</span></div>
            <div class="kpi-num">{lat_txt}</div>
            <span class="kpi-tag">{feat_df.shape[1]} Features</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="glass-kpi">
            <div class="kpi-top"><span class="kpi-title">Logged Predictions</span><span>📡</span></div>
            <div class="kpi-num">{len(log_df):,}</div>
            <span class="kpi-tag">logs/inference_logs.csv</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🎯 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: LIVE INFERENCE ------------------
with tab_predict:
    st.header("Employee Attrition Risk Classification")
    st.write("Adjust employee attributes below to get real-time retention vs. attrition predictions from the champion pipeline:")

    num_cols = feat_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feat_df.columns if c not in num_cols]

    preset = st.selectbox(
        "Quick Profile Preset",
        ["Sample Record #0", "High Attrition Risk Profile", "Strong Retention Profile"],
    )
    base_row = feat_df.iloc[0].to_dict()
    if preset == "High Attrition Risk Profile":
        for k, v in base_row.items():
            if "overtime" in k:
                base_row[k] = "Yes"
            elif "satisfaction" in k or "balance" in k:
                base_row[k] = "Low"
            elif "income" in k or "salary" in k:
                base_row[k] = float(feat_df[k].quantile(0.10)) if pd.api.types.is_numeric_dtype(feat_df[k]) else v
    elif preset == "Strong Retention Profile":
        for k, v in base_row.items():
            if "overtime" in k:
                base_row[k] = "No"
            elif "satisfaction" in k or "balance" in k:
                base_row[k] = "High"
            elif "income" in k or "salary" in k:
                base_row[k] = float(feat_df[k].quantile(0.85)) if pd.api.types.is_numeric_dtype(feat_df[k]) else v

    user_payload = {}
    with st.form("live_inference_form"):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("#### Numeric Attributes")
            for col in num_cols:
                c_min = float(feat_df[col].min())
                c_max = float(feat_df[col].max())
                default_val = base_row.get(col, feat_df[col].median())
                if pd.isna(default_val):
                    default_val = float(feat_df[col].median())
                label = col.replace("_", " ").title()
                if pd.api.types.is_integer_dtype(feat_df[col]):
                    user_payload[col] = st.number_input(
                        label,
                        min_value=int(c_min),
                        max_value=int(max(c_max, c_min + 1)),
                        value=int(round(float(default_val))),
                        step=1,
                    )
                else:
                    user_payload[col] = st.number_input(
                        label,
                        min_value=float(c_min),
                        max_value=float(max(c_max, c_min + 1.0)),
                        value=float(default_val),
                    )

        with col2:
            st.markdown("#### Categorical Attributes")
            for col in cat_cols:
                opts = sorted(feat_df[col].dropna().astype(str).unique().tolist())
                def_str = str(base_row.get(col, opts[0] if opts else ""))
                idx = opts.index(def_str) if def_str in opts else 0
                user_payload[col] = st.selectbox(col.replace("_", " ").title(), options=opts, index=idx)

        submitted = st.form_submit_button("Predict Attrition Risk", type="primary", width="stretch")

    if submitted:
        input_data = pd.DataFrame([user_payload])[feat_df.columns]
        raw_pred = model.predict(input_data)[0]
        label_pred = pretty_label(raw_pred)

        proba_dict = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_data)[0]
            classes = [pretty_label(c) for c in getattr(model, "classes_", [0, 1])]
            proba_dict = {classes[i]: float(probs[i]) for i in range(len(classes))}

        if MONITORING_AVAILABLE:
            log_inference(input_data, label_pred, proba_dict or {}, log_path=LOG_PATH)

        st.divider()
        res_left, res_right = st.columns([1.15, 1], gap="large")

        with res_left:
            is_high_risk = label_pred == "Left"
            banner_cls = "verdict-high" if is_high_risk else "verdict-low"
            headline = "🚨 Predicted Outcome: High Attrition Risk (Left)" if is_high_risk else "✅ Predicted Outcome: Likely to Stay"
            st.markdown(
                f"""
                <div class="{banner_cls}">
                    <h3 style="margin:0 0 6px 0; color:#ffffff;">{headline}</h3>
                    <p style="margin:0; color:#ffffff;">
                        Logged to <code>logs/inference_logs.csv</code> for real-time drift tracking.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if proba_dict:
                prob_df = pd.DataFrame(list(proba_dict.items()), columns=["Outcome", "Probability"])
                fig_prob = px.bar(
                    prob_df,
                    x="Outcome",
                    y="Probability",
                    color="Outcome",
                    color_discrete_map={"Stayed": "#10b981", "Left": "#ef4444"},
                    title="Class Probability Distribution",
                )
                fig_prob.update_layout(yaxis_range=[0, 1], height=300)
                style_plotly(fig_prob)
                st.plotly_chart(fig_prob, width="stretch")

        with res_right:
            risk_pct = (proba_dict.get("Left", 1.0 if is_high_risk else 0.0) * 100.0) if proba_dict else (100.0 if is_high_risk else 0.0)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(risk_pct, 1),
                    number={"suffix": "%", "font": {"size": 40, "color": "#102a43"}},
                    title={"text": "Attrition Risk Gauge", "font": {"size": 17, "color": "#102a43"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#52677d", "tickfont": {"color": "#52677d"}},
                        "bar": {"color": "#ef4444" if is_high_risk else "#10b981"},
                        "steps": [
                            {"range": [0, 35], "color": "rgba(16, 185, 129, 0.25)"},
                            {"range": [35, 65], "color": "rgba(245, 158, 11, 0.25)"},
                            {"range": [65, 100], "color": "rgba(239, 68, 68, 0.30)"},
                        ],
                    },
                )
            )
            style_plotly(fig_gauge)
            fig_gauge.update_layout(height=330, margin=dict(l=20, r=20, t=55, b=10))
            st.plotly_chart(fig_gauge, width="stretch")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write("All tuned candidate models were benchmarked to select the optimal production champion:")

    if COMPARISON_PATH.exists():
        comp_df = pd.read_csv(COMPARISON_PATH)
        st.dataframe(comp_df, width="stretch")

        if "Model" in comp_df.columns and "Val acc %" in comp_df.columns:
            fig_comp = px.bar(
                comp_df.sort_values("Val acc %", ascending=True),
                x="Val acc %",
                y="Model",
                orientation="h",
                color="Val acc %",
                color_continuous_scale="Viridis",
                title="Validation Accuracy (%) by Candidate Model",
            )
            style_plotly(fig_comp)
            st.plotly_chart(fig_comp, width="stretch")
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate `reports/model_comparison.csv`.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference dataset using **Kolmogorov–Smirnov (KS)** "
        "for numeric features and **Chi-Square** for categorical features."
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    current_logs = load_logs_safe(LOG_PATH)
    if not current_logs.empty and MONITORING_AVAILABLE:
        st.write(f"**Total production records logged:** `{len(current_logs)}`")

        if run_check or len(current_logs) >= 5:
            ref_cols = get_feature_columns(X_TEST_PATH) or feat_df.columns.tolist()
            common_cols = [c for c in ref_cols if c in current_logs.columns and c in feat_df.columns]
            report = analyze_drift(feat_df[common_cols], current_logs[common_cols])

            if report["dataset_drift_detected"]:
                st.error(
                    f"⚠️ DRIFT DETECTED: {report['drifted_features']}/{report['total_features']} "
                    f"features drifted ({report['drift_share_pct']}%)"
                )
            else:
                st.success(
                    f"✅ HEALTHY DISTRIBUTION: {report['drifted_features']}/{report['total_features']} "
                    f"features drifted ({report['drift_share_pct']}%)"
                )

            drift_rows = [
                {
                    "Feature": feat,
                    "Test": res["test"],
                    "Statistic": round(res.get("statistic", 0.0), 4),
                    "p-value": round(res["p_value"], 4),
                    "Status": "DRIFT ⚠️" if res["drifted"] else "HEALTHY ✅",
                }
                for feat, res in report["feature_results"].items()
            ]
            st.dataframe(pd.DataFrame(drift_rows), width="stretch")

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(current_logs.tail(10), width="stretch")
    elif not MONITORING_AVAILABLE:
        st.warning("Create `src/monitor_drift.py` to run drift analysis.")
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")