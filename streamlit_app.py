"""
Zerve Hackathon — Premium Interactive Dashboard
=================================================
Fully self-contained. No CSV, no pkl files required.
Deploy on Zerve → Streamlit deployment type.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config & custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Zerve Hackathon: Predicting User Success",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ===== FORCE DARK THEME EVERYWHERE ===== */
html, body, [class*="st-"],
.stApp, .main, .block-container,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stBottom"] {
    font-family: 'Inter', sans-serif;
    color: #e2e8f0 !important;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #0e1117 !important;
}

[data-testid="stHeader"] {
    background-color: #0e1117 !important;
}

/* Force dark on all text elements */
.stMarkdown, .stMarkdown p, .stMarkdown li,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
.stCaption, label, .stRadio label,
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"],
[data-testid="stMetricDelta"],
.stSelectbox label, .stSlider label,
.stCheckbox label, .stDataFrame {
    color: #e2e8f0 !important;
}

/* Force dark on tables */
.stDataFrame, .stTable, table, th, td {
    color: #e2e8f0 !important;
    background-color: #1a1a2e !important;
}
th {
    background-color: #16213e !important;
    color: #a0aec0 !important;
}

/* Streamlit native metric cards */
[data-testid="stMetricValue"] {
    color: #667eea !important;
}

/* Info/warning/success/error boxes */
.stAlert > div {
    color: #e2e8f0 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: transparent !important;
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background-color: rgba(102, 126, 234, 0.1) !important;
    color: #a0aec0 !important;
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background-color: rgba(102, 126, 234, 0.3) !important;
    color: #e2e8f0 !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background-color: transparent !important;
}

/* Selectbox / slider / inputs */
.stSelectbox > div > div,
.stSlider > div,
[data-baseweb="select"] > div {
    background-color: #1a1a2e !important;
    color: #e2e8f0 !important;
}
[data-baseweb="select"] span {
    color: #e2e8f0 !important;
}

/* Hide sidebar collapse button tooltip text */
[data-testid="collapsedControl"] {
    display: none;
}
button[kind="headerNoPadding"] span {
    font-size: 0 !important;
}

/* Dividers */
hr {
    border-color: rgba(102, 126, 234, 0.2) !important;
}

.main .block-container {
    padding-top: 1.5rem;
    max-width: 1200px;
}

/* Hero header */
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0;
    line-height: 1.2;
}
.hero-sub {
    font-size: 1.15rem;
    color: #a0aec0 !important;
    margin-top: 0.3rem;
    font-weight: 400;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(102, 126, 234, 0.25);
    border-radius: 16px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
    margin-bottom: 0.8rem;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(102, 126, 234, 0.2);
}
.metric-value {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label {
    font-size: 0.85rem;
    color: #a0aec0 !important;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-top: 0.3rem;
    font-weight: 600;
}

/* Green accent metric */
.metric-card-green {
    background: linear-gradient(135deg, #0d2818 0%, #1a3a2a 100%);
    border: 1px solid rgba(0, 204, 150, 0.3);
}
.metric-value-green {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00cc96, #00e5a0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* Red accent metric */
.metric-card-red {
    background: linear-gradient(135deg, #2d1215 0%, #3a1a1d 100%);
    border: 1px solid rgba(239, 85, 59, 0.3);
}
.metric-value-red {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ef553b, #ff7b6b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* Section headers */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    color: #e2e8f0 !important;
    margin: 1.5rem 0 0.8rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(102, 126, 234, 0.3);
}

/* Insight box */
.insight-box {
    background: linear-gradient(135deg, #1a1a2e 0%, #0f3460 100%);
    border-left: 4px solid #667eea;
    border-radius: 0 12px 12px 0;
    padding: 1.2rem 1.5rem;
    margin: 0.8rem 0;
    font-size: 1rem;
    line-height: 1.6;
    color: #e2e8f0 !important;
}

/* Finding card */
.finding-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
    transition: transform 0.2s;
}
.finding-card:hover {
    transform: translateY(-2px);
}
.finding-number {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.finding-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: #e2e8f0 !important;
    margin: 0.3rem 0;
}
.finding-detail {
    font-size: 0.95rem;
    color: #a0aec0 !important;
    line-height: 1.5;
}
.finding-lift {
    font-size: 1.5rem;
    font-weight: 800;
    color: #00cc96 !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%) !important;
}
section[data-testid="stSidebar"] > div {
    background: transparent !important;
}
section[data-testid="stSidebar"] .stRadio label {
    font-size: 1rem;
    font-weight: 500;
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] p {
    color: #a0aec0 !important;
}

/* Badge */
.badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.badge-green { background: rgba(0,204,150,0.2); color: #00cc96 !important; }
.badge-purple { background: rgba(102,126,234,0.2); color: #667eea !important; }
.badge-orange { background: rgba(255,161,90,0.2); color: #ffa15a !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Plotly theme
# ---------------------------------------------------------------------------
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#e2e8f0"),
)

GRADIENT_COLORS = ["#667eea", "#764ba2", "#f093fb", "#00cc96", "#ffa15a", "#ef553b"]
VIRIDIS = px.colors.sequential.Viridis


# ---------------------------------------------------------------------------
# Embedded model + feature columns (self-contained, no external files)
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "fw_total_events", "fw_unique_event_types", "fw_active_days",
    "fw_active_hours", "fw_session_count", "fw_cat_agent_interaction",
    "fw_cat_auth", "fw_cat_block_management", "fw_cat_credits",
    "fw_cat_deployment", "fw_cat_fullscreen", "fw_cat_onboarding",
    "fw_cat_other", "fw_cat_run", "fw_run_block_count",
    "fw_block_create_count", "fw_block_delete_count",
    "fw_agent_new_chat_count", "fw_agent_message_count",
    "fw_agent_start_from_prompt_count", "fw_agent_worker_created_count",
    "fw_fullscreen_open_count", "fw_fullscreen_close_count",
    "fw_submit_onboarding_form_count", "fw_skip_onboarding_form_count",
    "fw_sign_in_count", "fw_agent_tool_diversity",
    "fw_agent_tool_calls_total", "fw_span_hours", "fw_day1_events",
    "fw_onboarding_completed", "fw_onboarding_skipped",
    "fw_credit_events", "fw_credits_exceeded", "fw_events_per_day",
]

DATASET_STATS = {
    "total_events": 408919, "unique_users": 5407,
    "event_types": 141, "time_span_days": 98,
    "time_range": "Sep 1 – Dec 8, 2025",
}
SUCCESS_STATS = {
    "total_users": 5407, "successful_users": 98,
    "success_rate": 1.8, "not_successful": 5309,
}
FUNNEL_DATA = [
    ("Signed Up", 1925), ("Completed Onboarding", 1546),
    ("Created a Block", 243), ("Ran a Block", 356),
    ("Used Agent", 2749), ("Agent 5+ Times", 842),
    ("Returned After Wk 1", 225), ("Long-Term Success", 98),
]
MODEL_RESULTS = {
    "Logistic Regression": {"auc": 0.9482, "ap": 0.4500, "f1": 0.4400},
    "Random Forest": {"auc": 0.9207, "ap": 0.4221, "f1": 0.4294},
    "GradientBoosting": {"auc": 0.8905, "ap": 0.3498, "f1": 0.3797},
}
FEATURE_IMPORTANCE = [
    ("fw_cat_credits", 0.193), ("fw_credit_events", 0.103),
    ("fw_cat_agent_interaction", 0.087), ("fw_agent_tool_calls_total", 0.078),
    ("fw_cat_other", 0.065), ("fw_total_events", 0.056),
    ("fw_active_days", 0.051), ("fw_events_per_day", 0.044),
    ("fw_cat_auth", 0.040), ("fw_unique_event_types", 0.038),
    ("fw_sign_in_count", 0.032), ("fw_span_hours", 0.028),
    ("fw_day1_events", 0.027), ("fw_agent_tool_diversity", 0.024),
    ("fw_session_count", 0.021),
]
ACTION_LIFTS = [
    ("Active 3+ Days", 23.9, 1.0, 2213),
    ("Used Fullscreen", 16.0, 1.2, 1237),
    ("Ran Blocks", 13.3, 1.1, 1127),
    ("Used Agent Chat", 7.2, 0.8, 769),
    ("Used Agent Tools", 8.1, 1.0, 697),
    ("Created Blocks", 11.0, 1.4, 663),
    ("Hit Credit Limit", 8.1, 1.7, 376),
    ("Completed Onboarding", 2.3, 1.6, 39),
]
CLUSTER_DATA = [
    ("Drive-by Visitors", 4898, 1.0),
    ("Casual Users", 497, 10.0),
    ("Engaged Builders", 10, 70.0),
    ("Power Users (Agent-Heavy)", 2, 100.0),
]
TOP_EVENTS = [
    ("credits_used", 160062), ("agent_tool_call_create_block_tool", 25564),
    ("addon_credits_used", 21413), ("agent_tool_call_run_block_tool", 21080),
    ("agent_tool_call_get_block_tool", 19467), ("fullscreen_close", 10829),
    ("fullscreen_open", 10770), ("run_block", 10350),
    ("agent_worker_created", 10325), ("credits_below_4", 8668),
    ("credits_exceeded", 8347), ("sign_in", 8214),
    ("agent_tool_call_get_canvas_summary_tool", 8030), ("credits_below_3", 7931),
    ("agent_tool_call_get_variable_preview_tool", 7778),
    ("agent_tool_call_finish_ticket_tool", 7549),
    ("agent_tool_call_refactor_block_tool", 7249), ("agent_new_chat", 3396),
    ("credits_below_1", 3344), ("credits_below_2", 3277),
    ("link_clicked", 3212), ("skip_onboarding_form", 2800),
    ("agent_start_from_prompt", 2473), ("agent_message", 2466),
    ("block_resize", 2356), ("block_create", 1998),
    ("sign_up", 1930), ("block_delete", 1804),
    ("fullscreen_preview_output", 1667), ("submit_onboarding_form", 1546),
]
EVENT_CATEGORIES = [
    ("credits", 213042), ("agent_interaction", 115344),
    ("other", 27833), ("fullscreen", 23266),
    ("block_management", 17206), ("run", 10350),
    ("auth", 10199), ("onboarding", 4346), ("deployment", 1281),
]
LR_DATA = [
    ("fw_cat_auth", +3.008, 20.25), ("fw_sign_in_count", -2.082, 0.12),
    ("fw_cat_fullscreen", -0.934, 0.39), ("fw_cat_deployment", -0.837, 0.43),
    ("fw_fullscreen_open_count", +0.787, 2.20),
    ("fw_fullscreen_close_count", +0.734, 2.08),
    ("fw_cat_other", -0.705, 0.49), ("fw_events_per_day", +0.605, 1.83),
    ("fw_agent_start_from_prompt_count", -0.589, 0.56),
    ("fw_cat_agent_interaction", -0.459, 0.63),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def metric_card(value, label, style=""):
    css_class = {"green": "metric-card-green", "red": "metric-card-red"}.get(style, "metric-card")
    val_class = {"green": "metric-value-green", "red": "metric-value-red"}.get(style, "metric-value")
    return f"""<div class="{css_class} metric-card">
        <div class="{val_class} metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>"""



# ---------------------------------------------------------------------------
# Embedded LogisticRegression parameters (AUC=0.948, no pickle needed)
# ---------------------------------------------------------------------------
_LR_COEF = [
    -0.48271931, 0.48269641, 0.37184612, 0.38022157, -0.19017216,
    0.21651265, 2.36333759, -0.175032, 0.01399003, 0.0,
    0.15544256, -0.1206121, -0.56679367, 0.05576643, 0.05576643,
    -0.19276693, -0.11751819, 0.06619299, 0.0, -0.44950791,
    0.30292436, 0.19614541, 0.11141679, -0.1059852, -0.10999826,
    -1.59123991, 0.10466195, 0.21651265, 0.40873059, -0.37959929,
    -0.1059852, -0.11287843, 0.01399003, 0.01399003, 0.49922301,
]
_LR_INTERCEPT = -1.55222024
_LR_MEAN = [
    38.59704251, 4.60110906, 1.17855823, 1.43622921, 1.32439926,
    2.04343808, 0.99001848, 0.20018484, 0.5051756, 0.0,
    0.69907579, 0.80314233, 32.95600739, 0.4, 0.4,
    0.11922366, 0.08096118, 0.31330869, 0.0, 0.41238447,
    1.31774492, 0.33345656, 0.36561922, 0.2857671, 0.51737523,
    0.63327172, 0.62809612, 2.04343808, 8.25420871, 30.92698706,
    0.2857671, 0.22088725, 0.5051756, 0.5051756, 26.71796013,
]
_LR_SCALE = [
    207.90454121, 6.69600252, 0.59658807, 1.21226778, 1.07342967,
    7.73991255, 2.76556128, 1.89951837, 6.52341659, 1.0,
    9.89617166, 1.5212206, 194.02777567, 5.17948463, 5.17948463,
    1.12508786, 0.98364998, 1.13521532, 1.0, 1.01567841,
    6.79113803, 4.87982084, 5.21583692, 0.451779, 1.23270788,
    2.64639437, 0.76640764, 7.73991255, 27.53257452, 115.82768143,
    0.451779, 0.41484463, 6.52341659, 6.52341659, 93.09781535,
]


@st.cache_resource
def load_model():
    """Pure-numpy LR predictor — no sklearn or pickle needed at runtime."""
    coef = np.array(_LR_COEF)
    mean = np.array(_LR_MEAN)
    scale = np.array(_LR_SCALE)
    return coef, mean, scale, "embedded", f"LogisticRegression (AUC=0.948, {len(coef)} features)"


def predict_success(feat_dict, coef, mean, scale):
    x = np.array([feat_dict.get(c, 0.0) for c in FEATURE_COLS], dtype=float)
    x_scaled = (x - mean) / np.where(scale == 0, 1.0, scale)
    logit = float(x_scaled @ coef + _LR_INTERCEPT)
    return 1.0 / (1.0 + np.exp(-logit))


# ---------------------------------------------------------------------------
# 📊 OVERVIEW
# ---------------------------------------------------------------------------
def page_overview():
    st.markdown('<div class="hero-title">🎯 Predicting User Success on Zerve</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Which first-week behaviors predict long-term platform success?<br>'
                '<span style="color:#667eea;">Zerve Hackathon 2026</span> — Data: Sep 1 – Dec 8, 2025</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Dataset at a Glance</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card(f"{DATASET_STATS['total_events']:,}", "Total Events"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card(f"{DATASET_STATS['unique_users']:,}", "Unique Users"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card(str(DATASET_STATS['event_types']), "Event Types"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card(f"{DATASET_STATS['time_span_days']} days", "Time Span"), unsafe_allow_html=True)

    st.caption(f"📅 {DATASET_STATS['time_range']}")

    # Success definition
    st.markdown('<div class="section-header">How We Define Success</div>', unsafe_allow_html=True)

    st.markdown("""<div class="insight-box">
A user is <b>successful</b> if they meet <b>ALL THREE</b> criteria:<br>
✅ Active in <b>≥ 3 distinct calendar weeks</b><br>
✅ <b>≥ 5 productive actions</b> (block runs + agent tool calls)<br>
✅ <b>Returned</b> to the platform after their first week
</div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(metric_card(f"{SUCCESS_STATS['total_users']:,}", "Total Users"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card(str(SUCCESS_STATS['successful_users']), "Successful Users", "green"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card(f"{SUCCESS_STATS['success_rate']}%", "Success Rate", "red"), unsafe_allow_html=True)

    # Funnel
    st.markdown('<div class="section-header">User Journey Funnel</div>', unsafe_allow_html=True)

    steps, values = zip(*FUNNEL_DATA)
    fig = go.Figure(go.Funnel(
        y=list(steps), x=list(values),
        textinfo="value+percent initial",
        marker=dict(color=["#667eea", "#764ba2", "#9b59b6", "#8e44ad",
                           "#00cc96", "#00b386", "#ffa15a", "#ef553b"]),
        connector=dict(line=dict(color="rgba(102,126,234,0.4)", width=2)),
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=480, title_text="",
                      margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Donut
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure(go.Pie(
            labels=["Not Successful", "Successful"],
            values=[SUCCESS_STATS["not_successful"], SUCCESS_STATS["successful_users"]],
            hole=0.65, marker=dict(colors=["#2d3748", "#00cc96"]),
            textinfo="label+percent", textfont=dict(size=14),
        ))
        fig.update_layout(
            **PLOTLY_LAYOUT, height=350,
            annotations=[dict(text=f"<b>{SUCCESS_STATS['success_rate']}%</b>", x=0.5, y=0.5,
                              font_size=36, font_color="#00cc96", showarrow=False)],
            showlegend=False, margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("")
        st.markdown("")
        st.markdown("""<div class="insight-box">
<b>Only 1.8% of users achieve long-term success.</b><br><br>
This extreme class imbalance (98:5309) makes prediction challenging
but also means <b>small interventions can have outsized impact</b>.
Identifying at-risk users early enables targeted engagement
that could dramatically shift this ratio.
</div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 🔍 EDA
# ---------------------------------------------------------------------------
def page_eda():
    st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🔝 Top Events", "📂 Categories", "🚀 First-Week Lift"])

    with tab1:
        top_n = st.slider("Events to display", 10, 30, 15)
        events = TOP_EVENTS[:top_n]
        names, counts = zip(*events)

        fig = go.Figure(go.Bar(
            y=list(names)[::-1], x=list(counts)[::-1],
            orientation="h",
            text=[f"{c:,}" for c in list(counts)[::-1]],
            textposition="outside", textfont=dict(size=11),
            marker=dict(
                color=list(range(top_n))[::-1],
                colorscale=[[0, "#667eea"], [0.5, "#764ba2"], [1, "#f093fb"]],
            ),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=max(400, top_n * 32),
                          title=f"Top {top_n} Events by Frequency",
                          margin=dict(l=20, r=100, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        cat_names, cat_counts = zip(*EVENT_CATEGORIES)

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(
                x=list(cat_names), y=list(cat_counts),
                text=[f"{c:,}" for c in cat_counts],
                textposition="outside",
                marker=dict(
                    color=list(range(len(cat_names))),
                    colorscale=[[0, "#667eea"], [0.5, "#764ba2"], [1, "#f093fb"]],
                ),
            ))
            fig.update_layout(**PLOTLY_LAYOUT, height=420,
                              title="Event Counts by Category",
                              xaxis_tickangle=-40,
                              margin=dict(l=20, r=20, t=50, b=80))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = go.Figure(go.Pie(
                labels=list(cat_names), values=list(cat_counts),
                hole=0.4, textinfo="label+percent",
                marker=dict(colors=px.colors.sequential.Plasma_r),
            ))
            fig.update_layout(**PLOTLY_LAYOUT, height=420,
                              title="Category Distribution", showlegend=False,
                              margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("""<div class="insight-box">
<b>How much does each first-week action boost long-term success?</b>
We compare success rates of users who performed each action vs. those who didn't.
</div>""", unsafe_allow_html=True)

        actions, did_pct, didnt_pct, lifts = zip(*ACTION_LIFTS)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="✅ Did Action", y=list(actions)[::-1], x=list(did_pct)[::-1],
            orientation="h", marker_color="#00cc96",
            text=[f"{v}%" for v in list(did_pct)[::-1]], textposition="auto",
        ))
        fig.add_trace(go.Bar(
            name="❌ Didn't", y=list(actions)[::-1], x=list(didnt_pct)[::-1],
            orientation="h", marker_color="#ef553b",
            text=[f"{v}%" for v in list(didnt_pct)[::-1]], textposition="auto",
        ))
        fig.update_layout(**PLOTLY_LAYOUT, barmode="group", height=420,
                          title="Success Rate: Did vs Didn't (First Week)",
                          xaxis_title="Success Rate (%)",
                          margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure(go.Bar(
            y=list(actions)[::-1], x=list(lifts)[::-1],
            orientation="h",
            text=[f"+{v:,}%" for v in list(lifts)[::-1]],
            textposition="outside", textfont=dict(size=12, color="#00cc96"),
            marker=dict(
                color=list(lifts)[::-1],
                colorscale=[[0, "#667eea"], [0.5, "#00cc96"], [1, "#f093fb"]],
            ),
        ))
        fig2.update_layout(**PLOTLY_LAYOUT, height=380,
                           title="Success Rate Lift (%)",
                           xaxis_title="Lift %",
                           margin=dict(l=20, r=100, t=50, b=20))
        st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# 🏷️ SEGMENTS
# ---------------------------------------------------------------------------
def page_segments():
    st.markdown('<div class="section-header">Behavioral Segmentation</div>', unsafe_allow_html=True)
    st.markdown("""<div class="insight-box">
We applied <b>K-Means clustering (k=4)</b> on first-week behavioral features
to discover natural user archetypes. Each segment tells a different story.
</div>""", unsafe_allow_html=True)

    seg_df = pd.DataFrame(CLUSTER_DATA, columns=["Segment", "Users", "Success Rate %"])

    # Segment cards
    colors_map = {"Drive-by Visitors": "red", "Casual Users": "", "Engaged Builders": "green", "Power Users (Agent-Heavy)": "green"}
    cols = st.columns(4)
    for i, (_, row) in enumerate(seg_df.iterrows()):
        with cols[i]:
            st.markdown(metric_card(
                f"{row['Success Rate %']}%",
                row["Segment"].replace("(Agent-Heavy)", "").strip(),
                colors_map.get(row["Segment"], ""),
            ), unsafe_allow_html=True)
            st.caption(f"{row['Users']:,} users")

    c1, c2 = st.columns(2)
    with c1:
        seg_colors = ["#ef553b", "#ffa15a", "#00cc96", "#667eea"]
        fig = go.Figure(go.Bar(
            y=seg_df["Segment"], x=seg_df["Success Rate %"],
            orientation="h",
            text=[f"{v}%" for v in seg_df["Success Rate %"]],
            textposition="outside", textfont=dict(size=13, color="#e2e8f0"),
            marker=dict(color=seg_colors),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=320, title="Success Rate by Segment",
                          xaxis_title="Success Rate (%)",
                          margin=dict(l=20, r=60, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure(go.Pie(
            labels=seg_df["Segment"], values=seg_df["Users"],
            hole=0.5, marker=dict(colors=seg_colors),
            textinfo="label+percent", textfont=dict(size=11),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=320, title="User Distribution",
                          showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
| Segment | Behavior | Recommendation |
|---------|----------|----------------|
| **Power Users** | Heavy agent usage, broad feature adoption | Invite to beta, suggest deployments |
| **Engaged Builders** | Block creation & execution workflows | Surface advanced features |
| **Casual Users** | Moderate engagement, low conversion | Send guided tutorials |
| **Drive-by Visitors** | Minimal activity after sign-up | Re-engagement campaigns |
    """)


# ---------------------------------------------------------------------------
# 🤖 ML MODELS
# ---------------------------------------------------------------------------
def page_models():
    st.markdown('<div class="section-header">Predictive Modeling</div>', unsafe_allow_html=True)
    st.markdown("""<div class="insight-box">
We trained three models to predict long-term success from <b>first 7 days of behavior only</b>
using 35 engineered features. Logistic Regression with <code>class_weight="balanced"</code> achieved
the best AUC (<b>0.948</b>) and is the <b>deployed predictor</b> in this dashboard.<br><br>
<b>Training details:</b> StandardScaler normalization · Full dataset (5,407 users) ·
Balanced class weights to handle 98.2%/1.8% imbalance · C=0.5 regularization
</div>""", unsafe_allow_html=True)

    # Model cards
    c1, c2, c3 = st.columns(3)
    for col, (name, res) in zip([c1, c2, c3], MODEL_RESULTS.items()):
        best = name == "Logistic Regression"
        with col:
            style = "green" if best else ""
            st.markdown(metric_card(f"{res['auc']:.3f}", f"{name} AUC", style), unsafe_allow_html=True)
            if best:
                st.markdown('<center><span class="badge badge-green">BEST MODEL</span></center>', unsafe_allow_html=True)

    # Radar
    categories = ["AUC", "Avg Precision", "F1 Score"]
    fig = go.Figure()
    colors = ["#00cc96", "#667eea", "#ffa15a"]
    for i, (name, res) in enumerate(MODEL_RESULTS.items()):
        fig.add_trace(go.Scatterpolar(
            r=[res["auc"], res["ap"], res["f1"], res["auc"]],
            theta=categories + [categories[0]],
            fill="toself", name=name,
            line=dict(color=colors[i], width=2),
            fillcolor={"#00cc96": "rgba(0,204,150,0.15)", "#667eea": "rgba(102,126,234,0.15)", "#ffa15a": "rgba(255,161,90,0.15)"}[colors[i]],
        ))
    fig.update_layout(**PLOTLY_LAYOUT, height=420,
                      title="Model Comparison",
                      polar=dict(
                          radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
                          angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                          bgcolor="rgba(0,0,0,0)",
                      ), margin=dict(l=60, r=60, t=50, b=30))
    st.plotly_chart(fig, use_container_width=True)

    tab1, tab2 = st.tabs(["📊 Feature Importance (GradientBoosting)", "📈 LR Coefficients (Deployed Model)"])

    with tab1:
        top_n = st.slider("Features", 5, 15, 12, key="fi")
        fi = FEATURE_IMPORTANCE[:top_n]
        names, imps = zip(*fi)
        clean = [n.replace("fw_", "").replace("_", " ").title() for n in names]

        fig = go.Figure(go.Bar(
            y=list(clean)[::-1], x=list(imps)[::-1],
            orientation="h",
            text=[f"{v:.3f}" for v in list(imps)[::-1]],
            textposition="outside",
            marker=dict(
                color=list(imps)[::-1],
                colorscale=[[0, "#667eea"], [0.5, "#764ba2"], [1, "#f093fb"]],
            ),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=max(350, top_n * 34),
                          title="Feature Importance (GradientBoosting)",
                          xaxis_title="Importance (Gain)",
                          margin=dict(l=20, r=90, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        names_lr, coefs, odds = zip(*LR_DATA)
        clean_lr = [n.replace("fw_", "").replace("_", " ").title() for n in names_lr]

        fig = go.Figure(go.Bar(
            y=list(clean_lr)[::-1], x=list(coefs)[::-1],
            orientation="h",
            text=[f"{v:+.2f}" for v in list(coefs)[::-1]],
            textposition="outside",
            marker=dict(color=["#00cc96" if c > 0 else "#ef553b" for c in list(coefs)[::-1]]),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=420,
                          title="Logistic Regression Coefficients",
                          xaxis_title="Coefficient (standardized)",
                          shapes=[dict(type="line", x0=0, x1=0, y0=-0.5, y1=len(coefs) - 0.5,
                                       line=dict(color="rgba(255,255,255,0.3)", width=1, dash="dash"))],
                          margin=dict(l=20, r=90, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# 🔮 LIVE PREDICTOR
# ---------------------------------------------------------------------------
def page_predictor():
    st.markdown('<div class="section-header">Live Success Predictor</div>', unsafe_allow_html=True)
    st.markdown("""<div class="insight-box">
Simulate a user's first-week behavior and instantly see their predicted probability of long-term success.
Adjust the sliders to explore <b>what-if scenarios</b>.
</div>""", unsafe_allow_html=True)

    coef, mean, scale, model_source, _ = load_model()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("##### ⚡ Activity")
        total_events = st.slider("Total events (week 1)", 0, 500, 50)
        active_days = st.slider("Active days", 1, 7, 2)
        day1_events = st.slider("Day-1 events", 0, 200, 10)
        unique_types = st.slider("Unique event types", 1, 50, 5)
    with col2:
        st.markdown("##### 🤖 Agent Usage")
        agent_tool_calls = st.slider("Agent tool calls", 0, 200, 0)
        agent_chats = st.slider("Agent chats started", 0, 50, 0)
        agent_diversity = st.slider("Agent tool diversity", 0, 15, 0)
    with col3:
        st.markdown("##### 🏗️ Building")
        blocks_created = st.slider("Blocks created", 0, 30, 0)
        blocks_run = st.slider("Blocks run", 0, 50, 0)
        onboarding = st.selectbox("Onboarding", ["Completed", "Skipped", "Neither"])
        credits_exceeded = st.checkbox("Hit credit limit?")

    feat_dict = {c: 0.0 for c in FEATURE_COLS}
    feat_dict.update({
        "fw_total_events": total_events, "fw_active_days": active_days,
        "fw_day1_events": day1_events, "fw_unique_event_types": unique_types,
        "fw_agent_tool_calls_total": agent_tool_calls,
        "fw_agent_new_chat_count": agent_chats,
        "fw_agent_tool_diversity": agent_diversity,
        "fw_block_create_count": blocks_created,
        "fw_run_block_count": blocks_run,
        "fw_onboarding_completed": 1 if onboarding == "Completed" else 0,
        "fw_onboarding_skipped": 1 if onboarding == "Skipped" else 0,
        "fw_credits_exceeded": 1 if credits_exceeded else 0,
        "fw_events_per_day": total_events / max(active_days, 1),
    })

    proba = predict_success(feat_dict, coef, mean, scale)

    if proba >= 0.6:
        color, risk, seg = "#00cc96", "Low Risk", "Power User"
    elif proba >= 0.3:
        color, risk, seg = "#ffa15a", "Medium Risk", "Explorer"
    else:
        color, risk, seg = "#ef553b", "High Risk", "At-Risk"

    st.markdown("---")

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba * 100,
            number=dict(suffix="%", font=dict(size=56, color=color)),
            title=dict(text="Success Probability", font=dict(size=18, color="#a0aec0")),
            gauge=dict(
                axis=dict(range=[0, 100], ticksuffix="%", tickfont=dict(size=12)),
                bar=dict(color=color, thickness=0.85),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 30], color="rgba(239,85,59,0.15)"),
                    dict(range=[30, 60], color="rgba(255,161,90,0.15)"),
                    dict(range=[60, 100], color="rgba(0,204,150,0.15)"),
                ],
            ),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=280,
                          margin=dict(l=30, r=30, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("")
        st.markdown("")
        st.markdown(metric_card(f"{proba:.1%}", "Probability", "green" if proba >= 0.6 else "red" if proba < 0.3 else ""), unsafe_allow_html=True)
        st.markdown(metric_card(risk, "Risk Level", "green" if proba >= 0.6 else "red" if proba < 0.3 else ""), unsafe_allow_html=True)
        st.markdown(metric_card(seg, "Segment"), unsafe_allow_html=True)

    if proba < 0.3:
        st.error("⚠️ **High churn risk.** Recommend: re-engagement email, AI agent prompt, quick-start template.")
    elif proba < 0.6:
        st.warning("🔔 **Moderate engagement.** Recommend: block creation tutorial, agent capability highlights.")
    else:
        st.success("🎉 **On track for success!** Recommend: advanced features, beta invites, deployment guides.")

    st.caption("Prediction engine: Embedded LogisticRegression (AUC=0.948)")


# ---------------------------------------------------------------------------
# 💡 KEY FINDINGS
# ---------------------------------------------------------------------------
def page_findings():
    st.markdown('<div class="section-header">Key Findings</div>', unsafe_allow_html=True)

    findings = [
        ("01", "Consistency > Intensity", "+2,213%",
         "Users active 3+ days in week 1 have a 2,213% higher success rate. Returning tomorrow matters more than doing everything today."),
        ("02", "Agent Adoption is the #1 Differentiator", "+769%",
         "Agent chat usage lifts success by 769%. Agent tool calls by 697%. The AI agent is Zerve's core value driver."),
        ("03", "Block Create→Run is the Critical Funnel", "+1,127%",
         "Running blocks in week 1 lifts success by 1,127%. Many users create blocks but never execute — bridging this gap is critical."),
        ("04", "Onboarding Completion Matters", "+39%",
         "Users who complete onboarding succeed at 39% higher rates. It teaches workflows users wouldn't discover on their own."),
        ("05", "Credit Exhaustion = Upgrade Signal", "+376%",
         "Hitting credit limits correlates with 376% higher success. These aren't churn risks — they're power users with real demand."),
        ("06", "Feature Breadth Predicts Commitment", "High",
         "Users exploring more event types in week 1 show higher long-term retention. Progressive feature discovery drives commitment."),
    ]

    for num, title, lift, detail in findings:
        st.markdown(f"""<div class="finding-card">
            <div style="display:flex; align-items:flex-start; gap:1.2rem;">
                <div class="finding-number">{num}</div>
                <div style="flex:1;">
                    <div class="finding-title">{title}</div>
                    <div class="finding-detail">{detail}</div>
                </div>
                <div class="finding-lift">{lift}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    # Lift chart
    labels = ["Consistency\n(3+ days)", "Block\nExecution", "Agent\nChat", "Agent\nTools", "Credit\nExhaustion", "Onboarding"]
    lifts = [2213, 1127, 769, 697, 376, 39]

    fig = go.Figure(go.Bar(
        x=labels, y=lifts,
        text=[f"+{v:,}%" for v in lifts],
        textposition="outside", textfont=dict(size=13, color="#00cc96"),
        marker=dict(
            color=lifts,
            colorscale=[[0, "#667eea"], [0.3, "#764ba2"], [0.6, "#00cc96"], [1, "#f093fb"]],
        ),
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=420,
                      title="Success Rate Lift by Key First-Week Behavior",
                      yaxis_title="Lift (%)",
                      margin=dict(l=20, r=20, t=50, b=60))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Actionable Recommendations</div>', unsafe_allow_html=True)

    recs = [
        ("🎯", "Optimize First 72 Hours", "Guide new users to create and run their first block within 3 days"),
        ("🤖", "Surface Agent in Onboarding", "Show what the AI agent can do with a template prompt — agent users are 7x more likely to succeed"),
        ("📋", "Reduce Onboarding Skip Rate", "Make it shorter but harder to skip — completers succeed at higher rates"),
        ("🚨", "Build Early Warning System", "Deploy our Logistic Regression model (AUC=0.948) to flag at-risk users by Day 7"),
        ("💳", "Route Credit-Limit Users to Upgrade", "They're power users with proven demand, not churn risks"),
        ("🔍", "Encourage Feature Discovery", "Progressive disclosure and 'did you know?' prompts drive long-term commitment"),
    ]

    cols = st.columns(3)
    for i, (icon, title, detail) in enumerate(recs):
        with cols[i % 3]:
            st.markdown(f"""<div class="finding-card">
                <div style="font-size:1.8rem;">{icon}</div>
                <div class="finding-title">{title}</div>
                <div class="finding-detail">{detail}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Methodology</div>', unsafe_allow_html=True)
    st.markdown("""
| Step | Approach | Detail |
|------|----------|--------|
| **Success Definition** | Composite metric | Retention (3+ weeks) + productive actions (5+) + return visits |
| **Feature Engineering** | 35 behavioral features | Extracted from first 7 days of user activity only |
| **Segmentation** | K-Means (k=4) | PCA visualization of user archetypes |
| **Modeling** | 3 classifiers | Logistic Regression (**AUC=0.948**, deployed), Random Forest (0.921), GradientBoosting (0.891) |
| **Interpretability** | Multi-method | Feature importance, permutation importance, LR coefficients |
    """)


def main():
    coef, mean, scale, model_source, debug_info = load_model()

    st.sidebar.markdown('<div style="text-align:center; padding:1rem 0;">'
                        '<h2 style="color:#667eea; margin:0;">🎯 User Success</h2>'
                        '<p style="color:#a0aec0; font-size:0.85rem;">Zerve Hackathon 2026</p></div>',
                        unsafe_allow_html=True)
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        ["📊 Overview", "🔍 EDA", "🏷️ Segments", "🤖 Models", "🔮 Predictor", "💡 Findings"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""<div style="padding:0.5rem; border-radius:8px; border:1px solid #00cc9633; background:#00cc9611;">
        <b style="color:#00cc96;">● Model Status</b><br>
        <span style="color:#a0aec0; font-size:0.8rem;">Engine: Embedded LR (AUC=0.948)</span><br>
        <span style="color:#a0aec0; font-size:0.75rem;">35 features · Pure NumPy</span>
    </div>""", unsafe_allow_html=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown('<p style="color:#718096; font-size:0.7rem; text-align:center;">'
                        'Built by <b style="color:#667eea;">Sibaram Moharana</b></p>', unsafe_allow_html=True)

    if "Overview" in page:
        page_overview()
    elif "EDA" in page:
        page_eda()
    elif "Segments" in page:
        page_segments()
    elif "Models" in page:
        page_models()
    elif "Predictor" in page:
        page_predictor()
    elif "Findings" in page:
        page_findings()


def render_footer():
    st.markdown("---")
    st.markdown("""<div style="text-align:center; padding: 1.5rem 0 0.5rem 0;">
        <p style="color:#a0aec0; font-size:0.85rem; margin:0;">
            Built by <b style="color:#667eea;">Sibaram Moharana</b> for the Zerve Hackathon 2026
        </p>
        <p style="color:#718096; font-size:0.75rem; margin:0.3rem 0 0 0;">
            © 2026 Sibaram Moharana. All rights reserved. | Powered by Streamlit & Plotly | Deployed on Zerve
        </p>
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
    render_footer()
