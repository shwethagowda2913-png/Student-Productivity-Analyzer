"""
Student Productivity Analyzer
app.py – Streamlit frontend
Run with: streamlit run app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import joblib

# ── Ensure local modules are importable
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from predictor import predict
from preprocessing import STRESS_MAP, IMPACT_MAP

# ─────────────────────────────────────────────
#  Page config & global CSS
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Student Productivity Analyzer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  REPLACE YOUR OLD CSS WITH THIS NEW CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: #020617;
    color: white;
}

/* MAIN APP */
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a, #111827);
    color: white;
}

/* REMOVE WHITE BLOCKS */
.block-container {
    padding-top: 2rem;
    background: transparent;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #0f172a);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* SLIDER */
.stSlider > div > div > div > div {
    background: #22c55e !important;
}

/* SELECT BOX */
.stSelectbox div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    color: white !important;
}

.stSelectbox svg {
    fill: white !important;
}

/* BUTTON */
.stButton > button {
    background: linear-gradient(135deg, #22c55e, #16a34a);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 0.7rem 1rem;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(34,197,94,0.3);
}

/* CARDS */
.card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    border-radius: 24px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.25);
}

/* SCORE CIRCLE */
.score-badge {
    display:flex;
    align-items:center;
    justify-content:center;
    width:120px;
    height:120px;
    border-radius:50%;
    font-size:2.5rem;
    font-weight:800;
    margin:auto;
    color:white;
}

.score-low {
    background: linear-gradient(135deg, #ef4444, #b91c1c);
}

.score-medium {
    background: linear-gradient(135deg, #f59e0b, #d97706);
}

.score-high {
    background: linear-gradient(135deg, #22c55e, #16a34a);
}

/* LEVEL PILL */
.level-pill {
    display:inline-block;
    padding:8px 22px;
    border-radius:999px;
    font-size:1rem;
    font-weight:700;
    margin-top:12px;
}

.pill-low {
    background: rgba(239,68,68,0.15);
    border:1px solid #ef4444;
    color:#ef4444;
}

.pill-medium {
    background: rgba(245,158,11,0.15);
    border:1px solid #f59e0b;
    color:#f59e0b;
}

.pill-high {
    background: rgba(34,197,94,0.15);
    border:1px solid #22c55e;
    color:#22c55e;
}

/* METRIC BOXES */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 18px;
    backdrop-filter: blur(10px);
}

/* RECOMMENDATIONS */
.rec-item {
    background: rgba(34,197,94,0.08);
    border-left: 4px solid #22c55e;
    padding: 14px 18px;
    border-radius: 12px;
    margin-bottom: 12px;
    color: #d1fae5;
}

/* SECTION HEADING */
.section-heading {
    font-size:1.2rem;
    font-weight:700;
    color:white;
    margin-top:20px;
    margin-bottom:18px;
}

/* TABS */
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    color: white;
    padding: 10px 18px;
}

.stTabs [aria-selected="true"] {
    background: #22c55e !important;
    color: white !important;
}

/* REMOVE EXTRA WHITE HEADER BARS */
header {
    background: transparent !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stToolbar"] {
    right: 2rem;
}

/* CHART AREA */
.css-1kyxreq, .element-container {
    background: transparent !important;
}

/* HORIZONTAL LINE */
hr {
    border-color: rgba(255,255,255,0.08);
}

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

LEVEL_COLORS = {"Low": "#e53935", "Medium": "#fb8c00", "High": "#43a047"}
LEVEL_EMOJI  = {"Low": "🔴", "Medium": "🟡", "High": "🟢"}

def score_class(score: float) -> str:
    if score < 40:  return "score-low"
    if score < 70:  return "score-medium"
    return "score-high"

def pill_class(level: str) -> str:
    return f"pill-{level.lower()}"


# ─────────────────────────────────────────────
#  Gauge chart (matplotlib)
# ─────────────────────────────────────────────

def draw_gauge(score: float, level: str):
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={"aspect": "equal"})
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-0.05, 1.4)
    ax.axis("off")

    # Background arc
    theta_bg = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta_bg), np.sin(theta_bg), lw=18,
            color="#e0e0e0", solid_capstyle="round")

    # Coloured segments
    segments = [(0, 40, "#e53935"), (40, 70, "#fb8c00"), (70, 100, "#43a047")]
    for lo, hi, col in segments:
        t0 = np.pi * (1 - lo / 100)
        t1 = np.pi * (1 - hi / 100)
        th = np.linspace(t0, t1, 50)
        ax.plot(np.cos(th), np.sin(th), lw=18, color=col, solid_capstyle="round")

    # Needle
    angle = np.pi * (1 - score / 100)
    ax.annotate("", xy=(0.72 * np.cos(angle), 0.72 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#ffffff",
                                lw=2.5, mutation_scale=18))
    ax.add_patch(plt.Circle((0, 0), 0.06, color="#ffffff", zorder=5))

    # Score text
    ax.text(0, 0.65, f"{score:.0f}", ha="center", va="center",
            fontsize=26, fontweight="bold",
            color=LEVEL_COLORS.get(level, "#46FA05"))
    ax.text(0, -0.3, "Productivity Score", ha="center", va="center",
            fontsize=20, color="#0BFB07EC")

    fig.patch.set_alpha(0)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  Probability bar chart
# ─────────────────────────────────────────────

def draw_proba_bar(classes, probas):
    fig, ax = plt.subplots(figsize=(5, 2.5))
    colors = [LEVEL_COLORS[c] for c in classes]
    bars   = ax.barh(classes, [p * 100 for p in probas],
                     color=colors, height=0.5, edgecolor="none")
    for bar, p in zip(bars, probas):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%", va="center", ha="left",
                fontsize=10, fontweight="600")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Probability (%)", fontsize=9)
    ax.set_title("Classification Confidence", fontsize=10, fontweight="600")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  Load dataset for visualisations
# ─────────────────────────────────────────────

@st.cache_data
def load_viz_data():
    paths = [
        os.path.join(BASE_DIR, "data",
                     "Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv"),
        "/mnt/user-data/uploads/Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv",
    ]
    from preprocessing import load_raw, engineer_features, prepare_datasets
    for p in paths:
        if os.path.exists(p):
            df = engineer_features(load_raw(p))
            _, _, _, _, _, df_clean = prepare_datasets(df)
            return df_clean
    return None


# ─────────────────────────────────────────────
#  Sidebar: Input form
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎓 Student Profile")
    st.markdown("---")

    age = st.slider("🎂 Age", 16, 35, 20)

    st.markdown("### 📊 Daily Habits")
    work_study_hours       = st.slider("📚 Study / Work Hours",       0.0, 14.0, 5.0, 0.5)
    sleep_hours            = st.slider("😴 Sleep Hours",               3.0, 12.0, 7.0, 0.5)
    daily_screen_time_hours= st.slider("📱 Total Screen Time (hrs)",   0.0, 16.0, 5.0, 0.5)
    social_media_hours     = st.slider("📲 Social Media (hrs)",        0.0, 10.0, 2.0, 0.5)
    gaming_hours           = st.slider("🎮 Gaming (hrs)",              0.0,  8.0, 1.0, 0.5)

    st.markdown("### 🔔 Device Usage")
    notifications_per_day  = st.slider("Notifications / Day",     0, 300, 80, 5)
    app_opens_per_day      = st.slider("App Opens / Day",          0, 200, 50, 5)

    st.markdown("### 💼 Lifestyle")
    stress_level          = st.selectbox("😰 Stress Level",
                                         ["Low", "Medium", "High"], index=1)
    academic_work_impact  = st.selectbox("🎯 Screen time hurts academics?",
                                         ["No", "Yes"], index=0)

    st.markdown("---")
    predict_btn = st.button("🔍 Analyze My Productivity", use_container_width=True)


# ─────────────────────────────────────────────
#  Main panel
# ─────────────────────────────────────────────

# Main panel

st.markdown("""
<div style="
    background: linear-gradient(135deg, #020617, #0f172a, #111827);
    padding: 35px 20px;
    border-radius: 20px;
    text-align: center;
">
    <h1 style="
        font-size: 4rem;
        font-weight: 800;
        color: white;
    ">
        🎓 Student Productivity Analyzer
    </h1>
<p style="
    color: #94a3b8;
    font-size: 1.3rem;
    margin-top: 0;
">
    AI-powered insights into your lifestyle habits &amp; academic productivity
</p>
        AI-powered insights into your lifestyle habits &amp; academic productivity
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

st.markdown("---")

if not predict_btn:
    # ── Landing state
    col1, col2, col3, col4 = st.columns(4)
    for col, icon, title, desc in zip(
        [col1, col2, col3, col4],
        ["🤖", "📊", "💡", "📈"],
        ["AI Prediction", "Dual Models", "Smart Advice", "Visual Reports"],
        [
            "Random Forest classifier + regressor",
            "Classification & regression targets",
            "Personalised recommendations",
            "6 interactive charts",
        ],
    ):
        with col:
            st.markdown(f"""
            <div class="card" style="text-align:center">
                <div style="font-size:2.2rem">{icon}</div>
                <div style="font-weight:600; margin-top:8px">{title}</div>
                <div style="font-size:0.85rem; color:#78909c; margin-top:6px">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="card" style="text-align:center; color:#78909c;">
        <p style="font-size:1rem;">👈 Fill in your details in the sidebar and click
        <strong>Analyze My Productivity</strong> to get your personalised report.</p>
    </div>""", unsafe_allow_html=True)

else:
    # ── Prediction
    feature_dict = {
        "work_study_hours":          work_study_hours,
        "sleep_hours":               sleep_hours,
        "daily_screen_time_hours":   daily_screen_time_hours,
        "social_media_hours":        social_media_hours,
        "gaming_hours":              gaming_hours,
        "stress_num":                STRESS_MAP[stress_level],
        "impact_num":                IMPACT_MAP[academic_work_impact],
        "notifications_per_day":     notifications_per_day,
        "app_opens_per_day":         app_opens_per_day,
        "age":                       age,
    }

    with st.spinner("Analyzing your profile …"):
        result = predict(feature_dict)

    level   = result["level"]
    score   = result["score"]
    recs    = result["recommendations"]
    classes = result["level_classes"]
    probas  = result["level_proba"]

    # ── Row 1: Score, Gauge, Probabilities
    col_score, col_gauge, col_proba = st.columns([1, 2, 2])

    with col_score:
        st.markdown(f"""
        <div class="card" style="text-align:center; padding-top:30px;">
            <div class="{score_class(score)} score-badge">{score:.0f}</div>
            <div style="margin-top:14px;">
                <span class="level-pill {pill_class(level)}">{LEVEL_EMOJI[level]} {level}</span>
            </div>
            <div style=color:#46FA05;; font-size:0.85rem; margin-top:12px;">
                Productivity Level
            </div>
        </div>""", unsafe_allow_html=True)

    with col_gauge:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.pyplot(draw_gauge(score, level))
        st.markdown('</div>', unsafe_allow_html=True)

    with col_proba:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.pyplot(draw_proba_bar(classes, probas))
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Row 2: Input summary metrics
    st.markdown('<p class="section-heading">📋 Your Input Summary</p>',
                unsafe_allow_html=True)

    metric_data = [
        ("📚 Study Hrs", f"{work_study_hours}h"),
        ("😴 Sleep Hrs",  f"{sleep_hours}h"),
        ("📱 Screen Hrs", f"{daily_screen_time_hours}h"),
        ("📲 Social Med", f"{social_media_hours}h"),
        ("🎮 Gaming",     f"{gaming_hours}h"),
        ("😰 Stress",     stress_level),
        ("🔔 Notifs",     str(notifications_per_day)),
        ("📲 App Opens",  str(app_opens_per_day)),
    ]
    cols = st.columns(len(metric_data))
    for col, (lbl, val) in zip(cols, metric_data):
        with col:
            st.metric(lbl, val)

    # ── Row 3: Recommendations
    st.markdown('<p class="section-heading">💡 Personalised Recommendations</p>',
                unsafe_allow_html=True)
    for rec in recs:
        st.markdown(f'<div class="rec-item">{rec}</div>', unsafe_allow_html=True)

    # ── Row 4: Visualisations
    st.markdown("---")
    st.markdown('<p class="section-heading">📈 Dataset Insights</p>',
                unsafe_allow_html=True)

    df_clean = load_viz_data()
    if df_clean is not None:
        LEVEL_ORDER = ["Low", "Medium", "High"]

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Heatmap",
            "📚 Study Hours",
            "📱 Screen Time",
            "😴 Sleep",
            "📲 Social Media",
        ])

        with tab1:
            num_cols = [
                "work_study_hours", "sleep_hours", "daily_screen_time_hours",
                "social_media_hours", "gaming_hours", "stress_num", "impact_num",
                "notifications_per_day", "app_opens_per_day", "productivity_score",
            ]
            corr = df_clean[num_cols].corr()
            fig, ax = plt.subplots(figsize=(7, 5))
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                        cmap="coolwarm", linewidths=0.5, ax=ax, vmin=-1, vmax=1)
            ax.set_title("Feature Correlation Heatmap", fontsize=13)
            st.pyplot(fig)

        with tab2:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df_clean, x="productivity_level",
                        y="work_study_hours", order=LEVEL_ORDER,
                        palette="Set2", ax=ax)
            ax.set_title("Study Hours vs Productivity Level")
            ax.set_xlabel("Productivity Level"); ax.set_ylabel("Study Hours / Day")
            # Overlay user point
            ax.axhline(y=work_study_hours, color="#e53935",
                       linestyle="--", lw=1.8, label=f"You: {work_study_hours}h")
            ax.legend()
            st.pyplot(fig)

        with tab3:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df_clean, x="productivity_level",
                        y="daily_screen_time_hours", order=LEVEL_ORDER,
                        palette="Set1", ax=ax)
            ax.set_title("Screen Time Impact on Productivity")
            ax.set_xlabel("Productivity Level"); ax.set_ylabel("Screen Time (hrs)")
            ax.axhline(y=daily_screen_time_hours, color="#1565c0",
                       linestyle="--", lw=1.8,
                       label=f"You: {daily_screen_time_hours}h")
            ax.legend()
            st.pyplot(fig)

        with tab4:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.violinplot(data=df_clean, x="productivity_level",
                           y="sleep_hours", order=LEVEL_ORDER,
                           palette="Set3", ax=ax)
            ax.set_title("Sleep Hours vs Productivity Level")
            ax.set_xlabel("Productivity Level"); ax.set_ylabel("Sleep Hours")
            ax.axhline(y=sleep_hours, color="#6a1b9a",
                       linestyle="--", lw=1.8, label=f"You: {sleep_hours}h")
            ax.legend()
            st.pyplot(fig)

        with tab5:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=df_clean, x="productivity_level",
                        y="social_media_hours", order=LEVEL_ORDER,
                        palette="pastel", ax=ax, estimator=np.mean,
                        errorbar="sd")
            ax.set_title("Avg Social Media Usage by Productivity Level")
            ax.set_xlabel("Productivity Level")
            ax.set_ylabel("Mean Social Media Hours")
            ax.axhline(y=social_media_hours, color="#c62828",
                       linestyle="--", lw=1.8,
                       label=f"You: {social_media_hours}h")
            ax.legend()
            st.pyplot(fig)

    else:
        st.info("Dataset not found for visualisations. Run `train_models.py` first.")

    # ── Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#b0bec5; font-size:0.8rem; padding-top:8px;'>
        🎓 Student Productivity Analyzer · Built with Scikit-learn &amp; Streamlit
        · Random Forest (90% Accuracy | R²=0.94)
    </div>""", unsafe_allow_html=True)
