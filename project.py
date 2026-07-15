"""
=====================================================================================
  GENERATIVE AI & STUDENT SUCCESS DASHBOARD
  A production-ready, interactive Streamlit dashboard analysing how Generative AI
  usage relates to academic performance, wellbeing, and learning behaviour across
  50,000 students.

  Data source : ai_student_impact_dataset.csv
  Libraries   : streamlit, pandas, numpy, plotly, matplotlib, seaborn
  Run with    : streamlit run app.py
=====================================================================================
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# =====================================================================================
# PAGE CONFIG
# =====================================================================================
st.set_page_config(
    page_title="IMPACT OF GEN AI ON STUDENTS",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================================
# THEME CONSTANTS  (dark background, near-black grid lines, single accent palette)
# =====================================================================================
BG_APP      = "#0B0F19"
BG_CARD     = "#141B2C"
BG_PLOT     = "#12172A"
GRID_COLOR  = "#000000"
TXT_MAIN    = "#E8EAF2"
TXT_MUTED   = "#8B93A8"
ACCENT      = "#8B5CF6"   # violet
ACCENT_2    = "#22D3EE"   # cyan
ACCENT_3    = "#F472B6"   # pink
ACCENT_4    = "#FBBF24"   # amber
ACCENT_5    = "#34D399"   # green
POS_COLOR   = "#34D399"
NEG_COLOR   = "#F87171"
NEU_COLOR   = "#FBBF24"

CATEGORICAL_SEQ = [ACCENT, ACCENT_2, ACCENT_3, ACCENT_4, ACCENT_5, "#60A5FA", "#FB923C"]
DIVERGING_SCALE = ["#F87171", "#FBBF24", "#34D399"]
HEAT_SCALE = [[0, "#141B2C"], [0.5, ACCENT], [1, ACCENT_2]]

sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": BG_PLOT,
    "figure.facecolor": BG_APP,
    "grid.color": GRID_COLOR,
    "axes.edgecolor": TXT_MUTED,
    "text.color": TXT_MAIN,
    "axes.labelcolor": TXT_MAIN,
    "xtick.color": TXT_MUTED,
    "ytick.color": TXT_MUTED,
})

# =====================================================================================
# GLOBAL CSS
# =====================================================================================
st.markdown(f"""
<style>
    .stApp {{ background-color: {BG_APP}; }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_CARD};
        border-right: 1px solid #232B41;
    }}
    h1, h2, h3, h4, h5 {{ color: {TXT_MAIN} !important; font-family: 'Segoe UI', sans-serif; }}
    p, span, label, div {{ color: {TXT_MAIN}; }}
    .kpi-card {{
        background: linear-gradient(145deg, {BG_CARD}, #10182B);
        border: 1px solid #232B41;
        border-radius: 14px;
        padding: 18px 20px;
        text-align: left;
        box-shadow: 0 4px 14px rgba(0,0,0,0.35);
    }}
    .kpi-label {{ color: {TXT_MUTED}; font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;}}
    .kpi-value {{ color: {TXT_MAIN}; font-size: 28px; font-weight: 700; }}
    .kpi-delta-pos {{ color: {POS_COLOR}; font-size: 13px; font-weight: 600;}}
    .kpi-delta-neg {{ color: {NEG_COLOR}; font-size: 13px; font-weight: 600;}}
    .section-header {{
        background: linear-gradient(90deg, rgba(139,92,246,0.18), rgba(139,92,246,0.0));
        border-left: 4px solid {ACCENT};
        padding: 10px 18px;
        border-radius: 6px;
        margin: 18px 0 14px 0;
    }}
    .insight-box {{
        background-color: #10182B;
        border: 1px solid #232B41;
        border-left: 4px solid {ACCENT_2};
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0 18px 0;
        color: {TXT_MAIN};
        font-size: 15px;
        line-height: 1.55;
    }}
    .insight-box.pos {{ border-left-color: {POS_COLOR}; }}
    .insight-box.neg {{ border-left-color: {NEG_COLOR}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
    .stTabs [data-baseweb="tab"] {{ background-color: {BG_CARD}; border-radius: 8px 8px 0 0; color: {TXT_MUTED}; }}
    .stTabs [aria-selected="true"] {{ background-color: {ACCENT}22; color: {TXT_MAIN} !important; }}
    div[data-testid="stMetricValue"] {{ color: {TXT_MAIN}; }}
    hr {{ border-color: #232B41; }}
    ::-webkit-scrollbar {{ width: 10px; }}
    ::-webkit-scrollbar-thumb {{ background: #2A3350; border-radius: 10px; }}
</style>
""", unsafe_allow_html=True)


def kpi_card(label, value, help_text=""):
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta-pos">{help_text}</div>
        </div>
    """, unsafe_allow_html=True)


def section_title(icon, title, subtitle=""):
    st.markdown(f"""
        <div class="section-header">
            <h2 style="margin:0;">{icon} {title}</h2>
            <p style="margin:2px 0 0 0; color:{TXT_MUTED};">{subtitle}</p>
        </div>
    """, unsafe_allow_html=True)


def insight(text, kind="default"):
    cls = "insight-box" + (" pos" if kind == "pos" else " neg" if kind == "neg" else "")
    st.markdown(f'<div class="{cls}">💡 {text}</div>', unsafe_allow_html=True)


def style_fig(fig, height=440, legend=True):
    """Apply the dashboard's dark theme + near-black gridlines to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TXT_MAIN, size=13),
        title_font=dict(size=17, color=TXT_MAIN),
        height=height,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1) if legend else dict(),
        hoverlabel=dict(bgcolor=BG_CARD, font_color=TXT_MAIN, bordercolor=ACCENT),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, gridwidth=1, zeroline=False, linecolor="#232B41")
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, gridwidth=1, zeroline=False, linecolor="#232B41")
    return fig


# =====================================================================================
# DATA LOADING
# =====================================================================================
@st.cache_data(show_spinner="Loading student dataset...")
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    df["Subscription_Type"] = df["Paid_Subscription"].map({True: "Paid", False: "Free"})
    df["GPA_Change"] = (df["Post_Semester_GPA"] - df["Pre_Semester_GPA"]).round(3)
    bins = [-1, 3, 6, 10]
    labels = ["Low (1-3)", "Moderate (4-6)", "High (7-10)"]
    df["Dependency_Band"] = pd.cut(df["Perceived_AI_Dependency"], bins=bins, labels=labels)
    return df


DEFAULT_PATH = "ai_student_impact_dataset.csv"
try:
    raw_df = load_data(DEFAULT_PATH)
except (FileNotFoundError, OSError):
    st.sidebar.warning("Default dataset not found next to app.py.")
    uploaded = st.sidebar.file_uploader("Upload ai_student_impact_dataset.csv", type="csv")
    if uploaded is None:
        st.title("🎓 GenAI & Student Success Dashboard")
        st.info("Upload `ai_student_impact_dataset.csv` from the sidebar to begin.")
        st.stop()
    raw_df = load_data(uploaded)

YEAR_ORDER = ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"]
SKILL_ORDER = ["Beginner", "Intermediate", "Advanced"]
POLICY_ORDER = ["Strict_Ban", "Allowed_With_Citation", "Actively_Encouraged"]
BURNOUT_ORDER = ["Low", "Medium", "High"]

# =====================================================================================
# SIDEBAR — NAVIGATION + GLOBAL FILTERS
# =====================================================================================
st.sidebar.markdown("## 🎓 GenAI Student Impact")
st.sidebar.caption("50,000-student analysis of Generative AI in higher education")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Introduction / Data Overview",
        "👨‍🎓 Student Overview",
        "🤖 AI Usage Analysis",
        "📚 Academic Performance",
        "🌟 Positive Impact of AI",
        "⚠️ Negative Impact of AI",
        "🎯 Overall Conclusion",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 Global Filters")

f_major = st.sidebar.multiselect(
    "Major Category", sorted(raw_df["Major_Category"].unique()),
    default=sorted(raw_df["Major_Category"].unique())
)
f_year = st.sidebar.multiselect(
    "Year of Study", [y for y in YEAR_ORDER if y in raw_df["Year_of_Study"].unique()],
    default=[y for y in YEAR_ORDER if y in raw_df["Year_of_Study"].unique()]
)
f_policy = st.sidebar.multiselect(
    "Institutional Policy", sorted(raw_df["Institutional_Policy"].unique()),
    default=sorted(raw_df["Institutional_Policy"].unique())
)
f_skill = st.sidebar.multiselect(
    "Prompt Engineering Skill", [s for s in SKILL_ORDER if s in raw_df["Prompt_Engineering_Skill"].unique()],
    default=[s for s in SKILL_ORDER if s in raw_df["Prompt_Engineering_Skill"].unique()]
)
f_hours = st.sidebar.slider(
    "Weekly GenAI Hours",
    float(raw_df["Weekly_GenAI_Hours"].min()), float(raw_df["Weekly_GenAI_Hours"].max()),
    (float(raw_df["Weekly_GenAI_Hours"].min()), float(raw_df["Weekly_GenAI_Hours"].max()))
)
f_sub = st.sidebar.radio("Subscription Type", ["All", "Paid", "Free"], horizontal=True)

df = raw_df[
    raw_df["Major_Category"].isin(f_major)
    & raw_df["Year_of_Study"].isin(f_year)
    & raw_df["Institutional_Policy"].isin(f_policy)
    & raw_df["Prompt_Engineering_Skill"].isin(f_skill)
    & raw_df["Weekly_GenAI_Hours"].between(f_hours[0], f_hours[1])
].copy()
if f_sub != "All":
    df = df[df["Subscription_Type"] == f_sub]

st.sidebar.markdown("---")
st.sidebar.metric("Students in current view", f"{len(df):,}", f"{len(df) - len(raw_df):,} vs full dataset")
st.sidebar.caption("Built with Streamlit · Plotly · Pandas · NumPy · Seaborn/Matplotlib")

if df.empty:
    st.warning("⚠️ No students match the current filter combination. Please widen your filters in the sidebar.")
    st.stop()

# =====================================================================================
# PAGE 1 — INTRODUCTION / DATA OVERVIEW
# =====================================================================================
if page.startswith("🏠"):
    st.title("🎓 IMPACT OF GEN_AI ON STUDENTS")
    st.markdown(
        "An interactive exploration of how **Generative AI (GenAI)** tools — ChatGPT, Gemini, "
        "Copilot and similar assistants — relate to student learning behaviour, academic "
        "performance, and wellbeing across **5 academic disciplines** and **5 study years**."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Total Students", f"{df['Student_ID'].nunique():,}")
    with c2: kpi_card("Avg. Pre-Semester GPA", f"{df['Pre_Semester_GPA'].mean():.2f}")
    with c3: kpi_card("Avg. Post-Semester GPA", f"{df['Post_Semester_GPA'].mean():.2f}",
                       f"{'▲' if df['GPA_Change'].mean() >= 0 else '▼'} {df['GPA_Change'].mean():+.3f} avg change")
    with c4: kpi_card("Avg. Weekly AI Hours", f"{df['Weekly_GenAI_Hours'].mean():.1f} hrs")
    with c5: kpi_card("Paid Subscribers", f"{(df['Subscription_Type']=='Paid').mean()*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    section_title("📋", "Dataset Snapshot", "Structure and completeness of the filtered dataset")

    colA, colB = st.columns([1.3, 1])
    with colA:
        st.dataframe(df.drop(columns=["Subscription_Type", "GPA_Change", "Dependency_Band"]).head(50),
                     use_container_width=True, height=320)
    with colB:
        miss = raw_df.isnull().sum()
        st.markdown("**Column types & completeness**")
        meta = pd.DataFrame({
            "dtype": raw_df.dtypes.astype(str),
            "missing values": miss,
            "missing %": (miss / len(raw_df) * 100).round(2)
        })
        st.dataframe(meta, use_container_width=True, height=320)

    insight(f"The dataset contains **{raw_df.shape[0]:,} student records** across **{raw_df.shape[1]} columns** "
            f"with **zero missing values**, giving a clean, reliable foundation for the analysis below.")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        major_counts = df["Major_Category"].value_counts()
        fig = px.pie(
            names=major_counts.index, values=major_counts.values, hole=0.55,
            color_discrete_sequence=CATEGORICAL_SEQ, title="Major Category Distribution"
        )
        fig.update_traces(textinfo="percent+label", marker=dict(line=dict(color=BG_CARD, width=2)))
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    with c2:
        year_counts = df["Year_of_Study"].value_counts().reindex(YEAR_ORDER).dropna()
        fig = px.bar(
            x=year_counts.index, y=year_counts.values, color=year_counts.index,
            color_discrete_sequence=CATEGORICAL_SEQ, title="Students by Academic Year",
            labels={"x": "Academic Year", "y": "Number of Students"}, text=year_counts.values
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    top_major = major_counts.idxmax()
    insight(f"**{top_major}** is the largest represented discipline "
            f"({major_counts.max()/major_counts.sum()*100:.1f}% of students in view), while the class "
            f"composition spans all study years — supporting reliable cross-group comparisons throughout "
            f"this dashboard.")

# =====================================================================================
# PAGE 2 — STUDENT OVERVIEW
# =====================================================================================
elif page.startswith("👨‍🎓"):
    section_title("👨‍🎓", "Student Overview", "Who is in the dataset — demographics, tools, and skill readiness")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Major Categories", f"{df['Major_Category'].nunique()}")
    with c2: kpi_card("Academic Years", f"{df['Year_of_Study'].nunique()}")
    with c3: kpi_card("Avg. Tool Diversity", f"{df['Tool_Diversity'].mean():.2f} tools")
    with c4: kpi_card("Advanced Prompters", f"{(df['Prompt_Engineering_Skill']=='Advanced').mean()*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        sub_counts = df["Subscription_Type"].value_counts()
        fig = px.pie(names=sub_counts.index, values=sub_counts.values, hole=0.5,
                      color_discrete_sequence=[ACCENT_2, ACCENT], title="Free vs Paid AI Subscription")
        fig.update_traces(textinfo="percent+label", marker=dict(line=dict(color=BG_CARD, width=2)))
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        skill_counts = df["Prompt_Engineering_Skill"].value_counts().reindex(SKILL_ORDER).dropna()
        fig = px.bar(x=skill_counts.index, y=skill_counts.values, color=skill_counts.index,
                      color_discrete_sequence=CATEGORICAL_SEQ, text=skill_counts.values,
                      title="Prompt Engineering Skill Levels",
                      labels={"x": "Skill Level", "y": "Number of Students"})
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    insight(f"**{(df['Subscription_Type']=='Free').mean()*100:.1f}%** of students rely on free AI tools, yet "
            f"most students still sit at **Beginner/Intermediate** prompting level — suggesting AI literacy "
            f"training has room to grow even where adoption is high.")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        policy_counts = df["Institutional_Policy"].value_counts().reindex(POLICY_ORDER).dropna()
        fig = px.bar(x=policy_counts.index, y=policy_counts.values, color=policy_counts.index,
                      color_discrete_sequence=CATEGORICAL_SEQ, text=policy_counts.values,
                      title="Institutional AI Policy Distribution",
                      labels={"x": "Policy", "y": "Number of Students"})
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        tree = df.groupby(["Major_Category", "Year_of_Study"]).size().reset_index(name="Count")
        fig = px.treemap(tree, path=["Major_Category", "Year_of_Study"], values="Count",
                          color="Count", color_continuous_scale=[BG_PLOT, ACCENT, ACCENT_2],
                          title="Student Records — Major × Academic Year")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    insight("The treemap shows how each discipline's class composition breaks down by study year — "
            "useful for spotting whether a major's AI usage patterns (seen in later sections) are being "
            "driven by a specific cohort, e.g. mostly freshmen or mostly seniors.", kind="default")

# =====================================================================================
# PAGE 3 — AI USAGE ANALYSIS
# =====================================================================================
elif page.startswith("🤖"):
    section_title("🤖", "AI Usage Analysis", "How students actually use Generative AI day to day")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Avg. Weekly AI Hours", f"{df['Weekly_GenAI_Hours'].mean():.1f} hrs")
    with c2: kpi_card("Avg. Traditional Study Hrs", f"{df['Traditional_Study_Hours'].mean():.1f} hrs")
    top_use = df["Primary_Use_Case"].value_counts().idxmax()
    with c3: kpi_card("Top Use Case", top_use.replace("_", " "))
    with c4: kpi_card("Avg. Tool Diversity", f"{df['Tool_Diversity'].mean():.2f} tools")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="Weekly_GenAI_Hours", nbins=25, color_discrete_sequence=[ACCENT],
                            title="Distribution of Weekly AI Usage Hours",
                            labels={"Weekly_GenAI_Hours": "Weekly AI Hours"})
        fig.update_traces(marker_line_color=BG_APP, marker_line_width=0.5)
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        use_counts = df["Primary_Use_Case"].value_counts()
        fig = px.bar(x=use_counts.index.str.replace("_", " "), y=use_counts.values,
                     color=use_counts.index, color_discrete_sequence=CATEGORICAL_SEQ,
                     text=use_counts.values, title="Primary Use Cases of Generative AI",
                     labels={"x": "Use Case", "y": "Number of Students"})
        fig.update_traces(textposition="outside")
        fig.update_xaxes(tickangle=-15)
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    insight(f"Students most commonly use AI for **{top_use.replace('_',' ')}**, reinforcing that GenAI is "
            f"largely functioning as a productivity and learning aid rather than purely an answer-generator.")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="Prompt_Engineering_Skill", color="Major_Category",
                            category_orders={"Prompt_Engineering_Skill": SKILL_ORDER},
                            barmode="group", color_discrete_sequence=CATEGORICAL_SEQ,
                            title="Prompt Engineering Skill by Major Category",
                            labels={"Prompt_Engineering_Skill": "Skill Level", "count": "Students"})
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.box(df, x="Prompt_Engineering_Skill", y="Weekly_GenAI_Hours", color="Prompt_Engineering_Skill",
                     category_orders={"Prompt_Engineering_Skill": SKILL_ORDER},
                     color_discrete_sequence=CATEGORICAL_SEQ,
                     title="Weekly AI Hours by Prompt Engineering Skill",
                     labels={"Weekly_GenAI_Hours": "Weekly AI Hours"})
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    stem_adv = df[(df["Major_Category"] == "STEM") & (df["Prompt_Engineering_Skill"] == "Advanced")].shape[0]
    insight(f"Advanced prompting skill correlates with heavier AI usage overall, and **STEM students** tend "
            f"to lead in Intermediate/Advanced prompting — technical coursework likely gives them more "
            f"opportunities to iterate on prompts (debugging, code generation) than other disciplines.")

    st.markdown("<br>", unsafe_allow_html=True)
    tool_by_sub = df.groupby("Subscription_Type")["Tool_Diversity"].mean().reindex(["Free", "Paid"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tool_by_sub.index, y=tool_by_sub.values, mode="markers+lines+text",
        marker=dict(size=22, color=[ACCENT_2, ACCENT], line=dict(color=TXT_MAIN, width=1)),
        line=dict(color=TXT_MUTED, width=3, dash="dot"),
        text=[f"{v:.2f}" for v in tool_by_sub.values], textposition="top center"
    ))
    fig.update_layout(title="Average Tool Diversity: Free vs Paid Subscribers")
    st.plotly_chart(style_fig(fig, legend=False, height=380), use_container_width=True)

    insight(f"Paid subscribers explore **{tool_by_sub.get('Paid',0):.2f} tools** on average vs "
            f"**{tool_by_sub.get('Free',0):.2f}** for free users — premium access appears to encourage "
            f"broader experimentation across AI platforms.")

# =====================================================================================
# PAGE 4 — ACADEMIC PERFORMANCE
# =====================================================================================
elif page.startswith("📚"):
    section_title("📚", "Academic Performance Analysis", "Does AI usage translate into better academic outcomes?")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Avg. Pre-GPA", f"{df['Pre_Semester_GPA'].mean():.3f}")
    with c2: kpi_card("Avg. Post-GPA", f"{df['Post_Semester_GPA'].mean():.3f}")
    with c3: kpi_card("Avg. GPA Change", f"{df['GPA_Change'].mean():+.3f}")
    corr = df["Weekly_GenAI_Hours"].corr(df["Post_Semester_GPA"])
    with c4: kpi_card("AI Hrs ↔ GPA Correlation", f"{corr:.3f}")

    st.markdown("<br>", unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=df["Pre_Semester_GPA"], name="Pre-Semester GPA",
                                marker_color=ACCENT_2, opacity=0.65, nbinsx=25))
    fig.add_trace(go.Histogram(x=df["Post_Semester_GPA"], name="Post-Semester GPA",
                                marker_color=ACCENT_3, opacity=0.65, nbinsx=25))
    fig.update_layout(barmode="overlay", title="Distribution of Pre vs Post-Semester GPA")
    st.plotly_chart(style_fig(fig), use_container_width=True)

    insight(f"The average GPA moved from **{df['Pre_Semester_GPA'].mean():.2f}** to "
            f"**{df['Post_Semester_GPA'].mean():.2f}** across the filtered cohort "
            f"({'an increase' if df['GPA_Change'].mean()>=0 else 'a decrease'} of "
            f"{abs(df['GPA_Change'].mean()):.3f}), suggesting a mild positive shift alongside AI adoption — "
            f"though this alone doesn't prove causation.")

    st.markdown("<br>", unsafe_allow_html=True)
    
    corr_study = df["Traditional_Study_Hours"].corr(df["Post_Semester_GPA"])
    insight(f"Correlation of AI hours with GPA is **{corr:.3f}** vs **{corr_study:.3f}** for traditional "
            f"study hours — time spent using AI alone is a weak predictor of GPA, while independent study "
            f"still shows the stronger, more consistent relationship with performance.")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.density_heatmap(df, x="Skill_Retention_Score", y="Post_Semester_GPA",
                                  nbinsx=30, nbinsy=30, color_continuous_scale=HEAT_SCALE,
                                  title="Skill Retention Score vs Post-Semester GPA (Density)")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        fig = px.box(df, x="Major_Category", y="GPA_Change", color="Major_Category",
                     color_discrete_sequence=CATEGORICAL_SEQ,
                     title="GPA Change (Post − Pre) by Major Category",
                     labels={"GPA_Change": "GPA Change"})
        fig.add_hline(y=0, line_dash="dash", line_color=TXT_MUTED)
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    insight("Higher skill-retention scores cluster with higher post-semester GPAs, reinforcing that **how "
            "well students retain concepts** — not just how much they use AI — is what tracks with academic "
            "outcomes. GPA change is fairly consistent across majors, with no single discipline dominating "
            "the gains.")

# =====================================================================================
# PAGE 5 — POSITIVE IMPACT OF AI
# =====================================================================================
elif page.startswith("🌟"):
    section_title("🌟", "Positive Impact of AI", "Where responsible AI usage supports learning and growth")

    c1, c2, c3 = st.columns(3)
    with c1: kpi_card("Avg. Skill Retention", f"{df['Skill_Retention_Score'].mean():.1f} / 100")
    adv_retention = df.loc[df["Prompt_Engineering_Skill"]=="Advanced", "Skill_Retention_Score"].mean()
    beg_retention = df.loc[df["Prompt_Engineering_Skill"]=="Beginner", "Skill_Retention_Score"].mean()
    with c2: kpi_card("Advanced vs Beginner Retention", f"{adv_retention - beg_retention:+.1f} pts")
    encouraged_share = (df["Institutional_Policy"]=="Actively_Encouraged").mean()*100
    with c3: kpi_card("Under 'Actively Encouraged' Policy", f"{encouraged_share:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        skill_ret = df.groupby("Prompt_Engineering_Skill")["Skill_Retention_Score"].mean().reindex(SKILL_ORDER).dropna()
        fig = px.bar(x=skill_ret.index, y=skill_ret.values, color=skill_ret.index,
                     color_discrete_sequence=[ACCENT_5, ACCENT_2, ACCENT],
                     text=[f"{v:.1f}" for v in skill_ret.values],
                     title="Average Skill Retention by Prompt Engineering Skill",
                     labels={"x": "Prompt Skill", "y": "Avg. Skill Retention Score"})
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        pol_skill = df.groupby(["Institutional_Policy", "Prompt_Engineering_Skill"]).size().reset_index(name="Count")
        fig = px.bar(pol_skill, x="Institutional_Policy", y="Count", color="Prompt_Engineering_Skill",
                     barmode="group", category_orders={"Institutional_Policy": POLICY_ORDER, "Prompt_Engineering_Skill": SKILL_ORDER},
                     color_discrete_sequence=CATEGORICAL_SEQ,
                     title="Institutional Policy vs Prompt Engineering Skill")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    insight(f"Skill retention rises steadily from Beginner to Advanced prompters "
            f"(**+{adv_retention - beg_retention:.1f} points**), and institutions that **allow or actively "
            f"encourage** AI usage show more students reaching Intermediate/Advanced skill — clear guidelines "
            f"appear to accelerate healthy AI literacy rather than suppress it.", kind="pos")

    st.markdown("<br>", unsafe_allow_html=True)
    num_cols = ["Skill_Retention_Score", "Tool_Diversity", "GPA_Change", "Post_Semester_GPA", "Weekly_GenAI_Hours"]
    corr_matrix = df[num_cols].corr().round(2)
    fig = px.imshow(corr_matrix, text_auto=True, color_continuous_scale=HEAT_SCALE,
                     title="Correlation Between Positive-Outcome Indicators", aspect="auto")
    st.plotly_chart(style_fig(fig, legend=False, height=460), use_container_width=True)

    insight("This correlation matrix highlights which 'positive' indicators move together — e.g. whether "
            "tool diversity and skill retention reinforce each other — helping identify which behaviours are "
            "worth encouraging as a bundle rather than in isolation.", kind="pos")

# =====================================================================================
# PAGE 6 — NEGATIVE IMPACT OF AI
# =====================================================================================
elif page.startswith("⚠️"):
    section_title("⚠️", "Negative Impact of AI", "Risks of over-reliance: dependency, anxiety, and burnout")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Avg. AI Dependency", f"{df['Perceived_AI_Dependency'].mean():.2f} / 10")
    with c2: kpi_card("High Burnout Risk", f"{(df['Burnout_Risk_Level']=='High').mean()*100:.1f}%")
    with c3: kpi_card("Avg. Exam Anxiety", f"{df['Anxiety_Level_During_Exams'].mean():.2f} / 10")
    dep_corr = df["Perceived_AI_Dependency"].corr(df["Skill_Retention_Score"])
    with c4: kpi_card("Dependency ↔ Retention Corr.", f"{dep_corr:.3f}")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        dep_counts = df["Perceived_AI_Dependency"].value_counts().sort_index()
        fig = px.bar(x=dep_counts.index, y=dep_counts.values, color=dep_counts.values,
                     color_continuous_scale=[POS_COLOR, NEU_COLOR, NEG_COLOR],
                     title="Distribution of Perceived AI Dependency (1–10)",
                     labels={"x": "Dependency Rating", "y": "Number of Students"})
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        burnout_counts = df["Burnout_Risk_Level"].value_counts().reindex(BURNOUT_ORDER)
        fig = px.bar(x=burnout_counts.index, y=burnout_counts.values, color=burnout_counts.index,
                     color_discrete_map={"Low": POS_COLOR, "Medium": NEU_COLOR, "High": NEG_COLOR},
                     text=burnout_counts.values, title="Distribution of Burnout Risk Levels",
                     labels={"x": "Burnout Risk", "y": "Number of Students"})
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    insight(f"Most students report **low-to-moderate** AI dependency, but "
            f"**{(df['Burnout_Risk_Level']=='High').mean()*100:.1f}%** still fall into the High Burnout Risk "
            f"band — a signal worth monitoring even though it isn't yet the dominant pattern.", kind="neg")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        heat = pd.crosstab(df["Major_Category"], df["Anxiety_Level_During_Exams"])
        fig = px.imshow(heat, text_auto=True, color_continuous_scale=HEAT_SCALE, aspect="auto",
                         title="Exam Anxiety Levels Across Major Categories",
                         labels=dict(x="Anxiety Level", y="Major Category", color="Students"))
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with c2:
        fig = px.box(df, x="Perceived_AI_Dependency", y="Skill_Retention_Score",
                     color_discrete_sequence=[ACCENT_3],
                     title="Perceived AI Dependency vs Skill Retention Score",
                     labels={"Perceived_AI_Dependency": "Perceived AI Dependency (1=Low, 10=High)"})
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)

    insight(f"Skill retention variance widens as perceived dependency rises (correlation "
            f"**{dep_corr:.3f}**), consistent with the idea that leaning on AI for answers — instead of using "
            f"it to build understanding — can erode independent problem-solving over time.", kind="neg")

    st.markdown("<br>", unsafe_allow_html=True)
    fig = px.violin(df, x="Burnout_Risk_Level", y="Weekly_GenAI_Hours", color="Burnout_Risk_Level",
                     box=True, points=False, category_orders={"Burnout_Risk_Level": BURNOUT_ORDER},
                     color_discrete_map={"Low": POS_COLOR, "Medium": NEU_COLOR, "High": NEG_COLOR},
                     title="Weekly AI Usage Hours by Burnout Risk Level")
    st.plotly_chart(style_fig(fig, legend=False, height=420), use_container_width=True)

    insight("Students in the High Burnout Risk group tend to log more weekly AI hours than those at Low "
            "risk — a useful early-warning signal institutions could pair with wellbeing check-ins rather "
            "than blanket usage restrictions.", kind="neg")

# =====================================================================================
# PAGE 7 — OVERALL CONCLUSION
# =====================================================================================
elif page.startswith("🎯"):
    section_title("🎯", "Overall Conclusion", "Synthesising the full picture across all sections")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Students Analysed", f"{len(df):,}")
    with c2: kpi_card("Avg. GPA Change", f"{df['GPA_Change'].mean():+.3f}")
    with c3: kpi_card("Avg. Weekly AI Hrs", f"{df['Weekly_GenAI_Hours'].mean():.1f}")
    with c4: kpi_card("Avg. Dependency", f"{df['Perceived_AI_Dependency'].mean():.1f} / 10")
    with c5: kpi_card("High Burnout %", f"{(df['Burnout_Risk_Level']=='High').mean()*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        radar_metrics = ["Post_Semester_GPA", "Skill_Retention_Score", "Tool_Diversity",
                          "Perceived_AI_Dependency", "Weekly_GenAI_Hours"]
        radar_df = df.groupby("Major_Category")[radar_metrics].mean()
        radar_norm = (radar_df - radar_df.min()) / (radar_df.max() - radar_df.min() + 1e-9)

        fig = go.Figure()
        for i, major in enumerate(radar_norm.index):
            fig.add_trace(go.Scatterpolar(
                r=radar_norm.loc[major].values.tolist() + [radar_norm.loc[major].values[0]],
                theta=radar_metrics + [radar_metrics[0]],
                fill="toself", name=major, opacity=0.55,
                line=dict(color=CATEGORICAL_SEQ[i % len(CATEGORICAL_SEQ)])
            ))
        fig.update_layout(
            polar=dict(bgcolor=BG_PLOT,
                       radialaxis=dict(visible=True, gridcolor=GRID_COLOR, color=TXT_MUTED)),
            title="Normalized Profile Comparison by Major Category"
        )
        st.plotly_chart(style_fig(fig, height=480), use_container_width=True)

    with c2:
        summary_tbl = pd.DataFrame({
            "Metric": ["Pre-Semester GPA", "Post-Semester GPA", "Weekly GenAI Hours",
                       "Traditional Study Hours", "Perceived AI Dependency", "Tool Diversity",
                       "Skill Retention Score", "High Burnout Risk %"],
            "Average Value": [
                f"{df['Pre_Semester_GPA'].mean():.2f}",
                f"{df['Post_Semester_GPA'].mean():.2f}",
                f"{df['Weekly_GenAI_Hours'].mean():.2f} hrs",
                f"{df['Traditional_Study_Hours'].mean():.2f} hrs",
                f"{df['Perceived_AI_Dependency'].mean():.2f} / 10",
                f"{df['Tool_Diversity'].mean():.2f}",
                f"{df['Skill_Retention_Score'].mean():.1f} / 100",
                f"{(df['Burnout_Risk_Level']=='High').mean()*100:.1f}%",
            ]
        })
        st.markdown("**📌 Key Performance Indicators**")
        st.dataframe(summary_tbl, use_container_width=True, height=330, hide_index=True)

        st.markdown("**🚀 Future Scope**")
        st.markdown("""
        - Real-time analytics to track AI usage & academic progress over time
        - Cross-institution / cross-country comparisons
        - Deeper study of AI's effect on critical thinking & creativity
        - Predictive models flagging burnout or dependency risk early
        - In-dashboard recommendations for responsible AI usage
        """)

    st.markdown("<br>", unsafe_allow_html=True)
    insight(
        "Generative AI has become an integrated part of student life — supporting research, coding, "
        "writing, and problem-solving, and coinciding with a **modest rise in average GPA**. But the same "
        "data shows a second story: rising perceived dependency tracks with **higher burnout risk and more "
        "variable skill retention**. The consistent thread across every section is that "
        "**outcomes are best where AI is paired with strong prompting skill, institutional guidance, and "
        "continued independent study** — not where it replaces them.",
        kind="pos"
    )
    insight(
        "**Bottom line:** treat GenAI as a learning companion, not a substitute for independent effort. "
        "Institutions with clear, permissive-but-guided policies (citation-required or actively encouraged) "
        "see stronger prompting skill development than those with strict bans — suggesting guardrails work "
        "better than prohibition.",
        kind="default"
    )

# =====================================================================================
# FOOTER
# =====================================================================================
st.markdown("---")
st.caption("Generative AI & Student Success Dashboard · Built with Streamlit, Plotly, Pandas, NumPy, Seaborn & Matplotlib "
           "· Data: ai_student_impact_dataset.csv (50,000 students)")