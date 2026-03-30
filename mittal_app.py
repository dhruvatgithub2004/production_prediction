import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

warnings.filterwarnings("ignore")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mittal Group | Production Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Inter:wght@300;400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #0d1117; }
    .block-container { padding: 2rem 2.5rem; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1923 0%, #1a2535 100%);
        border-right: 1px solid #1e3a5f;
    }
    section[data-testid="stSidebar"] * { color: #c9d8e8 !important; }

    .mg-header {
        background: linear-gradient(135deg, #0f1923 0%, #1a2d42 60%, #0f2a3f 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 1.8rem 2.2rem;
        margin-bottom: 1.8rem;
        display: flex;
        align-items: center;
        gap: 1.2rem;
    }
    .mg-logo { font-size: 2.8rem; }
    .mg-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #e8f4f8;
        letter-spacing: 1px;
        line-height: 1.1;
    }
    .mg-subtitle { color: #5b8db8; font-size: 0.85rem; letter-spacing: 2px; text-transform: uppercase; }

    .section-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: #42a5f5;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        border-left: 3px solid #1565c0;
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem 0;
    }

    .predict-result {
        background: linear-gradient(135deg, #0d2137, #0f2a3f);
        border: 2px solid #1565c0;
        border-radius: 14px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .predict-number {
        font-family: 'Rajdhani', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        color: #42a5f5;
        line-height: 1;
    }
    .predict-label { color: #5b8db8; font-size: 0.85rem; letter-spacing: 2px; text-transform: uppercase; margin-top: 0.4rem; }

    .insight-card {
        background: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .insight-text { color: #c9d8e8; font-size: 0.9rem; }

    .stSelectbox label, .stSlider label, .stNumberInput label {
        color: #8ab4c9 !important;
        font-size: 0.82rem !important;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .stButton > button {
        background: linear-gradient(135deg, #1565c0, #1976d2);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.1rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        padding: 0.7rem 2rem;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover { background: linear-gradient(135deg, #1976d2, #42a5f5); transform: translateY(-1px); }

    div[data-testid="metric-container"] {
        background: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 0.8rem 1rem;
    }
    div[data-testid="metric-container"] label { color: #5b8db8 !important; }
    div[data-testid="metric-container"] div   { color: #e8f4f8 !important; }
</style>
""", unsafe_allow_html=True)


# ── Data Generation (dummy — for dashboard charts only) ───────────────────────
@st.cache_data
def generate_data():
    np.random.seed(42)
    start    = datetime(2024, 1, 1)
    shifts   = ["Morning", "Afternoon", "Night"]
    products = [
        "Cartridge Cases 9mm", "Cartridge Cases 5.56mm", "Cartridge Cases 7.62mm",
        "Brass Cups", "Coin Blanks", "Brass Strips", "EV Components",
    ]
    machines  = [f"M-{str(i).zfill(3)}" for i in range(1, 13)]
    operators = ["Rajesh Kumar", "Amit Singh", "Suresh Patel", "Vikram Sharma",
                 "Deepak Verma", "Manoj Tiwari", "Ravi Yadav", "Sanjay Gupta"]
    targets   = {
        "Cartridge Cases 9mm": 85000,  "Cartridge Cases 5.56mm": 72000,
        "Cartridge Cases 7.62mm": 60000, "Brass Cups": 180000,
        "Coin Blanks": 45000,           "Brass Strips": 3200,
        "EV Components": 1200,
    }
    rows = []
    for d in range(365):
        date = start + timedelta(days=d)
        for shift in shifts:
            for product in products:
                target   = targets[product]
                actual   = max(int(target * np.random.normal(0.93, 0.07)), 0)
                rej_rt   = max(np.random.normal(0.022, 0.008), 0.001)
                rejected = int(actual * rej_rt)
                downtime = max(int(np.random.exponential(8)), 0) if np.random.rand() < 0.15 else 0
                rows.append({
                    "Date":             date.strftime("%Y-%m-%d"),
                    "Day":              date.strftime("%A"),
                    "Month":            date.strftime("%B"),
                    "Quarter":          f"Q{(date.month - 1) // 3 + 1}",
                    "Shift":            shift,
                    "Product":          product,
                    "Machine ID":       np.random.choice(machines),
                    "Operator":         np.random.choice(operators),
                    "Target Units":     target,
                    "Actual_Units":     actual,
                    "Good_Units":       actual - rejected,
                    "Rejected_Units":   rejected,
                    "Rejection_Rate":   round(rej_rt * 100, 3),
                    "Downtime_Minutes": downtime,
                    "Efficiency":       round((actual / target) * 100, 2),
                })
    return pd.DataFrame(rows)


# ── Load Saved Pipeline ───────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    with open("production_prediction.pkl", "rb") as f:
        pipeline = pickle.load(f)
    return pipeline


# ── Compute Metrics ───────────────────────────────────────────────────────────
@st.cache_data
def compute_metrics(df):
    pipeline = load_pipeline()
    features = ["Day", "Month", "Quarter", "Shift", "Product", "Machine ID", "Target Units"]

    X = df[features]
    y = df["Actual_Units"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    y_pred = pipeline.predict(X_test)
    metrics = {
        "r2":     round(r2_score(y_test, y_pred), 4),
        "mae":    round(mean_absolute_error(y_test, y_pred), 1),
        "rmse":   round(np.sqrt(mean_squared_error(y_test, y_pred)), 1),
        "y_test": y_test.values,
        "y_pred": y_pred,
    }

    # Pull feature importances from the last step of the pipeline
    try:
        final_step  = pipeline.steps[-1][1]
        importances = pd.Series(
            final_step.feature_importances_, index=features
        ).sort_values(ascending=True)
    except Exception:
        importances = pd.Series(np.ones(len(features)) / len(features), index=features)

    return metrics, importances


# ── Matplotlib dark helper ────────────────────────────────────────────────────
def dark_fig(figsize=(10, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#5b8db8", labelsize=8)
    ax.xaxis.label.set_color("#5b8db8")
    ax.yaxis.label.set_color("#5b8db8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5f")
    ax.grid(True, color="#1e3a5f", linewidth=0.5, linestyle="--", alpha=0.6)
    return fig, ax


# ═══════════════════════════════════════════════════════════════════════════════
#  BOOTSTRAP
# ═══════════════════════════════════════════════════════════════════════════════
df                   = generate_data()
pipeline             = load_pipeline()
metrics, importances = compute_metrics(df)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="mg-header">
    <div class="mg-logo">🏭</div>
    <div>
        <div class="mg-title">MITTAL GROUP</div>
        <div class="mg-subtitle">Production Intelligence Platform &nbsp;·&nbsp; AI-Powered Analytics</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔧 Navigation")
    page = st.radio("", ["📊 Overview", "🤖 ML Predictor", "💡 Insights"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### 🔍 Filter Data")
    sel_product = st.selectbox("Product", ["All"] + sorted(df["Product"].unique().tolist()))
    sel_shift   = st.selectbox("Shift",   ["All"] + sorted(df["Shift"].unique().tolist()))
    sel_quarter = st.selectbox("Quarter", ["All"] + sorted(df["Quarter"].unique().tolist()))
    st.markdown("---")
    st.markdown("""
    <div style='color:#3d6b8c;font-size:0.75rem;line-height:1.8'>
        <b style='color:#5b8db8'>Model:</b> Saved Pipeline (.pkl)<br>
        <b style='color:#5b8db8'>Data:</b> 365 days · 3 shifts · 7 products<br>
        <b style='color:#5b8db8'>Records:</b> 7,665 rows
    </div>
    """, unsafe_allow_html=True)

# ── Apply Filters ─────────────────────────────────────────────────────────────
dff = df.copy()
if sel_product != "All": dff = dff[dff["Product"] == sel_product]
if sel_shift   != "All": dff = dff[dff["Shift"]   == sel_shift]
if sel_quarter != "All": dff = dff[dff["Quarter"] == sel_quarter]


# ══════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════
if page == "📊 Overview":

    total_actual   = dff["Actual_Units"].sum()
    total_target   = dff["Target Units"].sum()
    avg_eff        = dff["Efficiency"].mean()
    avg_rejection  = dff["Rejection_Rate"].mean()
    total_downtime = dff["Downtime_Minutes"].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Total Units Produced",  f"{total_actual:,.0f}",    f"{((total_actual/total_target)-1)*100:+.1f}% vs target")
    with c2: st.metric("Avg Shift Efficiency",  f"{avg_eff:.1f}%",         "↑ above 90% benchmark" if avg_eff > 90 else "↓ below benchmark")
    with c3: st.metric("Avg Rejection Rate",    f"{avg_rejection:.2f}%",   "Industry avg: 3.5%")
    with c4: st.metric("Total Downtime",        f"{total_downtime:,} min", f"{total_downtime/60:.0f} hours lost")

    st.markdown('<div class="section-title">Actual vs Target by Product</div>', unsafe_allow_html=True)
    prod_summary = dff.groupby("Product")[["Actual_Units","Target Units"]].mean().sort_values("Actual_Units")
    fig, ax = dark_fig((11, 4))
    x = range(len(prod_summary))
    ax.barh([i + 0.2 for i in x], prod_summary["Target Units"], 0.35, color="#1e3a5f", label="Target")
    ax.barh([i - 0.2 for i in x], prod_summary["Actual_Units"], 0.35, color="#1565c0", label="Actual")
    ax.set_yticks(list(x))
    ax.set_yticklabels(prod_summary.index, fontsize=8, color="#8ab4c9")
    ax.set_xlabel("Avg Units per Shift", color="#5b8db8", fontsize=8)
    ax.legend(facecolor="#111827", edgecolor="#1e3a5f", labelcolor="#8ab4c9", fontsize=8)
    ax.set_title("Average Production: Actual vs Target", color="#c9d8e8", fontsize=10, pad=10)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Efficiency by Shift</div>', unsafe_allow_html=True)
        shift_eff = dff.groupby("Shift")["Efficiency"].mean().sort_values(ascending=False)
        fig, ax   = dark_fig((5, 3))
        bars = ax.bar(shift_eff.index, shift_eff.values,
                      color=["#1565c0","#1976d2","#42a5f5"], edgecolor="#0d1117", linewidth=1.5)
        for bar, val in zip(bars, shift_eff.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{val:.1f}%", ha="center", color="#c9d8e8", fontsize=9, fontweight="bold")
        ax.set_ylabel("Efficiency %", color="#5b8db8", fontsize=8)
        ax.set_ylim(85, 100)
        ax.set_title("Shift-wise Efficiency", color="#c9d8e8", fontsize=10, pad=8)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown('<div class="section-title">Rejection Rate by Product</div>', unsafe_allow_html=True)
        rej = dff.groupby("Product")["Rejection_Rate"].mean().sort_values(ascending=False)
        fig, ax = dark_fig((5, 3))
        clrs = ["#ef5350" if v > 2.5 else "#1565c0" for v in rej.values]
        ax.barh(rej.index, rej.values, color=clrs, edgecolor="#0d1117", linewidth=1)
        ax.axvline(2.5, color="#ff9800", linestyle="--", linewidth=1, alpha=0.7, label="Alert threshold")
        ax.set_xlabel("Rejection Rate %", color="#5b8db8", fontsize=8)
        ax.set_title("Rejection Rate by Product", color="#c9d8e8", fontsize=10, pad=8)
        ax.legend(facecolor="#111827", edgecolor="#1e3a5f", labelcolor="#8ab4c9", fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 2 — ML PREDICTOR
# ══════════════════════════════════════════════════════════════════
elif page == "🤖 ML Predictor":

    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1: st.metric("R² Score", f"{metrics['r2']:.4f}",          "Higher = Better  (max 1.0)")
    with m2: st.metric("MAE",      f"{metrics['mae']:,.0f} units",  "Mean Absolute Error")
    with m3: st.metric("RMSE",     f"{metrics['rmse']:,.0f} units", "Root Mean Sq Error")

    st.markdown('<div class="section-title">🎯 Predict Shift Output</div>', unsafe_allow_html=True)
    st.markdown("Fill in the shift details below and click **Predict** to get the forecasted production output.")

    days_list   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    months_list = ["January","February","March","April","May","June",
                   "July","August","September","October","November","December"]

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            inp_day     = st.selectbox("Day of Week", days_list)
            inp_month   = st.selectbox("Month", months_list)
            inp_quarter = st.selectbox("Quarter", ["Q1","Q2","Q3","Q4"])

        with col2:
            inp_shift   = st.selectbox("Shift", ["Morning","Afternoon","Night"])
            inp_product = st.selectbox("Product", sorted(df["Product"].unique()))
            inp_machine = st.selectbox("Machine ID", sorted(df["Machine ID"].unique()))

        with col3:
            inp_target = st.number_input(
                "Target Units",
                min_value=500, max_value=300000,
                value=int(df[df["Product"] == "Cartridge Cases 9mm"]["Target Units"].iloc[0]),
                step=1000,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("⚡ PREDICT OUTPUT")

    if submitted:
        try:
            # Pass raw strings — pipeline handles all preprocessing internally
            X_input = pd.DataFrame([{
                "Day":          inp_day,
                "Month":        inp_month,
                "Quarter":      inp_quarter,
                "Shift":        inp_shift,
                "Product":      inp_product,
                "Machine ID":   inp_machine,
                "Target Units": inp_target,
            }])

            predicted  = int(pipeline.predict(X_input)[0])
            efficiency = round((predicted / inp_target) * 100, 1)
            gap        = predicted - inp_target
            status     = ("🟢 ON TARGET"   if efficiency >= 95 else
                          "🟡 NEAR TARGET" if efficiency >= 85 else
                          "🔴 BELOW TARGET")

            st.markdown(f"""
            <div class="predict-result">
                <div class="predict-number">{predicted:,}</div>
                <div class="predict-label">Predicted Units Produced</div>
                <br>
                <div style="display:flex;justify-content:center;gap:2.5rem;margin-top:0.5rem">
                    <div>
                        <span style="color:#5b8db8;font-size:0.75rem">EFFICIENCY</span><br>
                        <span style="color:#e8f4f8;font-family:'Rajdhani',sans-serif;font-size:1.5rem;font-weight:700">{efficiency}%</span>
                    </div>
                    <div>
                        <span style="color:#5b8db8;font-size:0.75rem">VS TARGET</span><br>
                        <span style="color:{'#4caf50' if gap >= 0 else '#ef5350'};font-family:'Rajdhani',sans-serif;font-size:1.5rem;font-weight:700">{gap:+,}</span>
                    </div>
                    <div>
                        <span style="color:#5b8db8;font-size:0.75rem">STATUS</span><br>
                        <span style="font-family:'Rajdhani',sans-serif;font-size:1.1rem;font-weight:700">{status}</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if efficiency < 85:
                st.warning(f"⚠️ This shift is predicted to underperform by **{abs(gap):,} units**. "
                           f"Consider checking machine {inp_machine} or adjusting operator allocation.")
            elif efficiency >= 95:
                st.success(f"✅ Strong performance expected from {inp_machine} on {inp_shift} shift. "
                           f"This shift is on track to meet or exceed targets.")

        except Exception as e:
            st.error(f"Prediction error: {e}")

    st.markdown('<div class="section-title">Actual vs Predicted (Test Set Sample)</div>', unsafe_allow_html=True)
    fig, ax    = dark_fig((10, 4))
    sample_idx = np.random.choice(len(metrics["y_test"]), size=min(400, len(metrics["y_test"])), replace=False)
    ax.scatter(metrics["y_test"][sample_idx], metrics["y_pred"][sample_idx],
               alpha=0.4, color="#1565c0", s=15, edgecolors="none")
    lims = [min(metrics["y_test"]), max(metrics["y_test"])]
    ax.plot(lims, lims, color="#42a5f5", linewidth=1.5, linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual Units",    color="#5b8db8", fontsize=9)
    ax.set_ylabel("Predicted Units", color="#5b8db8", fontsize=9)
    ax.set_title(f"Model Accuracy  |  R² = {metrics['r2']:.4f}  |  MAE = {metrics['mae']:,.0f} units",
                 color="#c9d8e8", fontsize=10, pad=10)
    ax.legend(facecolor="#111827", edgecolor="#1e3a5f", labelcolor="#8ab4c9", fontsize=8)
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 3 — INSIGHTS
# ══════════════════════════════════════════════════════════════════
elif page == "💡 Insights":

    st.markdown('<div class="section-title">Feature Importance — What Drives Production Output?</div>', unsafe_allow_html=True)
    fig, ax   = dark_fig((10, 4))
    colors_fi = ["#42a5f5" if v == importances.max() else "#1565c0" for v in importances.values]
    bars      = ax.barh(importances.index, importances.values, color=colors_fi, edgecolor="#0d1117", linewidth=1)
    for bar, val in zip(bars, importances.values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val*100:.1f}%", va="center", color="#8ab4c9", fontsize=8)
    ax.set_xlabel("Importance Score", color="#5b8db8", fontsize=9)
    ax.set_title("Feature Importance — ML Pipeline", color="#c9d8e8", fontsize=10, pad=10)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    top_feature   = importances.idxmax()
    best_machine  = dff.groupby("Machine ID")["Efficiency"].mean().idxmax()
    worst_machine = dff.groupby("Machine ID")["Efficiency"].mean().idxmin()
    best_shift    = dff.groupby("Shift")["Efficiency"].mean().idxmax()
    worst_product = dff.groupby("Product")["Rejection_Rate"].mean().idxmax()
    downtime_cost = (dff["Downtime_Minutes"].sum() / 60) * 2500

    st.markdown('<div class="section-title">Key Business Insights</div>', unsafe_allow_html=True)
    for icon, text in [
        ("🏆", f"<b>{best_machine}</b> is the highest performing machine. Prioritize it for high-value defence orders."),
        ("⚠️", f"<b>{worst_machine}</b> has the lowest efficiency. Schedule a preventive maintenance review immediately."),
        ("🌅", f"<b>{best_shift}</b> shift consistently outperforms others. Study its workflow and replicate best practices."),
        ("🔴", f"<b>{worst_product}</b> has the highest rejection rate. A targeted quality audit could save significant material costs."),
        ("💰", f"Estimated value lost to downtime: <b>₹{downtime_cost:,.0f}</b> (at ₹2,500/hr). Predictive maintenance could recover 30–40% of this."),
        ("📈", f"Top driver of output is <b>{top_feature}</b>. Stable targets and consistent machine allocation improve predictability by ~{metrics['r2']*100:.0f}%."),
    ]:
        st.markdown(f"""
        <div class="insight-card">
            <span style="font-size:1.3rem;margin-right:0.5rem">{icon}</span>
            <span class="insight-text">{text}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Machine Performance Overview</div>', unsafe_allow_html=True)
    mach_perf = dff.groupby("Machine ID").agg(
        Efficiency=("Efficiency",       "mean"),
        Rejection =("Rejection_Rate",   "mean"),
        Downtime  =("Downtime_Minutes", "sum"),
    ).sort_values("Efficiency", ascending=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.patch.set_facecolor("#111827")
    for ax, title, col, clr in zip(
        axes,
        ["Avg Efficiency %", "Avg Rejection Rate %", "Total Downtime (min)"],
        ["Efficiency", "Rejection", "Downtime"],
        ["#1565c0", "#ef5350", "#ff9800"],
    ):
        ax.set_facecolor("#111827")
        ax.barh(mach_perf.index, mach_perf[col], color=clr, alpha=0.85, edgecolor="#0d1117")
        ax.set_title(title, color="#c9d8e8", fontsize=9, pad=6)
        ax.tick_params(colors="#5b8db8", labelsize=7)
        for spine in ax.spines.values(): spine.set_edgecolor("#1e3a5f")
        ax.grid(True, color="#1e3a5f", linewidth=0.4, linestyle="--", alpha=0.5)
    plt.tight_layout(pad=1.5)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown('<div class="section-title">Recommended Actions for Mittal Group</div>', unsafe_allow_html=True)
    for num, text in [
        ("1", "Deploy this ML pipeline to predict shift output 24 hours in advance — enabling proactive workforce and material planning."),
        ("2", "Integrate real-time machine sensor data into this dashboard for live monitoring instead of manual shift reports."),
        ("3", "Use rejection rate trends to trigger automatic QC alerts when any product line exceeds the 2.5% threshold."),
        ("4", "Automate daily shift summaries via n8n — delivered to managers on WhatsApp/email every morning at 6AM."),
    ]:
        st.markdown(f"""
        <div class="insight-card" style="border-left:3px solid #1565c0;display:flex;gap:1rem;align-items:flex-start">
            <span style="color:#42a5f5;font-family:'Rajdhani',sans-serif;font-size:1.4rem;font-weight:700;min-width:1.5rem">{num}</span>
            <span class="insight-text">{text}</span>
        </div>
        """, unsafe_allow_html=True)
