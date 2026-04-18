import streamlit as st
import pandas as pd
import numpy as np
import json, os, datetime, io

from core_env import DataCleanEnv
from env.validators import compute_quality_score, get_column_report
from tasks import TASK_REGISTRY

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG  — must be first Streamlit call
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="DataCleanOps · OpenEnv",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="collapsed",   # sidebar hidden — single nav only
)

# ══════════════════════════════════════════════════════════════
# CSS DESIGN SYSTEM
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;700&family=DM+Mono:wght@400;500&display=swap');

:root {
  --bg:          #04040a;
  --surf:        #09090f;
  --surf2:       #10101a;
  --surf3:       #181826;
  --bdr:         rgba(108,71,255,0.14);
  --bdr2:        rgba(108,71,255,0.32);
  --acc:         #6c47ff;
  --acc2:        #a78bfa;
  --glow:        rgba(108,71,255,0.35);
  --cyan:        #06b6d4;
  --green:       #10b981;
  --amber:       #f59e0b;
  --red:         #ef4444;
  --tx:          #eeeaff;
  --tx2:         #9b91c4;
  --tx3:         #4e4870;
  --fD:          'Bebas Neue',sans-serif;
  --fB:          'DM Sans',sans-serif;
  --fM:          'DM Mono',monospace;
  --r:           10px;
  --rL:          18px;
}

html,body,[class*="css"],.stApp { font-family:var(--fB) !important; background:var(--bg) !important; color:var(--tx) !important; }
.stApp { background:var(--bg) !important; }
#MainMenu,footer,header { visibility:hidden; }
.block-container { padding:0 2.5rem 5rem !important; max-width:100% !important; }
[data-testid="stSidebar"] { display:none !important; }

/* noise */
body::after { content:''; position:fixed; inset:0; background:url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='4'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.025'/%3E%3C/svg%3E"); pointer-events:none; z-index:9998; }

/* ── TOP NAV ── */
.tnav {
  position:sticky; top:0; z-index:200;
  background:rgba(4,4,10,0.88); backdrop-filter:blur(24px);
  border-bottom:1px solid var(--bdr);
  display:flex; align-items:center; justify-content:space-between;
  padding:0.85rem 2.5rem; margin:0 -2.5rem 3rem;
}
.tnav-brand { display:flex; align-items:center; gap:0.8rem; }
.tnav-icon {
  width:38px; height:38px; border-radius:10px;
  background:linear-gradient(135deg,var(--acc),var(--acc2));
  box-shadow:0 0 22px var(--glow);
  display:flex; align-items:center; justify-content:center; font-size:1.15rem;
}
.tnav-name { font-family:var(--fD); font-size:1.55rem; letter-spacing:3px; color:var(--tx); }
.tnav-sub  { font-family:var(--fM); font-size:0.6rem; letter-spacing:2px; text-transform:uppercase; color:var(--tx3); }
.tnav-links { display:flex; gap:0.2rem; }
.tnav-link {
  font-family:var(--fB); font-size:0.82rem; font-weight:500;
  color:var(--tx2); padding:0.42rem 1rem; border-radius:8px;
  border:1px solid transparent; cursor:pointer; transition:all 0.18s;
  text-decoration:none;
}
.tnav-link:hover  { color:var(--tx);  background:var(--surf2); border-color:var(--bdr); }
.tnav-link.active { color:var(--acc2); background:rgba(108,71,255,0.12); border-color:var(--bdr2); }
.tnav-pill {
  display:inline-flex; align-items:center; gap:0.45rem;
  background:rgba(16,185,129,0.10); border:1px solid rgba(16,185,129,0.28);
  border-radius:999px; padding:0.35rem 0.95rem;
  font-family:var(--fM); font-size:0.68rem; color:var(--green);
}
.dot { width:6px; height:6px; border-radius:50%; background:var(--green); animation:pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.45;transform:scale(1.4)} }

/* ── PAGE HEADING ── */
.pg-head { padding:2.5rem 0 1.8rem; display:flex; align-items:flex-end; justify-content:space-between; gap:2rem; }
.pg-eyebrow { font-family:var(--fM); font-size:0.67rem; color:var(--acc2); letter-spacing:3.5px; text-transform:uppercase; margin-bottom:0.4rem; }
.pg-title {
  font-family:var(--fD);
  font-size:clamp(2.8rem,5.5vw,5.2rem);
  letter-spacing:4px; line-height:0.95;
  color:var(--tx); margin:0;
}
.pg-title .hl {
  background:linear-gradient(92deg,var(--acc) 0%,var(--cyan) 100%);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
}
.pg-sub  { font-size:0.95rem; color:var(--tx2); margin:0.7rem 0 0; max-width:560px; line-height:1.7; }

/* ── SECTION LABEL ── */
.slbl {
  font-family:var(--fM); font-size:0.65rem; letter-spacing:3.5px;
  text-transform:uppercase; color:var(--acc2);
  display:flex; align-items:center; gap:0.7rem; margin:1.8rem 0 1rem;
}
.slbl::after { content:''; flex:1; height:1px; background:var(--bdr); }

/* ── CARDS ── */
.card  { background:var(--surf);  border:1px solid var(--bdr); border-radius:var(--rL); padding:1.4rem 1.6rem; }
.card2 { background:var(--surf2); border:1px solid var(--bdr); border-radius:var(--r);  padding:1rem 1.2rem; }

/* ── KPI ── */
.kpi-grid { display:grid; grid-template-columns:repeat(6,1fr); gap:0.7rem; }
.kpi {
  background:var(--surf); border:1px solid var(--bdr); border-radius:var(--r);
  padding:1rem 1.1rem; position:relative; overflow:hidden; transition:border-color .2s, transform .15s;
}
.kpi:hover { border-color:var(--bdr2); transform:translateY(-2px); }
.kpi::before { content:''; position:absolute; top:0; left:0; right:0; height:2px;
  background:linear-gradient(90deg,var(--acc),var(--acc2)); opacity:0; transition:opacity .2s; }
.kpi:hover::before { opacity:1; }
.kpi-v { font-family:var(--fD); font-size:2rem; letter-spacing:1px; color:var(--tx); line-height:1; }
.kpi-l { font-size:0.65rem; color:var(--tx3); text-transform:uppercase; letter-spacing:1.8px; margin-top:0.35rem; }
.kpi-d { font-family:var(--fM); font-size:0.72rem; margin-top:0.25rem; font-weight:600; }
.kp  { color:var(--green); } .kn { color:var(--red); } .ks { color:var(--tx3); }

/* ── ACTION BTNS ── */
.act-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:0.6rem; }
.act-btn {
  background:var(--surf2); border:1px solid var(--bdr); border-radius:var(--r);
  padding:0.75rem 1rem; font-family:var(--fB); font-size:0.82rem; font-weight:500;
  color:var(--tx2); cursor:pointer; transition:all .15s; text-align:left;
}
.act-btn:hover { border-color:var(--acc); color:var(--tx); background:rgba(108,71,255,0.08); }

/* ── LOG ── */
.log-wrap { max-height:380px; overflow-y:auto; padding-right:4px; }
.log-wrap::-webkit-scrollbar { width:3px; }
.log-wrap::-webkit-scrollbar-thumb { background:var(--bdr2); border-radius:4px; }
.log-entry {
  display:flex; gap:0.75rem; align-items:flex-start;
  padding:0.7rem 0.9rem; margin-bottom:0.35rem;
  background:var(--surf2); border-radius:var(--r); border-left:3px solid var(--bdr2);
  font-size:0.79rem;
}
.log-entry.pos { border-left-color:var(--green); }
.log-entry.neg { border-left-color:var(--red); }
.log-sn  { font-family:var(--fM); font-size:0.62rem; color:var(--tx3); white-space:nowrap; padding-top:0.15rem; }
.log-act { font-family:var(--fM); font-size:0.74rem; color:var(--acc2); font-weight:500; }
.log-msg { color:var(--tx2); font-size:0.74rem; margin-top:0.2rem; }
.log-rp  { color:var(--green); font-weight:700; font-family:var(--fM); font-size:0.78rem; margin-left:auto; white-space:nowrap; }
.log-rn  { color:var(--red);   font-weight:700; font-family:var(--fM); font-size:0.78rem; margin-left:auto; white-space:nowrap; }

/* ── GRADE ── */
.gb-bg  { background:var(--surf3); border-radius:999px; height:8px; overflow:hidden; margin:0.5rem 0 1rem; }
.gb-fill { height:100%; border-radius:999px; transition:width .55s ease; }
.crit {
  display:flex; align-items:center; gap:0.6rem; padding:0.4rem 0.7rem;
  border-radius:8px; font-size:0.79rem; margin-bottom:0.28rem; background:var(--surf2);
}
.crit.p { border-left:3px solid var(--green); }
.crit.f { border-left:3px solid var(--red); }

/* ── DIVIDER ── */
.hd { height:1px; background:var(--bdr); margin:2rem 0; }

/* ── STREAMLIT OVERRIDES ── */
.stButton>button {
  border-radius:var(--r) !important; font-family:var(--fB) !important; font-weight:600 !important;
  font-size:0.84rem !important; transition:all .15s !important;
  border:1px solid var(--bdr) !important; background:var(--surf2) !important; color:var(--tx) !important;
}
.stButton>button:hover { border-color:var(--acc) !important; background:rgba(108,71,255,0.1) !important; color:var(--acc2) !important; }
.stButton>button[kind="primary"] {
  background:linear-gradient(135deg,var(--acc),var(--acc2)) !important;
  border-color:transparent !important; color:#fff !important;
  box-shadow:0 4px 22px var(--glow) !important;
}
.stButton>button[kind="primary"]:hover { box-shadow:0 7px 32px var(--glow) !important; transform:translateY(-1px) !important; }
div[data-testid="metric-container"] {
  background:var(--surf) !important; border:1px solid var(--bdr) !important;
  border-radius:var(--r) !important; padding:0.8rem 1rem !important;
}
div[data-testid="metric-container"] label { color:var(--tx3) !important; font-size:0.68rem !important; text-transform:uppercase !important; letter-spacing:1.8px !important; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] { font-family:var(--fD) !important; font-size:1.85rem !important; letter-spacing:1px !important; color:var(--tx) !important; }
.stTabs [data-baseweb="tab-list"] { background:var(--surf) !important; border-radius:var(--r) !important; padding:0.2rem !important; gap:0.15rem !important; border:1px solid var(--bdr) !important; }
.stTabs [data-baseweb="tab"] { border-radius:8px !important; color:var(--tx2) !important; font-family:var(--fB) !important; font-size:0.82rem !important; font-weight:500 !important; padding:0.38rem 1rem !important; }
.stTabs [aria-selected="true"] { background:rgba(108,71,255,0.14) !important; color:var(--acc2) !important; }
.stExpander { background:var(--surf) !important; border:1px solid var(--bdr) !important; border-radius:var(--r) !important; }
.stProgress>div>div>div { background:linear-gradient(90deg,var(--acc),var(--cyan)) !important; border-radius:999px !important; }
[data-testid="stDataFrame"] { border-radius:var(--r) !important; overflow:hidden; }
.stAlert { border-radius:var(--r) !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════
LEADERBOARD_FILE = "leaderboard.json"

def save_score(score, task_level, dataset_name, quality_score):
    try:
        data = json.load(open(LEADERBOARD_FILE)) if os.path.exists(LEADERBOARD_FILE) else []
    except Exception:
        data = []
    data.append({"score":round(float(score),4),"quality":round(float(quality_score),2),
                 "task":task_level,"dataset":dataset_name,
                 "time":datetime.datetime.now().strftime("%Y-%m-%d %H:%M")})
    json.dump(data, open(LEADERBOARD_FILE,"w"), indent=2)

def get_leaderboard():
    try: return sorted(json.load(open(LEADERBOARD_FILE)), key=lambda x:x["score"], reverse=True)
    except: return []

def load_df(file):
    ext = os.path.splitext(file.name)[1].lower()
    if ext == ".csv":
        try:
            file.seek(0); return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0); return pd.read_csv(file, encoding="latin1")
        except Exception as e:
            st.error(f"❌ Error reading CSV file: {str(e)}"); st.stop()
    elif ext in [".xlsx",".xls"]:
        try:
            file.seek(0)
            # Try with openpyxl first (handles .xlsx better)
            df = pd.read_excel(file, engine="openpyxl")
            if df.empty:
                st.warning("⚠️ Excel file is empty (no data rows). Please check your file.")
                st.stop()
            return df
        except ValueError as ve:
            if "0 worksheets" in str(ve):
                st.error("❌ Excel file has no worksheets. Please ensure your file contains at least one sheet with data.")
                st.stop()
            else:
                st.error(f"❌ Error reading Excel file: {str(ve)}")
                st.stop()
        except Exception as e:
            # Try alternative approaches for corrupted files
            try:
                file.seek(0)
                df = pd.read_excel(file)  # Try default engine
                if df.empty:
                    st.warning("⚠️ Excel file is empty (no data rows). Please check your file.")
                    st.stop()
                return df
            except:
                st.error(f"❌ Unable to read Excel file: {str(e)}. File may be corrupted or in an unsupported format.")
                st.stop()
    else:
        st.error(f"❌ Unsupported format '{ext}'. Please upload CSV, XLSX, or XLS files."); st.stop()

def qcol(q):
    if q >= 85: return "#10b981"
    if q >= 60: return "#f59e0b"
    return "#ef4444"

def scol(s):
    if s >= 0.75: return "#10b981"
    if s >= 0.40: return "#f59e0b"
    return "#ef4444"

def delta_cls(v, lower_is_better=True):
    if v == 0: return "ks"
    return "kp" if (v < 0) == lower_is_better else "kn"

def render_log(logs):
    st.markdown('<div class="log-wrap">', unsafe_allow_html=True)
    for e in logs:
        r   = e["reward"]
        cls = "pos" if r >= 0 else "neg"
        rcl = "log-rp" if r >= 0 else "log-rn"
        sgn = "+" if r >= 0 else ""
        st.markdown(f"""
        <div class="log-entry {cls}">
          <div class="log-sn">STEP {e['step']:02d}</div>
          <div style="flex:1;">
            <div class="log-act">{e['action']}</div>
            <div class="log-msg">{e.get('message','')}</div>
          </div>
          <div class="{rcl}">{sgn}{r:.4f}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# SINGLE HORIZONTAL TOP-NAV  (sidebar is hidden via CSS)
# ══════════════════════════════════════════════════════════════
page = st.session_state.get("page","dashboard")

st.markdown(f"""
<div class="tnav">
  <div class="tnav-brand">
    <div class="tnav-icon">🧹</div>
    <div>
      <div class="tnav-name">DATACLEANOPS</div>
      <div class="tnav-sub">OpenEnv v2.0 · AI RL Environment</div>
    </div>
  </div>
  <div class="tnav-links" id="navlinks">
    <span class="tnav-link {'active' if page=='dashboard'   else ''}">Dashboard</span>
    <span class="tnav-link {'active' if page=='analytics'   else ''}">Analytics</span>
    <span class="tnav-link {'active' if page=='agent'       else ''}">AI Agent</span>
    <span class="tnav-link {'active' if page=='leaderboard' else ''}">Leaderboard</span>
    <span class="tnav-link {'active' if page=='docs'        else ''}">Docs</span>
  </div>
  <div class="tnav-pill"><div class="dot"></div> Environment Active</div>
</div>
""", unsafe_allow_html=True)

# Invisible Streamlit buttons that actually change the page
nc1,nc2,nc3,nc4,nc5 = st.columns(5)
with nc1:
    if st.button("Dashboard",    key="nb_dash",  use_container_width=True): st.session_state["page"]="dashboard";    st.rerun()
with nc2:
    if st.button("Analytics",    key="nb_ana",   use_container_width=True): st.session_state["page"]="analytics";    st.rerun()
with nc3:
    if st.button("AI Agent",     key="nb_agent", use_container_width=True): st.session_state["page"]="agent";        st.rerun()
with nc4:
    if st.button("Leaderboard",  key="nb_lb",    use_container_width=True): st.session_state["page"]="leaderboard";  st.rerun()
with nc5:
    if st.button("Docs",         key="nb_docs",  use_container_width=True): st.session_state["page"]="docs";         st.rerun()

st.markdown('<div style="margin-top:-1rem;"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# CONFIG ROW  (replaces sidebar — shown on every page)
# ══════════════════════════════════════════════════════════════
with st.expander("⚙️  Environment Configuration", expanded=True):
    cfg1,cfg2,cfg3,cfg4,cfg5 = st.columns(5)
    with cfg1:
        task_level = st.selectbox("Difficulty", ["easy","medium","hard"], index=1,
                                   help="easy=HR 20 rows · medium=Sales 120 · hard=Finance 350")
    with cfg2:
        data_src = st.radio("Data Source", ["Canonical","Upload"], horizontal=True, help="Choose to use sample data or upload your own CSV/Excel file")
    with cfg3:
        uploaded_file = None
        if data_src == "Upload":
            st.markdown('<label style="font-family:var(--fB);font-size:0.82rem;color:var(--tx);font-weight:500;">📁 Upload Dataset (CSV/Excel)</label>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader("", type=["csv","xlsx","xls"], label_visibility="collapsed", help="Supports .csv, .xlsx, .xls files")
    with cfg4:
        fill_strategy  = st.selectbox("Fill Strategy",  ["median","mean","mode","ffill","bfill","zero"])
        outlier_method = st.selectbox("Outlier Method", ["clip","remove"])
    with cfg5:
        drop_threshold = st.slider("Drop threshold", 0.3, 0.9, 0.5, 0.05,
                                   help="Drop columns missing more than this fraction")
        col_r, col_c = st.columns(2)
        with col_r:
            if st.button("🔄 Reset", use_container_width=True):
                if "env" in st.session_state: st.session_state["env"].reset()
                st.session_state.pop("agent_logs",None); st.session_state.pop("grade_result",None)
                st.session_state["action_msg"] = {"color":"success","text":"✅ Reset."}; st.rerun()
        with col_c:
            if st.button("🗑️ Board", use_container_width=True):
                if os.path.exists(LEADERBOARD_FILE): os.remove(LEADERBOARD_FILE); st.rerun()

# persist task_level across reruns (selectbox only exists while expander open)
if "task_level" not in st.session_state: st.session_state["task_level"] = "medium"
if "fill_strategy"  not in st.session_state: st.session_state["fill_strategy"]  = "median"
if "outlier_method" not in st.session_state: st.session_state["outlier_method"] = "clip"
if "drop_threshold" not in st.session_state: st.session_state["drop_threshold"] = 0.5
try:
    st.session_state["task_level"]     = task_level
    st.session_state["fill_strategy"]  = fill_strategy
    st.session_state["outlier_method"] = outlier_method
    st.session_state["drop_threshold"] = drop_threshold
except NameError:
    task_level     = st.session_state["task_level"]
    fill_strategy  = st.session_state["fill_strategy"]
    outlier_method = st.session_state["outlier_method"]
    drop_threshold = st.session_state["drop_threshold"]
    uploaded_file  = None

# ══════════════════════════════════════════════════════════════
# ENV INIT / REBUILD
# ══════════════════════════════════════════════════════════════
fp = (f"{task_level}::upload::{uploaded_file.name}::{uploaded_file.size}"
      if uploaded_file else f"{task_level}::canonical")

if st.session_state.get("_fp") != fp:
    for k in ("env","original_df","agent_logs","grade_result","quality_history"):
        st.session_state.pop(k, None)
    st.session_state["_fp"] = fp

if "env" not in st.session_state:
    df = load_df(uploaded_file) if uploaded_file else TASK_REGISTRY[task_level]["build_df"]()
    # Preserve dataset_name — don't overwrite if already set from a previous upload
    if uploaded_file:
        st.session_state["dataset_name"] = uploaded_file.name
        st.session_state["data_source"] = "upload"
    elif "dataset_name" not in st.session_state:
        st.session_state["dataset_name"] = f"canonical_{task_level}"
        st.session_state["data_source"] = "canonical"
    ms = TASK_REGISTRY[task_level]["max_steps"]
    st.session_state["env"]              = DataCleanEnv(df.copy(), task_level=task_level, max_steps=ms)
    st.session_state["original_df"]      = df.copy()
    st.session_state["agent_logs"]       = []
    st.session_state["quality_history"]  = [compute_quality_score(df)]
    st.session_state.pop("grade_result", None)

env:     DataCleanEnv = st.session_state["env"]
orig_df: pd.DataFrame = st.session_state["original_df"]

# deferred message
if "action_msg" in st.session_state:
    m = st.session_state.pop("action_msg")
    getattr(st, m["color"])(m["text"])

# ── shared computed values — available to ALL pages ─────────
obs         = env.get_observation()
init_obs    = env._initial_obs           # FIX: defined here globally, not inside a page block
orig_score  = compute_quality_score(orig_df)
curr_score  = obs["quality_score"]
improvement = curr_score - orig_score
budget_left = env.MAX_STEPS - env.steps
ds_name     = st.session_state.get("dataset_name","unknown")
tc          = {"easy":"#10b981","medium":"#f59e0b","hard":"#ef4444"}[task_level]

# ══════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "dashboard":

    st.markdown(f"""
    <div class="pg-head">
      <div>
        <div class="pg-eyebrow">// real-world reinforcement learning environment</div>
        <h1 class="pg-title">DATA<span class="hl">CLEAN</span>OPS</h1>
        <p class="pg-sub">Train AI agents to clean tabular data. Observe quality metrics, execute actions, earn rewards, and get graded across three task levels.</p>
      </div>
      <div style="text-align:right; flex-shrink:0;">
        <div style="font-family:var(--fM);font-size:0.65rem;color:var(--tx3);letter-spacing:2px;margin-bottom:0.3rem;">QUALITY SCORE</div>
        <div style="font-family:var(--fD);font-size:6rem;letter-spacing:3px;line-height:0.9;color:{qcol(curr_score)};">{curr_score:.0f}</div>
        <div style="font-family:var(--fM);font-size:0.72rem;color:var(--tx3);">/100 POINTS</div>
        <div style="font-family:var(--fM);font-size:0.72rem;margin-top:0.6rem;color:{'var(--green)' if improvement>=0 else 'var(--red)'};">
          {'▲' if improvement>=0 else '▼'} {improvement:+.1f} pts from baseline
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI row ──────────────────────────────────────────────
    st.markdown('<div class="slbl">Live Metrics</div>', unsafe_allow_html=True)
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    def _kpi(col, label, val, delta_val, lower_better=True):
        d_str = f"{'+' if delta_val>0 else ''}{delta_val}" if env.steps>0 and delta_val!=0 else None
        with col: st.metric(label, val, d_str,
                             delta_color=("inverse" if lower_better else "normal") if d_str else "off")
    _kpi(k1,"Quality Score", f"{curr_score:.1f}", improvement, lower_better=False)
    _kpi(k2,"Missing Values",str(obs["missing_values"]), obs["missing_values"]-init_obs["missing_values"])
    _kpi(k3,"Duplicates",    str(obs["duplicates"]),     obs["duplicates"]-init_obs["duplicates"])
    _kpi(k4,"Outliers",      str(obs["outlier_count"]),  obs["outlier_count"]-init_obs["outlier_count"])
    _kpi(k5,"Steps Left",    str(budget_left),           0)
    _kpi(k6,"Type Issues",   str(obs["inconsistent_types"]), obs["inconsistent_types"]-init_obs["inconsistent_types"])

    st.markdown('<div class="hd"></div>', unsafe_allow_html=True)

    # ── Dataset view ─────────────────────────────────────────
    st.markdown('<div class="slbl">Dataset — Before vs After</div>', unsafe_allow_html=True)
    d1,d2 = st.columns(2)
    with d1:
        st.markdown(f'<div style="font-family:var(--fM);font-size:0.7rem;color:var(--red);letter-spacing:2px;margin-bottom:0.5rem;">◉ ORIGINAL · {orig_score:.1f}/100</div>', unsafe_allow_html=True)
        st.dataframe(orig_df, use_container_width=True, height=240)
        st.caption(f"{orig_df.shape[0]} rows · {orig_df.shape[1]} cols · {int(orig_df.isnull().sum().sum())} missing")
    with d2:
        st.markdown(f'<div style="font-family:var(--fM);font-size:0.7rem;color:var(--green);letter-spacing:2px;margin-bottom:0.5rem;">◉ CLEANED · {curr_score:.1f}/100</div>', unsafe_allow_html=True)
        st.dataframe(env.df, use_container_width=True, height=240)
        st.caption(f"{env.df.shape[0]} rows · {env.df.shape[1]} cols · {int(env.df.isnull().sum().sum())} missing")

    st.markdown('<div class="hd"></div>', unsafe_allow_html=True)

    # ── Column report ────────────────────────────────────────
    st.markdown('<div class="slbl">Column Quality Report</div>', unsafe_allow_html=True)
    rpt = get_column_report(env.df)
    rpt_rows = [{"Column":c,"Type":i["dtype"],"Missing":i["missing"],
                 "Missing %":f"{i['missing_pct']:.1f}%","Non-Null":i["non_null"],"Unique":i["unique"]}
                for c,i in rpt.items()]
    st.dataframe(pd.DataFrame(rpt_rows), use_container_width=True, hide_index=True)

    st.markdown('<div class="hd"></div>', unsafe_allow_html=True)

    # ── Cleaning actions ─────────────────────────────────────
    st.markdown('<div class="slbl">Cleaning Actions</div>', unsafe_allow_html=True)
    if budget_left <= 0:
        st.warning(f"⚠️ Step budget of {env.MAX_STEPS} exhausted. Reset to continue.")
    else:
        st.caption(f"**{budget_left} of {env.MAX_STEPS} steps remaining.**")

    ACTIONS = [
        ("🩹","Fill Missing",     f"strategy: {fill_strategy}",              {"type":"fill_missing","params":{"strategy":fill_strategy}}),
        ("🗑️","Remove Dups",      "drop duplicate rows",                      {"type":"remove_duplicates","params":{}}),
        ("🔢","Normalize Types",  "object → numeric conversion",              {"type":"normalize_types","params":{}}),
        ("📝","Standardize Text", "strip · lowercase · trim",                 {"type":"standardize_text","params":{}}),
        ("📉","Handle Outliers",  f"method: {outlier_method} (IQR)",          {"type":"handle_outliers","params":{"method":outlier_method}}),
        ("🗂️","Drop Empty Cols",  f"threshold: >{int(drop_threshold*100)}%", {"type":"drop_high_missing_columns","params":{"threshold":drop_threshold}}),
    ]
    a1,a2,a3 = st.columns(3)
    a_cols = [a1,a2,a3,a1,a2,a3]
    for i,(icon,name,desc,action) in enumerate(ACTIONS):
        with a_cols[i]:
            if st.button(f"{icon} {name}  —  {desc}", use_container_width=True,
                         disabled=budget_left<=0, key=f"act_{i}"):
                _e = st.session_state["env"]
                _,reward,done,info = _e.step(action)
                st.session_state["env"] = _e
                st.session_state.pop("grade_result",None)
                qh = st.session_state.get("quality_history",[orig_score])
                qh.append(_e.get_observation()["quality_score"])
                st.session_state["quality_history"] = qh
                st.session_state["action_msg"] = {
                    "color":"success" if reward>=0 else "error",
                    "text":f"**{name}** · reward: `{reward:+.4f}` · {info.get('message','')}"}
                if done: st.session_state["action_msg"]["text"] += " · ✅ Episode complete!"
                st.rerun()

    st.markdown('<div class="hd"></div>', unsafe_allow_html=True)

    # ── Download Cleaned Data ────────────────────────────────
    st.markdown('<div class="slbl">Export Cleaned Data</div>', unsafe_allow_html=True)
    d1,d2,d3,d4 = st.columns(4)
    with d1:
        st.download_button("📥 Download CSV", data=env.df.to_csv(index=False).encode(),
                           file_name="cleaned_data.csv", mime="text/csv", use_container_width=True)
    with d2:
        xb = io.BytesIO(); env.df.to_excel(xb, index=False, engine="openpyxl")
        st.download_button("📥 Download Excel", data=xb.getvalue(), file_name="cleaned_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with d3:
        st.download_button("📥 Download Step Log", data=pd.DataFrame([
            {"Step":e["step"],"Action":e["action"],"Reward":e["reward"],
             "Quality":e["metrics_after"]["quality_score"],
             "Missing":e["metrics_after"]["missing_values"]} 
            for e in env.step_logs
        ]).to_csv(index=False).encode(),
                           file_name="step_log.csv", mime="text/csv", use_container_width=True)
    with d4:
        gr_ex = st.session_state.get("grade_result")
        rd = {"exported_at":str(datetime.datetime.now()),"task_level":task_level,
              "dataset":ds_name,"quality_before":round(orig_score,2),"quality_after":round(curr_score,2),
              "steps":env.steps,"budget":env.MAX_STEPS,
              "total_reward":round(sum(env.reward_history),4) if env.reward_history else 0,
              "grade_score":gr_ex.score if gr_ex else None,"grade_passed":gr_ex.passed if gr_ex else None}
        st.download_button("📥 Download Report", data=json.dumps(rd,indent=2),
                           file_name="cleaning_report.json", mime="application/json", use_container_width=True)

    st.markdown('<div class="hd"></div>', unsafe_allow_html=True)

    # ── Grade ────────────────────────────────────────────────
    st.markdown('<div class="slbl">Task Grader</div>', unsafe_allow_html=True)
    g1,g2 = st.columns([1,3])
    with g1:
        if st.button("📊 Grade Current State", type="primary", use_container_width=True):
            st.session_state["grade_result"] = env.grade(); st.rerun()
    with g2:
        gr = st.session_state.get("grade_result")
        if gr:
            sc  = gr.score; col = scol(sc); bar = int(sc*100)
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:1.5rem;background:var(--surf);border:1px solid var(--bdr);border-radius:var(--r);padding:1rem 1.4rem;">
              <div style="flex-shrink:0;">
                <div style="font-family:var(--fD);font-size:2.8rem;color:{col};letter-spacing:1px;line-height:1;">{sc:.4f}</div>
                <div class="gb-bg" style="width:140px;"><div class="gb-fill" style="width:{bar}%;background:{col};"></div></div>
                <div style="font-size:0.72rem;color:{col};font-weight:700;">{'✅ PASSED' if gr.passed else '❌ NOT PASSED'} · {task_level.upper()}</div>
              </div>
              <div style="flex:1;display:grid;grid-template-columns:1fr 1fr;gap:0.25rem;">
                {''.join(f'<div class="crit {"p" if v else "f"}"><span style="font-size:0.8rem;">{"✓" if v else "✗"}</span><span style="color:var(--tx2);">{k.replace("_"," ").title()}</span></div>' for k,v in gr.criteria.items())}
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:0.85rem;color:var(--tx3);padding:0.8rem 0;">Click grade to score your current cleaning state.</div>', unsafe_allow_html=True)

    # reward chart if steps taken
    rh = env.reward_history
    if rh:
        st.markdown('<div class="slbl">Reward History</div>', unsafe_allow_html=True)
        rdf = pd.DataFrame({"Step":range(1,len(rh)+1),"Reward":rh,"Cumulative":list(pd.Series(rh).cumsum())})
        st.line_chart(rdf.set_index("Step"), use_container_width=True, height=200, color=["#a78bfa","#06b6d4"])


# ══════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════
elif page == "analytics":

    st.markdown("""
    <div class="pg-head">
      <div>
        <div class="pg-eyebrow">// performance intelligence</div>
        <h1 class="pg-title">ANA<span class="hl">LYT</span>ICS</h1>
        <p class="pg-sub">Deep-dive charts: quality progression, reward signals, column profiling, and step-by-step breakdown.</p>
      </div>
    </div>""", unsafe_allow_html=True)

    tab1,tab2,tab3,tab4 = st.tabs(["📊 Quality Metrics","💰 Reward Analysis","🔬 Column Profile","📋 Step Log"])

    with tab1:
        st.markdown('<div class="slbl" style="margin-top:1rem;">Quality Score Progression</div>', unsafe_allow_html=True)
        qh = st.session_state.get("quality_history",[orig_score])
        if len(qh)==1 and env.steps>0: qh = [orig_score, curr_score]
        qdf = pd.DataFrame({"Step":range(len(qh)),"Quality Score":qh})
        st.line_chart(qdf.set_index("Step"), use_container_width=True, height=260, color=["#6c47ff"])

        st.markdown('<div class="slbl">Before vs After Key Metrics</div>', unsafe_allow_html=True)
        # FIX: use init_obs (defined globally above) not the undefined 'init'
        mdf = pd.DataFrame({
            "Metric":  ["Missing Values","Duplicates","Outliers","Type Issues","Quality Score"],
            "Before":  [init_obs["missing_values"],init_obs["duplicates"],init_obs["outlier_count"],
                        init_obs["inconsistent_types"], round(orig_score,1)],
            "After":   [obs["missing_values"],obs["duplicates"],obs["outlier_count"],
                        obs["inconsistent_types"], round(curr_score,1)],
        })
        mdf["Δ Change"]  = mdf["After"] - mdf["Before"]
        mdf["Improved"]  = mdf.apply(lambda r:
            "✅" if (r["Metric"]=="Quality Score" and r["Δ Change"]>0)
                 or (r["Metric"]!="Quality Score" and r["Δ Change"]<=0) else "❌", axis=1)
        st.dataframe(mdf, use_container_width=True, hide_index=True)

        st.markdown('<div class="slbl">Missing Values Per Column</div>', unsafe_allow_html=True)
        rpt  = get_column_report(env.df)
        mvcol = pd.DataFrame([{"Column":c,"Missing":i["missing"]} for c,i in rpt.items() if i["missing"]>0])
        if not mvcol.empty:
            st.bar_chart(mvcol.set_index("Column"), use_container_width=True, height=200, color="#ef4444")
        else:
            st.success("✅ No missing values remain.")

        st.markdown('<div class="slbl">Data Types Distribution</div>', unsafe_allow_html=True)
        dtc = env.df.dtypes.astype(str).value_counts().reset_index()
        dtc.columns = ["Data Type","Count"]
        st.bar_chart(dtc.set_index("Data Type"), use_container_width=True, height=180, color="#06b6d4")

    with tab2:
        rh = env.reward_history
        if not rh:
            st.info("No reward history yet — execute actions or run the AI Agent.")
        else:
            st.markdown('<div class="slbl" style="margin-top:1rem;">Reward Per Step</div>', unsafe_allow_html=True)
            rwdf = pd.DataFrame({"Step":range(1,len(rh)+1),"Reward":rh,"Cumulative":list(pd.Series(rh).cumsum())})
            st.line_chart(rwdf.set_index("Step")[["Reward","Cumulative"]], use_container_width=True, height=260, color=["#a78bfa","#06b6d4"])

            st.markdown('<div class="slbl">Episode Statistics</div>', unsafe_allow_html=True)
            rs1,rs2,rs3,rs4 = st.columns(4)
            rs1.metric("Total Reward", f"{sum(rh):.4f}")
            rs2.metric("Mean / Step",  f"{np.mean(rh):.4f}")
            rs3.metric("Peak Reward",  f"{max(rh):.4f}")
            rs4.metric("Worst Step",   f"{min(rh):.4f}")

            st.markdown('<div class="slbl">Reward Component Breakdown</div>', unsafe_allow_html=True)
            bdrows = []
            for e in env.step_logs:
                bd = e.get("breakdown",{})
                bdrows.append({"Step":e["step"],"Action":e["action"],
                               "Missing ✦":bd.get("missing_reward",0),
                               "Duplicate ✦":bd.get("duplicate_reward",0),
                               "Outlier ✦":bd.get("outlier_reward",0),
                               "Penalty":bd.get("removal_penalty",0)+bd.get("no_op_penalty",0),
                               "Total":bd.get("total_reward",e["reward"])})
            if bdrows:
                bdf = pd.DataFrame(bdrows).set_index("Step")
                st.dataframe(bdf, use_container_width=True)
                cdf = bdf[["Missing ✦","Duplicate ✦","Outlier ✦"]].fillna(0)
                if cdf.sum().sum() > 0:
                    st.bar_chart(cdf, use_container_width=True, height=200, color=["#10b981","#6c47ff","#f59e0b"])

    with tab3:
        st.markdown('<div class="slbl" style="margin-top:1rem;">Full Column Report</div>', unsafe_allow_html=True)
        rpt = get_column_report(env.df)
        frows = []
        for c,i in rpt.items():
            s = env.df[c]
            frows.append({"Column":c,"Type":i["dtype"],"Missing":i["missing"],
                          "Missing %":f"{i['missing_pct']:.1f}%","Non-Null":i["non_null"],
                          "Unique":i["unique"],"Top Value":str(s.mode()[0]) if not s.mode().empty else "—"})
        st.dataframe(pd.DataFrame(frows), use_container_width=True, hide_index=True)

        st.markdown('<div class="slbl">Numeric Statistics</div>', unsafe_allow_html=True)
        ndf = env.df.select_dtypes(include=[np.number])
        if not ndf.empty: st.dataframe(ndf.describe().round(3), use_container_width=True)
        else: st.info("No numeric columns.")

        st.markdown('<div class="slbl">Missing % Per Column</div>', unsafe_allow_html=True)
        mp = (env.df.isnull().mean()*100).round(2)
        st.bar_chart(pd.DataFrame({"Missing %":mp}), use_container_width=True, height=200, color="#f59e0b")

    with tab4:
        logs = st.session_state.get("agent_logs") or env.step_logs
        if not logs:
            st.info("No steps yet. Run actions or the AI Agent.")
        else:
            st.markdown(f'<div class="slbl" style="margin-top:1rem;">{len(logs)} Steps Recorded</div>', unsafe_allow_html=True)
            render_log(logs)
            ldf = pd.DataFrame([{"Step":e["step"],"Action":e["action"],"Reward":e["reward"],
                                  "Quality After":e["metrics_after"]["quality_score"],
                                  "Missing After":e["metrics_after"]["missing_values"]} for e in logs])
            with st.expander("Export as table"):
                st.dataframe(ldf, use_container_width=True, hide_index=True)
                st.download_button("⬇️ Step Log CSV", data=ldf.to_csv(index=False).encode(),
                                   file_name="step_log.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════
# PAGE: AI AGENT
# ══════════════════════════════════════════════════════════════
elif page == "agent":

    st.markdown(f"""
    <div class="pg-head">
      <div>
        <div class="pg-eyebrow">// automated decision engine</div>
        <h1 class="pg-title">AI <span class="hl">AGENT</span></h1>
        <p class="pg-sub">Rule-based agent that inspects observations and executes the optimal cleaning sequence within the step budget.</p>
      </div>
      <div style="text-align:right;flex-shrink:0;">
        <div style="font-family:var(--fM);font-size:0.65rem;color:var(--tx3);letter-spacing:2px;margin-bottom:0.3rem;">{task_level.upper()} TASK</div>
        <div style="font-family:var(--fD);font-size:5rem;letter-spacing:3px;line-height:0.9;color:{qcol(curr_score)};">{curr_score:.0f}</div>
        <div style="font-family:var(--fM);font-size:0.68rem;color:var(--tx3);">/100 QUALITY</div>
      </div>
    </div>""", unsafe_allow_html=True)

    # info card
    td = {"easy":("HR Dataset","20+ rows · 15% missing · 3 duplicates"),
          "medium":("Sales Dataset","120+ rows · outliers · type issues"),
          "hard":("Financial Dataset","350+ rows · sparse cols · heavy outliers")}[task_level]
    st.markdown(f"""
    <div style="background:var(--surf);border:1px solid var(--bdr);border-radius:var(--rL);
         padding:1.4rem 1.8rem;margin-bottom:1.5rem;display:grid;grid-template-columns:1fr 1fr 1fr;gap:1.5rem;">
      <div>
        <div style="font-family:var(--fM);font-size:0.62rem;color:var(--tx3);letter-spacing:2.5px;text-transform:uppercase;margin-bottom:0.35rem;">Active Task</div>
        <div style="font-size:1rem;font-weight:600;color:{tc};">{td[0]}</div>
        <div style="font-size:0.77rem;color:var(--tx2);margin-top:0.2rem;">{td[1]} · Budget: {env.MAX_STEPS} steps</div>
      </div>
      <div>
        <div style="font-family:var(--fM);font-size:0.62rem;color:var(--tx3);letter-spacing:2.5px;text-transform:uppercase;margin-bottom:0.35rem;">Steps Used</div>
        <div style="font-family:var(--fD);font-size:2.5rem;color:var(--tx);letter-spacing:1px;">{env.steps}<span style="font-size:1.2rem;color:var(--tx3);">/{env.MAX_STEPS}</span></div>
      </div>
      <div>
        <div style="font-family:var(--fM);font-size:0.62rem;color:var(--tx3);letter-spacing:2.5px;text-transform:uppercase;margin-bottom:0.35rem;">Agent Strategy</div>
        <div style="font-size:0.78rem;color:var(--tx2);line-height:1.7;">
          1 · Drop sparse cols → 2 · Fill missing → 3 · Remove dups<br>
          4 · Normalize types → 5 · Clip outliers → 6 · Standardize text
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    b1,b2,b3 = st.columns([2,1,1])
    with b1:
        if st.button("🚀 Run AI Agent — Full Auto", type="primary",
                     use_container_width=True, disabled=budget_left<=0):
            with st.spinner("Agent analysing and cleaning data…"):
                _e = st.session_state["env"]
                final_df,total_reward,logs = _e.run_agent()
                st.session_state["env"]        = _e
                st.session_state["agent_logs"] = logs
                gr = _e.grade()
                st.session_state["grade_result"] = gr
                qh = st.session_state.get("quality_history",[orig_score])
                qh += [s["metrics_after"]["quality_score"] for s in logs]
                st.session_state["quality_history"] = qh
                save_score(gr.score, task_level, st.session_state.get("dataset_name","?"),
                           compute_quality_score(final_df))
                st.session_state["action_msg"] = {"color":"success",
                    "text":f"✅ Agent done · reward: `{total_reward:+.4f}` · score: `{gr.score:.4f}` · passed: `{gr.passed}`"}
            st.rerun()
    with b2:
        if st.button("🔄 Reset & Re-run", use_container_width=True):
            st.session_state["env"].reset()
            st.session_state.pop("agent_logs",None); st.session_state.pop("grade_result",None)
            st.session_state["quality_history"] = [orig_score]; st.rerun()
    with b3:
        if st.button("📊 Grade Now", type="primary", use_container_width=True):
            st.session_state["grade_result"] = env.grade(); st.rerun()

    if budget_left <= 0:
        st.warning(f"⚠️ Step budget of {env.MAX_STEPS} exhausted. Click Reset to re-run.")

    gr = st.session_state.get("grade_result")
    if gr:
        st.markdown('<div class="hd"></div>', unsafe_allow_html=True)
        st.markdown('<div class="slbl">Grader Result</div>', unsafe_allow_html=True)
        gc1,gc2 = st.columns([1,2])
        with gc1:
            sc=gr.score; col=scol(sc); bar=int(sc*100)
            st.markdown(f"""
            <div style="text-align:center;background:var(--surf);border:1px solid var(--bdr);border-radius:var(--rL);padding:1.8rem 1rem;">
              <div style="font-family:var(--fM);font-size:0.62rem;color:var(--tx3);letter-spacing:2.5px;text-transform:uppercase;margin-bottom:0.5rem;">GRADER SCORE</div>
              <div style="font-family:var(--fD);font-size:4.5rem;color:{col};letter-spacing:2px;line-height:1;">{sc:.4f}</div>
              <div class="gb-bg"><div class="gb-fill" style="width:{bar}%;background:{col};"></div></div>
              <div style="font-size:0.82rem;color:{col};font-weight:700;margin-top:0.4rem;">{'✅ PASSED' if gr.passed else '❌ NOT PASSED'}</div>
              <div style="font-size:0.68rem;color:var(--tx3);margin-top:0.2rem;">{task_level.upper()} difficulty</div>
            </div>""", unsafe_allow_html=True)
        with gc2:
            st.markdown('<div style="font-size:0.7rem;font-weight:600;color:var(--tx3);text-transform:uppercase;letter-spacing:2px;margin-bottom:0.7rem;">Criteria</div>', unsafe_allow_html=True)
            for k,v in gr.criteria.items():
                st.markdown(f'<div class="crit {"p" if v else "f"}"><span>{"✓" if v else "✗"}</span><span style="color:var(--tx2);">{k.replace("_"," ").title()}</span></div>', unsafe_allow_html=True)
            if gr.details:
                with st.expander("Details"):
                    for k,v in gr.details.items():
                        st.markdown(f"**{k.replace('_',' ').title()}:** `{v}`")

    logs = st.session_state.get("agent_logs") or env.step_logs
    if logs:
        st.markdown('<div class="hd"></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="slbl">{len(logs)}-Step Agent Log</div>', unsafe_allow_html=True)
        rh = [e["reward"] for e in logs]
        lch = pd.DataFrame({"Step":range(1,len(rh)+1),"Reward":rh,"Cumulative":list(pd.Series(rh).cumsum())})
        st.line_chart(lch.set_index("Step"), use_container_width=True, height=190, color=["#a78bfa","#06b6d4"])
        render_log(logs)

    st.markdown('<div class="hd"></div>', unsafe_allow_html=True)
    st.markdown('<div class="slbl">Export</div>', unsafe_allow_html=True)
    ex1,ex2,ex3 = st.columns(3)
    with ex1:
        st.download_button("⬇️ Cleaned CSV", data=env.df.to_csv(index=False).encode(),
                           file_name="cleaned_data.csv", mime="text/csv", use_container_width=True)
    with ex2:
        xb = io.BytesIO(); env.df.to_excel(xb, index=False, engine="openpyxl")
        st.download_button("⬇️ Cleaned Excel", data=xb.getvalue(), file_name="cleaned_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with ex3:
        gr_ex = st.session_state.get("grade_result")
        rd = {"exported_at":str(datetime.datetime.now()),"task_level":task_level,
              "dataset":ds_name,"quality_before":round(orig_score,2),"quality_after":round(curr_score,2),
              "steps":env.steps,"budget":env.MAX_STEPS,
              "total_reward":round(sum(env.reward_history),4) if env.reward_history else 0,
              "grade_score":gr_ex.score if gr_ex else None,"grade_passed":gr_ex.passed if gr_ex else None,
              "grade_criteria":gr_ex.criteria if gr_ex else {},
              "step_logs":[{k:v for k,v in e.items() if k!="breakdown"} for e in env.step_logs]}
        st.download_button("⬇️ Full Report JSON", data=json.dumps(rd,indent=2),
                           file_name="cleaning_report.json", mime="application/json", use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE: LEADERBOARD
# ══════════════════════════════════════════════════════════════
elif page == "leaderboard":

    st.markdown("""
    <div class="pg-head">
      <div>
        <div class="pg-eyebrow">// competitive scoring</div>
        <h1 class="pg-title">LEADER<span class="hl">BOARD</span></h1>
        <p class="pg-sub">Top grader scores across all runs and difficulty levels. Run the AI Agent to submit your score.</p>
      </div>
    </div>""", unsafe_allow_html=True)

    scores = get_leaderboard()
    
    # Add filter for dataset source
    if scores:
        # Identify canonical vs uploaded
        for s in scores:
            if "canonical" in s.get("dataset", "").lower():
                s["source"] = "Canonical"
            else:
                s["source"] = "Uploaded"
        
        # Filter by source
        st.markdown('<div class="slbl">Filter Scores</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        with f1:
            show_all = st.checkbox("Show All", value=True)
        with f2:
            show_canonical = st.checkbox("Canonical Data", value=True)
        with f3:
            show_uploaded = st.checkbox("Uploaded Data", value=True)
        
        # Apply filter
        filtered_scores = []
        if show_all:
            filtered_scores = scores
        else:
            if show_canonical:
                filtered_scores += [s for s in scores if s["source"] == "Canonical"]
            if show_uploaded:
                filtered_scores += [s for s in scores if s["source"] == "Uploaded"]
            filtered_scores = sorted(filtered_scores, key=lambda x: x["score"], reverse=True)
    else:
        filtered_scores = scores
    
    if not filtered_scores:
        st.markdown("""
        <div style="text-align:center;padding:5rem 2rem;background:var(--surf);
             border:1px dashed var(--bdr);border-radius:var(--rL);margin-top:2rem;">
          <div style="font-size:3.5rem;margin-bottom:1rem;">🏆</div>
          <div style="font-family:var(--fD);font-size:2rem;letter-spacing:3px;color:var(--tx2);">NO SCORES YET</div>
          <div style="color:var(--tx3);font-size:0.85rem;margin-top:0.5rem;">Go to AI Agent and run it to submit your first score</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="slbl">Top Performers</div>', unsafe_allow_html=True)
        mc = ["#f59e0b","#94a3b8","#cd7c3f"]
        mi = ["🥇","🥈","🥉"]
        pc = st.columns(min(3,len(filtered_scores)))
        for i,(col,entry) in enumerate(zip(pc,filtered_scores[:3])):
            with col:
                sc=entry["score"]; c=mc[i]
                ds = entry.get('dataset','?')
                src = f" ({entry.get('source','?')})" if 'source' in entry else ""
                st.markdown(f"""
                <div style="background:var(--surf);border:1px solid {c}44;border-top:3px solid {c};
                     border-radius:var(--rL);padding:1.6rem;text-align:center;">
                  <div style="font-size:2rem;">{mi[i]}</div>
                  <div style="font-family:var(--fD);font-size:3rem;color:{c};letter-spacing:1px;line-height:1;margin:0.4rem 0;">{sc:.4f}</div>
                  <div style="font-family:var(--fM);font-size:0.62rem;color:var(--tx3);letter-spacing:2px;">{entry.get('task','?').upper()}</div>
                  <div style="font-size:0.73rem;color:var(--tx2);margin-top:0.25rem;">{ds[:20]}{src}</div>
                  <div style="font-size:0.67rem;color:var(--tx3);margin-top:0.2rem;">{entry.get('time','')}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="slbl">All Runs</div>', unsafe_allow_html=True)
        lbdf = pd.DataFrame(filtered_scores)[['score', 'quality', 'task', 'dataset', 'source', 'time']]
        lbdf.index = lbdf.index+1
        lbdf.columns = ['Score', 'Quality', 'Task', 'Dataset', 'Source', 'Time']
        st.dataframe(lbdf, use_container_width=True)

        if len(filtered_scores) >= 2:
            st.markdown('<div class="slbl">Score Distribution</div>', unsafe_allow_html=True)
            st.bar_chart(pd.DataFrame({"Score":[s["score"] for s in filtered_scores]}),
                         use_container_width=True, height=200, color="#6c47ff")

        st.markdown('<div class="slbl">By Difficulty Level</div>', unsafe_allow_html=True)
        for lvl,lc in [("easy","#10b981"),("medium","#f59e0b"),("hard","#ef4444")]:
            ls = [s["score"] for s in filtered_scores if s.get("task")==lvl]
            if ls:
                avg=np.mean(ls); best=max(ls)
                st.markdown(f"""
                <div style="background:var(--surf);border:1px solid {lc}28;border-radius:var(--r);
                     padding:0.9rem 1.2rem;margin-bottom:0.5rem;display:flex;align-items:center;gap:1.5rem;">
                  <div style="font-family:var(--fM);font-size:0.68rem;color:{lc};text-transform:uppercase;letter-spacing:2px;min-width:60px;">{lvl}</div>
                  <div><div style="font-size:0.65rem;color:var(--tx3);">BEST</div><div style="font-family:var(--fD);font-size:1.5rem;color:{lc};">{best:.4f}</div></div>
                  <div><div style="font-size:0.65rem;color:var(--tx3);">AVG</div><div style="font-family:var(--fD);font-size:1.5rem;color:var(--tx2);">{avg:.4f}</div></div>
                  <div><div style="font-size:0.65rem;color:var(--tx3);">RUNS</div><div style="font-family:var(--fD);font-size:1.5rem;color:var(--tx2);">{len(ls)}</div></div>
                  <div style="flex:1;"><div class="gb-bg"><div class="gb-fill" style="width:{int(best*100)}%;background:{lc};"></div></div></div>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE: DOCS
# ══════════════════════════════════════════════════════════════
elif page == "docs":

    st.markdown("""
    <div class="pg-head">
      <div>
        <div class="pg-eyebrow">// technical reference</div>
        <h1 class="pg-title">DOCU<span class="hl">MENT</span>ATION</h1>
        <p class="pg-sub">Full OpenEnv spec — observation space, action space, reward function, task graders, and API reference.</p>
      </div>
    </div>""", unsafe_allow_html=True)

    t1,t2 = st.tabs(["🌐 Environment Spec","🎯 Tasks & Graders"])

    with t1:
        st.markdown('<div class="slbl" style="margin-top:1rem;">Observation Space</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            ("missing_values",     "int",   "0–∞",    "Total NaN cells in the DataFrame"),
            ("duplicates",         "int",   "0–∞",    "Number of fully duplicated rows"),
            ("inconsistent_types", "int",   "0–cols", "Columns with mixed numeric/string data"),
            ("outlier_count",      "int",   "0–∞",    "Cells outside IQR bounds"),
            ("quality_score",      "float", "0–100",  "Composite quality score"),
            ("row_count",          "int",   "0–∞",    "Current number of rows"),
            ("col_count",          "int",   "0–∞",    "Current number of columns"),
            ("step",               "int",   "0–MAX",  "Steps taken this episode"),
        ], columns=["Field","Type","Range","Description"]), use_container_width=True, hide_index=True)

        st.markdown('<div class="slbl">Action Space</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            ("fill_missing",             "strategy: median|mean|mode|ffill|bfill|zero", "Impute missing values"),
            ("remove_duplicates",        "—",                                            "Drop duplicate rows"),
            ("normalize_types",          "—",                                            "Object → numeric where >50% parseable"),
            ("standardize_text",         "—",                                            "Strip, lowercase, trim strings"),
            ("handle_outliers",          "method: clip|remove",                          "Fix IQR outliers"),
            ("drop_high_missing_columns","threshold: 0.0–1.0",                           "Drop mostly-empty columns"),
        ], columns=["Action","Parameters","Effect"]), use_container_width=True, hide_index=True)

        st.markdown('<div class="slbl">Reward Function</div>', unsafe_allow_html=True)
        st.code("""R = (missing_cells_fixed  × 0.50)
  + (duplicate_rows_fixed × 0.30)
  + (outliers_fixed       × 0.20)
  − destruction_penalty   (if >10% rows removed: −ratio × 15)
  − no_op_penalty         (if nothing improved: −1.0)

Normalised: tanh(R / 50)  →  [−1, 1]""", language="text")

        st.markdown('<div class="slbl">REST API Endpoints</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            ("GET", "/health",    "Liveness probe"),
            ("GET", "/tasks",     "List tasks"),
            ("POST","/reset",     "Init env → Observation"),
            ("POST","/step",      "Execute action → {obs,reward,done,info}"),
            ("GET", "/state",     "Full state + episode summary"),
            ("GET", "/render",    "String render"),
            ("GET", "/grade",     "Grader score 0.0–1.0"),
            ("POST","/run_agent", "Run built-in agent"),
            ("GET", "/validate",  "OpenEnv compliance check"),
        ], columns=["Method","Path","Description"]), use_container_width=True, hide_index=True)

    with t2:
        for lvl,col,em in [("easy","#10b981","🟢"),("medium","#f59e0b","🟡"),("hard","#ef4444","🔴")]:
            meta = TASK_REGISTRY[lvl]
            gi   = {"easy":{"Dataset":"HR · 20+ rows · 15% missing · 3 dupes",
                            "Pass":"missing==0 AND duplicates==0",
                            "Score":"0.5/criterion · partial credit · −0.05/step over budget",
                            "Range":"0.75–1.0"},
                    "medium":{"Dataset":"Sales · 120+ rows · 12% missing · outliers · type issues",
                              "Pass":"quality≥85 AND missing==0 AND dupes==0",
                              "Score":"quality(×0.4)+missing(×0.2)+dupes(×0.2)+outliers(×0.1)+types(×0.1)",
                              "Range":"0.50–0.85"},
                    "hard":{"Dataset":"Finance · 350+ rows · 20% missing · sparse cols · heavy outliers",
                            "Pass":"quality≥90 AND missing==0 AND dupes==0 AND outliers==0 AND ≤5% rows removed",
                            "Score":"All medium criteria + sparse col removal + data preservation",
                            "Range":"0.30–0.70"}}[lvl]
            st.markdown(f"""
            <div style="background:var(--surf);border:1px solid {col}28;border-left:4px solid {col};
                 border-radius:var(--rL);padding:1.4rem 1.6rem;margin-bottom:1rem;">
              <div style="display:flex;align-items:center;gap:0.7rem;margin-bottom:0.9rem;">
                <span style="font-size:1.1rem;">{em}</span>
                <span style="font-family:var(--fD);font-size:1.6rem;letter-spacing:2px;color:{col};">{lvl.upper()}</span>
                <span style="font-family:var(--fM);font-size:0.62rem;color:var(--tx3);letter-spacing:2px;">BUDGET: {meta['max_steps']} STEPS</span>
              </div>
            </div>""", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"Property":k,"Value":v} for k,v in gi.items()]),
                         use_container_width=True, hide_index=True)
            st.markdown("<div style='margin-bottom:1rem;'></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style="margin-top:5rem;padding:1.5rem 0;border-top:1px solid rgba(108,71,255,0.14);
     display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem;">
  <div style="font-family:var(--fM);font-size:0.67rem;color:var(--tx3);">
    DATACLEANOPS · OPENENV v2.0 · REAL-WORLD RL ENVIRONMENT
  </div>
  <div style="font-family:var(--fM);font-size:0.67rem;color:var(--tx3);">
    6 ACTIONS · 3 TASKS · 5 METRICS · MULTI-COMPONENT REWARD
  </div>
</div>
""", unsafe_allow_html=True)