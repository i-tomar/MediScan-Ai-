"""
app.py – MediScan AI  |  Premium Streamlit Frontend  (v2.1)

Full feature set:
  • Drag-and-drop image upload with preview
  • Real-time deep learning prediction via /predict
  • AI-generated explanation via /chat
  • X-ray input validation (INVALID rejection)
  • Confidence-based filtering (UNCERTAIN flag)
  • Confidence meter (progress bar + colour coding)
  • Downloadable report
  • Session history (last 5 scans)
  • Logo branding + credit footer
  • Graceful error handling
"""

import io
import os
import json
import time
import base64
import datetime
import textwrap
import pathlib

import requests
import streamlit as st
from PIL import Image

# ── Configuration ─────────────────────────────────────────────────────────────
API_BASE    = "http://127.0.0.1:8000"
PAGE_TITLE  = "MediScan AI – Chest X-ray Analysis"
MAX_HISTORY = 5
LOGO_PATH   = pathlib.Path(__file__).parent.parent / "assets" / "logo.png"

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root palette ── */
:root {
    --bg-primary:    #0a0e1a;
    --bg-card:       #111827;
    --bg-card2:      #1a2236;
    --accent-blue:   #3b82f6;
    --accent-teal:   #06b6d4;
    --accent-green:  #10b981;
    --accent-red:    #ef4444;
    --accent-amber:  #f59e0b;
    --text-primary:  #f1f5f9;
    --text-muted:    #94a3b8;
    --border:        #1e2d45;
    --glow-blue:     rgba(59,130,246,0.15);
    --glow-green:    rgba(16,185,129,0.15);
    --glow-red:      rgba(239,68,68,0.15);
}

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-primary) !important;
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}
[data-testid="stSidebar"] {
    background-color: #0d1424 !important;
    border-right: 1px solid var(--border);
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { display: none; }

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(59,130,246,0.2) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -40px; left: -40px;
    width: 150px; height: 150px;
    background: radial-gradient(circle, rgba(6,182,212,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #60a5fa, #06b6d4, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 8px 0;
    line-height: 1.15;
}
.hero-sub {
    font-size: 1.05rem;
    color: var(--text-muted);
    font-weight: 400;
    margin: 0;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.3);
    color: #93c5fd;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 14px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Cards ── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 20px;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.card:hover { border-color: #2a4a7f; box-shadow: 0 4px 24px rgba(59,130,246,0.08); }
.card-title {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 16px;
}

/* ── Result cards ── */
.result-normal {
    background: linear-gradient(135deg, #052e16, #064e3b);
    border: 1px solid #065f46;
    border-radius: 16px;
    padding: 28px;
    box-shadow: 0 0 30px var(--glow-green);
}
.result-pneumonia {
    background: linear-gradient(135deg, #1c0e0e, #450a0a);
    border: 1px solid #7f1d1d;
    border-radius: 16px;
    padding: 28px;
    box-shadow: 0 0 30px var(--glow-red);
}
.result-label-normal {
    font-size: 2rem;
    font-weight: 700;
    color: #34d399;
    margin: 0;
}
.result-label-pneumonia {
    font-size: 2rem;
    font-weight: 700;
    color: #f87171;
    margin: 0;
}
.result-confidence {
    font-size: 1rem;
    color: var(--text-muted);
    margin-top: 4px;
}
.result-icon { font-size: 3rem; }

/* ── Invalid result card ── */
.result-invalid {
    background: linear-gradient(135deg, #0f0f1a, #1a1a2e);
    border: 1px solid #4b3f6b;
    border-left: 4px solid #7c3aed;
    border-radius: 16px;
    padding: 28px;
    box-shadow: 0 0 30px rgba(124,58,237,0.12);
}
.result-label-invalid {
    font-size: 1.8rem;
    font-weight: 700;
    color: #a78bfa;
    margin: 0;
}

/* ── Uncertain result card ── */
.result-uncertain {
    background: linear-gradient(135deg, #1a1400, #2d2000);
    border: 1px solid #78550a;
    border-left: 4px solid #f59e0b;
    border-radius: 16px;
    padding: 28px;
    box-shadow: 0 0 30px rgba(245,158,11,0.10);
}
.result-label-uncertain {
    font-size: 1.8rem;
    font-weight: 700;
    color: #fbbf24;
    margin: 0;
}

/* ── Validation badge ── */
.badge-valid {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.35);
    color: #34d399; font-size: 0.75rem; font-weight: 600;
    padding: 4px 12px; border-radius: 20px; margin-top: 10px;
}
.badge-invalid {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(124,58,237,0.12); border: 1px solid rgba(124,58,237,0.35);
    color: #a78bfa; font-size: 0.75rem; font-weight: 600;
    padding: 4px 12px; border-radius: 20px; margin-top: 10px;
}
.badge-uncertain {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35);
    color: #fbbf24; font-size: 0.75rem; font-weight: 600;
    padding: 4px 12px; border-radius: 20px; margin-top: 10px;
}

/* ── Credit footer ── */
.credit-footer {
    text-align: center;
    padding: 24px 0 8px;
    font-size: 0.8rem;
    color: #374151;
    border-top: 1px solid var(--border);
    margin-top: 32px;
}

/* ── Confidence bar ── */
.conf-bar-wrap {
    margin-top: 16px;
}
.conf-bar-label {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
}

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.25);
    border-left: 3px solid var(--accent-amber);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 24px;
    font-size: 0.82rem;
    color: #fbbf24;
    line-height: 1.5;
}

/* ── History items ── */
.history-item {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.history-normal  { border-left: 3px solid var(--accent-green); }
.history-pneumonia { border-left: 3px solid var(--accent-red); }
.history-invalid   { border-left: 3px solid #6b7280; }

/* ── Metric pill ── */
.metric-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(59,130,246,0.1);
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 0.85rem;
    color: #93c5fd;
    margin: 4px;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
    margin-left: 8px;
}

/* ── Upload area override ── */
[data-testid="stFileUploader"] {
    border: 2px dashed #1e3a5f !important;
    border-radius: 14px !important;
    background: rgba(59,130,246,0.04) !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-blue) !important;
    background: rgba(59,130,246,0.08) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #0284c7) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 12px 28px !important;
    transition: all 0.25s ease !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 15px rgba(29,78,216,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(29,78,216,0.4) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Download button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #065f46, #0f766e) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(5,150,105,0.3) !important;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(5,150,105,0.4) !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
[data-testid="stExpanderToggleIcon"] { color: var(--accent-blue) !important; }

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--accent-blue) !important; }

/* ── Markdown in explanation ── */
.explanation-box {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px 28px;
}

/* ── Sidebar ── */
.sidebar-stat {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 10px;
    text-align: center;
}
.sidebar-stat-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent-blue);
}
.sidebar-stat-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Progress bar colour override ── */
.stProgress > div > div > div { border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "scan_count" not in st.session_state:
    st.session_state.scan_count = 0


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────
def _check_api() -> bool:
    try:
        r = requests.get(f"{API_BASE}/", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _call_predict(file_bytes: bytes, filename: str) -> dict:
    resp = requests.post(
        f"{API_BASE}/predict",
        files={"file": (filename, file_bytes, "image/jpeg")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def _call_chat(label: str, confidence: float) -> str:
    resp = requests.post(
        f"{API_BASE}/chat",
        json={"label": label, "confidence": confidence},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["explanation"]


def _make_report(label: str, confidence: float, explanation: str, filename: str) -> str:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 64,
        "           MEDISCAN AI  –  CHEST X-RAY ANALYSIS REPORT",
        "=" * 64,
        f"  File      : {filename}",
        f"  Timestamp : {ts}",
        f"  Result    : {label}",
        f"  Confidence: {confidence:.1f}%",
        "=" * 64,
        "",
        "AI-GENERATED EXPLANATION",
        "-" * 64,
        "",
    ]
    # Strip markdown symbols for plain-text report
    clean = explanation.replace("**", "").replace("##", "").replace(">", "")
    for line in clean.splitlines():
        lines.append(textwrap.fill(line.strip(), width=64) if line.strip() else "")
    lines += [
        "",
        "=" * 64,
        "DISCLAIMER: This is an AI-generated report and does NOT",
        "constitute a medical diagnosis. Consult a qualified",
        "healthcare professional for medical advice.",
        "=" * 64,
    ]
    return "\n".join(lines)


def _confidence_colour(conf: float, label: str) -> str:
    if label == "NORMAL":
        return "#10b981" if conf >= 75 else "#f59e0b"
    else:
        return "#ef4444" if conf >= 75 else "#f97316"


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo or emoji fallback
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=160)
    else:
        st.markdown("""
        <div style='text-align:center; margin-bottom:8px;'>
            <div style='font-size:2.5rem;'>🩻</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='text-align:center; margin-bottom:20px;'>
        <div style='font-size:1.05rem; font-weight:700; color:#60a5fa;'>MediScan AI</div>
        <div style='font-size:0.72rem; color:#475569;'>Deep Learning &middot; v2.1</div>
    </div>
    """, unsafe_allow_html=True)

    # API status
    api_ok = _check_api()
    status_col, status_text = ("🟢", "API Online") if api_ok else ("🔴", "API Offline")
    st.markdown(f"""
    <div class='sidebar-stat'>
        <div style='font-size:0.85rem; color:{"#34d399" if api_ok else "#f87171"};'>
            {status_col} {status_text}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Stats
    total = st.session_state.scan_count
    normal_c = sum(1 for h in st.session_state.history if h["label"] == "NORMAL")
    pneumo_c = sum(1 for h in st.session_state.history if h["label"] == "PNEUMONIA")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class='sidebar-stat'>
            <div class='sidebar-stat-value'>{total}</div>
            <div class='sidebar-stat-label'>Scans</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class='sidebar-stat'>
            <div class='sidebar-stat-value' style='color:#34d399;'>{normal_c}</div>
            <div class='sidebar-stat-label'>Normal</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class='sidebar-stat'>
        <div class='sidebar-stat-value' style='color:#f87171;'>{pneumo_c}</div>
        <div class='sidebar-stat-label'>Pneumonia Detected</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # How it works
    st.markdown("**⚙️ How It Works**")
    st.markdown("""
    <div style='font-size:0.82rem; color:#64748b; line-height:1.7;'>
    1️⃣ Upload a chest X-ray image<br>
    2️⃣ CNN model analyses the image<br>
    3️⃣ Result + confidence returned<br>
    4️⃣ AI generates clinical guidance<br>
    5️⃣ Download your full report
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # History
    if st.session_state.history:
        st.markdown("**🕑 Recent Scans**")
        for item in reversed(st.session_state.history[-MAX_HISTORY:]):
            if item["label"] == "NORMAL":
                cls, icon = "history-normal", "🟢"
            elif item["label"] == "PNEUMONIA":
                cls, icon = "history-pneumonia", "🔴"
            else:
                cls, icon = "history-invalid", "⚫"
            conf_str = f"{item['confidence']:.1f}% · " if item["label"] != "INVALID" else ""
            st.markdown(f"""
            <div class='history-item {cls}'>
                {icon}
                <div>
                    <div style='font-weight:600;'>{item['label']}</div>
                    <div style='color:#64748b; font-size:0.75rem;'>{conf_str}{item['time']}</div>
                </div>
            </div>""", unsafe_allow_html=True)

        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.session_state.scan_count = 0
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#374151; text-align:center;'>
        &copy; 2026 MediScan AI &middot; For Research Use Only<br>
        <span style='color:#1f2937;'>Made by Ishan Singh Tomar</span>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────────────────────

# Hero banner with logo
_logo_html = ""
if LOGO_PATH.exists():
    import base64 as _b64
    _logo_bytes = _b64.b64encode(LOGO_PATH.read_bytes()).decode()
    _logo_html = f"""<img src='data:image/png;base64,{_logo_bytes}'
        style='width:72px; height:72px; border-radius:14px;
               object-fit:cover; margin-bottom:12px; display:block; margin:0 auto 12px;'>"""

st.markdown(f"""
<div class='hero-banner'>
    <div class='hero-badge'>🧠 AI-Powered &middot; Deep Learning</div>
    {_logo_html}
    <h1 class='hero-title'>MediScan AI</h1>
    <p class='hero-sub'>Advanced chest X-ray analysis using Convolutional Neural Networks.<br>
    Upload a scan and receive instant AI-driven insights with clinical guidance.</p>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class='disclaimer'>
    ⚕️ <strong>Important Notice:</strong> MediScan AI is an experimental research tool powered by deep learning.
    Results are <strong>NOT a substitute</strong> for professional medical diagnosis, advice, or treatment.
    Always consult a qualified healthcare provider for any health concerns.
</div>
""", unsafe_allow_html=True)

# API offline warning
if not api_ok:
    st.error("⚠️ **Backend API is offline.** Please start the FastAPI server before uploading an image.\n\n"
             "Run: `uvicorn backend.main:app --reload` from the project root.")
    st.stop()

# ── Upload section ────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📤 Upload Chest X-ray</div>", unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drag and drop your X-ray image here, or click to browse",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG, WebP. Max size: 200 MB.",
    label_visibility="collapsed",
)

if uploaded:
    # Preview + metadata
    col_img, col_meta = st.columns([1.2, 1], gap="large")

    with col_img:
        st.markdown("<div class='card-title'>📷 Image Preview</div>", unsafe_allow_html=True)
        img = Image.open(uploaded)
        st.image(img, use_container_width=True, caption=f"{uploaded.name}")

    with col_meta:
        st.markdown("<div class='card-title'>📋 File Information</div>", unsafe_allow_html=True)
        size_kb = len(uploaded.getvalue()) / 1024
        st.markdown(f"""
        <div class='metric-pill'>📁 {uploaded.name}</div>
        <div class='metric-pill'>📐 {img.size[0]} × {img.size[1]} px</div>
        <div class='metric-pill'>💾 {size_kb:.1f} KB</div>
        <div class='metric-pill'>🖼️ {img.mode} · {uploaded.type}</div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        analyse_btn = st.button("🔬 Analyse X-ray", use_container_width=True, type="primary")

    st.markdown("---")

    # ── Analysis flow ─────────────────────────────────────────────────────────
    if analyse_btn:
        # 1. Predict
        with st.spinner("Running X-ray validation and deep learning inference ..."):
            try:
                result     = _call_predict(uploaded.getvalue(), uploaded.name)
                label      = result["label"]
                confidence = result["confidence"]
                message    = result.get("message", "")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to backend. Is the FastAPI server running?")
                st.stop()
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.stop()

        # Save to session state (record INVALID scans too)
        st.session_state.scan_count += 1
        ts_str = datetime.datetime.now().strftime("%H:%M")
        st.session_state.history.append(
            {"label": label, "confidence": confidence, "time": ts_str}
        )
        if len(st.session_state.history) > MAX_HISTORY:
            st.session_state.history.pop(0)

        # ── INVALID: not a chest X-ray ─────────────────────────────────────
        if label == "INVALID":
            st.markdown(f"""
            <div class='result-invalid'>
                <div style='display:flex; align-items:center; gap:20px;'>
                    <div class='result-icon'>🚫</div>
                    <div>
                        <div style='font-size:0.8rem; color:#94a3b8; text-transform:uppercase;
                                    letter-spacing:0.1em; margin-bottom:4px;'>Validation Result</div>
                        <div class='result-label-invalid'>Invalid Image</div>
                        <div style='font-size:0.9rem; color:#94a3b8; margin-top:6px;'>
                            {message}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>🤖 AI Guidance</div>", unsafe_allow_html=True)

            with st.spinner("Generating upload guidance ..."):
                try:
                    explanation = _call_chat("INVALID", 0.0)
                except Exception as exc:
                    explanation = f"_Guidance unavailable: {exc}_"
            st.markdown(explanation)
            st.stop()  # skip confidence bar, download report for invalid

        # ── UNCERTAIN: low confidence ──────────────────────────────────────
        if label == "UNCERTAIN":
            st.markdown(f"""
            <div class='result-uncertain'>
                <div style='display:flex; align-items:center; gap:20px;'>
                    <div class='result-icon'>⚠️</div>
                    <div>
                        <div style='font-size:0.8rem; color:#94a3b8; text-transform:uppercase;
                                    letter-spacing:0.1em; margin-bottom:4px;'>Confidence Warning</div>
                        <div class='result-label-uncertain'>Uncertain Result</div>
                        <div style='font-size:0.9rem; color:#94a3b8; margin-top:6px;'>
                            {message}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Show the raw confidence score even though it is below threshold
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>📊 Raw Confidence Score</div>", unsafe_allow_html=True)
            st.progress(int(confidence), text=f"⚠️ UNCERTAIN — {confidence:.1f}% (below 70% threshold)")
            st.caption("This score is below the reliability threshold. Do not use this result for medical decisions.")

            st.markdown("---")
            st.markdown("<div class='section-header'>🤖 AI Guidance</div>", unsafe_allow_html=True)
            with st.spinner("Generating guidance ..."):
                try:
                    explanation = _call_chat("UNCERTAIN", confidence)
                except Exception as exc:
                    explanation = f"_Guidance unavailable: {exc}_"
            st.markdown(explanation)
            st.stop()  # skip download report for uncertain

        # ── VALID: show result card ────────────────────────────────────────
        is_normal = label == "NORMAL"
        result_class = "result-normal" if is_normal else "result-pneumonia"
        label_class  = "result-label-normal" if is_normal else "result-label-pneumonia"
        icon         = "✅" if is_normal else "⚠️"
        icon_big     = "🫁" if is_normal else "🦠"
        colour       = _confidence_colour(confidence, label)

        st.markdown(f"""
        <div class='{result_class}'>
            <div style='display:flex; align-items:center; gap:20px;'>
                <div class='result-icon'>{icon_big}</div>
                <div>
                    <div style='font-size:0.8rem; color:#94a3b8; text-transform:uppercase;
                                letter-spacing:0.1em; margin-bottom:4px;'>Analysis Result</div>
                    <div class='{label_class}'>{icon} {label}</div>
                    <div class='result-confidence'>Model confidence: <strong style='color:{colour};'>{confidence:.1f}%</strong></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>📊 Confidence Meter</div>", unsafe_allow_html=True)
        st.progress(int(confidence), text=f"{'🟢' if is_normal else '🔴'} {label} — {confidence:.1f}% confidence")

        certainty = "High" if confidence >= 75 else "Moderate" if confidence >= 50 else "Low"
        st.caption(f"Certainty level: **{certainty}**  |  {'Results are reliable.' if confidence >= 75 else 'Professional review strongly recommended.'}")

        st.markdown("---")

        # 3. AI Explanation
        st.markdown("<div class='section-header'>🤖 AI Medical Guidance</div>", unsafe_allow_html=True)

        with st.spinner("Generating clinical explanation ..."):
            try:
                explanation = _call_chat(label, confidence)
            except Exception as exc:
                explanation = f"_Explanation unavailable: {exc}_"

        st.markdown(explanation)

        st.markdown("---")

        # 4. Download report
        st.markdown("<div class='section-header'>📥 Download Report</div>", unsafe_allow_html=True)
        report_text = _make_report(label, confidence, explanation, uploaded.name)
        ts_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="Download Full Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name=f"mediscan_report_{ts_file}.txt",
            mime="text/plain",
            use_container_width=True,
        )

# ── No file uploaded ──────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style='text-align:center; padding:60px 20px; color:#374151;'>
        <div style='font-size:4rem; margin-bottom:16px;'>🩻</div>
        <div style='font-size:1.1rem; color:#4b5563; font-weight:500;'>
            Upload a chest X-ray image to get started
        </div>
        <div style='font-size:0.85rem; color:#374151; margin-top:8px;'>
            Supports JPEG, PNG, and WebP formats
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feature pills
    st.markdown("""
    <div style='display:flex; flex-wrap:wrap; justify-content:center; gap:10px; margin-top:16px;'>
        <div class='metric-pill'>🧠 Deep CNN Model</div>
        <div class='metric-pill'>⚡ Real-time Inference</div>
        <div class='metric-pill'>📊 Confidence Scoring</div>
        <div class='metric-pill'>🤖 AI Explanation</div>
        <div class='metric-pill'>📥 Report Download</div>
        <div class='metric-pill'>🕑 Session History</div>
    </div>
    """, unsafe_allow_html=True)

# ── Credit footer (always visible at bottom of main area) ─────────────────────
st.markdown("""
<div class='credit-footer'>
    Made with ❤️ by <strong style='color:#60a5fa;'>Ishan Singh Tomar</strong>
    &nbsp;·&nbsp; MediScan AI v2.1
    &nbsp;·&nbsp; <span style='color:#374151;'>For Research Use Only</span>
</div>
""", unsafe_allow_html=True)
