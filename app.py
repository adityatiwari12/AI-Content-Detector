"""
app.py — AI Content Detection Platform
A polished, production-ready Streamlit application.
"""

import streamlit as st
from PIL import Image
import time

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Content Detector",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ─── Premium CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ══════════════════════════════════════════════════
       GLOBAL
       ══════════════════════════════════════════════════ */
    :root {
        --bg-primary: #08090d;
        --bg-secondary: #10121a;
        --bg-card: rgba(16, 18, 28, 0.75);
        --bg-card-hover: rgba(20, 22, 35, 0.85);
        --border-subtle: rgba(99, 102, 241, 0.10);
        --border-hover: rgba(99, 102, 241, 0.25);
        --border-active: rgba(99, 102, 241, 0.40);
        --accent: #6366f1;
        --accent-light: #818cf8;
        --accent-glow: rgba(99, 102, 241, 0.15);
        --text-primary: #f0f2f8;
        --text-secondary: #8890a4;
        --text-muted: #555b6e;
        --success: #22c55e;
        --success-bg: rgba(34, 197, 94, 0.08);
        --danger: #ef4444;
        --danger-bg: rgba(239, 68, 68, 0.08);
        --radius-sm: 10px;
        --radius-md: 16px;
        --radius-lg: 22px;
        --radius-xl: 28px;
        --shadow-card: 0 4px 24px rgba(0,0,0,0.25), 0 1px 4px rgba(0,0,0,0.15);
        --shadow-glow: 0 0 40px rgba(99,102,241,0.08);
        --transition: 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    }

    *, *::before, *::after { box-sizing: border-box; }

    .stApp {
        background: var(--bg-primary) !important;
        font-family: 'Inter', -apple-system, sans-serif !important;
        color: var(--text-primary);
    }

    /* Hide Streamlit chrome */
    #MainMenu, footer, header,
    .stDeployButton,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] { display: none !important; visibility: hidden !important; }

    /* Kill default block spacing */
    .block-container {
        padding: 2rem 1rem 4rem !important;
        max-width: 720px !important;
    }

    /* ══════════════════════════════════════════════════
       HERO
       ══════════════════════════════════════════════════ */
    .hero {
        text-align: center;
        padding: 3rem 0 2.5rem;
        position: relative;
    }
    .hero::before {
        content: '';
        position: absolute;
        inset: -60px 0 0;
        background: radial-gradient(ellipse 600px 350px at 50% 0%, var(--accent-glow), transparent 70%);
        pointer-events: none;
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 50px;
        background: var(--accent-glow);
        border: 1px solid var(--border-subtle);
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--accent-light);
        letter-spacing: 0.8px;
        text-transform: uppercase;
        margin-bottom: 1.2rem;
    }
    .hero h1 {
        font-size: 2.6rem;
        font-weight: 900;
        letter-spacing: -1.8px;
        line-height: 1.1;
        background: linear-gradient(135deg, #e0e4ff 0%, var(--accent-light) 40%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0 0 0.6rem;
    }
    .hero p {
        font-size: 1rem;
        color: var(--text-secondary);
        font-weight: 400;
        margin: 0;
        line-height: 1.5;
    }

    /* ══════════════════════════════════════════════════
       SEGMENTED TABS
       ══════════════════════════════════════════════════ */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0 !important;
        background: var(--bg-card) !important;
        border-radius: var(--radius-md) !important;
        padding: 5px !important;
        border: 1px solid var(--border-subtle) !important;
        backdrop-filter: blur(12px);
        margin: 0 auto 2rem !important;
        justify-content: center !important;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 1 !important;
        border-radius: var(--radius-sm) !important;
        padding: 12px 28px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: var(--text-secondary) !important;
        background: transparent !important;
        border: none !important;
        transition: var(--transition) !important;
        justify-content: center !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary) !important;
        background: rgba(99, 102, 241, 0.06) !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99,102,241,0.18), rgba(139,92,246,0.12)) !important;
        color: var(--text-primary) !important;
        box-shadow: 0 2px 12px rgba(99,102,241,0.12) !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] { display: none !important; }

    /* ══════════════════════════════════════════════════
       CARDS
       ══════════════════════════════════════════════════ */
    .card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-lg);
        padding: 2rem;
        backdrop-filter: blur(20px);
        box-shadow: var(--shadow-card);
        transition: border-color var(--transition);
    }
    .card:hover { border-color: var(--border-hover); }
    .card-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: var(--text-muted);
        margin-bottom: 1.2rem;
    }

    /* ══════════════════════════════════════════════════
       DROP ZONE
       ══════════════════════════════════════════════════ */
    .drop-zone {
        border: 2px dashed var(--border-subtle);
        border-radius: var(--radius-lg);
        padding: 3rem 2rem;
        text-align: center;
        transition: var(--transition);
        cursor: pointer;
        background: rgba(99,102,241,0.02);
    }
    .drop-zone:hover {
        border-color: var(--border-active);
        background: rgba(99,102,241,0.04);
    }
    .drop-icon {
        font-size: 2.4rem;
        margin-bottom: 0.8rem;
        opacity: 0.7;
    }
    .drop-text {
        font-size: 0.95rem;
        color: var(--text-secondary);
        margin-bottom: 0.4rem;
    }
    .drop-hint {
        font-size: 0.78rem;
        color: var(--text-muted);
    }

    /* File uploader override */
    .stFileUploader > div {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
    }
    .stFileUploader label { display: none !important; }

    /* ══════════════════════════════════════════════════
       TEXTAREA
       ══════════════════════════════════════════════════ */
    .stTextArea textarea {
        background: rgba(16, 18, 28, 0.6) !important;
        border: 1.5px solid var(--border-subtle) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.92rem !important;
        padding: 18px !important;
        line-height: 1.65 !important;
        transition: var(--transition);
        min-height: 200px !important;
    }
    .stTextArea textarea:focus {
        border-color: var(--border-active) !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.08) !important;
    }
    .stTextArea textarea::placeholder {
        color: var(--text-muted) !important;
    }

    /* ══════════════════════════════════════════════════
       PRIMARY BUTTON
       ══════════════════════════════════════════════════ */
    .stButton > button {
        width: 100% !important;
        background: linear-gradient(135deg, var(--accent), #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: var(--radius-md) !important;
        padding: 16px 32px !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.2px;
        transition: all var(--transition) !important;
        box-shadow: 0 4px 20px rgba(99,102,241,0.25) !important;
        cursor: pointer !important;
        position: relative;
        overflow: hidden;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 30px rgba(99,102,241,0.35) !important;
        filter: brightness(1.05);
    }
    .stButton > button:active {
        transform: translateY(0) !important;
        filter: brightness(0.97);
    }

    /* ══════════════════════════════════════════════════
       RESULT CARD
       ══════════════════════════════════════════════════ */
    .result-card {
        border-radius: var(--radius-lg);
        padding: 2rem;
        backdrop-filter: blur(16px);
        box-shadow: var(--shadow-card);
        animation: resultSlide 0.4s ease-out;
        margin-bottom: 1rem;
    }
    .result-ai {
        background: linear-gradient(135deg, var(--danger-bg), rgba(220,38,38,0.03));
        border: 1px solid rgba(239,68,68,0.18);
    }
    .result-human {
        background: linear-gradient(135deg, var(--success-bg), rgba(22,163,74,0.03));
        border: 1px solid rgba(34,197,94,0.18);
    }

    /* Result header */
    .result-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.4rem;
    }
    .result-verdict {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .result-icon {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.3rem;
    }
    .icon-ai { background: rgba(239,68,68,0.12); }
    .icon-human { background: rgba(34,197,94,0.12); }
    .result-label {
        font-size: 1.1rem;
        font-weight: 800;
        letter-spacing: -0.3px;
    }
    .label-ai { color: #f87171; }
    .label-human { color: #4ade80; }
    .result-sublabel {
        font-size: 0.75rem;
        color: var(--text-muted);
        font-weight: 500;
    }

    /* Confidence pill */
    .conf-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 6px 14px;
        border-radius: 50px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .conf-high {
        background: rgba(34,197,94,0.10);
        color: #4ade80;
        border: 1px solid rgba(34,197,94,0.20);
    }
    .conf-med {
        background: rgba(250,204,21,0.10);
        color: #fbbf24;
        border: 1px solid rgba(250,204,21,0.20);
    }
    .conf-low {
        background: rgba(239,68,68,0.10);
        color: #f87171;
        border: 1px solid rgba(239,68,68,0.20);
    }

    /* Probability row */
    .prob-row {
        margin: 0.9rem 0;
    }
    .prob-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: var(--text-secondary);
        font-weight: 500;
        margin-bottom: 5px;
    }
    .prob-track {
        height: 6px;
        background: rgba(255,255,255,0.04);
        border-radius: 50px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 50px;
        transition: width 0.8s ease-out;
    }
    .fill-ai { background: linear-gradient(90deg, #dc2626, #f87171); }
    .fill-human { background: linear-gradient(90deg, #16a34a, #4ade80); }

    /* ══════════════════════════════════════════════════
       EXPLANATION CARD
       ══════════════════════════════════════════════════ */
    .explain-card {
        background: rgba(10, 12, 20, 0.5);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-md);
        padding: 1.4rem 1.6rem;
        margin-top: 0.8rem;
        animation: resultSlide 0.5s ease-out;
    }
    .explain-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: var(--text-muted);
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    /* ══════════════════════════════════════════════════
       STATS GRID
       ══════════════════════════════════════════════════ */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.7rem;
        margin-top: 1rem;
        animation: resultSlide 0.6s ease-out;
    }
    .stat {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 1rem 0.6rem;
        text-align: center;
    }
    .stat-val {
        font-size: 1.2rem;
        font-weight: 800;
        color: var(--accent-light);
        line-height: 1;
    }
    .stat-lbl {
        font-size: 0.65rem;
        color: var(--text-muted);
        margin-top: 5px;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-weight: 600;
    }

    /* ══════════════════════════════════════════════════
       MODEL INFO
       ══════════════════════════════════════════════════ */
    .model-info {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.6rem;
        margin-top: 1.5rem;
        padding: 10px 0;
    }
    .model-chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 5px 12px;
        border-radius: 50px;
        font-size: 0.7rem;
        font-weight: 600;
        color: var(--text-muted);
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
    }

    /* ══════════════════════════════════════════════════
       DIVIDER
       ══════════════════════════════════════════════════ */
    .divider {
        height: 1px;
        background: var(--border-subtle);
        margin: 1.5rem 0;
    }

    /* ══════════════════════════════════════════════════
       IMAGE PREVIEW
       ══════════════════════════════════════════════════ */
    .img-preview {
        border-radius: var(--radius-md);
        overflow: hidden;
        border: 1px solid var(--border-subtle);
        margin: 1rem 0;
    }
    .stImage > img {
        border-radius: var(--radius-md) !important;
    }

    /* ══════════════════════════════════════════════════
       CHAR COUNTER
       ══════════════════════════════════════════════════ */
    .char-counter {
        text-align: right;
        font-size: 0.75rem;
        font-weight: 500;
        margin-top: 6px;
    }

    /* ══════════════════════════════════════════════════
       SPINNER
       ══════════════════════════════════════════════════ */
    .stSpinner > div { color: var(--accent-light) !important; }

    /* ══════════════════════════════════════════════════
       FOOTER
       ══════════════════════════════════════════════════ */
    .footer {
        text-align: center;
        padding: 2.5rem 0 1rem;
        border-top: 1px solid var(--border-subtle);
        margin-top: 3rem;
    }
    .footer-text {
        font-size: 0.72rem;
        color: var(--text-muted);
        font-weight: 500;
    }

    /* ══════════════════════════════════════════════════
       ANIMATIONS
       ══════════════════════════════════════════════════ */
    @keyframes resultSlide {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)


# ─── Hero ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">
        <span>&#9889;</span> AI-POWERED DETECTION
    </div>
    <h1>AI Content Detector</h1>
    <p>Upload an image or paste text to detect if it's AI-generated</p>
</div>
""", unsafe_allow_html=True)


# ─── Helpers ────────────────────────────────────────────────────────────────
def confidence_pill(conf: float) -> str:
    pct = conf * 100
    if pct >= 85:
        return f'<div class="conf-pill conf-high">{pct:.1f}%</div>'
    elif pct >= 60:
        return f'<div class="conf-pill conf-med">{pct:.1f}%</div>'
    return f'<div class="conf-pill conf-low">{pct:.1f}%</div>'


def prob_bars(probs: dict) -> str:
    ai = probs.get("AI Generated", 0) * 100
    human = probs.get("Real / Human", probs.get("Human Written", 0)) * 100
    return f"""
    <div class="prob-row">
        <div class="prob-meta"><span>AI Generated</span><span>{ai:.1f}%</span></div>
        <div class="prob-track"><div class="prob-fill fill-ai" style="width:{ai}%"></div></div>
    </div>
    <div class="prob-row">
        <div class="prob-meta"><span>Human / Real</span><span>{human:.1f}%</span></div>
        <div class="prob-track"><div class="prob-fill fill-human" style="width:{human}%"></div></div>
    </div>
    """


def render_result(result: dict):
    is_ai = "AI" in result["label"]
    card_cls = "result-ai" if is_ai else "result-human"
    icon_cls = "icon-ai" if is_ai else "icon-human"
    label_cls = "label-ai" if is_ai else "label-human"
    icon = "&#129302;" if is_ai else "&#9989;"
    sublabel = "Likely machine-generated content" if is_ai else "Likely authentic human content"

    st.markdown(f"""
    <div class="result-card {card_cls}">
        <div class="result-header">
            <div class="result-verdict">
                <div class="result-icon {icon_cls}">{icon}</div>
                <div>
                    <div class="result-label {label_cls}">{result['label']}</div>
                    <div class="result-sublabel">{sublabel}</div>
                </div>
            </div>
            {confidence_pill(result['confidence'])}
        </div>
        {prob_bars(result['probabilities'])}
    </div>
    """, unsafe_allow_html=True)

    # Explanation
    st.markdown('<div class="explain-card"><div class="explain-title">&#129504; Analysis Explanation</div></div>',
                unsafe_allow_html=True)
    st.markdown(result['summary'])

    # Feature stats for text
    if "features" in result:
        f = result["features"]
        st.markdown(f"""
        <div class="stats-grid">
            <div class="stat"><div class="stat-val">{f['word_count']}</div><div class="stat-lbl">Words</div></div>
            <div class="stat"><div class="stat-val">{f['sentence_count']}</div><div class="stat-lbl">Sentences</div></div>
            <div class="stat"><div class="stat-val">{f['vocabulary_richness']:.3f}</div><div class="stat-lbl">Vocab Richness</div></div>
            <div class="stat"><div class="stat-val">{f['avg_sentence_length']}</div><div class="stat-lbl">Avg Sent Len</div></div>
        </div>
        """, unsafe_allow_html=True)


# ─── Tabs ───────────────────────────────────────────────────────────────────
tab_img, tab_txt = st.tabs(["  Image Detection  ", "  Text Detection  "])

# ═══════════════════ IMAGE TAB ═══════════════════
with tab_img:
    st.markdown('<div class="card"><div class="card-title">Upload Image</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "upload_img",
        type=["jpg", "jpeg", "png"],
        key="img_up",
        label_visibility="collapsed"
    )

    if not uploaded:
        st.markdown("""
        <div class="drop-zone">
            <div class="drop-icon">&#128444;&#65039;</div>
            <div class="drop-text">Drag & drop an image here</div>
            <div class="drop-hint">Supports JPG, PNG — up to 10 MB</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        image = Image.open(uploaded)
        st.image(image, width="stretch")

    st.markdown("</div>", unsafe_allow_html=True)

    analyze_img = st.button("Analyze Image", key="btn_img")

    if analyze_img:
        if not uploaded:
            st.warning("Please upload an image first.")
        else:
            with st.spinner("Analyzing image..."):
                from inference import classify_image
                img = Image.open(uploaded)
                result = classify_image(img)
            render_result(result)

            st.markdown("""
            <div class="model-info">
                <div class="model-chip">&#9881; MobileNetV3-Small</div>
                <div class="model-chip">&#128202; rhythmghai dataset</div>
                <div class="model-chip">&#127919; 97.5% accuracy</div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════ TEXT TAB ═══════════════════
with tab_txt:
    st.markdown('<div class="card"><div class="card-title">Paste Text</div>', unsafe_allow_html=True)

    input_text = st.text_area(
        "text_input",
        height=220,
        placeholder="Paste an article, essay, or paragraph here for analysis...\n\nMinimum 50 characters required for accurate detection.",
        key="txt_in",
        label_visibility="collapsed"
    )

    char_ct = len(input_text) if input_text else 0
    if char_ct > 0:
        clr = "var(--success)" if char_ct >= 50 else "var(--danger)"
        st.markdown(f'<div class="char-counter" style="color:{clr}">{char_ct} characters</div>',
                    unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    analyze_txt = st.button("Analyze Text", key="btn_txt")

    if analyze_txt:
        if not input_text or len(input_text.strip()) < 50:
            st.warning("Please enter at least 50 characters.")
        else:
            with st.spinner("Running linguistic analysis..."):
                from inference import classify_text
                result = classify_text(input_text.strip())
            render_result(result)

            st.markdown("""
            <div class="model-info">
                <div class="model-chip">&#9881; TF-IDF + Logistic Regression</div>
                <div class="model-chip">&#128202; 10.7k samples trained</div>
                <div class="model-chip">&#127919; 99.9% accuracy</div>
            </div>
            """, unsafe_allow_html=True)


# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <div class="footer-text">
        AI Content Detector &middot; MobileNetV3 + TF-IDF Pipeline &middot; Groq-powered explanations
    </div>
</div>
""", unsafe_allow_html=True)
