"""
Brevora: Intelligent Meeting Summarization & NLP Insights System
Final Year Capstone Project - Multimodal NLP and Speech Processing Platform
"""
import sys
import os
import re
from pathlib import Path
import time
import pandas as pd
import altair as alt
import streamlit as st

# Setup project path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.config import (
    SAMPLE_MEETINGS_DIR, EXPORT_DIR, TEMP_DIR,
    WHISPER_MODELS, DEFAULT_WHISPER_MODEL,
    DEFAULT_EXTRACTIVE_RATIO, SUPPORTED_AUDIO_EXTENSIONS
)
from src.asr.transcriber import WhisperTranscriber
from src.asr.diarizer import SpeakerDiarizer
from src.nlp.dialogue_summarizer import DialogueMeetingSummarizer
from src.nlp.textrank import TextRankSummarizer
from src.nlp.abstractive import TransformerSummarizer
from src.nlp.llm_summarizer import LLMMeetingSummarizer
from src.nlp.action_extractor import ActionItemExtractor
from src.nlp.sentiment import MeetingSentimentAnalyzer
from src.nlp.keywords import KeywordExtractor
from src.evaluation.metrics import SummaryEvaluator
from src.export.report_generator import MeetingReportGenerator

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Brevora | AI Meeting Summarizer & Insights",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Spesial Sounds™ Audio Brand & Neural Intelligence UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Archivo+Black&family=Poppins:wght@400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Reset & Base Typography */
    html, body, [class*="css"], [data-testid="stAppViewContainer"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #0D0D0D !important;
        color: #EDEDED !important;
        letter-spacing: -0.01em;
    }
    
    /* Headings in bold condensed grotesk ALL CAPS */
    h1, h2, h3, .display-header {
        font-family: 'Archivo Black', 'Poppins', sans-serif !important;
        text-transform: uppercase !important;
        letter-spacing: -0.02em !important;
    }
    
    [data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    /* Sidebar Deep Dark Matte with Orange Accents */
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        background-color: #121214 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    [data-testid="stSidebar"] h1 {
        color: #FFFFFF !important;
        font-family: 'Archivo Black', 'Poppins', sans-serif !important;
        font-size: 1.35rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.01em !important;
        line-height: 1.25 !important;
        margin-bottom: 2px !important;
        white-space: normal !important;
        word-break: normal !important;
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.02em !important;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {
        color: #9A9A9A !important;
    }

    /* Top Hero Header - Responsive Multimodal Intelligence */
    .hero-container {
        background: linear-gradient(135deg, #141416 0%, #1A1A1E 55%, #23120B 100%);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        color: #FFFFFF;
        box-shadow: 0 16px 40px -15px rgba(0, 0, 0, 0.8), 0 0 25px rgba(255, 90, 31, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 18px;
        border: 1px solid rgba(255, 90, 31, 0.22);
        position: relative;
        overflow: hidden;
    }
    .hero-container::before {
        content: "";
        position: absolute;
        top: -60px;
        right: -60px;
        width: 240px;
        height: 240px;
        background: radial-gradient(circle, rgba(255, 90, 31, 0.2) 0%, rgba(255, 212, 0, 0.05) 50%, rgba(0, 0, 0, 0) 70%);
        pointer-events: none;
    }
    .hero-title {
        font-family: 'Archivo Black', 'Poppins', sans-serif !important;
        font-size: clamp(1.4rem, 2.2vw, 2.1rem) !important;
        font-weight: 900 !important;
        letter-spacing: -0.02em !important;
        line-height: 1.2 !important;
        margin: 0 0 6px 0 !important;
        color: #FFFFFF !important;
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: baseline !important;
        column-gap: 10px !important;
        row-gap: 4px !important;
        word-break: normal !important;
        overflow-wrap: normal !important;
        text-transform: uppercase !important;
    }
    .hero-title span {
        white-space: nowrap !important;
        word-break: keep-all !important;
        display: inline-block !important;
    }
    .hero-subtitle {
        font-size: 0.90rem;
        color: #949494;
        line-height: 1.55;
        max-width: 720px;
        font-weight: 400;
        margin-top: 6px;
    }
    .hero-badge {
        background: rgba(255, 90, 31, 0.15);
        border: 1px solid #FF5A1F;
        color: #FF5A1F;
        font-family: 'Archivo Black', 'Poppins', sans-serif;
        font-size: 0.70rem;
        padding: 4px 12px;
        border-radius: 9999px;
        display: inline-block;
        margin-bottom: 8px;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    /* Asymmetric Lifted KPI Summary Cards with Corner Arrow ↗ */
    .kpi-grid-card {
        background: #151515;
        border-radius: 14px;
        padding: 20px 22px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.2s ease, box-shadow 0.2s ease;
        position: relative;
    }
    .kpi-grid-card:hover {
        transform: translateY(-3px);
        border-color: #FF5A1F;
        box-shadow: 0 10px 28px -4px rgba(0, 0, 0, 0.7), 0 0 20px rgba(255, 90, 31, 0.2);
    }
    .kpi-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }
    .kpi-title {
        font-family: 'Poppins', sans-serif;
        font-size: 0.75rem;
        font-weight: 700;
        color: #9A9A9A;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .kpi-arrow {
        color: #FF5A1F;
        font-size: 1.05rem;
        font-weight: 700;
        transition: transform 0.15s ease;
    }
    .kpi-grid-card:hover .kpi-arrow {
        transform: translate(2px, -2px);
    }
    .kpi-val {
        font-family: 'Archivo Black', 'Poppins', sans-serif;
        font-size: 1.85rem;
        font-weight: 900;
        color: #FFFFFF;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .kpi-meta {
        font-size: 0.8rem;
        color: #8A8A8A;
        margin-top: 6px;
        font-weight: 400;
    }

    /* Speaker Badges (Minimalist Neon-Subtle Pills) */
    .spk-badge-male {
        background: rgba(56, 189, 248, 0.1);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.78rem;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .spk-badge-female {
        background: rgba(192, 132, 252, 0.1);
        color: #C084FC;
        border: 1px solid rgba(192, 132, 252, 0.3);
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.78rem;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .spk-badge-general {
        background: #1C1C1F;
        color: #D1D5DB;
        border: 1px solid rgba(255, 255, 255, 0.12);
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.78rem;
    }

    /* Dialogue Timeline Chat Bubble (Dark Mode) */
    .chat-bubble-card {
        background: #151515;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        transition: border-color 0.15s ease;
    }
    .chat-bubble-card:hover {
        border-color: rgba(255, 90, 31, 0.3);
    }
    .chat-bubble-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }
    .chat-bubble-timestamp {
        font-size: 0.75rem;
        color: #71717A;
        font-family: monospace;
    }
    .chat-bubble-content {
        font-size: 0.95rem;
        color: #E2E8F0;
        line-height: 1.65;
        font-weight: 400;
    }

    /* Hero Executive Summary Box (Frosted Glass with Orange-Red Accent) */
    .hero-summary-box {
        background: #151515;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 5px solid #FF5A1F;
        border-radius: 14px;
        padding: 26px 30px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5), 0 0 20px rgba(255, 90, 31, 0.08);
    }
    .hero-summary-title {
        font-family: 'Archivo Black', 'Poppins', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        letter-spacing: -0.01em;
        text-transform: uppercase;
    }
    .hero-summary-body {
        font-size: 1.02rem;
        line-height: 1.85;
        color: #D4D4D8;
        white-space: pre-line;
        font-weight: 400;
    }

    /* Two-column Feature Cards */
    .detail-section-card {
        background: #151515;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 22px 24px;
        height: 100%;
        box-shadow: 0 4px 16px rgba(0,0,0,0.35);
    }
    .detail-section-header {
        font-family: 'Poppins', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }
    .detail-section-card li {
        color: #C0C0C5 !important;
        line-height: 1.65;
    }

    /* Action Progress Bar */
    .progress-track-wrapper {
        background: #1E1E22;
        border-radius: 9999px;
        height: 8px;
        overflow: hidden;
        margin: 10px 0 16px 0;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .progress-fill-bar {
        background: linear-gradient(90deg, #FF5A1F 0%, #FFD400 100%);
        height: 100%;
        border-radius: 9999px;
    }

    /* Export Tiles - Lifted Dark Surfaces */
    .export-tile {
        background: #151515;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 26px 20px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.35);
        transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.2s ease;
    }
    .export-tile:hover {
        transform: translateY(-3px);
        border-color: #FF5A1F;
        box-shadow: 0 12px 28px rgba(0,0,0,0.6), 0 0 18px rgba(255, 90, 31, 0.2);
    }
    .export-icon {
        font-size: 2.3rem;
        margin-bottom: 12px;
    }
    .export-name {
        font-family: 'Poppins', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        color: #FFFFFF;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }
    .export-desc {
        font-size: 0.8rem;
        color: #8A8A8A;
        margin: 6px 0 16px 0;
        line-height: 1.5;
    }

    /* Priority Pills */
    .priority-pill-high {
        background: rgba(255, 90, 31, 0.18);
        color: #FF5A1F;
        border: 1px solid #FF5A1F;
        font-weight: 700;
        font-size: 0.72rem;
        padding: 3px 10px;
        border-radius: 9999px;
        text-transform: uppercase;
    }
    .priority-pill-med {
        background: rgba(255, 212, 0, 0.15);
        color: #FFD400;
        border: 1px solid rgba(255, 212, 0, 0.5);
        font-weight: 700;
        font-size: 0.72rem;
        padding: 3px 10px;
        border-radius: 9999px;
        text-transform: uppercase;
    }
    .priority-pill-low {
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        font-weight: 700;
        font-size: 0.72rem;
        padding: 3px 10px;
        border-radius: 9999px;
        text-transform: uppercase;
    }

    /* Streamlit Interactive Components Restyling */
    /* Tabs as High-Energy Segmented Pill Navigation */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #151515 !important;
        border-radius: 9999px !important;
        padding: 6px !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        gap: 8px !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9999px !important;
        color: #9A9A9A !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 8px 22px !important;
        border: none !important;
        background-color: transparent !important;
        transition: all 0.15s ease !important;
        font-family: 'Poppins', sans-serif !important;
        letter-spacing: 0.01em !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #FFD400 !important;
        background-color: rgba(255, 255, 255, 0.04) !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FF5A1F !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        box-shadow: 0 4px 16px rgba(255, 90, 31, 0.45) !important;
        border: none !important;
    }

    /* Buttons: Bold Orange-Red Pill for Primary, Sleek Dark for Secondary */
    button[kind="primary"], .stButton > button[kind="primary"] {
        background: #FF5A1F !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 9999px !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 18px rgba(255, 90, 31, 0.4) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease !important;
    }
    button[kind="primary"]:hover, .stButton > button[kind="primary"]:hover {
        background: #E04810 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 26px rgba(255, 90, 31, 0.6) !important;
        border-color: #FFD400 !important;
    }
    button[kind="secondary"], .stButton > button:not([kind="primary"]) {
        background: #18181A !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 9999px !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 600 !important;
        padding: 9px 20px !important;
        transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
    }
    button[kind="secondary"]:hover, .stButton > button:not([kind="primary"]):hover {
        background: #202024 !important;
        border-color: #FF5A1F !important;
        color: #FFFFFF !important;
    }

    /* Inputs, Textareas, Selectboxes */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > div {
        background-color: #141416 !important;
        color: #EDEDED !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        font-size: 0.92rem !important;
    }
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: #FF5A1F !important;
        box-shadow: 0 0 0 1px #FF5A1F !important;
    }
    
    /* Radio Pill Buttons */
    .stRadio [role="radiogroup"] {
        background: #141416;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 6px 14px;
        gap: 16px;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background-color: #151515 !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] details summary {
        color: #E2E8F0 !important;
        font-weight: 700 !important;
        font-family: 'Poppins', sans-serif !important;
    }

    /* Dataframe Table Dark Theme */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
        background-color: #151515 !important;
    }

    /* Hide default Streamlit decoration line */
    header[data-testid="stHeader"] {
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# State Initialization
# ---------------------------------------------------------
if "transcript" not in st.session_state:
    st.session_state["transcript"] = ""
if "timestamped_text" not in st.session_state:
    st.session_state["timestamped_text"] = ""
if "meeting_title" not in st.session_state:
    st.session_state["meeting_title"] = "Sprint 14 Architecture Sync"
if "extractive_summary" not in st.session_state:
    st.session_state["extractive_summary"] = ""
if "textrank_summary" not in st.session_state:
    st.session_state["textrank_summary"] = ""
if "abstractive_summary" not in st.session_state:
    st.session_state["abstractive_summary"] = ""
if "llm_summary_data" not in st.session_state:
    st.session_state["llm_summary_data"] = {}
if "action_items" not in st.session_state:
    st.session_state["action_items"] = []
if "sentiment_data" not in st.session_state:
    st.session_state["sentiment_data"] = None
if "keywords_data" not in st.session_state:
    st.session_state["keywords_data"] = []
if "evaluation_df" not in st.session_state:
    st.session_state["evaluation_df"] = None
if "diarization_data" not in st.session_state:
    st.session_state["diarization_data"] = None
if "structured_summary" not in st.session_state:
    st.session_state["structured_summary"] = None
if "detected_language" not in st.session_state:
    st.session_state["detected_language"] = "en"

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=64)
    st.title("Brevora Controls")
    st.caption("Final Year Capstone Project — Multimodal NLP")

    st.markdown("---")
    extractive_ratio = DEFAULT_EXTRACTIVE_RATIO
    st.subheader("📥 1. Input Source")
    input_mode = st.radio(
        "Choose Input Method:",
        ["📁 Pre-loaded Benchmark Meetings", "🎙️ Audio / Video Upload", "✍️ Paste Text Transcript"],
        index=0
    )

    loaded_text = ""
    if input_mode == "📁 Pre-loaded Benchmark Meetings":
        sample_files = list(SAMPLE_MEETINGS_DIR.glob("*.txt"))
        sample_names = [f.stem.replace("_", " ").title() for f in sample_files]
        if sample_files:
            selected_sample_idx = st.selectbox(
                "Select Academic Benchmark Meeting:",
                range(len(sample_names)),
                format_func=lambda x: sample_names[x]
            )
            selected_file = sample_files[selected_sample_idx]
            if st.button("Load This Meeting", use_container_width=True, type="primary"):
                with open(selected_file, "r", encoding="utf-8") as sf:
                    loaded_text = sf.read()
                st.session_state["transcript"] = loaded_text
                st.session_state["meeting_title"] = sample_names[selected_sample_idx]
                st.success(f"Loaded: {sample_names[selected_sample_idx]}")

    elif input_mode == "🎙️ Audio / Video Upload":
        uploaded_media = st.file_uploader(
            "Upload Meeting Media:",
            type=["mp3", "wav", "m4a", "ogg", "mp4"]
        )
        whisper_model_choice = st.selectbox("Whisper Model (ASR):", WHISPER_MODELS, index=1)
        enable_diarization = st.checkbox("🎯 Identify Speakers & Gender (M1, M2, F1, F2)", value=True)
        spk_opt = st.selectbox(
            "Expected Speakers:",
            ["Auto-Detect", "2 Speakers", "3 Speakers", "4 Speakers", "5 Speakers"],
            index=1,
            help="Select '2 Speakers' if your audio has 2 participants for optimal separation."
        )
        num_spks = int(spk_opt.split()[0]) if spk_opt != "Auto-Detect" else None
        
        lang_options = [
            "Auto-Detect (100 Languages)",
            "English (en)",
            "Hindi (hi)",
            "Spanish (es)",
            "French (fr)",
            "German (de)",
            "Telugu (te)",
            "Tamil (ta)",
            "Kannada (kn)",
            "Malayalam (ml)",
            "Bengali (bn)",
            "Marathi (mr)",
            "Gujarati (gu)",
            "Urdu (ur)",
            "Chinese (zh)",
            "Japanese (ja)",
            "Korean (ko)",
            "Arabic (ar)",
            "Russian (ru)",
            "Portuguese (pt)",
            "Italian (it)",
        ]
        lang_choice = st.selectbox("🌐 Audio Language:", lang_options, index=0)
        selected_lang_code = None
        if "Auto-Detect" not in lang_choice:
            selected_lang_code = lang_choice.split("(")[-1].replace(")", "").strip()

        translate_to_en = st.checkbox("🔄 Translate to English", value=False, help="Transcribe foreign language speech and automatically translate into English using Whisper.")
        whisper_task = "translate" if translate_to_en else "transcribe"
        
        if uploaded_media is not None:
            temp_media_path = TEMP_DIR / uploaded_media.name
            with open(temp_media_path, "wb") as f:
                f.write(uploaded_media.getbuffer())

            st.audio(uploaded_media)
            if st.button("Transcribe & Diarize Audio", type="primary", use_container_width=True):
                with st.spinner(f"Step 1/2: Transcribing speech with Whisper '{whisper_model_choice}' on CPU..."):
                    try:
                        transcriber = WhisperTranscriber(model_name=whisper_model_choice)
                        res = transcriber.transcribe_file(str(temp_media_path), language=selected_lang_code, task=whisper_task)
                        
                        final_transcript = res["text"]
                        final_timestamped = res["timestamped_text"]
                        st.session_state["detected_language"] = res.get("language", "en")

                        if enable_diarization and res.get("segments"):
                            with st.spinner("Step 2/2: Diarizing & classifying gender via vocal pitch (F0) & MFCCs..."):
                                diarizer = SpeakerDiarizer()
                                diar_res = diarizer.diarize(str(temp_media_path), res["segments"], num_speakers=num_spks)
                                st.session_state["diarization_data"] = diar_res
                                final_transcript = diar_res["dialogue_text"]
                                final_timestamped = diar_res["formatted_transcript"]
                        else:
                            st.session_state["diarization_data"] = None

                        st.session_state["transcript"] = final_transcript
                        st.session_state["timestamped_text"] = final_timestamped
                        st.session_state["meeting_title"] = uploaded_media.name.rsplit(".", 1)[0]
                        
                        # Auto-generate clean, structured summary, actions, sentiment & keywords on dialogue
                        d_sum = DialogueMeetingSummarizer()
                        d_res = d_sum.generate_summary(final_transcript)
                        st.session_state["structured_summary"] = d_res
                        st.session_state["extractive_summary"] = d_res["executive_summary"]
                        
                        action_miner = ActionItemExtractor()
                        st.session_state["action_items"] = action_miner.extract_actions(final_transcript)
                        
                        sentiment_engine = MeetingSentimentAnalyzer()
                        st.session_state["sentiment_data"] = sentiment_engine.analyze(final_transcript)
                        
                        kw_engine = KeywordExtractor(top_n=15)
                        st.session_state["keywords_data"] = kw_engine.extract_keywords(final_transcript)
                        
                        diar_msg = ""
                        if st.session_state["diarization_data"]:
                            d_info = st.session_state["diarization_data"]
                            diar_msg = f" | Identified {d_info['total_speakers']} speakers ({d_info['total_males']} Males: M1..., {d_info['total_females']} Females: F1...)"
                        
                        lang_badge = f" | Language: 🌐 {res.get('language', 'en').upper()}"
                        if whisper_task == "translate":
                            lang_badge += " (Translated to English)"
                        
                        st.success(f"Transcribed {res['duration']:.1f}s audio in {res['transcription_time_sec']}s{lang_badge}{diar_msg} & generated summary!")
                    except Exception as e:
                        st.error(f"Processing error: {e}")

    elif input_mode == "✍️ Paste Text Transcript":
        user_pasted = st.text_area("Paste Raw Transcript:", height=180, placeholder="Sarah: Good morning...\nDavid: Let us review...")
        if st.button("Set Transcript", type="primary", use_container_width=True):
            if user_pasted.strip():
                st.session_state["transcript"] = user_pasted.strip()
                st.session_state["meeting_title"] = "Pasted Meeting Notes"
                st.success("Transcript loaded successfully!")

    st.markdown("---")
    st.subheader("⚙️ 2. NLP Configuration")
    extractive_ratio = st.slider("TextRank Summary Ratio:", 0.10, 0.50, DEFAULT_EXTRACTIVE_RATIO, 0.05)
    
    st.markdown("---")
    st.subheader("🔑 3. LLM API Key (Optional)")
    st.caption("Local TextRank & Transformer work 100% offline. Adding Gemini API enables structured MOM extraction.")
    gemini_key = st.text_input("Google Gemini API Key:", type="password", value=os.environ.get("GEMINI_API_KEY", ""))

    st.markdown("---")
    st.info("💡 **Academic Tip**: Compare TextRank vs DistilBART vs Gemini in the Evaluation Tab for your thesis!")


# If no transcript is loaded yet, load default sprint planning
if not st.session_state["transcript"]:
    default_sample = SAMPLE_MEETINGS_DIR / "sprint_planning.txt"
    if default_sample.exists():
        with open(default_sample, "r", encoding="utf-8") as f:
            st.session_state["transcript"] = f.read()
        st.session_state["meeting_title"] = "Sprint 14 Architecture Sync"

current_transcript = st.session_state["transcript"]

# Compute dynamic KPI statistics
total_words = len(current_transcript.split()) if current_transcript else 0
total_turns = len([l for l in current_transcript.split("\n") if l.strip()]) if current_transcript else 0

if st.session_state.get("diarization_data"):
    d_info = st.session_state["diarization_data"]
    spk_stat = f"{d_info['total_speakers']} Identified"
    spk_sub = f"♂ {d_info['total_males']} Male (M1..), ♀ {d_info['total_females']} Female (F1..)"
else:
    lines_spk = set(re.findall(r"^([A-Za-z0-9_\s]+?):", current_transcript, re.MULTILINE))
    spk_count = len(lines_spk) if lines_spk else 2
    spk_stat = f"{spk_count} Speakers"
    spk_sub = "Acoustic / Turn Ingestion"

summary_items = 0
if st.session_state.get("structured_summary"):
    summary_items = len(st.session_state["structured_summary"].get("summary_bullets", []))
elif st.session_state.get("extractive_summary"):
    summary_items = len([l for l in st.session_state["extractive_summary"].split("\n") if l.strip()])
takeaway_stat = f"{summary_items} Takeaways" if summary_items > 0 else "Pending"
takeaway_sub = "Executive Propositions" if summary_items > 0 else "Run pipeline to generate"

actions_list = st.session_state.get("action_items", [])
act_count = len(actions_list)
completed_count = sum(1 for idx in range(act_count) if st.session_state.get(f"act_chk_{idx}", False))
act_stat = f"{act_count} Actions"
act_sub = f"{completed_count} completed" if act_count > 0 else "Accountability mined"

# Modern Hero Header Container
st.markdown("""
<div class="hero-container">
    <div>
        <div class="hero-badge">⚡ MULTIMODAL AUDIO INTELLIGENCE PLATFORM</div>
        <h1 class="hero-title">
            <span>🎙️ BREVORA</span>
            <span style="color:#FF5A1F;">AUDIO</span>
            <span style="color:#FFD400;">INTELLIGENCE</span>
        </h1>
        <div class="hero-subtitle">
            Enterprise-grade speech transcription, pitch-aware speaker diarization (M1/F1), conversational proposition synthesis, acoustic sentiment tracking, and official meeting minutes export.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# 4-Card Asymmetric KPI Summary Bar with ↗ Indicators
kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
with kpi_c1:
    st.markdown(f"""
    <div class="kpi-grid-card">
        <div class="kpi-card-header">
            <span class="kpi-title"><span>👥</span> <span>Speakers</span></span>
            <span class="kpi-arrow">↗</span>
        </div>
        <div class="kpi-val">{spk_stat}</div>
        <div class="kpi-meta">{spk_sub}</div>
    </div>
    """, unsafe_allow_html=True)

with kpi_c2:
    detected_lang_label = st.session_state.get("detected_language", "en").upper()
    st.markdown(f"""
    <div class="kpi-grid-card">
        <div class="kpi-card-header">
            <span class="kpi-title"><span>⏱️</span> <span>Volume & Lang</span></span>
            <span class="kpi-arrow">↗</span>
        </div>
        <div class="kpi-val">{total_words} Words</div>
        <div class="kpi-meta">{total_turns} Turns &bull; <b style="color: #FF5A1F;">🌐 {detected_lang_label}</b></div>
    </div>
    """, unsafe_allow_html=True)

with kpi_c3:
    st.markdown(f"""
    <div class="kpi-grid-card">
        <div class="kpi-card-header">
            <span class="kpi-title"><span>📌</span> <span>Takeaways</span></span>
            <span class="kpi-arrow">↗</span>
        </div>
        <div class="kpi-val">{takeaway_stat}</div>
        <div class="kpi-meta">{takeaway_sub}</div>
    </div>
    """, unsafe_allow_html=True)

with kpi_c4:
    st.markdown(f"""
    <div class="kpi-grid-card">
        <div class="kpi-card-header">
            <span class="kpi-title"><span>📋</span> <span>Action Items</span></span>
            <span class="kpi-arrow">↗</span>
        </div>
        <div class="kpi-val">{act_stat}</div>
        <div class="kpi-meta">{act_sub}</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Master Processing Trigger
# ---------------------------------------------------------
st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
col_act1, col_act2, col_act3 = st.columns([2.5, 1.2, 0.8])
with col_act1:
    st.markdown(f"<div style='font-size: 0.92rem; color: #9A9A9A; padding-top: 8px;'><b style='color: #FFFFFF;'>Active Meeting:</b> <code style='background: #141416; color: #FF5A1F; border: 1px solid rgba(255,255,255,0.08); padding: 3px 8px; border-radius: 6px;'>{st.session_state['meeting_title']}</code> &nbsp;|&nbsp; <b style='color: #FFFFFF;'>{total_words}</b> words &bull; <b style='color: #FFFFFF;'>{total_turns}</b> dialogue turns</div>", unsafe_allow_html=True)
with col_act2:
    run_all = st.button("🚀 Run Complete NLP Pipeline", type="primary", use_container_width=True)
with col_act3:
    clear_btn = st.button("🗑️ Reset", use_container_width=True)

if clear_btn:
    st.session_state["extractive_summary"] = ""
    st.session_state["abstractive_summary"] = ""
    st.session_state["llm_summary_data"] = {}
    st.session_state["action_items"] = []
    st.session_state["sentiment_data"] = None
    st.session_state["keywords_data"] = []
    st.session_state["evaluation_df"] = None
    st.rerun()

# Run all processing when clicked
if run_all:
    if not current_transcript.strip():
        st.warning("Please load or transcribe a meeting transcript first.")
    else:
        with st.status("Executing Multimodal NLP Pipeline...", expanded=True) as status:
            # 1. Dialogue-Aware Meeting Summarization
            status.update(label="1/4 Synthesizing Executive Meeting Summary & Key Points...")
            d_sum = DialogueMeetingSummarizer()
            d_res = d_sum.generate_summary(current_transcript)
            st.session_state["structured_summary"] = d_res
            st.session_state["extractive_summary"] = d_res["executive_summary"]

            # 2. Action Items Mining
            status.update(label="2/5 Extracting Action Items & Assignees...")
            action_miner = ActionItemExtractor()
            offline_actions = action_miner.extract_actions(current_transcript)
            st.session_state["action_items"] = offline_actions

            # 3. Sentiment Analysis
            status.update(label="3/5 Performing Sentiment & Tone Trajectory Analysis...")
            sentiment_engine = MeetingSentimentAnalyzer()
            st.session_state["sentiment_data"] = sentiment_engine.analyze(current_transcript)

            # 4. Keyword & Topic Modeling
            status.update(label="4/5 Extracting Salient Keywords & N-Grams...")
            kw_engine = KeywordExtractor(top_n=15)
            st.session_state["keywords_data"] = kw_engine.extract_keywords(current_transcript)

            # 5. Optional LLM
            if gemini_key.strip():
                status.update(label="5/5 Requesting Gemini LLM Structured Intelligence...")
                try:
                    llm_engine = LLMMeetingSummarizer(api_key=gemini_key.strip(), provider="gemini")
                    llm_data = llm_engine.summarize(current_transcript)
                    st.session_state["llm_summary_data"] = llm_data
                    if llm_data.get("action_items"):
                        st.session_state["action_items"] = llm_data["action_items"]
                except Exception as e:
                    st.warning(f"LLM API note: {e}. Defaulting to offline extracted action items.")

            # 6. Evaluation benchmarking
            summaries_to_compare = {"TextRank (Extractive)": st.session_state["extractive_summary"]}
            if st.session_state["abstractive_summary"]:
                summaries_to_compare["DistilBART (Abstractive)"] = st.session_state["abstractive_summary"]
            if st.session_state["llm_summary_data"].get("executive_summary"):
                summaries_to_compare["Gemini LLM"] = st.session_state["llm_summary_data"]["executive_summary"]

            evaluator = SummaryEvaluator()
            st.session_state["evaluation_df"] = evaluator.compare_engines(current_transcript, summaries_to_compare)

            status.update(label="All NLP stages completed successfully!", state="complete")
        st.rerun()

# ---------------------------------------------------------
# Tabbed Navigation
# ---------------------------------------------------------
tab_trans, tab_summary, tab_analytics, tab_export = st.tabs([
    "🎙️ 1. Transcript",
    "📝 2. Summaries & MOM",
    "📊 3. Sentiment & Keywords",
    "📑 4. Export MOM"
])

# ---------------------------------------------------------
# TAB 1: Transcript & Diarization
# ---------------------------------------------------------
with tab_trans:
    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)
    
    col_v1, col_v2 = st.columns([2.5, 1.5])
    with col_v1:
        trans_view_mode = st.radio(
            "Display Mode:",
            ["📝 Raw Text Editor", "💬 Conversational Timeline"],
            index=0,
            horizontal=True
        )
    with col_v2:
        words = len(st.session_state["transcript"].split())
        lines_cnt = len([l for l in st.session_state["transcript"].split("\n") if l.strip()])
        st.markdown(f"<div style='text-align: right; padding-top: 10px; font-size: 0.88rem; color: #64748B;'>📊 <b>{words}</b> total words &bull; <b>{lines_cnt}</b> dialogue turns</div>", unsafe_allow_html=True)

    if trans_view_mode == "💬 Conversational Timeline":
        # Parse dialogue turns
        source_text = st.session_state["timestamped_text"] or st.session_state["transcript"]
        raw_lines = [l.strip() for l in source_text.split("\n") if l.strip()]
        
        if not raw_lines:
            st.info("No transcript turns available. Upload an audio or load a sample meeting.")
        else:
            st.markdown("<div style='max-height: 480px; overflow-y: auto; padding-right: 8px;'>", unsafe_allow_html=True)
            for idx, line in enumerate(raw_lines):
                # Extract timestamp if present
                m_time = re.match(r"^(\[.*?\])\s*(.*)$", line)
                if m_time:
                    ts_tag = m_time.group(1)
                    rem = m_time.group(2)
                else:
                    ts_tag = f"Turn #{idx+1}"
                    rem = line

                parts = rem.split(":", 1)
                if len(parts) == 2:
                    speaker = parts[0].strip()
                    content = parts[1].strip()
                else:
                    speaker = "Speaker"
                    content = rem.strip()

                # Choose badge styling
                spk_lower = speaker.lower()
                if "f" in spk_lower or "sarah" in spk_lower or "priya" in spk_lower or "mj" in spk_lower:
                    badge_html = f'<span class="spk-badge-female">👩 {speaker}</span>'
                elif "m" in spk_lower or "david" in spk_lower or "alex" in spk_lower or "marcus" in spk_lower or "peter" in spk_lower:
                    badge_html = f'<span class="spk-badge-male">👨 {speaker}</span>'
                else:
                    badge_html = f'<span class="spk-badge-general">👤 {speaker}</span>'

                st.markdown(f"""
                <div class="chat-bubble-card">
                    <div class="chat-bubble-header">
                        {badge_html}
                        <span class="chat-bubble-timestamp">{ts_tag}</span>
                    </div>
                    <div class="chat-bubble-content">{content}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    else: # Raw Text Editor
        col_t1, col_t2 = st.columns([3.2, 0.8])
        with col_t1:
            st.session_state["transcript"] = st.text_area(
                "Full Meeting Transcript (Directly Editable):",
                value=st.session_state["transcript"],
                height=420
            )
        with col_t2:
            st.markdown("#### Overview")
            w_cnt = len(st.session_state["transcript"].split())
            l_cnt = len([l for l in st.session_state["transcript"].split("\n") if l.strip()])
            st.metric("Total Words", w_cnt)
            st.metric("Turn Count", l_cnt)
            st.metric("Characters", len(st.session_state["transcript"]))

    # Diarization & Speaker Details
    if st.session_state.get("diarization_data"):
        diar_info = st.session_state["diarization_data"]
        st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
        st.markdown("### 👥 Acoustic Speaker Diarization & Pitch Profiles")
        st.caption("Acoustic MFCC clustering + vocal fundamental frequency (F0 pitch) estimation across 65–350 Hz.")
        
        spk_cols = st.columns(min(4, max(1, len(diar_info["speakers"]))))
        for idx, (spk_tag, s_data) in enumerate(diar_info["speakers"].items()):
            col_target = spk_cols[idx % len(spk_cols)]
            is_male = s_data["gender"] == "Male"
            gender_icon = "👨" if is_male else "👩"
            badge_class = "spk-badge-male" if is_male else "spk-badge-female"
            border_color = "rgba(56, 189, 248, 0.6)" if is_male else "rgba(192, 132, 252, 0.6)"
            
            with col_target:
                st.markdown(f"""
                <div class="kpi-grid-card" style="border-left: 3px solid {border_color};">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span class="{badge_class}">{gender_icon} {spk_tag}</span>
                        <span style="font-size: 0.75rem; font-weight: 600; color: #8A8A8A;">{s_data['gender']}</span>
                    </div>
                    <div style="font-size: 1.45rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.01em;">{s_data['median_pitch_hz']} Hz</div>
                    <div class="kpi-meta">Median Pitch &bull; <b style="color: #EDEDED;">{s_data['utterance_count']}</b> dialogue turns</div>
                </div>
                """, unsafe_allow_html=True)

        with st.expander("✏️ Map Speaker Identifiers to Real Names (e.g. M1 ➔ Peter, F1 ➔ MJ)"):
            st.caption("Customize participant names across transcripts, summaries, and meeting minutes:")
            name_cols = st.columns(len(diar_info["speakers"]))
            name_inputs = {}
            for idx, spk_tag in enumerate(diar_info["speakers"].keys()):
                with name_cols[idx]:
                    name_inputs[spk_tag] = st.text_input(f"Alias for {spk_tag}:", value=spk_tag, key=f"alias_{spk_tag}")
            
            if st.button("Apply New Aliases Everywhere", type="primary"):
                updated_transcript = st.session_state["transcript"]
                updated_ts = st.session_state["timestamped_text"]
                for spk_tag, new_name in name_inputs.items():
                    if new_name and new_name != spk_tag:
                        updated_transcript = updated_transcript.replace(f"{spk_tag}:", f"{new_name}:")
                        updated_ts = updated_ts.replace(f"{spk_tag}:", f"{new_name}:")
                st.session_state["transcript"] = updated_transcript
                st.session_state["timestamped_text"] = updated_ts
                
                # Regenerate proposition summary with new names
                d_sum = DialogueMeetingSummarizer()
                st.session_state["structured_summary"] = d_sum.generate_summary(updated_transcript)
                st.session_state["extractive_summary"] = st.session_state["structured_summary"]["executive_summary"]
                
                action_miner = ActionItemExtractor()
                st.session_state["action_items"] = action_miner.extract_actions(updated_transcript)
                st.success("Speaker labels updated across transcripts and summaries!")
                st.rerun()

# ---------------------------------------------------------
# TAB 2: Summaries & MOM
# ---------------------------------------------------------
with tab_summary:
    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    # Ensure structured summary is populated
    if not st.session_state["structured_summary"] and st.session_state["transcript"]:
        d_sum = DialogueMeetingSummarizer()
        st.session_state["structured_summary"] = d_sum.generate_summary(st.session_state["transcript"])
        st.session_state["extractive_summary"] = st.session_state["structured_summary"]["executive_summary"]

    struct_data = st.session_state["structured_summary"] or {}
    llm_data = st.session_state.get("llm_summary_data", {})

    # Top Control Bar
    col_mode, col_regen = st.columns([3.2, 0.8])
    with col_mode:
        summary_engine_choice = st.radio(
            "Summarization Engine:",
            [
                "🎯 Smart Executive Brief (NLP)",
                "🤖 Neural Transformer (DistilBART)",
                "📊 TextRank (Graph Extractive)",
                "✨ Gemini AI (Cloud LLM)"
            ],
            horizontal=True
        )
    with col_regen:
        st.write("")
        if st.button("🔄 Refresh Summary", use_container_width=True):
            d_sum = DialogueMeetingSummarizer()
            st.session_state["structured_summary"] = d_sum.generate_summary(st.session_state["transcript"])
            st.session_state["extractive_summary"] = st.session_state["structured_summary"]["executive_summary"]
            st.session_state["textrank_summary"] = ""
            st.session_state["abstractive_summary"] = ""
            st.session_state["llm_summary_data"] = {}
            st.rerun()

    # Determine Content to Show based on selected Engine
    if summary_engine_choice == "🎯 Smart Executive Brief (NLP)":
        engine_badge = "Semantic Proposition NLP Synthesis"
        active_exec = struct_data.get("executive_summary", "")
        active_points = struct_data.get("key_points", [])
        active_decisions = struct_data.get("decisions", [])

    elif summary_engine_choice == "🤖 Neural Transformer (DistilBART)":
        engine_badge = "Deep Learning Sequence-to-Sequence (DistilBART)"
        if not st.session_state.get("abstractive_summary") and st.session_state.get("transcript"):
            with st.spinner("Synthesizing neural abstractive summary with DistilBART on CPU..."):
                try:
                    ts = TransformerSummarizer(model_name="sshleifer/distilbart-cnn-12-6")
                    res = ts.summarize(st.session_state["transcript"])
                    st.session_state["abstractive_summary"] = res["summary"]
                except Exception as e:
                    st.session_state["abstractive_summary"] = f"Neural Transformer note: {e}"
        active_exec = st.session_state.get("abstractive_summary", "")
        active_points = struct_data.get("key_points", [])
        active_decisions = struct_data.get("decisions", [])

    elif summary_engine_choice == "📊 TextRank (Graph Extractive)":
        engine_badge = "PageRank Centrality over TF-IDF Cosine Graph"
        if not st.session_state.get("textrank_summary") and st.session_state.get("transcript"):
            with st.spinner("Computing PageRank graph sentence centrality..."):
                try:
                    tr = TextRankSummarizer()
                    tr_res = tr.summarize(st.session_state["transcript"], ratio=extractive_ratio)
                    st.session_state["textrank_summary"] = tr_res["summary"]
                except Exception as e:
                    st.session_state["textrank_summary"] = f"TextRank note: {e}"
        active_exec = st.session_state.get("textrank_summary", "")
        tr_sentences = [s.strip() for s in active_exec.split(". ") if s.strip()]
        active_points = [f"Ranked turn: {s}" for s in tr_sentences[:4]]
        active_decisions = struct_data.get("decisions", [])

    else: # Gemini AI (Cloud LLM)
        engine_badge = "Google Gemini 1.5 Flash Cloud Generative AI"
        if llm_data and llm_data.get("executive_summary"):
            active_exec = llm_data["executive_summary"]
            active_points = [f"**{t.get('topic', 'Topic')}**: {', '.join(t.get('points', []))}" for t in llm_data.get("key_topics", [])]
            active_decisions = llm_data.get("decisions", [])
        else:
            active_exec = (
                "⚠️ Gemini Cloud LLM Summary Not Generated.\n\n"
                "To generate Cloud LLM insights:\n"
                "1. Enter your Google Gemini API key in the left sidebar (Section 3).\n"
                "2. Click '🚀 Run Complete NLP Pipeline'.\n\n"
                "Brevora will then request structured Meeting Minutes and Action Items from Gemini 1.5 Flash."
            )
            active_points = []
            active_decisions = []

    # DEDICATED CLEAN HERO EXECUTIVE SUMMARY CARD
    clean_summary_text = active_exec or "• No transcript loaded yet. Upload an audio or load a sample meeting to generate an executive summary."
    st.markdown(f"""
    <div class="hero-summary-box">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px;">
            <div class="hero-summary-title" style="margin-bottom: 0;">
                <span>📌</span> <span>Executive Meeting Summary</span>
            </div>
            <span style="font-size: 0.75rem; font-weight: 700; color: #FF5A1F; background: rgba(255, 90, 31, 0.15); border: 1px solid #FF5A1F; padding: 4px 14px; border-radius: 9999px; letter-spacing: 0.04em; text-transform: uppercase;">
                ⚙️ {engine_badge}
            </span>
        </div>
        <div class="hero-summary-body">
{clean_summary_text}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # TWO-COLUMN DETAILS: Key Discussion Highlights & Decisions
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("""
        <div class="detail-section-card">
            <div class="detail-section-header"><span>🎯</span> <span>Key Discussion Highlights</span></div>
        """, unsafe_allow_html=True)
        if active_points:
            for pt in active_points:
                st.markdown(f"- {pt}")
        else:
            st.write("No discussion points extracted.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_d2:
        st.markdown("""
        <div class="detail-section-card">
            <div class="detail-section-header"><span>✅</span> <span>Agreed Decisions & Outcomes</span></div>
        """, unsafe_allow_html=True)
        if active_decisions:
            for dec in active_decisions:
                st.markdown(f"• {dec}")
        else:
            st.write("No explicit decisions identified.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Action Items Section with Dynamic Progress Tracker
    st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
    st.markdown("### 📋 Action Items & Accountability Matrix")
    
    actions = st.session_state.get("action_items", [])
    if not actions:
        st.info("No action items extracted yet. Run the pipeline to extract accountability tasks.")
    else:
        completed_tasks = sum(1 for idx in range(len(actions)) if st.session_state.get(f"act_chk_{idx}", False))
        completion_pct = int((completed_tasks / len(actions)) * 100) if actions else 0
        
        st.progress(completion_pct / 100.0, text=f"Task Completion: {completed_tasks} of {len(actions)} tasks completed ({completion_pct}%)")
        
        for idx, act in enumerate(actions):
            col_a1, col_a2, col_a3, col_a4 = st.columns([3.5, 1.3, 1.3, 0.9])
            with col_a1:
                st.checkbox(f"**{act.get('task')}**", key=f"act_chk_{idx}")
            with col_a2:
                st.markdown(f"👤 `{act.get('assignee', 'Unassigned')}`")
            with col_a3:
                st.markdown(f"📅 `{act.get('deadline', 'No date')}`")
            with col_a4:
                priority = act.get('priority', 'Medium')
                pill_class = "priority-pill-high" if priority == "High" else ("priority-pill-med" if priority == "Medium" else "priority-pill-low")
                st.markdown(f'<span class="{pill_class}">{priority}</span>', unsafe_allow_html=True)

# ---------------------------------------------------------
# TAB 3: Sentiment & Keywords Analytics
# ---------------------------------------------------------
with tab_analytics:
    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)
    
    sent_data = st.session_state.get("sentiment_data")
    if not sent_data:
        st.info("Please run the NLP pipeline to view sentiment dynamics and keyword analytics.")
    else:
        # Dynamic Mood Color Indicator
        tone_str = sent_data.get("overall_tone", "Objective / Balanced")
        tone_color = "#34D399" if "Positive" in tone_str else ("#FF5A1F" if "Objective" in tone_str or "Balanced" in tone_str else "#F87171")
        
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(f"""
            <div class="kpi-grid-card" style="border-left: 3px solid {tone_color};">
                <div class="kpi-card-header">
                    <span class="kpi-title"><span>🎭</span> <span>Overall Tone</span></span>
                    <span class="kpi-arrow">↗</span>
                </div>
                <div class="kpi-val" style="font-size: 1.35rem; color: {tone_color};">{tone_str}</div>
                <div class="kpi-meta">Dialogue Sentiment Model</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi2:
            st.markdown(f"""
            <div class="kpi-grid-card">
                <div class="kpi-card-header">
                    <span class="kpi-title"><span>🟢</span> <span>Positive Dialogue</span></span>
                    <span class="kpi-arrow">↗</span>
                </div>
                <div class="kpi-val">{sent_data['distribution']['positive_pct']}%</div>
                <div class="kpi-meta">Affirmative exchanges</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi3:
            st.markdown(f"""
            <div class="kpi-grid-card">
                <div class="kpi-card-header">
                    <span class="kpi-title"><span>⚪</span> <span>Neutral Dialogue</span></span>
                    <span class="kpi-arrow">↗</span>
                </div>
                <div class="kpi-val">{sent_data['distribution']['neutral_pct']}%</div>
                <div class="kpi-meta">Informational statements</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi4:
            st.markdown(f"""
            <div class="kpi-grid-card">
                <div class="kpi-card-header">
                    <span class="kpi-title"><span>🔴</span> <span>Critical / Concerns</span></span>
                    <span class="kpi-arrow">↗</span>
                </div>
                <div class="kpi-val">{sent_data['distribution']['negative_pct']}%</div>
                <div class="kpi-meta">Challenges & constraints</div>
            </div>
            """, unsafe_allow_html=True)

        # Sentiment progression timeline
        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
        st.markdown("#### 📈 Sentiment Progression Across Meeting Turns")
        timeline_df = pd.DataFrame(sent_data["timeline"])
        if not timeline_df.empty:
            chart = alt.Chart(timeline_df).mark_line(
                point=alt.OverlayMarkDef(color="#FFFFFF", size=30),
                color="#FF5A1F",
                strokeWidth=2.2
            ).encode(
                x=alt.X("step:O", title="Dialogue Turn Step", axis=alt.Axis(labelColor="#8A8A8A", titleColor="#EDEDED", gridColor="rgba(255,255,255,0.06)")),
                y=alt.Y("compound:Q", title="Compound Valence (-1.0 to +1.0)", scale=alt.Scale(domain=[-1, 1]), axis=alt.Axis(labelColor="#8A8A8A", titleColor="#EDEDED", gridColor="rgba(255,255,255,0.06)")),
                tooltip=["speaker", "compound", "sentiment", "sentence"]
            ).properties(height=280).configure_view(strokeWidth=0)
            st.altair_chart(chart, use_container_width=True)

        # Speaker sentiment breakdown & Keywords
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("#### 👥 Speaker Tone Analysis")
            if sent_data.get("speakers_summary"):
                spk_df = pd.DataFrame(sent_data["speakers_summary"])
                st.dataframe(spk_df, use_container_width=True)
            else:
                st.write("No distinct speaker tags detected in transcript.")

        with col_s2:
            st.markdown("#### 🔑 Salient Keywords (TF-IDF Ranking)")
            kw_data = st.session_state.get("keywords_data", [])
            if kw_data:
                kw_df = pd.DataFrame(kw_data[:10])
                bar = alt.Chart(kw_df).mark_bar(
                    color="#FF5A1F",
                    cornerRadiusEnd=4
                ).encode(
                    x=alt.X("score:Q", title="TF-IDF Weight", axis=alt.Axis(labelColor="#8A8A8A", titleColor="#EDEDED", gridColor="rgba(255,255,255,0.06)")),
                    y=alt.Y("keyword:N", sort="-x", title="Keyphrase", axis=alt.Axis(labelColor="#8A8A8A", titleColor="#EDEDED")),
                    tooltip=["keyword", "score"]
                ).properties(height=280).configure_view(strokeWidth=0)
                st.altair_chart(bar, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: Export MOM
# ---------------------------------------------------------
with tab_export:
    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)
    st.subheader("Official Minutes of the Meeting (MOM) Export")
    st.caption("Generate formal, presentation-ready documents formatted with custom headers, metadata tables, and action matrices.")

    # Determine summary to use
    export_summary = ""
    if st.session_state["llm_summary_data"].get("executive_summary"):
        export_summary = st.session_state["llm_summary_data"]["executive_summary"]
    elif st.session_state["abstractive_summary"]:
        export_summary = st.session_state["abstractive_summary"]
    else:
        export_summary = st.session_state["extractive_summary"]

    with st.container():
        st.markdown("#### 📝 Document Metadata")
        col_ex1, col_ex2 = st.columns(2)
        with col_ex1:
            doc_title = st.text_input("Meeting Title for Export:", value=st.session_state["meeting_title"])
            doc_date = st.text_input("Meeting Date:", value="October 24, 2026")
        with col_ex2:
            doc_chair = st.text_input("Chairperson / Moderator:", value="Sarah Chen")
            doc_dept = st.text_input("Department / Organization:", value="AI & Engineering Team")

    meta = {
        "Meeting Title": doc_title,
        "Date": doc_date,
        "Chairperson": doc_chair,
        "Department": doc_dept,
    }

    st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
    col_d1, col_d2, col_d3 = st.columns(3)

    with col_d1:
        st.markdown("""
        <div class="export-tile">
            <div class="export-icon">📄</div>
            <div class="export-name">PDF Report</div>
            <div class="export-desc">Academic & corporate layout with metadata tables and headers.</div>
        </div>
        """, unsafe_allow_html=True)
        pdf_filename = EXPORT_DIR / f"MOM_{doc_title.replace(' ', '_')}.pdf"
        if st.button("Generate & Download PDF", use_container_width=True, type="primary"):
            MeetingReportGenerator.generate_pdf(
                output_path=str(pdf_filename),
                title=doc_title,
                executive_summary=export_summary or "No summary generated yet.",
                action_items=st.session_state["action_items"],
                topics=st.session_state["llm_summary_data"].get("key_topics"),
                decisions=st.session_state["llm_summary_data"].get("decisions"),
                metadata=meta
            )
            with open(pdf_filename, "rb") as f:
                st.download_button(
                    label="⬇️ Download PDF File",
                    data=f,
                    file_name=pdf_filename.name,
                    mime="application/pdf",
                    use_container_width=True
                )

    with col_d2:
        st.markdown("""
        <div class="export-tile">
            <div class="export-icon">📝</div>
            <div class="export-name">Word Document</div>
            <div class="export-desc">Fully editable .docx document formatted with native Word styling.</div>
        </div>
        """, unsafe_allow_html=True)
        docx_filename = EXPORT_DIR / f"MOM_{doc_title.replace(' ', '_')}.docx"
        if st.button("Generate & Download DOCX", use_container_width=True):
            MeetingReportGenerator.generate_docx(
                output_path=str(docx_filename),
                title=doc_title,
                executive_summary=export_summary or "No summary generated yet.",
                action_items=st.session_state["action_items"],
                topics=st.session_state["llm_summary_data"].get("key_topics"),
                decisions=st.session_state["llm_summary_data"].get("decisions"),
                metadata=meta
            )
            with open(docx_filename, "rb") as f:
                st.download_button(
                    label="⬇️ Download DOCX File",
                    data=f,
                    file_name=docx_filename.name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )

    with col_d3:
        st.markdown("""
        <div class="export-tile">
            <div class="export-icon">📋</div>
            <div class="export-name">Markdown Report</div>
            <div class="export-desc">Plaintext markdown document ideal for Notion, GitHub, and Slack.</div>
        </div>
        """, unsafe_allow_html=True)
        md_text = MeetingReportGenerator.generate_markdown(
            title=doc_title,
            executive_summary=export_summary or "No summary generated yet.",
            action_items=st.session_state["action_items"],
            topics=st.session_state["llm_summary_data"].get("key_topics"),
            decisions=st.session_state["llm_summary_data"].get("decisions"),
            metadata=meta
        )
        st.download_button(
            label="⬇️ Download Markdown File",
            data=md_text,
            file_name=f"MOM_{doc_title.replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True
        )

    # Preview Expander
    with st.expander("👁️ Preview Formatted Meeting Minutes (MOM)", expanded=False):
        st.markdown(md_text)

st.markdown("<div style='margin-top: 36px;'></div>", unsafe_allow_html=True)
st.caption("Brevora — Multimodal Meeting Summarization Platform | Engineered with PyTorch, Whisper, Streamlit & Hugging Face")
