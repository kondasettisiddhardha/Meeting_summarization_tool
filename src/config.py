"""
Configuration module for MeetBrief Meeting Summarizer.
Handles paths, model definitions, and system defaults.
"""
from pathlib import Path
import os

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Core subdirectories
DATA_DIR = BASE_DIR / "data"
SAMPLE_MEETINGS_DIR = DATA_DIR / "sample_meetings"
EXPORT_DIR = BASE_DIR / "exports"
TEMP_DIR = BASE_DIR / "temp"
AUDIO_DIR = DATA_DIR / "audio"
FONTS_DIR = BASE_DIR / "fonts"

# Ensure runtime directories exist
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Audio configuration
SUPPORTED_AUDIO_EXTENSIONS = [".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".mp4", ".mkv"]
WHISPER_MODELS = ["tiny", "base", "small"]
DEFAULT_WHISPER_MODEL = "base"

# Speaker Diarization configuration (Auto-detect & post-processing thresholds)
DIARIZATION_MIN_SPEAKERS = 1
DIARIZATION_MAX_SPEAKERS = 6
DIARIZATION_MIN_TALK_PCT = 0.10          # Merge speaker with < 10% of total talk time
DIARIZATION_MIN_TALK_SEC = 3.0           # Merge speaker with < 3.0 seconds of talk time
DIARIZATION_SIMILARITY_THRESHOLD = 0.75  # Merge speakers with embedding cosine similarity > 0.75

# NLP Summarization configuration
DEFAULT_EXTRACTIVE_RATIO = 0.25  # 25% of sentences
DEFAULT_ABSTRACTIVE_MODEL = "philschmid/bart-large-cnn-samsum"
MT5_MULTILINGUAL_MODEL = "csebuetnlp/mT5_multilingual_XLSum"
FALLBACK_ABSTRACTIVE_MODEL = "t5-small"

# Gemini / LLM defaults
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"

# Evaluation configuration
EVALUATION_METRICS = ["rouge1", "rouge2", "rougeL"]

# RAG ("Ask your meetings") configuration
CHROMA_DIR = DATA_DIR / "chroma"
RAG_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
