# Brevora: Meeting Intelligence Platform

Brevora turns meeting recordings (audio or video) or text transcripts into transcripts, speaker-labelled dialogue, summaries, action items and downloadable Minutes of the Meeting (MOM). It also lets you ask questions across all your past meetings and get answers with cited sources.

Built with Python, FastAPI and React as a final-year project.

---

## Features

- **Transcription:** audio and video (MP3, WAV, M4A, AAC, OGG, MP4) converted to timestamped text with `faster-whisper`.
- **Speaker diarization:** speaker turns grouped by MFCC clustering and labelled M1, M2... / F1, F2... by pitch.
- **Three summarization methods, compared side by side:**
  - **Extractive (TextRank):** picks the most important sentences, so nothing is paraphrased or invented.
  - **Local abstractive (DistilBART, BART, mT5):** generates fluent summaries on your own machine, with chunking for long meetings.
  - **LLM (Groq, Gemini, OpenAI):** produces an executive summary, topics, decisions and structured action items.
- **Action items:** assignees, deadlines and priorities, with an offline rule-based fallback when no API key is set.
- **Sentiment and keywords:** VADER sentiment over the course of the meeting, and TF-IDF keywords.
- **Multilingual:** English, Hindi, Urdu and other languages, with language-aware sentence splitting.
- **Ask Your Meetings (RAG):** question answering across all meetings, with answers grounded in retrieved transcript segments and cited.
- **Export:** MOM as PDF and editable Word (.docx).
- **Evaluation:** ROUGE-1, ROUGE-2, ROUGE-L, compression ratio and Flesch Reading Ease.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Backend | Python, FastAPI, Uvicorn, SQLite |
| Frontend | React, Vite, Tailwind CSS |
| Speech | faster-whisper (CTranslate2), MFCC-based diarization |
| Summarization | TextRank (scikit-learn TF-IDF), Hugging Face Transformers (DistilBART, BART, mT5), Groq / Gemini / OpenAI APIs |
| Retrieval | sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`), ChromaDB |
| NLP | NLTK, VADER |
| Export | PDF and Word (.docx) generation |
| Legacy UI | Streamlit |

---

## Architecture

```
[ Audio / Video / Live Mic ]            [ Text Transcript ]
            │                                   │
            ▼                                   │
 ┌──────────────────────┐                       │
 │   faster-whisper     │                       │
 │  (speech-to-text)    │                       │
 └──────────┬───────────┘                       │
            │ timestamped dialogue              │
            ▼                                   ▼
 ┌────────────────────────────────────────────────────────┐
 │                  Brevora Core Pipeline                  │
 │                                                         │
 │  1. Speaker diarization (MFCC clustering + pitch)       │
 │  2. TextRank extractive summarizer                      │
 │  3. Local abstractive summarizer (BART / mT5)           │
 │  4. LLM summarizer (MOM, topics, decisions)             │
 │  5. Action item extractor                               │
 │  6. Sentiment and keyword analysis                      │
 └───────────────┬─────────────────────────────────────────┘
                 │
     ┌───────────┴───────────────┬─────────────────────┐
     ▼                           ▼                     ▼
 ┌──────────────┐    ┌────────────────────┐   ┌───────────────────┐
 │  SQLite      │    │  ChromaDB          │   │ Evaluation + PDF  │
 │  meeting     │    │  transcript chunks │   │ / Word export     │
 │  history     │    │  for RAG Q&A       │   │                   │
 └──────┬───────┘    └─────────┬──────────┘   └───────────────────┘
        └──────────┬───────────┘
                   ▼
        FastAPI REST API  ◄────►  React + Vite frontend
```

---

## Project Structure

Key files and folders:

```
brevora/
├── backend/
│   ├── api.py                  # FastAPI app and REST endpoints
│   └── db.py                   # SQLite database layer
├── frontend/                   # React + Vite + Tailwind web app
│   ├── src/
│   ├── index.html
│   └── package.json
├── src/
│   ├── config.py               # Paths, constants, model settings
│   ├── asr/
│   │   ├── transcriber.py      # faster-whisper transcription with timestamps
│   │   └── diarizer.py         # MFCC clustering and pitch-based speaker labels
│   ├── nlp/
│   │   ├── textrank.py         # Extractive summarizer (TF-IDF graph + PageRank)
│   │   ├── abstractive.py      # DistilBART / BART / mT5 summarizer with chunking
│   │   ├── llm_summarizer.py   # Groq / Gemini / OpenAI structured summaries
│   │   ├── action_extractor.py # Offline rule-based action item extraction
│   │   ├── sentiment.py        # VADER sentiment over time
│   │   └── keywords.py         # TF-IDF keywords and keyphrases
│   ├── rag/
│   │   └── store.py            # Chunking, embeddings and ChromaDB index
│   ├── evaluation/
│   │   └── metrics.py          # ROUGE, compression ratio, Flesch Reading Ease
│   └── export/
│       └── report_generator.py # PDF and Word export
├── data/
│   ├── sample_meetings/        # Sample transcripts for quick testing
│   ├── audio/                  # Uploaded recordings (created at runtime)
│   ├── chroma/                 # Vector index (created at runtime)
│   └── meetings.db             # SQLite database (created at runtime)
├── exports/                    # Generated PDF/Word minutes
├── fonts/                      # Fonts for multilingual PDF rendering
├── tests/
│   ├── test_pipeline.py        # Unit tests for NLP, evaluation and export
│   ├── test_whisper_audio.py   # Synthetic-audio test for transcription
│   └── eval_rag.py             # RAG question-answering evaluation
├── legacy_streamlit/
│   └── app.py                  # Original Streamlit UI
├── requirements.txt
└── .env.example
```

---

## Getting Started

### Prerequisites
- Python 3.10 or newer (tested on 3.12)
- Node.js and npm (for the frontend)
- FFmpeg installed and available on your PATH

### 1. Install dependencies
```bash
pip install -r requirements.txt
playwright install chromium
```
Chromium (via Playwright) is used to render PDF minutes with correct Devanagari and Arabic/Urdu text shaping, using the fonts in `fonts/`.

### 2. Configure environment variables
Copy `.env.example` to `.env` and set any keys you have:
```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
GEMINI_API_KEY=
```
- With `GROQ_API_KEY` set, the backend uses Groq's free-tier LLM and retries automatically on HTTP 429 rate limits.
- With no API key, the pipeline falls back to the offline summarizer and rule-based action item extractor in `src/nlp/`.

### 3. Run the tests
```bash
python tests/test_pipeline.py
```

### 4. Start the backend
```bash
uvicorn backend.api:app --host 0.0.0.0 --port 8001 --reload
```
The API runs at `http://localhost:8001`, with interactive docs at `http://localhost:8001/docs`.

### 5. Start the frontend
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### Legacy Streamlit version
```bash
streamlit run legacy_streamlit/app.py
```

---

## Summarization Models

| Method | Model | Language | First-run download |
|---|---|---|---|
| Extractive | TextRank with `paraphrase-multilingual-MiniLM-L12-v2` embeddings | English, Hindi, Urdu and more | about 470 MB |
| Abstractive (local) | `philschmid/bart-large-cnn-samsum` | English only | about 1.6 GB |
| Abstractive (local) | `csebuetnlp/mT5_multilingual_XLSum` | Multilingual | about 1.2 to 2.3 GB |
| LLM | Groq (default), Gemini, OpenAI | Multilingual | none (API) |

- If the English-only BART model is requested on non-English audio, Brevora warns the user and routes the request to the LLM, recording both the requested and the used method.
- mT5 loads lazily, is cached, detects CUDA automatically and splits input into chunks of about 400 tokens by speaker turn. Expect roughly 30 to 90 seconds per run on CPU.

### Performance
- Transcription uses `faster-whisper` (CTranslate2) with `int8` on CPU and `float16` on CUDA GPUs, with `vad_filter=True`, `beam_size=2` and thread tuning.
- Models are preloaded at startup (`BREVORA_PRELOAD_MODELS=1` by default).
- Diarization runs in parallel when RAM allows, and is skipped when you select a single speaker.

---

## Ask Your Meetings (RAG Q&A)

Brevora can answer questions across all your meeting transcripts.

- **Indexing (`src/rag/store.py`):** transcripts are split into overlapping chunks of 3 to 6 speaker turns (about 200 to 300 words) with metadata (`meeting_id`, `title`, `date`, `speakers`, `start_time`, `end_time`). Chunks are embedded with `sentence-transformers` and stored in ChromaDB under `data/chroma/`.
- **Retrieval:** the top 5 chunks are found by cosine similarity with keyword re-ranking.
- **Answering:** Groq generates an answer using only the retrieved chunks and returns the sources. In the UI, clicking a source jumps to that segment of the transcript.

| Endpoint | Purpose |
|---|---|
| `POST /api/ask` | Body `{question, meeting_id?}`. Returns `{answer, sources}`. |
| `POST /api/rag/index` | Indexes all SQLite meetings not yet in ChromaDB. |
| `GET /api/rag/status` | Returns the number of indexed meetings and chunks. |

If you are upgrading from an English-only index, click **Index Existing** in the UI (or call `POST /api/rag/index`) to re-index with the multilingual model.

Evaluate retrieval quality with your own question set:
```bash
python tests/eval_rag.py --eval-file path/to/questions.json
```

---

## How It Works

### TextRank (extractive summarization)
Sentences are the nodes of a graph, and edge weights are the cosine similarity between sentence vectors:

$$\text{Sim}(S_i, S_j) = \frac{\mathbf{v}_i \cdot \mathbf{v}_j}{\|\mathbf{v}_i\| \|\mathbf{v}_j\|}$$

PageRank then scores each sentence, with damping factor $d = 0.85$, until scores change by less than $10^{-4}$:

$$\text{Score}(V_i) = (1 - d) + d \sum_{V_j \in \text{In}(V_i)} \frac{w_{ji}}{\sum_{V_k \in \text{Out}(V_j)} w_{jk}} \text{Score}(V_j)$$

The highest-scoring sentences form the summary. Because they are copied from the transcript, nothing is invented.

### Long meetings
Long transcripts exceed the token limits of transformer models, so Brevora splits them into windows (about 450 words, cut at speaker-turn boundaries), summarizes each, and combines the results in a second pass.

### Speaker diarization
1. Each speech segment is converted to a 40-dimensional MFCC feature vector (mean and standard deviation).
2. Agglomerative clustering with cosine distance groups segments from the same speaker.
3. Pitch ($F_0$) is estimated over voiced frames within 65 to 350 Hz. A median below 165 Hz is labelled male (M) and 165 Hz or above female (F).
4. Speakers are numbered in order of first appearance: M1, M2... and F1, F2...

Pitch-based labelling is a simple heuristic and will be wrong for some voices.

### Action item extraction
The offline extractor looks for modal verbs ("will", "shall", "assigned to"), imperative phrases and time expressions ("by Friday", "3 PM today"), and links them to the speaker. With an API key, the LLM extracts assignees, deadlines and priorities.

### Evaluation metrics
- **ROUGE-1 / ROUGE-2:** unigram / bigram overlap with a reference summary.
- **ROUGE-L:** longest common subsequence.
- **Compression ratio:** summary length compared with the source.
- **Flesch Reading Ease:** $206.835 - 1.015 \times \frac{\text{words}}{\text{sentences}} - 84.6 \times \frac{\text{syllables}}{\text{words}}$

---

## Results

<!-- TODO: add your measured results here. Suggested table:
| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Compression |
| TextRank | | | | |
| BART | | | | |
| LLM | | | | |
Also add transcription time per minute of audio, and RAG hit rate from tests/eval_rag.py.
-->

---

## Limitations

- Pitch-based speaker gender labelling is a heuristic and can be wrong.
- Local abstractive models download large files on first run and are slow on CPU.
- The English-only BART model is not used for non-English audio.
- Output quality depends on audio quality and background noise.

---

## Credits

Built as a final-year project using Python, FastAPI, React, faster-whisper, Hugging Face Transformers, sentence-transformers, ChromaDB, scikit-learn, NLTK and SQLite.