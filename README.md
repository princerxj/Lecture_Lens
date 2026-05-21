# 🎙️ LectureLens — AI Lecture-to-Notes Engine

A web-based platform that converts lecture audio/video into structured, hierarchical notes using **Whisper** (Speech-to-Text) and **distilBART** (Summarization) — both running **fully locally** on your machine.

---

## 📐 Architecture Overview

```
User uploads audio/video (frontend)
        ↓
FastAPI receives file → saves to /uploads
        ↓
Background task starts (FastAPI BackgroundTasks — no Celery needed)
        ↓
[Stage 1] MoviePy extracts audio track
        ↓
[Stage 2] Whisper-small transcribes audio → full transcript
        ↓
[Stage 3] Transcript chunked into 5-min segments (sentence-boundary aware)
        ↓
[Stage 4] distilBART summarizes each chunk (local DL inference)
        ↓
[Stage 5] Regex pipeline extracts key definitions from each chunk
        ↓
[Stage 6] T5 / heuristic question generation for exam prep
        ↓
[Stage 7] ROUGE scores computed for evaluation
        ↓
Frontend polls /api/status/{id} → displays structured notes
```

---

## 🧠 Deep Learning Models Used

| Component | Model | Size | Runs on |
|---|---|---|---|
| Speech-to-Text | `openai/whisper-small` | ~461 MB | CPU (local) |
| Summarization | `sshleifer/distilbart-cnn-12-6` | ~600 MB | CPU (local) |
| Question Gen | `mrm8488/t5-base-finetuned-question-generation-ap` | ~850 MB | CPU (local) |

All models are downloaded automatically on first run via HuggingFace Hub.

---

## ⚙️ System Requirements

- **OS:** Windows 10/11 (WSL2 optional), macOS, Linux
- **Python:** 3.10 or 3.11 (recommended)
- **RAM:** 8 GB minimum, **16 GB recommended**
- **Storage:** ~3 GB free (for model weights)
- **FFmpeg:** Required for audio processing (see below)

---

## 🚀 Installation (Step by Step)

### Step 1 — Install FFmpeg

FFmpeg is required by Whisper and MoviePy for audio processing.

**Windows:**
1. Download FFmpeg from https://ffmpeg.org/download.html
2. Extract and add the `bin` folder to your system PATH
3. Verify: open CMD and run `ffmpeg -version`

**macOS:**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update && sudo apt install ffmpeg
```

---

### Step 2 — Clone / Extract the Project

If you downloaded the ZIP:
```bash
unzip lecture-notes-engine.zip
cd lecture-notes-engine
```

---

### Step 3 — Create a Python Virtual Environment

```bash
cd backend
python -m venv venv
```

**Activate the environment:**

| Platform | Command |
|---|---|
| Windows CMD | `venv\Scripts\activate` |
| Windows PowerShell | `venv\Scripts\Activate.ps1` |
| macOS / Linux | `source venv/bin/activate` |

You should see `(venv)` in your terminal prompt.

---

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ This installs PyTorch (CPU), Whisper, Transformers, and FastAPI.
> First install may take **5–10 minutes** depending on your connection.
>
> If you hit a PyTorch install error, install it manually first:
> ```bash
> pip install torch==2.3.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cpu
> ```
> Then run `pip install -r requirements.txt` again.

---

### Step 5 — Start the Backend Server

Make sure your virtual environment is activated, then from the `backend/` folder:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

The API docs are available at: **http://localhost:8000/docs**

---

### Step 6 — Open the Frontend

Simply open the frontend file in your browser:

```
frontend/index.html
```

Double-click it in File Explorer, or open it via your browser:
```
File → Open File → navigate to frontend/index.html
```

---

## 📱 Using the App

1. **Upload** a lecture file (MP3, MP4, WAV, M4A, OGG, WEBM, MKV, FLAC)
2. Click **⚡ Generate Notes**
3. Watch real-time progress updates
4. View your structured output across 5 tabs:
   - **📋 Summary** — hierarchical notes per segment
   - **📖 Definitions** — key terms extracted automatically
   - **❓ Exam Questions** — generated practice questions
   - **📝 Transcript** — full text of the lecture
   - **📊 Metrics** — ROUGE evaluation scores
5. **Download** as JSON or Markdown

---

## ⏱️ Processing Time Estimates

| Lecture Length | Transcription | Summarization | Total |
|---|---|---|---|
| 10 min | ~2–4 min | ~1–2 min | ~3–6 min |
| 30 min | ~6–12 min | ~3–5 min | ~9–17 min |
| 60 min | ~15–25 min | ~6–10 min | ~21–35 min |

> First run is slower — models are downloaded and cached to disk.
> Subsequent runs use the cached models and start much faster.

---

## 🗂️ Project Structure

```
lecture-notes-engine/
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── requirements.txt         # Python dependencies
│   ├── pipeline.log             # Auto-generated log file
│   ├── uploads/                 # Temp storage for uploads (auto-created)
│   ├── outputs/                 # Output storage (auto-created)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py            # API endpoints (upload, status, result)
│   │   └── job_store.py         # In-memory job tracking
│   ├── models/
│   │   ├── __init__.py
│   │   ├── whisper_model.py     # Whisper STT wrapper
│   │   └── bart_model.py        # distilBART summarization + QGen
│   ├── workers/
│   │   ├── __init__.py
│   │   └── pipeline.py          # Full pipeline orchestrator
│   └── utils/
│       ├── __init__.py
│       ├── audio_extractor.py   # MoviePy audio extraction
│       ├── chunker.py           # Intelligent transcript chunking
│       └── evaluator.py         # WER + ROUGE metrics
└── frontend/
    └── index.html               # Single-page web UI
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload lecture file, returns `job_id` |
| `GET` | `/api/status/{job_id}` | Poll job progress (0–100%) |
| `GET` | `/api/result/{job_id}` | Get final structured notes JSON |
| `GET` | `/api/jobs` | List all processed jobs |
| `GET` | `/health` | Server health check |
| `GET` | `/docs` | Interactive API documentation |

---

## 📊 Evaluation Metrics

The system automatically computes:

- **ROUGE-1** — Unigram overlap between original chunk and summary
- **ROUGE-2** — Bigram overlap (phrase-level similarity)
- **ROUGE-L** — Longest common subsequence
- **WER** — Word Error Rate (available when ground-truth transcripts are provided)

These are logged to `pipeline.log` and displayed in the Metrics tab.

---

## 🛠️ Configuration

You can change model sizes by editing `backend/models/whisper_model.py`:

```python
_model_name = "small"   # Options: tiny, base, small, medium
```

And `backend/models/bart_model.py`:

```python
_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
# Alternative: "facebook/bart-base" (faster, slightly lower quality)
```

---

## 🐛 Troubleshooting

**"FFmpeg not found" error**
→ Install FFmpeg and make sure it's in your system PATH. Restart your terminal after installing.

**"Cannot connect to backend" in browser**
→ Make sure `uvicorn` is running. Check the terminal for errors.

**Out of memory during summarization**
→ Switch to `facebook/bart-base` or `sshleifer/distilbart-cnn-6-6` in `bart_model.py`

**Slow transcription**
→ Use `whisper-tiny` or `whisper-base` for faster (lower accuracy) results

**Windows: PowerShell script execution error**
→ Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

---

## 🚀 Deploying to Render (Optional)

1. Push the `backend/` folder to a GitHub repo
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Note: Whisper/BART won't run on Render free tier — use HuggingFace Inference API for cloud deployment

---

## 📚 Academic References

- Radford et al. (2022) — *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper)
- Lewis et al. (2020) — *BART: Denoising Sequence-to-Sequence Pre-training* (BART)
- Shleifer & Rush (2020) — *Pre-trained Summarization Distillation* (distilBART)
- Lin (2004) — *ROUGE: A Package for Automatic Evaluation of Summaries*

---

## 👨‍💻 Author

Built as a 3rd-year AI/ML project.
Models: Whisper (OpenAI) + distilBART (HuggingFace) — running 100% locally.
