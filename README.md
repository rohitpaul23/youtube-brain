<div align="center">

# 🧠 YouTube Brain

### Ask any YouTube channel anything. Get answers with timestamped citations.

[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)](https://python.org)
[![React](https://img.shields.io/badge/React-18+-61DAFB?style=flat-square&logo=react)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector_store-DC244C?style=flat-square)](https://qdrant.tech)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Cost](https://img.shields.io/badge/Running_cost-$0/month-brightgreen?style=flat-square)](#zero-cost-stack)

[Demo](#demo) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Deploy](#deployment) · [Contributing](#contributing)

</div>

---

## What is this?

YouTube Brain is an open-source RAG (Retrieval-Augmented Generation) application that indexes any YouTube channel's transcripts and lets you ask questions about the content — getting grounded, cited answers with clickable timestamps that jump directly to the moment in the video.

**You type:** *"What did Andrej Karpathy say about how transformers handle positional encoding?"*

**You get:**

> Karpathy explains that positional encoding is added to token embeddings before the attention layers because self-attention is permutation-invariant on its own [Let's build GPT at **34:21** ↗]. He notes that the original Transformer paper used sinusoidal encodings, but modern models commonly use learned positional embeddings instead [Neural Networks: Zero to Hero at **1:02:45** ↗].

Every citation is a link that opens the video at that exact second.

---

## Demo

> *Demo GIF goes here — record after Week 3 milestone*

**Live demo:** [youtube-brain.vercel.app](https://youtube-brain.vercel.app) *(deployed after Week 4)*

Pre-indexed channels available in the demo:
- [@AndrejKarpathy](https://www.youtube.com/@AndrejKarpathy) — AI/ML deep dives
- [@3blue1brown](https://www.youtube.com/@3blue1brown) — Mathematics visualised
- [@YCombinator](https://www.youtube.com/@ycombinator) — Startup talks

---

## Features

- **Natural language Q&A** over any YouTube channel's full transcript history
- **Timestamped citations** — every claim linked to the exact second in the video
- **Hybrid retrieval** — combines semantic (embedding) and keyword (BM25) search so both "explain attention mechanisms" and "find every mention of GPT-4" work reliably
- **Cross-video synthesis** — answers draw from multiple videos when the topic spans them
- **Honest about gaps** — if the channel never covered a topic, it says so instead of hallucinating
- **Zero-cost stack** — runs on free tiers of all services, or entirely locally
- **Progress tracking** — live indexing status as videos are processed
- **Persistent indexes** — index a channel once, query it forever

---

## Zero-cost stack

Every component has a free path. No credit card required for personal use.

| Component | Technology | Free tier |
|---|---|---|
| Transcript fetching | `youtube-transcript-api` | Unlimited |
| Video metadata | YouTube Data API v3 | 10,000 units/day |
| Embeddings | `sentence-transformers` (local) | Unlimited |
| Vector store | Qdrant Cloud | 1GB free |
| Keyword search | `rank-bm25` (in-memory) | Unlimited |
| Re-ranking | `cross-encoder` (local) | Unlimited |
| LLM | Ollama local (default) | Unlimited |
| LLM (optional) | Claude API | $5 free credit |
| Backend hosting | Railway / Render | 500 hrs/month free |
| Frontend hosting | Vercel | Unlimited |

**Estimated running cost: $0/month** for personal or demo use.

---

## Quick start

### Prerequisites

- Python 3.11+
- Node.js 18+
- [Ollama](https://ollama.ai) installed and running (if using local LLM)
- A YouTube Data API v3 key (see setup below)

### 1. Clone and Install

```bash
git clone https://github.com/yourusername/youtube-brain.git
cd youtube-brain

# Install Backend dependencies
cd backend
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt

# Install Frontend dependencies
cd ../frontend
npm install
```

### 2. Configure Environment Variables (`.env`)

In the `backend` directory, create a `.env` file from the example:

```bash
cd ../backend
cp .env.example .env
```

Open `.env` and fill in the following variables:

1. **`YOUTUBE_API_KEY`**: Go to the [Google Cloud Console](https://console.cloud.google.com/), create a project, enable the **YouTube Data API v3**, and generate an API Key. Paste it here.
2. **`LLM_BACKEND`**:
   - Choose `ollama` to run the LLM locally for free. Make sure you install Ollama and run `ollama pull llama3.2:3b` (or your chosen model).
   - Choose `claude` to use Anthropic's Claude API. In this case, paste your API key in `CLAUDE_API_KEY`.
3. **`QDRANT_MODE`**:
   - Choose `local` for local execution (runs inside memory/local storage).
   - Choose `cloud` to use a free Qdrant Cloud cluster. Paste your cluster URL in `QDRANT_CLOUD_URL` and API key in `QDRANT_API_KEY`.

### 3. Pull the Ollama Model (If using local LLM)

Make sure Ollama is running on your machine, then download the default model:

```bash
ollama pull llama3.2:3b
```

### 4. Run the System

You can launch both the Backend API and the React Frontend simultaneously using the unified process manager at the root of the project:

```bash
# Make sure you are at the project root
cd ..
python launch_system.py
```

This will spin up:
- The FastAPI backend on `http://localhost:8000`
- The Vite/React frontend on `http://localhost:5173`

Once it launches, open [http://localhost:5173](http://localhost:5173) in your browser.

### 5. Index your first channel

1. Paste any YouTube channel URL (e.g. `https://www.youtube.com/@3blue1brown` or `https://www.youtube.com/@SamayRaina`)
2. Click **Index channel** — watch the progress bar and real-time backend logs on the right sidebar.
3. Once complete, select the channel from the sidebar list, type a question, and click **Ask**!

---

## How it works

YouTube Brain is a full RAG pipeline built from scratch. Here's the architecture:

```
OFFLINE (runs once per channel)
────────────────────────────────────────────────────
YouTube URL
  → Channel crawler (YouTube Data API)
  → Transcript fetcher (youtube-transcript-api)
  → Cleaner (remove ASR noise, filler words)
  → Chunker (300-token sliding window, timestamp preserved)
  → Embedder (all-MiniLM-L6-v2, local, free)
  → Qdrant vector store + BM25 index

ONLINE (every query)
────────────────────────────────────────────────────
User question
  → Dense retrieval (vector similarity, top-20)
  → Sparse retrieval (BM25, top-20)
  → RRF fusion (merge both lists)
  → Re-ranker (cross-encoder, top-5)
  → Prompt builder (XML chunks + grounding rules)
  → LLM (Ollama or Claude API)
  → Answer with [Video at MM:SS] citations + links
```

**Key design decisions explained:**

**Why hybrid retrieval?**  
Dense (semantic) search handles paraphrases: "explain backprop" finds "let me walk you through gradient computation". Sparse (BM25) search handles exact terms: "GPT-4o" or "attention is all you need" return exact matches. Using both via RRF fusion covers both failure modes.

**Why a re-ranker?**  
The embedding model scores query and chunk independently — it misses fine-grained relevance. The cross-encoder sees both together and re-scores the top-20 candidates with much higher precision. Result: the 5 chunks injected into the LLM are the truly most relevant, not just approximately relevant.

**Why timestamp-preserving chunking?**  
Every chunk is created with its `start_second` intact from the original YouTube transcript segment data. This means citations can link directly to `https://youtu.be/{id}?t={seconds}` — the exact moment the content was said.

**Why strict grounding rules?**  
The system prompt prohibits the LLM from using parametric memory. Every claim must map to a retrieved chunk. This eliminates the most dangerous failure mode: the LLM confidently answering from training data rather than the actual video content.

---

## Project structure

```
youtube-brain/
├── backend/
│   ├── ingest/
│   │   ├── crawler.py          # channel → video list
│   │   ├── fetcher.py          # video → transcript segments
│   │   ├── cleaner.py          # denoise transcript
│   │   └── chunker.py          # segments → timestamped chunks
│   ├── indexing/
│   │   ├── embedder.py         # chunks → vectors
│   │   ├── vector_store.py     # Qdrant interface
│   │   └── bm25_store.py       # BM25 build/search
│   ├── retrieval/
│   │   ├── dense.py            # vector search
│   │   ├── sparse.py           # BM25 search
│   │   ├── fusion.py           # RRF
│   │   └── reranker.py         # cross-encoder
│   ├── generation/
│   │   ├── prompt.py           # XML prompt builder
│   │   └── llm.py              # Ollama + Claude switch
│   ├── api/
│   │   └── main.py             # FastAPI app
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   └── components/
│   │       ├── IndexForm.jsx
│   │       ├── QueryBox.jsx
│   │       ├── Answer.jsx
│   │       └── SourceCard.jsx
│   └── package.json
├── docs/
│   ├── 01_WHAT_WE_ARE_BUILDING.md
│   ├── 02_IMPLEMENTATION_PLAN.md
│   └── README.md               ← you are here
└── docker-compose.yml
```

---

## API reference

### `POST /index`

Start indexing a YouTube channel.

```json
{
  "channel_id": "UCXUPKJO5MFQKMBV6w0TIUXA",
  "max_videos": 100
}
```

Response:
```json
{ "status": "started", "channel_id": "UCXUPKJO5MFQKMBV6w0TIUXA" }
```

---

### `GET /index/status/{channel_id}`

Poll indexing progress.

```json
{
  "status": "indexing",
  "progress": 47,
  "total": 100
}
```

Status values: `not_started` → `fetching` → `indexing` → `building_bm25` → `complete`

---

### `POST /query`

Ask a question.

```json
{
  "query": "What does Karpathy say about batch normalisation?",
  "channel_id": "UCXUPKJO5MFQKMBV6w0TIUXA"
}
```

Response:
```json
{
  "answer": "Karpathy explains batch normalisation as... [Video at 45:12]",
  "sources": [
    {
      "video_title": "Let's build GPT",
      "start": 2712.0,
      "youtube_url": "https://youtu.be/kCc8FmEb1nY?t=2712",
      "text": "batch norm normalises the activations..."
    }
  ]
}
```

---

## Deployment

### Backend (Railway — free)

```bash
# Install Railway CLI
npm install -g @railway/cli
railway login
cd backend
railway init
railway up
```

Set environment variables in Railway dashboard. Switch `QDRANT_MODE=cloud` and add your Qdrant Cloud credentials.

### Frontend (Vercel — free)

```bash
npm install -g vercel
cd frontend
vercel
```

Set `VITE_API_URL` to your Railway backend URL.

### Qdrant Cloud (free 1GB)

1. Sign up at [cloud.qdrant.io](https://cloud.qdrant.io) — no credit card
2. Create a free cluster
3. Copy the cluster URL and API key to your `.env`

---

## Roadmap

**v1 (current)**
- [x] Channel indexing with progress tracking
- [x] Hybrid retrieval (dense + BM25 + RRF)
- [x] Cross-encoder re-ranking
- [x] Timestamped citation deep links
- [x] Zero-cost deployment

**v2 (planned)**
- [ ] Playlist indexing (not just full channels)
- [ ] Multi-language support (index non-English channels)
- [ ] Whisper fallback for videos with no captions
- [ ] RAGAS evaluation dashboard (score answer quality)
- [ ] Incremental re-indexing (detect new videos, index only the delta)
- [ ] Shareable channel indexes (pre-index popular channels, share with all users)
- [ ] Chrome extension (ask questions while watching)

---

## Contributing

Contributions are welcome. The project is structured so each pipeline stage is an independent module — if you want to improve the chunker, you only need to touch `backend/ingest/chunker.py`.

```bash
# Run tests
cd backend
pytest tests/

# Run with hot reload
uvicorn api.main:app --reload
```

Please open an issue before starting a large change so we can discuss the approach.

---

## Learning context

This project was built as part of a structured RAG learning curriculum covering:

- **Chapter 2** — Chunking strategy (sliding window, timestamp preservation)
- **Chapter 3** — Embedding models (MiniLM, contrastive training, query-doc asymmetry)
- **Chapter 4** — Vector stores (Qdrant, HNSW, ANN search)
- **Chapter 5** — Retrieval strategies (hybrid, BM25, RRF, re-ranking)
- **Chapter 6** — Prompt construction (XML injection, grounding rules, citation)
- **Chapter 7** — Evaluation and advanced patterns

If you're learning RAG and want to understand why every design decision was made, read the [`docs/`](docs/) folder — it's a full technical explanation of the entire pipeline with alternatives and trade-offs at each step.

---

## License

MIT — do whatever you want with it.

---

<div align="center">
Built to learn RAG by building something real.
<br/>
If this helped you, star the repo ⭐
</div>
