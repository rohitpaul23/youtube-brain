# YouTube Brain — Implementation Plan

## Overview

The system has two distinct pipelines that never overlap in their concerns:

- **Offline pipeline** — runs once per channel, builds the searchable index
- **Online pipeline** — runs on every user query, retrieves and generates the answer

Understanding this separation is critical. Every architectural decision in the offline pipeline is about index quality. Every decision in the online pipeline is about retrieval precision and answer faithfulness.

---

## The zero-cost constraint and how we satisfy it

Before the tech choices make sense, the constraint must be clear. Every component must have a free tier that covers personal/demo use with no credit card required.

| What we need | Free solution | Limit before cost kicks in |
|---|---|---|
| Embeddings | `sentence-transformers` running locally OR Hugging Face Inference API | Local = unlimited; HF API = 30k req/month |
| Vector store | Qdrant (local file mode for dev, Qdrant Cloud free tier for prod) | 1GB storage free on cloud |
| BM25 index | `rank-bm25` Python library (in-memory, serialised to disk) | Unlimited |
| LLM for generation | Claude API via Anthropic free tier OR Ollama (local) | Anthropic: $5 free credit; Ollama: unlimited local |
| Backend hosting | Railway free tier or Render free tier | 500 hrs/month free on Railway |
| Frontend hosting | Vercel free tier | Unlimited for static/serverless |
| Transcript fetching | `youtube-transcript-api` — no API key needed, scrapes YouTube | Unlimited (rate-limited by YouTube) |
| Video metadata | YouTube Data API v3 | 10,000 units/day free (enough for ~200 videos/day) |

**Total cost: $0/month** for personal or demo use. The only scenario where cost appears is if you have thousands of daily active users hitting the LLM endpoint — at which point the app is successful enough to monetise.

---

## Full pipeline diagram (text)

```
OFFLINE PIPELINE (runs once per channel)
─────────────────────────────────────────────────────────────────
YouTube URL
    │
    ▼
[Step 1] Channel crawler
    YouTube Data API v3 → list of {video_id, title, published_at}
    │
    ▼
[Step 2] Transcript fetcher
    youtube-transcript-api → list of {text, start, duration} per video
    Skip videos with no transcript
    │
    ▼
[Step 3] Transcript cleaner
    Remove filler words, fix ASR noise, normalise whitespace
    │
    ▼
[Step 4] Semantic chunker
    Sliding window (300 tokens, 50 overlap)
    Each chunk carries: text, start_sec, end_sec, video_id, title, url+timestamp
    │
    ▼
[Step 5] Embedding model
    sentence-transformers/all-MiniLM-L6-v2 (free, local, fast)
    Each chunk → 384-dim dense vector
    │
    ├──► [Step 6a] Qdrant vector store
    │        Stores vectors + full payload metadata
    │
    └──► [Step 6b] BM25 index
             rank-bm25 on tokenised chunk texts
             Serialised to disk as .pkl file per channel

ONLINE PIPELINE (runs on every query)
─────────────────────────────────────────────────────────────────
User query (text)
    │
    ▼
[Step 7] Query processor
    Clean query, optionally expand with HyDE
    │
    ├──► [Step 8a] Dense retrieval
    │        Embed query → cosine search in Qdrant → top-20
    │
    └──► [Step 8b] Sparse retrieval
             BM25 score query against corpus → top-20
    │
    ▼
[Step 9] RRF fusion
    Merge both lists → unified top-20 by reciprocal rank score
    │
    ▼
[Step 10] Re-ranker
    cross-encoder/ms-marco-MiniLM-L-6-v2 (free, local)
    Re-score all 20 candidates jointly with query → top-5
    │
    ▼
[Step 11] Prompt builder
    System prompt (grounding rules) +
    XML-delimited chunks with metadata +
    User question
    │
    ▼
[Step 12] LLM (Claude API or Ollama local)
    temperature=0, grounded generation, inline citations
    │
    ▼
Answer with [Video Title at MM:SS] citations
    + clickable https://youtu.be/{id}?t={sec} deep links
```

---

## Step-by-step breakdown

---

### Step 1 — Channel crawler

**What it does:** Takes a YouTube channel URL and returns a list of all video IDs with metadata.

**SOTA approach we use:** YouTube Data API v3 with pagination through the uploads playlist.

**Why this approach:** The uploads playlist is the canonical way to list all videos for a channel — it's the only method that returns the complete history without hitting quota-expensive search endpoints.

```
Input:  https://www.youtube.com/@AndrejKarpathy
Output: [{video_id, title, published_at, duration}, ...]
```

**Alternatives:**

| Alternative | Pros | Cons |
|---|---|---|
| `yt-dlp --flat-playlist` | No API key needed, gets more metadata | Slower, breaks when YouTube changes HTML, against ToS technically |
| Scrapy/BeautifulSoup scraper | No API key | Fragile, breaks often, higher ban risk |
| YouTube Data API v3 (our choice) | Stable, official, generous free quota | Requires one-time API key setup (free) |

**Quota cost:** 1 unit per video listed. At 10,000 free units/day, you can list 10,000 videos per day — far more than any reasonable channel.

---

### Step 2 — Transcript fetcher

**What it does:** Fetches the full timestamped transcript for each video.

**SOTA approach we use:** `youtube-transcript-api` Python library. This library fetches the transcript XML directly from YouTube's internal endpoint — the same data YouTube uses for closed captions. No API key required.

```
Input:  video_id = "kCc8FmEb1nY"
Output: [{text: "so let's now talk about", start: 124.5, duration: 2.1}, ...]
```

**What "start" gives us:** Every segment has a start time in seconds. This is the foundation of all timestamp citations. We must preserve this through chunking.

**Alternatives:**

| Alternative | Pros | Cons |
|---|---|---|
| `youtube-transcript-api` (our choice) | Free, no API key, returns timestamps | Relies on YouTube having auto-generated or manual captions |
| OpenAI Whisper (local) | Works on any video, handles no-caption videos | Requires downloading video audio, 10-100x slower, needs GPU for speed |
| AssemblyAI / Deepgram API | Fast, accurate, multilingual | Paid ($0.37/hour of audio — not free) |
| YouTube Data API captions endpoint | Official | Only works for channels you own, not public channels |

**Handling missing transcripts:** Some videos have captions disabled. We skip them silently and log the count. In practice, >85% of English educational content has auto-generated captions.

---

### Step 3 — Transcript cleaner

**What it does:** Cleans the raw ASR (automatic speech recognition) output before it goes into the index.

**Why this matters:** Auto-generated transcripts are noisy. They contain:
- Filler words ("um", "uh", "you know", "like", "basically")
- Repeated words from ASR uncertainty
- Missing punctuation (ASR doesn't know where sentences end)
- Occasional wrongly transcribed words

If you embed this noise directly, your embedding model wastes capacity on meaningless tokens. Cleaning improves the embedding quality of the resulting chunks.

**What we clean:**
1. Remove filler words (regex pattern against a curated list)
2. Strip leading/trailing whitespace from each segment
3. Normalise multiple spaces to single space
4. Optional: add sentence boundaries using a lightweight model (`pysbd`)

**Alternatives for sentence boundary detection:**

| Alternative | Pros | Cons |
|---|---|---|
| `pysbd` (our choice) | Lightweight, no ML model, rule-based | Not perfect on spoken text |
| spaCy sentence segmenter | Accurate | Heavy dependency (70MB model download) |
| NLTK punkt tokenizer | Widely used | Needs punkt model download |
| Skip it | Faster | Chunks may start/end mid-sentence more often |

---

### Step 4 — Semantic chunker

**What it does:** The most important step. Splits the cleaned transcript into chunks that are: small enough to embed precisely, large enough to contain complete thoughts, and always carry timestamp metadata.

**SOTA approach we use:** Sliding window chunker with timestamp preservation. This is custom code, not a library — because standard chunkers like LangChain's `RecursiveCharacterTextSplitter` destroy timestamp metadata.

**Parameters:**
- `target_tokens = 300` (roughly 200-400 words of spoken English — one coherent "thought")
- `overlap_tokens = 50` (prevents answer boundary failures)
- `chars_per_token ≈ 4.5` (approximate conversion for English)

**Why 300 tokens for speech:** Written text and spoken text chunk differently. Spoken word at average pace covers fewer unique concepts per 300 tokens than dense written text. 300 tokens ≈ 90 seconds of speech ≈ one complete explanation of one idea. This is the sweet spot for embedding quality.

**What each chunk stores:**
```python
{
  "text": "...",           # cleaned transcript text
  "start": 124.5,          # seconds from video start
  "end": 208.3,
  "video_id": "kCc8FmEb1nY",
  "video_title": "Let's build GPT: from scratch, in code, spelled out.",
  "youtube_url": "https://youtu.be/kCc8FmEb1nY?t=124",
  "channel_id": "UCXUPKJO5MFQKMBV6w0TIUXA",
  "published_at": "2023-01-17"
}
```

**Alternatives:**

| Alternative | Pros | Cons |
|---|---|---|
| Sliding window (our choice) | Simple, preserves timestamps, predictable | Doesn't detect semantic topic shifts |
| Semantic chunking (embedding similarity drop) | Finds natural topic boundaries | Requires an embedding pass before the main embedding pass — double cost |
| LangChain `RecursiveCharacterTextSplitter` | Easy to use | Destroys timestamp metadata unless you patch it |
| Fixed sentence count (5 sentences per chunk) | Linguistically cleaner | Spoken transcripts have no reliable sentence boundaries |

---

### Step 5 — Embedding model

**What it does:** Converts each chunk's text into a dense vector that captures its semantic meaning.

**SOTA approach we use:** `sentence-transformers/all-MiniLM-L6-v2`

**Why this model specifically for zero-cost:**
- Runs entirely locally — no API calls, no cost
- 384-dimensional vectors (small enough to store cheaply, large enough for good quality)
- 22MB model size (downloads once, cached)
- 14,000 sentences/second on CPU — fast enough to index 500 videos in ~10 minutes
- Strong MTEB benchmark score for its size class

**Full embedding model comparison:**

| Model | Dims | Size | Speed (CPU) | Quality (MTEB) | Cost | Best for |
|---|---|---|---|---|---|---|
| `all-MiniLM-L6-v2` (our choice) | 384 | 22MB | Very fast | 56.3 | Free/local | Zero-cost default |
| `all-mpnet-base-v2` | 768 | 420MB | Medium | 57.8 | Free/local | Better quality, same cost |
| `bge-large-en-v1.5` | 1024 | 1.3GB | Slow on CPU | 64.2 | Free/local | Best open-source quality |
| `text-embedding-3-small` | 1536 | API | Fast | ~62 | $0.02/1M tokens | Best quality-cost balance if using paid |
| `text-embedding-3-large` | 3072 | API | Fast | 64.6 | $0.13/1M tokens | Maximum quality, costs money |

**Cost calculation for zero-cost option:**  
A 200-video channel ≈ 40,000 chunks. At `all-MiniLM-L6-v2` speeds: 40,000 ÷ 14,000 = **~3 minutes on CPU**. Cost: **$0**.

**When to upgrade:**  
If you later want to charge users and can afford a small API budget, switch to `text-embedding-3-small`. For 40,000 chunks: 40,000 × 300 tokens ≈ 12M tokens × $0.02/1M = **$0.24 per channel indexed**. Still negligible.

---

### Step 6a — Vector store (Qdrant)

**What it does:** Stores all chunk vectors and their metadata. Enables fast approximate nearest-neighbor search at query time.

**SOTA approach we use:** Qdrant in local file mode for development, Qdrant Cloud free tier for production deployment.

**Why Qdrant over alternatives:**
- Local mode: zero dependencies, single Python install, stores to local disk
- Cloud free tier: 1GB storage (enough for ~500,000 chunks), no credit card
- Built-in metadata filtering: filter by `channel_id`, `video_id`, `published_at` before vector search
- Payload storage: stores the full chunk text and metadata alongside vectors, so you don't need a separate database

**Vector store comparison:**

| Store | Free tier | Local dev | Metadata filter | Self-host | Best for |
|---|---|---|---|---|---|
| **Qdrant** (our choice) | 1GB cloud free | Yes (file mode) | Yes, powerful | Yes | Zero-cost with cloud option |
| Chroma | Unlimited local | Yes | Basic | Yes | Prototyping only |
| pgvector | Unlimited (self-host) | Via Docker | Full SQL | Yes | If you already run Postgres |
| Pinecone | 2GB free | No | Yes | No | Managed, no infra ops |
| Weaviate | Sandbox free | Via Docker | Yes, GraphQL | Yes | Complex multi-tenant apps |
| FAISS | Unlimited | Yes (library) | No (manual) | Yes | Maximum control, no server needed |

**Storage calculation:**  
`all-MiniLM-L6-v2` produces 384-dim float32 vectors = 384 × 4 bytes = 1.5KB per vector.  
40,000 chunks × 1.5KB = **60MB of vectors**. Plus metadata payload ≈ 200 bytes per chunk = 8MB.  
Total per 200-video channel: **~70MB** — well within the 1GB Qdrant free tier.

---

### Step 6b — BM25 index

**What it does:** Builds a keyword-based sparse retrieval index alongside the vector index. Handles exact term matching that dense retrieval misses.

**SOTA approach we use:** `rank-bm25` Python library. Build index at ingest time, serialise to disk as a `.pkl` file per channel.

**Why BM25 matters for YouTube:**  
When a user searches for "what did he say about GPT-4o", dense retrieval may miss chunks that literally say "GPT-4o" because the embedding model treats it as a rare token with an uncertain vector. BM25 scores exact string matches highly by design. The two methods cover each other's blind spots.

**Alternatives:**

| Alternative | Pros | Cons |
|---|---|---|
| `rank-bm25` (our choice) | Zero-cost, pure Python, no server | Loads full index into memory (~100MB for 40k chunks) |
| Elasticsearch | Industry standard, distributed | Heavy, requires Java, overkill for this project |
| OpenSearch | Like Elasticsearch, open-source | Same heaviness problem |
| Typesense | Lightweight, fast, free self-host | Extra server to manage |
| SQLite FTS5 | Built into Python stdlib | Less tunable than BM25 |

---

### Steps 7–9 — Query processing, dual retrieval, RRF fusion

**What happens:**
1. User query comes in as a string
2. Both retrievers run in parallel (or sequentially for simplicity in v1)
3. Dense retriever: embed query → Qdrant search filtered by `channel_id` → top-20 with scores
4. Sparse retriever: tokenise query → BM25 score against channel corpus → top-20 with scores
5. RRF fusion: for each unique chunk, sum `1/(60 + rank)` across both lists → sort → top-20 fused candidates

**Why parallel retrieval matters:**  
Dense-only: misses exact terms, rare identifiers, names  
Sparse-only: misses synonyms, paraphrases, semantic similarity  
Hybrid: catches both classes of relevant content

**Optional enhancement — HyDE (Hypothetical Document Embeddings):**  
Before retrieving, ask the LLM to write a hypothetical 2-sentence answer. Embed that instead of the raw query. Reason: a hypothetical answer uses the same declarative language style as transcript chunks, closing the query-document asymmetry gap. Cost: one extra LLM call. Implement as an opt-in flag.

---

### Step 10 — Re-ranker

**What it does:** Takes the top-20 fused candidates and re-scores each one by processing the (query, chunk) pair jointly through a cross-encoder.

**SOTA approach we use:** `cross-encoder/ms-marco-MiniLM-L-6-v2` from sentence-transformers. Runs locally, free.

**Why re-ranking matters:**  
The bi-encoder (embedding model) scores query and chunk independently. It misses fine-grained interactions. The cross-encoder sees "what did Karpathy say about batch normalisation?" and "we apply batch norm across the feature dimension, not the batch dimension" simultaneously — it can directly model relevance.

**Cost of re-ranking:**  
20 pairs × ~400 tokens each = ~8,000 tokens through a small 22MB model. On CPU: ~200ms. Acceptable latency.

**Re-ranker alternatives:**

| Model | Size | Speed | Quality | Cost |
|---|---|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (our choice) | 22MB | Fast CPU | Good | Free/local |
| `cross-encoder/ms-marco-electra-base` | 440MB | Slow CPU | Better | Free/local |
| Cohere Rerank API | API call | Fast | Excellent | $1/1000 queries — not free |
| `bge-reranker-large` | 1.3GB | Slow CPU | Excellent | Free/local, needs good hardware |

---

### Step 11 — Prompt construction

**Structure:**

```
[SYSTEM PROMPT]
You are an assistant that answers questions strictly from YouTube video transcripts.
Rules:
1. Only use information from the provided transcript excerpts.
2. Cite every claim as [Video Title at MM:SS].
3. If transcripts don't answer the question, say so explicitly.
4. Never add information from outside the provided transcripts.
5. Reproduce quotes exactly as they appear in the transcripts.
Format: Direct answer → Supporting evidence → Source list with links.

[RETRIEVED CONTEXT - XML format]
<transcripts>
  <excerpt index="1">
    <video>Let's build GPT: from scratch</video>
    <timestamp>34:21</timestamp>
    <url>https://youtu.be/kCc8FmEb1nY?t=2061</url>
    <text>so positional encoding is added to give...</text>
  </excerpt>
  ...
</transcripts>

[USER QUESTION]
What did Karpathy say about positional encoding?
```

**Why XML for chunk delimiters:**  
Claude handles XML structure natively and well. XML tags give unambiguous chunk boundaries even when chunk text contains newlines or special characters. The `index` attribute maps directly to inline citations.

---

### Step 12 — LLM generation

**SOTA approach we use (zero-cost):** Two options, both free:

**Option A — Ollama (local, truly free forever):**  
Run `llama3.2:3b` or `qwen2.5:3b` locally via Ollama. Zero API cost. Works offline. Limitation: requires 4GB RAM minimum, quality is lower than Claude.

**Option B — Claude API (free trial credit):**  
Anthropic gives $5 free credit on signup. At ~$0.003 per query for `claude-haiku-3-5` (cheapest Claude model), $5 = ~1,600 free queries. Good for demo/portfolio. Model string: `claude-haiku-4-5`.

**LLM comparison for this use case:**

| Model | Cost | Quality | Speed | Grounding reliability | Recommendation |
|---|---|---|---|---|---|
| `llama3.2:3b` via Ollama | Free forever | Decent | Fast local | Good with strong prompt | Zero-cost default |
| `qwen2.5:7b` via Ollama | Free forever | Good | Medium local | Good | Better quality, needs more RAM |
| `claude-haiku-4-5` | $0.001/1k tokens | Very good | Fast API | Excellent | Best quality at low cost |
| `claude-sonnet-4-6` | $0.003/1k tokens | Excellent | Fast API | Excellent | Production quality |
| `gpt-4o-mini` | $0.0002/1k input | Good | Fast API | Good | OpenAI alternative |
| `gemini-flash-1.5` | Free tier exists | Good | Fast | Good | Google alternative |

**Our architecture decision:** Ship with Ollama as default (zero-cost, always works). Add Claude API as an environment-variable override for users who want better quality and have API credit.

---

## Project folder structure

```
youtube-brain/
├── backend/
│   ├── ingest/
│   │   ├── crawler.py          # YouTube Data API channel crawler
│   │   ├── fetcher.py          # youtube-transcript-api wrapper
│   │   ├── cleaner.py          # filler word removal, normalisation
│   │   └── chunker.py          # sliding window chunker with timestamps
│   ├── indexing/
│   │   ├── embedder.py         # sentence-transformers embedding
│   │   ├── vector_store.py     # Qdrant operations (upsert, search, filter)
│   │   └── bm25_store.py       # BM25 build, persist, load, search
│   ├── retrieval/
│   │   ├── dense.py            # Qdrant vector search
│   │   ├── sparse.py           # BM25 search
│   │   ├── fusion.py           # RRF implementation
│   │   └── reranker.py         # cross-encoder re-ranking
│   ├── generation/
│   │   ├── prompt.py           # prompt builder with XML context injection
│   │   └── llm.py              # Ollama + Claude API with env-var switch
│   ├── api/
│   │   └── main.py             # FastAPI routes: /index, /status, /query
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx             # main app shell
│   │   ├── components/
│   │   │   ├── IndexForm.jsx   # channel URL input + progress bar
│   │   │   ├── QueryBox.jsx    # question input
│   │   │   ├── Answer.jsx      # answer display with citations
│   │   │   └── SourceCard.jsx  # clickable timestamp source card
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── docs/
│   ├── 01_WHAT_WE_ARE_BUILDING.md   ← this document series
│   ├── 02_IMPLEMENTATION_PLAN.md
│   └── README.md
└── docker-compose.yml          # optional: containerise everything together
```

---

## Build phases (week by week)

### Week 1 — Offline pipeline working locally
- Set up project structure and virtual environment
- Implement crawler → fetcher → cleaner → chunker pipeline
- Test on one small channel (10-20 videos)
- Manually inspect 20 chunks — verify timestamps are correct
- Build Qdrant + BM25 indexes
- **Milestone:** Can index a channel and see chunks in Qdrant dashboard

### Week 2 — Online pipeline working locally
- Implement dense retrieval, sparse retrieval, RRF fusion
- Add re-ranker
- Build prompt constructor
- Connect to Ollama (local LLM) for zero-cost generation
- **Milestone:** Can ask a question in a Python script and get a cited answer

### Week 3 — FastAPI backend + basic frontend
- Wrap everything in FastAPI with `/index`, `/status/{channel_id}`, `/query` endpoints
- Build minimal React frontend (index form, query box, answer display)
- Wire frontend to backend
- **Milestone:** Working end-to-end in browser, localhost only

### Week 4 — Deployment and polish
- Deploy backend to Railway free tier
- Deploy frontend to Vercel free tier
- Switch to Qdrant Cloud free tier for persistent vector storage
- Add Claude API as optional LLM backend (env var)
- Write README, record a demo GIF
- **Milestone:** Publicly accessible URL, shareable demo

---

## Environment variables

```bash
# .env.example

# Required
YOUTUBE_API_KEY=your_youtube_data_api_v3_key

# LLM selection: "ollama" (free, local) or "claude" (API)
LLM_BACKEND=ollama
OLLAMA_MODEL=llama3.2:3b
OLLAMA_BASE_URL=http://localhost:11434

# Optional: Claude API (only needed if LLM_BACKEND=claude)
ANTHROPIC_API_KEY=your_anthropic_key

# Vector store: "local" (dev) or "cloud" (prod)
QDRANT_MODE=local
QDRANT_LOCAL_PATH=./qdrant_data
QDRANT_CLOUD_URL=https://your-cluster.qdrant.io
QDRANT_CLOUD_API_KEY=your_qdrant_cloud_key

# App
CORS_ORIGINS=http://localhost:5173
```

---

## Key RAG concepts exercised by this project

Each step of this build exercises a specific concept from the curriculum:

| Build step | RAG concept from curriculum |
|---|---|
| Sliding window chunker | Chapter 2 — chunking strategy, overlap, timestamp preservation |
| `all-MiniLM-L6-v2` embedding | Chapter 3 — embedding models, query-document asymmetry |
| Qdrant HNSW index | Chapter 4 — vector stores, ANN search, ef parameter |
| BM25 + dense + RRF | Chapter 5 — hybrid retrieval, sparse retrieval, fusion |
| Cross-encoder re-ranker | Chapter 5 — re-ranking, precision vs recall |
| XML prompt with grounding rules | Chapter 6 — prompt construction, faithfulness |
| Timestamp citations | Chapter 6 — citation grounding |
| HyDE (optional) | Chapter 5 — query transformation |
| RAGAS eval (optional v2) | Chapter 7 — evaluation metrics |
