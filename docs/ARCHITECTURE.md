# YouTube Brain - Complete Architecture Documentation

## Overview

YouTube Brain is a **zero-cost, fully local AI system** that builds searchable knowledge bases from YouTube channels. It has two distinct pipelines:

1. **OFFLINE PIPELINE** (runs once per channel) - builds the searchable index
2. **ONLINE PIPELINE** (runs per query) - retrieves answers

---

# OFFLINE PIPELINE (Indexing)

This runs one time to process all videos from a YouTube channel and prepare them for search.

## Step 1: Channel Crawler

### Purpose
Extract metadata about all videos in a YouTube channel using YouTube Data API v3.

### What It Does
- Takes a YouTube channel URL or ID
- Returns a list of all video metadata (video_id, title, publish date, duration)
- Handles 4 different URL formats
- Uses pagination to fetch 50 videos at a time
- Efficient quota usage (only 1 unit per video, free tier has 10,000/day)

### File
**Location:** `backend/ingest/crawler.py`

### Key Components
```
VideoMeta (dataclass)
  ├── video_id: str          (YouTube ID like "kCc8FmEb1nY")
  ├── title: str             (Video title)
  ├── published_at: str      (ISO datetime)
  ├── channel_id: str        (Channel ID)
  ├── channel_title: str     (Channel name)
  └── url: str               (Full YouTube URL)

Main Functions:
  └── crawl_channel(url_or_id, max_videos=200, api_key=None)
       └── Returns: List[VideoMeta]
```

### Usage Example
```python
from backend.ingest.crawler import crawl_channel

videos = crawl_channel("https://www.youtube.com/@3blue1brown", max_videos=200)
# Returns 200 VideoMeta objects with all metadata
```

### Test File
**Location:** `test/test_step1.py`
- Tests URL format resolution (4 formats)
- Tests video fetching (5+ videos)
- Tests pagination without duplicates (60-video test)

### Cost
- **$0** - Uses YouTube Data API free tier (10,000 units/day)

---

## Step 2: Transcript Fetcher

### Purpose
Download the full timestamped transcript (captions) for each video.

### What It Does
- Fetches transcript from YouTube's internal caption endpoint
- Returns segments with precise timestamps (text, start_time, duration)
- No API key needed (uses youtube-transcript-api library)
- Gracefully skips videos with disabled captions
- Supports language fallback

### File
**Location:** `backend/ingest/fetcher.py`

### Key Components
```
TranscriptFetcher (class)
  └── fetch_transcript(video_id, languages=['en'])
       └── Returns: List[Dict] with keys:
           ├── text: str           (Segment text)
           ├── start: float        (Start time in seconds)
           └── duration: float     (Segment duration in seconds)
  
  └── fetch_transcripts_batch(video_ids, languages=None)
       └── Returns: Dict[video_id → List[Dict] or None]
```

### Usage Example
```python
from backend.ingest.fetcher import TranscriptFetcher

fetcher = TranscriptFetcher()
segments = fetcher.fetch_transcript("AuA2EAgAegE")
# Returns: [
#   {"text": "We're gonna talk about e", "start": 0.0, "duration": 2.0},
#   {"text": "The big famous constant", "start": 2.0, "duration": 5.2},
#   ...
# ]

# Batch fetch multiple videos
results = fetcher.fetch_transcripts_batch(["vid1", "vid2", "vid3"])
```

### Test File
**Location:** `test/test_step2.py`
- Tests single video transcript fetch (143 segments)
- Tests missing transcript handling
- Tests content quality validation
- Tests batch fetching (2 videos)

### Cost
- **$0** - youtube-transcript-api scrapes YouTube's internal endpoint

---

## Step 3: Transcript Cleaner

### Purpose
Remove ASR (automatic speech recognition) noise and filler words to improve embedding quality.

### What It Does
- Removes 37 common filler words (um, uh, like, basically, you know, etc.)
- Normalizes whitespace (multiple spaces → single space, strips leading/trailing)
- Preserves timestamps for citation accuracy
- Optional: Adds sentence boundaries using pysbd model
- Can filter empty segments after cleaning

### File
**Location:** `backend/ingest/cleaner.py`

### Key Components
```
FILLER_WORDS (set)
  └── Contains 37 words: "um", "uh", "like", "basically", etc.

TranscriptCleaner (class)
  └── clean(segments, skip_empty=True)
       └── Input: List[Dict] from Fetcher
       └── Returns: List[Dict] with cleaned text
  
  └── clean_segment(segment)
       └── Cleans single segment, preserves timestamps
```

### Usage Example
```python
from backend.ingest.fetcher import TranscriptFetcher
from backend.ingest.cleaner import TranscriptCleaner

fetcher = TranscriptFetcher()
raw_segments = fetcher.fetch_transcript("video_id")

cleaner = TranscriptCleaner()
cleaned = cleaner.clean(raw_segments, skip_empty=True)
# Removes filler words, normalizes whitespace, filters empty segments
```

### Test File
**Location:** `test/test_step3.py`
- Tests filler word removal (um, uh, basically, etc.)
- Tests whitespace normalization
- Tests timestamp preservation
- Tests real transcript cleaning (143 segments)
- Tests skip_empty functionality

### Cost
- **$0** - Pure Python, no external APIs

---

## Step 4: Semantic Chunker & Embedder

### Purpose
Split long transcripts into semantic chunks and convert to dense vectors for similarity search.

### What It Does

#### Part A: Semantic Chunker
- Splits cleaned transcript into overlapping chunks
- Target: 300 tokens per chunk (≈ one coherent thought from spoken content)
- Overlap: 50 tokens (prevents answer boundary failures)
- **Critical:** Preserves timestamps for citation deep links
- Attaches metadata (video_id, title, channel_id, published_at)
- Generates YouTube URLs with timestamp (youtu.be/vid?t=seconds)

#### Part B: Embedding Model
- Converts chunk text to 384-dimensional dense vectors
- Uses `sentence-transformers/all-MiniLM-L6-v2`
- Runs entirely locally on CPU (no API calls)
- Fast: 14,000 sentences/second on CPU
- Model size: 22MB (downloaded once, cached)

### Files
**Chunker:** `backend/ingest/chunker.py`
**Embedder:** `backend/indexing/embedder.py`

### Key Components

#### Chunker
```
SemanticChunker (class)
  └── __init__(target_tokens=300, overlap_tokens=50)
  
  └── chunk(segments, video_id, video_title, channel_id, published_at)
       └── Returns: List[Dict] with keys:
           ├── text: str              (Chunk content)
           ├── start: float           (Start timestamp in seconds)
           ├── end: float             (End timestamp in seconds)
           ├── video_id: str
           ├── video_title: str
           ├── youtube_url: str       (Deep link: youtu.be/id?t=seconds)
           ├── channel_id: str
           └── published_at: str
```

#### Embedder
```
EmbeddingModel (class)
  └── __init__(model_name="all-MiniLM-L6-v2")
       └── Downloads model (~100MB first time, cached after)
  
  └── embed_texts(texts: List[str])
       └── Returns: np.ndarray shape (len(texts), 384)
  
  └── embed_single(text: str)
       └── Returns: np.ndarray shape (384,)
  
  └── embed_chunks(chunks: List[Dict])
       └── Input: List of chunk dicts with "text" key
       └── Returns: Same dicts with added "embedding" key
```

### Usage Example
```python
from backend.ingest.fetcher import TranscriptFetcher
from backend.ingest.cleaner import TranscriptCleaner
from backend.ingest.chunker import SemanticChunker
from backend.indexing.embedder import EmbeddingModel

# Step 1-3: Fetch, clean
fetcher = TranscriptFetcher()
segments = fetcher.fetch_transcript("AuA2EAgAegE")
cleaner = TranscriptCleaner()
cleaned = cleaner.clean(segments)

# Step 4a: Chunk
chunker = SemanticChunker(target_tokens=300, overlap_tokens=50)
chunks = chunker.chunk(
    cleaned,
    video_id="AuA2EAgAegE",
    video_title="Let's calculate e",
    channel_id="UCYO_jab_esuFRV4b17AJtAw",
    published_at="2024-05-01"
)
# Returns ~15-20 chunks for 143-segment video

# Step 4b: Embed
embedder = EmbeddingModel()  # Downloads model first time
embedded_chunks = embedder.embed_chunks(chunks)
# Each chunk now has 384-dim embedding vector
```

### Test File
**Location:** `test/test_step4.py` (7 tests)
- Tests basic chunking functionality
- Tests timestamp preservation in chunks
- Tests real transcript chunking (143 segments → ~15 chunks)
- Tests embedding model initialization
- Tests single text embedding
- Tests multiple text embedding
- Tests batch chunk embedding with metadata

### Cost
- **$0** - All models run locally (sentence-transformers is free, open-source)

---

# ONLINE PIPELINE (Retrieval & Generation)

Runs on every user query to retrieve relevant transcript chunks and generate an answer.

---

## Step 5: Vector & BM25 Indexing (NEXT)

### Purpose
Store embedded chunks in two indexes for fast retrieval: one for semantic similarity (dense vectors) and one for exact keyword matching.

### What It Will Do

#### Part A: Vector Store (Qdrant)
- Stores all 384-dim embeddings in a vector database
- Enables fast approximate nearest-neighbor search (ANN)
- Supports metadata filtering (channel_id, video_id, date range)
- Stores full chunk text + metadata alongside vectors
- Local file mode for development, cloud mode for production

#### Part B: BM25 Index
- Builds keyword-based sparse retrieval index
- Handles exact term matching that dense retrieval misses
- Serialized to disk as `.pkl` file per channel
- In-memory during queries for speed

### Files (TO BE IMPLEMENTED)
- `backend/indexing/vector_store.py` - Qdrant operations
- `backend/indexing/bm25_store.py` - BM25 index management

### What Each Does

#### Vector Store (Qdrant)
```
VectorStore (class)
  └── __init__(collection_name, local_path=None)
       └── Creates or connects to Qdrant collection
  
  └── upsert_chunks(chunks_with_embeddings)
       └── Stores vectors + full chunk metadata
  
  └── search(query_embedding, channel_id, top_k=20)
       └── Returns: List[Dict] with top-20 similar chunks
  
  └── delete_channel(channel_id)
       └── Removes all vectors for a channel
```

#### BM25 Index
```
BM25Store (class)
  └── build_from_chunks(chunks)
       └── Creates BM25 index from chunk texts
  
  └── save(filepath)
       └── Serializes index to disk
  
  └── load(filepath)
       └── Loads index from disk
  
  └── search(query, top_k=20)
       └── Returns: List[Dict] with top-20 BM25-scored chunks
```

### Cost
- **$0** - Qdrant local free, rank-bm25 is Python library

---

## Step 6: Retrieval Pipeline

### Purpose
Find the most relevant transcript chunks for a user query using hybrid search (dense + sparse).

### What It Will Do

Takes a user question and retrieves the 20 most relevant chunks from the index using:
1. **Dense Retrieval** - Embed query, search vector store, get top-20
2. **Sparse Retrieval** - BM25 keyword search, get top-20
3. **RRF Fusion** - Merge both lists using Reciprocal Rank Fusion
4. **Re-ranking** - Use cross-encoder to re-score and get final top-5

### Files (TO BE IMPLEMENTED)
- `backend/retrieval/dense.py` - Qdrant vector search
- `backend/retrieval/sparse.py` - BM25 keyword search
- `backend/retrieval/fusion.py` - RRF fusion algorithm
- `backend/retrieval/reranker.py` - cross-encoder re-ranking

### Retrieval Flow
```
User Query
    ↓
Embed Query (384-dim)
    ↓
┌─── Dense Retrieval (Qdrant) ────→ Top-20 dense results
│
├─── Sparse Retrieval (BM25) ────→ Top-20 sparse results
│
↓
RRF Fusion
    ↓
Top-20 Fused Results (deduplicated, ranked by RRF score)
    ↓
Cross-Encoder Re-ranking (score all 20 jointly with query)
    ↓
Final Top-5 Results (sorted by re-ranker score)
    ↓
Prompt Builder (format for LLM)
```

### Cost
- **$0** - All models run locally

---

## Step 7: Generation & FastAPI Endpoint

### Purpose
Generate natural language answers with citations using the retrieved chunks.

### What It Will Do

#### Part A: Prompt Builder (`backend/generation/prompt.py`)
- Takes top-5 retrieved chunks
- Formats them as XML-delimited context
- Builds system prompt (grounding rules)
- Constructs final prompt for LLM

#### Part B: LLM Integration (`backend/generation/llm.py`)
- Supports two backends:
  - **Ollama** (local, free, unlimited)
  - **Claude API** (remote, paid per token, but free tier available)
- temperature=0 for consistent, faithful answers
- Preserves inline citations with timestamps

#### Part C: FastAPI Routes (`backend/api/main.py`)
- `POST /index` - Start indexing a channel
- `GET /index/status/{channel_id}` - Check indexing progress
- `POST /query` - Submit question and get answer with citations

### Files (TO BE IMPLEMENTED)
- `backend/generation/prompt.py` - Prompt construction
- `backend/generation/llm.py` - LLM backends (Ollama + Claude)
- `backend/api/main.py` - FastAPI routes

### Example API Usage
```bash
# Index a channel
POST /index
{
  "channel_url": "https://www.youtube.com/@3blue1brown",
  "max_videos": 200
}
# Response: {"channel_id": "...", "status": "indexing"}

# Check status
GET /index/status/UCYO_jab_esuFRV4b17AJtAw
# Response: {"indexed_videos": 42, "total_videos": 200, "status": "in_progress"}

# Query
POST /query
{
  "channel_id": "UCYO_jab_esuFRV4b17AJtAw",
  "question": "What did he say about neural networks?"
}
# Response: {
#   "answer": "Neural networks are...",
#   "citations": [
#     {"video": "What's a vector?", "timestamp": "5:23", "url": "youtu.be/...?t=323"},
#     ...
#   ]
# }
```

### Cost
- **$0** with Ollama (local)
- **~$0.003/query** with Claude API (~1,600 free queries from $5 trial credit)

---

## Step 8: React Frontend

### Purpose
User-friendly web interface for indexing channels and asking questions.

### What It Will Have

- **Channel Input Form**
  - URL input field
  - Real-time progress bar
  - Video counter
  - Status messages

- **Query Interface**
  - Question input box
  - Answer display area
  - Clickable citations (links to YouTube timestamps)
  - Source cards showing context

- **Settings**
  - Toggle between Ollama/Claude backends
  - Configure Qdrant connection
  - Channel management (delete indexed channels)

### Files (TO BE IMPLEMENTED)
- `frontend/src/App.jsx` - Main app shell
- `frontend/src/components/IndexForm.jsx` - Channel indexing UI
- `frontend/src/components/QueryBox.jsx` - Question input
- `frontend/src/components/Answer.jsx` - Answer display with citations
- `frontend/src/components/SourceCard.jsx` - Individual citation card

### Cost
- **$0** - Deployed on Vercel free tier

---

# COMPLETE DATA FLOW

```
OFFLINE (One-time per channel)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YouTube Channel URL
    ↓
[Step 1] CRAWLER
    └─→ YouTube API v3
    └─→ Returns: VideoMeta list (title, id, date)
    ↓
[Step 2] FETCHER
    └─→ youtube-transcript-api
    └─→ Returns: Segments with timestamps
    ↓
[Step 3] CLEANER
    └─→ Remove filler words, normalize whitespace
    └─→ Returns: Clean segments (timestamps preserved)
    ↓
[Step 4a] CHUNKER
    └─→ Split into 300-token chunks (50 token overlap)
    └─→ Add metadata (video_id, title, channel_id, url+timestamp)
    └─→ Returns: Chunks with metadata
    ↓
[Step 4b] EMBEDDER
    └─→ sentence-transformers all-MiniLM-L6-v2
    └─→ Returns: Chunks with 384-dim embeddings
    ↓
[Step 5] INDEXING
    ├─→ Qdrant: Store vectors + metadata
    └─→ BM25: Build keyword index
    ↓
Searchable Index (ready for queries)


ONLINE (Per user query)
━━━━━━━━━━━━━━━━━━━━━━

User Question
    ↓
[Step 4b] EMBEDDER (Query)
    └─→ Convert question to 384-dim vector
    ↓
[Step 6a] DENSE RETRIEVAL (Qdrant)
    └─→ Vector similarity search
    └─→ Returns: Top-20 chunks
    ↓
[Step 6b] SPARSE RETRIEVAL (BM25)
    └─→ Keyword matching
    └─→ Returns: Top-20 chunks
    ↓
[Step 6c] RRF FUSION
    └─→ Merge rankings
    └─→ Returns: Top-20 fused
    ↓
[Step 6d] RE-RANKING
    └─→ cross-encoder joint scoring
    └─→ Returns: Top-5 final
    ↓
[Step 7a] PROMPT BUILDER
    └─→ Format as XML context
    └─→ Add system instructions
    ↓
[Step 7b] LLM (Ollama or Claude)
    └─→ Generate grounded answer
    └─→ Include inline citations
    ↓
[Step 8] FRONTEND
    └─→ Display answer with clickable YouTube links
```

---

# SUMMARY TABLE

| Step | Component | Purpose | Input | Output | Cost |
|------|-----------|---------|-------|--------|------|
| 1 | Crawler | Extract video metadata | Channel URL | List of VideoMeta | Free (YouTube API) |
| 2 | Fetcher | Download transcripts | Video IDs | Timestamped segments | Free (Internal API) |
| 3 | Cleaner | Remove ASR noise | Raw segments | Clean segments | Free (Python) |
| 4a | Chunker | Split into semantic chunks | Clean segments | Chunks with metadata | Free (Python) |
| 4b | Embedder | Dense vectors | Chunk text | 384-dim embeddings | Free (Local model) |
| 5 | Indexing | Store for retrieval | Embeddings | Vector DB + BM25 index | Free (Local) |
| 6 | Retrieval | Find relevant chunks | Question | Top-5 ranked chunks | Free (Local) |
| 7 | Generation | Generate answer | Chunks + question | Answer with citations | Free/paid (Ollama/Claude) |
| 8 | Frontend | User interface | - | Web app | Free (Vercel) |

---

# KEY DESIGN DECISIONS

## Why This Architecture?

1. **Two Indexes (Dense + Sparse)**
   - Dense (embeddings): Catches synonyms, paraphrases, semantic similarity
   - Sparse (BM25): Catches exact terms, rare identifiers, technical jargon
   - Together: Best of both worlds

2. **Local-First**
   - All models run locally
   - Zero API calls for indexing or retrieval
   - Only LLM generation is optional API (Claude)

3. **Timestamp Preservation**
   - Enables YouTube deep links (youtu.be/vid?t=seconds)
   - Users can jump directly to relevant moment in video
   - Critical for citation credibility

4. **Chunking Strategy (300 tokens)**
   - Spoken word covers fewer unique concepts than written text
   - 300 tokens ≈ 90 seconds of speech
   - Captures one complete idea/explanation

5. **Zero-Cost Design**
   - YouTube API free tier: 10,000 units/day
   - Transcripts: Internal API (unlimited for personal use)
   - All models: Open-source, run locally
   - Optional LLM: Free trial ($5 from Claude)
