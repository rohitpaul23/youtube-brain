# YouTube Brain - Visual Diagrams & Component Map

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                       YOUTUBE BRAIN SYSTEM                       │
│                        ZERO-COST AI PIPELINE                     │
└─────────────────────────────────────────────────────────────────┘

╔═════════════════════════════════════════════════════════════════╗
║                    OFFLINE PIPELINE (Indexing)                  ║
║                     Runs once per channel                        ║
╚═════════════════════════════════════════════════════════════════╝

    YouTube Channel
        ↓
        │ STEP 1: CRAWLER
        │ Extract video metadata
        ├─────────────────────────────┐
        │ youtube_data_api_v3         │
        │ get_channel_videos()        │
        │ Cost: 1 unit/video (free)   │
        └─────────────────────────────┘
        ↓
    [List of VideoMeta]
    {id, title, date, channel_info}
        ↓
        │ STEP 2: FETCHER (Parallel)
        │ Download transcripts
        ├─────────────────────────────┐
        │ youtube_transcript_api      │
        │ get_transcript(video_id)    │
        │ Cost: $0 (internal endpoint)│
        └─────────────────────────────┘
        ↓
    [Transcript Segments]
    {text, start, duration}
    Example: 143-249 segments per video
        ↓
        │ STEP 3: CLEANER
        │ Remove ASR noise
        ├─────────────────────────────┐
        │ Remove 37 filler words      │
        │ Normalize whitespace        │
        │ Preserve timestamps         │
        │ Cost: $0 (local)            │
        └─────────────────────────────┘
        ↓
    [Clean Segments]
    Same structure, cleaner text
        ↓
        │ STEP 4A: CHUNKER
        │ Split into semantic chunks
        ├─────────────────────────────┐
        │ target_tokens: 300          │
        │ overlap_tokens: 50          │
        │ preserve timestamps         │
        │ Cost: $0 (local)            │
        └─────────────────────────────┘
        ↓
    [Chunks with Metadata]
    {text, start, end, video_id, title, url, channel_id}
    Typical: 15-20 chunks per video
        ↓
        │ STEP 4B: EMBEDDER
        │ Generate dense vectors
        ├─────────────────────────────┐
        │ all-MiniLM-L6-v2            │
        │ 384-dimensional vectors     │
        │ 22MB model, 14k/sec on CPU  │
        │ Cost: $0 (local)            │
        └─────────────────────────────┘
        ↓
    [Embedded Chunks]
    Each chunk has 384-dim embedding
        ↓
        │ STEP 5: INDEXING
        │ Store for fast retrieval
        ├──────────────────────────────────────┐
        │ Vector Store (Qdrant):               │
        │   └─ Store embeddings + metadata    │
        │   └─ Enable ANN search              │
        │   └─ Support filtering              │
        │                                      │
        │ Keyword Index (BM25):                │
        │   └─ Build keyword index            │
        │   └─ Serialize to disk              │
        │   └─ Support term matching          │
        │ Cost: $0 (local)                     │
        └──────────────────────────────────────┘
        ↓
    ╔════════════════════════════════════════╗
    ║   INDEXED CHANNEL (READY FOR QUERIES)  ║
    ║   - Vector DB (embeddings + metadata)  ║
    ║   - BM25 index (keywords)              ║
    ║   - Full chunks stored with links      ║
    ╚════════════════════════════════════════╝


╔═════════════════════════════════════════════════════════════════╗
║                   ONLINE PIPELINE (Querying)                    ║
║                      Runs per user query                         ║
╚═════════════════════════════════════════════════════════════════╝

    User Question
    "What did he say about neural networks?"
        ↓
        │ STEP 4B: EMBEDDER (Query)
        │ Convert question to vector
        ├─────────────────────────────┐
        │ Same as indexing step       │
        │ query_embedding = [0.23...] │
        │ Cost: $0 (local)            │
        └─────────────────────────────┘
        ↓
        │ STEP 6A: DENSE RETRIEVAL    STEP 6B: SPARSE RETRIEVAL
        │ Semantic search              Keyword search
        ├──────────────────────────────────────────────────────┐
        │ Qdrant vector search:   │   BM25 keyword search:    │
        │   - Search by embedding │   - Match: "neural"      │
        │   - Find closest 384-   │   - Match: "networks"    │
        │     dim vectors         │   - Score by frequency   │
        │   - Return top-20       │   - Return top-20        │
        │   - Cost: $0            │   - Cost: $0             │
        └──────────────────────────────────────────────────────┘
        ↓
    Top-20 (Dense)        Top-20 (Sparse)
    Semantic matches  +   Keyword matches
        ↓
        │ STEP 6C: RRF FUSION
        │ Merge rankings intelligently
        ├──────────────────────────────┐
        │ Reciprocal Rank Fusion:      │
        │ For each chunk:              │
        │   score = 1/(60 + rank_d)    │
        │         + 1/(60 + rank_s)    │
        │ Sort by fused score          │
        │ Remove duplicates            │
        │ Return top-20                │
        │ Cost: $0 (local)             │
        └──────────────────────────────┘
        ↓
    [Top-20 Fused Results]
    Best of both dense + sparse
        ↓
        │ STEP 6D: RE-RANKING
        │ Final scoring with cross-encoder
        ├─────────────────────────────┐
        │ Cross-encoder (bi-encoder):  │
        │ Score (query, chunk) pairs   │
        │ Process all 20 jointly       │
        │ Sort by relevance score      │
        │ Return top-5                 │
        │ Cost: $0 (local)             │
        └─────────────────────────────┘
        ↓
    [Top-5 Final Results]
        ↓
        │ STEP 7A: PROMPT BUILDER
        │ Format for LLM
        ├──────────────────────────────┐
        │ System prompt (rules):       │
        │ - Only use provided chunks   │
        │ - Cite every claim           │
        │ - Include timestamps         │
        │                              │
        │ Context (XML format):        │
        │ <chunk index="1">            │
        │   <text>...</text>           │
        │   <video>Title</video>       │
        │   <timestamp>5:23</timestamp>│
        │   <url>youtu.be/...?t=323</url>
        │ </chunk>                     │
        │                              │
        │ User question                │
        │ Cost: $0 (local)             │
        └──────────────────────────────┘
        ↓
        │ STEP 7B: LLM GENERATION
        │ Generate grounded answer
        ├──────────────────────────────────┐
        │ Option A: Ollama (FREE)         │
        │   qwen2.5:3b local              │
        │   Cost: $0                       │
        │                                  │
        │ Option B: Claude API (PAID)     │
        │   claude-haiku-4-5              │
        │   Cost: ~$0.003/query           │
        │   (Or free with $5 trial)       │
        └──────────────────────────────────┘
        ↓
    [Answer with inline citations]
    "Neural networks are mathematical models 
     that mimic biological neurons 
     [Let's build a neural net at 5:23]..."
        ↓
        │ STEP 8: FRONTEND DISPLAY
        │ Render with clickable links
        └──────────────────────────────┐
           Answer text + formatting    │
           Clickable citations         │
           → Click to jump to YouTube  │
           Source cards with context   │
        └──────────────────────────────┘
        ↓
    User sees answer with links to videos!
```

---

## Component Dependency Graph

```
                        YouTube Channel
                             │
                             │
                    ┌────────▼─────────┐
                    │  Step 1: Crawler │
                    │ (backend/ingest/ │
                    │   crawler.py)    │
                    └────────┬─────────┘
                             │
                             ▼
                      [VideoMeta List]
                             │
                    ┌────────▼──────────┐
                    │  Step 2: Fetcher  │
                    │ (backend/ingest/  │
                    │   fetcher.py)     │
                    └────────┬──────────┘
                             │
                             ▼
                  [Segments with timestamps]
                             │
                    ┌────────▼────────┐
                    │  Step 3: Cleaner│
                    │ (backend/ingest/│
                    │   cleaner.py)   │
                    └────────┬────────┘
                             │
                             ▼
                    [Clean Segments]
                             │
                    ┌────────▼────────────────┐
                    │  Step 4a: Chunker      │
                    │ (backend/ingest/       │
                    │   chunker.py)          │
                    └────────┬───────────────┘
                             │
                             ▼
                  [Chunks with Metadata]
                             │
                    ┌────────┴──────────────────────┐
                    │                               │
              ┌─────▼──────────┐          ┌─────────▼────────┐
              │  Step 4b:      │          │  Step 4b:        │
              │  Embedder      │          │  Embedder        │
              │  (Query)       │          │  (Indexing)      │
              │                │          │ (backend/indexing
              │backend/indexing│          │  embedder.py)    │
              │ embedder.py)   │          └─────────┬────────┘
              └─────┬──────────┘                    │
                    │                              ▼
                    │                    [Chunks + Embeddings]
                    │                              │
                    │                    ┌─────────▼────────────┐
                    │                    │  Step 5: Indexing   │
                    │                    │ (backend/indexing/) │
                    │                    └──┬──────────────┬───┘
                    │                       │              │
              ┌─────▼────────────┐    ┌────▼────┐   ┌────▼──────┐
              │ Query Vector     │    │ Qdrant  │   │ BM25      │
              │ (384-dim)        │    │ Vector  │   │ Keyword   │
              │                  │    │ Store   │   │ Index     │
              └──────┬───────────┘    └────┬────┘   └────┬──────┘
                     │                     │            │
              ┌──────▼────────┬─────────────▼────┬───────▼──┐
              │               │                  │          │
         ┌────▼─────┐   ┌─────▼──────┐   ┌──────▼────┐  ┌──┴──────┐
         │ Dense    │   │ Sparse     │   │ Dense     │  │ Sparse  │
         │ Search   │   │ Search     │   │ Results   │  │ Results │
         │ (Step    │   │ (Step 6b)  │   │ Top-20    │  │ Top-20  │
         │  6a)     │   │ BM25       │   │ chunks    │  │ chunks  │
         └────┬─────┘   └─────┬──────┘   └──────────┘  └─────────┘
              │                │
              └────────┬───────┘
                       │
              ┌────────▼──────────┐
              │ Step 6c: Fusion   │
              │ (RRF algorithm)   │
              │ Merge + dedupe    │
              └────────┬──────────┘
                       │
                       ▼
              [Top-20 Fused Results]
                       │
              ┌────────▼──────────────┐
              │ Step 6d: Re-ranking   │
              │ Cross-encoder scoring │
              │ (20 pairs → 5 results)│
              └────────┬──────────────┘
                       │
                       ▼
              [Top-5 Final Results]
                       │
              ┌────────▼──────────────┐
              │ Step 7a: Prompt       │
              │ Builder              │
              │ Format for LLM       │
              └────────┬──────────────┘
                       │
                       ▼
          [System Prompt + Context + Question]
                       │
              ┌────────▼──────────────┐
              │ Step 7b: LLM          │
              │ Generate Answer      │
              │ (Ollama or Claude)   │
              └────────┬──────────────┘
                       │
                       ▼
         [Answer with inline citations]
                       │
              ┌────────▼──────────────┐
              │ Step 8: Frontend      │
              │ Display + Links       │
              └───────────────────────┘
```

---

## Data Structure Transformations

```
STEP 1 OUTPUT: VideoMeta
┌────────────────────────────────────────┐
│ {                                      │
│   video_id: "kCc8FmEb1nY"             │
│   title: "Let's build GPT",           │
│   published_at: "2023-01-17T...",     │
│   channel_id: "UCXUPKJO5...",         │
│   channel_title: "Andrej Karpathy",   │
│   url: "https://youtu.be/..."         │
│ }                                      │
│ × 200 videos                           │
└────────────────────────────────────────┘


STEP 2 OUTPUT: Raw Segments
┌────────────────────────────────────────┐
│ [                                      │
│   {                                    │
│     text: "so let's now talk about",  │
│     start: 124.5,                      │
│     duration: 2.1                      │
│   },                                   │
│   ...                                  │
│ ]                                      │
│ × 143 segments per video               │
└────────────────────────────────────────┘


STEP 3 OUTPUT: Clean Segments
┌────────────────────────────────────────┐
│ [                                      │
│   {                                    │
│     text: "so let's talk about",      │ ← "um", "now" removed
│     start: 124.5,                      │ ← preserved
│     duration: 2.1                      │ ← preserved
│   },                                   │
│   ...                                  │
│ ]                                      │
│ × 143 segments (or fewer if empty)     │
└────────────────────────────────────────┘


STEP 4A OUTPUT: Chunks
┌────────────────────────────────────────┐
│ [                                      │
│   {                                    │
│     text: "so let's talk about...", (300 tokens)
│     start: 124.5,                      │
│     end: 208.3,                        │
│     video_id: "kCc8FmEb1nY",          │
│     video_title: "Let's build GPT",   │
│     youtube_url: "youtu.be/...?t=124",│
│     channel_id: "UCXUPKJO5...",       │
│     published_at: "2023-01-17"        │
│   },                                   │
│   ...                                  │
│ ]                                      │
│ × ~15-20 chunks per video              │
└────────────────────────────────────────┘


STEP 4B OUTPUT: Embedded Chunks
┌────────────────────────────────────────┐
│ [                                      │
│   {                                    │
│     text: "so let's talk about...",   │
│     ...metadata from Step 4a...       │
│     embedding: [                       │
│       0.234, -0.891, 0.123, ...       │ ← 384 values
│     ]                                  │ ← float32 array
│   },                                   │
│   ...                                  │
│ ]                                      │
│ × ~3000 chunks for 200 videos          │
└────────────────────────────────────────┘


STEP 5 OUTPUT: Indexed Data
┌────────────────────────────────────────┐
│ Qdrant Vector Store:                   │
│ ├─ Collection: "youtube_chunks"        │
│ └─ Vectors:                            │
│    ├─ id: 1, vector: [0.234, ...]    │
│    ├─ payload: {text, title, url...} │
│    ├─ id: 2, vector: [0.891, ...]    │
│    └─ ...                              │
│                                        │
│ BM25 Index (disk file):                │
│ ├─ Terms: {neural: [1, 5, 23, ...],  │
│ ├─           network: [2, 6, 45, ...],
│ └─           ...}                     │
└────────────────────────────────────────┘


STEP 6 OUTPUT: Retrieved Chunks
┌────────────────────────────────────────┐
│ [                                      │
│   {                                    │
│     rank: 1,                           │
│     score: 0.892,        ← Re-ranker score
│     text: "neural networks are...",   │
│     video: "Let's build GPT",         │
│     timestamp: "5:23",                 │
│     url: "youtu.be/...?t=323",        │
│   },                                   │
│   ...                                  │
│ ]                                      │
│ × 5 results (top-5 after re-ranking)   │
└────────────────────────────────────────┘


STEP 7 OUTPUT: Formatted Prompt
┌────────────────────────────────────────┐
│ SYSTEM:                                │
│ "You are an assistant that answers     │
│  questions strictly from YouTube       │
│  transcripts..."                       │
│                                        │
│ CONTEXT:                               │
│ <transcripts>                          │
│   <chunk index="1">                    │
│     <text>neural networks are...</>    │
│     <video>Let's build GPT</video>     │
│     <timestamp>5:23</timestamp>        │
│   </chunk>                             │
│   ...                                  │
│ </transcripts>                         │
│                                        │
│ USER:                                  │
│ "What are neural networks?"            │
└────────────────────────────────────────┘


STEP 8 OUTPUT: Final Answer
┌────────────────────────────────────────┐
│ Neural networks are mathematical       │
│ models inspired by biological neurons  │
│ [Let's build GPT at 5:23].             │
│ They consist of interconnected nodes   │
│ [Neural Networks Explained at 8:45].   │
│                                        │
│ Sources:                               │
│ • Let's build GPT (5:23)               │
│   youtu.be/kCc8FmEb1nY?t=323          │
│ • Neural Networks Explained (8:45)    │
│   youtu.be/9vKqVkMQHKk?t=525          │
└────────────────────────────────────────┘
```

---

## Performance Characteristics

```
INDEXING PHASE (200-video channel)
────────────────────────────────────────

Step 1: Crawler
  Videos: 200
  API calls: 4 (50 videos/page)
  Quota units: 4
  Time: ~2 seconds

Step 2: Fetcher (Parallel)
  Transcripts: 200
  Avg segments/transcript: 150
  Total segments: 30,000
  Time: ~30 seconds (parallel)

Step 3: Cleaner
  Segments to clean: 30,000
  Filter rate: 5% (empty after cleaning)
  Cleaned segments: 28,500
  Time: ~5 seconds

Step 4a: Chunker
  Cleaned segments: 28,500
  Avg chunks/video: 15
  Total chunks: 3,000
  Time: ~2 seconds

Step 4b: Embedder
  Chunks to embed: 3,000
  Embedding speed: 14,000/sec
  Batch size: 1,024
  Num batches: 3
  Time: ~1 second (parallel batching)

Step 5: Indexing
  Chunks to index: 3,000
  Vector size: 1.5KB each
  Total vector data: ~4.5MB
  Metadata size: ~1MB
  BM25 index size: ~15MB
  Time: ~2 seconds

TOTAL INDEXING TIME: ~40 seconds
TOTAL VECTORS: 3,000 × 384 dims
TOTAL STORAGE: ~20MB (all data)


QUERY PHASE
────────────────────────────────────────

Step 4b: Embed Query
  Input: 1 question
  Output: 1 × 384 embedding
  Time: <1ms

Step 6a: Dense Search
  Database: 3,000 vectors
  Query: 1 × 384
  Search algorithm: ANN (HNSW in Qdrant)
  Results: Top-20
  Time: ~10ms

Step 6b: Sparse Search
  Index: 3,000 chunks
  Query: 5 terms
  Algorithm: BM25 scoring
  Results: Top-20
  Time: ~5ms

Step 6c: RRF Fusion
  Lists to merge: 2 (dense + sparse)
  Total candidates: 40 (20 + 20)
  Algorithm: RRF scoring
  Results: Top-20 deduplicated
  Time: <1ms

Step 6d: Re-ranking
  Pairs to score: 20 (query + chunk)
  Model: cross-encoder (22MB)
  Speed: 2,000 pairs/sec
  Time: ~10ms

Step 7b: LLM Generation
  Tokens generated: ~200
  Speed (Ollama): 50 tok/sec local
  Speed (Claude): 400 tok/sec API
  Time: 4-5 seconds (Ollama) or 0.5s (Claude)

TOTAL QUERY TIME: 5-6 seconds (Ollama) or 1 second (Claude)
```

---

## File Size Reference

```
MODELS (One-time download)
────────────────────────────
all-MiniLM-L6-v2 (embedding):    22 MB
ms-marco-MiniLM-L-6-v2 (rerank):  22 MB
qwen2.5:3b (Ollama local):       2.0 GB

PER-CHANNEL STORAGE (200 videos, 3000 chunks)
──────────────────────────────────────────────
Embeddings (384 × float32):      4.5 MB
Metadata:                        1.0 MB
BM25 index:                      15 MB
Total per channel:               ~20 MB
```

---

## Cost Breakdown

```
PER CHANNEL INDEXED (200 videos)
─────────────────────────────────
YouTube API quota:      $0 (free tier: 10,000 units/day)
Transcripts:            $0 (internal API, unlimited)
Models:                 $0 (all local, one-time download)
Storage:                $0 (local disk: ~20MB)
Compute:                $0 (runs on user's CPU)
TOTAL:                  $0


PER QUERY (1,000 queries/day)
──────────────────────────────
WITH OLLAMA (LOCAL):
  Retrieval:            $0 (local)
  LLM generation:       $0 (local)
  Total per query:      $0
  Total per 1000:       $0

WITH CLAUDE API:
  Retrieval:            $0 (local)
  LLM generation:       $0.003 per query (~200 tokens)
  Total per query:      $0.003
  Total per 1000:       $3
  
FREE TIER:
  Claude gives $5 free credit
  At $0.003/query = 1,667 free queries


ANNUAL COST (ZERO-COST OPTION)
──────────────────────────────
  Ollama + Local:       $0/year
  Claude free tier:     $0/year (until $5 credit expires)
  Hosting (optional):   $0/year (Render/Railway free tier)
```
