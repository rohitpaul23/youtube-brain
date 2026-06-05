# YouTube Brain - Quick Reference Guide

## 📋 File Locations & Purposes

### OFFLINE PIPELINE (Indexing Phase)

#### Step 1: Channel Crawler
```
File:     backend/ingest/crawler.py
Purpose:  Extract all videos from a YouTube channel
Test:     test/test_step1.py
Input:    YouTube channel URL or ID
Output:   List of video metadata (id, title, date, channel info)
Cost:     $0 (YouTube API free tier)
Status:   ✅ DONE & TESTED
```

**Main Function:**
```python
crawl_channel(url_or_id, max_videos=200, api_key=None) → List[VideoMeta]
```

---

#### Step 2: Transcript Fetcher
```
File:     backend/ingest/fetcher.py
Purpose:  Download timestamped captions for each video
Test:     test/test_step2.py
Input:    Video IDs
Output:   Transcript segments (text, start_time, duration)
Cost:     $0 (YouTube internal endpoint)
Status:   ✅ DONE & TESTED
```

**Main Class:**
```python
TranscriptFetcher.fetch_transcript(video_id, languages=['en'])
  → List[{"text": str, "start": float, "duration": float}]

TranscriptFetcher.fetch_transcripts_batch(video_ids)
  → Dict[video_id → transcript or None]
```

---

#### Step 3: Transcript Cleaner
```
File:     backend/ingest/cleaner.py
Purpose:  Remove ASR noise (filler words, extra spaces)
Test:     test/test_step3.py
Input:    Raw transcript segments
Output:   Clean segments (timestamps preserved)
Cost:     $0 (Pure Python)
Status:   ✅ DONE & TESTED
```

**Main Class:**
```python
TranscriptCleaner.clean(segments, skip_empty=True)
  → List[cleaned segments]

Removes: "um", "uh", "like", "basically", "you know", etc. (37 words)
```

---

#### Step 4a: Semantic Chunker
```
File:     backend/ingest/chunker.py
Purpose:  Split transcripts into semantic chunks with timestamps
Test:     test/test_step4.py
Input:    Clean segments + metadata
Output:   Chunks (300 tokens, 50 overlap) with YouTube URLs
Cost:     $0 (Pure Python)
Status:   ✅ DONE & TESTED
```

**Main Class:**
```python
SemanticChunker(target_tokens=300, overlap_tokens=50)

chunk(segments, video_id, video_title, channel_id, published_at)
  → List[{
      "text": str,
      "start": float,
      "end": float,
      "video_id": str,
      "video_title": str,
      "youtube_url": str,  # youtu.be/vid?t=seconds
      "channel_id": str,
      "published_at": str
    }]
```

---

#### Step 4b: Embedding Model
```
File:     backend/indexing/embedder.py
Purpose:  Convert chunk text to 384-dim dense vectors
Test:     test/test_step4.py
Input:    Chunk text strings
Output:   Dense vectors (384-dimensional, float32)
Cost:     $0 (Local model, 22MB)
Status:   ✅ DONE & TESTED
```

**Main Class:**
```python
EmbeddingModel(model_name="all-MiniLM-L6-v2")

embed_texts(texts: List[str])
  → np.ndarray shape (len(texts), 384)

embed_chunks(chunks: List[Dict])
  → List[Dict] with added "embedding" key

Speed: 14,000 sentences/second on CPU
```

---

#### Step 5: Vector & BM25 Indexing ⏳ NEXT
```
Files:    backend/indexing/vector_store.py
          backend/indexing/bm25_store.py
Purpose:  Store embeddings in two indexes for fast retrieval
Status:   📋 TODO
```

**What it will do:**
- **Vector Store (Qdrant):** Store embeddings + metadata, enable ANN search
- **BM25 Index:** Store keyword index, enable exact term matching

---

### ONLINE PIPELINE (Query Phase)

#### Step 6: Retrieval Pipeline ⏳ NEXT
```
Files:    backend/retrieval/dense.py
          backend/retrieval/sparse.py
          backend/retrieval/fusion.py
          backend/retrieval/reranker.py
Purpose:  Find top-5 most relevant chunks for user query
Status:   📋 TODO
```

**Flow:**
1. Dense Retrieval (Qdrant) → Top-20 semantic matches
2. Sparse Retrieval (BM25) → Top-20 keyword matches
3. RRF Fusion → Merge both rankings → Top-20
4. Re-ranking (cross-encoder) → Top-5 final results

---

#### Step 7: Generation & API ⏳ NEXT
```
Files:    backend/generation/prompt.py
          backend/generation/llm.py
          backend/api/main.py
Purpose:  Generate grounded answers with citations
Status:   📋 TODO
```

**API Endpoints:**
- `POST /index` - Start indexing a channel
- `GET /index/status/{channel_id}` - Check progress
- `POST /query` - Ask a question, get answer with citations

---

#### Step 8: React Frontend ⏳ NEXT
```
Files:    frontend/src/App.jsx
          frontend/src/components/*.jsx
Purpose:  Web UI for indexing and querying
Status:   📋 TODO
```

---

## 🔄 Data Flow Example

### Indexing a Channel
```
Input:  "https://www.youtube.com/@3blue1brown"
         
Step 1 (Crawler)        → [Video1, Video2, ..., Video200]
Step 2 (Fetcher)        → [Segment1, Segment2, ..., Segment5000]
Step 3 (Cleaner)        → [CleanSeg1, CleanSeg2, ..., CleanSeg4950]
Step 4a (Chunker)       → [Chunk1, Chunk2, ..., Chunk1500]
Step 4b (Embedder)      → [Chunk1+embedding, ..., Chunk1500+embedding]
Step 5 (Indexing)       → Ready for queries!
         
Output: Searchable index with 1500 chunks, each with:
        - Text
        - Timestamp (5:23)
        - Video link
        - Dense embedding (384-dim)
        - BM25 keyword index
```

### Querying
```
Input:  "What did he say about neural networks?"

Step 4b (Embed Query)        → [0.23, -0.15, 0.89, ..., 0.12] (384-dim)
Step 6a (Dense Search)       → Top-20 similar chunks
Step 6b (Sparse Search)      → Top-20 keyword matches
Step 6c (RRF Fusion)         → Top-20 fused results
Step 6d (Re-ranking)         → Top-5 best matches
Step 7a (Prompt Builder)     → Format for LLM
Step 7b (LLM)                → Generate answer
Step 8 (Frontend)            → Display with clickable links

Output: "Neural networks are mathematical models that...[citation 1 at 5:23]..."
```

---

## 📊 Model Sizes & Speeds

| Component | Model | Size | Speed | Cost |
|-----------|-------|------|-------|------|
| Embedder | all-MiniLM-L6-v2 | 22MB | 14k sent/sec | Free |
| Re-ranker | ms-marco-MiniLM-L-6-v2 | 22MB | 2k pairs/sec | Free |
| LLM | Ollama qwen2.5:3b | 2GB | 50 tok/sec | Free |
| LLM | Claude Haiku | API | 400 tok/sec | $0.001/1k tokens |

---

## 🔑 Key Variables & Defaults

### Chunker
```
target_tokens = 300          # Tokens per chunk
overlap_tokens = 50          # Tokens between chunks
chars_per_token = 4.5        # Approximate for English
```

### Embedder
```
model_name = "all-MiniLM-L6-v2"
embedding_dim = 384
dtype = float32
```

### Fetcher
```
languages = ['en']           # Default language
preserve_formatting = False  # Keep HTML formatting?
```

### Cleaner
```
filler_words = {37 words}    # um, uh, like, basically, ...
skip_empty = True            # Filter empty segments?
```

---

## 🧪 Running Tests

```bash
# Test Step 1: Crawler
python test/test_step1.py
# Expected: ✅ 3/3 tests pass

# Test Step 2: Fetcher
python test/test_step2.py
# Expected: ✅ 4/4 tests pass

# Test Step 3: Cleaner
python test/test_step3.py
# Expected: ✅ 5/5 tests pass

# Test Step 4: Chunker & Embedder
python test/test_step4.py
# Expected: ✅ 7/7 tests pass
```

---

## 📦 Environment Setup

```bash
# Using conda base (already configured)
conda activate base

# All dependencies installed
pip list | grep -E "youtube-transcript|sentence-transformers|qdrant|rank-bm25|fastapi"

# For testing
python -m pytest test/test_step*.py -v
```

---

## 🎯 End-to-End Workflow

```
User clicks "Index Channel"
    ↓
Frontend calls POST /index with channel URL
    ↓
Backend Step 1 (Crawler): Get all videos
    ↓
Backend Step 2 (Fetcher): Get all transcripts (parallel)
    ↓
Backend Step 3 (Cleaner): Clean all transcripts
    ↓
Backend Step 4a (Chunker): Split into chunks
    ↓
Backend Step 4b (Embedder): Generate embeddings (parallel batches)
    ↓
Backend Step 5 (Index): Store in Qdrant + BM25
    ↓
Frontend shows "✅ Channel indexed! Ready for queries"
    ↓
User types question
    ↓
Backend Step 6 (Retrieve): Find top-5 chunks
    ↓
Backend Step 7 (Generate): Create answer with citations
    ↓
Frontend displays answer with clickable YouTube links
```

---

## 📚 Related Files

- `ARCHITECTURE.md` - Detailed technical documentation
- `PROGRESS.md` - Current implementation status
- `02_IMPLEMENTATION_PLAN.md` - Full technical spec
- `backend/.env` - Configuration (API keys, LLM backend)
- `backend/requirements.txt` - Python dependencies
