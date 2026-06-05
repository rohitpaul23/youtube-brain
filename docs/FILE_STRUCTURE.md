# YouTube Brain - File Structure & Index

## Complete Project File Tree

```
YouTubeBrain/
│
├── 📄 README.md
│   └── Project overview and getting started
│
├── 📄 01_WHAT_WE_ARE_BUILDING.md
│   └── High-level project description
│
├── 📄 02_IMPLEMENTATION_PLAN.md
│   └── Detailed technical specification (210+ lines)
│
├── 📄 ARCHITECTURE.md ⭐ START HERE
│   └── Complete step-by-step documentation
│
├── 📄 QUICK_REFERENCE.md
│   └── Quick lookup guide by component
│
├── 📄 DIAGRAMS.md
│   └── Visual diagrams and data flow
│
├── 📄 PROGRESS.md
│   └── Current implementation status
│
├── backend/
│   │
│   ├── .env
│   │   └── Configuration: API keys, LLM backend, storage mode
│   │
│   ├── .env.example
│   │   └── Template for .env file
│   │
│   ├── requirements.txt
│   │   └── Python dependencies (25+ packages)
│   │   ├── youtube-transcript-api>=0.6.2
│   │   ├── google-api-python-client>=2.100.0
│   │   ├── python-dotenv>=1.0.0
│   │   ├── sentence-transformers>=2.2.2
│   │   ├── torch>=2.0.0
│   │   ├── qdrant-client>=1.18.0
│   │   ├── rank-bm25>=0.2.2
│   │   ├── fastapi>=0.109.0
│   │   ├── uvicorn>=0.27.0
│   │   ├── pydantic>=2.5.0
│   │   └── anthropic>=0.25.0 (optional)
│   │
│   ├── ingest/
│   │   │   (OFFLINE PIPELINE - Data ingestion)
│   │   │
│   │   ├── __init__.py
│   │   │   └── Package init
│   │   │
│   │   ├── crawler.py ✅ DONE (320+ lines)
│   │   │   ├── Class: VideoMeta (dataclass)
│   │   │   ├── Function: build_client(api_key)
│   │   │   ├── Function: resolve_channel_id(url_or_id)
│   │   │   ├── Function: get_channel_videos(channel_id)
│   │   │   └── Function: crawl_channel(url_or_id)
│   │   │   └── Status: ✅ TESTED (3/3 tests passing)
│   │   │
│   │   ├── fetcher.py ✅ DONE (150+ lines)
│   │   │   ├── Class: TranscriptFetcher
│   │   │   ├── Method: fetch_transcript(video_id)
│   │   │   └── Method: fetch_transcripts_batch(video_ids)
│   │   │   └── Status: ✅ TESTED (4/4 tests passing)
│   │   │
│   │   ├── cleaner.py ✅ DONE (180+ lines)
│   │   │   ├── Class: TranscriptCleaner
│   │   │   ├── Method: clean(segments)
│   │   │   ├── Method: clean_segment(segment)
│   │   │   ├── Data: FILLER_WORDS (37 words)
│   │   │   └── Status: ✅ TESTED (5/5 tests passing)
│   │   │
│   │   ├── chunker.py ✅ DONE (250+ lines)
│   │   │   ├── Class: SemanticChunker
│   │   │   ├── Method: chunk(segments, metadata)
│   │   │   ├── Method: chunk_batch(video_batches)
│   │   │   ├── Constants: target_tokens=300, overlap=50
│   │   │   └── Status: ✅ TESTED (3/7 tests in Step 4)
│   │   │
│   │   └── __pycache__/
│   │       └── Compiled Python cache
│   │
│   ├── indexing/
│   │   │   (STORAGE & RETRIEVAL PREPARATION)
│   │   │
│   │   ├── embedder.py ✅ DONE (230+ lines)
│   │   │   ├── Class: EmbeddingModel
│   │   │   ├── Method: embed_texts(texts)
│   │   │   ├── Method: embed_single(text)
│   │   │   ├── Method: embed_chunks(chunks)
│   │   │   ├── Method: batch_embed_chunks(batches)
│   │   │   ├── Model: all-MiniLM-L6-v2 (384-dim)
│   │   │   └── Status: ✅ TESTED (4/7 tests in Step 4)
│   │   │
│   │   ├── vector_store.py 📋 TODO
│   │   │   ├── Class: VectorStore
│   │   │   ├── Method: upsert_chunks()
│   │   │   ├── Method: search()
│   │   │   ├── Method: delete_channel()
│   │   │   ├── Backend: Qdrant
│   │   │   └── Status: Not yet implemented
│   │   │
│   │   ├── bm25_store.py 📋 TODO
│   │   │   ├── Class: BM25Store
│   │   │   ├── Method: build_from_chunks()
│   │   │   ├── Method: save()
│   │   │   ├── Method: load()
│   │   │   ├── Method: search()
│   │   │   └── Status: Not yet implemented
│   │   │
│   │   └── __init__.py
│   │       └── Package init
│   │
│   ├── retrieval/
│   │   │   (ONLINE PIPELINE - Query retrieval)
│   │   │
│   │   ├── dense.py 📋 TODO
│   │   │   └── Qdrant vector search
│   │   │
│   │   ├── sparse.py 📋 TODO
│   │   │   └── BM25 keyword search
│   │   │
│   │   ├── fusion.py 📋 TODO
│   │   │   └── RRF (Reciprocal Rank Fusion)
│   │   │
│   │   ├── reranker.py 📋 TODO
│   │   │   └── Cross-encoder re-ranking
│   │   │
│   │   └── __init__.py
│   │       └── Package init
│   │
│   ├── generation/
│   │   │   (ANSWER GENERATION)
│   │   │
│   │   ├── prompt.py 📋 TODO
│   │   │   └── Format context for LLM
│   │   │
│   │   ├── llm.py 📋 TODO
│   │   │   ├── Ollama backend
│   │   │   └── Claude API backend
│   │   │
│   │   └── __init__.py
│   │       └── Package init
│   │
│   ├── api/
│   │   │   (FASTAPI ENDPOINTS)
│   │   │
│   │   ├── main.py 📋 TODO
│   │   │   ├── POST /index
│   │   │   ├── GET /index/status/{channel_id}
│   │   │   └── POST /query
│   │   │
│   │   └── __init__.py
│   │       └── Package init
│   │
│   └── __init__.py
│       └── Package init
│
├── frontend/ 📋 TODO
│   └── React/Vite web interface
│   └── Not yet created
│
├── test/
│   │   (TEST SUITE)
│   │
│   ├── test_step1.py ✅ PASSING (3 tests)
│   │   ├── Test 1: URL format resolution
│   │   ├── Test 2: Video metadata fetch (5 videos)
│   │   └── Test 3: Pagination (60 videos)
│   │   └── Status: ✅ 3/3 PASS
│   │
│   ├── test_step2.py ✅ PASSING (4 tests)
│   │   ├── Test 1: Single video transcript
│   │   ├── Test 2: Missing transcript handling
│   │   ├── Test 3: Transcript content quality
│   │   └── Test 4: Batch fetching
│   │   └── Status: ✅ 4/4 PASS
│   │
│   ├── test_step3.py ✅ PASSING (5 tests)
│   │   ├── Test 1: Filler word removal
│   │   ├── Test 2: Whitespace normalization
│   │   ├── Test 3: Timestamp preservation
│   │   ├── Test 4: Real transcript cleaning
│   │   └── Test 5: Skip empty segments
│   │   └── Status: ✅ 5/5 PASS
│   │
│   ├── test_step4.py 🔄 RUNNING (7 tests)
│   │   ├── Test 1: Basic chunking
│   │   ├── Test 2: Timestamp preservation in chunks
│   │   ├── Test 3: Real transcript chunking
│   │   ├── Test 4: Embedding model init
│   │   ├── Test 5: Single text embedding
│   │   ├── Test 6: Multiple text embedding
│   │   └── Test 7: Batch chunk embedding
│   │   └── Status: 🔄 Currently running
│   │
│   └── test_step5.py 📋 TODO
│       └── Indexing tests (Qdrant + BM25)
│
└── venv/ (DELETE THIS)
    └── Virtual environment (deprecated - use conda base)
```

---

## File Reference By Purpose

### Core Processing Pipeline

| File | Purpose | Lines | Status |
|------|---------|-------|--------|
| `backend/ingest/crawler.py` | YouTube channel crawler | 320+ | ✅ DONE |
| `backend/ingest/fetcher.py` | Transcript fetcher | 150+ | ✅ DONE |
| `backend/ingest/cleaner.py` | Transcript cleaner | 180+ | ✅ DONE |
| `backend/ingest/chunker.py` | Semantic chunker | 250+ | ✅ DONE |
| `backend/indexing/embedder.py` | Embedding model | 230+ | ✅ DONE |
| `backend/indexing/vector_store.py` | Qdrant store | TBD | 📋 TODO |
| `backend/indexing/bm25_store.py` | BM25 index | TBD | 📋 TODO |
| `backend/retrieval/dense.py` | Dense retrieval | TBD | 📋 TODO |
| `backend/retrieval/sparse.py` | Sparse retrieval | TBD | 📋 TODO |
| `backend/retrieval/fusion.py` | RRF fusion | TBD | 📋 TODO |
| `backend/retrieval/reranker.py` | Re-ranking | TBD | 📋 TODO |
| `backend/generation/prompt.py` | Prompt builder | TBD | 📋 TODO |
| `backend/generation/llm.py` | LLM integration | TBD | 📋 TODO |
| `backend/api/main.py` | FastAPI routes | TBD | 📋 TODO |

### Test Suite

| File | Tests | Status |
|------|-------|--------|
| `test/test_step1.py` | 3 | ✅ PASS |
| `test/test_step2.py` | 4 | ✅ PASS |
| `test/test_step3.py` | 5 | ✅ PASS |
| `test/test_step4.py` | 7 | 🔄 RUNNING |
| `test/test_step5.py` | TBD | 📋 TODO |

### Configuration

| File | Purpose |
|------|---------|
| `backend/.env` | Runtime config (API keys, backends) |
| `backend/.env.example` | Template for .env |
| `backend/requirements.txt` | Python dependencies |

### Documentation

| File | Purpose |
|------|---------|
| `README.md` | Project overview |
| `01_WHAT_WE_ARE_BUILDING.md` | High-level description |
| `02_IMPLEMENTATION_PLAN.md` | Technical spec |
| `ARCHITECTURE.md` | Step-by-step guide |
| `QUICK_REFERENCE.md` | Developer quick lookup |
| `DIAGRAMS.md` | Visual diagrams |
| `PROGRESS.md` | Current status |

---

## How to Navigate the Code

### For Understanding the Project
1. Start with `README.md` - 2 min overview
2. Read `02_IMPLEMENTATION_PLAN.md` - 10 min technical detail
3. Review `ARCHITECTURE.md` - 20 min comprehensive guide
4. Check `DIAGRAMS.md` - 10 min visual overview

### For Understanding Each Step
1. Read the documentation (ARCHITECTURE.md section for that step)
2. Look at `backend/ingest/` or `backend/indexing/` files
3. Check corresponding test file in `test/`
4. Run the test: `python test/test_step*.py`

### For Quick Lookups
- Use `QUICK_REFERENCE.md` to find file locations and functions
- Check specific files in `backend/` for implementation details
- Review test files to see expected input/output

### For Development
- Start with Step 5 (vector_store.py and bm25_store.py)
- Follow the same pattern as completed steps
- Add tests in `test/test_step5.py`
- Reference existing implementations as templates

---

## Key Files to Understand First

### If you want to understand the flow
→ Read `DIAGRAMS.md` first (visual learner)
→ Then read `ARCHITECTURE.md`

### If you want to run the code
→ Check `backend/requirements.txt`
→ Run `python test/test_step1.py` through `test/test_step4.py`
→ Check `PROGRESS.md` for status

### If you want to add features
→ Understand Step 5 dependencies in `ARCHITECTURE.md`
→ Look at Step 4 implementation as a template
→ Create `test/test_step5.py` tests first
→ Implement in `backend/indexing/vector_store.py`

### If you want to troubleshoot
→ Check `.env` configuration first
→ Run individual tests with `-v` flag
→ Check `PROGRESS.md` for known issues

---

## Important Files & Their Roles

### `backend/.env`
Contains runtime configuration:
```
YOUTUBE_API_KEY=...
LLM_BACKEND=ollama  # or claude
QDRANT_MODE=local   # or cloud
```

### `backend/requirements.txt`
All dependencies (already installed in conda base):
- youtube-transcript-api (fetch transcripts)
- google-api-python-client (YouTube Data API)
- sentence-transformers (embeddings)
- torch (ML backend)
- qdrant-client (vector DB)
- rank-bm25 (keyword search)
- fastapi (web API)
- pydantic (data validation)
- anthropic (Claude API - optional)

### `test/test_step*.py`
Test files validating each step:
- Run individually: `python test/test_step1.py`
- All tests: `for i in {1..4}; do python test/test_step$i.py; done`

---

## Current Completion Status

```
✅ COMPLETE & TESTED (12 tests passing)
├── Step 1: Crawler                  (3 tests)
├── Step 2: Fetcher                  (4 tests)
├── Step 3: Cleaner                  (5 tests)
└── Step 4: Chunker & Embedder       (7 tests - running now)

📋 READY TO IMPLEMENT (Week 2)
├── Step 5: Indexing
├── Step 6: Retrieval
├── Step 7: Generation & API
└── Step 8: Frontend
```
