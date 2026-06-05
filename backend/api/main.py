"""
FastAPI application with three main endpoints:

POST /index - Start indexing a channel
GET /index/status/{channel_id} - Poll indexing progress
POST /query - Ask a question about a channel
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / '.env')

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
import logging
from collections import deque
import uuid

class MemoryHandler(logging.Handler):
    def __init__(self, capacity=300):
        super().__init__()
        self.capacity = capacity
        self.logs = deque(maxlen=capacity)
        # Use a simple formatter
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"))

    def emit(self, record):
        self.logs.append(self.format(record))

# Setup global memory log handler
memory_handler = MemoryHandler()
logging.getLogger().addHandler(memory_handler)
logging.getLogger().setLevel(logging.INFO)

# Also attach to uvicorn loggers so we capture access logs and uvicorn startup
for logger_name in ["uvicorn", "uvicorn.error", "uvicorn.access"]:
    l = logging.getLogger(logger_name)
    l.addHandler(memory_handler)

logger = logging.getLogger(__name__)

# Global in-memory status store
# In production, use Redis or a database
INDEXING_STATUS: Dict[str, Dict[str, Any]] = {}
app = FastAPI(
    title="YouTube Brain API",
    description="RAG system for YouTube channel semantic search",
    version="0.1.0"
)

# CORS configuration
cors_origins = os.getenv("CORS_ORIGINS", "").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


class IndexRequest(BaseModel):
    channel_url: str
    max_videos: Optional[int] = 200


class QueryRequest(BaseModel):
    channel_id: str
    query: str


def _run_indexing_pipeline(url_or_id: str, max_videos: int):
    """Background task to run the full offline pipeline."""
    try:
        from ingest.crawler import crawl_channel
        
        INDEXING_STATUS[url_or_id] = {"status": "crawling", "progress": 5, "error": None}
        real_channel_id, videos = crawl_channel(url_or_id, max_videos=max_videos)
        
        INDEXING_STATUS[url_or_id]["channel_id"] = real_channel_id
        
        # Link real ID to URL so we can poll either
        if real_channel_id != url_or_id:
            INDEXING_STATUS[real_channel_id] = INDEXING_STATUS[url_or_id]
        
        INDEXING_STATUS[real_channel_id]["status"] = "fetching_transcripts"
        INDEXING_STATUS[real_channel_id]["progress"] = 10
        
        from ingest.fetcher import TranscriptFetcher
        from ingest.cleaner import TranscriptCleaner
        from ingest.chunker import SemanticChunker
        
        fetcher = TranscriptFetcher()
        cleaner = TranscriptCleaner()
        chunker = SemanticChunker()
        
        all_chunks = []
        total_vids = len(videos)
        for i, video in enumerate(videos):
            try:
                res = fetcher.fetch_transcript(video.video_id)
                if res:
                    cleaned = cleaner.clean(res)
                    chunks = chunker.chunk(
                        segments=cleaned,
                        video_id=video.video_id,
                        video_title=video.title,
                        channel_id=real_channel_id,
                        published_at=video.published_at or "",
                        channel_title=video.channel_title
                    )
                    all_chunks.extend(chunks)
            except Exception as e:
                logger.warning(f"Failed to process video {video.video_id}: {e}")
                
            # Progress from 10 to 60
            INDEXING_STATUS[real_channel_id]["progress"] = 10 + int(50 * ((i + 1) / total_vids))
            
        INDEXING_STATUS[real_channel_id]["status"] = "embedding"
        INDEXING_STATUS[real_channel_id]["progress"] = 65
        
        from indexing.embedder import EmbeddingModel
        embedder = EmbeddingModel()
        if all_chunks:
            texts = [c["text"] for c in all_chunks]
            embeddings = embedder.embed_texts(texts)
            for c, emb in zip(all_chunks, embeddings):
                c["embedding"] = emb
                
        INDEXING_STATUS[real_channel_id]["status"] = "indexing"
        INDEXING_STATUS[real_channel_id]["progress"] = 85
        
        from indexing.vector_store import VectorStore
        from indexing.bm25_store import BM25Store
        
        if all_chunks:
            point_ids = [
                str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.get('video_id', '')}_{c.get('start', 0.0)}"))
                for c in all_chunks
            ]
            vs = VectorStore()
            vs.upsert_chunks(all_chunks)
            
            bm25 = BM25Store()
            clean_chunks = [{k: v for k, v in c.items() if k != "embedding"} for c in all_chunks]
            bm25.build(real_channel_id, clean_chunks, point_ids)
            
        INDEXING_STATUS[real_channel_id]["status"] = "completed"
        INDEXING_STATUS[real_channel_id]["progress"] = 100
        logger.info(f"🎉 Indexing successfully completed for channel {real_channel_id} ({len(all_chunks)} chunks indexed)!")
        
    except Exception as e:
        logger.error(f"Indexing failed: {e}", exc_info=True)
        # Update whichever key was used
        if 'real_channel_id' in locals() and real_channel_id in INDEXING_STATUS:
            INDEXING_STATUS[real_channel_id]["status"] = "error"
            INDEXING_STATUS[real_channel_id]["error"] = str(e)
        else:
            INDEXING_STATUS[url_or_id] = {"status": "error", "progress": 0, "error": str(e)}


@app.post("/index")
async def start_indexing(req: IndexRequest, background_tasks: BackgroundTasks):
    """
    Start indexing a YouTube channel.
    """
    url = req.channel_url
    if url in INDEXING_STATUS and INDEXING_STATUS[url]["status"] not in ["completed", "error"]:
        return {"status": "already_running", "channel_url": url}
        
    INDEXING_STATUS[url] = {"status": "started", "progress": 0, "error": None}
    background_tasks.add_task(_run_indexing_pipeline, url, req.max_videos)
    return {"status": "started", "channel_url": url}


@app.get("/index/status/{channel_id}")
async def get_indexing_status(channel_id: str):
    """
    Get indexing progress for a channel.
    """
    if channel_id not in INDEXING_STATUS:
        return {"status": "not_found", "progress": 0}
        
    return INDEXING_STATUS[channel_id]


@app.get("/channels")
async def list_channels():
    """
    List all indexed channels.
    """
    channels = []
    try:
        from pathlib import Path
        bm25_dir = Path("bm25_indexes")
        if bm25_dir.exists():
            from indexing.bm25_store import BM25Store
            store = BM25Store(str(bm25_dir))
            for pkl in bm25_dir.glob("bm25_*.pkl"):
                channel_id = pkl.stem.replace("bm25_", "")
                index = store._load(channel_id)
                channel_title = channel_id
                if index and index.payloads:
                    channel_title = index.payloads[0].get("channel_title", channel_id)
                
                channels.append({
                    "channel_id": channel_id,
                    "channel_title": channel_title
                })
    except Exception as e:
        logger.error(f"Failed to list channels: {e}")
        
    return {"channels": channels}

@app.get("/logs")
async def get_logs():
    """
    Return recent backend logs for the UI sidebar.
    """
    return {"logs": list(memory_handler.logs)}

# Lazy load retriever/generator so they don't block app startup
_retriever = None
_generator = None

def get_retriever():
    global _retriever
    if _retriever is None:
        from retrieval.retriever import Retriever
        _retriever = Retriever()
    return _retriever

def get_generator():
    global _generator
    if _generator is None:
        from generation.generator import Generator
        _generator = Generator()
    return _generator


@app.post("/query")
async def query_channel(req: QueryRequest):
    """
    Ask a question about a channel.
    """
    try:
        retriever = get_retriever()
        generator = get_generator()
        
        chunks = retriever.retrieve(req.query, req.channel_id)
        answer = generator.generate(req.query, chunks)
        
        return answer.to_dict()
    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
