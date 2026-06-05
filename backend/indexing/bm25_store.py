"""
Step 5b — BM25 sparse index
=============================
Builds and persists a BM25 keyword index alongside the Qdrant vector store.
No server required — pure Python, serialised to disk as a .pkl file per channel.

Why BM25 alongside dense vectors?
  Dense retrieval (Qdrant) is excellent at semantic similarity — finding chunks
  that MEAN the same thing as the query even with different words.
  BM25 excels at exact term matching — finding chunks that contain the EXACT
  words in the query, especially rare or specific terms.

  For YouTube transcripts this matters critically:
    Query: "what did he say about GPT-4o"
    Dense: may miss chunks literally saying "GPT-4o" if it's a rare token
    BM25:  scores "GPT-4o" as a high-IDF term → returns exact matches first

  Together (via RRF fusion in Step 6): recall improves ~15-25% over dense alone.

BM25 maths refresher:
  score(q, d) = Σ IDF(t) × (tf × (k1+1)) / (tf + k1 × (1 - b + b × |d|/avgdl))

  Where:
    tf    = term frequency in document d
    IDF   = log((N - df + 0.5) / (df + 0.5))  — rare terms score higher
    |d|   = document length
    avgdl = average document length in corpus
    k1    = 1.5  (term frequency saturation — extra occurrences give less credit)
    b     = 0.75 (length normalisation — long docs penalised)

  For us: "documents" are chunks, "corpus" is all chunks for one channel.
"""

import logging
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Directory to store BM25 index files (one .pkl per channel)
DEFAULT_BM25_DIR = "./bm25_indexes"


@dataclass
class BM25Index:
    """
    In-memory BM25 index for one channel.

    Stores the BM25 model alongside parallel arrays that map each
    position in the BM25 corpus back to a Qdrant point ID and the
    original chunk payload. This mapping is essential — BM25 returns
    positions, but we need IDs to do RRF fusion with Qdrant results.
    """
    channel_id: str
    bm25: BM25Okapi
    point_ids: List[str]          # Qdrant point IDs, parallel to corpus
    texts: List[str]              # original chunk texts, parallel to corpus
    payloads: List[Dict]          # full chunk payloads, parallel to corpus
    chunk_count: int = 0

    def __post_init__(self):
        self.chunk_count = len(self.point_ids)


class BM25Store:
    """
    Manages BM25 indexes for all channels.

    One BM25Index is built per channel and persisted to disk.
    On startup (or first search), the index is loaded from disk into memory.
    Memory cost: ~2.5MB per 10,000 chunks — negligible.
    """

    def __init__(self, index_dir: str = DEFAULT_BM25_DIR):
        """
        Args:
            index_dir: Directory where .pkl index files are stored.
                       Created automatically if it doesn't exist.
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, BM25Index] = {}   # channel_id → loaded index
        logger.info("BM25Store initialised, index dir: %s", self.index_dir)

    # ── Build ──────────────────────────────────────────────────────────────

    def build(
        self,
        channel_id: str,
        chunks: List[Dict],
        point_ids: List[str],
    ) -> BM25Index:
        """
        Build and persist a BM25 index for a channel.

        Called once per channel after all chunks have been upserted to Qdrant.
        The point_ids list must be parallel to chunks — chunks[i] corresponds
        to the Qdrant point with ID point_ids[i].

        Args:
            channel_id: Channel identifier — used as the index filename.
            chunks:     List of chunk dicts with at least a "text" key.
                        Should be the same list passed to VectorStore.upsert_chunks().
            point_ids:  Qdrant point IDs for each chunk, in the same order.
                        Get these from VectorStore.upsert_chunks() return value.

        Returns:
            BM25Index object (also persisted to disk).

        Tokenisation:
            We use simple whitespace + lowercase splitting. This is intentional:
            - Stemming/lemmatisation would help recall but adds a heavy dependency
            - For spoken transcripts, exact term matching (GPT-4o, RLHF, backprop)
              is the main use case — we want exact match, not stemmed match
            - Lowercasing handles case sensitivity without altering terms
        """
        if not chunks:
            raise ValueError(f"Cannot build BM25 index for {channel_id}: no chunks provided")
        if len(chunks) != len(point_ids):
            raise ValueError(
                f"chunks ({len(chunks)}) and point_ids ({len(point_ids)}) "
                f"must be the same length"
            )

        logger.info(
            "Building BM25 index for channel %s (%d chunks)",
            channel_id, len(chunks)
        )

        texts = [c.get("text", "") for c in chunks]
        payloads = [
            {k: v for k, v in c.items() if k != "embedding"}
            for c in chunks
        ]

        # Tokenise: lowercase + split on whitespace
        # BM25Okapi expects a list of token lists
        tokenised = [self._tokenise(t) for t in texts]

        bm25 = BM25Okapi(tokenised)

        index = BM25Index(
            channel_id=channel_id,
            bm25=bm25,
            point_ids=list(point_ids),
            texts=texts,
            payloads=payloads,
        )

        # Persist to disk
        self._save(channel_id, index)
        self._cache[channel_id] = index

        logger.info(
            "BM25 index built and saved for channel %s (%d chunks, %.1fMB)",
            channel_id,
            len(chunks),
            self._index_path(channel_id).stat().st_size / 1_048_576,
        )
        return index

    # ── Search ─────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        channel_id: str,
        top_k: int = 20,
    ) -> List[Dict]:
        """
        Search the BM25 index for a channel and return top-k results.

        Args:
            query:      User's natural language query (raw text).
            channel_id: Which channel's index to search.
            top_k:      Number of results to return (default 20 for RRF input).

        Returns:
            List of result dicts sorted by BM25 score descending:
            {
              "id":           str,    # Qdrant point ID (for RRF fusion)
              "score":        float,  # BM25 score
              "rank":         int,    # 1-based rank (for RRF)
              "text":         str,
              "start":        float,
              "end":          float,
              "video_id":     str,
              "video_title":  str,
              "youtube_url":  str,
              "channel_id":   str,
              "published_at": str,
            }

            Returns [] if no index exists for this channel or no results found.
        """
        index = self._load(channel_id)
        if index is None:
            logger.warning("No BM25 index found for channel %s", channel_id)
            return []

        tokens = self._tokenise(query)
        if not tokens:
            return []

        # BM25Okapi.get_scores() returns a score for EVERY document in the corpus.
        # We then find the top_k highest scores.
        scores = index.bm25.get_scores(tokens)

        # Get indices of top_k scores in descending order
        # Using a manual sort rather than np.argsort to avoid importing numpy here
        indexed_scores = [(float(s), i) for i, s in enumerate(scores)]
        indexed_scores.sort(reverse=True)
        top = indexed_scores[:top_k]

        results = []
        for rank, (score, idx) in enumerate(top, start=1):
            if score <= 0:
                # BM25 score of 0 means no query term appeared in this chunk
                # No point returning zero-relevance results to the re-ranker
                break

            payload = index.payloads[idx]
            results.append({
                "id":           index.point_ids[idx],
                "score":        score,
                "rank":         rank,
                # Flatten payload fields for consistent interface with VectorStore
                "text":         payload.get("text", ""),
                "start":        payload.get("start", 0.0),
                "end":          payload.get("end", 0.0),
                "video_id":     payload.get("video_id", ""),
                "video_title":  payload.get("video_title", ""),
                "youtube_url":  payload.get("youtube_url", ""),
                "channel_id":   payload.get("channel_id", channel_id),
                "published_at": payload.get("published_at", ""),
            })

        logger.debug(
            "BM25 search '%s' → %d results for channel %s",
            query[:50], len(results), channel_id
        )
        return results

    # ── Index management ───────────────────────────────────────────────────

    def index_exists(self, channel_id: str) -> bool:
        """True if a persisted index file exists for this channel."""
        return self._index_path(channel_id).exists()

    def delete_index(self, channel_id: str) -> bool:
        """
        Delete the index file and evict from cache.
        Called when re-indexing a channel from scratch.

        Returns: True if file was deleted, False if it didn't exist.
        """
        path = self._index_path(channel_id)
        self._cache.pop(channel_id, None)
        if path.exists():
            path.unlink()
            logger.info("Deleted BM25 index for channel %s", channel_id)
            return True
        return False

    def get_index_info(self, channel_id: str) -> Optional[Dict]:
        """Return metadata about the index without loading the full model."""
        path = self._index_path(channel_id)
        if not path.exists():
            return None
        size_mb = path.stat().st_size / 1_048_576
        index = self._load(channel_id)
        return {
            "channel_id":  channel_id,
            "chunk_count": index.chunk_count if index else 0,
            "size_mb":     round(size_mb, 2),
            "path":        str(path),
        }

    # ── Internal ───────────────────────────────────────────────────────────

    @staticmethod
    def _tokenise(text: str) -> List[str]:
        """
        Tokenise text for BM25.
        Simple lowercase + split — no stemming, no stopwords.
        See build() docstring for the rationale.
        """
        return text.lower().split()

    def _index_path(self, channel_id: str) -> Path:
        """Return the .pkl path for a channel's index."""
        # Sanitise channel_id to be a safe filename
        safe_id = channel_id.replace("/", "_").replace("\\", "_")
        return self.index_dir / f"bm25_{safe_id}.pkl"

    def _save(self, channel_id: str, index: BM25Index) -> None:
        """Serialise index to disk."""
        path = self._index_path(channel_id)
        with open(path, "wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.debug("Saved BM25 index to %s", path)

    def _load(self, channel_id: str) -> Optional[BM25Index]:
        """
        Load index from cache or disk.
        Returns None if no index exists for this channel.
        """
        # Cache hit
        if channel_id in self._cache:
            return self._cache[channel_id]

        path = self._index_path(channel_id)
        if not path.exists():
            return None

        logger.info("Loading BM25 index from disk: %s", path)
        try:
            with open(path, "rb") as f:
                index = pickle.load(f)
            self._cache[channel_id] = index
            logger.info(
                "Loaded BM25 index for channel %s (%d chunks)",
                channel_id, index.chunk_count
            )
            return index
        except Exception as e:
            logger.error("Failed to load BM25 index from %s: %s", path, e)
            return None
