"""
Step 6b — Cross-encoder re-ranker
====================================
Takes the top-20 RRF-fused candidates and re-scores each (query, chunk)
pair jointly using a cross-encoder. Returns the top-5 highest-precision
results for the prompt builder.

Bi-encoder vs cross-encoder — why we need both:
  The embedding model (Step 4b) is a bi-encoder: it encodes query and chunk
  independently and compares their vectors. This is fast — chunk vectors are
  pre-computed and stored. But independence is also a weakness: the model
  never sees the query and chunk together, so it misses fine-grained
  relevance signals.

  A cross-encoder takes [query + chunk] concatenated as a single input and
  produces a relevance score. Every query token attends to every chunk token.
  It can see that "how does batch norm differ from layer norm?" is specifically
  asking about a distinction — and rank a chunk explaining the difference
  above one that only mentions batch norm.

  Cross-encoders are too slow to run on the full corpus (no pre-computation).
  The RRF fusion step narrows to top-20 candidates. Re-ranking 20 pairs
  with a small cross-encoder takes ~200ms on CPU — acceptable latency.

  Precision improvement: typically +8 to +15 percentage points on P@5
  compared to bi-encoder retrieval alone. Worth the latency for a Q&A system
  where the top-5 chunks are literally what the LLM uses to generate the answer.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - 22MB, fast on CPU (~50ms per 20 pairs)
  - Trained on MS MARCO passage ranking — generalises well to spoken transcripts
  - Free and local — no API calls
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Lazy-loaded so the model doesn't load on import (cold start matters)
_reranker = None
_reranker_model_name = None

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_reranker(model_name: str = DEFAULT_MODEL):
    """
    Lazy-load the cross-encoder. Called on first rerank() invocation.
    Subsequent calls reuse the cached model.

    Why lazy loading:
      The FastAPI server imports all modules at startup. If we loaded the
      cross-encoder at import time, every server restart would download/load
      a 22MB model before the first request. Lazy loading defers this to
      the first actual re-rank call.
    """
    global _reranker, _reranker_model_name
    if _reranker is None or _reranker_model_name != model_name:
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder: %s", model_name)
        _reranker = CrossEncoder(model_name)
        _reranker_model_name = model_name
        logger.info("Cross-encoder loaded")
    return _reranker


def rerank(
    query: str,
    candidates: List[Dict],
    top_k: int = 5,
    model_name: str = DEFAULT_MODEL,
) -> List[Dict]:
    """
    Re-rank a list of candidate chunks against a query using a cross-encoder.

    Args:
        query:       The user's original question (raw text).
        candidates:  List of chunk dicts from RRF fusion. Must have "text" key.
                     Typically 20 candidates from reciprocal_rank_fusion().
        top_k:       How many to return after re-ranking (default 5).
                     These 5 are injected into the LLM prompt in Step 7.
        model_name:  Cross-encoder model to use.

    Returns:
        List of top_k dicts sorted by cross-encoder score descending.
        Each dict has all original fields plus:
          - rerank_score:    float, cross-encoder relevance score
          - rerank_rank:     int, 1-based position after re-ranking

    Why top_k=5 by default:
      LLMs can attend over longer contexts but quality degrades with noise.
      5 chunks × ~300 tokens each = ~1,500 tokens of context — focused enough
      for the model to reason precisely. If you increase top_k, watch for
      the "lost in the middle" effect (Liu et al. 2023): the model under-attends
      to chunks in positions 3-4 when there are 7+ chunks.
    """
    if not candidates:
        logger.warning("rerank() called with empty candidates list")
        return []

    if not query.strip():
        logger.warning("rerank() called with empty query — returning candidates as-is")
        return candidates[:top_k]

    reranker = _get_reranker(model_name)

    # Build (query, passage) pairs for the cross-encoder
    pairs = [(query, c["text"]) for c in candidates]

    # Cross-encoder scores all pairs in one batched call
    # Returns a float score per pair (higher = more relevant)
    scores = reranker.predict(pairs)

    # Attach scores and sort
    scored = [
        {**c, "rerank_score": float(s)}
        for c, s in zip(candidates, scores)
    ]
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    # Add 1-based rank after re-ranking
    for i, item in enumerate(scored):
        item["rerank_rank"] = i + 1

    result = scored[:top_k]

    logger.debug(
        "Re-ranked %d candidates → top %d | scores: %s",
        len(candidates),
        top_k,
        [f"{r['rerank_score']:.3f}" for r in result],
    )
    return result