"""
Step 6a — RRF fusion
=====================
Merges the dense (Qdrant) and sparse (BM25) ranked result lists into a
single unified ranking using Reciprocal Rank Fusion.

Why RRF instead of score normalisation?
  The naive approach would be to normalise both sets of scores to [0, 1]
  and sum them. This fails because BM25 scores and cosine similarity scores
  are on completely different scales with different distributions.
  BM25 scores depend on corpus size and term frequency — a score of 4.2
  means something different in a 100-chunk corpus vs a 10,000-chunk corpus.
  Cosine similarity is bounded [−1, 1] but its distribution varies by model.

  RRF ignores scores entirely and works only on ranks:

    RRF_score(chunk) = Σ  1 / (k + rank_in_list)
                    all lists

  Where k=60 is a constant that dampens the impact of very top ranks
  (prevents a rank-1 result from dominating the fusion completely).

  Properties that make RRF the right choice here:
    - Scale-invariant: works regardless of score magnitude
    - Robust: a chunk ranked #1 in one list and #5 in another beats a chunk
      that only appears in one list
    - Simple: no hyperparameters to tune beyond k (60 is well-established)
    - Proven: the original Cormack et al. 2009 paper showed it outperforms
      weighted score combination on most IR benchmarks

  Chunks that appear in BOTH lists get contributions from both terms —
  their RRF score is effectively doubled relative to single-list chunks.
  This is the key insight: agreement between retrievers is a strong signal.
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# The k constant in RRF. 60 is the standard value from the original paper.
# Higher k → smoother fusion (rank-1 advantage reduced)
# Lower k → rank-1 dominates more aggressively
# Don't tune this without a proper eval set — 60 works well in practice.
RRF_K = 60


def reciprocal_rank_fusion(
    dense_results: List[Dict],
    sparse_results: List[Dict],
    top_k: int = 20,
    k: int = RRF_K,
) -> List[Dict]:
    """
    Fuse dense (Qdrant) and sparse (BM25) result lists using RRF.

    Each result in both lists must have an "id" field (the Qdrant point ID).
    This is the join key — results with the same ID across both lists are
    merged into a single entry with accumulated RRF score.

    Args:
        dense_results:  List of result dicts from VectorStore.search().
                        Must have "id" and "score" fields.
        sparse_results: List of result dicts from BM25Store.search().
                        Must have "id" and "score" fields.
        top_k:          Number of fused results to return (default 20).
                        These 20 are the input to the re-ranker in Step 6b.
        k:              RRF constant (default 60).

    Returns:
        List of up to top_k result dicts sorted by RRF score descending.
        Each dict contains:
          - id:           Qdrant point ID
          - rrf_score:    Combined RRF score (for debugging/logging)
          - dense_rank:   Rank in dense list (None if not in dense results)
          - sparse_rank:  Rank in sparse list (None if not in sparse results)
          - source:       "dense", "sparse", or "both"
          - text, start, end, video_id, video_title, youtube_url,
            channel_id, published_at  (from whichever list contained it)

    Example:
        dense  = [{"id": "abc", "score": 0.92, "text": "...", ...}, ...]
        sparse = [{"id": "abc", "score": 4.1,  "text": "...", ...}, ...]

        # "abc" appears in both → gets RRF from both lists
        fused = reciprocal_rank_fusion(dense, sparse)
        # fused[0]["id"] == "abc", fused[0]["source"] == "both"
    """
    # scores[id] = accumulated RRF score
    scores: Dict[str, float] = {}
    # meta[id] = payload dict (from whichever list we see it in first)
    meta: Dict[str, Dict] = {}
    # track per-list ranks for diagnostics
    dense_ranks: Dict[str, int] = {}
    sparse_ranks: Dict[str, int] = {}

    # Process dense results
    for rank, result in enumerate(dense_results, start=1):
        rid = result["id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank)
        dense_ranks[rid] = rank
        if rid not in meta:
            meta[rid] = _extract_payload(result)

    # Process sparse results
    for rank, result in enumerate(sparse_results, start=1):
        rid = result["id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank)
        sparse_ranks[rid] = rank
        if rid not in meta:
            meta[rid] = _extract_payload(result)

    # Sort by RRF score descending
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    fused = []
    for rid in sorted_ids[:top_k]:
        in_dense  = rid in dense_ranks
        in_sparse = rid in sparse_ranks

        if in_dense and in_sparse:
            source = "both"
        elif in_dense:
            source = "dense"
        else:
            source = "sparse"

        entry = {
            "id":           rid,
            "rrf_score":    round(scores[rid], 6),
            "dense_rank":   dense_ranks.get(rid),
            "sparse_rank":  sparse_ranks.get(rid),
            "source":       source,
            **meta[rid],
        }
        fused.append(entry)

    _log_fusion_summary(fused, len(dense_results), len(sparse_results))
    return fused


def _extract_payload(result: Dict) -> Dict:
    """Extract the chunk payload fields from a result dict."""
    return {
        "text":         result.get("text", ""),
        "start":        result.get("start", 0.0),
        "end":          result.get("end", 0.0),
        "video_id":     result.get("video_id", ""),
        "video_title":  result.get("video_title", ""),
        "youtube_url":  result.get("youtube_url", ""),
        "channel_id":   result.get("channel_id", ""),
        "published_at": result.get("published_at", ""),
    }


def _log_fusion_summary(fused: List[Dict], n_dense: int, n_sparse: int) -> None:
    """Log a one-line summary of the fusion for debugging."""
    n_both   = sum(1 for r in fused if r["source"] == "both")
    n_dense  = sum(1 for r in fused if r["source"] == "dense")
    n_sparse = sum(1 for r in fused if r["source"] == "sparse")
    logger.debug(
        "RRF fusion: %d results (both=%d, dense-only=%d, sparse-only=%d)",
        len(fused), n_both, n_dense, n_sparse
    )