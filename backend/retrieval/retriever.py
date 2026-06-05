"""
Step 6c — Retriever (online pipeline orchestrator)
====================================================
The single public entry point for query-time retrieval.
Orchestrates the complete online pipeline:

  Query → embed → dense search  ─┐
       → tokenise → BM25 search  ─┴→ RRF fusion → re-rank → top-5 chunks

Every other retrieval module (vector_store, bm25_store, fusion, reranker)
is an implementation detail hidden behind this class.
The FastAPI endpoint and the generation module only call Retriever.retrieve().

Pipeline decisions made here:
  - dense top-k:  20  (wide net for recall)
  - sparse top-k: 20  (wide net for recall)
  - RRF top-k:    20  (merged pool for re-ranker)
  - rerank top-k:  5  (final precision pass — these go into the LLM prompt)

These defaults are based on the Chapter 5 analysis:
  Recall@20 with hybrid = ~91%
  Precision@5 after re-rank = ~93%
  Total latency budget: <100ms (dense ~8ms + BM25 ~5ms + RRF ~1ms + rerank ~80ms)
"""

import logging
from typing import Dict, List, Optional

from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store
from indexing.embedder import EmbeddingModel
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank

logger = logging.getLogger(__name__)


class Retriever:
    """
    Orchestrates the full online retrieval pipeline for a single query.

    Designed to be instantiated once per FastAPI app and reused across requests.
    All heavy resources (Qdrant client, BM25 indexes, embedding model,
    cross-encoder) are initialised once and kept in memory.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_store: Optional[BM25Store] = None,
        embedder: Optional[EmbeddingModel] = None,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rerank_top_k: int = 5,
    ):
        """
        Args:
            vector_store:  Shared VectorStore instance. Created if not provided.
            bm25_store:    Shared BM25Store instance. Created if not provided.
            embedder:      Shared EmbeddingModel instance. Created if not provided.
            dense_top_k:   Candidates to retrieve from Qdrant (default 20).
            sparse_top_k:  Candidates to retrieve from BM25 (default 20).
            rerank_top_k:  Final chunks to return after re-ranking (default 5).

        Dependency injection pattern:
            The default (no args) creates all dependencies internally.
            When testing, inject mock/test instances directly.
            The FastAPI app creates one Retriever at startup and shares it
            across all request handlers — no re-initialisation per request.
        """
        self.vs = vector_store or VectorStore()
        self.bm25 = bm25_store or BM25Store()
        self.embedder = embedder or EmbeddingModel()
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rerank_top_k = rerank_top_k

        logger.info(
            "Retriever ready (dense_k=%d, sparse_k=%d, rerank_k=%d)",
            dense_top_k, sparse_top_k, rerank_top_k
        )

    def retrieve(
        self,
        query: str,
        channel_id: str,
    ) -> List[Dict]:
        """
        Run the full retrieval pipeline for a query against one channel.

        Args:
            query:      User's natural language question (raw text).
            channel_id: Which channel to search. Must be indexed.

        Returns:
            List of up to rerank_top_k chunk dicts, sorted by relevance.
            Each dict contains:
              text, start, end, video_id, video_title, youtube_url,
              channel_id, published_at, rerank_score, rerank_rank,
              rrf_score, dense_rank, sparse_rank, source

        Returns [] if:
          - The channel has no indexed content
          - The query is empty
          - Both dense and sparse return no results

        Typical latency breakdown (CPU, 40k chunks):
          Embed query:       ~5ms
          Dense search:      ~8ms
          BM25 search:       ~5ms
          RRF fusion:        ~1ms
          Cross-encoder:     ~80ms (20 pairs × ~300 tokens)
          Total:            ~100ms
        """
        query = query.strip()
        if not query:
            logger.warning("retrieve() called with empty query")
            return []

        if not self.vs.channel_is_indexed(channel_id):
            logger.warning(
                "Channel %s has no indexed content. Index it first.",
                channel_id
            )
            return []

        logger.info("Retrieving for query: '%s' | channel: %s", query[:60], channel_id)

        # Step 1: embed the query
        query_vec = self.embedder.embed_query(query)

        # Steps 2+3: dense and sparse search run independently
        # (could be parallelised with threading in a future optimisation)
        dense_results  = self.vs.search(query_vec, channel_id, top_k=self.dense_top_k)
        sparse_results = self.bm25.search(query, channel_id, top_k=self.sparse_top_k)

        logger.debug(
            "Dense: %d results, Sparse: %d results",
            len(dense_results), len(sparse_results)
        )

        if not dense_results and not sparse_results:
            logger.warning("Both dense and sparse returned no results for: %s", query)
            return []

        # Step 4: RRF fusion
        fused = reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            top_k=20,           # wide pool for the re-ranker
        )

        # Step 5: cross-encoder re-rank → final top-k
        final = rerank(query, fused, top_k=self.rerank_top_k)

        logger.info(
            "Retrieved %d chunks for '%s' (dense=%d, sparse=%d, fused=%d)",
            len(final), query[:40], len(dense_results), len(sparse_results), len(fused)
        )
        return final

    def retrieve_debug(
        self,
        query: str,
        channel_id: str,
    ) -> Dict:
        """
        Same as retrieve() but returns intermediate results at every stage.
        Used during development to understand why a specific query succeeds or fails.

        Returns a dict with:
          dense_results:   raw Qdrant results (top-20)
          sparse_results:  raw BM25 results (top-20)
          fused_results:   after RRF (top-20 with rrf_score, source)
          final_results:   after re-ranking (top-5 with rerank_score)

        Example usage:
            debug = retriever.retrieve_debug("what is RLHF?", channel_id)
            for r in debug["fused_results"]:
                print(f"  {r['source']:6s} rrf={r['rrf_score']:.4f} | {r['text'][:60]}")
        """
        query = query.strip()
        if not query:
            return {"error": "empty query"}

        query_vec = self.embedder.embed_query(query)

        dense_results  = self.vs.search(query_vec, channel_id, top_k=self.dense_top_k)
        sparse_results = self.bm25.search(query, channel_id, top_k=self.sparse_top_k)

        fused = reciprocal_rank_fusion(dense_results, sparse_results, top_k=20)
        final = rerank(query, fused, top_k=self.rerank_top_k)

        return {
            "query":           query,
            "channel_id":      channel_id,
            "dense_results":   dense_results,
            "sparse_results":  sparse_results,
            "fused_results":   fused,
            "final_results":   final,
        }