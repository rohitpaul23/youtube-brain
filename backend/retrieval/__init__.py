"""
Retrieval module for querying indexes and reranking.

Pipeline:
1. dense.py - Vector similarity search via Qdrant
2. sparse.py - Keyword search via BM25
3. fusion.py - RRF (Reciprocal Rank Fusion) to merge results
4. reranker.py - Cross-encoder reranking
"""
