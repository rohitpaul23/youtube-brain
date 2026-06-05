"""
Sparse retrieval via BM25 keyword search.

Handles exact term matching and rare identifiers.
"""

from typing import List, Dict


class SparseRetrieval:
    """BM25-based keyword retrieval."""
    
    def __init__(self, bm25_store):
        """
        Initialize sparse retrieval.
        
        Args:
            bm25_store: BM25Store instance
        """
        self.bm25_store = bm25_store
    
    def retrieve(self, query: str, top_k: int = 20) -> List[Dict]:
        """
        Retrieve top-k keyword-matching chunks.
        
        Args:
            query: Search query
            top_k: Number of results
        
        Returns:
            List of chunks with BM25 scores
        """
        # TODO: Implement in Week 2
        pass
