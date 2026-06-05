"""
Qdrant vector store interface.

Handles:
- Upsert vectors with metadata
- Vector search with filtering
- Metadata filtering by channel_id, video_id, published_at
- Local file mode (dev) and cloud mode (prod)
"""

import os
import uuid
import logging
from typing import List, Dict, Optional
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

logger = logging.getLogger(__name__)

class VectorStore:
    """Interface to Qdrant vector store."""
    
    def __init__(self):
        """
        Initialize vector store.
        Uses environment variables to determine mode:
        QDRANT_MODE="local" with QDRANT_LOCAL_PATH for local storage.
        """
        mode = os.getenv("QDRANT_MODE", "memory")
        if mode == "local":
            path = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_data")
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(":memory:")
            
        self.collection_name = "youtube_chunks"
        
        # Ensure collection exists
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )
    
    def upsert_chunks(self, chunks: List[Dict]) -> List[str]:
        """
        Upsert chunks with embeddings into Qdrant.
        
        Args:
            chunks: List of dicts with 'embedding' and metadata keys.
        
        Returns:
            List of point IDs.
        """
        if not chunks:
            return []
            
        points = []
        point_ids = []
        for c in chunks:
            # Generate deterministic UUID based on video_id and start time
            # This matches the logic expected in the tests
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.get('video_id', '')}_{c.get('start', 0.0)}"))
            point_ids.append(pid)
            
            # Extract embedding and remove from payload
            vector = c.get("embedding")
            if vector is None:
                continue
            if isinstance(vector, np.ndarray):
                vector = vector.tolist()
                
            payload = {k: v for k, v in c.items() if k != "embedding"}
            
            points.append(
                PointStruct(
                    id=pid,
                    vector=vector,
                    payload=payload
                )
            )
            
        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
        return point_ids
    
    def search(
        self,
        query_vector: np.ndarray,
        channel_id: str,
        top_k: int = 20
    ) -> List[Dict]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query embedding
            channel_id: Filter by channel
            top_k: Number of results
        
        Returns:
            List of results with id, score, and payload.
        """
        if isinstance(query_vector, np.ndarray):
            query_vector = query_vector.tolist()
            
        # Filter by channel_id
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="channel_id",
                    match=MatchValue(value=channel_id)
                )
            ]
        )
        
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k
        ).points
        
        out = []
        for r in results:
            item = {"id": r.id, "score": r.score}
            item.update(r.payload)
            out.append(item)
            
        return out

    def channel_is_indexed(self, channel_id: str) -> bool:
        """Check if any chunks exist for this channel."""
        count, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="channel_id",
                        match=MatchValue(value=channel_id)
                    )
                ]
            ),
            limit=1
        )
        return len(count) > 0
