"""
Test Step 5: BM25 Sparse Index

Tests the BM25 store building, persisting, and searching.
"""

import sys
import os
from pathlib import Path
import uuid
import shutil

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from backend.indexing.bm25_store import BM25Store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def print_header(title: str):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def test_1_bm25_build_and_search():
    """Test building and searching the BM25 index."""
    print_header("TEST 1: BM25 Build and Search")
    
    # Use a temporary directory for testing
    test_dir = "./test_bm25_indexes"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
        
    store = BM25Store(index_dir=test_dir)
    
    channel_id = "test_channel_1"
    
    # Mock chunks
    chunks = [
        {
            "text": "Welcome to the video about machine learning and artificial intelligence.",
            "start": 0.0,
            "end": 5.0,
            "video_id": "vid1",
            "video_title": "AI Intro",
            "youtube_url": "http://youtu.be/vid1",
            "published_at": "2024-01-01"
        },
        {
            "text": "Today we will discuss the new GPT-4o model and its capabilities.",
            "start": 5.0,
            "end": 10.0,
            "video_id": "vid1",
            "video_title": "AI Intro",
            "youtube_url": "http://youtu.be/vid1",
            "published_at": "2024-01-01"
        },
        {
            "text": "Deep learning is a subset of machine learning using neural networks.",
            "start": 10.0,
            "end": 15.0,
            "video_id": "vid1",
            "video_title": "AI Intro",
            "youtube_url": "http://youtu.be/vid1",
            "published_at": "2024-01-01"
        }
    ]
    
    # Generate mock point IDs
    point_ids = [str(uuid.uuid4()) for _ in chunks]
    
    # 1. Build index
    print("\nBuilding BM25 index...")
    index = store.build(channel_id=channel_id, chunks=chunks, point_ids=point_ids)
    
    assert index is not None
    assert index.chunk_count == 3
    assert store.index_exists(channel_id)
    print("✓ Index built and persisted.")
    
    # 2. Search index
    print("\nSearching for 'GPT-4o'...")
    results = store.search(query="GPT-4o capabilities", channel_id=channel_id, top_k=2)
    
    print(f"Found {len(results)} results:")
    for r in results:
        print(f"  Rank {r['rank']} (Score: {r['score']:.4f}): {r['text'][:50]}...")
        print(f"  Point ID: {r['id']}")
    
    assert len(results) > 0, "Should find at least one result"
    assert "GPT-4o" in results[0]["text"], "Top result should contain exact keyword match"
    assert results[0]["id"] == point_ids[1], "Top result ID should match the chunk with GPT-4o"
    print("✓ Search returned expected results.")
    
    # Cleanup
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)


def test_2_bm25_empty_and_persistence():
    """Test BM25 empty channel handling and persistence loading."""
    print_header("TEST 2: BM25 Persistence & Edge Cases")
    
    test_dir = "./test_bm25_indexes"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
        
    store1 = BM25Store(index_dir=test_dir)
    channel_id = "test_channel_2"
    
    chunks = [
        {"text": "Hello world"},
        {"text": "Random text one"},
        {"text": "Random text two"}
    ]
    point_ids = ["pt1", "pt2", "pt3"]
    
    store1.build(channel_id, chunks, point_ids)
    
    # Create new instance to test loading from disk
    store2 = BM25Store(index_dir=test_dir)
    
    print("\nSearching on a fresh instance to trigger load from disk...")
    results = store2.search("world", channel_id)
    assert len(results) == 1
    print("✓ Successfully loaded index from disk and searched.")
    
    # Test non-existent channel
    print("\nSearching a non-existent channel...")
    results_empty = store2.search("world", "fake_channel")
    assert len(results_empty) == 0
    print("✓ Empty/non-existent channel correctly returned 0 results.")
    
    # Test index info and deletion
    info = store2.get_index_info(channel_id)
    assert info is not None
    assert info["chunk_count"] == 3
    
    deleted = store2.delete_index(channel_id)
    assert deleted
    assert not store2.index_exists(channel_id)
    print("✓ Successfully fetched info and deleted index.")
    
    # Cleanup
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("YouTube Brain — Step 5 Test (Indexing - BM25 Sparse Store)")
    print("=" * 60)
    
    test_1_bm25_build_and_search()
    test_2_bm25_empty_and_persistence()
    
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED — Step 5 (BM25 Indexing) is working!")
    print("=" * 60)
