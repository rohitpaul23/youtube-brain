"""
Test Step 4: Chunker & Embedder

Tests semantic chunking with timestamp preservation and text embedding.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from backend.ingest.fetcher import TranscriptFetcher
from backend.ingest.cleaner import TranscriptCleaner
from backend.ingest.chunker import SemanticChunker
from backend.indexing.embedder import EmbeddingModel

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


def test_1_chunker_basic():
    """Test basic chunking functionality."""
    print_header("TEST 1: Basic chunking")

    chunker = SemanticChunker(target_tokens=100, overlap_tokens=10)

    # Simple test segments
    segments = [
        {"text": "This is the first part of the transcript.", "start": 0.0, "duration": 5.0},
        {"text": "This is the second part of the transcript.", "start": 5.0, "duration": 5.0},
        {"text": "This is the third part of the transcript.", "start": 10.0, "duration": 5.0},
    ]

    chunks = chunker.chunk(
        segments=segments,
        video_id="test_video_123",
        video_title="Test Video",
        channel_id="test_channel",
        published_at="2024-01-01",
    )

    print(f"\nCreated {len(chunks)} chunks")
    assert len(chunks) > 0, "Should create at least one chunk"

    # Check chunk structure
    for i, chunk in enumerate(chunks, 1):
        print(f"\nChunk {i}:")
        print(f"  Text: {chunk['text'][:50]}...")
        print(f"  Start: {chunk['start']:.1f}s, End: {chunk['end']:.1f}s")
        print(f"  URL: {chunk['youtube_url']}")

        # Validate structure
        assert "text" in chunk
        assert "start" in chunk
        assert "end" in chunk
        assert "video_id" in chunk
        assert "video_title" in chunk
        assert "youtube_url" in chunk
        assert "channel_id" in chunk
        assert "published_at" in chunk

        # Validate timestamps
        assert chunk["start"] >= 0
        assert chunk["end"] >= chunk["start"]
        assert chunk["video_id"] == "test_video_123"

    print(f"\n✓ All {len(chunks)} chunks have correct structure")


def test_2_timestamp_preservation():
    """Test that timestamps are correctly mapped."""
    print_header("TEST 2: Timestamp preservation")

    chunker = SemanticChunker(target_tokens=50, overlap_tokens=5)

    segments = [
        {"text": "Start with the introduction", "start": 0.0, "duration": 3.0},
        {"text": "Middle section content here", "start": 3.0, "duration": 3.0},
        {"text": "End section with conclusion", "start": 6.0, "duration": 3.0},
    ]

    chunks = chunker.chunk(
        segments=segments,
        video_id="test_video_456",
        video_title="Timestamp Test",
        channel_id="test_channel",
        published_at="2024-01-01",
    )

    print(f"\nCreated {len(chunks)} chunks with timestamps:")
    for i, chunk in enumerate(chunks, 1):
        print(f"  Chunk {i}: {chunk['start']:.1f}s - {chunk['end']:.1f}s")
        assert chunk["start"] >= 0
        assert chunk["end"] >= chunk["start"]
        assert chunk["end"] <= 9.0  # Total video duration

    print(f"\n✓ Timestamps correctly preserved across {len(chunks)} chunks")


def test_3_real_transcript_chunking():
    """Test chunking with real YouTube transcript."""
    print_header("TEST 3: Real transcript chunking")

    # Fetch and clean real transcript
    fetcher = TranscriptFetcher()
    segments = fetcher.fetch_transcript("AuA2EAgAegE")

    if segments is None:
        print("⊘ Skipped (no transcript available)")
        return

    print(f"Fetched {len(segments)} raw segments")

    cleaner = TranscriptCleaner()
    cleaned = cleaner.clean(segments)
    print(f"Cleaned to {len(cleaned)} segments")

    # Chunk the cleaned transcript
    chunker = SemanticChunker(target_tokens=300, overlap_tokens=50)
    chunks = chunker.chunk(
        segments=cleaned,
        video_id="AuA2EAgAegE",
        video_title="Let's calculate e in a beautiful way",
        channel_id="UCYO_jab_esuFRV4b0ie8YVE",
        published_at="2024-05-01",
    )

    print(f"Chunked into {len(chunks)} chunks")

    # Show sample chunks
    print("\nSample chunks:")
    for i in range(min(3, len(chunks))):
        chunk = chunks[i]
        print(f"\n  Chunk {i+1}:")
        print(f"    Text: {chunk['text'][:60]}...")
        print(f"    Timestamp: {chunk['start']:.1f}s - {chunk['end']:.1f}s")
        print(f"    URL: {chunk['youtube_url']}")

    # Validate
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk["text"].strip(), "Chunk text should not be empty"
        assert chunk["start"] >= 0
        assert chunk["end"] >= chunk["start"]

    print(f"\n✓ Successfully chunked real transcript into {len(chunks)} chunks")


def test_4_embedding_model_init():
    """Test embedding model initialization."""
    print_header("TEST 4: Embedding model initialization")

    print("\nInitializing embedding model...")
    embedder = EmbeddingModel()

    model_info = embedder.get_model_info()
    print(f"Model info:")
    print(f"  Name: {model_info['model_name']}")
    print(f"  Embedding dimension: {model_info['embedding_dim']}")

    assert model_info["embedding_dim"] == 384, "all-MiniLM-L6-v2 should have 384 dimensions"
    print(f"\n✓ Model initialized with embedding_dim={model_info['embedding_dim']}")


def test_5_embed_single_text():
    """Test embedding a single text."""
    print_header("TEST 5: Embed single text")

    embedder = EmbeddingModel()

    text = "What is machine learning and how does it work?"
    print(f"Embedding: '{text}'")

    embedding = embedder.embed_single(text)

    print(f"\nEmbedding shape: {embedding.shape}")
    print(f"Embedding dtype: {embedding.dtype}")
    print(f"First 10 values: {embedding[:10]}")

    assert embedding.shape == (384,), "Should be 384-dimensional"
    assert embedding.dtype == "float32", "Should be float32"

    # Check that embedding is not all zeros
    assert not (embedding == 0).all(), "Embedding should not be all zeros"

    print(f"\n✓ Successfully embedded single text")


def test_6_embed_multiple_texts():
    """Test embedding multiple texts."""
    print_header("TEST 6: Embed multiple texts")

    embedder = EmbeddingModel()

    texts = [
        "The cat sat on the mat",
        "The dog ran through the park",
        "Machine learning is powerful",
        "The cat sat on the mat",  # Duplicate
    ]

    print(f"Embedding {len(texts)} texts...")
    embeddings = embedder.embed_texts(texts)

    print(f"\nEmbeddings shape: {embeddings.shape}")
    print(f"Embeddings dtype: {embeddings.dtype}")

    assert embeddings.shape == (len(texts), 384)
    assert embeddings.dtype == "float32"

    # Check semantic similarity: duplicate texts should have high similarity
    similarity_first_last = (embeddings[0] * embeddings[3]).sum()  # cosine similarity of normalized vectors
    print(f"Cosine similarity of duplicate texts: {similarity_first_last:.4f}")
    assert similarity_first_last > 0.95, "Identical texts should have high similarity"

    # Different texts should have lower similarity
    similarity_different = (embeddings[0] * embeddings[2]).sum()
    print(f"Cosine similarity of different texts: {similarity_different:.4f}")
    assert similarity_different < 0.9, "Different texts should have lower similarity"

    print(f"\n✓ Successfully embedded {len(texts)} texts")


def test_7_embed_chunks():
    """Test embedding chunks with metadata."""
    print_header("TEST 7: Embed chunks with metadata")

    # Create some test chunks
    chunks = [
        {
            "text": "This is the first chunk about machine learning",
            "video_id": "vid1",
            "start": 0.0,
            "end": 10.0,
        },
        {
            "text": "This is the second chunk about deep learning",
            "video_id": "vid1",
            "start": 10.0,
            "end": 20.0,
        },
        {
            "text": "This is the third chunk about neural networks",
            "video_id": "vid2",
            "start": 0.0,
            "end": 15.0,
        },
    ]

    embedder = EmbeddingModel()
    print(f"Embedding {len(chunks)} chunks...")

    embedded_chunks = embedder.embed_chunks(chunks)

    print(f"\nEmbedded {len(embedded_chunks)} chunks")

    for i, chunk in enumerate(embedded_chunks, 1):
        assert "embedding" in chunk, "Chunk should have embedding"
        assert chunk["embedding"].shape == (384,), "Embedding should be 384-dimensional"
        assert "video_id" in chunk, "Metadata should be preserved"
        assert chunk["text"] == chunks[i - 1]["text"], "Text should be preserved"

        print(f"\n  Chunk {i}:")
        print(f"    Text: {chunk['text'][:40]}...")
        print(f"    Embedding shape: {chunk['embedding'].shape}")
        print(f"    Metadata: video_id={chunk['video_id']}, start={chunk['start']}")

    print(f"\n✓ Successfully embedded {len(embedded_chunks)} chunks with metadata")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("YouTube Brain — Step 4 Test (Chunker & Embedder)")
    print("=" * 60)

    test_1_chunker_basic()
    test_2_timestamp_preservation()
    test_3_real_transcript_chunking()
    test_4_embedding_model_init()
    test_5_embed_single_text()
    test_6_embed_multiple_texts()
    test_7_embed_chunks()

    print("\n" + "=" * 60)
    print("✅ ALL 7 TESTS PASSED — Step 4 (Chunker & Embedder) is working!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run: python test/test_step5.py   (indexing)")
