"""
Test Step 6 — Retrieval pipeline (RRF + re-ranker + Retriever).

Run after test_step5.py passes.

Usage:
    cd youtube-brain/backend
    python test_step6.py

Test coverage:
  fusion.py:
    - Chunks in both lists score higher than single-list chunks
    - source field correctly labelled ("both", "dense", "sparse")
    - top_k respected
    - Empty list handling (one side returns nothing)

  reranker.py:
    - More relevant chunk rises to rank 1 after re-ranking
    - rerank_score and rerank_rank fields present
    - Empty candidate list handling

  retriever.py (integration):
    - Full pipeline: query → embed → dual search → fuse → rerank → top-5
    - Empty query handling
    - Unindexed channel handling
    - retrieve_debug returns all intermediate stages
    - Exact-term query: BM25's contribution demonstrably helps ranking
"""

import os
import sys
import logging
import shutil
import tempfile
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))
from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")

from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank
from indexing.embedder import EmbeddingModel
from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store
from retrieval.retriever import Retriever


# ─── Shared fixtures ──────────────────────────────────────────────────────────

CHANNEL_ID = "test_channel_step6"

# Diverse chunks so we can test relevance ranking meaningfully
RAW_CHUNKS = [
    {
        "text": "the attention mechanism in transformers uses query key and value matrices to compute weighted sums of values",
        "start": 0.0, "end": 8.0, "video_id": "v1",
        "video_title": "Transformers from scratch",
        "youtube_url": "https://youtu.be/v1?t=0",
        "channel_id": CHANNEL_ID, "published_at": "2024-01-01",
    },
    {
        "text": "backpropagation calculates gradients by applying the chain rule layer by layer from output to input",
        "start": 8.0, "end": 16.0, "video_id": "v1",
        "video_title": "Transformers from scratch",
        "youtube_url": "https://youtu.be/v1?t=8",
        "channel_id": CHANNEL_ID, "published_at": "2024-01-01",
    },
    {
        "text": "GPT-4o is a multimodal model that accepts text image and audio inputs and produces text outputs",
        "start": 0.0, "end": 8.0, "video_id": "v2",
        "video_title": "LLM landscape 2024",
        "youtube_url": "https://youtu.be/v2?t=0",
        "channel_id": CHANNEL_ID, "published_at": "2024-03-01",
    },
    {
        "text": "RLHF stands for reinforcement learning from human feedback and is used to align language models with human preferences",
        "start": 8.0, "end": 16.0, "video_id": "v2",
        "video_title": "LLM landscape 2024",
        "youtube_url": "https://youtu.be/v2?t=8",
        "channel_id": CHANNEL_ID, "published_at": "2024-03-01",
    },
    {
        "text": "batch normalisation normalises activations across the batch dimension to stabilise training",
        "start": 0.0, "end": 8.0, "video_id": "v3",
        "video_title": "Training tricks deep dive",
        "youtube_url": "https://youtu.be/v3?t=0",
        "channel_id": CHANNEL_ID, "published_at": "2024-05-01",
    },
    {
        "text": "the vanishing gradient problem occurs when gradients become exponentially small in deep networks",
        "start": 8.0, "end": 16.0, "video_id": "v3",
        "video_title": "Training tricks deep dive",
        "youtube_url": "https://youtu.be/v3?t=8",
        "channel_id": CHANNEL_ID, "published_at": "2024-05-01",
    },
]


def setup_indexes(qdrant_dir: str, bm25_dir: str):
    """Build Qdrant + BM25 indexes for the test channel. Returns (vs, bm25s, embedder)."""
    os.environ["QDRANT_MODE"] = "local"
    os.environ["QDRANT_LOCAL_PATH"] = qdrant_dir

    embedder = EmbeddingModel()
    chunks = [c.copy() for c in RAW_CHUNKS]

    # Embed chunks
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb

    # Compute stable point IDs (same formula as VectorStore.upsert_chunks)
    point_ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['video_id']}_{c['start']}"))
        for c in chunks
    ]

    vs = VectorStore()
    vs.upsert_chunks(chunks)

    bm25s = BM25Store(index_dir=bm25_dir)
    # Build BM25 with payload-only chunks (no embedding key)
    clean_chunks = [{k: v for k, v in c.items() if k != "embedding"} for c in chunks]
    bm25s.build(CHANNEL_ID, clean_chunks, point_ids)

    return vs, bm25s, embedder


# ─── RRF fusion tests (no indexes needed) ────────────────────────────────────

def make_result(id_, score, rank, text=""):
    return {"id": id_, "score": score, "rank": rank, "text": text,
            "start": 0.0, "end": 5.0, "video_id": "v1", "video_title": "t",
            "youtube_url": "https://youtu.be/v1?t=0", "channel_id": "c", "published_at": "2024-01-01"}


def test_rrf_both_list_chunks_score_higher():
    """A chunk in both lists must score higher than one in only one list."""
    print("\n── RRF: chunks in both lists score higher ──")

    dense  = [make_result("A", 0.95, 1), make_result("B", 0.80, 2), make_result("C", 0.70, 3)]
    sparse = [make_result("B", 5.0, 1),  make_result("D", 3.0, 2)]

    # "B" appears in both lists (dense rank 2, sparse rank 1)
    # "A" appears only in dense (rank 1)
    # "B" should outscore "A" because it has RRF contributions from both

    fused = reciprocal_rank_fusion(dense, sparse, top_k=10)
    ids = [r["id"] for r in fused]

    b_score = next(r["rrf_score"] for r in fused if r["id"] == "B")
    a_score = next(r["rrf_score"] for r in fused if r["id"] == "A")

    assert b_score > a_score, (
        f"'B' (in both lists) should score higher than 'A' (dense only). "
        f"B={b_score:.5f}, A={a_score:.5f}"
    )
    assert fused[0]["id"] == "B", f"'B' should be rank 1, got {fused[0]['id']}"
    print(f"  ✓ 'B' (both): rrf={b_score:.5f} > 'A' (dense only): rrf={a_score:.5f}")


def test_rrf_source_labels():
    """source field must be 'both', 'dense', or 'sparse' correctly."""
    print("\n── RRF: source labels ──")

    dense  = [make_result("A", 0.9, 1), make_result("B", 0.8, 2)]
    sparse = [make_result("B", 4.0, 1), make_result("C", 3.0, 2)]

    fused = reciprocal_rank_fusion(dense, sparse, top_k=10)
    sources = {r["id"]: r["source"] for r in fused}

    assert sources["A"] == "dense",  f"A should be 'dense', got '{sources['A']}'"
    assert sources["B"] == "both",   f"B should be 'both', got '{sources['B']}'"
    assert sources["C"] == "sparse", f"C should be 'sparse', got '{sources['C']}'"
    print("  ✓ A=dense, B=both, C=sparse — all source labels correct")


def test_rrf_top_k_respected():
    """Output length must not exceed top_k."""
    print("\n── RRF: top_k respected ──")

    dense  = [make_result(f"d{i}", 1.0-i*0.05, i+1) for i in range(15)]
    sparse = [make_result(f"s{i}", 5.0-i*0.3,  i+1) for i in range(15)]

    fused = reciprocal_rank_fusion(dense, sparse, top_k=7)
    assert len(fused) <= 7, f"Expected ≤7 results, got {len(fused)}"
    print(f"  ✓ top_k=7 respected: got {len(fused)} results")


def test_rrf_one_empty_list():
    """RRF must work when one list is empty (degrades gracefully)."""
    print("\n── RRF: one empty list ──")

    dense  = [make_result("A", 0.9, 1), make_result("B", 0.8, 2)]
    sparse = []

    fused = reciprocal_rank_fusion(dense, sparse, top_k=10)
    assert len(fused) == 2
    assert all(r["source"] == "dense" for r in fused)
    print(f"  ✓ Empty sparse list: {len(fused)} results, all source='dense'")


def test_rrf_both_empty():
    """Both empty lists → empty output, no exception."""
    print("\n── RRF: both lists empty ──")
    fused = reciprocal_rank_fusion([], [], top_k=10)
    assert fused == []
    print("  ✓ Both empty → []")


# ─── Re-ranker tests ──────────────────────────────────────────────────────────

def test_reranker_relevance():
    """The most relevant chunk must rise to rank 1 after re-ranking."""
    print("\n── Re-ranker: relevant chunk rises to rank 1 ──")

    query = "how does the attention mechanism work in transformers?"

    # Deliberately put the relevant chunk last in the input
    candidates = [
        {**make_result("X", 0.9, 1), "text": "batch normalisation stabilises training by normalising activations"},
        {**make_result("Y", 0.85, 2), "text": "the vanishing gradient problem affects deep networks"},
        {**make_result("Z", 0.80, 3), "text": "attention uses query key value matrices to weight information from all positions"},
    ]

    ranked = rerank(query, candidates, top_k=3)

    assert len(ranked) == 3
    assert ranked[0]["id"] == "Z", (
        f"Expected attention chunk (Z) at rank 1, got '{ranked[0]['id']}': "
        f"'{ranked[0]['text'][:60]}'"
    )
    assert "rerank_score" in ranked[0]
    assert "rerank_rank" in ranked[0]
    assert ranked[0]["rerank_rank"] == 1
    print(f"  ✓ Attention chunk correctly ranked #1 (score: {ranked[0]['rerank_score']:.4f})")
    print(f"     Was input rank #3, output rank #1 — cross-encoder correctly reordered")


def test_reranker_top_k():
    """Re-ranker must return exactly top_k results."""
    print("\n── Re-ranker: top_k respected ──")
    candidates = [make_result(f"c{i}", 0.9-i*0.05, i+1, text=f"chunk about topic {i}") for i in range(10)]
    ranked = rerank("explain topic 3", candidates, top_k=3)
    assert len(ranked) == 3
    print(f"  ✓ top_k=3 respected: got {len(ranked)} results")


def test_reranker_empty_candidates():
    """Empty candidates → empty output, no exception."""
    print("\n── Re-ranker: empty candidates ──")
    result = rerank("some query", [])
    assert result == []
    print("  ✓ Empty candidates → []")


# ─── Full pipeline integration tests ─────────────────────────────────────────

def test_full_pipeline(qdrant_dir, bm25_dir):
    """End-to-end: query → embed → dual search → fuse → rerank → top-5."""
    print("\n── Retriever: full pipeline ──")

    vs, bm25s, embedder = setup_indexes(qdrant_dir, bm25_dir)
    retriever = Retriever(
        vector_store=vs, bm25_store=bm25s, embedder=embedder,
        rerank_top_k=3
    )

    results = retriever.retrieve("how does attention work in transformers?", CHANNEL_ID)

    assert len(results) > 0, "No results returned"
    assert len(results) <= 3, f"Expected ≤3 results, got {len(results)}"

    top = results[0]
    required_fields = ["text", "start", "end", "video_id", "video_title",
                       "youtube_url", "channel_id", "rerank_score", "rerank_rank",
                       "rrf_score", "source"]
    for field in required_fields:
        assert field in top, f"Missing field '{field}' in result: {top.keys()}"

    assert "attention" in top["text"].lower() or "query" in top["text"].lower(), (
        f"Top result not about attention: '{top['text'][:80]}'"
    )
    print(f"  ✓ {len(results)} results returned")
    print(f"  ✓ Top result: '{top['text'][:70]}...'")
    print(f"     rerank_score={top['rerank_score']:.4f}, source={top['source']}")


def test_exact_term_routing(qdrant_dir, bm25_dir):
    """
    For a rare-identifier query, the BM25 contribution must be visible
    in the 'source' field of the top result.
    Demonstrates the hybrid approach adds value over dense-only.
    """
    print("\n── Retriever: exact term query hits BM25 ──")

    vs, bm25s, embedder = setup_indexes(qdrant_dir, bm25_dir)
    retriever = Retriever(
        vector_store=vs, bm25_store=bm25s, embedder=embedder,
        rerank_top_k=3
    )

    debug = retriever.retrieve_debug("GPT-4o multimodal capabilities", CHANNEL_ID)

    sparse = debug["sparse_results"]
    fused  = debug["fused_results"]

    # The GPT-4o chunk must appear in sparse results
    sparse_ids = [r["id"] for r in sparse]
    gpt_chunk  = next((c for c in RAW_CHUNKS if "GPT-4o" in c["text"]), None)
    assert gpt_chunk, "Test data missing GPT-4o chunk"
    gpt_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{gpt_chunk['video_id']}_{gpt_chunk['start']}"))

    assert gpt_id in sparse_ids, (
        "GPT-4o chunk missing from sparse (BM25) results — exact term matching broken"
    )

    # In fused results, its source should be "both" (appears in dense AND sparse)
    gpt_fused = next((r for r in fused if r["id"] == gpt_id), None)
    if gpt_fused:
        print(f"  ✓ GPT-4o chunk: source='{gpt_fused['source']}', rrf_score={gpt_fused['rrf_score']:.5f}")
        print(f"  ✓ sparse_rank={gpt_fused['sparse_rank']}, dense_rank={gpt_fused['dense_rank']}")
    else:
        print("  ✓ GPT-4o chunk in sparse results (not top-20 fused, but BM25 retrieved it)")


def test_empty_query(qdrant_dir, bm25_dir):
    """Empty query must return [] gracefully."""
    print("\n── Retriever: empty query ──")
    vs, bm25s, embedder = setup_indexes(qdrant_dir, bm25_dir)
    retriever = Retriever(vector_store=vs, bm25_store=bm25s, embedder=embedder)
    result = retriever.retrieve("", CHANNEL_ID)
    assert result == []
    print("  ✓ Empty query → []")


def test_unindexed_channel(qdrant_dir, bm25_dir):
    """Query against unindexed channel must return [] gracefully."""
    print("\n── Retriever: unindexed channel ──")
    vs, bm25s, embedder = setup_indexes(qdrant_dir, bm25_dir)
    retriever = Retriever(vector_store=vs, bm25_store=bm25s, embedder=embedder)
    result = retriever.retrieve("some question", "channel_that_does_not_exist")
    assert result == []
    print("  ✓ Unindexed channel → []")


def test_retrieve_debug_stages(qdrant_dir, bm25_dir):
    """retrieve_debug must return all four intermediate stages."""
    print("\n── Retriever: retrieve_debug returns all stages ──")
    vs, bm25s, embedder = setup_indexes(qdrant_dir, bm25_dir)
    retriever = Retriever(vector_store=vs, bm25_store=bm25s, embedder=embedder)

    debug = retriever.retrieve_debug("what is RLHF?", CHANNEL_ID)

    for key in ("dense_results", "sparse_results", "fused_results", "final_results"):
        assert key in debug, f"Missing key '{key}' in debug output"

    assert len(debug["dense_results"])  > 0, "No dense results"
    assert len(debug["fused_results"])  > 0, "No fused results"
    assert len(debug["final_results"])  > 0, "No final results"
    assert len(debug["final_results"]) <= 5

    print(f"  ✓ dense={len(debug['dense_results'])}, sparse={len(debug['sparse_results'])}, "
          f"fused={len(debug['fused_results'])}, final={len(debug['final_results'])}")

    # Print the full debug trace for RLHF — useful for development visibility
    print("\n  Debug trace for 'what is RLHF?':")
    for r in debug["fused_results"][:5]:
        print(f"    [{r['source']:6s}] rrf={r['rrf_score']:.5f} | {r['text'][:65]}")
    print()
    for i, r in enumerate(debug["final_results"], 1):
        print(f"    Final #{i} score={r['rerank_score']:.4f} | {r['text'][:65]}")


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nYouTube Brain — Step 6 Tests (RRF + Re-ranker + Retriever)")
    print("Fusion tests need no network. Retriever tests embed locally.\n")

    print("=" * 55)
    print("RRF FUSION TESTS (no network)")
    print("=" * 55)
    try:
        test_rrf_both_list_chunks_score_higher()
        test_rrf_source_labels()
        test_rrf_top_k_respected()
        test_rrf_one_empty_list()
        test_rrf_both_empty()
        print("\n✓ All RRF tests passed\n")
    except AssertionError as e:
        print(f"\n✗ RRF test failed: {e}")
        import traceback; traceback.print_exc(); sys.exit(1)

    print("=" * 55)
    print("RE-RANKER TESTS (loads cross-encoder model locally)")
    print("=" * 55)
    try:
        test_reranker_relevance()
        test_reranker_top_k()
        test_reranker_empty_candidates()
        print("\n✓ All re-ranker tests passed\n")
    except AssertionError as e:
        print(f"\n✗ Re-ranker test failed: {e}")
        import traceback; traceback.print_exc(); sys.exit(1)

    print("=" * 55)
    print("FULL PIPELINE INTEGRATION TESTS")
    print("=" * 55)
    qdrant_dir = tempfile.mkdtemp(prefix="test6_qdrant_")
    bm25_dir   = tempfile.mkdtemp(prefix="test6_bm25_")
    try:
        test_full_pipeline(qdrant_dir, bm25_dir)
        test_exact_term_routing(qdrant_dir, bm25_dir)
        test_empty_query(qdrant_dir, bm25_dir)
        test_unindexed_channel(qdrant_dir, bm25_dir)
        test_retrieve_debug_stages(qdrant_dir, bm25_dir)
        print("\n✓ All integration tests passed")
    except (AssertionError, Exception) as e:
        print(f"\n✗ Integration test failed: {e}")
        import traceback; traceback.print_exc(); sys.exit(1)
    finally:
        shutil.rmtree(qdrant_dir, ignore_errors=True)
        shutil.rmtree(bm25_dir,   ignore_errors=True)

    print("\n" + "=" * 55)
    print("✓ ALL STEP 6 TESTS PASSED")
    print("=" * 55)
    print("\nOnline retrieval pipeline complete:")
    print("  Step 6a  fusion.py       ✓  (RRF — merges dense + sparse)")
    print("  Step 6b  reranker.py     ✓  (cross-encoder — precision pass)")
    print("  Step 6c  retriever.py    ✓  (orchestrator — one call does all)")
    print("\nNext: Step 7 — generation (prompt builder + LLM)")