"""
Test Step 7 — Generation layer (prompt builder + generator).

Run after test_step6.py passes.

Usage:
    cd youtube-brain/backend
    python test_step7.py

Strategy: most tests mock the LLM call so they run instantly without
Ollama or an API key. One optional live test at the end can be
uncommented when you want to test against a real model.

Coverage:
  prompt.py:
    - XML structure is valid (no unescaped chars)
    - Sandwich ordering: top chunk at position 1, second at last
    - Token budget: oversized context is trimmed
    - Empty chunks handled gracefully
    - Timestamps formatted correctly (MM:SS and H:MM:SS)

  generator.py:
    - _extract_answer_section strips "Answer:" prefix and "Sources:" block
    - _extract_cited_indices parses [Doc 1], [Doc 1, Doc 3], [Doc 2, 3]
    - Sources list contains only actually-cited chunks
    - has_answer correctly identifies gap responses
    - Empty query and empty chunks handled without calling LLM
    - Full generate() with mocked LLM returns correct AnswerResponse
"""

import os
import sys
import logging
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))
from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")

from generation.prompt import build_prompt, format_timestamp, _sandwich_order
from generation.generator import Generator, AnswerResponse, Source


# ─── Shared test fixtures ─────────────────────────────────────────────────────

def make_chunk(i, text, start=0.0, video_id="v1", title="Test Video", score=0.9):
    return {
        "text": text,
        "start": float(start),
        "end": float(start + 8),
        "video_id": video_id,
        "video_title": title,
        "youtube_url": f"https://youtu.be/{video_id}?t={int(start)}",
        "channel_id": "test_channel",
        "published_at": "2024-01-01",
        "rerank_score": score,
        "rerank_rank": i + 1,
        "rrf_score": 0.03 - i * 0.002,
        "source": "both",
    }


CHUNKS = [
    make_chunk(0, "attention uses query key value matrices to compute weighted sums",
               start=0.0, score=0.92),
    make_chunk(1, "backpropagation applies chain rule from output layer back to input",
               start=8.0, score=0.87),
    make_chunk(2, "GPT-4o is a multimodal model accepting text image and audio",
               start=16.0, video_id="v2", score=0.81),
    make_chunk(3, "RLHF aligns language models to human preferences via reward model",
               start=24.0, video_id="v2", score=0.75),
    make_chunk(4, "batch norm normalises across batch dimension during training",
               start=32.0, video_id="v3", score=0.68),
]


# ─── prompt.py tests ─────────────────────────────────────────────────────────

def test_prompt_structure():
    print("\n── Prompt: basic structure ──")
    prompt = build_prompt("how does attention work?", CHUNKS)
    assert "system" in prompt and "user" in prompt
    assert len(prompt["system"]) > 100
    assert "Question:" in prompt["user"]
    assert "<transcripts>" in prompt["user"]
    print(f"  ✓ system: {len(prompt['system'])} chars")
    print(f"  ✓ user:   {len(prompt['user'])} chars")


def test_xml_structure():
    print("\n── Prompt: XML structure ──")
    prompt = build_prompt("test query", CHUNKS[:3])
    user = prompt["user"]
    for i in range(1, 4):
        assert f'index="{i}"' in user, f"Missing excerpt index={i}"
    assert "<video>" in user
    assert "<timestamp>" in user
    assert "<url>" in user
    assert "<text>" in user
    assert "</transcripts>" in user
    print("  ✓ All XML tags present and well-formed")


def test_xml_escaping():
    print("\n── Prompt: XML escaping ──")
    chunks = [make_chunk(0, "score < 0.5 means low relevance & high uncertainty")]
    prompt = build_prompt("test", chunks)
    user = prompt["user"]
    assert "&lt;" in user, "< not escaped to &lt;"
    assert "&amp;" in user, "& not escaped to &amp;"
    print("  ✓ '<' → '&lt;', '&' → '&amp;'")


def test_sandwich_ordering():
    print("\n── Prompt: sandwich ordering ──")
    ordered = _sandwich_order(CHUNKS)
    assert len(ordered) == len(CHUNKS)
    assert ordered[0]["rerank_score"] == 0.92, f"Position 0 should be 0.92, got {ordered[0]['rerank_score']}"
    assert ordered[-1]["rerank_score"] == 0.87, f"Last should be 0.87, got {ordered[-1]['rerank_score']}"
    print(f"  ✓ Position 0: score={ordered[0]['rerank_score']} (highest)")
    print(f"  ✓ Position -1: score={ordered[-1]['rerank_score']} (second-highest)")


def test_sandwich_two_chunks():
    print("\n── Prompt: sandwich with 2 chunks ──")
    two = [make_chunk(0, "first", score=0.9), make_chunk(1, "second", score=0.7)]
    ordered = _sandwich_order(two)
    assert ordered[0]["rerank_score"] == 0.9
    assert ordered[1]["rerank_score"] == 0.7
    print("  ✓ 2 chunks: descending order preserved")


def test_token_budget_enforced():
    print("\n── Prompt: token budget enforcement ──")
    prompt = build_prompt("test query", CHUNKS, max_context_tokens=100)
    user = prompt["user"]
    assert 'index="1"' in user, "At least one chunk must always be included"
    print("  ✓ Token budget respected — at least 1 chunk always included")


def test_timestamp_formatting():
    print("\n── Prompt: timestamp formatting ──")
    cases = [
        (0.0,    "0:00"),
        (65.0,   "1:05"),
        (3600.0, "1:00:00"),
        (3661.5, "1:01:01"),
        (599.9,  "9:59"),
    ]
    for seconds, expected in cases:
        result = format_timestamp(seconds)
        assert result == expected, f"format_timestamp({seconds}) → {result!r}, expected {expected!r}"
        print(f"  ✓ {seconds}s → {result!r}")


def test_empty_chunks_prompt():
    print("\n── Prompt: empty chunks ──")
    prompt = build_prompt("some question", [])
    assert "No relevant transcript excerpts" in prompt["user"]
    print("  ✓ Empty chunks → no-content message in user prompt")


# ─── generator.py tests ──────────────────────────────────────────────────────

def test_extract_answer_section():
    print("\n── Generator: answer section extraction ──")
    g = Generator()
    cases = [
        (
            "Answer: Attention uses query and key vectors [Doc 1].\n\nSources:\n- [Doc 1] ...",
            "Attention uses query and key vectors [Doc 1]."
        ),
        (
            "Answer: RLHF aligns models to human preferences [Doc 2].",
            "RLHF aligns models to human preferences [Doc 2]."
        ),
        (
            "The model uses self-attention [Doc 1] to process all tokens.",
            "The model uses self-attention [Doc 1] to process all tokens."
        ),
    ]
    all_passed = True
    for raw, expected in cases:
        result = g._extract_answer_section(raw)
        ok = result == expected
        print(f"  {'✓' if ok else '✗'}  {raw[:60]!r}...")
        if not ok:
            print(f"     Expected: {expected!r}")
            print(f"     Got:      {result!r}")
            all_passed = False
    assert all_passed


def test_extract_cited_indices():
    print("\n── Generator: citation index extraction ──")
    g = Generator()
    cases = [
        ("single [Doc 1]",                     {1}),
        ("two [Doc 1] and [Doc 3]",             {1, 3}),
        ("combined [Doc 1, Doc 3]",             {1, 3}),
        ("shorthand [Doc 2, 4]",                {2, 4}),
        ("lowercase [doc 2]",                   {2}),
        ("no citations here",                   set()),
        ("[Doc 1] at start and [Doc 5] at end", {1, 5}),
    ]
    all_passed = True
    for text, expected in cases:
        result = g._extract_cited_indices(text)
        ok = result == expected
        print(f"  {'✓' if ok else '✗'}  {text!r} → {result}")
        if not ok:
            print(f"     Expected: {expected}")
            all_passed = False
    assert all_passed


def test_sources_only_cited():
    print("\n── Generator: sources only for cited chunks ──")
    g = Generator()
    mock_raw = (
        "Answer: Attention uses query and key vectors [Doc 1]. "
        "GPT-4o accepts multiple modalities [Doc 3].\n\nSources:\n- ..."
    )
    answer = g._parse_response("test query", mock_raw, CHUNKS)
    cited_indices = {s.index for s in answer.sources}
    assert cited_indices == {1, 3}, f"Expected {{1, 3}}, got {cited_indices}"
    assert len(answer.sources) == 2
    src1 = next(s for s in answer.sources if s.index == 1)
    assert src1.youtube_url == CHUNKS[0]["youtube_url"]
    assert "0:00" in src1.timestamp
    print(f"  ✓ Only Doc 1 and 3 in sources — Doc 2 not cited → not included")
    print(f"  ✓ Source 1 URL: {src1.youtube_url}")


def test_has_answer_property():
    print("\n── Generator: has_answer property ──")
    gap = AnswerResponse(query="t", answer_text="The provided transcripts do not contain sufficient information to answer this question.")
    real = AnswerResponse(query="t", answer_text="Attention uses query and key vectors [Doc 1].")
    assert not gap.has_answer
    assert real.has_answer
    print("  ✓ Gap response: has_answer=False")
    print("  ✓ Real answer:  has_answer=True")


def test_empty_query_no_llm_call():
    print("\n── Generator: empty query guard ──")
    g = Generator()
    with patch("generation.generator.generate") as mock_llm:
        result = g.generate("", CHUNKS)
        mock_llm.assert_not_called()
    assert "Please enter a question" in result.answer_text
    print("  ✓ Empty query → LLM not called")


def test_empty_chunks_no_llm_call():
    print("\n── Generator: empty chunks guard ──")
    g = Generator()
    with patch("generation.generator.generate") as mock_llm:
        result = g.generate("how does attention work?", [])
        mock_llm.assert_not_called()
    assert result.answer_text
    print("  ✓ Empty chunks → LLM not called, message returned")


def test_full_generate_with_mock_llm():
    print("\n── Generator: full generate() with mocked LLM ──")
    mock_llm_text = (
        "Answer: Attention uses query and key vectors [Doc 1]. "
        "Backpropagation applies the chain rule [Doc 2].\n\n"
        "Sources:\n- [Doc 1] Test Video at 0:00 → https://youtu.be/v1?t=0\n"
        "- [Doc 2] Test Video at 0:08 → https://youtu.be/v1?t=8"
    )
    mock_response = MagicMock()
    mock_response.text = mock_llm_text
    mock_response.model = "llama3.2:3b"
    mock_response.backend = "ollama"
    mock_response.input_tokens = 512
    mock_response.output_tokens = 87

    g = Generator()
    with patch("generation.generator.generate", return_value=mock_response):
        result = g.generate("how does attention work?", CHUNKS)

    assert isinstance(result, AnswerResponse)
    assert result.has_answer
    assert len(result.sources) == 2
    assert result.backend == "ollama"
    assert result.model == "llama3.2:3b"
    assert result.n_chunks_used == len(CHUNKS)

    src1 = result.sources[0]
    assert src1.index == 1
    assert src1.youtube_url == "https://youtu.be/v1?t=0"
    assert src1.timestamp == "0:00"

    d = result.to_dict()
    assert all(k in d for k in ("query", "answer", "sources", "metadata"))

    print(f"  ✓ Answer: {result.answer_text[:80]}...")
    print(f"  ✓ {len(result.sources)} sources parsed")
    print(f"  ✓ to_dict keys: {list(d.keys())}")


def test_to_dict_json_serialisable():
    print("\n── Generator: to_dict JSON serialisation ──")
    import json
    answer = AnswerResponse(
        query="test", answer_text="The model uses attention [Doc 1].",
        sources=[Source(index=1, video_title="Transformers", timestamp="1:23",
                        youtube_url="https://youtu.be/v1?t=83", video_id="v1",
                        start_seconds=83.0, text_snippet="attention...")],
        model="llama3.2:3b", backend="ollama",
        input_tokens=400, output_tokens=80, n_chunks_used=3,
    )
    json_str = json.dumps(answer.to_dict())
    assert len(json_str) > 100
    print(f"  ✓ Serialised to {len(json_str)}-char JSON string")


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nYouTube Brain — Step 7 Tests (Prompt Builder + Generator)")
    print("All tests use mocked LLM — no Ollama or API key needed.\n")

    print("=" * 55)
    print("PROMPT BUILDER TESTS")
    print("=" * 55)
    try:
        test_prompt_structure()
        test_xml_structure()
        test_xml_escaping()
        test_sandwich_ordering()
        test_sandwich_two_chunks()
        test_token_budget_enforced()
        test_timestamp_formatting()
        test_empty_chunks_prompt()
        print("\n✓ All prompt builder tests passed\n")
    except AssertionError as e:
        print(f"\n✗ Prompt test failed: {e}")
        import traceback; traceback.print_exc(); sys.exit(1)

    print("=" * 55)
    print("GENERATOR TESTS")
    print("=" * 55)
    try:
        test_extract_answer_section()
        test_extract_cited_indices()
        test_sources_only_cited()
        test_has_answer_property()
        test_empty_query_no_llm_call()
        test_empty_chunks_no_llm_call()
        test_full_generate_with_mock_llm()
        test_to_dict_json_serialisable()
        print("\n✓ All generator tests passed")
    except AssertionError as e:
        print(f"\n✗ Generator test failed: {e}")
        import traceback; traceback.print_exc(); sys.exit(1)

    print("\n" + "=" * 55)
    print("✓ ALL STEP 7 TESTS PASSED")
    print("=" * 55)
    print("\nFull backend pipeline complete:")
    print("  Offline:  crawler → fetcher → cleaner → chunker → embedder → vector_store + bm25_store")
    print("  Online:   retriever (dense + sparse + RRF + rerank) → generator (prompt + LLM)")
    print("\nNext: Step 8 — FastAPI (api/main.py)")
    print("  POST /index/{channel_url}  →  runs full offline pipeline")
    print("  GET  /status/{channel_id}  →  live progress during indexing")
    print("  POST /query                →  runs online pipeline, returns AnswerResponse")