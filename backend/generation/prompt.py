"""
Step 7a — Prompt builder
=========================
Constructs the complete RAG prompt from retrieved chunks.

Responsible for:
  1. Formatting each chunk as an XML excerpt with metadata
  2. Assembling the system prompt with grounding rules
  3. Ordering chunks correctly (sandwich ordering for lost-in-the-middle)
  4. Enforcing a token budget so the context never overflows

Why XML for chunk formatting (from Chapter 6):
  Claude handles XML structure natively. XML tags give unambiguous chunk
  boundaries even when chunk text contains newlines or special characters.
  The `index` attribute maps directly to [Doc N] inline citations in the
  answer, which the post-processor can turn into clickable YouTube links.

Why a system prompt with explicit grounding rules:
  Without rules, the LLM freely mixes retrieved content with parametric
  memory. The five rules below encode the grounding contract:
    1. Answer only from provided transcripts
    2. Cite every claim with [Doc N]
    3. Acknowledge gaps explicitly
    4. Reproduce numbers exactly (critical for financial/technical content)
    5. Temporal scope — don't extrapolate beyond what was said
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Approximate characters per token — used for budget enforcement
CHARS_PER_TOKEN = 4.0

# Conservative context budget: leaves room for the answer
# Most LLMs handle 128k tokens, but quality degrades with too much context.
# 6000 tokens of retrieved content (~24k chars) is focused enough for precision.
MAX_CONTEXT_TOKENS = 6000


SYSTEM_PROMPT = """You are an assistant that answers questions using YouTube video transcripts.

Rules (follow all of them, always):
1. Answer ONLY using information from the transcript excerpts provided. Do not use outside knowledge to fill gaps.
2. For every factual claim in your answer, cite the source using [Doc N] immediately after the claim. Example: "He explained that attention uses query and key vectors [Doc 1]."
3. If multiple excerpts support a claim, cite all of them: [Doc 1, Doc 3].
4. If the provided transcripts do not contain enough information to answer the question, say exactly: "The provided transcripts do not contain sufficient information to answer this question." Do not guess or infer beyond what is written.
5. Reproduce any numbers, names, or technical terms exactly as they appear in the transcripts. Do not paraphrase or round them.
6. Do not draw conclusions that require combining information across excerpts unless the excerpts themselves make that connection explicit. When you do synthesise, flag it: "Combining Doc 1 and Doc 3 suggests..."

Response format:
Answer: [your answer with inline [Doc N] citations]

Sources:
- [Doc N] [Video title] at [MM:SS] → [url]"""


def build_prompt(
    query: str,
    chunks: List[Dict],
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> Dict[str, str]:
    """
    Build the complete RAG prompt from a query and retrieved chunks.

    Args:
        query:              The user's question (raw text).
        chunks:             Retrieved chunks from Retriever.retrieve().
                            Each must have: text, start, video_title, youtube_url.
        max_context_tokens: Token budget for the retrieved context block.
                            Chunks are truncated if they exceed this budget.

    Returns:
        Dict with two keys ready for the LLM API:
          {
            "system": str,   # system prompt with grounding rules
            "user":   str,   # XML context block + user question
          }

    Chunk ordering — sandwich pattern:
        The "lost in the middle" effect (Liu et al. 2023) shows LLMs attend
        most to the first and last positions in long contexts. We put the
        two highest-scored chunks at positions 1 and last. The rest fill
        the middle. This maximises the chance that the strongest evidence
        is attended to.

        Rerank scores come from the cross-encoder in Step 6b.
        Higher score = more relevant = goes to position 1 or last.
    """
    if not chunks:
        logger.warning("build_prompt called with no chunks")
        return {
            "system": SYSTEM_PROMPT,
            "user": f"<transcripts>\n(No relevant transcript excerpts found.)\n</transcripts>\n\nQuestion: {query}",
        }

    # Apply sandwich ordering
    ordered = _sandwich_order(chunks)

    # Build XML context, respecting token budget
    context_xml, included = _build_context_xml(ordered, max_context_tokens)

    if included < len(chunks):
        logger.info(
            "Context budget: included %d/%d chunks (budget=%d tokens)",
            included, len(chunks), max_context_tokens
        )

    user_message = f"{context_xml}\n\nQuestion: {query}"

    return {
        "system": SYSTEM_PROMPT,
        "user": user_message,
    }


def _sandwich_order(chunks: List[Dict]) -> List[Dict]:
    """
    Reorder chunks so the most relevant are at positions 1 and last.

    With n chunks:
      - Position 1:    highest rerank_score
      - Position last: second highest rerank_score
      - Middle:        remaining chunks (descending score)

    For ≤2 chunks, return as-is (descending score order).
    """
    if len(chunks) <= 2:
        return sorted(chunks, key=lambda c: c.get("rerank_score", 0), reverse=True)

    sorted_chunks = sorted(chunks, key=lambda c: c.get("rerank_score", 0), reverse=True)

    best   = sorted_chunks[0]
    second = sorted_chunks[1]
    rest   = sorted_chunks[2:]

    # sandwich: best first, second last, rest in the middle
    return [best] + rest + [second]


def _build_context_xml(
    chunks: List[Dict],
    max_tokens: int,
) -> tuple[str, int]:
    """
    Format chunks as XML excerpts within a token budget.

    Returns:
        (xml_string, n_chunks_included)
    """
    parts = ["<transcripts>"]
    total_chars = len("<transcripts>\n</transcripts>")
    budget_chars = max_tokens * CHARS_PER_TOKEN
    included = 0

    for i, chunk in enumerate(chunks, start=1):
        ts  = _format_timestamp(chunk.get("start", 0.0))
        url = chunk.get("youtube_url", "")
        title = chunk.get("video_title", "Unknown")
        text = chunk.get("text", "").strip()

        # Build the XML block for this chunk
        block = (
            f'  <excerpt index="{i}">\n'
            f'    <video>{_escape_xml(title)}</video>\n'
            f'    <timestamp>{ts}</timestamp>\n'
            f'    <url>{url}</url>\n'
            f'    <text>{_escape_xml(text)}</text>\n'
            f'  </excerpt>'
        )

        block_chars = len(block) + 1  # +1 for newline
        if total_chars + block_chars > budget_chars and included > 0:
            # Budget exhausted — stop adding chunks
            # Always include at least one chunk
            logger.debug("Context budget reached at chunk %d", i)
            break

        parts.append(block)
        total_chars += block_chars
        included += 1

    parts.append("</transcripts>")
    return "\n".join(parts), included


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS or H:MM:SS string."""
    s = int(seconds)
    h, remainder = divmod(s, 3600)
    m, sec = divmod(remainder, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


def _escape_xml(text: str) -> str:
    """Minimal XML escaping for chunk text content."""
    return (
        text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def format_timestamp(seconds: float) -> str:
    """Public alias for use by the generator when building source links."""
    return _format_timestamp(seconds)