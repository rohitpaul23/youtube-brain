"""
Step 7c — Generator (generation orchestrator)
===============================================
The single public entry point for the generation layer.
Orchestrates: retrieved chunks → prompt → LLM → parsed answer

Flow:
  Retriever.retrieve() returns top-5 chunks
      ↓
  Generator.generate(query, chunks)
      ↓
  prompt.build_prompt()  → {system, user}
      ↓
  llm.generate()         → LLMResponse.text
      ↓
  _parse_response()      → AnswerResponse
      ↓
  FastAPI returns AnswerResponse to frontend

The AnswerResponse contains:
  - answer_text:   The LLM's grounded answer with [Doc N] citations
  - sources:       List of cited chunks with clickable YouTube deep-links
  - metadata:      Model, backend, token counts for debugging

Source extraction:
  The parser looks for [Doc N] references in the answer text.
  For each cited index, it looks up the corresponding chunk and
  builds a Source object with the clickable youtube_url (already
  contains the ?t= timestamp from the chunker in Step 4a).
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from generation.prompt import build_prompt, format_timestamp
from generation.llm import generate, LLMResponse

logger = logging.getLogger(__name__)


# ─── Response types ───────────────────────────────────────────────────────────

@dataclass
class Source:
    """
    A cited source chunk — becomes a clickable link in the frontend.

    The youtube_url already contains ?t={seconds} from Step 4a chunker,
    so clicking it opens the video at exactly the cited moment.
    """
    index: int             # 1-based, matches [Doc N] in the answer text
    video_title: str
    timestamp: str         # MM:SS or H:MM:SS
    youtube_url: str       # https://youtu.be/{id}?t={seconds}
    video_id: str
    start_seconds: float
    text_snippet: str      # first 120 chars of the chunk for the UI tooltip

    def to_dict(self) -> Dict:
        return {
            "index":        self.index,
            "video_title":  self.video_title,
            "timestamp":    self.timestamp,
            "youtube_url":  self.youtube_url,
            "video_id":     self.video_id,
            "start_seconds": self.start_seconds,
            "text_snippet": self.text_snippet,
        }


@dataclass
class AnswerResponse:
    """
    Complete answer returned to the FastAPI endpoint.

    answer_text contains inline [Doc N] citations which the frontend
    renders as clickable links using the sources list.
    """
    query: str
    answer_text: str
    sources: List[Source] = field(default_factory=list)
    # Metadata
    model: str = ""
    backend: str = ""
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    n_chunks_used: int = 0

    def to_dict(self) -> Dict:
        return {
            "query":         self.query,
            "answer":        self.answer_text,
            "sources":       [s.to_dict() for s in self.sources],
            "metadata": {
                "model":         self.model,
                "backend":       self.backend,
                "input_tokens":  self.input_tokens,
                "output_tokens": self.output_tokens,
                "chunks_used":   self.n_chunks_used,
            },
        }

    @property
    def has_answer(self) -> bool:
        """True if the LLM found relevant content (vs gap response)."""
        gap_phrase = "do not contain sufficient information"
        return gap_phrase not in self.answer_text.lower()


# ─── Generator ────────────────────────────────────────────────────────────────

class Generator:
    """
    Orchestrates prompt building, LLM generation, and response parsing.

    Designed to be instantiated once and reused across requests.
    Stateless — no mutable state after construction.
    """

    def __init__(
        self,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        backend: Optional[str] = None,
    ):
        """
        Args:
            temperature: Generation temperature.
                         0.0 = fully deterministic. Right for grounded RAG —
                         same query on same chunks should always give same answer.
            max_tokens:  Maximum output length in tokens.
                         1024 ≈ 750 words — plenty for a cited answer.
            backend:     "ollama" or "claude". None = read from LLM_BACKEND env var.
        """
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.backend     = backend
        logger.info(
            "Generator ready (temp=%.1f, max_tokens=%d, backend=%s)",
            temperature, max_tokens, backend or "from env"
        )

    def generate(
        self,
        query: str,
        chunks: List[Dict],
    ) -> AnswerResponse:
        """
        Generate a grounded, cited answer from a query and retrieved chunks.

        Args:
            query:   The user's original question.
            chunks:  Top-k chunks from Retriever.retrieve().
                     Expected keys: text, start, video_title, youtube_url, video_id.

        Returns:
            AnswerResponse with answer text, parsed sources, and metadata.

        If chunks is empty, returns a "no content indexed" response without
        calling the LLM (saves tokens).
        """
        if not query.strip():
            return AnswerResponse(
                query=query,
                answer_text="Please enter a question.",
            )

        if not chunks:
            return AnswerResponse(
                query=query,
                answer_text=(
                    "No relevant content was found for this question. "
                    "The channel may not have covered this topic, or the channel "
                    "may not be indexed yet."
                ),
            )

        # Build prompt
        prompt = build_prompt(query, chunks)

        # Call LLM
        logger.info(
            "Generating answer for: '%s' | chunks=%d | backend=%s",
            query[:60], len(chunks), self.backend or "env"
        )

        llm_response: LLMResponse = generate(
            system=prompt["system"],
            user=prompt["user"],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            backend=self.backend,
        )

        # Parse response into structured AnswerResponse
        answer = self._parse_response(query, llm_response.text, chunks)
        answer.model         = llm_response.model
        answer.backend       = llm_response.backend
        answer.input_tokens  = llm_response.input_tokens
        answer.output_tokens = llm_response.output_tokens
        answer.n_chunks_used = len(chunks)

        logger.info(
            "Generated answer: %d chars, %d sources cited | "
            "tokens in=%s out=%s",
            len(answer.answer_text),
            len(answer.sources),
            llm_response.input_tokens,
            llm_response.output_tokens,
        )
        return answer

    # ── Private ────────────────────────────────────────────────────────────

    def _parse_response(
        self,
        query: str,
        raw_text: str,
        chunks: List[Dict],
    ) -> AnswerResponse:
        """
        Extract the answer text and cited sources from the LLM's raw output.

        The LLM is instructed to output:
          Answer: [answer with [Doc N] citations]

          Sources:
          - [Doc N] Title at MM:SS → url

        We extract the answer section, identify which [Doc N] indices were
        cited, and build Source objects from the corresponding chunks.

        Robustness: if the LLM doesn't follow the format exactly, we fall
        back to using the raw text as the answer and citing all chunks.
        """
        answer_text = self._extract_answer_section(raw_text)
        cited_indices = self._extract_cited_indices(answer_text)

        # Build sources only for cited chunks
        sources: List[Source] = []
        for idx in sorted(cited_indices):
            chunk_idx = idx - 1  # convert 1-based [Doc N] to 0-based list index
            if 0 <= chunk_idx < len(chunks):
                chunk = chunks[chunk_idx]
                sources.append(Source(
                    index=idx,
                    video_title=chunk.get("video_title", "Unknown"),
                    timestamp=format_timestamp(chunk.get("start", 0.0)),
                    youtube_url=chunk.get("youtube_url", ""),
                    video_id=chunk.get("video_id", ""),
                    start_seconds=float(chunk.get("start", 0.0)),
                    text_snippet=chunk.get("text", "")[:120],
                ))

        return AnswerResponse(
            query=query,
            answer_text=answer_text,
            sources=sources,
        )

    @staticmethod
    def _extract_answer_section(raw_text: str) -> str:
        """
        Extract the answer portion from the LLM's formatted response.

        Handles:
          - "Answer: ..." prefix
          - Full format with "Sources:" section (strips it)
          - Raw text with no format markers (returned as-is)
        """
        text = raw_text.strip()

        # If the model used the "Answer:" prefix, extract that section
        answer_match = re.search(r'(?:^|\n)Answer:\s*(.*?)(?=\n\nSources:|$)',
                                  text, re.DOTALL | re.IGNORECASE)
        if answer_match:
            return answer_match.group(1).strip()

        # If there's a "Sources:" section, strip it from the text
        sources_split = re.split(r'\n\nSources:\s*\n', text, maxsplit=1, flags=re.IGNORECASE)
        if len(sources_split) > 1:
            return sources_split[0].strip()

        # Fallback: return raw text
        return text

    @staticmethod
    def _extract_cited_indices(text: str) -> set:
        """
        Find all [Doc N] references in the answer text.

        Handles: [Doc 1], [Doc 2], [Doc 1, Doc 3], [Doc 1, 3], [doc 2]

        Returns:
            Set of integer citation indices (1-based).
        """
        cited = set()

        # Match [Doc N] or [Doc N, Doc M, ...] or [Doc N, M, ...]
        bracket_matches = re.findall(r'\[([^\]]+)\]', text)
        for match in bracket_matches:
            # Extract all numbers from the bracket content
            nums = re.findall(r'\d+', match)
            for n in nums:
                cited.add(int(n))

        return cited