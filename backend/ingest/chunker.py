"""
Step 4a — Semantic chunker
===========================
Splits cleaned transcript segments into overlapping chunks while preserving
exact timestamps for citation deep-links.

Changes from v1:
  - FIXED: Timestamp mapping was broken. v1 concatenated all text into one
    string then reverse-mapped character positions back to timestamps.
    This was wrong because cleaned segments have different lengths than
    raw segments, so accumulated char offsets drifted. The fix: never
    concatenate. Work at the segment level throughout. Each chunk is a
    window of consecutive segments — the timestamp comes directly from
    the first/last segment in that window. Zero reverse-mapping needed.
  - FIXED: Overlap could push `pos` backwards causing an infinite loop.
    v1: pos = chunk_end - overlap_chars (could go negative or stall).
    Fix: track the segment index, not a character position. Step forward
    by segments until the overlap budget is consumed.
  - ADDED: Minimum chunk size filter — trailing fragments under 50 tokens
    are merged into the previous chunk instead of becoming stub chunks
    that embed poorly.
  - ADDED: on_progress callback to chunk_batch for FastAPI status updates.

Design: segment-accumulation sliding window
  Instead of slicing a flat string, we consume segments one by one.
  A chunk accumulates segments until its token budget is full.
  Overlap rewinds the segment pointer by enough segments to consume
  ~overlap_tokens worth of text before starting the next chunk.
"""

import logging
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Approximate chars per English token — used only to estimate token counts.
# We never need exact counts: ±20% error is fine for chunking decisions.
CHARS_PER_TOKEN = 4.5
MIN_CHUNK_TOKENS = 50   # chunks shorter than this are merged or discarded


class SemanticChunker:
    """
    Chunk transcript segments into overlapping windows with exact timestamps.

    Core guarantee: every chunk's start/end timestamps are taken directly
    from the segment data — not estimated from character positions.
    """

    def __init__(
        self,
        target_tokens: int = 300,
        overlap_tokens: int = 50,
        min_tokens: int = MIN_CHUNK_TOKENS,
    ):
        """
        Args:
            target_tokens:  Target chunk size in tokens. 300 ≈ 90 seconds of
                            spoken English at average pace — one coherent idea.
            overlap_tokens: Tokens shared with the previous chunk. Prevents
                            answer boundary failures where a key sentence lands
                            exactly on a chunk edge.
            min_tokens:     Chunks smaller than this (e.g. trailing fragments)
                            are merged into the previous chunk rather than
                            stored as stub embeddings.
        """
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens

        self.target_chars = int(target_tokens * CHARS_PER_TOKEN)
        self.overlap_chars = int(overlap_tokens * CHARS_PER_TOKEN)
        self.min_chars = int(min_tokens * CHARS_PER_TOKEN)

        logger.info(
            "SemanticChunker: target=%d tok, overlap=%d tok, min=%d tok",
            target_tokens, overlap_tokens, min_tokens
        )

    # ── Public API ─────────────────────────────────────────────────────────

    def chunk(
        self,
        segments: List[Dict],
        video_id: str,
        video_title: str,
        channel_id: str,
        published_at: str,
        channel_title: str = "",
    ) -> List[Dict]:
        """
        Split a video's transcript segments into overlapping chunks.

        Args:
            segments:     List of {text, start, duration} dicts from cleaner.
                          Timestamps must be in seconds (float).
            video_id:     YouTube video ID — used in the deep-link URL.
            video_title:  Used in citation labels.
            channel_id:   Used for per-channel filtering in Qdrant.
            published_at: ISO date string — used for temporal filtering.

        Returns:
            List of chunk dicts:
            {
              "text":        str,    # chunk content
              "start":       float,  # seconds from video start
              "end":         float,  # seconds from video start
              "video_id":    str,
              "video_title": str,
              "youtube_url": str,    # https://youtu.be/{id}?t={int(start)}
              "channel_id":  str,
              "channel_title": str,
              "published_at": str,
            }
        """
        if not segments:
            logger.warning("No segments for video %s — returning empty", video_id)
            return []

        # Filter out empty-text segments (should be rare after cleaner)
        segs = [s for s in segments if s.get("text", "").strip()]
        if not segs:
            return []

        logger.info(
            "Chunking %d segments for video %s ('%s')",
            len(segs), video_id, video_title[:50]
        )

        raw_chunks = self._sliding_window(segs)

        # Build final chunk dicts with metadata
        result = []
        for chunk_segs in raw_chunks:
            text = " ".join(s["text"] for s in chunk_segs).strip()
            if not text:
                continue

            # Timestamps come directly from the first and last segment —
            # no calculation needed, no approximation
            start = float(chunk_segs[0]["start"])
            last = chunk_segs[-1]
            end = float(last["start"]) + float(last.get("duration", 0))

            result.append({
                "text": text,
                "start": start,
                "end": end,
                "video_id": video_id,
                "video_title": video_title,
                "youtube_url": f"https://youtu.be/{video_id}?t={int(start)}",
                "channel_id": channel_id,
                "channel_title": channel_title,
                "published_at": published_at,
            })

        logger.info(
            "Produced %d chunks for video %s (avg %.0f tokens each)",
            len(result),
            video_id,
            sum(len(c["text"]) for c in result) / max(1, len(result)) / CHARS_PER_TOKEN,
        )
        return result

    def chunk_batch(
        self,
        video_batches: List[Dict],
        on_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> List[Dict]:
        """
        Chunk multiple videos and return a flat list of all chunks.

        Args:
            video_batches: List of dicts, each with keys:
                           video_id, video_title, channel_id, published_at, segments
            on_progress:   Optional callback(current, total, video_id) for
                           progress reporting. Same signature as fetcher's callback.

        Returns:
            Flat list of all chunks from all videos, in video order.

        Example:
            videos = [
                {"video_id": "...", "video_title": "...", "channel_id": "...",
                 "published_at": "2024-01-01", "segments": [...]}
            ]
            all_chunks = chunker.chunk_batch(videos)
        """
        all_chunks = []
        total = len(video_batches)

        for i, video in enumerate(video_batches, start=1):
            vid = video.get("video_id", f"unknown_{i}")
            chunks = self.chunk(
                segments=video.get("segments", []),
                video_id=vid,
                video_title=video.get("video_title", ""),
                channel_id=video.get("channel_id", ""),
                published_at=video.get("published_at", ""),
                channel_title=video.get("channel_title", ""),
            )
            all_chunks.extend(chunks)

            if on_progress:
                try:
                    on_progress(i, total, vid)
                except Exception as e:
                    logger.warning("on_progress raised: %s", e)

        logger.info(
            "Batch chunking complete: %d videos → %d chunks total",
            total, len(all_chunks)
        )
        return all_chunks

    # ── Core algorithm ──────────────────────────────────────────────────────

    def _sliding_window(self, segs: List[Dict]) -> List[List[Dict]]:
        """
        Build overlapping windows of segments.

        Algorithm:
          1. Start at segment index 0.
          2. Accumulate segments until their combined text exceeds target_chars.
          3. Record the window (list of segments).
          4. Rewind the pointer by enough segments to cover overlap_chars.
          5. Repeat from step 2.
          6. If the last window is under min_chars, merge it into the previous.

        Why segment indices instead of character positions:
          Segments have known timestamps. Using the segment index as the cursor
          means start/end times are always exact — we just read them off
          the first and last segment in the window.

        Returns:
            List of segment windows. Each window is a list of segment dicts.
        """
        windows: List[List[Dict]] = []
        i = 0
        n = len(segs)

        while i < n:
            window: List[Dict] = []
            char_count = 0

            # Fill the window until target size is reached or corpus is exhausted
            j = i
            while j < n and char_count < self.target_chars:
                window.append(segs[j])
                char_count += len(segs[j]["text"]) + 1   # +1 for join space
                j += 1

            if not window:
                break

            windows.append(window)

            # Rewind to create overlap:
            # Walk backwards from j-1 until we've covered overlap_chars of text.
            # The next window starts at that rewound position.
            overlap_accumulated = 0
            k = j - 1
            while k > i and overlap_accumulated < self.overlap_chars:
                overlap_accumulated += len(segs[k]["text"]) + 1
                k -= 1

            next_i = k + 1

            # Safety guard: always advance by at least one segment.
            # Without this, if overlap_chars ≥ target_chars, next_i == i
            # and the loop never terminates.
            if next_i <= i:
                next_i = i + 1

            i = next_i

        # Merge trailing stub into previous chunk if it's too small
        if len(windows) >= 2:
            last_chars = sum(len(s["text"]) for s in windows[-1])
            if last_chars < self.min_chars:
                windows[-2].extend(windows.pop())
                logger.debug(
                    "Merged trailing stub (%d chars) into previous chunk",
                    last_chars
                )

        return windows