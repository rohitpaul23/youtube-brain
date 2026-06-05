"""
Step 3 — Transcript cleaner
=============================
Removes ASR noise from transcript segments while preserving timestamps.

Changes from v1:
  - FIXED: Removed content words ("oh", "right", "well", "so", "actually",
    "like") from filler list — these carry real meaning in sentences.
    "So the gradient flows..." → "the gradient flows..." is semantically wrong.
  - FIXED: Duplicate "err" entry removed from FILLER_WORDS set.
  - FIXED: Multi-word phrases ("you know", "i mean") now use a separate
    pattern — word boundary \\b doesn't behave predictably around spaces.
  - ADDED: html.unescape() to decode &amp;, &#39;, &quot; from ASR output.
  - FIXED: Whitespace normalisation now uses \\s+ (matches \\n and \\t too)
    instead of a space-only pattern.

Philosophy on filler word removal:
  We keep the list conservative. The goal is to reduce noise for the embedding
  model, not to rewrite what the speaker said. Words that only appear as fillers
  in 100% of uses ("um", "uh", "umm") are safe to remove. Words that sometimes
  carry meaning ("so", "right", "well") are left in. When in doubt, keep it.
"""

import html
import logging
import re
from typing import Dict, List, Optional

# Optional: sentence boundary detection
try:
    import pysbd
    HAS_PYSBD = True
except ImportError:
    HAS_PYSBD = False

logger = logging.getLogger(__name__)


# ─── Filler word lists ────────────────────────────────────────────────────────
#
# Two separate lists because they need different regex patterns:
#   FILLER_WORDS_SINGLE  → single tokens, safe to wrap in \b...\b
#   FILLER_PHRASES       → multi-word strings, need their own pattern
#
# Words deliberately NOT included (they carry real meaning):
#   "so", "right", "well", "oh", "actually", "like", "basically"
#   Removing these causes: "So the gradient..." → "the gradient..."
#   which changes meaning and confuses the embedding model.

FILLER_WORDS_SINGLE = {
    "um",
    "uh",
    "umm",
    "uhh",
    "err",      # removed duplicate from v1
    "hmm",
    "hm",
    "mhm",
    "ugh",
    "aah",
}

FILLER_PHRASES = [
    "you know",
    "i mean",
    "you see",
    "kind of",
    "kinda",
    "sort of",
    "okay so",    # only the combined phrase — "okay" alone is kept
]


# ─── Cleaner ─────────────────────────────────────────────────────────────────

class TranscriptCleaner:
    """
    Clean transcript segments: remove ASR noise, decode HTML entities,
    normalise whitespace.

    Timestamps are always preserved — they're needed for citation deep-links.
    """

    def __init__(self, add_sentence_boundaries: bool = False):
        """
        Args:
            add_sentence_boundaries: Use pysbd to add sentence punctuation.
                                     Requires: pip install pysbd
                                     Useful if you want cleaner text for display,
                                     but not required for RAG — the embedding model
                                     handles unpunctuated text well.
        """
        self.add_sentence_boundaries = add_sentence_boundaries and HAS_PYSBD

        if add_sentence_boundaries and not HAS_PYSBD:
            logger.warning(
                "pysbd not installed — sentence boundaries skipped. "
                "Install with: pip install pysbd"
            )

        if self.add_sentence_boundaries:
            try:
                self.segmenter = pysbd.Segmenter(language="en", clean=False)
                logger.info("pysbd segmenter initialised")
            except Exception as e:
                logger.warning("pysbd init failed: %s — skipping", e)
                self.add_sentence_boundaries = False

        # Pre-compile regex patterns at init time — much faster in batch
        self._single_pattern = self._build_single_pattern()
        self._phrase_pattern = self._build_phrase_pattern()

    def _build_single_pattern(self) -> re.Pattern:
        """
        Compile regex for single-token filler words.
        Uses \\b word boundaries — safe for single tokens.
        Sorts longest-first to avoid partial matches (defensive, not strictly needed
        for a set of unique tokens but good practice).
        """
        sorted_words = sorted(FILLER_WORDS_SINGLE, key=len, reverse=True)
        pattern = r"\b(" + "|".join(re.escape(w) for w in sorted_words) + r")\b"
        return re.compile(pattern, re.IGNORECASE)

    def _build_phrase_pattern(self) -> re.Pattern:
        """
        Compile regex for multi-word filler phrases.
        Uses \\s+ between words (handles varied spacing) and \\b at outer edges only.
        Sorts longest-first so "okay so" is tried before "okay".
        """
        sorted_phrases = sorted(FILLER_PHRASES, key=len, reverse=True)
        # Replace spaces in each phrase with \\s+ to handle any whitespace
        phrase_patterns = [
            re.escape(p).replace(r"\ ", r"\s+") for p in sorted_phrases
        ]
        pattern = r"\b(" + "|".join(phrase_patterns) + r")\b"
        return re.compile(pattern, re.IGNORECASE)

    def clean_text(self, text: str) -> str:
        """
        Apply all cleaning steps to a single string.
        Called by clean_segment — exposed separately for testing.

        Steps (order matters):
          1. Decode HTML entities  (&amp; → &,  &#39; → ',  &quot; → ")
          2. Remove multi-word filler phrases
          3. Remove single-token filler words
          4. Normalise whitespace (\\s+ → single space, strip edges)

        Args:
            text: Raw transcript segment text

        Returns:
            Cleaned text string
        """
        if not text:
            return ""

        # Step 1: decode HTML entities from ASR output
        # YouTube auto-captions frequently encode: &amp; &#39; &quot; &lt; &gt;
        text = html.unescape(text)

        # Step 2: remove multi-word filler phrases first (before single-word pass)
        # "you know" must be removed as a unit before "know" gets processed
        text = self._phrase_pattern.sub("", text)

        # Step 3: remove single-token filler words
        text = self._single_pattern.sub("", text)

        # Step 4: normalise whitespace
        # \\s+ covers spaces, tabs, and newlines — all should become a single space
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def clean_segment(self, segment: Dict) -> Dict:
        """
        Clean a single transcript segment, preserving its timestamps.

        Args:
            segment: {text: str, start: float, duration: float}

        Returns:
            Same structure with cleaned text
        """
        return {
            "text": self.clean_text(segment.get("text", "")),
            "start": segment.get("start", 0.0),
            "duration": segment.get("duration", 0.0),
        }

    def clean(
        self,
        segments: List[Dict],
        skip_empty: bool = True,
    ) -> List[Dict]:
        """
        Clean a list of transcript segments.

        Args:
            segments:    List of {text, start, duration} dicts
            skip_empty:  If True, discard segments whose text becomes empty
                         after cleaning. These add nothing to the index.

        Returns:
            Cleaned segments. Timestamps are always preserved.

        Example:
            cleaner = TranscriptCleaner()
            clean_segs = cleaner.clean(raw_segments)
            print(f"Before: {len(raw_segments)}, After: {len(clean_segs)}")
        """
        logger.info("Cleaning %d segments", len(segments))

        cleaned = []
        skipped = 0

        for seg in segments:
            c = self.clean_segment(seg)
            if skip_empty and not c["text"]:
                skipped += 1
                continue
            cleaned.append(c)

        logger.info(
            "Cleaned: %d segments kept, %d empty segments discarded",
            len(cleaned), skipped
        )
        return cleaned