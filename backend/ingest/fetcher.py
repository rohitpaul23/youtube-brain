"""
Step 2 — Transcript fetcher
============================
Fetches timestamped transcripts from YouTube's internal caption endpoint.
No API key required — uses youtube-transcript-api which accesses the same
data YouTube uses for closed captions.

Changes from v1:
  - Added rate limiting (sleep between requests) to avoid 429s on large channels
  - Added retry with exponential backoff for transient network errors
  - Added auto-generated caption fallback so videos with only ASR captions are captured
  - Added on_progress callback so FastAPI can push live updates to the frontend
  - Added FetchResult dataclass so callers get stats without re-iterating the dict
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

logger = logging.getLogger(__name__)


# ─── Result type ─────────────────────────────────────────────────────────────

@dataclass
class FetchResult:
    """
    Returned by fetch_transcripts_batch.
    Wraps the transcript dict with summary counts so callers don't
    have to re-iterate to get basic stats.
    """
    transcripts: Dict[str, Optional[List[Dict]]]   # video_id → segments or None
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0      # videos with no captions at all

    @property
    def success_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.succeeded / self.total


# ─── Fetcher ─────────────────────────────────────────────────────────────────

class TranscriptFetcher:
    """
    Fetch timestamped transcripts for YouTube videos.

    Design principles:
      - Prefers manually-created transcripts over auto-generated (more accurate)
      - Falls back to auto-generated English if no manual transcript exists
      - Retries on transient network errors before giving up
      - Sleeps between requests to avoid triggering YouTube rate limits
    """

    def __init__(
        self,
        request_delay: float = 0.5,     # seconds between requests in batch mode
        max_retries: int = 3,            # how many times to retry on network error
        retry_backoff: float = 2.0,      # multiply delay by this on each retry
    ):
        """
        Args:
            request_delay:  Seconds to sleep between videos in batch mode.
                            0.5s is conservative — reduces risk of 429 from YouTube.
                            Set to 0 for tests with small batches.
            max_retries:    How many times to retry a failed request before
                            returning None. Covers transient network errors only —
                            TranscriptsDisabled and NoTranscriptFound are not retried.
            retry_backoff:  Multiplier applied to wait time between retries.
                            With max_retries=3 and backoff=2.0:
                            retry 1 waits 1s, retry 2 waits 2s, retry 3 waits 4s.
        """
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    def fetch_transcript(
        self,
        video_id: str,
        languages: List[str] = None,
    ) -> Optional[List[Dict]]:
        """
        Fetch transcript for a single video.

        Strategy:
          1. Try to find a manually-created transcript in the requested languages.
          2. If not found, try auto-generated transcripts in those same languages.
          3. If still not found, return None.

        Why two passes instead of just passing languages= to .fetch()?
          The youtube-transcript-api treats manually-created and auto-generated
          transcripts as separate objects. Passing languages=['en'] to .fetch()
          will succeed for manually-created 'en' but may miss videos where only
          an auto-generated 'en' exists under a slightly different internal key.
          Using the transcript_list.find_*_transcript() methods is more reliable.

        Args:
            video_id:   YouTube video ID (e.g., "kCc8FmEb1nY")
            languages:  Language codes to try, in order. Default: ['en']

        Returns:
            List of {text, start, duration} dicts, or None if unavailable.
        """
        if languages is None:
            languages = ["en"]

        attempt = 0
        wait = 1.0

        while attempt <= self.max_retries:
            try:
                return self._fetch_once(video_id, languages)

            except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
                # These are definitive — no point retrying
                logger.warning("No transcript for %s: %s", video_id, type(e).__name__)
                return None

            except Exception as e:
                attempt += 1
                if attempt > self.max_retries:
                    logger.error(
                        "Giving up on %s after %d retries. Last error: %s",
                        video_id, self.max_retries, e
                    )
                    return None
                logger.warning(
                    "Transient error for %s (attempt %d/%d): %s — retrying in %.1fs",
                    video_id, attempt, self.max_retries, e, wait
                )
                time.sleep(wait)
                wait *= self.retry_backoff

        return None  # unreachable but satisfies type checker

    def _fetch_once(
        self,
        video_id: str,
        languages: List[str],
    ) -> Optional[List[Dict]]:
        """
        Single fetch attempt. Tries manual transcript first, then auto-generated.
        Raises exceptions — caller handles retry logic.
        """
        api = YouTubeTranscriptApi()

        # list_transcripts() returns a TranscriptList with all available transcripts.
        # This is more reliable than .fetch() for finding auto-generated captions.
        transcript_list = api.list(video_id)

        transcript = None

        # Pass 1: prefer manually created transcripts (more accurate)
        try:
            transcript = transcript_list.find_manually_created_transcript(languages)
            logger.debug("Found manual transcript for %s", video_id)
        except NoTranscriptFound:
            pass

        # Pass 2: fall back to auto-generated (covers ~85% of English content)
        if transcript is None:
            try:
                transcript = transcript_list.find_generated_transcript(languages)
                logger.debug("Found auto-generated transcript for %s", video_id)
            except NoTranscriptFound:
                logger.debug("No transcript found for %s in languages %s", video_id, languages)
                return None

        # Fetch the actual segment data
        fetched = transcript.fetch()

        # Normalise to our internal format: {text, start, duration}
        # FetchedTranscript items are objects with .text, .start, .duration attributes
        segments = [
            {
                "text": item.text,
                "start": float(item.start),
                "duration": float(item.duration),
            }
            for item in fetched
            if item.text and item.text.strip()   # skip blank segments
        ]

        logger.info("Fetched %d segments for video %s", len(segments), video_id)
        return segments if segments else None

    def fetch_transcripts_batch(
        self,
        video_ids: List[str],
        languages: List[str] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> FetchResult:
        """
        Fetch transcripts for multiple videos with progress reporting.

        Args:
            video_ids:    List of YouTube video IDs
            languages:    Language preference list (default: ['en'])
            on_progress:  Optional callback called after each video.
                          Signature: on_progress(current: int, total: int, video_id: str)
                          Use this to push progress updates to a FastAPI background task.

        Returns:
            FetchResult with .transcripts dict and summary counts.

        Example:
            def report(current, total, vid):
                print(f"[{current}/{total}] {vid}")

            result = fetcher.fetch_transcripts_batch(video_ids, on_progress=report)
            print(f"Success rate: {result.success_rate:.0%}")
            print(f"Skipped (no captions): {result.skipped}")
        """
        if languages is None:
            languages = ["en"]

        total = len(video_ids)
        transcripts: Dict[str, Optional[List[Dict]]] = {}
        succeeded = 0
        skipped = 0

        logger.info("Starting batch fetch for %d videos", total)

        for i, video_id in enumerate(video_ids, start=1):
            segments = self.fetch_transcript(video_id, languages)
            transcripts[video_id] = segments

            if segments is not None:
                succeeded += 1
            else:
                skipped += 1

            # Notify caller of progress (used by FastAPI to push status updates)
            if on_progress is not None:
                try:
                    on_progress(i, total, video_id)
                except Exception as cb_err:
                    logger.warning("on_progress callback raised: %s", cb_err)

            # Rate limiting: sleep between requests to avoid 429s
            # Skip sleep after the last video — no point waiting when done
            if i < total and self.request_delay > 0:
                time.sleep(self.request_delay)

        failed = total - succeeded - skipped

        logger.info(
            "Batch complete: %d/%d succeeded, %d skipped (no captions), %d failed",
            succeeded, total, skipped, failed
        )

        return FetchResult(
            transcripts=transcripts,
            total=total,
            succeeded=succeeded,
            failed=failed,
            skipped=skipped,
        )