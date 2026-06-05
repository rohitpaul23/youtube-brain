"""
Test Step 3: Transcript cleaner

Tests that we properly clean ASR noise and filler words while preserving timestamps.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path so we can import backend modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from backend.ingest.fetcher import TranscriptFetcher
from backend.ingest.cleaner import TranscriptCleaner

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


def test_1_filler_word_removal():
    """Test that filler words are removed correctly."""
    print_header("TEST 1: Filler word removal")

    cleaner = TranscriptCleaner()

    # Test segments with common filler words
    test_cases = [
        {
            "input": {"text": "um, so like, basically we need to um, uh, talk about this", "start": 10.0, "duration": 5.0},
            "expected_has": ["need", "talk", "about"],
            "expected_not": ["um", "uh", "basically", "like"],
        },
        {
            "input": {"text": "you know, right, well, I mean, this is important", "start": 20.0, "duration": 3.0},
            "expected_has": ["important"],
            "expected_not": ["you know", "right", "well", "mean"],
        },
        {
            "input": {"text": "okay so basically like what we need to know is", "start": 30.0, "duration": 4.0},
            "expected_has": ["need", "know"],
            "expected_not": ["okay", "basically", "like"],
        },
    ]

    for i, test_case in enumerate(test_cases, 1):
        cleaned = cleaner.clean_segment(test_case["input"])
        text_lower = cleaned["text"].lower()

        print(f"\nTest case {i}:")
        print(f"  Input:  {test_case['input']['text']}")
        print(f"  Output: {cleaned['text']}")

        # Check expected words are present
        for word in test_case["expected_has"]:
            assert word in text_lower, f"Expected word '{word}' not found in cleaned text"
            print(f"  ✓ Contains '{word}'")

        # Check filler words are removed
        for word in test_case["expected_not"]:
            assert word not in text_lower, f"Filler word '{word}' should be removed"
            print(f"  ✓ Removed '{word}'")

    print("\n✓ Filler word removal working correctly")


def test_2_whitespace_normalization():
    """Test that whitespace is normalized."""
    print_header("TEST 2: Whitespace normalization")

    cleaner = TranscriptCleaner()

    test_cases = [
        {
            "input": {"text": "  multiple   spaces  between   words  ", "start": 0, "duration": 1},
            "expected": "multiple spaces between words",
        },
        {
            "input": {"text": "\t\ttabs\tand\tnewlines\n\n", "start": 0, "duration": 1},
            "expected": "tabs and newlines",
        },
        {
            "input": {"text": "normal text", "start": 0, "duration": 1},
            "expected": "normal text",
        },
    ]

    for i, test_case in enumerate(test_cases, 1):
        cleaned = cleaner.clean_segment(test_case["input"])
        print(f"\nTest case {i}:")
        print(f"  Input:    '{test_case['input']['text']}'")
        print(f"  Output:   '{cleaned['text']}'")
        print(f"  Expected: '{test_case['expected']}'")

        assert cleaned["text"] == test_case["expected"], f"Whitespace normalization failed"
        print(f"  ✓ Matches expected output")

    print("\n✓ Whitespace normalization working correctly")


def test_3_timestamp_preservation():
    """Test that timestamps are preserved during cleaning."""
    print_header("TEST 3: Timestamp preservation")

    cleaner = TranscriptCleaner()

    segment = {
        "text": "  um, so like, basically   the  timestamp is 123.45 seconds  ",
        "start": 123.45,
        "duration": 8.5,
    }

    cleaned = cleaner.clean_segment(segment)

    print(f"\nInput segment:")
    print(f"  text:     '{segment['text']}'")
    print(f"  start:    {segment['start']}")
    print(f"  duration: {segment['duration']}")

    print(f"\nCleaned segment:")
    print(f"  text:     '{cleaned['text']}'")
    print(f"  start:    {cleaned['start']}")
    print(f"  duration: {cleaned['duration']}")

    assert cleaned["start"] == segment["start"], "Start timestamp not preserved"
    assert cleaned["duration"] == segment["duration"], "Duration not preserved"
    print(f"\n✓ Start timestamp preserved: {cleaned['start']}")
    print(f"✓ Duration preserved: {cleaned['duration']}")

    print("\n✓ Timestamp preservation working correctly")


def test_4_batch_cleaning_real_transcript():
    """Test cleaning a real transcript fetched from YouTube."""
    print_header("TEST 4: Batch cleaning (real transcript)")

    # Fetch a real transcript
    fetcher = TranscriptFetcher()
    segments = fetcher.fetch_transcript("AuA2EAgAegE")

    if segments is None:
        print("⊘ Skipped (no transcript available)")
        return

    print(f"\nFetched {len(segments)} segments from video")

    # Clean the segments
    cleaner = TranscriptCleaner()
    cleaned = cleaner.clean(segments, skip_empty=True)

    print(f"Cleaned to {len(cleaned)} segments (removed {len(segments) - len(cleaned)} empty)")

    # Show a few examples
    print("\nSample segments before/after cleaning:")
    for i in range(min(3, len(segments))):
        orig = segments[i]
        clean = cleaned[i]
        print(f"\n  Segment {i+1}:")
        print(f"    Original: {orig['text'][:60]}...")
        print(f"    Cleaned:  {clean['text'][:60]}...")
        print(f"    Start: {clean['start']:.1f}s, Duration: {clean['duration']:.1f}s")

    # Validate structure
    for seg in cleaned:
        assert isinstance(seg["text"], str), "Text should be string"
        assert isinstance(seg["start"], (int, float)), "Start should be numeric"
        assert isinstance(seg["duration"], (int, float)), "Duration should be numeric"

    print(f"\n✓ Successfully cleaned {len(cleaned)} real transcript segments")
    print(f"✓ All segments have correct structure (text, start, duration)")


def test_5_skip_empty_segments():
    """Test that empty segments are properly skipped."""
    print_header("TEST 5: Skip empty segments")

    cleaner = TranscriptCleaner()

    segments = [
        {"text": "um uh", "start": 0, "duration": 1},  # Becomes empty after cleaning
        {"text": "actual content", "start": 1, "duration": 1},
        {"text": "  like  ", "start": 2, "duration": 1},  # Becomes empty after cleaning
        {"text": "more content", "start": 3, "duration": 1},
    ]

    print(f"\nCleaning {len(segments)} segments (some will become empty)")

    cleaned_skip = cleaner.clean(segments, skip_empty=True)
    cleaned_keep = cleaner.clean(segments, skip_empty=False)

    print(f"With skip_empty=True:  {len(cleaned_skip)} segments remaining")
    print(f"With skip_empty=False: {len(cleaned_keep)} segments remaining")

    # With skip_empty=True, should only have 2 segments (the ones with content)
    assert len(cleaned_skip) == 2, "Should have 2 non-empty segments"
    assert "actual content" in cleaned_skip[0]["text"]
    assert "more content" in cleaned_skip[1]["text"]
    print("\n✓ Empty segments correctly skipped with skip_empty=True")

    # With skip_empty=False, all 4 should remain (but some will be empty strings)
    assert len(cleaned_keep) == 4, "Should keep all segments"
    empty_count = sum(1 for s in cleaned_keep if not s["text"].strip())
    assert empty_count == 2, "Should have 2 empty segments"
    print(f"✓ All segments kept with skip_empty=False ({empty_count} empty strings)")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("YouTube Brain — Step 3 Test (Transcript Cleaner)")
    print("=" * 60)

    test_1_filler_word_removal()
    test_2_whitespace_normalization()
    test_3_timestamp_preservation()
    test_4_batch_cleaning_real_transcript()
    test_5_skip_empty_segments()

    print("\n" + "=" * 60)
    print("✅ ALL 5 TESTS PASSED — Step 3 (Cleaner) is working!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run: python test/test_step4.py   (chunker & embedding)")
    print("  2. Run: python test/test_step5.py   (indexing)")
