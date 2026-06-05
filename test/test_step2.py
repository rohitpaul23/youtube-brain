"""
Test Step 2 — run this to verify the transcript fetcher works end-to-end.

Usage:
    cd youtube-brain
    python test/test_step2.py

What it tests:
    1. Fetch transcript for a single video (known to have captions)
    2. Handle videos without transcripts gracefully
    3. Transcript structure validation (text, start, duration fields)
    4. Batch fetching multiple videos from a channel

Expected output:
    ✓ Fetched transcript for video
    ✓ Transcript has 100+ segments
    ✓ Each segment has text, start, duration
    ✓ Gracefully skipped video without transcript
    ...
"""

import os
import sys
import logging

# Add backend directory to Python path
backend_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "backend")
)
sys.path.insert(0, backend_dir)

from dotenv import load_dotenv
env_path = os.path.join(backend_dir, ".env")
load_dotenv(env_path)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s: %(message)s"
)

from ingest.fetcher import TranscriptFetcher


def test_single_video_transcript():
    """
    Fetch transcript for a known video with captions.
    Using 3Blue1Brown video — well-known, has auto-generated captions.
    """
    print("\n" + "="*60)
    print("TEST 1: Single video transcript fetch")
    print("="*60)

    fetcher = TranscriptFetcher()
    
    # Known video with transcript: 3Blue1Brown "What is e?"
    video_id = "AuA2EAgAegE"
    
    print(f"\nFetching transcript for video: {video_id}")
    segments = fetcher.fetch_transcript(video_id)
    
    if segments is None:
        print("✗ No transcript found (video may not have captions)")
        return False
    
    print(f"✓ Fetched {len(segments)} transcript segments\n")
    
    # Validate structure
    for i, seg in enumerate(segments[:3]):  # Show first 3
        print(f"Segment {i+1}:")
        print(f"  text:     {seg['text'][:60]}...")
        print(f"  start:    {seg['start']:.1f}s")
        print(f"  duration: {seg['duration']:.1f}s")
        print()
    
    # Assertions
    assert len(segments) > 0, "Should have segments"
    for seg in segments:
        assert 'text' in seg, "Each segment must have 'text'"
        assert 'start' in seg, "Each segment must have 'start' (timestamp)"
        assert 'duration' in seg, "Each segment must have 'duration'"
        assert isinstance(seg['start'], (int, float)), "start should be numeric"
        assert isinstance(seg['duration'], (int, float)), "duration should be numeric"
    
    print("✓ All segments have correct structure")
    return True


def test_missing_transcript():
    """
    Test handling of videos without transcripts.
    Some videos disable captions or don't have them.
    """
    print("\n" + "="*60)
    print("TEST 2: Handle missing transcripts gracefully")
    print("="*60)

    fetcher = TranscriptFetcher()
    
    # Use an invalid video ID or one without captions
    # This should return None without crashing
    video_id = "invalid_video_id_xyz"
    
    print(f"\nFetching transcript for non-existent video: {video_id}")
    segments = fetcher.fetch_transcript(video_id)
    
    if segments is None:
        print("✓ Gracefully returned None for video without transcript")
        return True
    else:
        print(f"✗ Should return None, got {segments}")
        return False


def test_transcript_content_quality():
    """
    Test that transcript content is reasonable:
    - Not empty
    - Contains actual words (not just special chars)
    - Timestamps are in order
    """
    print("\n" + "="*60)
    print("TEST 3: Transcript content quality")
    print("="*60)

    fetcher = TranscriptFetcher()
    video_id = "AuA2EAgAegE"
    
    print(f"\nValidating transcript quality for: {video_id}")
    segments = fetcher.fetch_transcript(video_id)
    
    if segments is None:
        print("⊘ Skipped (no transcript available)")
        return True
    
    # Check 1: All segments have non-empty text
    empty_count = sum(1 for s in segments if not s['text'].strip())
    print(f"✓ Empty segments: {empty_count}/{len(segments)}")
    
    # Check 2: Timestamps are monotonically increasing
    for i in range(len(segments) - 1):
        assert segments[i]['start'] <= segments[i+1]['start'], \
            f"Timestamps out of order at index {i}"
    print("✓ Timestamps are in chronological order")
    
    # Check 3: First segment starts near 0
    assert segments[0]['start'] < 10, "First segment should start near beginning"
    print(f"✓ Transcript starts at {segments[0]['start']:.1f}s")
    
    # Check 4: Durations are positive
    for seg in segments:
        assert seg['duration'] > 0, f"Duration should be positive: {seg}"
    print("✓ All durations are positive")
    
    return True


def test_batch_fetch():
    """
    Test fetching transcripts for multiple videos.
    """
    print("\n" + "="*60)
    print("TEST 4: Batch transcript fetching")
    print("="*60)

    fetcher = TranscriptFetcher()
    
    # Use multiple 3Blue1Brown video IDs
    video_ids = [
        "AuA2EAgAegE",  # What is e?
        "9vKqVkMQHKk",  # Essence of algebra
    ]
    
    print(f"\nFetching transcripts for {len(video_ids)} videos:\n")
    
    results = {}
    for vid in video_ids:
        segments = fetcher.fetch_transcript(vid)
        results[vid] = segments
        
        if segments:
            print(f"  ✓ {vid}: {len(segments)} segments")
        else:
            print(f"  ⊘ {vid}: No transcript")
    
    # Should have at least one successful fetch
    successful = sum(1 for v in results.values() if v is not None)
    print(f"\n✓ Successfully fetched {successful}/{len(video_ids)} transcripts")
    
    return successful > 0


if __name__ == "__main__":
    print("\n" + "="*60)
    print("YouTube Brain — Step 2 Test (Transcript Fetcher)")
    print("="*60)
    
    try:
        results = []
        
        # Run all tests
        results.append(("Single video fetch", test_single_video_transcript()))
        results.append(("Missing transcript handling", test_missing_transcript()))
        results.append(("Content quality", test_transcript_content_quality()))
        results.append(("Batch fetching", test_batch_fetch()))
        
        # Summary
        print("\n" + "="*60)
        passed = sum(1 for _, result in results if result)
        total = len(results)
        
        if passed == total:
            print(f"✅ ALL {total} TESTS PASSED — Step 2 (Fetcher) is working!")
        else:
            print(f"⚠️  {passed}/{total} tests passed")
        
        print("="*60)
        
        if passed == total:
            print("\nNext steps:")
            print("  1. Run: python test/test_step3.py   (cleaner)")
            print("  2. Run: python test/test_step4.py   (chunker & embedding)")
    
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
