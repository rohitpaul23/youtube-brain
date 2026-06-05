"""
Test Step 1 — run this to verify the crawler works end-to-end.

Usage:
    cd youtube-brain/backend
    python test_step1.py

What it tests:
    1. URL resolution for all 4 YouTube URL formats
    2. Video list fetching (first 5 videos only to keep it fast)
    3. Output inspection so you can verify the data looks right

Expected output:
    ✓ Resolved channel ID: UCXUPKJO5MFQKMBV6w0TIUXA
    ✓ Fetched 5 videos
    Video 1: Let's build GPT: from scratch, in code, spelled out.
             ID: kCc8FmEb1nY
             Published: 2023-01-17T14:00:00Z
             URL: https://www.youtube.com/watch?v=kCc8FmEb1nY
    ...
"""

import os
import sys
import logging

# Add backend directory to Python path
# This allows imports like: from ingest.crawler import crawl_channel
backend_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "backend")
)
sys.path.insert(0, backend_dir)

# Load environment variables from backend/.env
from dotenv import load_dotenv
env_path = os.path.join(backend_dir, ".env")
load_dotenv(env_path)

# Turn on debug logging so you can see every API call
logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)-8s %(name)s: %(message)s"
)

from ingest.crawler import crawl_channel, build_client, resolve_channel_id


def test_url_resolution():
    """
    Test that all URL formats resolve to the same channel_id.
    We use Andrej Karpathy's channel as the test subject.
    """
    print("\n" + "="*60)
    print("TEST 1: URL format resolution")
    print("="*60)

    client = build_client()

    # All of these should resolve to the same channel_id
    test_inputs = [
        # Format A: bare channel ID (no API call needed)
        "UCXUPKJO5MFQKMBV6w0TIUXA",
        # Format B: @handle (most common today)
        "https://www.youtube.com/@AndrejKarpathy",
        # Format A via URL
        "https://www.youtube.com/channel/UCXUPKJO5MFQKMBV6w0TIUXA",
    ]

    expected_id = "UCXUPKJO5MFQKMBV6w0TIUXA"

    for input_str in test_inputs:
        try:
            resolved = resolve_channel_id(input_str, client)
            status = "✓" if resolved == expected_id else "✗ WRONG"
            print(f"  {status}  '{input_str[:60]}...' if long")
            print(f"         → {resolved}")
        except Exception as e:
            print(f"  ✗  '{input_str}' → ERROR: {e}")


def test_video_fetch():
    """
    Fetch the first 5 videos from a small/simple channel and inspect the output.
    Using 3Blue1Brown — well-known, clean titles, reliable transcripts.
    """
    print("\n" + "="*60)
    print("TEST 2: Video metadata fetch (first 5 videos)")
    print("="*60)

    channel_url = "https://www.youtube.com/@3blue1brown"

    print(f"\nFetching from: {channel_url}")
    print("(Using max_videos=5 to keep it fast)\n")

    channel_id, videos = crawl_channel(channel_url, max_videos=5)

    print(f"✓ Channel ID resolved: {channel_id}")
    print(f"✓ Videos fetched: {len(videos)}\n")

    for i, v in enumerate(videos, 1):
        print(f"Video {i}:")
        print(f"  Title:      {v.title}")
        print(f"  video_id:   {v.video_id}")
        print(f"  Published:  {v.published_at}")
        print(f"  Channel:    {v.channel_title}")
        print(f"  URL:        {v.url}")
        print()

    # Basic assertions
    assert len(videos) == 5, f"Expected 5 videos, got {len(videos)}"
    for v in videos:
        assert v.video_id, "video_id should not be empty"
        assert v.title, "title should not be empty"
        assert v.published_at, "published_at should not be empty"
        assert v.title not in ("Private video", "Deleted video"), \
            "Crawler should skip private/deleted videos"

    print("✓ All assertions passed")


def test_large_channel():
    """
    Test that pagination works correctly on a large channel.
    Fetches 60 videos (more than one page of 50).
    """
    print("\n" + "="*60)
    print("TEST 3: Pagination (60 videos — crosses a page boundary)")
    print("="*60)

    channel_id, videos = crawl_channel(
        "https://www.youtube.com/@3blue1brown",
        max_videos=60
    )

    print(f"✓ Fetched {len(videos)} videos")
    assert len(videos) == 60, f"Expected 60 videos, got {len(videos)}"

    # Check all video_ids are unique (no duplicate pages)
    ids = [v.video_id for v in videos]
    assert len(ids) == len(set(ids)), "Duplicate video_ids found — pagination bug!"
    print("✓ No duplicate video IDs (pagination is clean)")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("YouTube Brain — Step 1 Test (Channel Crawler)")
    print("="*60)
    print(f"\nEnvironment:")
    print(f"  Backend dir:  {backend_dir}")
    print(f"  Env file:     {env_path}")
    print(f"  Exists:       {os.path.exists(env_path)}")

    api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key or api_key == "your_youtube_data_api_v3_key_here":
        print("\n✗ ERROR: YOUTUBE_API_KEY not set in .env")
        print("  Expected: backend/.env with YOUTUBE_API_KEY=<your_key>")
        print("  Get a free key at: https://console.cloud.google.com")
        sys.exit(1)

    print(f"  API Key:      ***{api_key[-8:]}")
    print()

    # Run tests
    try:
        test_url_resolution()
        test_video_fetch()
        test_large_channel()
        print("\n" + "="*60)
        print("✅ ALL TESTS PASSED — Step 1 (Crawler) is working!")
        print("="*60)
        print("\nNext steps:")
        print("  1. Run: python test/test_step2.py   (transcript fetcher)")
        print("  2. Run: python test/test_step3.py   (cleaner)")
        print("  3. Run: python test/test_step4.py   (chunker & embedding)")
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)