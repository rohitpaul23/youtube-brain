"""
Ingest module for fetching and processing YouTube transcripts.

Pipeline:
1. crawler.py - Fetch video metadata from YouTube channel
2. fetcher.py - Fetch transcripts for each video
3. cleaner.py - Clean and normalize transcript text
4. chunker.py - Split into semantic chunks with timestamps
"""
