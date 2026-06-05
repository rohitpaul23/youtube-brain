"""
Step 1 — Channel crawler
========================
Responsibility: take any YouTube channel URL the user might paste, resolve it
to a channel_id, then page through the uploads playlist to return every video's
metadata (id, title, published_at).

Why this is its own module:
  - URL resolution is fiddly and changes when YouTube changes their URL formats
  - Keeping it isolated means Step 2 (fetcher) never needs to know about URLs
  - Easy to test independently

Concept refresher (Chapter 2 → Ch 5):
  The video list produced here is the starting point of the offline pipeline.
  Every video_id becomes transcript segments, which become chunks, which become
  vectors. If the crawler misses videos, those topics are silently absent from
  the index — so completeness matters.
"""

import os
import re
import logging
from dataclasses import dataclass

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

logger = logging.getLogger(__name__)


# ─── Data model ──────────────────────────────────────────────────────────────

@dataclass
class VideoMeta:
    """Metadata for a single YouTube video. Immutable value object."""
    video_id: str
    title: str
    published_at: str       # ISO 8601, e.g. "2023-01-17T14:00:00Z"
    channel_id: str
    channel_title: str

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


# ─── URL → channel_id resolution ─────────────────────────────────────────────

# YouTube channel URLs come in multiple formats. We handle all of them.
#
# Format A: /channel/{channel_id}   — the internal ID, starts with "UC"
#   https://www.youtube.com/channel/UCXUPKJO5MFQKMBV6w0TIUXA
#
# Format B: /@{handle}             — new-style @handle (most common today)
#   https://www.youtube.com/@AndrejKarpathy
#
# Format C: /c/{custom_name}        — legacy custom URLs
#   https://www.youtube.com/c/3blue1brown
#
# Format D: /user/{username}        — very old format
#   https://www.youtube.com/user/3blue1brown
#
# Formats B, C, D all require an API call to resolve to a channel_id.
# Format A is directly usable.

_CHANNEL_ID_RE  = re.compile(r"youtube\.com/channel/(UC[\w-]{22})")
_HANDLE_RE      = re.compile(r"youtube\.com/@([\w.-]+)")
_CUSTOM_RE      = re.compile(r"youtube\.com/c/([\w.-]+)")
_USER_RE        = re.compile(r"youtube\.com/user/([\w.-]+)")


def resolve_channel_id(url_or_id: str, youtube_client) -> str:
    """
    Given any channel URL, @handle, or bare channel_id, returns the
    canonical channel_id (starts with 'UC', 24 chars).

    Args:
        url_or_id:      whatever the user pasted
        youtube_client: built googleapiclient resource (from build_client())

    Returns:
        str: channel_id like "UCXUPKJO5MFQKMBV6w0TIUXA"

    Raises:
        ValueError: if the URL format is unrecognised or the API returns nothing
    """
    raw = url_or_id.strip()

    # Case 1: bare channel_id already
    if re.fullmatch(r"UC[\w-]{22}", raw):
        logger.debug("Input is already a channel_id: %s", raw)
        return raw

    # Case 2: /channel/{id} URL — extract directly, no API call needed
    m = _CHANNEL_ID_RE.search(raw)
    if m:
        logger.debug("Extracted channel_id from /channel/ URL: %s", m.group(1))
        return m.group(1)

    # Cases 3, 4, 5: need an API call to resolve handle/custom/username → id
    #
    # The YouTube Data API endpoint for this is:
    #   channels.list(part="id", forHandle=...) — for @handles
    #   channels.list(part="id", forUsername=...) — for /user/ URLs
    #   search.list(part="snippet", type="channel", q=...) — fallback
    #
    # WHY not just use search() for everything?
    #   search() costs 100 quota units per call vs 1 for channels.list.
    #   At 10,000 free units/day, search() would eat 1% of your daily budget
    #   on every single lookup. We only fall back to search when needed.

    handle_m = _HANDLE_RE.search(raw)
    if handle_m:
        handle = handle_m.group(1)
        logger.debug("Resolving @handle: %s", handle)
        return _resolve_by_handle(handle, youtube_client)

    custom_m = _CUSTOM_RE.search(raw)
    if custom_m:
        name = custom_m.group(1)
        logger.debug("Resolving /c/ custom URL: %s", name)
        # Try forUsername first (same quota cost), fallback to search
        try:
            return _resolve_by_username(name, youtube_client)
        except ValueError:
            return _resolve_by_search(name, youtube_client)

    user_m = _USER_RE.search(raw)
    if user_m:
        username = user_m.group(1)
        logger.debug("Resolving /user/ URL: %s", username)
        return _resolve_by_username(username, youtube_client)

    raise ValueError(
        f"Cannot parse YouTube channel from: '{raw}'\n"
        "Expected formats:\n"
        "  https://www.youtube.com/@ChannelHandle\n"
        "  https://www.youtube.com/channel/UCxxxxxxx\n"
        "  https://www.youtube.com/c/CustomName\n"
        "  UC... (bare channel ID)"
    )


def _resolve_by_handle(handle: str, yt) -> str:
    """Resolve a @handle using channels.list(forHandle=...). Costs 1 quota unit."""
    resp = yt.channels().list(part="id", forHandle=handle).execute()
    items = resp.get("items", [])
    if not items:
        raise ValueError(f"No channel found for handle: @{handle}")
    return items[0]["id"]


def _resolve_by_username(username: str, yt) -> str:
    """Resolve a legacy username using channels.list(forUsername=...). Costs 1 unit."""
    resp = yt.channels().list(part="id", forUsername=username).execute()
    items = resp.get("items", [])
    if not items:
        raise ValueError(f"No channel found for username: {username}")
    return items[0]["id"]


def _resolve_by_search(query: str, yt) -> str:
    """
    Last-resort: search for the channel by name.
    Costs 100 quota units — use sparingly.
    """
    logger.warning("Falling back to search for channel '%s' (costs 100 quota units)", query)
    resp = yt.search().list(
        part="snippet",
        type="channel",
        q=query,
        maxResults=1
    ).execute()
    items = resp.get("items", [])
    if not items:
        raise ValueError(f"Search found no channel for: {query}")
    return items[0]["snippet"]["channelId"]


# ─── Channel → video list ─────────────────────────────────────────────────────

def get_channel_videos(
    channel_id: str,
    youtube_client,
    max_videos: int = 200,
) -> list[VideoMeta]:
    """
    Fetch up to `max_videos` videos from a channel's uploads playlist.

    Why the uploads playlist approach?
      YouTube channels have a special system playlist called "uploads" that
      contains every public video the channel has ever uploaded, in reverse
      chronological order. The playlist ID is derived from the channel_id:
      replace the leading 'UC' with 'UU'.

      Alternative: channels.search(type=video, channelId=...) but that costs
      100 quota units per page vs 1 unit for playlistItems.list. For a channel
      with 500 videos (10 pages), that's 1000 vs 10 units.

    Args:
        channel_id:     "UCXUPKJO5MFQKMBV6w0TIUXA"
        youtube_client: googleapiclient resource
        max_videos:     hard cap — stops after this many regardless of channel size

    Returns:
        List[VideoMeta] newest-first (YouTube's default playlist order)
    """
    # Derive uploads playlist ID from channel ID
    # YouTube guarantees: if channel_id = "UC" + suffix, then
    # uploads_playlist_id = "UU" + suffix
    uploads_playlist_id = "UU" + channel_id[2:]
    logger.info(
        "Fetching videos from channel %s (playlist %s), max=%d",
        channel_id, uploads_playlist_id, max_videos
    )

    # Fetch channel title separately (one call, used for VideoMeta)
    channel_title = _get_channel_title(channel_id, youtube_client)

    videos: list[VideoMeta] = []
    next_page_token = None

    while len(videos) < max_videos:
        # How many to request in this page?
        # YouTube max per page is 50. Request exactly what we still need,
        # capped at 50. This avoids over-fetching on small channels.
        remaining = max_videos - len(videos)
        page_size = min(50, remaining)

        try:
            response = youtube_client.playlistItems().list(
                part="snippet",
                playlistId=uploads_playlist_id,
                maxResults=page_size,
                pageToken=next_page_token,
            ).execute()
        except HttpError as e:
            # 404 here usually means the channel has no public uploads
            if e.resp.status == 404:
                logger.warning("Uploads playlist not found for channel %s", channel_id)
                break
            raise

        for item in response.get("items", []):
            snippet = item["snippet"]

            # Skip deleted/private videos — their resourceId is still in the
            # playlist but the title will be "Private video" or "Deleted video"
            title = snippet.get("title", "")
            if title in ("Private video", "Deleted video", ""):
                continue

            # resourceId contains the actual video_id
            resource = snippet.get("resourceId", {})
            if resource.get("kind") != "youtube#video":
                continue

            videos.append(VideoMeta(
                video_id=resource["videoId"],
                title=title,
                published_at=snippet.get("publishedAt", ""),
                channel_id=channel_id,
                channel_title=channel_title,
            ))

        # Check if there are more pages
        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break   # Reached the end of the playlist

        logger.debug("Fetched %d videos so far, continuing to next page...", len(videos))

    logger.info("Finished: %d videos fetched for channel %s", len(videos), channel_id)
    return videos


def _get_channel_title(channel_id: str, yt) -> str:
    """Fetch the channel's display title. Costs 1 quota unit."""
    try:
        resp = yt.channels().list(part="snippet", id=channel_id).execute()
        items = resp.get("items", [])
        if items:
            return items[0]["snippet"]["title"]
    except HttpError:
        pass
    return channel_id   # fallback: use channel_id as title


# ─── Client factory ───────────────────────────────────────────────────────────

def build_client(api_key: str | None = None):
    """
    Build and return a YouTube Data API v3 client.

    Args:
        api_key: YouTube Data API key. If None, reads from YOUTUBE_API_KEY env var.

    Returns:
        googleapiclient Resource object

    Getting a free API key (takes 5 minutes):
    1. Go to https://console.cloud.google.com
    2. Create a new project
    3. Enable "YouTube Data API v3"
    4. Create credentials → API key
    5. Copy key to your .env as YOUTUBE_API_KEY=...
    """
    key = api_key or os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise ValueError(
            "YouTube API key required. Set YOUTUBE_API_KEY in your .env file.\n"
            "Get a free key at: https://console.cloud.google.com\n"
            "(Enable 'YouTube Data API v3', then Credentials → API key)"
        )
    return build("youtube", "v3", developerKey=key, cache_discovery=False)


# ─── Convenience entry point ──────────────────────────────────────────────────

def crawl_channel(
    url_or_id: str,
    max_videos: int = 200,
    api_key: str | None = None,
) -> tuple[str, list[VideoMeta]]:
    """
    High-level convenience function used by the FastAPI endpoint.
    Builds the client, resolves the URL, fetches videos.

    Returns:
        (channel_id, list[VideoMeta])

    Example:
        channel_id, videos = crawl_channel("https://www.youtube.com/@AndrejKarpathy")
        print(f"Found {len(videos)} videos")
        print(videos[0])
    """
    client = build_client(api_key)
    channel_id = resolve_channel_id(url_or_id, client)
    videos = get_channel_videos(channel_id, client, max_videos=max_videos)
    return channel_id, videos