"""Helpers for parsing user input."""

import re
from urllib.parse import parse_qs, urlparse

_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_VIDEO_PATHS = {"embed", "shorts", "live", "v"}


def extract_video_id(url_or_id: str) -> str | None:
    """Return the 11-character video ID from a YouTube URL or a raw ID.

    Returns ``None`` when the input is not a YouTube video URL or a valid ID.
    """
    value = url_or_id.strip()
    if _VIDEO_ID.fullmatch(value):
        return value

    try:
        url = urlparse(value if "://" in value else f"https://{value}")
        host = (url.hostname or "").removeprefix("www.").removeprefix("m.")
    except ValueError:
        return None

    parts = [part for part in url.path.split("/") if part]
    candidate = ""
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif host in {"youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parts == ["watch"]:
            candidate = parse_qs(url.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in _VIDEO_PATHS:
            candidate = parts[1]
    return candidate if _VIDEO_ID.fullmatch(candidate) else None
