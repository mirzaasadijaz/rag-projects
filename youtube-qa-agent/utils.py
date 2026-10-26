import re

def extract_video_id(url_or_id: str) -> str:
    """Extract YouTube 11-character video ID from common URL formats or raw ID."""
    pattern = r"(?:v=|\/|youtu\.be\/|embed\/|shorts\/)([a-zA-Z0-9_-]{11})"
    match = re.search(pattern, url_or_id.strip())
    if match:
        return match.group(1)
    if len(url_or_id.strip()) == 11:
        return url_or_id.strip()
    return None