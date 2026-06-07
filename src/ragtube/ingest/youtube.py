"""yt-dlp wrapper: URL classification, video ID expansion, metadata + audio fetch."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from yt_dlp import YoutubeDL

from ..config import Config, load_config


@dataclass(frozen=True)
class VideoMeta:
    id: str
    url: str
    title: str
    channel: str
    channel_id: str | None
    published_at: str | None
    duration_s: int | None


@dataclass(frozen=True)
class ChannelEntry:
    """A flat-extracted channel/playlist entry — id + display fields, no transcript."""

    id: str
    title: str
    duration_s: int | None
    channel: str | None


@dataclass(frozen=True)
class SearchResult:
    """A YouTube search hit — discovery candidate, not yet ingested."""

    id: str
    url: str
    title: str
    channel: str | None
    duration_s: int | None


_WATCH_URL_TEMPLATE = "https://www.youtube.com/watch?v={video_id}"


def _build_url(video_id: str) -> str:
    return _WATCH_URL_TEMPLATE.format(video_id=video_id)


def _ensure_ffmpeg() -> None:
    """Preflight: ffmpeg + ffprobe must be on PATH for audio/frame extraction.

    yt-dlp's FFmpegExtractAudio postprocessor (and frame extraction) shell out
    to ffmpeg; without this guard a missing binary surfaces as an opaque
    postprocessor traceback instead of an actionable message.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. Install with: brew install ffmpeg"
        )
    if shutil.which("ffprobe") is None:
        raise RuntimeError(
            "ffprobe is not installed or not on PATH. Install with: brew install ffmpeg"
        )


def _auth_opts(cfg: Config) -> dict:
    """Return yt-dlp options for cookie-based auth, if configured.

    YouTube increasingly blocks unauthenticated requests with a "Sign in to
    confirm you're not a bot" challenge. Setting RAGTUBE_YT_COOKIES_BROWSER (or
    RAGTUBE_YT_COOKIES_FILE) lets yt-dlp use the user's already-logged-in session.
    """
    opts: dict = {}
    if cfg.yt_cookies_browser:
        opts["cookiesfrombrowser"] = (cfg.yt_cookies_browser,)
    if cfg.yt_cookies_file:
        opts["cookiefile"] = cfg.yt_cookies_file
    return opts


def _retry_opts() -> dict:
    """yt-dlp options for resilient 429/transient-error handling.

    Bulk ingestion (e.g. via `pick`) easily trips YouTube's per-IP rate limit
    even with cookies. These options enable bounded exponential backoff and
    jittered inter-request sleeps so 429s recover instead of failing the video.
    """
    return {
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "sleep_interval_requests": 1,
        "sleep_interval": 1,
        "max_sleep_interval": 10,
        "retry_sleep_functions": {
            "http": lambda n: min(2**n, 30),
            "fragment": lambda n: min(2**n, 30),
        },
    }


def _flat_extract(url: str, cfg: Config) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
        "ignore_no_formats_error": True,
        **_auth_opts(cfg),
    }
    with YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def _entry_to_channel_entry(entry: dict) -> ChannelEntry | None:
    if not entry or not entry.get("id"):
        return None
    duration = entry.get("duration")
    return ChannelEntry(
        id=entry["id"],
        title=entry.get("title") or entry["id"],
        duration_s=int(duration) if duration is not None else None,
        channel=entry.get("channel") or entry.get("uploader"),
    )


def _entries_from_info(info: dict) -> list[ChannelEntry]:
    """Walk a flat-extract playlist/multi_video result into a deduped entry list."""
    raw: list[ChannelEntry] = []
    for entry in info.get("entries") or []:
        if not entry:
            continue
        if entry.get("_type") == "playlist":
            # Channel URLs nest tabs (Videos / Shorts / Live) as sub-playlists.
            for sub in entry.get("entries") or []:
                ce = _entry_to_channel_entry(sub or {})
                if ce is not None:
                    raw.append(ce)
        else:
            ce = _entry_to_channel_entry(entry)
            if ce is not None:
                raw.append(ce)

    seen: set[str] = set()
    unique: list[ChannelEntry] = []
    for ce in raw:
        if ce.id not in seen:
            seen.add(ce.id)
            unique.append(ce)
    return unique


def list_channel_entries(
    url: str,
    cfg: Config | None = None,
    limit: int | None = None,
) -> tuple[str, list[ChannelEntry]]:
    """Return (source_title, entries) for a channel or playlist URL.

    `source_title` is the channel name or playlist title.
    `entries` preserves yt-dlp order (channels: newest first), deduped by id.
    `limit=None` means no cap. Raises ValueError if the URL is a single video.
    """
    cfg = cfg or load_config()
    info = _flat_extract(url, cfg)
    if not info:
        return "", []

    if info.get("_type") not in ("playlist", "multi_video"):
        raise ValueError(
            "URL resolves to a single video, not a channel or playlist. "
            "Use the `ingest` command for single videos."
        )

    source_title = (
        info.get("channel") or info.get("uploader") or info.get("title") or url
    )
    entries = _entries_from_info(info)
    if limit is not None and limit > 0:
        entries = entries[:limit]
    return source_title, entries


def expand_url_to_video_ids(url: str, cfg: Config | None = None) -> list[str]:
    """Expand a channel/playlist/video URL into a list of video IDs.

    For a single video URL, returns [video_id].
    For a playlist or channel URL, returns the contained video IDs in order.
    """
    cfg = cfg or load_config()
    info = _flat_extract(url, cfg)
    if not info:
        return []
    if info.get("_type") in ("playlist", "multi_video"):
        return [e.id for e in _entries_from_info(info)]
    if info.get("id"):
        return [info["id"]]
    return []


_MAX_SEARCH_RESULTS = 50


def search_videos(
    query: str, cfg: Config | None = None, limit: int = 15
) -> list[SearchResult]:
    """Search YouTube for videos matching `query` WITHOUT ingesting them.

    Uses yt-dlp's `ytsearchN:` provider with flat extraction (no per-video
    round-trips), returning up to `limit` results in YouTube's relevance order,
    deduped by id. A discovery aid: surface candidates the user can then add via
    the ingest path.
    """
    cfg = cfg or load_config()
    # Clamp BOTH ends: limit is LLM-chosen and gets interpolated into the yt-dlp
    # `ytsearchN:` provider, so an unbounded N would drive a long, rate-limit-
    # prone YouTube scrape. 50 is ample for a discovery candidate list.
    limit = max(1, min(limit, _MAX_SEARCH_RESULTS))
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": True,
        "ignore_no_formats_error": True,
        **_auth_opts(cfg),
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)

    results: list[SearchResult] = []
    seen: set[str] = set()
    for entry in (info or {}).get("entries") or []:
        if not entry or not entry.get("id") or entry["id"] in seen:
            continue
        seen.add(entry["id"])
        duration = entry.get("duration")
        results.append(
            SearchResult(
                id=entry["id"],
                url=entry.get("url")
                or entry.get("webpage_url")
                or _build_url(entry["id"]),
                title=entry.get("title") or entry["id"],
                channel=entry.get("channel") or entry.get("uploader"),
                duration_s=int(duration) if duration is not None else None,
            )
        )
    return results


def fetch_video_metadata(video_id: str, cfg: Config | None = None) -> VideoMeta:
    cfg = cfg or load_config()
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignore_no_formats_error": True,
        **_retry_opts(),
        **_auth_opts(cfg),
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(_build_url(video_id), download=False)
    return VideoMeta(
        id=info["id"],
        url=info.get("webpage_url") or _build_url(info["id"]),
        title=info.get("title") or info["id"],
        channel=info.get("channel") or info.get("uploader") or "Unknown",
        channel_id=info.get("channel_id"),
        published_at=info.get("upload_date"),
        duration_s=int(info["duration"]) if info.get("duration") else None,
    )


def download_audio(
    video_id: str, dest_dir: Path, cfg: Config | None = None
) -> Path:
    """Download bestaudio for the video into dest_dir. Returns the file path."""
    cfg = cfg or load_config()
    _ensure_ffmpeg()
    dest_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(dest_dir / f"{video_id}.%(ext)s")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "0",
            }
        ],
        **_retry_opts(),
        **_auth_opts(cfg),
    }
    with YoutubeDL(opts) as ydl:
        ydl.download([_build_url(video_id)])
    audio_path = dest_dir / f"{video_id}.mp3"
    if not audio_path.exists():
        raise RuntimeError(f"Audio download failed for {video_id}")
    return audio_path
