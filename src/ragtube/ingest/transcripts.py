"""Transcript fetcher: yt-dlp captions first, faster-whisper fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from yt_dlp import YoutubeDL

from ..config import Config
from . import instagram
from .chunker import Segment
from .youtube import _auth_opts, _build_url, _retry_opts, download_audio

TranscriptSource = Literal["captions", "whisper"]

log = logging.getLogger("ragtube.transcripts")

_whisper_model = None


def _load_whisper(cfg: Config):
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(
            cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
        )
    return _whisper_model


def _parse_json3(payload: dict) -> list[Segment]:
    segments: list[Segment] = []
    for ev in payload.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).strip()
        if not text:
            continue
        start_ms = ev.get("tStartMs") or 0
        dur_ms = ev.get("dDurationMs") or 0
        start_s = start_ms / 1000.0
        end_s = (start_ms + dur_ms) / 1000.0
        segments.append(Segment(start_s=start_s, end_s=end_s, text=text))
    return segments


def _cleanup_caption_files(cache_dir: Path, video_id: str) -> None:
    """Remove any leftover caption files for this video id (best effort)."""
    for stale in cache_dir.glob(f"{video_id}.*.json3"):
        try:
            stale.unlink()
        except OSError as e:
            log.debug("Could not remove stale caption file %s: %s", stale, e)


def _try_fetch_captions(
    video_id: str, cfg: Config
) -> list[Segment] | None:
    """Fetch captions via yt-dlp's subtitle download path.

    We can't fetch the json3 caption URL ourselves with `urllib`: YouTube's
    `timedtext` endpoint rate-limits unauthenticated requests (HTTP 429),
    even when yt-dlp's `extract_info` for the same video succeeds. Routing
    the actual caption download through yt-dlp uses the same cookies +
    retry + impersonation path that already works for metadata.
    """
    cache_dir = cfg.audio_cache_dir  # reused; small JSON files alongside audio cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_caption_files(cache_dir, video_id)

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": list(cfg.transcript_languages),
        "subtitlesformat": "json3",
        "outtmpl": str(cache_dir / "%(id)s.%(ext)s"),
        "ignore_no_formats_error": True,
        **_retry_opts(),
        **_auth_opts(cfg),
    }
    try:
        with YoutubeDL(opts) as ydl:
            ydl.download([_build_url(video_id)])
    except Exception as e:
        log.warning("yt-dlp captions download failed (%s): %s", video_id, e)
        _cleanup_caption_files(cache_dir, video_id)
        return None

    # Pick the highest-priority language file actually written.
    chosen: Path | None = None
    for lang in cfg.transcript_languages:
        candidate = cache_dir / f"{video_id}.{lang}.json3"
        if candidate.exists():
            chosen = candidate
            break

    if chosen is None:
        _cleanup_caption_files(cache_dir, video_id)
        return None

    try:
        payload = json.loads(chosen.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        log.warning("Caption parse failed (%s): %s", video_id, e)
        return None
    finally:
        _cleanup_caption_files(cache_dir, video_id)

    segments = _parse_json3(payload)
    return segments or None


def _transcribe_with_whisper(audio_path: Path, cfg: Config) -> list[Segment]:
    model = _load_whisper(cfg)
    # VAD skips music-only stretches, where Whisper otherwise hallucinates text
    # (a no-speech reel came back as "3…4…5…"); clear speech is unaffected.
    segments_iter, _info = model.transcribe(
        str(audio_path), beam_size=5, vad_filter=True
    )
    segments: list[Segment] = []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        segments.append(Segment(start_s=seg.start, end_s=seg.end, text=text))
    return segments


def fetch_transcript(
    video_id: str, cfg: Config
) -> tuple[list[Segment], TranscriptSource]:
    """Return (segments, source). Captions if available, else Whisper transcription."""
    # Reels have no caption tracks; asking would just spend an Instagram request.
    captions = (
        None if video_id.startswith(instagram.PREFIX) else _try_fetch_captions(video_id, cfg)
    )
    if captions:
        return captions, "captions"

    audio_path = download_audio(video_id, cfg.audio_cache_dir, cfg)
    try:
        segments = _transcribe_with_whisper(audio_path, cfg)
    finally:
        try:
            audio_path.unlink(missing_ok=True)
        except OSError as e:
            log.debug("Could not remove temp audio %s: %s", audio_path, e)
    return segments, "whisper"
