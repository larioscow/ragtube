"""Key-frame extraction from YouTube videos.

Single public entry point: `extract_frames(video_id, cfg) -> list[FrameRecord]`.
Caller owns DB writes. Errors surface as FrameExtractionError so the pipeline
can record a per-video frame failure without losing the transcript ingest.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from yt_dlp import YoutubeDL

from ..config import Config, load_config
from .youtube import _auth_opts, _build_url, _ensure_ffmpeg, _retry_opts

log = logging.getLogger("ragtube.frames")

_PTS_TIME_RE = re.compile(r"pts_time:(\d+\.?\d*)")

# Bound ffmpeg/ffprobe so a wedged subprocess can't hang ingest forever. A
# timeout raises TimeoutExpired, which extract_frames turns into a
# FrameExtractionError (frames fail; transcript ingest is unaffected). The
# scene-change pass decodes the whole (capped-height) video, so it gets a much
# larger budget than the metadata probe / single-frame extract.
_FFPROBE_TIMEOUT_S = 120
_FFMPEG_SCENE_TIMEOUT_S = 1800
_FFMPEG_FRAME_TIMEOUT_S = 120


class FrameExtractionError(RuntimeError):
    """Raised when frame extraction fails for a video."""


@dataclass(frozen=True)
class FrameRecord:
    timestamp_s: float
    path: Path


def _cleanup_video_artifacts(cache_dir: Path, video_id: str) -> None:
    """Remove all `{video_id}_video.*` download remnants (best effort).

    Covers the resolved file plus `.part`/`.ytdl`/partial merge fragments left
    behind when a download raises before producing a final file. The glob is
    scoped to the per-video prefix so unrelated cache files are never touched.
    """
    for stale in cache_dir.glob(f"{video_id}_video.*"):
        try:
            stale.unlink()
        except OSError as e:
            log.debug("Could not remove stale artifact %s: %s", stale, e)


def _download_video(video_id: str, dest_dir: Path, cfg: Config) -> Path:
    """Download capped-height video stream. Returns the file path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(dest_dir / f"{video_id}_video.%(ext)s")
    height = cfg.frames_max_height
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,  # stdout is the MCP channel; see download_audio
        "format": (
            f"best[height<={height}][ext=mp4]/best[height<={height}]/"
            f"bestvideo[height<={height}]+bestaudio/best"
        ),
        "outtmpl": outtmpl,
        "noplaylist": True,
        "merge_output_format": "mp4",
        **_retry_opts(),
        **_auth_opts(cfg),
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(_build_url(video_id), download=True)
    expected_path = Path(ydl.prepare_filename(info))
    if expected_path.exists():
        return expected_path
    # Merged outputs may land at .mp4 even when prepare_filename used the source ext.
    for candidate in dest_dir.glob(f"{video_id}_video.*"):
        if candidate.is_file() and candidate.suffix not in {".part", ".ytdl"}:
            return candidate
    raise FrameExtractionError(
        f"yt-dlp finished but no video file was found for {video_id}"
    )


def _probe_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT_S
    )
    if proc.returncode != 0:
        raise FrameExtractionError(f"ffprobe failed: {proc.stderr[-200:]}")
    try:
        return float(proc.stdout.strip())
    except ValueError as e:
        raise FrameExtractionError(
            f"ffprobe returned non-numeric duration: {proc.stdout!r}"
        ) from e


def _detect_scene_changes(
    video_path: Path, scene_threshold: float
) -> list[float]:
    """One-pass scene-change detection. Returns timestamps (seconds) of detected cuts."""
    cmd = [
        "ffmpeg",
        "-hide_banner", "-nostats",
        "-i", str(video_path),
        "-vf", f"select='gt(scene,{scene_threshold})',showinfo",
        "-f", "null", "-",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=_FFMPEG_SCENE_TIMEOUT_S
    )
    if proc.returncode != 0:
        raise FrameExtractionError(
            f"ffmpeg scene-change pass failed: {proc.stderr[-400:]}"
        )
    return [float(m.group(1)) for m in _PTS_TIME_RE.finditer(proc.stderr)]


def _shape_timestamps(
    detected: list[float],
    *,
    duration_s: float,
    max_per_min: float,
    min_gap_s: float,
) -> list[float]:
    """Apply rate cap (uniform downsample) and gap floor (midpoint fillers)."""
    if duration_s <= 0:
        return []

    minutes = max(duration_s / 60.0, 1.0 / 60.0)
    cap = max(int(round(max_per_min * minutes)), 1)

    if len(detected) > cap:
        step = len(detected) / cap
        kept = [detected[min(int(i * step), len(detected) - 1)] for i in range(cap)]
    else:
        kept = list(detected)

    kept = sorted(t for t in kept if 0 <= t <= duration_s)

    # Insert midpoint fillers for gaps > min_gap_s (including head/tail).
    augmented: list[float] = []
    prev = 0.0
    for t in kept + [duration_s]:
        gap = t - prev
        if gap > min_gap_s:
            fillers = int(gap // min_gap_s)
            for i in range(1, fillers + 1):
                augmented.append(prev + gap * i / (fillers + 1))
        if t < duration_s:
            augmented.append(t)
        prev = t

    augmented.sort()
    deduped: list[float] = []
    for t in augmented:
        if deduped and (t - deduped[-1]) < 1.0:
            continue
        deduped.append(t)
    return deduped


def _extract_single_frame(
    video_path: Path, timestamp_s: float, out_path: Path, *,
    max_height: int, jpeg_quality: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error", "-nostats", "-y",
        "-ss", f"{timestamp_s:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", f"scale=-2:'min({max_height},ih)'",
        "-q:v", str(jpeg_quality),
        str(out_path),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=_FFMPEG_FRAME_TIMEOUT_S
    )
    if proc.returncode != 0:
        raise FrameExtractionError(
            f"ffmpeg frame extract at t={timestamp_s:.2f} failed: {proc.stderr[-200:]}"
        )


def extract_frames(
    video_id: str, cfg: Config | None = None
) -> list[FrameRecord]:
    """Download video, detect+shape key timestamps, render JPEGs.

    Cleans up the temp video and any partial output directory on failure.
    """
    cfg = cfg or load_config()
    try:
        _ensure_ffmpeg()
    except RuntimeError as e:
        raise FrameExtractionError(str(e)) from e

    out_dir = cfg.frames_dir / video_id
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)

    tmp_video: Path | None = None
    try:
        log.info("Downloading video stream for %s", video_id)
        tmp_video = _download_video(video_id, cfg.audio_cache_dir, cfg)
        duration = _probe_duration(tmp_video)
        detected = _detect_scene_changes(tmp_video, cfg.frames_scene_threshold)
        log.info(
            "Scene detection for %s: %d candidates over %.1fs",
            video_id, len(detected), duration,
        )
        timestamps = _shape_timestamps(
            detected,
            duration_s=duration,
            max_per_min=cfg.frames_max_per_min,
            min_gap_s=cfg.frames_min_gap_s,
        )
        if not timestamps:
            raise FrameExtractionError(
                f"No frames selected for {video_id} after shaping"
            )

        records: list[FrameRecord] = []
        for idx, t in enumerate(timestamps, start=1):
            out_path = out_dir / f"{idx:04d}.jpg"
            _extract_single_frame(
                tmp_video, t, out_path,
                max_height=cfg.frames_max_height,
                jpeg_quality=cfg.frames_jpeg_quality,
            )
            records.append(FrameRecord(timestamp_s=t, path=out_path))
        log.info("Extracted %d frames for %s", len(records), video_id)
        return records
    except FrameExtractionError:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise FrameExtractionError(str(e)) from e
    finally:
        # Remove the resolved temp video plus any leftover download artifacts
        # (.part/.ytdl/partial merges) so failure paths don't accumulate
        # remnants in the shared audio cache across bulk --with-frames runs.
        _cleanup_video_artifacts(cfg.audio_cache_dir, video_id)
