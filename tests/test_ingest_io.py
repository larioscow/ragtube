"""Regression tests for ingest I/O bugs (ffmpeg preflight, frame cleanup, retries).

Covers three confirmed findings:

  download_audio must run an ffmpeg preflight before yt-dlp's audio
      postprocessor, surfacing a clear "brew install ffmpeg" message instead
      of an opaque postprocessor traceback on an ffmpeg-less host.
  extract_frames must sweep leftover `{id}_video.*` artifacts (incl.
      `.part`/`.ytdl`) from the shared audio cache even when the download
      raises before producing a final file.
  fetch_video_metadata must spread _retry_opts() so the metadata step
      has the same 429 resilience as download_audio / caption fetch.

All tests use tmp paths and never touch the network or the real ./data dir.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ragtube.config import Config
from ragtube.ingest import frames as frames_mod
from ragtube.ingest import youtube as youtube_mod


def _cfg(tmp_path: Path) -> Config:
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    audio_cache_dir = data_dir / "audio_cache"
    audio_cache_dir.mkdir(exist_ok=True)
    return Config(
        project_root=tmp_path,
        data_dir=data_dir,
        db_path=data_dir / "knowledge.db",
        audio_cache_dir=audio_cache_dir,
        openai_api_key="test-key",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
        embedding_batch_size=100,
        chunk_target_tokens=800,
        chunk_overlap_tokens=100,
        whisper_model="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_languages=("en",),
        yt_cookies_browser=None,
        yt_cookies_file=None,
        tag_model="gpt-4o-mini",
        tag_disabled=True,
        tag_excerpt_tokens=3000,
        ingest_delay_s=0.0,
        frames_dir=data_dir / "frames",
        frames_scene_threshold=0.3,
        frames_max_per_min=2.0,
        frames_min_gap_s=120.0,
        frames_max_height=720,
        frames_jpeg_quality=4,
        frames_per_hit=3,
    )


# -- #11: ffmpeg preflight guards the audio-download path --------------------


def test_ensure_ffmpeg_raises_clear_error_when_missing(monkeypatch):
    monkeypatch.setattr(youtube_mod.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="brew install ffmpeg"):
        youtube_mod._ensure_ffmpeg()


def test_ensure_ffmpeg_flags_missing_ffprobe(monkeypatch):
    # ffmpeg present, ffprobe absent -> still guided.
    monkeypatch.setattr(
        youtube_mod.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )
    with pytest.raises(RuntimeError, match="ffprobe is not installed"):
        youtube_mod._ensure_ffmpeg()


def test_download_audio_preflights_ffmpeg_before_download(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(youtube_mod.shutil, "which", lambda _name: None)

    # If the preflight ever fails to fire, this would be hit and the test
    # would fail with a different (non-guided) message.
    def _boom(*_a, **_k):  # pragma: no cover - must not be reached
        raise AssertionError("YoutubeDL must not be constructed without ffmpeg")

    monkeypatch.setattr(youtube_mod, "YoutubeDL", _boom)

    with pytest.raises(RuntimeError, match="brew install ffmpeg"):
        youtube_mod.download_audio("vid123", cfg.audio_cache_dir, cfg)

    # No work directory artifacts should have been created mid-flight either.
    assert list(cfg.audio_cache_dir.glob("vid123.*")) == []


# -- #12: frame-download failure leaves no `{id}_video.*` remnants ----------


def test_extract_frames_sweeps_leftover_partial_on_failure(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    video_id = "abc123"

    # Pretend ffmpeg/ffprobe exist so we reach the download step.
    monkeypatch.setattr(
        frames_mod.shutil, "which", lambda _name: "/usr/bin/" + _name
    )

    # An unrelated cache file must survive the scoped cleanup.
    bystander = cfg.audio_cache_dir / "other_video.mp4"
    bystander.write_text("keep me")

    def _fake_download(vid: str, dest_dir: Path, _cfg: Config) -> Path:
        # Simulate yt-dlp leaving a partial fragment then failing.
        (dest_dir / f"{vid}_video.mp4.part").write_text("partial")
        (dest_dir / f"{vid}_video.f137.mp4.ytdl").write_text("frag")
        raise frames_mod.FrameExtractionError("download blew up")

    monkeypatch.setattr(frames_mod, "_download_video", _fake_download)

    with pytest.raises(frames_mod.FrameExtractionError, match="download blew up"):
        frames_mod.extract_frames(video_id, cfg)

    leftovers = list(cfg.audio_cache_dir.glob(f"{video_id}_video.*"))
    assert leftovers == [], f"expected no remnants, found {leftovers}"
    # Unrelated file untouched.
    assert bystander.exists()


def test_extract_frames_missing_ffmpeg_raises_frame_error(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(frames_mod.shutil, "which", lambda _name: None)
    # The shared helper raises RuntimeError; extract_frames must adapt it to
    # its documented FrameExtractionError contract.
    with pytest.raises(frames_mod.FrameExtractionError, match="brew install ffmpeg"):
        frames_mod.extract_frames("vid", cfg)


# -- #13: fetch_video_metadata spreads retry options ------------------------


def test_fetch_video_metadata_includes_retry_opts(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    captured: dict = {}

    class _FakeYDL:
        def __init__(self, opts):
            captured.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, _url, download=False):
            return {
                "id": "vid123",
                "title": "Title",
                "channel": "Chan",
                "duration": 60,
            }

    monkeypatch.setattr(youtube_mod, "YoutubeDL", _FakeYDL)

    youtube_mod.fetch_video_metadata("vid123", cfg)

    retry_keys = youtube_mod._retry_opts().keys()
    for key in retry_keys:
        assert key in captured, f"metadata opts missing retry key {key!r}"
    assert captured["retries"] == 5


# -- MCP stdio: downloads must not draw a progress bar on stdout --------------


def test_downloads_keep_stdout_clean_for_mcp(monkeypatch, tmp_path):
    # Under the MCP server stdout is the JSON-RPC channel. yt-dlp draws its
    # progress bar there even when quiet, which broke a live reel ingest
    # ("Failed to parse JSONRPC message from server").
    cfg = _cfg(tmp_path)
    seen: list[dict] = []

    class _FakeYDL:
        def __init__(self, opts):
            seen.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def download(self, _urls):
            pass

        def extract_info(self, _url, download=False):
            return {"id": "abc", "ext": "mp4"}

        def prepare_filename(self, _info):
            return str(tmp_path / "missing.mp4")

    monkeypatch.setattr(youtube_mod, "YoutubeDL", _FakeYDL)
    monkeypatch.setattr(frames_mod, "YoutubeDL", _FakeYDL)
    monkeypatch.setattr(youtube_mod, "_ensure_ffmpeg", lambda: None)
    # The fakes write no file, so both raise after building their options.
    with pytest.raises(RuntimeError, match="Audio download failed"):
        youtube_mod.download_audio("ig:abc", cfg.audio_cache_dir, cfg)
    with pytest.raises(frames_mod.FrameExtractionError):
        frames_mod._download_video("ig:abc", cfg.audio_cache_dir, cfg)
    assert len(seen) == 2
    assert all(opts.get("noprogress") for opts in seen)
