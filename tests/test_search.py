"""Regression tests for search frame attachment."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from ragtube import search
from ragtube.config import Config


def _cfg(tmp_path: Path, *, frames_per_hit: int) -> Config:
    data_dir = tmp_path / "data"
    return Config(
        project_root=tmp_path,
        data_dir=data_dir,
        db_path=data_dir / "knowledge.db",
        audio_cache_dir=data_dir / "audio_cache",
        openai_api_key="sk-test",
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
        tag_disabled=False,
        tag_excerpt_tokens=3000,
        ingest_delay_s=0.0,
        frames_dir=data_dir / "frames",
        frames_scene_threshold=0.3,
        frames_max_per_min=2.0,
        frames_min_gap_s=120.0,
        frames_max_height=720,
        frames_jpeg_quality=4,
        frames_per_hit=frames_per_hit,
    )


def test_frames_for_hit_zero_cap_returns_empty_without_zero_division(
    tmp_path: Path, monkeypatch
):
    """frames_per_hit=0 must yield no frames, not a ZeroDivisionError."""
    cfg = _cfg(tmp_path, frames_per_hit=0)
    row = {"video_id": "vid-1", "start_s": 10.0, "end_s": 20.0}

    monkeypatch.setattr(search.store, "video_has_frames", lambda db, video_id: True)
    # Window contains frames; with cap=0 we must short-circuit before windowing.
    monkeypatch.setattr(
        search.store,
        "fetch_frames_in_window",
        lambda db, video_id, start_s, end_s: [
            {"timestamp_s": 11.0, "path": "/frames/a.jpg"},
            {"timestamp_s": 15.0, "path": "/frames/b.jpg"},
        ],
    )
    # Fallback must never be consulted when cap <= 0.
    nearest = MagicMock(side_effect=AssertionError("fallback must not run"))
    monkeypatch.setattr(search.store, "fetch_nearest_frame", nearest)

    out = search._frames_for_hit(db=object(), cfg=cfg, row=row)

    assert out == []
    nearest.assert_not_called()


def test_frames_for_hit_positive_cap_still_windows(tmp_path: Path, monkeypatch):
    """cap >= 1 behavior is unchanged: evenly-spaced subset of in-window frames."""
    cfg = _cfg(tmp_path, frames_per_hit=2)
    row = {"video_id": "vid-1", "start_s": 10.0, "end_s": 20.0}

    monkeypatch.setattr(search.store, "video_has_frames", lambda db, video_id: True)
    monkeypatch.setattr(
        search.store,
        "fetch_frames_in_window",
        lambda db, video_id, start_s, end_s: [
            {"timestamp_s": 11.0, "path": "/frames/a.jpg"},
            {"timestamp_s": 13.0, "path": "/frames/b.jpg"},
            {"timestamp_s": 15.0, "path": "/frames/c.jpg"},
            {"timestamp_s": 17.0, "path": "/frames/d.jpg"},
        ],
    )

    out = search._frames_for_hit(db=object(), cfg=cfg, row=row)

    assert len(out) == 2
    assert [f.t for f in out] == [11.0, 15.0]
    assert [f.path for f in out] == ["/frames/a.jpg", "/frames/c.jpg"]


def test_frames_for_row_frame_source_returns_own_jpeg():
    # F5: a 'frame' chunk hit IS a key frame -> surface its own JPEG, no db.
    row = {
        "source": "frame",
        "frame_path": "data/frames/v1/0007.jpg",
        "start_s": 7.0,
        "video_id": "v1",
    }
    refs = search._frames_for_row(db=None, cfg=None, row=row)
    assert len(refs) == 1
    assert refs[0].path == "data/frames/v1/0007.jpg"
    assert refs[0].t == 7.0


def test_frames_for_row_transcript_delegates(monkeypatch):
    # F5: transcript-source hits still go through _frames_for_hit.
    called = {}

    def _fake(db, cfg, row):
        called["hit"] = True
        return []

    monkeypatch.setattr(search, "_frames_for_hit", _fake)
    out = search._frames_for_row(
        db=object(), cfg=object(), row={"source": "transcript", "video_id": "v"}
    )
    assert out == [] and called.get("hit")
