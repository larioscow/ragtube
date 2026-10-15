from pathlib import Path

from ragtube.config import Config
from ragtube.ingest import pipeline
from ragtube.ingest.chunker import Segment
from ragtube.ingest.youtube import VideoMeta
from ragtube.store import db as store


def _cfg(tmp_path: Path, *, model: str, dim: int) -> Config:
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
        embedding_model=model,
        embedding_dim=dim,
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


def test_video_has_embeddings_is_dimension_aware(tmp_path: Path):
    cfg_small = _cfg(tmp_path, model="text-embedding-3-small", dim=1536)
    cfg_large = _cfg(tmp_path, model="text-embedding-3-large", dim=3072)
    store.init_db(cfg_small)
    store.init_db(cfg_large)

    with store.transaction(cfg_small) as db:
        store.insert_video(
            db,
            video_id="video-1",
            url="https://example.com/watch?v=video-1",
            title="Video 1",
            channel="Channel",
            channel_id=None,
            published_at=None,
            duration_s=60,
            transcript_source="captions",
        )
        store.insert_chunks_with_embeddings(
            db,
            cfg_small,
            video_id="video-1",
            chunks=[(0, 0.0, 10.0, "hello world", [0.0] * 1536)],
        )

    db = store.connect(cfg_small)
    try:
        assert store.video_has_embeddings(db, cfg_small, video_id="video-1")
        assert not store.video_has_embeddings(db, cfg_large, video_id="video-1")
    finally:
        db.close()


def test_remove_video_cleans_up_all_embedding_tables(tmp_path: Path):
    cfg_small = _cfg(tmp_path, model="text-embedding-3-small", dim=1536)
    cfg_large = _cfg(tmp_path, model="text-embedding-3-large", dim=3072)
    store.init_db(cfg_small)
    store.init_db(cfg_large)

    with store.transaction(cfg_small) as db:
        store.insert_video(
            db,
            video_id="video-1",
            url="https://example.com/watch?v=video-1",
            title="Video 1",
            channel="Channel",
            channel_id=None,
            published_at=None,
            duration_s=60,
            transcript_source="captions",
        )
        store.insert_chunks_with_embeddings(
            db,
            cfg_small,
            video_id="video-1",
            chunks=[(0, 0.0, 10.0, "hello world", [0.0] * 1536)],
        )
        chunk_id = db.execute(
            "SELECT id FROM chunks WHERE video_id = ?", ("video-1",)
        ).fetchone()[0]
        db.execute(
            "INSERT INTO vec_chunks_3072 (rowid, embedding) VALUES (?, ?)",
            (chunk_id, store.serialize_f32([0.0] * 3072)),
        )
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_1536").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_3072").fetchone()[0] == 1

        removed, frame_dir_ids = store.remove_video(
            db, cfg_large, video_id="video-1"
        )

        assert removed == 1
        assert frame_dir_ids == ["video-1"]
        assert db.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_1536").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_3072").fetchone()[0] == 0


def test_ingest_reindexes_videos_saved_with_old_embedding_dim(
    tmp_path: Path, monkeypatch
):
    cfg_small = _cfg(tmp_path, model="text-embedding-3-small", dim=1536)
    cfg_large = _cfg(tmp_path, model="text-embedding-3-large", dim=3072)
    store.init_db(cfg_small)
    store.init_db(cfg_large)

    with store.transaction(cfg_small) as db:
        store.insert_video(
            db,
            video_id="video-1",
            url="https://example.com/watch?v=video-1",
            title="Old Title",
            channel="Channel",
            channel_id=None,
            published_at=None,
            duration_s=60,
            transcript_source="captions",
        )
        store.insert_chunks_with_embeddings(
            db,
            cfg_small,
            video_id="video-1",
            chunks=[(0, 0.0, 10.0, "old chunk", [0.0] * 1536)],
        )
        # Prior tagging + frames must SURVIVE a re-embed (they are expensive to
        # recompute and the re-embed path never regenerates them).
        store.update_video_summary(
            db, video_id="video-1", summary="prior summary"
        )
        slug = store.upsert_topic(db, name="AI Agents")
        store.link_video_topic(db, video_id="video-1", topic_slug=slug)
        store.insert_frames(
            db, video_id="video-1", frames=[(1, 5.0, "frames/video-1/0001.jpg")]
        )
        store.set_video_has_frames(db, video_id="video-1", has_frames=True)

    class StubEmbedder:
        def __init__(self, cfg: Config) -> None:
            self.cfg = cfg

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.25] * self.cfg.embedding_dim for _ in texts]

    monkeypatch.setattr(
        pipeline, "expand_url_to_video_ids", lambda url, cfg, limit=None: ["video-1"]
    )
    monkeypatch.setattr(
        pipeline,
        "fetch_video_metadata",
        lambda video_id, cfg: VideoMeta(
            id=video_id,
            url=f"https://example.com/watch?v={video_id}",
            title="New Title",
            channel="Channel",
            channel_id=None,
            published_at="20260426",
            duration_s=90,
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "fetch_transcript",
        lambda video_id, cfg: (
            [Segment(start_s=0.0, end_s=5.0, text="fresh transcript text")],
            "captions",
        ),
    )
    monkeypatch.setattr(pipeline, "EmbeddingClient", StubEmbedder)

    report = pipeline.ingest_url("https://example.com/watch?v=video-1", cfg_large)

    assert report.new_videos == ["video-1"]
    assert report.skipped_videos == []
    assert report.failed_videos == []
    assert report.total_chunks == 1

    db = store.connect(cfg_large)
    try:
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_1536").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_3072").fetchone()[0] == 1
        row = db.execute(
            "SELECT title, transcript_source FROM videos WHERE id = ?",
            ("video-1",),
        ).fetchone()
        assert row["title"] == "New Title"
        assert row["transcript_source"] == "captions"
        # Topics, summary, and frames seeded with the old dim survive the
        # re-embed (no destructive cascade on the re-ingest path).
        assert store.get_video_topics(db, video_id="video-1") == ["AI Agents"]
        assert store.get_video_summary(db, video_id="video-1") == "prior summary"
        assert store.video_has_frames(db, video_id="video-1")
        assert (
            db.execute(
                "SELECT COUNT(*) FROM frames WHERE video_id = ?", ("video-1",)
            ).fetchone()[0]
            == 1
        )
    finally:
        db.close()
