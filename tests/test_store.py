"""Regression tests for fixes in db.py / pipeline.py / cli.py.

Covers:
  -  frame-dir deletion happens AFTER the DB transaction commits, not inside
        it (a rollback must not orphan deleted JPEGs).
  -  the re-embed path deletes only chunks + embeddings, preserving the
        video row, its topic links, and frames.
  - backfill re-tagging clears existing topic links first, so it never
        accumulates a divergent second set of slugs.

All fixtures use tmp paths and never hit the network (the tagger is stubbed).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragtube.config import Config
from ragtube.ingest import pipeline
from ragtube.store import db as store
from ragtube.topics.tagger import ConceptMention, VideoTags


@pytest.fixture
def tmp_cfg(tmp_path: Path) -> Config:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return Config(
        project_root=tmp_path,
        data_dir=data_dir,
        db_path=data_dir / "kb.db",
        audio_cache_dir=data_dir / "audio",
        openai_api_key="sk-test",
        embedding_model="test-model",
        embedding_dim=4,
        embedding_batch_size=10,
        chunk_target_tokens=100,
        chunk_overlap_tokens=10,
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
        frames_per_hit=3,
    )


def _seed_video(db, *, video_id, title="A", channel="TestChan"):
    db.execute(
        """
        INSERT INTO videos
          (id, url, title, channel, channel_id, published_at, duration_s,
           transcript_source, ingested_at)
        VALUES (?, ?, ?, ?, NULL, NULL, NULL, 'captions', '2026-01-01T00:00:00Z')
        """,
        (video_id, f"https://yt/{video_id}", title, channel),
    )


def _seed_frame_dir(cfg: Config, video_id: str) -> Path:
    target = cfg.frames_dir / video_id
    target.mkdir(parents=True, exist_ok=True)
    (target / "0001.jpg").write_bytes(b"fake-jpeg")
    return target


# -- #5: frame-dir deletion is deferred past the transaction ----------------


def test_remove_video_does_not_delete_frames_dir(tmp_cfg):
    store.init_db(tmp_cfg)
    frame_dir = _seed_frame_dir(tmp_cfg, "v1")

    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        chunks, frame_dir_ids = store.remove_video(db, tmp_cfg, video_id="v1")

    # DB row gone, but the JPEGs are still on disk: remove_video must not rmtree.
    assert frame_dir_ids == ["v1"]
    assert frame_dir.exists()

    store.delete_frame_dirs(tmp_cfg, video_ids=frame_dir_ids)
    assert not frame_dir.exists()


def test_rolled_back_remove_leaves_frames_on_disk(tmp_cfg):
    # If the transaction rolls back, the JPEGs (and the still-present
    # has_frames=1 row) must remain consistent — i.e. the JPEGs survive.
    store.init_db(tmp_cfg)
    frame_dir = _seed_frame_dir(tmp_cfg, "v1")

    collected: list[str] = []
    with pytest.raises(RuntimeError):
        with store.transaction(tmp_cfg) as db:
            _seed_video(db, video_id="v1")
            store.set_video_has_frames(db, video_id="v1", has_frames=True)
            _, frame_dir_ids = store.remove_video(db, tmp_cfg, video_id="v1")
            collected = frame_dir_ids
            raise RuntimeError("boom mid-remove")

    # Caller only rmtrees AFTER a successful commit; here it never runs.
    assert frame_dir.exists()
    # And the rolled-back DB still has the row (was never really inserted).
    db = store.connect(tmp_cfg)
    try:
        assert not store.video_exists(db, "v1")
    finally:
        db.close()


def test_remove_channel_returns_frame_dir_ids(tmp_cfg):
    store.init_db(tmp_cfg)
    _seed_frame_dir(tmp_cfg, "v1")
    _seed_frame_dir(tmp_cfg, "v2")

    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1", channel="Chan")
        _seed_video(db, video_id="v2", channel="Chan")
        videos, chunks, frame_dir_ids = store.remove_channel(
            db, tmp_cfg, channel="Chan"
        )

    assert videos == 2
    assert set(frame_dir_ids) == {"v1", "v2"}
    # Frames still present until the caller deletes them.
    assert (tmp_cfg.frames_dir / "v1").exists()
    assert (tmp_cfg.frames_dir / "v2").exists()

    store.delete_frame_dirs(tmp_cfg, video_ids=frame_dir_ids)
    assert not (tmp_cfg.frames_dir / "v1").exists()
    assert not (tmp_cfg.frames_dir / "v2").exists()


def test_remove_frames_defers_dir_deletion_past_commit(tmp_cfg):
    # (sibling): the `remove-frames` path must not rmtree inside the txn —
    # a rollback would otherwise orphan deleted JPEGs against has_frames=1.
    store.init_db(tmp_cfg)
    frame_dir = _seed_frame_dir(tmp_cfg, "v1")

    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_frames(
            db, video_id="v1", frames=[(1, 5.0, "frames/v1/0001.jpg")]
        )
        store.set_video_has_frames(db, video_id="v1", has_frames=True)
        count = store.remove_frames(db, tmp_cfg, video_id="v1")

    # Rows gone, but the JPEGs survive until the caller deletes them.
    assert count == 1
    assert frame_dir.exists()
    db = store.connect(tmp_cfg)
    try:
        assert not store.video_has_frames(db, video_id="v1")
    finally:
        db.close()

    store.delete_frame_dirs(tmp_cfg, video_ids=["v1"])
    assert not frame_dir.exists()


def test_pipeline_remove_frames_deletes_dir_after_commit(tmp_cfg):
    # End-to-end: pipeline.remove_frames deletes rows in-txn and rmtrees the
    # dir only after the commit (wiring of delete_frame_dirs past the `with`).
    store.init_db(tmp_cfg)
    frame_dir = _seed_frame_dir(tmp_cfg, "v1")
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_frames(
            db, video_id="v1", frames=[(1, 5.0, "frames/v1/0001.jpg")]
        )
        store.set_video_has_frames(db, video_id="v1", has_frames=True)

    report = pipeline.remove_frames("v1", tmp_cfg)

    assert report.framed_videos == ["v1"]
    assert not frame_dir.exists()  # deleted only after the txn committed
    db = store.connect(tmp_cfg)
    try:
        assert not store.video_has_frames(db, video_id="v1")
    finally:
        db.close()


# -- #6: chunks-only delete preserves video / topics / frames ---------------


def test_remove_video_chunks_only_preserves_video_topics_frames(tmp_cfg):
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "chunk text", [1.0, 0.0, 0.0, 0.0])],
        )
        slug = store.upsert_topic(db, name="AI Agents")
        store.link_video_topic(db, video_id="v1", topic_slug=slug)
        store.insert_frames(
            db, video_id="v1", frames=[(1, 5.0, "frames/v1/0001.jpg")]
        )
        store.set_video_has_frames(db, video_id="v1", has_frames=True)

    with store.transaction(tmp_cfg) as db:
        removed = store.remove_video_chunks_only(db, video_id="v1")

    assert removed == 1
    db = store.connect(tmp_cfg)
    try:
        # Video row, topics and frames survive; only chunks + embeddings go.
        assert store.video_exists(db, "v1")
        assert store.get_video_topics(db, video_id="v1") == ["AI Agents"]
        assert store.video_has_frames(db, video_id="v1")
        assert db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM vec_chunks_4").fetchone()[0] == 0
        assert (
            db.execute("SELECT COUNT(*) FROM frames WHERE video_id = ?", ("v1",))
            .fetchone()[0]
            == 1
        )
    finally:
        db.close()


# -- #10: backfill re-tag clears links, no duplicate/divergent slugs --------


class _StubTagger:
    """Returns a fixed VideoTags; mimics TaggingClient.tag_video signature."""

    def __init__(self, summary: str, topics: list[str], concepts=None) -> None:
        self._tags = VideoTags(
            summary=summary, topics=topics, concepts=concepts or []
        )

    def tag_video(
        self,
        *,
        title,
        channel,
        transcript_excerpt,
        existing_topics,
        existing_concepts=None,
    ):
        return self._tags


def test_backfill_single_video_retag_clears_existing_topics(tmp_cfg):
    # When a video IS re-tagged, the backfill path must REPLACE its topic set,
    # not accumulate a second divergent one (link uses INSERT OR IGNORE).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "stored chunk", [1.0, 0.0, 0.0, 0.0])],
        )
        # A pre-existing (stale) topic set.
        slug = store.upsert_topic(db, name="Old Topic")
        store.link_video_topic(db, video_id="v1", topic_slug=slug)

    # The tagger now returns a different topic set.
    tagger = _StubTagger("new summary", ["RAG"])
    ok = pipeline._backfill_single_video("v1", tmp_cfg, tagger)
    assert ok is True

    db = store.connect(tmp_cfg)
    try:
        # Old slug cleared, only the freshly-tagged set remains (no accumulation).
        assert store.get_video_topics(db, video_id="v1") == ["RAG"]
        assert store.get_video_summary(db, video_id="v1") == "new summary"
    finally:
        db.close()


def test_frame_chunks_insert_search_remove(tmp_cfg):
    # F5: vision-described frames become embedded, KNN-searchable 'frame' chunks
    # whose chunk_index continues after transcript chunks; remove drops only them.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[
                (0, 0.0, 1.0, "spoken a", [1.0, 0.0, 0.0, 0.0]),
                (1, 1.0, 2.0, "spoken b", [0.0, 1.0, 0.0, 0.0]),
            ],
        )
        n = store.insert_frame_chunks(
            db, tmp_cfg, video_id="v1",
            frame_chunks=[(5.0, "data/frames/v1/0001.jpg", "a slide showing code", [0.0, 0.0, 1.0, 0.0])],
        )
        assert n == 1

    db = store.connect(tmp_cfg)
    try:
        chunks = store.fetch_chunks_for_video(db, video_id="v1")
        # frame chunk_index continued the namespace (transcript max was 1 -> 2)
        assert [c["chunk_index"] for c in chunks] == [0, 1, 2]
        frame_seg = [c for c in chunks if c["source"] == "frame"]
        assert len(frame_seg) == 1 and frame_seg[0]["chunk_index"] == 2
        # KNN over the frame's own vector returns it with source + frame_path.
        rows = store.knn_search(db, tmp_cfg, query_embedding=[0.0, 0.0, 1.0, 0.0], limit=3)
        assert rows[0]["source"] == "frame"
        assert rows[0]["frame_path"] == "data/frames/v1/0001.jpg"
        assert rows[0]["text"] == "a slide showing code"
        # a transcript hit reports source 'transcript' with no frame_path
        t_rows = store.knn_search(db, tmp_cfg, query_embedding=[1.0, 0.0, 0.0, 0.0], limit=1)
        assert t_rows[0]["source"] == "transcript" and t_rows[0]["frame_path"] is None
    finally:
        db.close()

    with store.transaction(tmp_cfg) as db:
        removed = store.remove_frame_chunks(db, tmp_cfg, video_id="v1")
        assert removed == 1
    db = store.connect(tmp_cfg)
    try:
        chunks = store.fetch_chunks_for_video(db, video_id="v1")
        assert [c["source"] for c in chunks] == ["transcript", "transcript"]
    finally:
        db.close()


def test_describe_and_store_frame_chunks_pipeline(tmp_cfg, monkeypatch):
    # glue: _describe_and_store_frame_chunks wires describer + embedder ->
    # frame chunks, idempotently (re-run replaces, not accumulates).
    from ragtube.ingest.vision import FrameDescription

    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")

    class _FakeDescriber:
        def __init__(self, cfg):
            pass

        def describe(self, records):
            return [
                FrameDescription(timestamp_s=r.timestamp_s, path=r.path, description=f"desc {i}")
                for i, r in enumerate(records)
            ]

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(pipeline, "VisionDescriber", _FakeDescriber)
    monkeypatch.setattr(pipeline, "EmbeddingClient", _FakeEmbedder)

    records = [
        SimpleNamespace(timestamp_s=5.0, path=Path("data/frames/v1/0001.jpg")),
        SimpleNamespace(timestamp_s=9.0, path=Path("data/frames/v1/0002.jpg")),
    ]
    assert pipeline._describe_and_store_frame_chunks("v1", tmp_cfg, records) == 2
    # re-run must REPLACE, not accumulate (idempotent re-describe).
    assert pipeline._describe_and_store_frame_chunks("v1", tmp_cfg, records) == 2

    db = store.connect(tmp_cfg)
    try:
        frame_chunks = [
            c for c in store.fetch_chunks_for_video(db, video_id="v1") if c["source"] == "frame"
        ]
        assert len(frame_chunks) == 2
    finally:
        db.close()


def test_knn_topic_branch_surfaces_source_and_frame_path(tmp_cfg):
    # the topic-FILTERED knn branch must also return source +
    # frame_path, else topic-scoped frame hits are silently misclassified.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        slug = store.upsert_topic(db, name="RAG")
        store.link_video_topic(db, video_id="v1", topic_slug=slug)
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "spoken", [1.0, 0.0, 0.0, 0.0])],
        )
        store.insert_frame_chunks(
            db, tmp_cfg, video_id="v1",
            frame_chunks=[(5.0, "data/frames/v1/0001.jpg", "a code slide", [0.0, 0.0, 1.0, 0.0])],
        )
    db = store.connect(tmp_cfg)
    try:
        rows = store.knn_search(
            db, tmp_cfg, query_embedding=[0.0, 0.0, 1.0, 0.0], limit=3,
            topic_slugs=["rag"],
        )
        assert rows[0]["source"] == "frame"
        assert rows[0]["frame_path"] == "data/frames/v1/0001.jpg"
    finally:
        db.close()


def test_reembed_frame_chunks_restores_after_chunks_only_delete(tmp_cfg):
    # the dim-change re-embed path drops ALL chunks; preserved
    # frame descriptions must be re-embedded so they stay searchable.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "spoken", [1.0, 0.0, 0.0, 0.0])],
        )
        store.insert_frame_chunks(
            db, tmp_cfg, video_id="v1",
            frame_chunks=[(5.0, "data/frames/v1/0001.jpg", "a code slide", [0.0, 0.0, 1.0, 0.0])],
        )
    db = store.connect(tmp_cfg)
    try:
        preserved = store.fetch_frame_chunks(db, video_id="v1")
        assert preserved == [(5.0, "data/frames/v1/0001.jpg", "a code slide")]
    finally:
        db.close()
    # simulate the dim-change delete (drops ALL chunks incl frame ones)
    with store.transaction(tmp_cfg) as db:
        store.remove_video_chunks_only(db, video_id="v1")

    # Re-embed + re-insert the preserved frames — exactly what the atomic
    # re-embed path in _ingest_single_video does (compute embeddings, then
    # insert_frame_chunks inside the same txn as the transcript rebuild).
    embs = [[0.0, 0.0, 1.0, 0.0] for _ in preserved]
    frame_chunks = [
        (ts, path, text, e)
        for (ts, path, text), e in zip(preserved, embs, strict=True)
    ]
    with store.transaction(tmp_cfg) as db:
        store.insert_frame_chunks(db, tmp_cfg, video_id="v1", frame_chunks=frame_chunks)
    db = store.connect(tmp_cfg)
    try:
        fc = [c for c in store.fetch_chunks_for_video(db, video_id="v1") if c["source"] == "frame"]
        assert len(fc) == 1 and fc[0]["text"] == "a code slide"
        rows = store.knn_search(db, tmp_cfg, query_embedding=[0.0, 0.0, 1.0, 0.0], limit=1)
        assert rows[0]["source"] == "frame"
        assert rows[0]["frame_path"] == "data/frames/v1/0001.jpg"
    finally:
        db.close()


def test_describe_and_store_frame_chunks_best_effort_on_embed_failure(tmp_cfg, monkeypatch):
    # an embedding failure must NOT abort ingest — best-effort.
    from ragtube.ingest.vision import FrameDescription

    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")

    class _FakeDescriber:
        def __init__(self, cfg):
            pass

        def describe(self, records):
            return [FrameDescription(timestamp_s=1.0, path=Path("x.jpg"), description="d")]

    class _BoomEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            raise RuntimeError("embed boom")

    monkeypatch.setattr(pipeline, "VisionDescriber", _FakeDescriber)
    monkeypatch.setattr(pipeline, "EmbeddingClient", _BoomEmbedder)
    records = [SimpleNamespace(timestamp_s=1.0, path=Path("x.jpg"))]
    # must swallow the error and return 0, not raise
    assert pipeline._describe_and_store_frame_chunks("v1", tmp_cfg, records) == 0


def test_remove_frames_also_removes_frame_chunks(tmp_cfg):
    # remove-frames must drop frame-description chunks too, else
    # search hits point at deleted JPEGs.
    store.init_db(tmp_cfg)
    frame_dir = _seed_frame_dir(tmp_cfg, "v1")
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_frames(db, video_id="v1", frames=[(1, 5.0, "frames/v1/0001.jpg")])
        store.set_video_has_frames(db, video_id="v1", has_frames=True)
        store.insert_frame_chunks(
            db, tmp_cfg, video_id="v1",
            frame_chunks=[(5.0, "data/frames/v1/0001.jpg", "a slide", [0.0, 0.0, 1.0, 0.0])],
        )
    report = pipeline.remove_frames("v1", tmp_cfg)
    assert report.framed_videos == ["v1"]
    db = store.connect(tmp_cfg)
    try:
        fc = [c for c in store.fetch_chunks_for_video(db, video_id="v1") if c["source"] == "frame"]
        assert fc == []
        assert not store.video_has_frames(db, video_id="v1")
    finally:
        db.close()
    assert not frame_dir.exists()


def test_concept_synthesis_db_roundtrip(tmp_cfg):
    # F6: store an embedded cross-video synthesis; search_synthesis returns it;
    # a rewrite REPLACES (one synthesis per concept), never duplicates.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1", title="Vid1")
        _seed_video(db, video_id="v2", title="Vid2")
        slug = store.upsert_concept(db, name="RAG")
        store.link_video_concept(db, video_id="v1", concept_slug=slug, note="note one")
        store.link_video_concept(db, video_id="v2", concept_slug=slug, note="note two")
    db = store.connect(tmp_cfg)
    try:
        assert store.count_concept_contributions(db, concept_slug=slug) == 2
        contribs = store.get_concept_contributions(db, concept_slug=slug)
        assert {c["note"] for c in contribs} == {"note one", "note two"}
    finally:
        db.close()

    with store.transaction(tmp_cfg) as db:
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=slug,
            synthesis="RAG combines retrieval and generation.",
            embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
        )
    db = store.connect(tmp_cfg)
    try:
        rows = store.search_synthesis(db, tmp_cfg, query_embedding=[0.0, 0.0, 1.0, 0.0], limit=5)
        assert rows[0]["concept_name"] == "RAG"
        assert rows[0]["contribution_count"] == 2
        assert "retrieval" in rows[0]["synthesis"]
    finally:
        db.close()

    # rewrite -> replace (single row per concept, re-embedded)
    with store.transaction(tmp_cfg) as db:
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=slug, synthesis="Updated synthesis.",
            embedding=[0.0, 1.0, 0.0, 0.0], contribution_count=3,
        )
    db = store.connect(tmp_cfg)
    try:
        rows = store.search_synthesis(db, tmp_cfg, query_embedding=[0.0, 1.0, 0.0, 0.0], limit=5)
        assert len(rows) == 1
        assert rows[0]["synthesis"] == "Updated synthesis."
        assert rows[0]["contribution_count"] == 3
    finally:
        db.close()


def test_synthesize_concepts_only_multi_contribution(tmp_cfg, monkeypatch):
    # F6: synthesis is written only for concepts with >=2 contributions; a
    # single-contribution concept is skipped; synth_disabled short-circuits.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        _seed_video(db, video_id="v2")
        multi = store.upsert_concept(db, name="RAG")
        store.link_video_concept(db, video_id="v1", concept_slug=multi, note="a")
        store.link_video_concept(db, video_id="v2", concept_slug=multi, note="b")
        single = store.upsert_concept(db, name="HNSW")
        store.link_video_concept(db, video_id="v1", concept_slug=single, note="only one")

    class _SynthTagger:
        def synthesize_concept(self, *, name, contributions):
            return f"synthesis of {name} from {len(contributions)} videos"

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(pipeline, "EmbeddingClient", _FakeEmbedder)

    n = pipeline._synthesize_concepts(
        tmp_cfg, _SynthTagger(), [(multi, "RAG"), (single, "HNSW")]
    )
    assert n == 1
    db = store.connect(tmp_cfg)
    try:
        rows = store.search_synthesis(db, tmp_cfg, query_embedding=[1.0, 0.0, 0.0, 0.0], limit=5)
        assert {r["concept_name"] for r in rows} == {"RAG"}
    finally:
        db.close()

    # disabled -> no work
    assert pipeline._synthesize_concepts(
        replace(tmp_cfg, synth_disabled=True), _SynthTagger(), [(multi, "RAG")]
    ) == 0


def test_search_merges_synthesis_hits(tmp_cfg, monkeypatch):
    # F6: search() ranks a compiled synthesis alongside raw chunks (source='synthesis').
    from ragtube import search as search_mod

    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "a spoken chunk", [1.0, 0.0, 0.0, 0.0])],
        )
        slug = store.upsert_concept(db, name="RAG")
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=slug, synthesis="Compiled RAG overview.",
            embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
        )

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[0.0, 0.0, 1.0, 0.0]]  # closest to the synthesis vector

    monkeypatch.setattr(search_mod, "EmbeddingClient", _FakeEmbedder)
    hits = search_mod.search("rag", limit=5, cfg=tmp_cfg)
    assert "synthesis" in [h.source for h in hits]
    synth = next(h for h in hits if h.source == "synthesis")
    assert synth.video_title == "Synthesis: RAG"
    assert synth.text == "Compiled RAG overview."
    # the compiled overview ranks first (distance 0 vs the chunk's larger distance)
    assert hits[0].source == "synthesis"


def test_remove_video_invalidates_stale_synthesis(tmp_cfg):
    # removing a contributing video must invalidate the now-stale
    # synthesis (else search returns a phantom citation of a deleted video).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        _seed_video(db, video_id="v2")
        slug = store.upsert_concept(db, name="RAG")
        store.link_video_concept(db, video_id="v1", concept_slug=slug, note="a")
        store.link_video_concept(db, video_id="v2", concept_slug=slug, note="b")
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=slug, synthesis="both v1 and v2 say X",
            embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
        )
    with store.transaction(tmp_cfg) as db:
        store.remove_video(db, tmp_cfg, video_id="v2")
    db = store.connect(tmp_cfg)
    try:
        assert store.search_synthesis(db, tmp_cfg, query_embedding=[0.0, 0.0, 1.0, 0.0], limit=5) == []
    finally:
        db.close()


def test_reindex_reembeds_syntheses_at_new_dim(tmp_cfg, monkeypatch):
    # a dim change strands syntheses in the old vec table;
    # reindex's _reembed_syntheses must repopulate them at the new dim.
    store.init_db(tmp_cfg)  # dim 4
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        slug = store.upsert_concept(db, name="RAG")
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=slug, synthesis="overview",
            embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
        )
    cfg8 = replace(tmp_cfg, embedding_dim=8)
    store.init_db(cfg8)  # creates empty vec_synth_8
    db = store.connect(cfg8)
    try:
        assert store.search_synthesis(db, cfg8, query_embedding=[0.0] * 8, limit=5) == []
    finally:
        db.close()

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] for _ in texts]

    assert pipeline._reembed_syntheses(cfg8, _FakeEmbedder(cfg8)) == 1
    db = store.connect(cfg8)
    try:
        rows = store.search_synthesis(
            db, cfg8, query_embedding=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], limit=5
        )
        assert rows and rows[0]["synthesis"] == "overview"
    finally:
        db.close()


def test_synthesize_skips_when_notes_blank(tmp_cfg, monkeypatch):
    # >=2 contributions but blank notes must NOT synthesize
    # (no notes -> nothing to integrate -> would hallucinate).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        _seed_video(db, video_id="v2")
        slug = store.upsert_concept(db, name="RAG")
        store.link_video_concept(db, video_id="v1", concept_slug=slug, note="")
        store.link_video_concept(db, video_id="v2", concept_slug=slug, note="   ")

    called = {"n": 0}

    class _Tagger:
        def synthesize_concept(self, *, name, contributions):
            called["n"] += 1
            return "unreachable"

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(pipeline, "EmbeddingClient", _FakeEmbedder)
    assert pipeline._synthesize_concepts(tmp_cfg, _Tagger(), [(slug, "RAG")]) == 0
    assert called["n"] == 0


def test_synthesis_capped_so_chunks_survive(tmp_cfg, monkeypatch):
    # many close syntheses must not evict all chunk hits.
    from ragtube import search as search_mod

    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(i, float(i), float(i) + 1, f"chunk {i}", [0.0, 0.0, 1.0, 0.0]) for i in range(3)],
        )
        for i in range(5):
            slug = store.upsert_concept(db, name=f"C{i}")
            store.upsert_concept_synthesis(
                db, tmp_cfg, concept_slug=slug, synthesis=f"s{i}",
                embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
            )

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[0.0, 0.0, 1.0, 0.0]]

    monkeypatch.setattr(search_mod, "EmbeddingClient", _FakeEmbedder)
    hits = search_mod.search("q", limit=4, cfg=tmp_cfg)
    assert [h.source for h in hits].count("synthesis") <= 2  # capped at limit//2
    assert "transcript" in [h.source for h in hits]


def test_remove_video_prunes_orphan_topics_and_concepts(tmp_cfg):
    # removing the last video of a topic/concept must
    # prune the now-orphaned parent rows (else they clutter the coverage map).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        t = store.upsert_topic(db, name="Solo Topic")
        store.link_video_topic(db, video_id="v1", topic_slug=t)
        c = store.upsert_concept(db, name="Solo Concept")
        store.link_video_concept(db, video_id="v1", concept_slug=c, note="x")
    with store.transaction(tmp_cfg) as db:
        store.remove_video(db, tmp_cfg, video_id="v1")
    db = store.connect(tmp_cfg)
    try:
        assert store.list_topics(db) == []
        assert store.get_concept_frequencies(db) == []
    finally:
        db.close()


def test_concepts_missing_synthesis_finds_only_warranted(tmp_cfg):
    # reindex's regeneration source — concepts with >=2
    # NOTED contributions and no synthesis (and nothing else).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        for vid in ("v1", "v2", "v3"):
            _seed_video(db, video_id=vid)
        a = store.upsert_concept(db, name="A")  # 2 noted, no synthesis -> warranted
        store.link_video_concept(db, video_id="v1", concept_slug=a, note="n1")
        store.link_video_concept(db, video_id="v2", concept_slug=a, note="n2")
        b = store.upsert_concept(db, name="B")  # 2 contribs, blank notes -> no
        store.link_video_concept(db, video_id="v1", concept_slug=b, note="")
        store.link_video_concept(db, video_id="v2", concept_slug=b, note="  ")
        cc = store.upsert_concept(db, name="C")  # 1 noted -> no
        store.link_video_concept(db, video_id="v3", concept_slug=cc, note="solo")
        d = store.upsert_concept(db, name="D")  # 2 noted but HAS synthesis -> no
        store.link_video_concept(db, video_id="v1", concept_slug=d, note="d1")
        store.link_video_concept(db, video_id="v2", concept_slug=d, note="d2")
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=d, synthesis="exists",
            embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
        )
    db = store.connect(tmp_cfg)
    try:
        missing = dict(store.concepts_missing_synthesis(db))
        assert set(missing) == {"a"}
    finally:
        db.close()


def test_delete_concept_syntheses_cleans_all_dims(tmp_cfg):
    # a synthesis vector written at an old dim must be
    # cleaned even when deleting under a new dim (symmetric with chunk removal).
    store.init_db(tmp_cfg)  # dim 4
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        slug = store.upsert_concept(db, name="RAG")
        store.upsert_concept_synthesis(
            db, tmp_cfg, concept_slug=slug, synthesis="o",
            embedding=[0.0, 0.0, 1.0, 0.0], contribution_count=2,
        )
    db = store.connect(tmp_cfg)
    try:
        assert db.execute("SELECT COUNT(*) FROM vec_synth_4").fetchone()[0] == 1
    finally:
        db.close()

    cfg8 = replace(tmp_cfg, embedding_dim=8)
    store.init_db(cfg8)
    with store.transaction(cfg8) as db:
        store.delete_concept_syntheses(db, cfg8, concept_slugs=["rag"])
    db = store.connect(cfg8)
    try:
        assert db.execute("SELECT COUNT(*) FROM vec_synth_4").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM concept_synthesis").fetchone()[0] == 0
    finally:
        db.close()


def test_search_clamps_negative_limit(tmp_cfg, monkeypatch):
    # a negative limit (MCP exposes no floor) must not
    # crash the merged[:limit] slice.
    from ragtube import search as search_mod

    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "c", [1.0, 0.0, 0.0, 0.0])],
        )

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[1.0, 0.0, 0.0, 0.0]]

    monkeypatch.setattr(search_mod, "EmbeddingClient", _FakeEmbedder)
    hits = search_mod.search("x", limit=-5, cfg=tmp_cfg)
    assert len(hits) <= 1


def test_search_works_with_no_synthesis(tmp_cfg, monkeypatch):
    # F6: search() always queries vec_synth; with NO synthesis yet it must
    # return chunk hits cleanly, not error on an empty-index MATCH.
    from ragtube import search as search_mod

    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "a chunk", [1.0, 0.0, 0.0, 0.0])],
        )

    class _FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, texts):
            return [[1.0, 0.0, 0.0, 0.0]]

    monkeypatch.setattr(search_mod, "EmbeddingClient", _FakeEmbedder)
    hits = search_mod.search("x", limit=5, cfg=tmp_cfg)
    assert len(hits) == 1 and hits[0].source == "transcript"


def test_list_videos_includes_summary(tmp_cfg):
    # F1: the inventory must carry per-video summaries so the MCP `list_sources`
    # tool can serve as a coverage map (titles + topics + summary).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1", channel="Chan")
        store.update_video_summary(db, video_id="v1", summary="A talk about RAG.")
    db = store.connect(tmp_cfg)
    try:
        rows = store.list_videos(db)
        assert rows[0]["summary"] == "A talk about RAG."
        # the channel-filtered branch must project summary too
        rows_ch = store.list_videos(db, channel="Chan")
        assert rows_ch[0]["summary"] == "A talk about RAG."
    finally:
        db.close()


def test_get_video_and_transcript_segments(tmp_cfg):
    # F3: get_video returns metadata (or None) and fetch_chunks_for_video carries
    # ordered, timestamped segments for the get_transcript expansion tool.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1", title="RAG Talk", channel="Chan")
        store.update_video_summary(db, video_id="v1", summary="About RAG.")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[
                (0, 0.0, 5.0, "first part", [1.0, 0.0, 0.0, 0.0]),
                (1, 5.0, 10.0, "second part", [0.0, 1.0, 0.0, 0.0]),
            ],
        )
    db = store.connect(tmp_cfg)
    try:
        v = store.get_video(db, video_id="v1")
        assert v["title"] == "RAG Talk" and v["summary"] == "About RAG."
        assert store.get_video(db, video_id="missing") is None
        chunks = store.fetch_chunks_for_video(db, video_id="v1")
        assert [c["chunk_index"] for c in chunks] == [0, 1]
        assert chunks[0]["start_s"] == 0.0 and chunks[0]["end_s"] == 5.0
        assert chunks[1]["text"] == "second part"
    finally:
        db.close()


def test_concept_db_roundtrip(tmp_cfg):
    # F4: concept upsert/link/get/clear + frequency vocab, with per-video notes
    # and ON CONFLICT note-update on re-link.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        s1 = store.upsert_concept(db, name="Reciprocal Rank Fusion")
        store.link_video_concept(
            db, video_id="v1", concept_slug=s1, note="blends rankings"
        )
        s2 = store.upsert_concept(db, name="RLHF")
        store.link_video_concept(db, video_id="v1", concept_slug=s2, note="aligns models")
    db = store.connect(tmp_cfg)
    try:
        cs = store.get_video_concepts(db, video_id="v1")
        assert {c["name"] for c in cs} == {"RLHF", "Reciprocal Rank Fusion"}
        assert {c["note"] for c in cs} == {"aligns models", "blends rankings"}
        assert set(store.get_concept_frequencies(db)) == {
            "RLHF",
            "Reciprocal Rank Fusion",
        }
    finally:
        db.close()
    # re-link the same concept with a new note -> upserts (ON CONFLICT) the note.
    with store.transaction(tmp_cfg) as db:
        store.link_video_concept(db, video_id="v1", concept_slug=s1, note="UPDATED")
    db = store.connect(tmp_cfg)
    try:
        notes = {c["name"]: c["note"] for c in store.get_video_concepts(db, video_id="v1")}
        assert notes["Reciprocal Rank Fusion"] == "UPDATED"
    finally:
        db.close()
    # clear drops only the join rows.
    with store.transaction(tmp_cfg) as db:
        store.clear_video_concepts(db, video_id="v1")
    db = store.connect(tmp_cfg)
    try:
        assert store.get_video_concepts(db, video_id="v1") == []
        # concept rows themselves survive (only links cleared).
        assert set(store.get_concept_frequencies(db)) == {
            "RLHF",
            "Reciprocal Rank Fusion",
        }
    finally:
        db.close()


def test_backfill_persists_and_replaces_concepts(tmp_cfg):
    # F4: backfill links concepts, and a re-tag REPLACES rather than accumulates.
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "stored chunk", [1.0, 0.0, 0.0, 0.0])],
        )
    tagger = _StubTagger("s", ["RAG"], concepts=[ConceptMention("RRF", "blends rankings")])
    assert pipeline._backfill_single_video("v1", tmp_cfg, tagger) is True
    db = store.connect(tmp_cfg)
    try:
        cs = store.get_video_concepts(db, video_id="v1")
        assert [c["name"] for c in cs] == ["RRF"]
        assert cs[0]["note"] == "blends rankings"
    finally:
        db.close()

    tagger2 = _StubTagger("s2", ["RAG"], concepts=[ConceptMention("HNSW", "graph index")])
    assert pipeline._backfill_single_video("v1", tmp_cfg, tagger2) is True
    db = store.connect(tmp_cfg)
    try:
        assert [c["name"] for c in store.get_video_concepts(db, video_id="v1")] == ["HNSW"]
    finally:
        db.close()


def test_backfill_skips_video_that_already_has_topics(tmp_cfg, monkeypatch):
    # #10(a): a video with topics but a NULL summary must NOT be re-selected by
    # backfill_topics (the old OR clause re-billed it on every run).
    store.init_db(tmp_cfg)
    with store.transaction(tmp_cfg) as db:
        _seed_video(db, video_id="v1")
        store.insert_chunks_with_embeddings(
            db, tmp_cfg, video_id="v1",
            chunks=[(0, 0.0, 1.0, "stored chunk", [1.0, 0.0, 0.0, 0.0])],
        )
        slug = store.upsert_topic(db, name="Existing Topic")
        store.link_video_topic(db, video_id="v1", topic_slug=slug)
        # summary deliberately left NULL.

    called: list[str] = []

    class _ExplodingTagger(_StubTagger):
        def tag_video(self, **kwargs):
            called.append("tag")
            return super().tag_video(**kwargs)

    monkeypatch.setattr(
        pipeline,
        "_make_tagger",
        lambda cfg: _ExplodingTagger("s", ["Whatever"]),
    )

    report = pipeline.backfill_topics(tmp_cfg)
    assert report.tagged_videos == []
    assert called == []  # tagger never invoked -> no LLM re-billing
