"""Tests for topic store helpers and topic-filtered KNN search."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ragtube.config import Config
from ragtube.store import db as store


@pytest.fixture
def tmp_cfg(tmp_path: Path) -> Config:
    """A throwaway Config pointing at an in-tempdir SQLite file.

    embedding_dim=4 keeps vec0 fixtures tiny.
    """
    return Config(
        project_root=tmp_path,
        data_dir=tmp_path,
        db_path=tmp_path / "kb.db",
        audio_cache_dir=tmp_path / "audio",
        openai_api_key=None,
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
        tag_disabled=True,
        tag_excerpt_tokens=3000,
        ingest_delay_s=0.0,
        frames_dir=tmp_path / "frames",
        frames_scene_threshold=0.3,
        frames_max_per_min=2.0,
        frames_min_gap_s=120.0,
        frames_max_height=720,
        frames_jpeg_quality=4,
        frames_per_hit=3,
    )


@pytest.fixture
def initialized_db(tmp_cfg: Config) -> sqlite3.Connection:
    store.init_db(tmp_cfg)
    db = store.connect(tmp_cfg)
    yield db
    db.close()


# -- slugify ---------------------------------------------------------------


def test_slugify_basic():
    assert store.slugify("AI Agents") == "ai-agents"
    assert store.slugify("  AI  Agents  ") == "ai-agents"
    assert store.slugify("RAG / LLMs") == "rag-llms"
    assert store.slugify("Database") == "database"


def test_slugify_collapses_punctuation():
    assert store.slugify("auth!!!") == "auth"
    assert store.slugify("front-end") == "front-end"
    assert store.slugify("front  end") == "front-end"


def test_slugify_distinguishes_singular_plural():
    # By design — we don't try to be too clever.
    assert store.slugify("AI agent") == "ai-agent"
    assert store.slugify("AI agents") == "ai-agents"


# -- upsert_topic ----------------------------------------------------------


def test_upsert_topic_returns_slug(initialized_db):
    slug = store.upsert_topic(initialized_db, name="AI Agents")
    assert slug == "ai-agents"


def test_upsert_topic_dedup_on_slug(initialized_db):
    s1 = store.upsert_topic(initialized_db, name="AI Agents")
    s2 = store.upsert_topic(initialized_db, name="ai agents")
    s3 = store.upsert_topic(initialized_db, name="  AI Agents  ")
    assert s1 == s2 == s3 == "ai-agents"
    rows = initialized_db.execute("SELECT slug, name FROM topics").fetchall()
    assert len(rows) == 1
    # First sighting's name is preserved.
    assert rows[0]["name"] == "AI Agents"


def test_upsert_topic_rejects_empty(initialized_db):
    with pytest.raises(ValueError):
        store.upsert_topic(initialized_db, name="   ")
    with pytest.raises(ValueError):
        store.upsert_topic(initialized_db, name="!!!")


# -- list_topics, get_topic_frequencies, get_video_topics -----------------


def _seed_video(db, *, video_id, title, topics):
    db.execute(
        """
        INSERT INTO videos
          (id, url, title, channel, channel_id, published_at, duration_s,
           transcript_source, ingested_at)
        VALUES (?, ?, ?, ?, NULL, NULL, NULL, 'captions', '2026-01-01T00:00:00Z')
        """,
        (video_id, f"https://yt/{video_id}", title, "TestChan"),
    )
    for t in topics:
        slug = store.upsert_topic(db, name=t)
        store.link_video_topic(db, video_id=video_id, topic_slug=slug)


def test_list_topics_counts(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=["AI Agents", "Sales"])
    _seed_video(initialized_db, video_id="v2", title="B", topics=["AI Agents"])
    _seed_video(initialized_db, video_id="v3", title="C", topics=["Frontend"])
    initialized_db.commit()

    topics = store.list_topics(initialized_db)
    by_name = {t["name"]: t for t in topics}
    assert by_name["AI Agents"]["video_count"] == 2
    assert by_name["Sales"]["video_count"] == 1
    assert by_name["Frontend"]["video_count"] == 1
    # Ordering: most frequent first.
    assert topics[0]["name"] == "AI Agents"


def test_get_topic_frequencies_returns_names_in_order(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=["AI Agents"])
    _seed_video(initialized_db, video_id="v2", title="B", topics=["AI Agents", "Sales"])
    _seed_video(initialized_db, video_id="v3", title="C", topics=["AI Agents", "Sales"])
    initialized_db.commit()

    names = store.get_topic_frequencies(initialized_db, limit=10)
    assert names[0] == "AI Agents"
    assert "Sales" in names


def test_get_video_topics(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=["RAG", "LLMs"])
    initialized_db.commit()
    assert store.get_video_topics(initialized_db, video_id="v1") == ["LLMs", "RAG"]


def test_resolve_topic_slugs(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=["AI Agents"])
    initialized_db.commit()
    # Case / spacing variations all collapse via slug.
    assert store.resolve_topic_slugs(
        initialized_db, names=["AI Agents", "ai-agents"]
    ) == ["ai-agents"]
    # Unknown topic is dropped.
    assert store.resolve_topic_slugs(initialized_db, names=["nope"]) == []
    assert store.resolve_topic_slugs(initialized_db, names=[]) == []


# -- knn_search topic filter -----------------------------------------------


def _insert_chunk_with_embedding(
    db, cfg, *, video_id, chunk_index, text, embedding
):
    cursor = db.execute(
        "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text) "
        "VALUES (?, ?, 0.0, 1.0, ?)",
        (video_id, chunk_index, text),
    )
    chunk_id = cursor.lastrowid
    vec_table = f"vec_chunks_{cfg.embedding_dim}"
    db.execute(
        f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, ?)",
        (chunk_id, store.serialize_f32(embedding)),
    )
    return chunk_id


def test_knn_search_with_topic_filter_excludes_other_videos(
    tmp_cfg, initialized_db
):
    # Two videos. v1 tagged with "AI Agents", v2 tagged with "Frontend".
    # Both have a chunk near a query vector. With topic=AI Agents we want only v1.
    _seed_video(initialized_db, video_id="v1", title="Agents", topics=["AI Agents"])
    _seed_video(initialized_db, video_id="v2", title="Front", topics=["Frontend"])

    # Closest vec to query [1,0,0,0]; further: [0,1,0,0]
    _insert_chunk_with_embedding(
        initialized_db, tmp_cfg, video_id="v1", chunk_index=0,
        text="agents passage", embedding=[1.0, 0.0, 0.0, 0.0],
    )
    _insert_chunk_with_embedding(
        initialized_db, tmp_cfg, video_id="v2", chunk_index=0,
        text="frontend passage", embedding=[0.95, 0.05, 0.0, 0.0],
    )
    initialized_db.commit()

    # No filter: returns both, frontend's chunk could be #2.
    unfiltered = store.knn_search(
        initialized_db, tmp_cfg,
        query_embedding=[1.0, 0.0, 0.0, 0.0], limit=5,
    )
    assert {h["video_id"] for h in unfiltered} == {"v1", "v2"}

    # Filtered to AI Agents: only v1.
    filtered = store.knn_search(
        initialized_db, tmp_cfg,
        query_embedding=[1.0, 0.0, 0.0, 0.0], limit=5,
        topic_slugs=["ai-agents"],
    )
    assert [h["video_id"] for h in filtered] == ["v1"]
    assert filtered[0]["text"] == "agents passage"


def test_knn_search_topic_filter_no_match_returns_empty(tmp_cfg, initialized_db):
    _seed_video(initialized_db, video_id="v1", title="Agents", topics=["AI Agents"])
    _insert_chunk_with_embedding(
        initialized_db, tmp_cfg, video_id="v1", chunk_index=0,
        text="x", embedding=[1.0, 0.0, 0.0, 0.0],
    )
    initialized_db.commit()
    out = store.knn_search(
        initialized_db, tmp_cfg,
        query_embedding=[1.0, 0.0, 0.0, 0.0], limit=5,
        topic_slugs=["unrelated-topic"],
    )
    assert out == []


# -- summary helpers --------------------------------------------------------


def test_update_and_get_video_summary(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=[])
    initialized_db.commit()
    assert store.get_video_summary(initialized_db, video_id="v1") is None
    store.update_video_summary(
        initialized_db, video_id="v1", summary="A short summary."
    )
    initialized_db.commit()
    assert store.get_video_summary(initialized_db, video_id="v1") == "A short summary."


def test_videos_missing_topics(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=[])
    _seed_video(initialized_db, video_id="v2", title="B", topics=["X"])
    store.update_video_summary(initialized_db, video_id="v2", summary="ok")
    initialized_db.commit()
    missing = store.videos_missing_topics(initialized_db)
    assert any(v["id"] == "v1" for v in missing)
    assert all(v["id"] != "v2" for v in missing)


def test_videos_missing_topics_excludes_tagged_without_summary(initialized_db):
    # Regression for the infinite re-tag loop: a video that HAS topics but a
    # NULL summary must NOT be re-selected (was picked by the old OR clause).
    _seed_video(initialized_db, video_id="v1", title="A", topics=["AI Agents"])
    # summary deliberately left NULL.
    initialized_db.commit()
    missing = store.videos_missing_topics(initialized_db)
    assert all(v["id"] != "v1" for v in missing)

    # And the inverse: a video with a summary but no topics is also NOT a
    # candidate (it lacks topics but not "both"), matching the documented intent.
    _seed_video(initialized_db, video_id="v2", title="B", topics=[])
    store.update_video_summary(initialized_db, video_id="v2", summary="ok")
    initialized_db.commit()
    missing = store.videos_missing_topics(initialized_db)
    assert all(v["id"] != "v2" for v in missing)

    # A truly bare video (no topics, no summary) is still selected.
    _seed_video(initialized_db, video_id="v3", title="C", topics=[])
    initialized_db.commit()
    missing = store.videos_missing_topics(initialized_db)
    assert any(v["id"] == "v3" for v in missing)


def test_clear_video_topics_removes_links_only(initialized_db):
    _seed_video(initialized_db, video_id="v1", title="A", topics=["AI Agents", "Sales"])
    initialized_db.commit()
    assert store.get_video_topics(initialized_db, video_id="v1") == [
        "AI Agents",
        "Sales",
    ]

    store.clear_video_topics(initialized_db, video_id="v1")
    initialized_db.commit()
    assert store.get_video_topics(initialized_db, video_id="v1") == []
    # The topic rows themselves survive (re-linkable, listed with 0 count).
    by_name = {t["name"]: t for t in store.list_topics(initialized_db)}
    assert by_name["AI Agents"]["video_count"] == 0
    assert by_name["Sales"]["video_count"] == 0

    # Re-linking the same set does not duplicate.
    for name in ["AI Agents", "Sales"]:
        slug = store.upsert_topic(initialized_db, name=name)
        store.link_video_topic(initialized_db, video_id="v1", topic_slug=slug)
    initialized_db.commit()
    assert store.get_video_topics(initialized_db, video_id="v1") == [
        "AI Agents",
        "Sales",
    ]


# -- knn_search limit clamping ---------------------------------------------


def test_knn_search_negative_limit_does_not_crash(tmp_cfg, initialized_db):
    # A negative limit must be clamped to >= 1 before reaching the sqlite-vec
    # `k` bind (which raises OperationalError on k < 0), not crash.
    _seed_video(initialized_db, video_id="v1", title="A", topics=["AI Agents"])
    _insert_chunk_with_embedding(
        initialized_db, tmp_cfg, video_id="v1", chunk_index=0,
        text="passage", embedding=[1.0, 0.0, 0.0, 0.0],
    )
    initialized_db.commit()

    # Non-topic path.
    out = store.knn_search(
        initialized_db, tmp_cfg, query_embedding=[1.0, 0.0, 0.0, 0.0], limit=-1
    )
    assert len(out) == 1
    assert out[0]["text"] == "passage"

    # Topic path.
    out_topic = store.knn_search(
        initialized_db, tmp_cfg, query_embedding=[1.0, 0.0, 0.0, 0.0], limit=-5,
        topic_slugs=["ai-agents"],
    )
    assert len(out_topic) == 1
    assert out_topic[0]["text"] == "passage"


def test_knn_search_topic_filter_recall_beyond_global_window(
    tmp_cfg, initialized_db
):
    # Regression for the over-fetch bug: many off-topic chunks rank globally
    # nearest, but the single on-topic chunk (ranked far outside any fixed
    # 50-row window) must still be returned because the topic filter is pushed
    # into the KNN candidate set rather than applied as a post-filter.
    _seed_video(initialized_db, video_id="vt", title="Topic", topics=["AI Agents"])
    _seed_video(initialized_db, video_id="vo", title="Other", topics=["Frontend"])

    query = [1.0, 0.0, 0.0, 0.0]
    # One on-topic chunk that is only moderately close to the query.
    _insert_chunk_with_embedding(
        initialized_db, tmp_cfg, video_id="vt", chunk_index=0,
        text="on topic but distant", embedding=[0.5, 0.5, 0.0, 0.0],
    )
    # Lots of off-topic chunks that are all *closer* to the query, so they
    # would fill any global over-fetch window and crowd the on-topic chunk out.
    for i in range(80):
        _insert_chunk_with_embedding(
            initialized_db, tmp_cfg, video_id="vo", chunk_index=i,
            text=f"off topic {i}", embedding=[1.0, 0.0, 0.0, 0.0],
        )
    initialized_db.commit()

    filtered = store.knn_search(
        initialized_db, tmp_cfg, query_embedding=query, limit=5,
        topic_slugs=["ai-agents"],
    )
    assert [h["video_id"] for h in filtered] == ["vt"]
    assert filtered[0]["text"] == "on topic but distant"
