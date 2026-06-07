"""SQLite + sqlite-vec storage layer."""

from __future__ import annotations

import shutil
import sqlite3
import struct
import re
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlite_vec

from ..config import Config

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_VEC_TABLE_RE = re.compile(r"^vec_chunks_(\d+)$")
_SYNTH_VEC_TABLE_RE = re.compile(r"^vec_synth_(\d+)$")


def serialize_f32(vector: Sequence[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def _vec_table_name(dim: int) -> str:
    return f"vec_chunks_{dim}"


def _synth_vec_table_name(dim: int) -> str:
    # Deliberately NOT 'vec_chunks_*' so list_vec_tables (chunk-embedding
    # removal) never touches synthesis vectors.
    return f"vec_synth_{dim}"


def list_vec_tables(db: sqlite3.Connection) -> list[str]:
    rows = db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'vec_chunks_%'"
    ).fetchall()
    return [
        row[0]
        for row in rows
        if isinstance(row[0], str) and _VEC_TABLE_RE.fullmatch(row[0])
    ]


def list_synth_vec_tables(db: sqlite3.Connection) -> list[str]:
    """All vec_synth_<dim> tables across dims (for cross-dim synthesis cleanup)."""
    rows = db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'vec_synth_%'"
    ).fetchall()
    return [
        row[0]
        for row in rows
        if isinstance(row[0], str) and _SYNTH_VEC_TABLE_RE.fullmatch(row[0])
    ]


def connect(cfg: Config) -> sqlite3.Connection:
    db = sqlite3.connect(cfg.db_path)
    db.row_factory = sqlite3.Row
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.execute("PRAGMA foreign_keys = ON")
    return db


def _column_exists(db: sqlite3.Connection, table: str, column: str) -> bool:
    rows = db.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row["name"] == column for row in rows)


def init_db(cfg: Config) -> None:
    schema = _SCHEMA_PATH.read_text()
    with connect(cfg) as db:
        db.executescript(schema)
        # Idempotent column migration: older DBs lack `summary`.
        if not _column_exists(db, "videos", "summary"):
            db.execute("ALTER TABLE videos ADD COLUMN summary TEXT")
        if not _column_exists(db, "videos", "has_frames"):
            db.execute(
                "ALTER TABLE videos ADD COLUMN has_frames INTEGER NOT NULL DEFAULT 0"
            )
        # F5: chunks may be transcript- or vision-frame-sourced.
        if not _column_exists(db, "chunks", "source"):
            db.execute(
                "ALTER TABLE chunks ADD COLUMN source TEXT NOT NULL DEFAULT 'transcript'"
            )
        if not _column_exists(db, "chunks", "frame_path"):
            db.execute("ALTER TABLE chunks ADD COLUMN frame_path TEXT")
        db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {_vec_table_name(cfg.embedding_dim)} "
            f"USING vec0(embedding float[{cfg.embedding_dim}])"
        )
        db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {_synth_vec_table_name(cfg.embedding_dim)} "
            f"USING vec0(embedding float[{cfg.embedding_dim}])"
        )
        db.commit()


@contextmanager
def transaction(cfg: Config):
    db = connect(cfg)
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def video_exists(db: sqlite3.Connection, video_id: str) -> bool:
    row = db.execute("SELECT 1 FROM videos WHERE id = ?", (video_id,)).fetchone()
    return row is not None


def video_has_embeddings(
    db: sqlite3.Connection, cfg: Config, *, video_id: str
) -> bool:
    vec_table = _vec_table_name(cfg.embedding_dim)
    row = db.execute(
        f"""
        SELECT 1
        FROM chunks AS c
        JOIN {vec_table} AS vc ON vc.rowid = c.id
        WHERE c.video_id = ?
        LIMIT 1
        """,
        (video_id,),
    ).fetchone()
    return row is not None


def _remove_chunk_embeddings(
    db: sqlite3.Connection, *, chunk_ids: Sequence[int]
) -> None:
    if not chunk_ids:
        return

    placeholders = ",".join("?" * len(chunk_ids))
    for vec_table in list_vec_tables(db):
        db.execute(
            f"DELETE FROM {vec_table} WHERE rowid IN ({placeholders})",
            chunk_ids,
        )


def insert_video(
    db: sqlite3.Connection,
    *,
    video_id: str,
    url: str,
    title: str,
    channel: str,
    channel_id: str | None,
    published_at: str | None,
    duration_s: int | None,
    transcript_source: str,
    summary: str | None = None,
) -> None:
    db.execute(
        """
        INSERT INTO videos (
            id, url, title, channel, channel_id, published_at,
            duration_s, transcript_source, ingested_at, summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            video_id,
            url,
            title,
            channel,
            channel_id,
            published_at,
            duration_s,
            transcript_source,
            datetime.now(timezone.utc).isoformat(),
            summary,
        ),
    )


def insert_embeddings_only(
    db: sqlite3.Connection,
    cfg: Config,
    *,
    chunk_id_embeddings: Iterable[tuple[int, Sequence[float]]],
) -> int:
    """Insert embeddings for already-existing chunks (used during reindex).

    Each tuple is (chunk_id, embedding). The chunk row must already exist;
    this only writes into the current-dim vec table.
    """
    vec_table = _vec_table_name(cfg.embedding_dim)
    count = 0
    for chunk_id, embedding in chunk_id_embeddings:
        db.execute(
            f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, ?)",
            (chunk_id, serialize_f32(embedding)),
        )
        count += 1
    return count


def fetch_chunks_for_video(
    db: sqlite3.Connection, *, video_id: str
) -> list[dict[str, Any]]:
    rows = db.execute(
        "SELECT id, chunk_index, start_s, end_s, text, source FROM chunks "
        "WHERE video_id = ? ORDER BY chunk_index",
        (video_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_frame_chunks(
    db: sqlite3.Connection, *, video_id: str
) -> list[tuple[float | None, str | None, str]]:
    """(timestamp_s, frame_path, description_text) for a video's 'frame' chunks.

    Ordered by chunk_index. Used to preserve + re-embed frame chunks across a
    dim-change re-ingest, so on-screen content stays searchable at the new dim.
    """
    rows = db.execute(
        "SELECT start_s, frame_path, text FROM chunks "
        "WHERE video_id = ? AND source = 'frame' ORDER BY chunk_index",
        (video_id,),
    ).fetchall()
    return [(r["start_s"], r["frame_path"], r["text"]) for r in rows]


def insert_chunks_with_embeddings(
    db: sqlite3.Connection,
    cfg: Config,
    *,
    video_id: str,
    chunks: Iterable[tuple[int, float | None, float | None, str, Sequence[float]]],
) -> int:
    """Insert (chunk_index, start_s, end_s, text, embedding) rows.

    The chunk's autoincrement id is used as rowid in the vec table.
    Returns the number of chunks inserted.
    """
    vec_table = _vec_table_name(cfg.embedding_dim)
    count = 0
    for chunk_index, start_s, end_s, text, embedding in chunks:
        cursor = db.execute(
            "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text) "
            "VALUES (?, ?, ?, ?, ?)",
            (video_id, chunk_index, start_s, end_s, text),
        )
        chunk_id = cursor.lastrowid
        db.execute(
            f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, ?)",
            (chunk_id, serialize_f32(embedding)),
        )
        count += 1
    return count


def max_chunk_index(db: sqlite3.Connection, *, video_id: str) -> int:
    """Largest chunk_index for a video, or -1 if it has none.

    Frame chunks continue the video's chunk_index namespace after its
    transcript chunks, so they share one contiguous index space.
    """
    row = db.execute(
        "SELECT MAX(chunk_index) FROM chunks WHERE video_id = ?", (video_id,)
    ).fetchone()
    return row[0] if row and row[0] is not None else -1


def insert_frame_chunks(
    db: sqlite3.Connection,
    cfg: Config,
    *,
    video_id: str,
    frame_chunks: Iterable[tuple[float, str, str, Sequence[float]]],
) -> int:
    """Insert vision-described key frames as searchable 'frame' chunks.

    Each tuple is (timestamp_s, frame_path, description_text, embedding). The
    description becomes a chunk with source='frame', start_s=end_s=timestamp,
    chunk_index continuing after the video's transcript chunks, and its
    embedding lands in the current-dim vec table — so on-screen content is
    KNN-searchable just like transcript text. Returns the number inserted.
    """
    vec_table = _vec_table_name(cfg.embedding_dim)
    next_index = max_chunk_index(db, video_id=video_id) + 1
    count = 0
    for ts, frame_path, text, embedding in frame_chunks:
        cursor = db.execute(
            "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text, "
            "source, frame_path) VALUES (?, ?, ?, ?, ?, 'frame', ?)",
            (video_id, next_index, ts, ts, text, str(frame_path)),
        )
        db.execute(
            f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, ?)",
            (cursor.lastrowid, serialize_f32(embedding)),
        )
        next_index += 1
        count += 1
    return count


def remove_frame_chunks(
    db: sqlite3.Connection, cfg: Config, *, video_id: str
) -> int:
    """Delete a video's 'frame' chunks + their embeddings (idempotent re-describe).

    Leaves transcript chunks and the frames table (JPEG rows) untouched.
    """
    chunk_ids = [
        row[0]
        for row in db.execute(
            "SELECT id FROM chunks WHERE video_id = ? AND source = 'frame'",
            (video_id,),
        ).fetchall()
    ]
    _remove_chunk_embeddings(db, chunk_ids=chunk_ids)
    db.execute(
        "DELETE FROM chunks WHERE video_id = ? AND source = 'frame'", (video_id,)
    )
    return len(chunk_ids)


def knn_search(
    db: sqlite3.Connection,
    cfg: Config,
    *,
    query_embedding: Sequence[float],
    limit: int,
    topic_slugs: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """KNN search over chunk embeddings, optionally filtered by topic.

    When `topic_slugs` is provided, the result set is restricted to chunks
    whose video is tagged with at least one of those topics. The topic filter
    is pushed into the vec MATCH via a `rowid IN (...)` pre-filter (supported
    by the pinned sqlite-vec 0.1.9), so the KNN ranks only the topic-scoped
    candidate chunks. This keeps recall correct as the KB grows — no relevant
    topic chunk can be dropped by a global over-fetch window.

    `limit` is clamped to >= 1 before it reaches the vec `k` bind: sqlite-vec
    raises on a negative k, so a defensive floor keeps callers from crashing.
    """
    vec_table = _vec_table_name(cfg.embedding_dim)
    k = max(limit, 1)

    if not topic_slugs:
        rows = db.execute(
            f"""
            SELECT
                v.title       AS video_title,
                v.channel     AS channel,
                v.url         AS video_url,
                v.id          AS video_id,
                c.text        AS text,
                c.start_s     AS start_s,
                c.end_s       AS end_s,
                c.source      AS source,
                c.frame_path  AS frame_path,
                vc.distance   AS distance
            FROM {vec_table} AS vc
            JOIN chunks AS c ON c.id = vc.rowid
            JOIN videos AS v ON v.id = c.video_id
            WHERE vc.embedding MATCH ?
              AND k = ?
            ORDER BY vc.distance
            """,
            (serialize_f32(query_embedding), k),
        ).fetchall()
        return [dict(r) for r in rows]

    placeholders = ",".join("?" * len(topic_slugs))
    rows = db.execute(
        f"""
        SELECT
            v.title       AS video_title,
            v.channel     AS channel,
            v.url         AS video_url,
            v.id          AS video_id,
            c.text        AS text,
            c.start_s     AS start_s,
            c.end_s       AS end_s,
            c.source      AS source,
            c.frame_path  AS frame_path,
            vc.distance   AS distance
        FROM {vec_table} AS vc
        JOIN chunks AS c ON c.id = vc.rowid
        JOIN videos AS v ON v.id = c.video_id
        WHERE vc.embedding MATCH ?
          AND k = ?
          AND vc.rowid IN (
              SELECT c2.id
              FROM chunks AS c2
              JOIN video_topics AS vt ON vt.video_id = c2.video_id
              WHERE vt.topic_slug IN ({placeholders})
          )
        ORDER BY vc.distance
        """,
        (
            serialize_f32(query_embedding),
            k,
            *topic_slugs,
        ),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------

_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    """Normalize a topic name to a stable, comparable slug.

    Examples:
      "AI Agents"  -> "ai-agents"
      "AI agent"   -> "ai-agent"      (note: distinct from above by design)
      "RAG / LLMs" -> "rag-llms"
    """
    lowered = name.strip().lower()
    slug = _SLUG_PATTERN.sub("-", lowered).strip("-")
    return slug


def upsert_topic(db: sqlite3.Connection, *, name: str) -> str:
    """Insert the topic if its slug is new, return the slug.

    The first sighting's `name` becomes the canonical display name.
    Later insertions with a slug-identical name are no-ops.
    """
    slug = slugify(name)
    if not slug:
        raise ValueError(f"Empty slug for topic name {name!r}")
    db.execute(
        "INSERT OR IGNORE INTO topics (slug, name, created_at) VALUES (?, ?, ?)",
        (slug, name.strip(), datetime.now(timezone.utc).isoformat()),
    )
    return slug


def link_video_topic(
    db: sqlite3.Connection, *, video_id: str, topic_slug: str
) -> None:
    db.execute(
        "INSERT OR IGNORE INTO video_topics (video_id, topic_slug) VALUES (?, ?)",
        (video_id, topic_slug),
    )


def get_video_topics(
    db: sqlite3.Connection, *, video_id: str
) -> list[str]:
    rows = db.execute(
        """
        SELECT t.name
        FROM video_topics vt
        JOIN topics t ON t.slug = vt.topic_slug
        WHERE vt.video_id = ?
        ORDER BY t.name
        """,
        (video_id,),
    ).fetchall()
    return [r[0] for r in rows]


def list_topics(db: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = db.execute(
        """
        SELECT t.slug, t.name, COUNT(vt.video_id) AS video_count
        FROM topics t
        LEFT JOIN video_topics vt ON vt.topic_slug = t.slug
        GROUP BY t.slug, t.name
        ORDER BY video_count DESC, t.name
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_topic_frequencies(
    db: sqlite3.Connection, *, limit: int = 30
) -> list[str]:
    """Top-N existing topic *names* by frequency, for tagger context."""
    rows = db.execute(
        """
        SELECT t.name, COUNT(vt.video_id) AS c
        FROM topics t
        LEFT JOIN video_topics vt ON vt.topic_slug = t.slug
        GROUP BY t.slug, t.name
        ORDER BY c DESC, t.name
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [r[0] for r in rows]


def resolve_topic_slugs(
    db: sqlite3.Connection, *, names: Sequence[str]
) -> list[str]:
    """Resolve free-form topic names to slugs that actually exist in the DB.

    Names that don't match any stored slug are silently dropped — this keeps
    the search call site simple (Claude can guess; we ignore misses).
    """
    if not names:
        return []
    candidate_slugs = {slugify(n) for n in names if slugify(n)}
    if not candidate_slugs:
        return []
    placeholders = ",".join("?" * len(candidate_slugs))
    rows = db.execute(
        f"SELECT slug FROM topics WHERE slug IN ({placeholders})",
        list(candidate_slugs),
    ).fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Concepts (specific ideas/claims; finer than topics, with per-video notes)
# ---------------------------------------------------------------------------


def upsert_concept(db: sqlite3.Connection, *, name: str) -> str:
    """Insert the concept if its slug is new; return the slug. Mirrors upsert_topic."""
    slug = slugify(name)
    if not slug:
        raise ValueError(f"Empty slug for concept name {name!r}")
    db.execute(
        "INSERT OR IGNORE INTO concepts (slug, name, created_at) VALUES (?, ?, ?)",
        (slug, name.strip(), datetime.now(timezone.utc).isoformat()),
    )
    return slug


def link_video_concept(
    db: sqlite3.Connection,
    *,
    video_id: str,
    concept_slug: str,
    note: str | None = None,
) -> None:
    """Link a video to a concept with its per-video note (upserts the note)."""
    db.execute(
        "INSERT INTO video_concepts (video_id, concept_slug, note) VALUES (?, ?, ?) "
        "ON CONFLICT(video_id, concept_slug) DO UPDATE SET note = excluded.note",
        (video_id, concept_slug, note),
    )


def get_video_concepts(
    db: sqlite3.Connection, *, video_id: str
) -> list[dict[str, Any]]:
    """A video's concepts as [{name, note}], ordered by name."""
    rows = db.execute(
        """
        SELECT c.name AS name, vc.note AS note
        FROM video_concepts vc
        JOIN concepts c ON c.slug = vc.concept_slug
        WHERE vc.video_id = ?
        ORDER BY c.name
        """,
        (video_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def clear_video_concepts(db: sqlite3.Connection, *, video_id: str) -> None:
    """Remove all concept links for a video (re-tag idempotency)."""
    db.execute("DELETE FROM video_concepts WHERE video_id = ?", (video_id,))


def get_concept_frequencies(
    db: sqlite3.Connection, *, limit: int = 30
) -> list[str]:
    """Top-N existing concept *names* by frequency, for tagger vocab priming."""
    rows = db.execute(
        """
        SELECT c.name, COUNT(vc.video_id) AS n
        FROM concepts c
        LEFT JOIN video_concepts vc ON vc.concept_slug = c.slug
        GROUP BY c.slug, c.name
        ORDER BY n DESC, c.name
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Concept synthesis: evolving cross-video summaries, embedded + searchable
# ---------------------------------------------------------------------------


def count_concept_contributions(db: sqlite3.Connection, *, concept_slug: str) -> int:
    row = db.execute(
        "SELECT COUNT(*) FROM video_concepts WHERE concept_slug = ?", (concept_slug,)
    ).fetchone()
    return row[0] if row else 0


def get_concept_contributions(
    db: sqlite3.Connection, *, concept_slug: str
) -> list[dict[str, Any]]:
    """A concept's per-video contributions [{video_id, title, channel, note}]."""
    rows = db.execute(
        """
        SELECT vc.video_id AS video_id, v.title AS title,
               v.channel AS channel, vc.note AS note
        FROM video_concepts vc
        JOIN videos v ON v.id = vc.video_id
        WHERE vc.concept_slug = ?
        ORDER BY v.ingested_at
        """,
        (concept_slug,),
    ).fetchall()
    return [dict(r) for r in rows]


def upsert_concept_synthesis(
    db: sqlite3.Connection,
    cfg: Config,
    *,
    concept_slug: str,
    synthesis: str,
    embedding: Sequence[float],
    contribution_count: int,
) -> None:
    """Store/replace a concept's synthesis text and its embedding (re-embedded
    on every rewrite so the vector never drifts from the text)."""
    db.execute(
        "INSERT INTO concept_synthesis "
        "(concept_slug, synthesis, contribution_count, updated_at) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT(concept_slug) DO UPDATE SET "
        "synthesis = excluded.synthesis, "
        "contribution_count = excluded.contribution_count, "
        "updated_at = excluded.updated_at",
        (
            concept_slug,
            synthesis,
            contribution_count,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    synth_id = db.execute(
        "SELECT id FROM concept_synthesis WHERE concept_slug = ?", (concept_slug,)
    ).fetchone()[0]
    vec_table = _synth_vec_table_name(cfg.embedding_dim)
    db.execute(f"DELETE FROM {vec_table} WHERE rowid = ?", (synth_id,))
    db.execute(
        f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, ?)",
        (synth_id, serialize_f32(embedding)),
    )


def search_synthesis(
    db: sqlite3.Connection,
    cfg: Config,
    *,
    query_embedding: Sequence[float],
    limit: int,
) -> list[dict[str, Any]]:
    """KNN over concept-synthesis vectors. Returns compiled cross-video overviews
    ranked alongside raw chunks by the same metric."""
    vec_table = _synth_vec_table_name(cfg.embedding_dim)
    k = max(limit, 1)
    rows = db.execute(
        f"""
        SELECT c.name              AS concept_name,
               cs.synthesis         AS synthesis,
               cs.contribution_count AS contribution_count,
               vs.distance          AS distance
        FROM {vec_table} AS vs
        JOIN concept_synthesis AS cs ON cs.id = vs.rowid
        JOIN concepts AS c ON c.slug = cs.concept_slug
        WHERE vs.embedding MATCH ?
          AND k = ?
        ORDER BY vs.distance
        """,
        (serialize_f32(query_embedding), k),
    ).fetchall()
    return [dict(r) for r in rows]


def get_video_concept_slugs(db: sqlite3.Connection, *, video_id: str) -> list[str]:
    """Concept slugs a video currently contributes to (read before unlinking)."""
    return [
        r[0]
        for r in db.execute(
            "SELECT concept_slug FROM video_concepts WHERE video_id = ?", (video_id,)
        ).fetchall()
    ]


def delete_concept_syntheses(
    db: sqlite3.Connection, cfg: Config, *, concept_slugs: Iterable[str]
) -> None:
    """Invalidate (delete) syntheses + their embeddings for the given concepts.

    Called when a concept's contribution set changes (video removal or a re-tag
    that drops the concept) so search never returns a synthesis that quotes
    content no longer in the KB. The synthesis regenerates the next time an
    ingest touches the concept.
    """
    slugs = list(dict.fromkeys(concept_slugs))
    if not slugs:
        return
    placeholders = ",".join("?" * len(slugs))
    ids = [
        r[0]
        for r in db.execute(
            f"SELECT id FROM concept_synthesis WHERE concept_slug IN ({placeholders})",
            slugs,
        ).fetchall()
    ]
    # Clean the vectors across ALL dims (symmetric with _remove_chunk_embeddings),
    # so a synthesis deleted after a dim change doesn't leave an orphan row in an
    # old-dim vec_synth table.
    for vec_table in list_synth_vec_tables(db):
        for synth_id in ids:
            db.execute(f"DELETE FROM {vec_table} WHERE rowid = ?", (synth_id,))
    db.execute(
        f"DELETE FROM concept_synthesis WHERE concept_slug IN ({placeholders})", slugs
    )


def concepts_missing_synthesis(
    db: sqlite3.Connection,
) -> list[tuple[str, str]]:
    """(slug, name) for concepts that warrant a synthesis (>=2 noted
    contributions) but have none — e.g. after a removal invalidated it. Used by
    reindex to regenerate."""
    rows = db.execute(
        """
        SELECT c.slug, c.name
        FROM concepts c
        JOIN video_concepts vc
          ON vc.concept_slug = c.slug AND TRIM(COALESCE(vc.note, '')) <> ''
        LEFT JOIN concept_synthesis cs ON cs.concept_slug = c.slug
        WHERE cs.id IS NULL
        GROUP BY c.slug, c.name
        HAVING COUNT(*) >= 2
        """
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def update_video_metadata(
    db: sqlite3.Connection,
    *,
    video_id: str,
    url: str,
    title: str,
    channel: str,
    channel_id: str | None,
    published_at: str | None,
    duration_s: int | None,
    transcript_source: str,
) -> None:
    """Refresh an existing video's metadata without touching summary/topics.

    Used on the re-embed path: the row is preserved (so cascaded topics and
    frames survive) but its fetched metadata is brought up to date.
    """
    db.execute(
        """
        UPDATE videos SET
            url = ?,
            title = ?,
            channel = ?,
            channel_id = ?,
            published_at = ?,
            duration_s = ?,
            transcript_source = ?
        WHERE id = ?
        """,
        (
            url,
            title,
            channel,
            channel_id,
            published_at,
            duration_s,
            transcript_source,
            video_id,
        ),
    )


def update_video_summary(
    db: sqlite3.Connection, *, video_id: str, summary: str | None
) -> None:
    db.execute(
        "UPDATE videos SET summary = ? WHERE id = ?",
        (summary, video_id),
    )


def get_video_summary(
    db: sqlite3.Connection, *, video_id: str
) -> str | None:
    row = db.execute(
        "SELECT summary FROM videos WHERE id = ?", (video_id,)
    ).fetchone()
    return row[0] if row else None


def videos_missing_topics(db: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return videos that have neither summary nor topics — backfill candidates.

    A video is a candidate only when it lacks BOTH a summary AND any topic
    links. Using AND (not OR) means a video that already has topics but a null
    summary is not re-selected on every run, which would otherwise re-bill the
    LLM and accumulate duplicate topic links.
    """
    rows = db.execute(
        """
        SELECT v.id, v.title, v.channel
        FROM videos v
        LEFT JOIN video_topics vt ON vt.video_id = v.id
        GROUP BY v.id
        HAVING v.summary IS NULL AND COUNT(vt.video_id) = 0
        ORDER BY v.ingested_at
        """
    ).fetchall()
    return [dict(r) for r in rows]


def clear_video_topics(db: sqlite3.Connection, *, video_id: str) -> None:
    """Remove all topic links for a video (re-tag idempotency).

    Topic rows in `topics` are left intact; only the join rows are dropped so
    a re-tag replaces, rather than accumulates, a video's topic set.
    """
    db.execute("DELETE FROM video_topics WHERE video_id = ?", (video_id,))


def get_existing_video_ids(
    db: sqlite3.Connection, ids: Iterable[str]
) -> set[str]:
    """Return the subset of `ids` that are already stored in the videos table."""
    id_list = list(ids)
    if not id_list:
        return set()
    placeholders = ",".join("?" for _ in id_list)
    rows = db.execute(
        f"SELECT id FROM videos WHERE id IN ({placeholders})", id_list
    ).fetchall()
    return {row["id"] for row in rows}


def list_videos(
    db: sqlite3.Connection, *, channel: str | None = None
) -> list[dict[str, Any]]:
    if channel:
        rows = db.execute(
            "SELECT id, title, channel, url, published_at, duration_s, "
            "transcript_source, ingested_at, summary "
            "FROM videos WHERE channel = ? ORDER BY ingested_at DESC",
            (channel,),
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT id, title, channel, url, published_at, duration_s, "
            "transcript_source, ingested_at, summary "
            "FROM videos ORDER BY channel, ingested_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_video(db: sqlite3.Connection, *, video_id: str) -> dict[str, Any] | None:
    """Return a single video's metadata row, or None if it isn't stored."""
    row = db.execute(
        "SELECT id, title, channel, url, published_at, duration_s, "
        "transcript_source, summary FROM videos WHERE id = ?",
        (video_id,),
    ).fetchone()
    return dict(row) if row else None


def prune_orphan_topics(db: sqlite3.Connection) -> int:
    """Delete topic rows with no remaining video links (keeps list_topics /
    vocab priming free of zero-reference clutter). Returns rows removed."""
    cur = db.execute(
        "DELETE FROM topics WHERE slug NOT IN (SELECT topic_slug FROM video_topics)"
    )
    return cur.rowcount or 0


def prune_orphan_concepts(db: sqlite3.Connection, cfg: Config) -> int:
    """Delete concept rows with no remaining video links, cleaning their
    syntheses (text + vectors) too so no orphan vec_synth row survives."""
    orphans = [
        r[0]
        for r in db.execute(
            "SELECT slug FROM concepts "
            "WHERE slug NOT IN (SELECT concept_slug FROM video_concepts)"
        ).fetchall()
    ]
    if not orphans:
        return 0
    delete_concept_syntheses(db, cfg, concept_slugs=orphans)
    placeholders = ",".join("?" * len(orphans))
    db.execute(f"DELETE FROM concepts WHERE slug IN ({placeholders})", orphans)
    return len(orphans)


def remove_video(
    db: sqlite3.Connection, cfg: Config, *, video_id: str
) -> tuple[int, list[str]]:
    """Remove a video and all its chunks/embeddings (DB only).

    Returns ``(chunks_removed, frame_dir_video_ids)``. The on-disk frame
    directories are NOT deleted here: doing so inside the DB transaction would
    leave dangling has_frames=1 rows pointing at deleted JPEGs if the
    transaction later rolls back. The caller must rmtree the returned dirs via
    :func:`delete_frame_dirs` AFTER the transaction commits.
    """
    chunk_ids = [
        row[0]
        for row in db.execute(
            "SELECT id FROM chunks WHERE video_id = ?", (video_id,)
        ).fetchall()
    ]
    _remove_chunk_embeddings(db, chunk_ids=chunk_ids)
    # Capture the concepts this video fed BEFORE the cascade drops the links,
    # then invalidate their (now-stale) syntheses after the delete.
    affected_concepts = get_video_concept_slugs(db, video_id=video_id)
    db.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    delete_concept_syntheses(db, cfg, concept_slugs=affected_concepts)
    # Drop now-orphaned topics/concepts so the coverage map and tag/concept
    # vocab priming don't accumulate zero-reference entries.
    prune_orphan_topics(db)
    prune_orphan_concepts(db, cfg)
    return len(chunk_ids), [video_id]


def remove_video_chunks_only(
    db: sqlite3.Connection, *, video_id: str
) -> int:
    """Delete only a video's chunks + their embeddings, leaving the video row,
    its topic links, and frames (rows and on-disk JPEGs) intact.

    Used by the re-embed path: when a video exists but lacks embeddings at the
    current dim, we re-create chunks/embeddings without cascading away the
    previously-computed topics and frames. Returns chunks removed.
    """
    chunk_ids = [
        row[0]
        for row in db.execute(
            "SELECT id FROM chunks WHERE video_id = ?", (video_id,)
        ).fetchall()
    ]
    _remove_chunk_embeddings(db, chunk_ids=chunk_ids)
    db.execute("DELETE FROM chunks WHERE video_id = ?", (video_id,))
    return len(chunk_ids)


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def _remove_frames_dir(cfg: Config, *, video_id: str) -> None:
    target = cfg.frames_dir / video_id
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def delete_frame_dirs(cfg: Config, *, video_ids: Iterable[str]) -> None:
    """Delete the on-disk frame directories for the given video ids.

    Intended to be called by removal callers AFTER their DB transaction has
    committed, so a rolled-back transaction never orphans deleted JPEGs.
    """
    for video_id in video_ids:
        _remove_frames_dir(cfg, video_id=video_id)


def video_has_frames(db: sqlite3.Connection, *, video_id: str) -> bool:
    row = db.execute(
        "SELECT has_frames FROM videos WHERE id = ?", (video_id,)
    ).fetchone()
    return bool(row and row[0])


def set_video_has_frames(
    db: sqlite3.Connection, *, video_id: str, has_frames: bool
) -> None:
    db.execute(
        "UPDATE videos SET has_frames = ? WHERE id = ?",
        (1 if has_frames else 0, video_id),
    )


def insert_frames(
    db: sqlite3.Connection,
    *,
    video_id: str,
    frames: Iterable[tuple[int, float, str]],
) -> int:
    """Insert (frame_index, timestamp_s, path) rows for a video. Returns count."""
    count = 0
    for frame_index, timestamp_s, path in frames:
        db.execute(
            "INSERT INTO frames (video_id, frame_index, timestamp_s, path) "
            "VALUES (?, ?, ?, ?)",
            (video_id, frame_index, timestamp_s, path),
        )
        count += 1
    return count


def remove_frames(
    db: sqlite3.Connection, cfg: Config, *, video_id: str
) -> int:
    """Delete a video's frame rows and flip has_frames=0; returns the count.

    The on-disk frames directory is NOT removed here. Like :func:`remove_video`,
    rmtree-ing inside the DB transaction would orphan deleted JPEGs against a
    surviving has_frames=1 row if the transaction later rolls back. The caller
    must delete the dir via :func:`delete_frame_dirs` after the commit.
    """
    cursor = db.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
    db.execute(
        "UPDATE videos SET has_frames = 0 WHERE id = ?", (video_id,)
    )
    return cursor.rowcount or 0


def fetch_frames_in_window(
    db: sqlite3.Connection,
    *,
    video_id: str,
    start_s: float,
    end_s: float,
) -> list[dict[str, Any]]:
    """Frames whose timestamp falls inside [start_s, end_s], ordered."""
    rows = db.execute(
        "SELECT timestamp_s, path FROM frames "
        "WHERE video_id = ? AND timestamp_s BETWEEN ? AND ? "
        "ORDER BY timestamp_s",
        (video_id, start_s, end_s),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_nearest_frame(
    db: sqlite3.Connection,
    *,
    video_id: str,
    target_s: float,
    max_offset_s: float,
) -> dict[str, Any] | None:
    """The single frame nearest to target_s, within ±max_offset_s. None if none."""
    row = db.execute(
        "SELECT timestamp_s, path, ABS(timestamp_s - ?) AS gap "
        "FROM frames WHERE video_id = ? AND ABS(timestamp_s - ?) <= ? "
        "ORDER BY gap LIMIT 1",
        (target_s, video_id, target_s, max_offset_s),
    ).fetchone()
    return dict(row) if row else None


def list_videos_for_target(
    db: sqlite3.Connection, *, target: str
) -> list[str]:
    """Resolve a CLI target (video id or '@Channel Name') to a list of video ids."""
    if target.startswith("@"):
        channel = target[1:]
        rows = db.execute(
            "SELECT id FROM videos WHERE channel = ? ORDER BY ingested_at",
            (channel,),
        ).fetchall()
        return [r[0] for r in rows]
    row = db.execute("SELECT id FROM videos WHERE id = ?", (target,)).fetchone()
    return [row[0]] if row else []


def remove_channel(
    db: sqlite3.Connection, cfg: Config, *, channel: str
) -> tuple[int, int, list[str]]:
    """Remove all videos for a channel (DB only).

    Returns ``(videos_removed, chunks_removed, frame_dir_video_ids)``. As with
    :func:`remove_video`, the on-disk frame directories are returned for the
    caller to rmtree via :func:`delete_frame_dirs` after the transaction
    commits — never inside it.
    """
    video_ids = [
        row[0]
        for row in db.execute(
            "SELECT id FROM videos WHERE channel = ?", (channel,)
        ).fetchall()
    ]
    total_chunks = 0
    for vid in video_ids:
        chunks, _ = remove_video(db, cfg, video_id=vid)
        total_chunks += chunks
    return len(video_ids), total_chunks, video_ids
