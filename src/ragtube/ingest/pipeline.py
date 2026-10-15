"""End-to-end ingestion pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from ..config import Config, load_config
from ..embed.openai import EmbeddingClient
from ..store import db as store
from ..topics.tagger import (
    TaggerError,
    TaggingClient,
    VideoTags,
    build_excerpt,
    build_excerpt_from_text,
)
from .chunker import Chunk, Segment, chunk_segments
from .frames import FrameExtractionError, extract_frames
from .vision import VisionDescriber, VisionError
from .transcripts import fetch_transcript
from .youtube import expand_url_to_video_ids, fetch_video_metadata

log = logging.getLogger("ragtube.ingest")


@dataclass
class IngestReport:
    url: str = ""
    new_videos: list[str] = field(default_factory=list)
    skipped_videos: list[str] = field(default_factory=list)
    failed_videos: list[tuple[str, str]] = field(default_factory=list)
    total_chunks: int = 0

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "new_videos": self.new_videos,
            "skipped_videos": self.skipped_videos,
            "failed_videos": [
                {"video_id": vid, "error": err} for vid, err in self.failed_videos
            ],
            "total_chunks": self.total_chunks,
        }


@dataclass
class ReindexReport:
    reindexed_videos: list[str] = field(default_factory=list)
    skipped_videos: list[str] = field(default_factory=list)
    failed_videos: list[tuple[str, str]] = field(default_factory=list)
    total_chunks: int = 0

    def to_dict(self) -> dict:
        return {
            "reindexed_videos": self.reindexed_videos,
            "skipped_videos": self.skipped_videos,
            "failed_videos": [
                {"video_id": vid, "error": err} for vid, err in self.failed_videos
            ],
            "total_chunks": self.total_chunks,
        }


@dataclass
class FramesReport:
    framed_videos: list[str] = field(default_factory=list)
    skipped_videos: list[str] = field(default_factory=list)
    failed_videos: list[tuple[str, str]] = field(default_factory=list)
    total_frames: int = 0

    def to_dict(self) -> dict:
        return {
            "framed_videos": self.framed_videos,
            "skipped_videos": self.skipped_videos,
            "failed_videos": [
                {"video_id": vid, "error": err} for vid, err in self.failed_videos
            ],
            "total_frames": self.total_frames,
        }


@dataclass
class BackfillTopicsReport:
    tagged_videos: list[str] = field(default_factory=list)
    skipped_videos: list[str] = field(default_factory=list)
    failed_videos: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tagged_videos": self.tagged_videos,
            "skipped_videos": self.skipped_videos,
            "failed_videos": [
                {"video_id": vid, "error": err} for vid, err in self.failed_videos
            ],
        }


def _try_tag(
    *,
    cfg: Config,
    tagger: TaggingClient | None,
    title: str,
    channel: str,
    excerpt: str,
    existing_topics: list[str],
    existing_concepts: list[str] | None = None,
) -> VideoTags | None:
    """Run the tagger, swallowing errors with a clear log line.

    Returns None when tagging is disabled, the tagger isn't usable, or the
    API call fails. The caller treats this as "ingest the video without topics".
    """
    if tagger is None:
        return None
    try:
        return tagger.tag_video(
            title=title,
            channel=channel,
            transcript_excerpt=excerpt,
            existing_topics=existing_topics,
            existing_concepts=existing_concepts or [],
        )
    except TaggerError as e:
        log.warning("Tagging skipped: %s", e)
        return None


def _make_tagger(cfg: Config) -> TaggingClient | None:
    if cfg.tag_disabled:
        log.info("Tagging disabled via RAGTUBE_TAG_DISABLED")
        return None
    try:
        return TaggingClient(cfg)
    except TaggerError as e:
        log.warning("Tagger unavailable: %s", e)
        return None


def ingest_url(
    url: str,
    cfg: Config | None = None,
    *,
    with_frames: bool = False,
    limit: int | None = None,
) -> IngestReport:
    """Ingest a video/playlist/channel or an Instagram reel/account.

    `limit` (falsy = all) keeps only the first N of a channel, playlist, or
    account (newest first; an account's pinned reels lead); already-ingested
    ones still count toward N.
    """
    cfg = cfg or load_config()
    video_ids = expand_url_to_video_ids(url, cfg, limit=limit)
    if not video_ids:
        log.warning("No videos found for URL: %s", url)
        return IngestReport(url=url)
    return ingest_video_ids(video_ids, cfg, url=url, with_frames=with_frames)


def ingest_video_ids(
    video_ids: list[str],
    cfg: Config | None = None,
    *,
    url: str = "",
    with_frames: bool = False,
) -> IngestReport:
    """Ingest an explicit list of video IDs. Used by `ingest_url` and `pick`."""
    cfg = cfg or load_config()
    store.init_db(cfg)
    embedder = EmbeddingClient(cfg)
    tagger = _make_tagger(cfg)
    report = IngestReport(url=url)

    if not video_ids:
        return report

    # Pre-filter against existing videos to skip cleanly.
    with store.transaction(cfg) as db:
        already_have = {
            vid for vid in video_ids if store.video_has_embeddings(db, cfg, video_id=vid)
        }
    fresh = [v for v in video_ids if v not in already_have]
    report.skipped_videos = sorted(already_have)

    # Throttle between videos to avoid YouTube's per-IP rate limit on bulk
    # ingestion (notably triggered by `pick` of dozens of videos at once).
    # First video has no preceding sleep; later ones get a small jittered delay.
    for idx, video_id in enumerate(fresh):
        if idx > 0:
            time.sleep(cfg.ingest_delay_s)
        try:
            chunks_added = _ingest_single_video(video_id, cfg, embedder, tagger)
            report.new_videos.append(video_id)
            report.total_chunks += chunks_added
        except Exception as e:
            log.exception("Failed to ingest %s", video_id)
            report.failed_videos.append((video_id, str(e)))
            continue
        if with_frames:
            try:
                _extract_and_store_frames(video_id, cfg)
            except FrameExtractionError as e:
                # Transcript ingest succeeded; frames are a softer failure.
                log.warning("Frame extraction failed for %s: %s", video_id, e)

    return report


def _ingest_single_video(
    video_id: str,
    cfg: Config,
    embedder: EmbeddingClient,
    tagger: TaggingClient | None,
) -> int:
    log.info("Ingesting %s", video_id)
    meta = fetch_video_metadata(video_id, cfg)
    segments, source = fetch_transcript(video_id, cfg)
    if meta.caption:
        # A reel's caption is often its main text (and the only text when the
        # audio is just music), so it is chunked and embedded with the speech.
        segments = [Segment(0.0, 0.0, f"Caption: {meta.caption}\n"), *segments]
    if not segments:
        raise RuntimeError(f"No transcript content extracted for {video_id}")

    chunks = chunk_segments(
        segments,
        target_tokens=cfg.chunk_target_tokens,
        overlap_tokens=cfg.chunk_overlap_tokens,
    )
    if not chunks:
        raise RuntimeError(f"Chunker produced no output for {video_id}")

    embeddings = embedder.embed([c.text for c in chunks])
    if len(embeddings) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch for {video_id}: "
            f"{len(embeddings)} vs {len(chunks)}"
        )

    # Read tagger context AND detect the re-embed case up front, before the
    # writing transaction (a tagger failure must not roll back chunk inserts).
    db = store.connect(cfg)
    try:
        existing_topics = store.get_topic_frequencies(db)
        existing_concepts = store.get_concept_frequencies(db)
        already_embedded = store.video_has_embeddings(db, cfg, video_id=video_id)
        reembedding = store.video_exists(db, video_id)
        # frame-description chunks to carry across a dim change (the text is
        # the vision description; only the embedding must be recomputed).
        preserved_frames = (
            store.fetch_frame_chunks(db, video_id=video_id) if reembedding else []
        )
    finally:
        db.close()
    if already_embedded:
        return 0

    # Tagging output is only consumed for a brand-new video (summary + topic /
    # concept links). On the re-embed path it is discarded, so skip the LLM call.
    tags = None
    if not reembedding:
        excerpt = build_excerpt(chunks, max_tokens=cfg.tag_excerpt_tokens)
        tags = _try_tag(
            cfg=cfg,
            tagger=tagger,
            title=meta.title,
            channel=meta.channel,
            excerpt=excerpt,
            existing_topics=existing_topics,
            existing_concepts=existing_concepts,
        )

    rows = [
        (c.index, c.start_s, c.end_s, c.text, emb)
        for c, emb in zip(chunks, embeddings, strict=True)
    ]

    # Pre-compute frame-chunk embeddings OUTSIDE the write transaction. This is
    # the safety crux: the re-embed path deletes ALL chunks (incl. frame chunks)
    # and re-inserts in ONE transaction, so frame restoration is atomic — a
    # failure here raises BEFORE any deletion, leaving the old state intact
    # (recoverable via reindex), rather than committing the delete then losing
    # the frames in a separate best-effort step.
    frame_chunk_rows: list[tuple[float | None, str, str, list[float]]] = []
    if preserved_frames:
        frame_embeddings = embedder.embed(
            [text for (_ts, _path, text) in preserved_frames]
        )
        frame_chunk_rows = [
            (ts, str(path), text, emb)
            for (ts, path, text), emb in zip(
                preserved_frames, frame_embeddings, strict=True
            )
        ]

    linked_concepts: list[tuple[str, str]] = []
    with store.transaction(cfg) as db:
        if reembedding:
            store.remove_video_chunks_only(db, video_id=video_id)
            store.update_video_metadata(
                db,
                video_id=meta.id,
                url=meta.url,
                title=meta.title,
                channel=meta.channel,
                channel_id=meta.channel_id,
                published_at=meta.published_at,
                duration_s=meta.duration_s,
                transcript_source=source,
            )
        else:
            store.insert_video(
                db,
                video_id=meta.id,
                url=meta.url,
                title=meta.title,
                channel=meta.channel,
                channel_id=meta.channel_id,
                published_at=meta.published_at,
                duration_s=meta.duration_s,
                transcript_source=source,
                summary=tags.summary if tags else None,
            )
        count = store.insert_chunks_with_embeddings(
            db, cfg, video_id=meta.id, chunks=rows
        )
        # Restore frame chunks atomically in the same txn, continuing the
        # chunk_index namespace after the freshly-inserted transcript chunks.
        if frame_chunk_rows:
            store.insert_frame_chunks(
                db, cfg, video_id=meta.id, frame_chunks=frame_chunk_rows
            )
        # Only (re)write topics/concepts/summary for a brand-new video. On the
        # re-embed path we preserve the previously-computed summary and links.
        if tags and not reembedding:
            for name in tags.topics:
                try:
                    slug = store.upsert_topic(db, name=name)
                except ValueError:
                    continue
                store.link_video_topic(db, video_id=meta.id, topic_slug=slug)
            for cm in tags.concepts:
                try:
                    cslug = store.upsert_concept(db, name=cm.name)
                except ValueError:
                    continue
                store.link_video_concept(
                    db, video_id=meta.id, concept_slug=cslug, note=cm.note
                )
                linked_concepts.append((cslug, cm.name))

    # F6: rewrite cross-video syntheses for the concepts this video touched.
    _synthesize_concepts(cfg, tagger, linked_concepts)
    return count


def reindex_all(cfg: Config | None = None) -> ReindexReport:
    """Re-embed every video's existing chunks with the currently configured model.

    Skips videos that already have embeddings at the current dim (idempotent).
    Doesn't re-fetch transcripts — uses the stored chunk text. Cheap and resumable.
    """
    cfg = cfg or load_config()
    store.init_db(cfg)
    embedder = EmbeddingClient(cfg)
    report = ReindexReport()

    db = store.connect(cfg)
    try:
        video_ids = [
            row["id"]
            for row in db.execute(
                "SELECT id FROM videos ORDER BY ingested_at"
            ).fetchall()
        ]
    finally:
        db.close()

    for video_id in video_ids:
        try:
            count = _reindex_single_video(video_id, cfg, embedder)
            if count == 0:
                report.skipped_videos.append(video_id)
            else:
                report.reindexed_videos.append(video_id)
                report.total_chunks += count
        except Exception as e:
            log.exception("Failed to reindex %s", video_id)
            report.failed_videos.append((video_id, str(e)))

    # Re-embed concept syntheses too, else a dim change leaves them stranded in
    # the old vec_synth table and silently absent from search at the new dim.
    try:
        synth_count = _reembed_syntheses(cfg, embedder)
        if synth_count:
            log.info("Re-embedded %d concept syntheses", synth_count)
    except Exception:
        log.exception("Failed to re-embed concept syntheses during reindex")

    # Regenerate syntheses that are warranted (>=2 noted contributions) but
    # missing — e.g. a video removal invalidated one while other contributors
    # remain. This is reindex's recovery role; needs the LLM, so it's gated.
    if not cfg.synth_disabled:
        tagger = _make_tagger(cfg)
        if tagger is not None:
            try:
                db = store.connect(cfg)
                try:
                    missing = store.concepts_missing_synthesis(db)
                finally:
                    db.close()
                if missing:
                    _synthesize_concepts(cfg, tagger, missing)
            except Exception:
                log.exception("Failed to regenerate missing concept syntheses")

    return report


def _reembed_syntheses(cfg: Config, embedder: EmbeddingClient) -> int:
    """Re-embed every stored concept synthesis into the current-dim vec_synth
    table (the synthesis TEXT is unchanged; only its vector is recomputed).

    This is what keeps cross-video overviews searchable after a dim/model change
    — `reindex` covers chunks via insert_embeddings_only and syntheses via this.
    """
    db = store.connect(cfg)
    try:
        rows = db.execute(
            "SELECT concept_slug, synthesis, contribution_count FROM concept_synthesis"
        ).fetchall()
    finally:
        db.close()
    if not rows:
        return 0
    embeddings = embedder.embed([r["synthesis"] for r in rows])
    with store.transaction(cfg) as db:
        for r, emb in zip(rows, embeddings, strict=True):
            store.upsert_concept_synthesis(
                db,
                cfg,
                concept_slug=r["concept_slug"],
                synthesis=r["synthesis"],
                embedding=emb,
                contribution_count=r["contribution_count"],
            )
    return len(rows)


def _reindex_single_video(
    video_id: str, cfg: Config, embedder: EmbeddingClient
) -> int:
    """Embed all of video_id's chunks under the current cfg.embedding_dim.

    Returns the number of chunks embedded (0 if already present at current dim).
    """
    log.info("Reindexing %s", video_id)

    with store.transaction(cfg) as db:
        if store.video_has_embeddings(db, cfg, video_id=video_id):
            return 0
        chunks = store.fetch_chunks_for_video(db, video_id=video_id)

    if not chunks:
        return 0

    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed(texts)
    if len(embeddings) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch for {video_id}: "
            f"{len(embeddings)} vs {len(chunks)}"
        )

    pairs = [
        (chunk["id"], emb)
        for chunk, emb in zip(chunks, embeddings, strict=True)
    ]

    with store.transaction(cfg) as db:
        # Re-check inside the writing transaction (defensive against concurrent reindex).
        if store.video_has_embeddings(db, cfg, video_id=video_id):
            return 0
        return store.insert_embeddings_only(
            db, cfg, chunk_id_embeddings=pairs
        )


def backfill_topics(cfg: Config | None = None) -> BackfillTopicsReport:
    """Tag videos that don't yet have topics, using stored chunks (no re-fetch).

    Idempotent: a video with existing topics or summary is left alone unless
    you've manually cleared them. Uses the same Tagger as ingest.
    """
    cfg = cfg or load_config()
    store.init_db(cfg)
    tagger = _make_tagger(cfg)
    report = BackfillTopicsReport()

    if tagger is None:
        log.warning("Backfill aborted: tagger unavailable.")
        return report

    db = store.connect(cfg)
    try:
        candidates = store.videos_missing_topics(db)
    finally:
        db.close()

    for cand in candidates:
        video_id = cand["id"]
        try:
            ok = _backfill_single_video(video_id, cfg, tagger)
            if ok:
                report.tagged_videos.append(video_id)
            else:
                report.skipped_videos.append(video_id)
        except Exception as e:
            log.exception("Failed to backfill %s", video_id)
            report.failed_videos.append((video_id, str(e)))
    return report


def _backfill_single_video(
    video_id: str, cfg: Config, tagger: TaggingClient
) -> bool:
    """Tag a single video using its stored chunks. Returns True if tagged."""
    log.info("Backfilling topics for %s", video_id)
    db = store.connect(cfg)
    try:
        meta_row = db.execute(
            "SELECT id, title, channel FROM videos WHERE id = ?", (video_id,)
        ).fetchone()
        if meta_row is None:
            return False
        chunks = store.fetch_chunks_for_video(db, video_id=video_id)
        existing_topics = store.get_topic_frequencies(db)
        existing_concepts = store.get_concept_frequencies(db)
    finally:
        db.close()

    if not chunks:
        return False

    excerpt = build_excerpt_from_text(
        [c["text"] for c in chunks], max_tokens=cfg.tag_excerpt_tokens
    )
    try:
        tags = tagger.tag_video(
            title=meta_row["title"],
            channel=meta_row["channel"],
            transcript_excerpt=excerpt,
            existing_topics=existing_topics,
            existing_concepts=existing_concepts,
        )
    except TaggerError as e:
        # Surface as a per-video failure so the loop continues.
        raise RuntimeError(str(e)) from e

    with store.transaction(cfg) as db:
        store.update_video_summary(
            db, video_id=video_id, summary=tags.summary
        )
        # Clear existing links first so re-tagging replaces, rather than
        # accumulates, a video's topic/concept set (links use INSERT OR IGNORE).
        store.clear_video_topics(db, video_id=video_id)
        for name in tags.topics:
            try:
                slug = store.upsert_topic(db, name=name)
            except ValueError:
                continue
            store.link_video_topic(db, video_id=video_id, topic_slug=slug)
        prior_concepts = store.get_video_concept_slugs(db, video_id=video_id)
        store.clear_video_concepts(db, video_id=video_id)
        linked_concepts: list[tuple[str, str]] = []
        for cm in tags.concepts:
            try:
                cslug = store.upsert_concept(db, name=cm.name)
            except ValueError:
                continue
            store.link_video_concept(
                db, video_id=video_id, concept_slug=cslug, note=cm.note
            )
            linked_concepts.append((cslug, cm.name))
        # Re-tagging changed this video's contributions, so invalidate the
        # prior + new concept syntheses; the ones still present regenerate
        # below, dropped ones stay invalidated until another ingest touches them.
        store.delete_concept_syntheses(
            db,
            cfg,
            concept_slugs=[*prior_concepts, *(s for s, _ in linked_concepts)],
        )
    # F6: refresh cross-video syntheses for the concepts this video touched.
    _synthesize_concepts(cfg, tagger, linked_concepts)
    return True


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def _synthesize_concepts(
    cfg: Config,
    tagger: TaggingClient | None,
    slugs_names: list[tuple[str, str]],
) -> int:
    """Rewrite + embed the cross-video synthesis for each touched concept that
    now has >=2 contributions. Best-effort: failures are logged, not fatal.

    A single-contribution concept needs no synthesis (its one note IS the story);
    synthesis is the value that compounds as a 2nd, 3rd, ... video weighs in.
    """
    if cfg.synth_disabled or tagger is None or not slugs_names:
        return 0

    # Prelude is best-effort too: a connect/read failure must not abort the
    # (already-committed) ingest this runs after.
    try:
        db = store.connect(cfg)
        try:
            work = []
            for slug, name in slugs_names:
                contribs = store.get_concept_contributions(db, concept_slug=slug)
                # Only NOTED contributions feed the synthesis (blank notes can't
                # inform it) — and they're the count we store/display, so the
                # "<n> videos" label matches the videos that actually contributed.
                noted = [c for c in contribs if (c.get("note") or "").strip()]
                if len(noted) >= 2:
                    work.append((slug, name, noted))
        finally:
            db.close()
    except Exception as e:  # noqa: BLE001 — synthesis is an enhancement
        log.warning("Synthesis preparation failed: %s", e)
        return 0
    if not work:
        return 0

    try:
        embedder = EmbeddingClient(cfg)
    except Exception as e:  # noqa: BLE001 — synthesis is an enhancement
        log.warning("Synthesis embedder unavailable: %s", e)
        return 0

    done = 0
    for slug, name, contribs in work:
        try:
            synthesis = tagger.synthesize_concept(name=name, contributions=contribs)
            if not synthesis.strip():
                continue
            embedding = embedder.embed([synthesis])[0]
            with store.transaction(cfg) as db:
                store.upsert_concept_synthesis(
                    db, cfg, concept_slug=slug, synthesis=synthesis,
                    embedding=embedding, contribution_count=len(contribs),
                )
            done += 1
        except Exception as e:  # noqa: BLE001 — best-effort per concept
            log.warning("Concept synthesis failed for %s: %s", slug, e)
    if done:
        log.info("Rewrote %d concept syntheses", done)
    return done


def _extract_and_store_frames(video_id: str, cfg: Config) -> int:
    """Run frame extraction and persist rows. Returns frame count.

    When RAGTUBE_FRAMES_DESCRIBE is on, each key frame is also described by a vision
    model and the description is embedded as a searchable 'frame' chunk, so
    on-screen content (slides, code, diagrams) becomes vector-retrievable — not
    just a JPEG surfaced when a transcript hit lands on the same video.
    """
    records = extract_frames(video_id, cfg)
    rows = [(idx, r.timestamp_s, str(r.path)) for idx, r in enumerate(records, 1)]
    with store.transaction(cfg) as db:
        # Wipe any stale rows first (idempotent re-extraction).
        db.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
        count = store.insert_frames(db, video_id=video_id, frames=rows)
        store.set_video_has_frames(db, video_id=video_id, has_frames=True)

    if cfg.frames_describe:
        _describe_and_store_frame_chunks(video_id, cfg, records)
    return count


def _describe_and_store_frame_chunks(video_id: str, cfg: Config, records) -> int:
    """Describe key frames with a vision model and store them as embedded,
    searchable 'frame' chunks. Best-effort: unavailability/empty results are
    logged and skipped, never fatal — transcript ingest already succeeded.
    """
    try:
        describer = VisionDescriber(cfg)
    except VisionError as e:
        log.warning("Frame description unavailable for %s: %s", video_id, e)
        return 0

    # <=0 means "no cap"; a positive value bounds vision cost. (A bare slice with
    # a negative value would silently drop trailing frames.)
    cap = cfg.vision_max_frames
    capped = list(records) if cap <= 0 else list(records)[:cap]

    # Everything past here is best-effort: a vision/embedding/DB failure must not
    # abort the (already-succeeded) transcript ingest, and the ingest call site
    # only catches FrameExtractionError.
    try:
        descriptions = describer.describe(capped)
        if not descriptions:
            return 0
        embedder = EmbeddingClient(cfg)
        embeddings = embedder.embed([d.description for d in descriptions])
        frame_chunks = [
            (d.timestamp_s, str(d.path), d.description, emb)
            for d, emb in zip(descriptions, embeddings, strict=True)
        ]
        with store.transaction(cfg) as db:
            # Replace any prior frame chunks so re-describe is idempotent.
            store.remove_frame_chunks(db, cfg, video_id=video_id)
            count = store.insert_frame_chunks(
                db, cfg, video_id=video_id, frame_chunks=frame_chunks
            )
    except Exception as e:  # noqa: BLE001 — frame chunks are an enhancement
        log.warning("Frame-chunk description failed for %s: %s", video_id, e)
        return 0
    log.info("Stored %d frame-description chunks for %s", count, video_id)
    return count


def add_frames(
    target: str, cfg: Config | None = None
) -> FramesReport:
    """Extract frames for an already-ingested video (or all videos in a channel).

    `target` is a video ID or '@Channel Name'. Idempotent: videos that already
    have frames are skipped.
    """
    cfg = cfg or load_config()
    store.init_db(cfg)
    report = FramesReport()

    db = store.connect(cfg)
    try:
        video_ids = store.list_videos_for_target(db, target=target)
    finally:
        db.close()

    if not video_ids:
        log.warning("add_frames: no videos resolved for target %r", target)
        return report

    for idx, video_id in enumerate(video_ids):
        if idx > 0:
            time.sleep(cfg.ingest_delay_s)
        db = store.connect(cfg)
        try:
            already = store.video_has_frames(db, video_id=video_id)
        finally:
            db.close()
        if already:
            report.skipped_videos.append(video_id)
            continue
        try:
            count = _extract_and_store_frames(video_id, cfg)
            report.framed_videos.append(video_id)
            report.total_frames += count
        except FrameExtractionError as e:
            log.warning("Frame extraction failed for %s: %s", video_id, e)
            report.failed_videos.append((video_id, str(e)))
        except Exception as e:
            log.exception("Unexpected failure extracting frames for %s", video_id)
            report.failed_videos.append((video_id, str(e)))
    return report


def remove_frames(
    target: str, cfg: Config | None = None
) -> FramesReport:
    """Drop frames for a video (or all videos in a channel).

    Removes the frames-table rows, the on-disk JPEGs, AND any frame-
    description chunks (source='frame') + their embeddings — so no searchable
    chunk is left pointing at a deleted JPEG. Transcript chunks are untouched.
    """
    cfg = cfg or load_config()
    store.init_db(cfg)
    report = FramesReport()

    with store.transaction(cfg) as db:
        video_ids = store.list_videos_for_target(db, target=target)
        if not video_ids:
            return report
        for video_id in video_ids:
            count = store.remove_frames(db, cfg, video_id=video_id)
            # Also drop the searchable frame-description chunks; leaving
            # them would point search hits at JPEGs we're about to delete.
            store.remove_frame_chunks(db, cfg, video_id=video_id)
            if count > 0:
                report.framed_videos.append(video_id)
                report.total_frames += count
            else:
                report.skipped_videos.append(video_id)
    # rmtree only after the transaction commits, so a rollback never leaves
    # has_frames=1 rows pointing at already-deleted JPEGs (mirrors `remove`).
    store.delete_frame_dirs(cfg, video_ids=report.framed_videos)
    return report
