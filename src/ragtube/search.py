"""Query embedding + KNN search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .config import Config, load_config
from .embed.openai import EmbeddingClient
from .store import db as store


@dataclass(frozen=True)
class FrameRef:
    t: float
    path: str

    def to_dict(self) -> dict:
        return {"t": self.t, "path": self.path}


@dataclass(frozen=True)
class Hit:
    text: str
    video_title: str
    channel: str
    video_url: str
    video_id: str
    start_s: float | None
    end_s: float | None
    distance: float
    topics: list[str] = field(default_factory=list)
    frames: list[FrameRef] = field(default_factory=list)
    source: str = "transcript"

    def to_dict(self) -> dict:
        out = {
            "text": self.text,
            "video_title": self.video_title,
            "channel": self.channel,
            "video_url": self.video_url,
            "video_id": self.video_id,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "distance": self.distance,
            "topics": self.topics,
            "source": self.source,
        }
        if self.frames:
            out["frames"] = [f.to_dict() for f in self.frames]
        return out


def search(
    query: str,
    *,
    limit: int = 5,
    topics: Sequence[str] | None = None,
    cfg: Config | None = None,
) -> list[Hit]:
    """Semantic search.

    `topics` is an optional list of free-form topic names. We resolve each to a
    slug; names that don't match any stored topic are silently dropped. Pass
    `None` (or an empty list) to skip topic filtering.
    """
    cfg = cfg or load_config()
    # Clamp: the MCP search_knowledge tool exposes `limit` with no lower bound,
    # and a negative value would make the final `merged[:limit]` slice misbehave.
    limit = max(1, limit)
    store.init_db(cfg)
    embedder = EmbeddingClient(cfg)
    query_embedding = embedder.embed([query])[0]

    db = store.connect(cfg)
    try:
        topic_slugs: list[str] | None = None
        if topics:
            topic_slugs = store.resolve_topic_slugs(db, names=list(topics))
            if not topic_slugs:
                # Caller asked for topics that don't exist; return nothing rather
                # than silently broaden to an unfiltered search.
                return []
        rows = store.knn_search(
            db,
            cfg,
            query_embedding=query_embedding,
            limit=limit,
            topic_slugs=topic_slugs,
        )
        video_ids = {r["video_id"] for r in rows}
        topics_by_video: dict[str, list[str]] = {
            vid: store.get_video_topics(db, video_id=vid) for vid in video_ids
        }
        frames_by_hit: list[list[FrameRef]] = [
            _frames_for_row(db, cfg, r) for r in rows
        ]
        # F6: compiled cross-video concept syntheses, ranked alongside chunks.
        # Skipped under topic scoping (which is a precision tool over chunks).
        # Cap syntheses to ~half the budget so compiled overviews can surface
        # without crowding every raw transcript chunk out of the top `limit`.
        synth_rows = (
            []
            if topic_slugs
            else store.search_synthesis(
                db, cfg, query_embedding=query_embedding, limit=max(1, limit // 2)
            )
        )
    finally:
        db.close()

    chunk_hits = [
        Hit(
            text=r["text"],
            video_title=r["video_title"],
            channel=r["channel"],
            video_url=r["video_url"],
            video_id=r["video_id"],
            start_s=r["start_s"],
            end_s=r["end_s"],
            distance=r["distance"],
            topics=topics_by_video.get(r["video_id"], []),
            frames=frames_by_hit[i],
            source=r.get("source", "transcript"),
        )
        for i, r in enumerate(rows)
    ]
    synth_hits = [
        Hit(
            text=s["synthesis"],
            video_title=f"Synthesis: {s['concept_name']}",
            channel=f"{s['contribution_count']} videos",
            video_url="",
            video_id=f"synthesis:{s['concept_name']}",
            start_s=None,
            end_s=None,
            distance=s["distance"],
            source="synthesis",
        )
        for s in synth_rows
    ]
    # Merge and rank by distance (same embedding space) so a compiled synthesis
    # can surface above raw chunks when it's the better match.
    merged = sorted(chunk_hits + synth_hits, key=lambda h: h.distance)
    return merged[:limit]


def _frames_for_row(db, cfg: Config, row: dict) -> list[FrameRef]:
    """Frames to attach to a hit.

    A 'frame' chunk hit IS a key frame (its text is the vision description), so
    surface that frame's own JPEG directly. Transcript hits get in-window frames
    via :func:`_frames_for_hit`.
    """
    if row.get("source") == "frame" and row.get("frame_path"):
        ts = row.get("start_s")
        return [
            FrameRef(t=float(ts) if ts is not None else 0.0, path=str(row["frame_path"]))
        ]
    return _frames_for_hit(db, cfg, row)


def _frames_for_hit(db, cfg: Config, row: dict) -> list[FrameRef]:
    """Frames attached to a search hit, per spec: in-window with even-spacing
    cap, falling back to the single nearest frame within ±15s if the window
    has none. Returns [] when the source video has no frames stored."""
    video_id = row["video_id"]
    start_s = row.get("start_s")
    end_s = row.get("end_s")
    if start_s is None or end_s is None:
        return []
    if not store.video_has_frames(db, video_id=video_id):
        return []

    in_window = store.fetch_frames_in_window(
        db, video_id=video_id, start_s=float(start_s), end_s=float(end_s),
    )
    cap = cfg.frames_per_hit
    if cap <= 0:
        # A user setting RAGTUBE_FRAMES_PER_HIT=0 (or negative) wants no frames, not
        # a divide-by-zero crash. Skip frame attachment entirely.
        return []
    if in_window:
        if len(in_window) > cap:
            step = len(in_window) / cap
            picked = [in_window[min(int(i * step), len(in_window) - 1)] for i in range(cap)]
        else:
            picked = in_window
        return [FrameRef(t=float(f["timestamp_s"]), path=str(f["path"])) for f in picked]

    # No frame inside the window — try the single nearest within ±15s.
    midpoint = (float(start_s) + float(end_s)) / 2.0
    nearest = store.fetch_nearest_frame(
        db, video_id=video_id, target_s=midpoint, max_offset_s=15.0,
    )
    if nearest is None:
        return []
    return [FrameRef(t=float(nearest["timestamp_s"]), path=str(nearest["path"]))]
