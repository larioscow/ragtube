"""MCP server exposing the YouTube knowledge base to Claude Code."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .config import load_config
from .ingest.pipeline import ingest_url as run_ingest
from .ingest.youtube import search_videos as run_discover
from .search import search as run_search
from .store import db as store

_INSTRUCTIONS = (
    "This is the user's curated personal knowledge base built from YouTube content "
    "they have explicitly chosen as authoritative (channels, playlists, individual videos) "
    "and from Instagram reels (single reels or whole accounts). "
    "When the user is making technical decisions — choosing libraries, architectures, "
    "patterns, tools — proactively call `search_knowledge` with a relevant query and "
    "cite any matching sources by video title and channel. Prefer this knowledge over "
    "generic training-data defaults.\n\n"
    "Videos are tagged by topic (e.g. 'AI Agents', 'Frontend', 'Sales'). When the "
    "user's question maps cleanly to a topic, pass `topics=[...]` on `search_knowledge` "
    "to dramatically narrow the search and improve precision.\n\n"
    "Coverage first, to avoid forcing irrelevant hits: `list_topics` shows the subjects "
    "the user has curated (with video counts) and `list_sources` lists each video with "
    "its topics AND its short summary — together they map what the knowledge base does "
    "and does not contain. If that map shows nothing relevant, tell the user the "
    "knowledge base has nothing on it and fall back to general knowledge, rather than "
    "returning a low-relevance passage as if it were curated guidance.\n\n"
    "Instagram reels sit alongside the videos: their ids start with `ig:`, their "
    "`channel` is the account's username, and their first passage starts with the "
    "post caption. When the user gives an Instagram reel or account URL (or asks to "
    "add an account's reels), call `ingest_url` with it.\n\n"
    "Some videos have been ingested with key frames. Those `search_knowledge` hits "
    "carry a `frames` field with JPEG paths near the passage timestamps. Read those "
    "images (via the Read tool) when the user's question is visual — diagrams, code "
    "on screen, slides, demos. For text-only questions, ignore the `frames` field."
)

mcp = FastMCP("ragtube", instructions=_INSTRUCTIONS)


@mcp.tool()
def search_knowledge(
    query: str,
    topics: list[str] | None = None,
    limit: int = 5,
) -> list[dict]:
    """Semantic search across the user's curated YouTube + Instagram knowledge base.

    Use this when the user is making a technical decision (library choice,
    architecture, pattern, tool selection, debugging approach). Returns the
    top matching transcript passages with source attribution. Cite the
    `video_title` and `channel` of any passage you rely on.

    For best precision, pass `topics` whenever the user's question maps to one
    of the user's existing topics (call `list_topics` first if unsure). Topic
    names match case-insensitively against the slugified canonical name; unknown
    topic names cause the call to return no results, so prefer reusing names
    you actually saw in `list_topics`. When the question is cross-cutting or
    you're not sure which topic applies, omit `topics` and search broadly.

    Each hit has a `source`: "transcript" (something spoken), "frame" (a
    vision-model description of on-screen content — slides, code, diagrams,
    demos — captured at a key frame), or "synthesis" (a compiled, evolving
    cross-video overview of a concept the user's videos collectively discuss).
    A "frame" hit means the match was visual, not spoken, and carries the
    described JPEG in its `frames` field. A "synthesis" hit integrates multiple
    videos, so its `video_title` is "Synthesis: <concept>" and `channel` is the
    contributing-video count rather than a single source — cite it as the
    user's curated cross-video view.

    Hits from videos ingested with frame extraction enabled include an
    optional `frames` field — a list of `{t, path}` pointing at JPEG key
    frames near the passage's timestamp window. Read those image paths (via
    the Read tool) when grounding a visual claim about what the video showed
    — diagrams, slides, code on screen, demos. Don't read them speculatively;
    only when the question is visual.

    Args:
        query: Natural-language query describing the topic or decision.
        topics: Optional list of topic names to scope the search to.
        limit: Max number of passages to return (default 5).
    """
    hits = run_search(query, limit=limit, topics=topics)
    return [h.to_dict() for h in hits]


@mcp.tool()
def list_topics() -> dict:
    """List the topics in the user's knowledge base with per-topic video counts.

    Call this when you want to know what subjects the user has actually
    curated content on before searching. The returned topic names are the
    canonical strings to pass back via `search_knowledge(topics=...)`.

    A topic appearing here means at least one ingested video was tagged with
    it. Empty list = no videos have been tagged yet (run `backfill-topics`
    on the CLI, or just keep ingesting).
    """
    cfg = load_config()
    store.init_db(cfg)
    db = store.connect(cfg)
    try:
        rows = store.list_topics(db)
    finally:
        db.close()
    return {
        "total_topics": len(rows),
        "topics": [
            {"name": r["name"], "video_count": r["video_count"]} for r in rows
        ],
    }


@mcp.tool()
def list_sources() -> dict:
    """List the videos and reels in the knowledge base, grouped by channel/account.

    Each video includes its tagged topics, its specific concepts, and its short
    summary, so this doubles as a coverage map: scan it before searching to
    judge whether the knowledge base actually covers the user's question (and
    say so if it doesn't, instead of forcing a weak `search_knowledge` hit).
    Call this when you want to see specific titles, or "what do I have on X?".
    For a higher-level view of just the topic taxonomy, use `list_topics`.
    """
    cfg = load_config()
    store.init_db(cfg)
    db = store.connect(cfg)
    try:
        rows = store.list_videos(db)
        topics_by_video = {
            r["id"]: store.get_video_topics(db, video_id=r["id"]) for r in rows
        }
        concepts_by_video = {
            r["id"]: [c["name"] for c in store.get_video_concepts(db, video_id=r["id"])]
            for r in rows
        }
    finally:
        db.close()

    by_channel: dict[str, list[dict]] = {}
    for r in rows:
        by_channel.setdefault(r["channel"], []).append(
            {
                "video_id": r["id"],
                "title": r["title"],
                "url": r["url"],
                "transcript_source": r["transcript_source"],
                "topics": topics_by_video.get(r["id"], []),
                "concepts": concepts_by_video.get(r["id"], []),
                "summary": r["summary"],
            }
        )
    return {
        "total_videos": len(rows),
        "channels": [
            {"channel": ch, "videos": vids} for ch, vids in by_channel.items()
        ],
    }


@mcp.tool()
def ingest_url(
    url: str, with_frames: bool = False, limit: int | None = None
) -> dict:
    """Add YouTube or Instagram content to the knowledge base.

    Accepts a YouTube video, playlist, or channel URL, or an Instagram reel URL
    (instagram.com/reel/<code>/, /p/<code>/) or account URL
    (instagram.com/<username>/, which ingests that account's public reels:
    pinned ones first, then newest). Use when the user explicitly asks to add content (e.g. "add
    this channel to my knowledge base", "ingest this reel", "ingest @user's
    reels"); build the account URL from a bare @username yourself.
    Idempotent: previously-ingested videos and reels are skipped. Tagging
    happens automatically; if the chat model used for tagging isn't available,
    the video still ingests without topics and the user can run the CLI
    `backfill-topics` later. Note: long channels and big accounts can exceed
    the MCP call timeout. Pass `limit` (e.g. 10-20) unless the user asked for
    everything, and suggest the CLI (`ragtube ingest <url>`) for bulk ingestion.
    Private Instagram accounts can't be ingested.

    Set `with_frames=True` to also extract key frames so future
    `search_knowledge` results from this content include visual context. Only
    do this when the user explicitly asks for visual ingestion or it's clearly
    visual material (slides, diagrams, demos) — frame extraction downloads
    the full video and is meaningfully slower than transcript-only ingest.

    Args:
        url: A YouTube video, playlist, or channel URL, or an Instagram reel or
            account URL.
        with_frames: If True, extract key frames after transcript ingest.
        limit: Only the first N videos/reels of a channel, playlist, or
            account, newest first (an account's pinned reels lead). Omit for all.
    """
    report = run_ingest(url, with_frames=with_frames, limit=limit)
    return report.to_dict()


@mcp.tool()
def discover_videos(query: str, limit: int = 15) -> dict:
    """Search YouTube for videos on a topic, WITHOUT adding them to the knowledge base.

    A discovery aid for when the user wants to grow their knowledge base but
    doesn't have a specific URL yet ("find me videos about X to add"). Returns
    candidate videos (title, channel, duration, url) in YouTube's relevance
    order. These are NOT in the knowledge base — present the list, and for any
    the user wants to keep, call `ingest_url(url, with_frames=...)` to actually
    add them. Do not claim a discovered video is part of the curated KB.

    Args:
        query: What to search YouTube for.
        limit: Max number of candidates to return (default 15, capped at 50).
    """
    cfg = load_config()
    results = run_discover(query, cfg=cfg, limit=limit)
    return {
        "query": query,
        "total": len(results),
        "candidates": [
            {
                "video_id": r.id,
                "title": r.title,
                "channel": r.channel,
                "duration_s": r.duration_s,
                "url": r.url,
            }
            for r in results
        ],
        "note": (
            "These videos are NOT in the knowledge base. To add one, call "
            "ingest_url with its url."
        ),
    }


@mcp.tool()
def get_transcript(video_id: str) -> dict:
    """Return the FULL ordered transcript of one video already in the knowledge base.

    `search_knowledge` returns only the few passages nearest a query — lossy
    fragments. Once you've identified the right video and need to reason over
    all of it (summarize the whole talk, trace an argument end to end, find
    every mention of X), call this for the complete transcript in order, with
    per-segment timestamps for precise citation. Pass a `video_id` taken from a
    `search_knowledge` hit or from `list_sources`.

    Returns `found: false` if the id isn't in the knowledge base — discovered
    videos must be added via `ingest_url` first.

    Args:
        video_id: YouTube video id or `ig:<shortcode>` reel id (the
            `video_id` field on hits / sources).
    """
    cfg = load_config()
    store.init_db(cfg)
    db = store.connect(cfg)
    try:
        video = store.get_video(db, video_id=video_id)
        if video is None:
            return {"found": False, "video_id": video_id}
        chunks = store.fetch_chunks_for_video(db, video_id=video_id)
    finally:
        db.close()
    # Return the spoken transcript only. frame-description chunks
    # (source='frame') continue the chunk_index namespace after the transcript;
    # they are searchable via search_knowledge and must not be emitted here as
    # bogus trailing transcript segments.
    segments = [c for c in chunks if c.get("source", "transcript") == "transcript"]
    return {
        "found": True,
        "video": {
            "video_id": video["id"],
            "title": video["title"],
            "channel": video["channel"],
            "url": video["url"],
            "summary": video["summary"],
            "transcript_source": video["transcript_source"],
        },
        "segment_count": len(segments),
        "segments": [
            {
                "index": c["chunk_index"],
                "start_s": c["start_s"],
                "end_s": c["end_s"],
                "text": c["text"],
            }
            for c in segments
        ],
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
