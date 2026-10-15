"""Typer CLI entrypoint."""

from __future__ import annotations

import json
import logging

import typer
from rich.console import Console
from rich.table import Table

from .config import load_config
from .ingest.pipeline import (
    FramesReport,
    IngestReport,
    add_frames as run_add_frames,
    backfill_topics,
    ingest_url,
    ingest_video_ids,
    reindex_all,
    remove_frames as run_remove_frames,
)
from .ingest.youtube import list_channel_entries
from .picker import select_videos
from .search import search as search_kb
from .store import db as store

app = typer.Typer(
    no_args_is_help=True,
    help="Local RAG knowledge base over YouTube videos and Instagram reels.",
)
console = Console()


@app.callback()
def _setup(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )


def _print_ingest_report(report: IngestReport) -> None:
    console.print(
        f"[bold green]Ingested:[/bold green] {len(report.new_videos)} new, "
        f"[yellow]{len(report.skipped_videos)} skipped[/yellow], "
        f"[red]{len(report.failed_videos)} failed[/red]. "
        f"Total chunks: {report.total_chunks}"
    )
    if report.failed_videos:
        for vid, err in report.failed_videos:
            console.print(f"  [red]✗[/red] {vid}: {err}")


@app.command()
def ingest(
    url: str,
    with_frames: bool = typer.Option(
        False,
        "--with-frames",
        help="Also extract key frames for visual context in search results.",
    ),
    limit: int = typer.Option(
        0,
        "--limit",
        "-n",
        min=0,
        help="Only the first N, newest first; an account's pinned reels lead (0 = all).",
    ),
) -> None:
    """Ingest a YouTube video, playlist, or channel, or an Instagram reel or account."""
    _print_ingest_report(ingest_url(url, with_frames=with_frames, limit=limit))


def _print_frames_report(report: FramesReport, verb: str) -> None:
    console.print(
        f"[bold green]{verb}:[/bold green] {len(report.framed_videos)} videos, "
        f"[yellow]{len(report.skipped_videos)} skipped[/yellow], "
        f"[red]{len(report.failed_videos)} failed[/red]. "
        f"Total frames: {report.total_frames}"
    )
    if report.failed_videos:
        for vid, err in report.failed_videos:
            console.print(f"  [red]✗[/red] {vid}: {err}")


@app.command("add-frames")
def add_frames_cmd(target: str) -> None:
    """Extract key frames for an already-ingested video, or '@Channel Name'."""
    _print_frames_report(run_add_frames(target), "Frames added")


@app.command("remove-frames")
def remove_frames_cmd(target: str) -> None:
    """Remove frames for a video (or '@Channel Name'). Chunks/embeddings untouched."""
    _print_frames_report(run_remove_frames(target), "Frames removed")


@app.command()
def pick(
    url: str,
    limit: int = typer.Option(
        50,
        "--limit",
        "-n",
        min=0,
        help="Max entries to fetch from the channel/playlist (0 = all).",
    ),
) -> None:
    """Interactively pick videos from a channel, playlist, or Instagram account."""
    cfg = load_config()
    store.init_db(cfg)

    effective_limit = None if limit == 0 else limit
    try:
        source_title, entries = list_channel_entries(
            url, cfg, limit=effective_limit
        )
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    if not entries:
        console.print("[dim]No videos found.[/dim]")
        return

    db = store.connect(cfg)
    try:
        ingested = store.get_existing_video_ids(db, [e.id for e in entries])
    finally:
        db.close()

    fresh_count = len(entries) - len(ingested)
    console.print(
        f"[bold]{source_title}[/bold]: showing {len(entries)} videos "
        f"([yellow]{len(ingested)} already ingested[/yellow], "
        f"[green]{fresh_count} available[/green])"
    )

    selected = select_videos(entries, ingested, source_title)
    if not selected:
        console.print("[dim]Nothing selected.[/dim]")
        return

    console.print(
        f"[bold]Queueing {len(selected)} video(s) for ingestion...[/bold]"
    )
    _print_ingest_report(ingest_video_ids(selected, cfg, url=url))


@app.command()
def reindex() -> None:
    """Re-embed all stored chunks with the currently configured model.

    Idempotent: videos that already have embeddings at the current dim are
    skipped. Doesn't re-fetch transcripts — only the OpenAI embedding API
    is hit. Use this after switching RAGTUBE_EMBED_MODEL / RAGTUBE_EMBED_DIM.
    """
    cfg = load_config()
    console.print(
        f"Reindexing with [bold]{cfg.embedding_model}[/bold] (dim={cfg.embedding_dim})"
    )
    report = reindex_all(cfg)
    console.print(
        f"[bold green]Reindexed:[/bold green] {len(report.reindexed_videos)} videos, "
        f"[yellow]{len(report.skipped_videos)} already up-to-date[/yellow], "
        f"[red]{len(report.failed_videos)} failed[/red]. "
        f"Total chunks: {report.total_chunks}"
    )
    if report.failed_videos:
        for vid, err in report.failed_videos:
            console.print(f"  [red]✗[/red] {vid}: {err}")


@app.command("list")
def list_videos(channel: str | None = typer.Option(None, "--channel")) -> None:
    """List ingested videos, optionally filtered by channel."""
    cfg = load_config()
    store.init_db(cfg)
    db = store.connect(cfg)
    try:
        rows = store.list_videos(db, channel=channel)
    finally:
        db.close()

    if not rows:
        console.print("[dim]No videos ingested yet.[/dim]")
        return

    cfg = load_config()
    store.init_db(cfg)
    db = store.connect(cfg)
    try:
        topics_by_video = {
            r["id"]: store.get_video_topics(db, video_id=r["id"]) for r in rows
        }
    finally:
        db.close()

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Channel")
    table.add_column("Title")
    table.add_column("Topics")
    table.add_column("Source")
    table.add_column("Video ID")
    for r in rows:
        topics_str = ", ".join(topics_by_video.get(r["id"], [])) or "[dim]—[/dim]"
        table.add_row(
            r["channel"], r["title"], topics_str, r["transcript_source"], r["id"]
        )
    console.print(table)


@app.command()
def topics() -> None:
    """List topics in the knowledge base with per-topic video counts."""
    cfg = load_config()
    store.init_db(cfg)
    db = store.connect(cfg)
    try:
        rows = store.list_topics(db)
    finally:
        db.close()

    if not rows:
        console.print(
            "[dim]No topics yet. Run [/dim][bold]ragtube backfill-topics[/bold]"
            "[dim] to tag existing videos.[/dim]"
        )
        return

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Topic")
    table.add_column("Videos", justify="right")
    for r in rows:
        table.add_row(r["name"], str(r["video_count"]))
    console.print(table)


@app.command("backfill-topics")
def backfill_topics_cmd() -> None:
    """Tag existing videos that don't yet have topics, using stored chunks."""
    cfg = load_config()
    console.print(
        f"Backfilling topics with [bold]{cfg.tag_model}[/bold]"
    )
    report = backfill_topics(cfg)
    console.print(
        f"[bold green]Tagged:[/bold green] {len(report.tagged_videos)} videos, "
        f"[yellow]{len(report.skipped_videos)} skipped[/yellow], "
        f"[red]{len(report.failed_videos)} failed[/red]."
    )
    if report.failed_videos:
        for vid, err in report.failed_videos:
            console.print(f"  [red]✗[/red] {vid}: {err}")


@app.command()
def remove(target: str) -> None:
    """Remove a video by ID, or a whole channel by '@<channel_name>'."""
    cfg = load_config()
    store.init_db(cfg)
    # Collect frame dirs inside the transaction, rmtree them only after it
    # commits — a rollback must not leave has_frames rows pointing at deleted
    # JPEGs.
    with store.transaction(cfg) as db:
        if target.startswith("@"):
            channel = target[1:]
            videos, chunks, frame_dir_ids = store.remove_channel(
                db, cfg, channel=channel
            )
            console.print(
                f"[red]Removed[/red] {videos} videos ({chunks} chunks) for "
                f"channel '{channel}'."
            )
        else:
            chunks, frame_dir_ids = store.remove_video(db, cfg, video_id=target)
            console.print(f"[red]Removed[/red] video {target} ({chunks} chunks).")
    store.delete_frame_dirs(cfg, video_ids=frame_dir_ids)


@app.command()
def search(
    query: str,
    limit: int = typer.Option(
        5,
        "--limit",
        "-n",
        min=1,
        help="Max number of search hits to return (must be >= 1).",
    ),
    topics_arg: str | None = typer.Option(
        None,
        "--topics",
        help="Comma-separated topic names to scope the search (e.g. 'AI Agents,Sales').",
    ),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run a semantic search against the knowledge base."""
    topics = (
        [t.strip() for t in topics_arg.split(",") if t.strip()]
        if topics_arg
        else None
    )
    hits = search_kb(query, limit=limit, topics=topics)
    if json_out:
        console.print_json(json.dumps([h.to_dict() for h in hits]))
        return

    if not hits:
        console.print("[dim]No results.[/dim]")
        return

    for i, h in enumerate(hits, 1):
        topics_str = f" · topics: {', '.join(h.topics)}" if h.topics else ""
        console.print(
            f"\n[bold]{i}. {h.video_title}[/bold] "
            f"[dim]({h.channel} · distance={h.distance:.3f}{topics_str})[/dim]"
        )
        console.print(f"   [link={h.video_url}]{h.video_url}[/link]")
        if h.frames:
            ts = ", ".join(f"{f.t:.1f}s" for f in h.frames)
            console.print(f"   [dim]frames: {ts}[/dim]")
        console.print(h.text)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
