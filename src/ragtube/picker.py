"""Interactive checkbox picker for choosing channel/playlist videos to ingest."""

from __future__ import annotations

import questionary

from .ingest.youtube import ChannelEntry


def _format_duration(duration_s: int | None) -> str:
    if duration_s is None or duration_s <= 0:
        return "  ?:??"
    h, rem = divmod(duration_s, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:>2d}:{s:02d}"


def format_entry(entry: ChannelEntry) -> str:
    return f"[{_format_duration(entry.duration_s)}]  {entry.title}"


def select_videos(
    entries: list[ChannelEntry],
    ingested_ids: set[str],
    source_title: str,
) -> list[str]:
    """Show interactive checkbox UI; returns selected video IDs in display order.

    Returns [] if the user cancels (Ctrl-C / Escape) or selects nothing.
    Already-ingested videos are shown disabled and cannot be toggled.
    """
    choices = [
        questionary.Choice(
            title=format_entry(e),
            value=e.id,
            disabled="already ingested" if e.id in ingested_ids else None,
        )
        for e in entries
    ]
    answer = questionary.checkbox(
        f"Select videos from {source_title}",
        choices=choices,
        instruction="(↑/↓ navigate, space to toggle, enter to confirm)",
    ).ask()
    return list(answer) if answer else []
