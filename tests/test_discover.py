"""discover_videos: youtube.search_videos parsing (mocked YoutubeDL)."""

from __future__ import annotations

from types import SimpleNamespace

from ragtube.ingest import youtube


class _FakeYDL:
    """Context-manager stand-in for yt_dlp.YoutubeDL."""

    last_target: str | None = None

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, target, download=False):
        _FakeYDL.last_target = target
        return {
            "entries": [
                {
                    "id": "a",
                    "title": "Vid A",
                    "channel": "Chan",
                    "duration": 100,
                    "url": "https://www.youtube.com/watch?v=a",
                },
                {"id": "b", "title": "Vid B", "uploader": "Up", "duration": None},
                None,  # yt-dlp can yield None entries
                {"id": "a", "title": "dup of a"},  # duplicate id
            ]
        }


_CFG = SimpleNamespace(yt_cookies_browser=None, yt_cookies_file=None)


def test_search_videos_parses_dedups_and_falls_back(monkeypatch):
    monkeypatch.setattr(youtube, "YoutubeDL", _FakeYDL)
    results = youtube.search_videos("rag tutorials", cfg=_CFG, limit=15)

    # None skipped, duplicate id collapsed -> a, b in order.
    assert [r.id for r in results] == ["a", "b"]
    assert results[0].url == "https://www.youtube.com/watch?v=a"
    assert results[0].channel == "Chan"
    assert results[0].duration_s == 100
    # uploader fallback for channel; missing url -> _build_url; None duration.
    assert results[1].channel == "Up"
    assert results[1].duration_s is None
    assert results[1].url == "https://www.youtube.com/watch?v=b"


def test_search_videos_clamps_limit_and_builds_ytsearch_target(monkeypatch):
    monkeypatch.setattr(youtube, "YoutubeDL", _FakeYDL)
    youtube.search_videos("x", cfg=_CFG, limit=0)
    # limit floored to 1; target uses the ytsearchN: provider.
    assert _FakeYDL.last_target == "ytsearch1:x"
    # and an unbounded/accidental large limit is capped (no runaway scrape).
    youtube.search_videos("x", cfg=_CFG, limit=100000)
    assert _FakeYDL.last_target == f"ytsearch{youtube._MAX_SEARCH_RESULTS}:x"
