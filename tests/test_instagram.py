"""Instagram: URL parsing, ig: ids, account listing (mocked API), reel metadata."""

from __future__ import annotations

import urllib.error
from types import SimpleNamespace

import pytest

from ragtube.ingest import instagram, youtube


@pytest.mark.parametrize(
    "url",
    [
        "https://www.instagram.com/reel/DeewiSPpCrm/",
        "https://instagram.com/reels/DeewiSPpCrm",
        "https://www.instagram.com/p/DeewiSPpCrm/?igsh=abc",
        "https://www.instagram.com/instagram/reel/DeewiSPpCrm/",
    ],
)
def test_reel_urls_map_to_prefixed_ids(url):
    assert instagram.reel_id(url) == "ig:DeewiSPpCrm"
    # No network: a reel URL expands to its id directly.
    assert youtube.expand_url_to_video_ids(url, cfg=SimpleNamespace()) == ["ig:DeewiSPpCrm"]


@pytest.mark.parametrize(
    "url",
    [
        "https://www.instagram.com/some.user_1/",
        "https://instagram.com/some.user_1",
        "https://www.instagram.com/some.user_1/reels/",
        "https://www.instagram.com/some.user_1/?hl=en",
    ],
)
def test_account_urls_resolve_to_username(url):
    assert instagram.reel_id(url) is None
    assert instagram.username(url) == "some.user_1"


def test_non_account_paths_are_rejected():
    for url in ["https://www.instagram.com/explore/", "https://www.instagram.com/stories/x/1/"]:
        with pytest.raises(ValueError):
            instagram.username(url)


def test_build_url_routes_ig_ids_to_instagram():
    assert youtube._build_url("ig:DeewiSPpCrm") == "https://www.instagram.com/reel/DeewiSPpCrm/"
    assert youtube._build_url("dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_caption_title():
    assert instagram.caption_title("\n  5 AI tools 🔥  \nmore text") == "5 AI tools 🔥"
    assert instagram.caption_title(None) == ""
    long = instagram.caption_title("x" * 200)
    assert len(long) == 80 and long.endswith("…")


def _media(code, caption="cap", duration=12.4):
    return {"media": {"code": code, "caption": {"text": caption} if caption else None,
                      "video_duration": duration}}


def test_list_reels_pages_dedups_and_stops_at_limit(monkeypatch):
    pages = [
        {"items": [_media("A"), _media("B", caption=None)],
         "paging_info": {"more_available": True, "max_id": "c1"}},
        {"items": [_media("A"), _media("C")],  # pinned reel repeats
         "paging_info": {"more_available": True, "max_id": "c2"}},
        {"items": [_media("D")], "paging_info": {"more_available": False}},
    ]
    calls = []

    def fake_api(path, form=None):
        calls.append(form)
        if path.startswith("users/web_profile_info"):
            return {"data": {"user": {"id": "42", "is_private": False}}}
        return pages[len(calls) - 2]

    monkeypatch.setattr(instagram, "_api", fake_api)
    monkeypatch.setattr(instagram, "_PAGE_DELAY_S", 0)

    reels = instagram.list_reels("someone")
    assert [r["id"] for r in reels] == ["ig:A", "ig:B", "ig:C", "ig:D"]
    assert reels[0] == {"id": "ig:A", "title": "cap", "duration_s": 12, "channel": "someone"}
    assert reels[1]["title"] == "Reel by @someone"
    assert calls[2]["max_id"] == "c1"

    calls.clear()
    assert [r["id"] for r in instagram.list_reels("someone", limit=2)] == ["ig:A", "ig:B"]
    assert len(calls) == 2  # profile + one page: no paging past the limit


def test_list_reels_rejects_private_and_missing_accounts(monkeypatch):
    monkeypatch.setattr(instagram, "_api", lambda *a: {"data": {"user": {"id": "1", "is_private": True}}})
    with pytest.raises(ValueError, match="private"):
        instagram.list_reels("hidden")
    monkeypatch.setattr(instagram, "_api", lambda *a: {"data": {"user": None}})
    with pytest.raises(ValueError, match="not found"):
        instagram.list_reels("nobody")


def test_account_id_falls_back_to_profile_page(monkeypatch):
    # web_profile_info 400s for some business accounts (seen live on @midu.dev).
    def broken_api(path, form=None):
        raise urllib.error.HTTPError(path, 400, "Bad Request", {}, None)

    html = b'{"profile_id":"8242141302"}'

    class _Page:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return html

    monkeypatch.setattr(instagram, "_api", broken_api)
    monkeypatch.setattr(instagram.urllib.request, "urlopen", lambda url, timeout: _Page())
    assert instagram._account_id("midu.dev") == "8242141302"
    html = b"<html>no such user</html>"
    with pytest.raises(ValueError, match="not found"):
        instagram._account_id("nobody")


class _FakeYDL:
    info: dict = {}

    def __init__(self, opts):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        return {**_FakeYDL.info, "webpage_url": url}


_CFG = SimpleNamespace(yt_cookies_browser=None, yt_cookies_file=None)


def test_reel_metadata_keeps_prefix_and_uses_caption(monkeypatch):
    monkeypatch.setattr(youtube, "YoutubeDL", _FakeYDL)
    _FakeYDL.info = {"id": "DeewiSPpCrm", "title": "Video by someone", "channel": "someone",
                     "description": "Stop doing X\n#tips", "upload_date": "20261014"}
    meta = youtube.fetch_video_metadata("ig:DeewiSPpCrm", _CFG)
    assert meta.id == "ig:DeewiSPpCrm"
    assert meta.title == "Stop doing X"
    assert meta.caption == "Stop doing X\n#tips"
    assert meta.channel == "someone"

    # YouTube descriptions are not indexed as captions.
    _FakeYDL.info = {"id": "abc", "title": "T", "channel": "C", "description": "links"}
    meta = youtube.fetch_video_metadata("abc", _CFG)
    assert (meta.title, meta.caption) == ("T", None)
