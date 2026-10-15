"""Instagram reels: URL parsing and listing an account's public reels.

Reels are stored as `ig:<shortcode>`, so the yt-dlp paths (metadata, audio,
frames) can rebuild the reel URL from the id alone, and an id never collides
with an 11-character YouTube id.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

PREFIX = "ig:"

_REEL_RE = re.compile(r"instagram\.com/(?:[\w.]+/)?(?:p|tv|reels?)/([\w-]+)")
_ACCOUNT_RE = re.compile(r"instagram\.com/([\w.]+)/?(?:reels/?)?(?:[?#]|$)")
_NOT_ACCOUNTS = {"accounts", "direct", "explore", "p", "reel", "reels", "stories", "tv"}

# ponytail: the Android app's endpoints answer logged-out requests (the web
# ones return 401). If Instagram starts rejecting this UA, copy one from a
# current app build. Private accounts would need session cookies; not sent.
_API = "https://i.instagram.com/api/v1"
_HEADERS = {
    "User-Agent": (
        "Instagram 219.0.0.12.117 Android (31/12; 420dpi; 1080x2340; samsung; "
        "SM-G991B; o1s; exynos2100; en_US; 346138365)"
    ),
    "X-IG-App-ID": "567067343352427",
}
_PAGE_DELAY_S = 1.0


def is_instagram_url(url: str) -> bool:
    return "instagram.com/" in url


def reel_id(url: str) -> str | None:
    """`ig:<shortcode>` for a reel or post URL, None for anything else."""
    m = _REEL_RE.search(url)
    return PREFIX + m.group(1) if m else None


def username(url: str) -> str:
    m = _ACCOUNT_RE.search(url)
    if not m or m.group(1).lower() in _NOT_ACCOUNTS:
        raise ValueError(f"Not an Instagram reel or account URL: {url}")
    return m.group(1)


def reel_url(video_id: str) -> str:
    return f"https://www.instagram.com/reel/{video_id.removeprefix(PREFIX)}/"


def caption_title(caption: str | None) -> str:
    """First non-empty caption line, capped at 80 chars ("" without a caption)."""
    first = next((ln.strip() for ln in (caption or "").splitlines() if ln.strip()), "")
    return first if len(first) <= 80 else first[:79] + "…"


def _api(path: str, form: dict | None = None) -> dict:
    data = urllib.parse.urlencode(form).encode() if form else None
    req = urllib.request.Request(f"{_API}/{path}", data=data, headers=_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        # Instagram says why in the body ("Please wait a few minutes", ...).
        e.msg = f"{e.msg}: {e.read()[:200].decode('utf-8', 'replace')}"
        raise


def _account_id(user: str) -> str:
    q = urllib.parse.quote(user)
    try:
        account = (_api(f"users/web_profile_info/?username={q}").get("data") or {}).get("user")
    except urllib.error.HTTPError:
        # This endpoint 400s for some business accounts (a server-side schema
        # error); their logged-out profile page still carries the id. urllib's
        # own User-Agent matters: a browser UA gets a JS shell without it.
        with urllib.request.urlopen(f"https://www.instagram.com/{q}/", timeout=30) as resp:
            m = re.search(r'"profile_id":"(\d+)"', resp.read().decode("utf-8", "replace"))
        account = {"id": m.group(1)} if m else None
    if not account:
        raise ValueError(f"Instagram account @{user} not found")
    if account.get("is_private"):
        raise ValueError(f"@{user} is private; only public accounts can be ingested")
    return account["id"]


def list_reels(user: str, limit: int | None = None) -> list[dict]:
    """A public account's reels as ChannelEntry-shaped dicts, in profile order
    (pinned reels first, then newest).

    `limit` (falsy = all) stops paging early, so a large account doesn't cost
    a request per 12 reels it will never ingest.
    """
    account_id = _account_id(user)
    reels: dict[str, dict] = {}  # keyed by id: pinned reels can repeat later on
    max_id = None
    while not limit or len(reels) < limit:
        form = {"target_user_id": account_id, "page_size": 12}
        if max_id:
            form["max_id"] = max_id
        page = _api("clips/user/", form)
        for item in page.get("items") or []:
            media = item["media"]
            duration = media.get("video_duration")
            reels.setdefault(PREFIX + media["code"], {
                "id": PREFIX + media["code"],
                "title": caption_title((media.get("caption") or {}).get("text"))
                or f"Reel by @{user}",
                "duration_s": round(duration) if duration else None,
                "channel": user,
            })
        paging = page.get("paging_info") or {}
        max_id = paging.get("max_id")
        if not paging.get("more_available") or not max_id:
            break
        time.sleep(_PAGE_DELAY_S)
    return list(reels.values())[: limit or None]
