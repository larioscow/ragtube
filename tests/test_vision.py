"""VisionDescriber: describe frames, skip failures/empties (mocked OpenAI)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError

from ragtube.ingest import vision
from ragtube.ingest.vision import VisionDescriber, VisionError


def _resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _cfg():
    return SimpleNamespace(
        openai_api_key="sk-test", vision_model="gpt-4o-mini", openai_base_url=None
    )


def test_vision_requires_api_key():
    with pytest.raises(VisionError):
        VisionDescriber(SimpleNamespace(openai_api_key=None, vision_model="gpt-4o-mini"))


def test_describe_returns_ok_frames_and_skips_failures_and_empties(monkeypatch, tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        p.write_bytes(b"\xff\xd8\xff\xe0fake")  # minimal jpeg-ish bytes
        paths.append(p)
    frames = [SimpleNamespace(timestamp_s=float(i), path=p) for i, p in enumerate(paths)]

    fake = MagicMock()
    fake.chat.completions.create.side_effect = [
        _resp("A slide titled 'Intro to RAG'."),  # frame 0 -> kept
        OpenAIError("boom"),                        # frame 1 -> skipped (caught)
        _resp("   "),                               # frame 2 -> empty after strip -> skipped
    ]
    monkeypatch.setattr(vision, "OpenAI", lambda **kw: fake)

    out = VisionDescriber(_cfg()).describe(frames)

    assert len(out) == 1
    assert out[0].timestamp_s == 0.0
    assert out[0].description == "A slide titled 'Intro to RAG'."
    assert out[0].path == paths[0]
    # all three frames were attempted
    assert fake.chat.completions.create.call_count == 3


def test_describe_skips_unreadable_frame(monkeypatch, tmp_path):
    # a missing/unreadable JPEG raises OSError in read_bytes
    # BEFORE the API call; it must be skip-logged, not escape describe().
    good = tmp_path / "g.jpg"
    good.write_bytes(b"\xff\xd8\xff\xe0fake")
    missing = tmp_path / "missing.jpg"  # never created
    frames = [
        SimpleNamespace(timestamp_s=0.0, path=good),
        SimpleNamespace(timestamp_s=1.0, path=missing),
    ]
    fake = MagicMock()
    fake.chat.completions.create.return_value = _resp("a slide")
    monkeypatch.setattr(vision, "OpenAI", lambda **kw: fake)

    out = VisionDescriber(_cfg()).describe(frames)

    # missing file -> OSError -> skipped; only the readable frame survives.
    assert [d.timestamp_s for d in out] == [0.0]
