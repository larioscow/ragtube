"""Unit tests for the LLM tagger (mocks the OpenAI client)."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from ragtube.config import Config
from ragtube.ingest.chunker import Chunk
from ragtube.topics.tagger import (
    TaggerError,
    TaggingClient,
    _clean_topics,
    build_excerpt,
    build_excerpt_from_text,
)


def _cfg(**overrides) -> Config:
    base = dict(
        project_root="/tmp",
        data_dir="/tmp",
        db_path="/tmp/x.db",
        audio_cache_dir="/tmp/a",
        openai_api_key="sk-test",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
        embedding_batch_size=100,
        chunk_target_tokens=800,
        chunk_overlap_tokens=100,
        whisper_model="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_languages=("en",),
        yt_cookies_browser=None,
        yt_cookies_file=None,
        tag_model="gpt-4o-mini",
        tag_disabled=False,
        tag_excerpt_tokens=3000,
        ingest_delay_s=0.0,
        frames_dir="/tmp/frames",
        frames_scene_threshold=0.3,
        frames_max_per_min=2.0,
        frames_min_gap_s=120.0,
        frames_max_height=720,
        frames_jpeg_quality=4,
        frames_per_hit=3,
    )
    base.update(overrides)
    return Config(**base)


# -- _clean_topics ----------------------------------------------------------


def test_clean_topics_strips_and_dedupes_case_insensitive():
    out = _clean_topics(
        ["AI Agents", "  AI Agents ", "ai agents", "RAG"], max_topics=6
    )
    assert out == ["AI Agents", "RAG"]


def test_clean_topics_caps_at_max():
    out = _clean_topics(["a", "b", "c", "d", "e", "f", "g"], max_topics=3)
    assert out == ["a", "b", "c"]


def test_clean_topics_drops_blanks_and_non_strings():
    out = _clean_topics(["", "  ", None, 7, "valid"], max_topics=6)  # type: ignore[list-item]
    assert out == ["valid"]


# -- build_excerpt(_from_text) ---------------------------------------------


def test_build_excerpt_stops_when_token_budget_filled():
    chunks = [
        Chunk(index=i, start_s=0.0, end_s=1.0, text="hello world " * 50)
        for i in range(10)
    ]
    out = build_excerpt(chunks, max_tokens=200)
    # Each chunk is roughly 50*2=100 tokens. We expect ~2 chunks.
    assert "hello world" in out
    assert len(out.split("\n\n")) <= 4


def test_build_excerpt_from_text_short_input_returns_all():
    out = build_excerpt_from_text(["a", "b", "c"], max_tokens=1000)
    assert out == "a\n\nb\n\nc"


# -- TaggingClient construction --------------------------------------------


def test_tagging_client_disabled_raises():
    with pytest.raises(TaggerError, match="disabled"):
        TaggingClient(_cfg(tag_disabled=True))


def test_tagging_client_no_key_raises():
    with pytest.raises(TaggerError, match="OPENAI_API_KEY"):
        TaggingClient(_cfg(openai_api_key=None))


def test_tagging_client_threads_base_url(monkeypatch):
    # F7: a configured OpenAI-compatible base_url reaches the client (so
    # OpenRouter/Azure/local endpoints work). Same one-liner in embed + vision.
    captured = {}

    def _fake_openai(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("ragtube.topics.tagger.OpenAI", _fake_openai)
    TaggingClient(_cfg(openai_base_url="https://openrouter.ai/api/v1"))
    assert captured.get("base_url") == "https://openrouter.ai/api/v1"
    assert captured.get("api_key") == "sk-test"


# -- TaggingClient.tag_video happy / failure paths --------------------------


@dataclass
class _FakeMessage:
    parsed: object | None
    refusal: str | None = None


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeCompletion:
    choices: list[_FakeChoice]


class _FakeParsedSchema:
    def __init__(self, summary: str, topics: list[str], concepts=None):
        self.summary = summary
        self.topics = topics
        self.concepts = concepts or []


def _client_with_parse_returning(parsed=None, refusal=None, raises=None):
    fake_openai = MagicMock()
    if raises is not None:
        fake_openai.chat.completions.parse.side_effect = raises
    else:
        fake_openai.chat.completions.parse.return_value = _FakeCompletion(
            choices=[_FakeChoice(message=_FakeMessage(parsed=parsed, refusal=refusal))]
        )
    return fake_openai


def test_tag_video_happy_path(monkeypatch):
    from types import SimpleNamespace

    parsed = _FakeParsedSchema(
        summary="Argues that selling outcomes beats selling platforms.",
        topics=["AI Agents", "Sales", "Solo Founder"],
        concepts=[SimpleNamespace(name="Outcome Selling", note="Sell results, not tools.")],
    )
    fake = _client_with_parse_returning(parsed=parsed)
    monkeypatch.setattr(
        "ragtube.topics.tagger.OpenAI", lambda **kwargs: fake
    )
    client = TaggingClient(_cfg())
    tags = client.tag_video(
        title="900+ hours of building AI agents",
        channel="Zack Kirk",
        transcript_excerpt="Here is the transcript...",
        existing_topics=["AI Agents", "Sales"],
        existing_concepts=["Outcome Selling"],
    )
    assert tags.summary.startswith("Argues")
    assert tags.topics == ["AI Agents", "Sales", "Solo Founder"]
    # Concepts flow through with their per-video notes.
    assert [c.name for c in tags.concepts] == ["Outcome Selling"]
    assert tags.concepts[0].note == "Sell results, not tools."
    # Confirm the prompt primed existing topics AND concepts.
    args, kwargs = fake.chat.completions.parse.call_args
    sys_msg = next(m["content"] for m in kwargs["messages"] if m["role"] == "system")
    assert "AI Agents" in sys_msg
    assert "Sales" in sys_msg
    assert "Outcome Selling" in sys_msg


def test_tag_video_refusal_raises_tagger_error(monkeypatch):
    fake = _client_with_parse_returning(parsed=None, refusal="No.")
    monkeypatch.setattr(
        "ragtube.topics.tagger.OpenAI", lambda **kwargs: fake
    )
    client = TaggingClient(_cfg())
    with pytest.raises(TaggerError, match="refused"):
        client.tag_video(
            title="x", channel="y", transcript_excerpt="z", existing_topics=[]
        )


def test_tag_video_openai_error_raises_tagger_error(monkeypatch):
    # Expected API failures (403/404/model-not-found, finish-reason errors)
    # are OpenAIError subclasses and must surface as TaggerError so the
    # pipeline can skip tagging and continue.
    from openai import OpenAIError

    fake = _client_with_parse_returning(raises=OpenAIError("404 model not found"))
    monkeypatch.setattr(
        "ragtube.topics.tagger.OpenAI", lambda **kwargs: fake
    )
    client = TaggingClient(_cfg())
    with pytest.raises(TaggerError):
        client.tag_video(
            title="x", channel="y", transcript_excerpt="z", existing_topics=[]
        )


def test_tag_video_validation_error_raises_tagger_error(monkeypatch):
    # The strict-output .parse path can raise pydantic.ValidationError when
    # the model output does not match the schema; that is an expected parse
    # failure and must become TaggerError, not propagate.
    from pydantic import ValidationError

    err = ValidationError.from_exception_data("VideoTags", [])
    fake = _client_with_parse_returning(raises=err)
    monkeypatch.setattr(
        "ragtube.topics.tagger.OpenAI", lambda **kwargs: fake
    )
    client = TaggingClient(_cfg())
    with pytest.raises(TaggerError):
        client.tag_video(
            title="x", channel="y", transcript_excerpt="z", existing_topics=[]
        )


def test_tag_video_unexpected_error_propagates(monkeypatch):
    # A genuine programming bug (e.g. an AttributeError from a typo or an SDK
    # signature/attribute change) must NOT be swallowed as TaggerError —
    # otherwise a broken tagger ships invisibly and every video ingests with
    # no topics behind a single warning line.
    fake = _client_with_parse_returning(raises=AttributeError("typo bug"))
    monkeypatch.setattr(
        "ragtube.topics.tagger.OpenAI", lambda **kwargs: fake
    )
    client = TaggingClient(_cfg())
    with pytest.raises(AttributeError):
        client.tag_video(
            title="x", channel="y", transcript_excerpt="z", existing_topics=[]
        )


def test_synthesize_concept_builds_prompt_and_returns_text(monkeypatch):
    from types import SimpleNamespace

    fake = MagicMock()
    fake.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="RAG blends retrieval and generation.")
            )
        ]
    )
    monkeypatch.setattr("ragtube.topics.tagger.OpenAI", lambda **kw: fake)
    client = TaggingClient(_cfg())
    out = client.synthesize_concept(
        name="RAG",
        contributions=[
            {"title": "V1", "channel": "C1", "note": "retrieval first"},
            {"title": "V2", "channel": "C2", "note": "then generate"},
        ],
    )
    assert out == "RAG blends retrieval and generation."
    _, kwargs = fake.chat.completions.create.call_args
    user_msg = next(m["content"] for m in kwargs["messages"] if m["role"] == "user")
    assert "RAG" in user_msg
    assert "retrieval first" in user_msg and "then generate" in user_msg


def test_tag_video_empty_topics_raises(monkeypatch):
    parsed = _FakeParsedSchema(summary="ok", topics=["", "  "])
    fake = _client_with_parse_returning(parsed=parsed)
    monkeypatch.setattr(
        "ragtube.topics.tagger.OpenAI", lambda **kwargs: fake
    )
    client = TaggingClient(_cfg())
    with pytest.raises(TaggerError, match="no usable topics"):
        client.tag_video(
            title="x", channel="y", transcript_excerpt="z", existing_topics=[]
        )
