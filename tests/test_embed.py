"""Regression tests for the OpenAI embeddings client (mocks the client).

Covers two bugs in ``ragtube.embed.openai``:

* The ``embeddings.create`` call must forward ``dimensions`` and validate that
  the returned vector length matches ``cfg.embedding_dim``.
* ``_embed_batch_with_retry`` must retry transient 5xx ``InternalServerError``
  but re-raise a 400 ``BadRequestError`` once with an actionable message.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
from openai import BadRequestError, InternalServerError, RateLimitError

from ragtube.config import Config
from ragtube.embed.openai import EmbeddingClient


def _cfg(**overrides) -> Config:
    base = dict(
        project_root="/tmp",
        data_dir="/tmp",
        db_path="/tmp/x.db",
        audio_cache_dir="/tmp/a",
        openai_api_key="sk-test",
        embedding_model="text-embedding-3-large",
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


# -- Fakes -------------------------------------------------------------------


@dataclass
class _FakeEmbedding:
    embedding: list[float]


@dataclass
class _FakeResponse:
    data: list[_FakeEmbedding]


def _resp(*vectors: list[float]) -> _FakeResponse:
    return _FakeResponse(data=[_FakeEmbedding(embedding=v) for v in vectors])


# The real openai error classes require an ``httpx.Response`` to construct.
# Subclasses with a trivial ``__init__`` still satisfy the ``except`` clauses
# (which match on isinstance) while keeping the tests offline.
class _FakeInternalServerError(InternalServerError):
    def __init__(self, message: str = "500 server error") -> None:
        Exception.__init__(self, message)


class _FakeBadRequestError(BadRequestError):
    def __init__(self, message: str = "400 bad request") -> None:
        Exception.__init__(self, message)


class _FakeRateLimitError(RateLimitError):
    def __init__(self, message: str = "429 rate limited") -> None:
        Exception.__init__(self, message)


def _client_with(fake_openai: MagicMock, monkeypatch) -> EmbeddingClient:
    monkeypatch.setattr(
        "ragtube.embed.openai.OpenAI", lambda **kwargs: fake_openai
    )
    # Never actually sleep between retries.
    monkeypatch.setattr("ragtube.embed.openai.time.sleep", lambda _s: None)
    return EmbeddingClient(_cfg())


# -- Bug #2: dimensions forwarding + length validation ----------------------


def test_embed_forwards_dimensions(monkeypatch):
    fake = MagicMock()
    fake.embeddings.create.return_value = _resp([0.0] * 1536)
    client = _client_with(fake, monkeypatch)

    out = client.embed(["hello"])

    assert out == [[0.0] * 1536]
    _args, kwargs = fake.embeddings.create.call_args
    assert kwargs["dimensions"] == 1536
    assert kwargs["model"] == "text-embedding-3-large"


def test_embed_length_mismatch_raises_clear_error(monkeypatch):
    fake = MagicMock()
    # Model ignored the truncation and returned its native 3072-length vector.
    fake.embeddings.create.return_value = _resp([0.0] * 3072)
    client = _client_with(fake, monkeypatch)

    with pytest.raises(RuntimeError) as exc:
        client.embed(["hello"])

    msg = str(exc.value)
    assert "3072" in msg
    assert "1536" in msg
    assert "RAGTUBE_EMBED_DIM" in msg


# -- Bug #4: retry on 5xx, re-raise 400 once --------------------------------


def test_internal_server_error_is_retried_then_succeeds(monkeypatch):
    fake = MagicMock()
    fake.embeddings.create.side_effect = [
        _FakeInternalServerError(),
        _resp([0.1] * 1536),
    ]
    client = _client_with(fake, monkeypatch)

    out = client.embed(["hello"])

    assert out == [[0.1] * 1536]
    assert fake.embeddings.create.call_count == 2


def test_rate_limit_error_is_retried_then_succeeds(monkeypatch):
    fake = MagicMock()
    fake.embeddings.create.side_effect = [
        _FakeRateLimitError(),
        _resp([0.2] * 1536),
    ]
    client = _client_with(fake, monkeypatch)

    out = client.embed(["hello"])

    assert out == [[0.2] * 1536]
    assert fake.embeddings.create.call_count == 2


def test_bad_request_is_not_retried_and_gives_actionable_message(monkeypatch):
    fake = MagicMock()
    fake.embeddings.create.side_effect = _FakeBadRequestError()
    client = _client_with(fake, monkeypatch)

    with pytest.raises(RuntimeError) as exc:
        client.embed(["hello"])

    msg = str(exc.value)
    assert "RAGTUBE_EMBED_BATCH" in msg
    assert "RAGTUBE_CHUNK_TOKENS" in msg
    # Re-raised on the first attempt, never retried.
    assert fake.embeddings.create.call_count == 1
