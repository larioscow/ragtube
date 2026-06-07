"""OpenAI embeddings client with batching and retry."""

from __future__ import annotations

import time
from collections.abc import Sequence

from openai import (
    APIConnectionError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from ..config import Config


class EmbeddingClient:
    def __init__(self, cfg: Config) -> None:
        if not cfg.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file or environment."
            )
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a list of texts, returning aligned embeddings."""
        out: list[list[float]] = []
        batch_size = self._cfg.embedding_batch_size
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            embeddings = self._embed_batch_with_retry(batch)
            out.extend(embeddings)
        return out

    def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        max_attempts = 5
        delay = 1.0
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = self._client.embeddings.create(
                    model=self._cfg.embedding_model,
                    input=batch,
                    dimensions=self._cfg.embedding_dim,
                )
                embeddings = [d.embedding for d in resp.data]
                for emb in embeddings:
                    if len(emb) != self._cfg.embedding_dim:
                        raise RuntimeError(
                            "Embedding length mismatch: model "
                            f"{self._cfg.embedding_model!r} returned a vector of "
                            f"length {len(emb)} but RAGTUBE_EMBED_DIM is "
                            f"{self._cfg.embedding_dim}. Set RAGTUBE_EMBED_DIM to a "
                            "dimension the model supports."
                        )
                return embeddings
            except BadRequestError as e:
                # A 400 is a permanent client error; retrying is pointless.
                raise RuntimeError(
                    "OpenAI rejected the embeddings request (400 Bad Request). "
                    "The batch is likely too large or a chunk exceeds the model "
                    "context. Try lowering RAGTUBE_EMBED_BATCH or RAGTUBE_CHUNK_TOKENS. "
                    f"Original error: {e}"
                ) from e
            except (RateLimitError, APIConnectionError, InternalServerError) as e:
                last_err = e
                if attempt == max_attempts - 1:
                    break
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
        assert last_err is not None
        raise last_err
