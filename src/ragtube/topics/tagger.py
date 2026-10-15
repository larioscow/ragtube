"""LLM-driven topic + summary tagging for ingested videos."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field

from openai import APIConnectionError, OpenAI, OpenAIError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from ..config import Config
from ..ingest.chunker import Chunk
from ..store.db import slugify

log = logging.getLogger("ragtube.topics.tagger")


class _ConceptItem(BaseModel):
    name: str = Field(
        ...,
        description=(
            "A specific idea, technique, or claim discussed (e.g. 'RLHF', "
            "'optimistic UI', 'reciprocal rank fusion') — finer-grained than a topic."
        ),
    )
    note: str = Field(
        ...,
        description=(
            "1-2 sentences on what THIS video specifically says about the concept "
            "(its claim, take, or how it's used here). Used to synthesize across videos."
        ),
    )


class _VideoTagsSchema(BaseModel):
    """Strict-output schema for the tagger response."""

    summary: str = Field(
        ...,
        description=(
            "2-3 sentences capturing the video's actual content and core argument. "
            "Avoid filler like 'In this video the speaker discusses...'. Be specific."
        ),
    )
    topics: list[str] = Field(
        ...,
        description=(
            "3 to 6 short noun-phrase topic tags. Prefer reusing existing tags "
            "verbatim when applicable. Prefer specific over generic "
            "('Drizzle ORM' over 'databases')."
        ),
    )
    concepts: list[_ConceptItem] = Field(
        default_factory=list,
        description=(
            "2 to 8 specific ideas/claims the video makes, each with a short note. "
            "Reuse an existing concept name verbatim when the video discusses the "
            "same idea, so knowledge about it compounds across videos."
        ),
    )


@dataclass(frozen=True)
class ConceptMention:
    name: str
    note: str


@dataclass(frozen=True)
class VideoTags:
    summary: str
    topics: list[str]
    concepts: list[ConceptMention] = field(default_factory=list)


class TaggerError(RuntimeError):
    """Tagging failed; pipeline should fall through and continue without topics."""


class TaggingClient:
    def __init__(self, cfg: Config) -> None:
        if cfg.tag_disabled:
            raise TaggerError("Tagging is disabled (RAGTUBE_TAG_DISABLED=1).")
        if not cfg.openai_api_key:
            raise TaggerError("OPENAI_API_KEY is not set.")
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url)

    def tag_video(
        self,
        *,
        title: str,
        channel: str,
        transcript_excerpt: str,
        existing_topics: list[str],
        existing_concepts: list[str] | None = None,
    ) -> VideoTags:
        system_prompt = self._build_system_prompt(
            existing_topics, existing_concepts or []
        )
        user_prompt = (
            f"Title: {title}\n"
            f"Channel: {channel}\n\n"
            f"Transcript excerpt:\n{transcript_excerpt}"
        )
        try:
            completion = self._client.chat.completions.parse(
                model=self._cfg.tag_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=_VideoTagsSchema,
            )
        except (RateLimitError, APIConnectionError) as e:
            raise TaggerError(f"Transient API error: {e}") from e
        except (OpenAIError, ValidationError) as e:
            # Expected API/parse failures: 403 / 404 / model-not-found,
            # length/content-filter finish reasons, and schema-validation
            # errors from the strict-output parse. Unexpected Python errors
            # (e.g. an SDK signature change) deliberately propagate.
            raise TaggerError(f"Tagging API call failed: {e}") from e

        message = completion.choices[0].message
        if message.refusal:
            raise TaggerError(f"Model refused: {message.refusal}")
        parsed = message.parsed
        if parsed is None:
            raise TaggerError("Model returned an empty parsed result.")

        topics = _clean_topics(parsed.topics, max_topics=6)
        if not topics:
            raise TaggerError("Model returned no usable topics.")
        concepts = _clean_concepts(parsed.concepts, max_concepts=8)
        return VideoTags(
            summary=parsed.summary.strip(), topics=topics, concepts=concepts
        )

    def synthesize_concept(self, *, name: str, contributions: list[dict]) -> str:
        """Write an evolving cross-video synthesis of a concept (3-6 sentences).

        `contributions` is [{title, channel, note}, ...]. Integrates all
        perspectives, noting agreements/disagreements, favouring none. Raises
        TaggerError on API failure so the caller can skip (best-effort).
        """
        contrib_text = "\n\n".join(
            f"- ({c.get('channel', '?')} — {c.get('title', '?')}): {c.get('note', '')}"
            for c in contributions
            if (c.get("note") or "").strip()
        )
        system_prompt = (
            "You synthesize how a specific idea is treated across multiple "
            "videos in a personal knowledge base. Integrate ALL perspectives "
            "fairly, note agreements and disagreements, and favour no single "
            "source. Output only the synthesis prose — no headers, no markdown."
        )
        user_prompt = (
            f"CONCEPT: {name}\n\n"
            f"PER-VIDEO NOTES:\n{contrib_text}\n\n"
            "Write a concise 3-6 sentence synthesis that integrates these "
            "perspectives and how understanding of this concept evolves across them."
        )
        try:
            completion = self._client.chat.completions.create(
                model=self._cfg.tag_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=400,
            )
        except (RateLimitError, APIConnectionError) as e:
            raise TaggerError(f"Transient API error during synthesis: {e}") from e
        except OpenAIError as e:
            raise TaggerError(f"Synthesis API call failed: {e}") from e
        return (completion.choices[0].message.content or "").strip()

    @staticmethod
    def _build_system_prompt(
        existing_topics: list[str], existing_concepts: list[str]
    ) -> str:
        if existing_topics:
            topics_block = (
                "Existing topics in the user's KB (most-frequent first; reuse exactly when applicable):\n"
                + "\n".join(f"- {t}" for t in existing_topics)
            )
        else:
            topics_block = (
                "There are no existing topics in the user's KB yet. "
                "Pick topics that are reusable across other videos."
            )

        if existing_concepts:
            concepts_block = (
                "\n\nExisting concepts in the user's KB (reuse a name verbatim when the "
                "video discusses the same idea, so knowledge compounds):\n"
                + "\n".join(f"- {c}" for c in existing_concepts)
            )
        else:
            concepts_block = ""

        return (
            "You generate concise tagging metadata for a YouTube video or Instagram reel the user "
            "has saved to a personal knowledge base. The user reuses these tags "
            "to retrieve relevant videos when working on technical decisions, so "
            "tag and concept consistency matters more than creativity.\n\n"
            "Rules:\n"
            "- summary: 2-3 sentences. State what the video actually argues or teaches, not just its topic.\n"
            "- topics: 3 to 6 short noun-phrase tags. Reuse existing tags exactly when applicable. "
            "Prefer specific over generic ('Drizzle ORM' over 'databases'). Avoid creating duplicates "
            "that differ only in casing or pluralization from existing tags.\n"
            "- concepts: 2 to 8 specific ideas/claims, each with a 1-2 sentence note on what THIS "
            "video says about it. Reuse an existing concept name verbatim when applicable; concepts are "
            "finer-grained than topics (a topic is 'RAG'; a concept is 'reciprocal rank fusion').\n\n"
            f"{topics_block}{concepts_block}"
        )


def _clean_topics(raw: Iterable[str], *, max_topics: int) -> list[str]:
    """Strip, dedupe (case-insensitive), and cap the topic list."""
    seen: set[str] = set()
    out: list[str] = []
    for raw_topic in raw:
        if not isinstance(raw_topic, str):
            continue
        cleaned = raw_topic.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= max_topics:
            break
    return out


def _clean_concepts(raw: Iterable, *, max_concepts: int) -> list[ConceptMention]:
    """Strip, dedupe by SLUG, drop empty/unslugifiable names, cap.

    Accepts the parsed `_ConceptItem` objects (or anything with `.name`/`.note`).
    Dedup keys on `slugify(name)` — the SAME key storage uses for concepts —
    not on `name.lower()`. Otherwise punctuation/spacing variants the LLM emits
    ("optimistic UI" vs "optimistic-UI") survive here but collide in the DB,
    where the second link's ON CONFLICT note-update silently overwrites the
    first concept's note. Keeping the first occurrence matches upsert_concept's
    "first sighting is canonical" rule.
    """
    seen: set[str] = set()
    out: list[ConceptMention] = []
    for item in raw:
        name = (getattr(item, "name", "") or "").strip()
        note = (getattr(item, "note", "") or "").strip()
        key = slugify(name)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(ConceptMention(name=name, note=note))
        if len(out) >= max_concepts:
            break
    return out


def build_excerpt(chunks: list[Chunk], *, max_tokens: int) -> str:
    """Concatenate chunk text until ~max_tokens are accumulated.

    Uses cl100k_base via tiktoken — same encoder the chunker uses, so this
    avoids any new dependency surface.
    """
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    pieces: list[str] = []
    used = 0
    for c in chunks:
        n = len(enc.encode(c.text))
        if used + n > max_tokens and pieces:
            break
        pieces.append(c.text)
        used += n
        if used >= max_tokens:
            break
    return "\n\n".join(pieces)


def build_excerpt_from_text(texts: list[str], *, max_tokens: int) -> str:
    """Same as build_excerpt but for raw chunk text strings (used in backfill)."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    pieces: list[str] = []
    used = 0
    for t in texts:
        n = len(enc.encode(t))
        if used + n > max_tokens and pieces:
            break
        pieces.append(t)
        used += n
        if used >= max_tokens:
            break
    return "\n\n".join(pieces)
