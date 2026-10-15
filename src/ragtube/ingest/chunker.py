"""Transcript-segment-aware chunker.

Input: a list of (start_s, end_s, text) segments produced by either YouTube
captions or Whisper. Output: a list of Chunk objects sized to ~target_tokens
with token-level overlap, preserving the start of the first source segment
and the end of the last source segment in each chunk.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import tiktoken


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class Chunk:
    index: int
    start_s: float | None
    end_s: float | None
    text: str


_ENC = tiktoken.get_encoding("cl100k_base")


def _tokens(text: str) -> list[int]:
    return _ENC.encode(text)


def _detokenize(tokens: Sequence[int]) -> str:
    return _ENC.decode(list(tokens))


def chunk_segments(
    segments: Iterable[Segment],
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    """Group transcript segments into overlapping token-bounded chunks.

    The chunker walks segments in order, accumulating their text and tracking
    cumulative token counts. When a chunk would exceed `target_tokens`, it's
    emitted, and the next chunk re-includes the trailing `overlap_tokens` from
    the previous chunk's tail (token overlap, not segment overlap).
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be > 0")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be in [0, target_tokens)")

    seg_list = [s for s in segments if s.text.strip()]
    if not seg_list:
        return []

    # Segments arrive stripped; the leading space keeps "be" + "the" from
    # gluing into "bethe" across a segment boundary.
    seg_tokens: list[list[int]] = [
        _tokens(s.text if i == 0 else " " + s.text) for i, s in enumerate(seg_list)
    ]

    chunks: list[Chunk] = []
    chunk_index = 0
    cur_tokens: list[int] = []
    cur_start: float | None = None
    cur_end: float | None = None

    def flush() -> None:
        nonlocal chunk_index, cur_tokens, cur_start, cur_end
        if not cur_tokens:
            return
        text = _detokenize(cur_tokens).strip()
        if text:
            chunks.append(
                Chunk(
                    index=chunk_index,
                    start_s=cur_start,
                    end_s=cur_end,
                    text=text,
                )
            )
            chunk_index += 1
        cur_tokens = []
        cur_start = None
        cur_end = None

    i = 0
    while i < len(seg_list):
        seg = seg_list[i]
        toks = seg_tokens[i]

        if not cur_tokens:
            cur_start = seg.start_s

        # Split single segments larger than target into multiple chunks.
        if len(toks) > target_tokens and not cur_tokens:
            for j in range(0, len(toks), target_tokens - overlap_tokens):
                window = toks[j : j + target_tokens]
                if not window:
                    break
                text = _detokenize(window).strip()
                if text:
                    chunks.append(
                        Chunk(
                            index=chunk_index,
                            start_s=seg.start_s,
                            end_s=seg.end_s,
                            text=text,
                        )
                    )
                    chunk_index += 1
            i += 1
            continue

        if cur_tokens and len(cur_tokens) + len(toks) > target_tokens:
            tail = cur_tokens[-overlap_tokens:] if overlap_tokens else []
            flush()
            cur_tokens = list(tail)
            cur_start = seg.start_s
            cur_end = seg.start_s

        cur_tokens.extend(toks)
        cur_end = seg.end_s
        i += 1

        if len(cur_tokens) >= target_tokens:
            tail = cur_tokens[-overlap_tokens:] if overlap_tokens else []
            flush()
            cur_tokens = list(tail)
            if cur_tokens:
                cur_start = seg.start_s
                cur_end = seg.end_s

    flush()
    return chunks
