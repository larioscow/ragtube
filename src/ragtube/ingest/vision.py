"""Vision description of key frames.

Turns scene-change key frames into prose descriptions (slide text, code,
diagrams, demos) using an OpenAI vision model at ingest time, so on-screen
content becomes embeddable, vector-searchable knowledge — not just JPEG paths
surfaced when a transcript hit happens to land on the same video.

Best-effort by design: a per-frame failure is logged and skipped, never fatal —
frame chunking is an enhancement layered on top of transcript ingest.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path

from openai import APIConnectionError, OpenAI, OpenAIError, RateLimitError

from ..config import Config

log = logging.getLogger("ragtube.ingest.vision")

_FRAME_PROMPT = (
    "Describe this single video frame in 1-3 factual sentences, focusing on "
    "visually significant content a transcript would miss:\n"
    "- Slides/text on screen: transcribe the key text.\n"
    "- Code: name the language and what the code does.\n"
    "- Diagrams: describe the structure and labels.\n"
    "- UI/demos: describe the tool or app shown.\n"
    "No speculation and no preamble — output only the description."
)


@dataclass(frozen=True)
class FrameDescription:
    timestamp_s: float
    path: Path
    description: str


class VisionError(RuntimeError):
    """Vision description is unavailable; caller skips frame-chunking, continues."""


class VisionDescriber:
    def __init__(self, cfg: Config) -> None:
        if not cfg.openai_api_key:
            raise VisionError("OPENAI_API_KEY is not set.")
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url)

    def describe(self, frames) -> list[FrameDescription]:
        """Describe each frame (objects with `.timestamp_s` and `.path`).

        Returns a FrameDescription per successfully-described, non-empty frame;
        frames that error or come back empty are skipped (logged).
        """
        out: list[FrameDescription] = []
        for fr in frames:
            try:
                desc = self._describe_one(Path(fr.path))
            except (RateLimitError, APIConnectionError, OpenAIError, OSError) as e:
                # OSError covers a missing/unreadable key-frame JPEG (read_bytes).
                log.warning("Vision describe failed for %s: %s", fr.path, e)
                continue
            if desc:
                out.append(
                    FrameDescription(
                        timestamp_s=fr.timestamp_s, path=Path(fr.path), description=desc
                    )
                )
        return out

    def _describe_one(self, image_path: Path) -> str:
        b64 = base64.b64encode(image_path.read_bytes()).decode()
        resp = self._client.chat.completions.create(
            model=self._cfg.vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _FRAME_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            temperature=0.2,
            max_tokens=256,
        )
        return (resp.choices[0].message.content or "").strip()
