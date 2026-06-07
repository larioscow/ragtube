"""Central configuration: paths, model names, chunk parameters."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    project_root: Path
    data_dir: Path
    db_path: Path
    audio_cache_dir: Path

    openai_api_key: str | None
    embedding_model: str
    embedding_dim: int
    embedding_batch_size: int

    chunk_target_tokens: int
    chunk_overlap_tokens: int

    whisper_model: str
    whisper_device: str
    whisper_compute_type: str

    transcript_languages: tuple[str, ...]

    yt_cookies_browser: str | None
    yt_cookies_file: str | None

    tag_model: str
    tag_disabled: bool
    tag_excerpt_tokens: int

    ingest_delay_s: float

    frames_dir: Path
    frames_scene_threshold: float
    frames_max_per_min: float
    frames_min_gap_s: float
    frames_max_height: int
    frames_jpeg_quality: int
    frames_per_hit: int

    # Vision-as-knowledge: describe key frames with a vision model at
    # ingest and embed the descriptions as searchable chunks. Defaulted so the
    # frozen Config stays constructible without these in tests/older callers.
    frames_describe: bool = False
    vision_model: str = "gpt-4o-mini"
    vision_max_frames: int = 40

    # Cross-video concept synthesis: when a concept gains a 2nd+ video, an
    # LLM rewrites an evolving synthesis that is embedded as a searchable hit.
    synth_disabled: bool = False

    # Multi-provider: point the OpenAI client at any OpenAI-compatible
    # endpoint (OpenRouter -> Claude/Gemini/100+ models, Azure, Together, Groq,
    # local vLLM/Ollama). None = OpenAI's default base URL.
    openai_base_url: str | None = None


def load_config() -> Config:
    # Load .env here (not at import) so importing the package has no env
    # side-effect; idempotent and cheap to call on every load.
    load_dotenv()
    root = _project_root()
    data_dir = Path(os.getenv("RAGTUBE_DATA_DIR", root / "data"))
    db_path = data_dir / "knowledge.db"
    audio_cache_dir = data_dir / "audio_cache"
    frames_dir = data_dir / "frames"
    data_dir.mkdir(parents=True, exist_ok=True)
    audio_cache_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    return Config(
        project_root=root,
        data_dir=data_dir,
        db_path=db_path,
        audio_cache_dir=audio_cache_dir,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        embedding_model=os.getenv("RAGTUBE_EMBED_MODEL", "text-embedding-3-large"),
        embedding_dim=int(os.getenv("RAGTUBE_EMBED_DIM", "3072")),
        embedding_batch_size=int(os.getenv("RAGTUBE_EMBED_BATCH", "100")),
        chunk_target_tokens=int(os.getenv("RAGTUBE_CHUNK_TOKENS", "800")),
        chunk_overlap_tokens=int(os.getenv("RAGTUBE_CHUNK_OVERLAP", "100")),
        whisper_model=os.getenv("RAGTUBE_WHISPER_MODEL", "base"),
        whisper_device=os.getenv("RAGTUBE_WHISPER_DEVICE", "cpu"),
        whisper_compute_type=os.getenv("RAGTUBE_WHISPER_COMPUTE", "int8"),
        transcript_languages=tuple(
            lang.strip()
            for lang in os.getenv("RAGTUBE_TRANSCRIPT_LANGS", "en").split(",")
            if lang.strip()
        ),
        yt_cookies_browser=os.getenv("RAGTUBE_YT_COOKIES_BROWSER") or None,
        yt_cookies_file=os.getenv("RAGTUBE_YT_COOKIES_FILE") or None,
        tag_model=os.getenv("RAGTUBE_TAG_MODEL", "gpt-4o-mini"),
        tag_disabled=os.getenv("RAGTUBE_TAG_DISABLED", "").strip() in {"1", "true", "yes"},
        tag_excerpt_tokens=int(os.getenv("RAGTUBE_TAG_EXCERPT_TOKENS", "3000")),
        ingest_delay_s=float(os.getenv("RAGTUBE_INGEST_DELAY_S", "2.0")),
        frames_dir=frames_dir,
        frames_scene_threshold=float(os.getenv("RAGTUBE_FRAMES_SCENE_THRESHOLD", "0.3")),
        frames_max_per_min=float(os.getenv("RAGTUBE_FRAMES_MAX_PER_MIN", "2.0")),
        frames_min_gap_s=float(os.getenv("RAGTUBE_FRAMES_MIN_GAP_S", "120")),
        frames_max_height=int(os.getenv("RAGTUBE_FRAMES_MAX_HEIGHT", "720")),
        frames_jpeg_quality=int(os.getenv("RAGTUBE_FRAMES_JPEG_QUALITY", "4")),
        frames_per_hit=int(os.getenv("RAGTUBE_FRAMES_PER_HIT", "3")),
        frames_describe=os.getenv("RAGTUBE_FRAMES_DESCRIBE", "").strip()
        in {"1", "true", "yes"},
        vision_model=os.getenv("RAGTUBE_VISION_MODEL", "gpt-4o-mini"),
        vision_max_frames=int(os.getenv("RAGTUBE_VISION_MAX_FRAMES", "40")),
        synth_disabled=os.getenv("RAGTUBE_SYNTH_DISABLED", "").strip()
        in {"1", "true", "yes"},
        openai_base_url=os.getenv("RAGTUBE_OPENAI_BASE_URL") or None,
    )
