# ragtube

A local knowledge base over YouTube videos and Instagram reels you pick, available to Claude Code and other MCP clients. It pulls transcripts, embeds them, and lets your agent search across them; answers come from your sources, with the video and channel cited. Everything stays on your machine except the embedding and tagging calls to OpenAI.

## Install

Needs Python 3.12+, `ffmpeg`, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/larioscow/ragtube.git
cd ragtube
uv sync
cp .env.example .env   # then put your OPENAI_API_KEY in it
```

The first video without captions downloads the `faster-whisper` base model (~140 MB).

## Connect it to your MCP client

Register once, from the repo directory:

```bash
claude mcp add ragtube --scope user -- "$(pwd)/.venv/bin/ragtube-mcp"
```

Or add it under `mcpServers` in your client config:

```json
{ "mcpServers": { "ragtube": { "command": "/abs/path/to/ragtube/.venv/bin/ragtube-mcp" } } }
```

`OPENAI_API_KEY` is read from the environment or a `.env` in the repo. Restart the client, then ask things like "what's in my knowledge base?", "should I use X or Y here?", or "add this channel: <url>".

## CLI

```bash
# add a single video, a playlist, or a whole channel
uv run ragtube ingest "https://www.youtube.com/watch?v=<id>"
uv run ragtube ingest "https://www.youtube.com/@<handle>"

# add an Instagram reel, or an account's reels (--limit N keeps the first N)
uv run ragtube ingest "https://www.instagram.com/reel/<code>/"
uv run ragtube ingest "https://www.instagram.com/<username>/" --limit 20

# choose which videos (or reels) from a channel/playlist/account to add
uv run ragtube pick "https://www.youtube.com/@<handle>"

# search (add --json for raw output)
uv run ragtube search "your query"
uv run ragtube search "your query" --topics "AI Agents,Sales"

# browse and maintain
uv run ragtube list [--channel "Name"]
uv run ragtube topics
uv run ragtube remove <video_id|@Channel Name>
uv run ragtube reindex           # re-embed after changing the model or dimension
uv run ragtube backfill-topics   # tag videos that don't have topics yet
```

Transcripts come from yt-dlp captions, with a local Whisper fallback when a video
has none. Each video gets tagged with topics, concepts, and a short summary in one
LLM call. Re-ingesting a video that's already stored does nothing.

## MCP tools

- `search_knowledge(query, topics?, limit?)` — semantic search; returns passages with their source video and channel.
- `list_topics()` — the topics in the base and how many videos each has.
- `list_sources()` — every video with its topics, concepts, and summary.
- `get_transcript(video_id)` — the full transcript of one stored video.
- `discover_videos(query, limit?)` — search YouTube for videos to add (does not add them).
- `ingest_url(url, with_frames?, limit?)` — add a video, playlist, or channel, or an Instagram reel or account.

## Instagram

An Instagram reel URL (`/reel/<code>/`, `/p/<code>/`) adds that reel; an
account URL (`instagram.com/<username>/`) adds the account's reels in profile
order, pinned ones first, then newest. Reels are stored with `ig:<code>` ids,
so `get_transcript("ig:<code>")` and `ragtube remove ig:<code>` work as they do
for videos, and the username is the channel (`ragtube remove @<username>`).

Reels have no caption tracks, so they're always transcribed with Whisper, and
the post caption is indexed with the speech: for a music-only reel, the caption
is the text. No Instagram login is needed, so private accounts can't be added.
If Instagram rate-limits a long run, the failed reels show up in the report;
running the same command again skips the reels already stored.

## Key frames

`ingest --with-frames` extracts scene-change frames, so a search hit can point at
the relevant still. With `RAGTUBE_FRAMES_DESCRIBE=1` those frames are also described
by a vision model and embedded, so a query can match something shown on screen (a
slide, a code snippet) that was never spoken.

## Cross-video summaries

When two or more videos cover the same concept, ragtube writes a short summary
across them and embeds it, so a search can return that combined view alongside
individual passages. Set `RAGTUBE_SYNTH_DISABLED=1` to turn it off.

## Other providers

`RAGTUBE_OPENAI_BASE_URL` points the client at any OpenAI-compatible endpoint
(OpenRouter, Azure, Together, a local vLLM/Ollama server), so tagging and
embeddings can run through providers other than OpenAI.

## Configuration

All of these are optional except `OPENAI_API_KEY`. Defaults are in `src/ragtube/config.py`.

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | (required) | Key for embeddings and tagging. |
| `RAGTUBE_OPENAI_BASE_URL` | (unset) | OpenAI-compatible endpoint override. |
| `RAGTUBE_EMBED_MODEL` | `text-embedding-3-large` | Embedding model. |
| `RAGTUBE_EMBED_DIM` | `3072` | Vector size; must be one the model supports. Change, then `reindex`. |
| `RAGTUBE_EMBED_BATCH` | `100` | Texts per embedding request. |
| `RAGTUBE_CHUNK_TOKENS` | `800` | Target tokens per chunk. |
| `RAGTUBE_CHUNK_OVERLAP` | `100` | Token overlap between chunks. |
| `RAGTUBE_TAG_MODEL` | `gpt-4o-mini` | Model for topics, concepts, summary, and synthesis. |
| `RAGTUBE_TAG_DISABLED` | (unset) | `1` to skip tagging. |
| `RAGTUBE_TAG_EXCERPT_TOKENS` | `3000` | How much transcript the tagger sees. |
| `RAGTUBE_SYNTH_DISABLED` | (unset) | `1` to disable cross-video summaries. |
| `RAGTUBE_FRAMES_DESCRIBE` | (unset) | `1` to describe and embed key frames. |
| `RAGTUBE_VISION_MODEL` | `gpt-4o-mini` | Vision model for frame description. |
| `RAGTUBE_VISION_MAX_FRAMES` | `40` | Max frames described per video (`<=0` for no cap). |
| `RAGTUBE_WHISPER_MODEL` | `base` | `tiny`/`base`/`small`/`medium`/`large-v3`/… |
| `RAGTUBE_WHISPER_DEVICE` | `cpu` | `cpu` or `cuda`. |
| `RAGTUBE_WHISPER_COMPUTE` | `int8` | e.g. `int8` (CPU), `float16` (GPU). |
| `RAGTUBE_TRANSCRIPT_LANGS` | `en` | Comma-separated caption language priority. |
| `RAGTUBE_DATA_DIR` | `./data` | Where the database, frames, and caches live. |
| `RAGTUBE_INGEST_DELAY_S` | `2.0` | Pause between videos in bulk ingest, to avoid 429s. |
| `RAGTUBE_YT_COOKIES_BROWSER` | (unset) | Load cookies from a browser (`safari`/`chrome`/…) for the bot check. |
| `RAGTUBE_YT_COOKIES_FILE` | (unset) | Or a path to an exported `cookies.txt`. |
| `RAGTUBE_FRAMES_SCENE_THRESHOLD` | `0.3` | ffmpeg scene-change threshold; lower means more frames. |
| `RAGTUBE_FRAMES_MAX_PER_MIN` | `2.0` | Cap on average frames per minute. |
| `RAGTUBE_FRAMES_MIN_GAP_S` | `120` | Insert a filler frame if no cut within this gap. |
| `RAGTUBE_FRAMES_MAX_HEIGHT` | `720` | Capped download/JPEG height. |
| `RAGTUBE_FRAMES_JPEG_QUALITY` | `4` | ffmpeg `-q:v`; lower is better and larger. |
| `RAGTUBE_FRAMES_PER_HIT` | `3` | Max frames attached to a transcript hit. |

If yt-dlp reports "Sign in to confirm you're not a bot", set
`RAGTUBE_YT_COOKIES_BROWSER` (on macOS, `safari` usually works) or
`RAGTUBE_YT_COOKIES_FILE`, then try again.

## Tests

```bash
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
