CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    channel_id TEXT,
    published_at TEXT,
    duration_s INTEGER,
    transcript_source TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_s REAL,
    end_s REAL,
    text TEXT NOT NULL,
    -- 'transcript' (spoken captions/whisper) or 'frame' (vision description of
    -- an on-screen key frame). Frame chunks also carry frame_path.
    source TEXT NOT NULL DEFAULT 'transcript',
    frame_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_chunks_video ON chunks(video_id);

CREATE TABLE IF NOT EXISTS topics (
    slug TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS video_topics (
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    topic_slug TEXT NOT NULL REFERENCES topics(slug) ON DELETE CASCADE,
    PRIMARY KEY (video_id, topic_slug)
);

CREATE INDEX IF NOT EXISTS idx_video_topics_topic ON video_topics(topic_slug);

CREATE TABLE IF NOT EXISTS concepts (
    slug TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- A concept is a specific idea/claim (finer than a topic). `note` is what THIS
-- video says about it — the per-video contribution that cross-video synthesis
-- compounds over.
CREATE TABLE IF NOT EXISTS video_concepts (
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    concept_slug TEXT NOT NULL REFERENCES concepts(slug) ON DELETE CASCADE,
    note TEXT,
    PRIMARY KEY (video_id, concept_slug)
);

CREATE INDEX IF NOT EXISTS idx_video_concepts_concept ON video_concepts(concept_slug);

-- F6: an evolving, LLM-written synthesis of a concept across all the videos
-- that touch it. The synthesis text is embedded (vec_synth_<dim>, keyed by
-- this id) so a query can hit a compiled cross-video overview, not just raw
-- chunks — something a keyword (FTS) synthesis store cannot do.
CREATE TABLE IF NOT EXISTS concept_synthesis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    concept_slug TEXT NOT NULL UNIQUE REFERENCES concepts(slug) ON DELETE CASCADE,
    synthesis TEXT NOT NULL,
    contribution_count INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_s REAL NOT NULL,
    path TEXT NOT NULL,
    UNIQUE (video_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_frames_video_t ON frames(video_id, timestamp_s);
