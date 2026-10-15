from ragtube.ingest.chunker import Segment, chunk_segments


def _seg(start: float, end: float, text: str) -> Segment:
    return Segment(start_s=start, end_s=end, text=text)


def test_empty_input_returns_empty_list():
    assert chunk_segments([], target_tokens=100, overlap_tokens=10) == []


def test_short_input_produces_single_chunk():
    segs = [_seg(0.0, 1.0, "hello"), _seg(1.0, 2.0, "world")]
    chunks = chunk_segments(segs, target_tokens=100, overlap_tokens=10)
    assert len(chunks) == 1
    assert chunks[0].start_s == 0.0
    assert chunks[0].end_s == 2.0
    # Joined with a space, not glued into "helloworld".
    assert chunks[0].text == "hello world"
    assert chunks[0].index == 0


def test_long_input_splits_into_multiple_chunks_with_overlap():
    segs = [
        _seg(float(i), float(i + 1), f"sentence number {i} with some words")
        for i in range(80)
    ]
    chunks = chunk_segments(segs, target_tokens=50, overlap_tokens=10)
    assert len(chunks) >= 2
    # Indices monotonically increase from 0
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # First chunk starts at 0
    assert chunks[0].start_s == 0.0
    # Last chunk ends at 80
    assert chunks[-1].end_s == 80.0
    # Chunks overlap textually somewhere (token-level overlap → string overlap)
    overlap_found = any(
        chunks[i].text.split()[-1] in chunks[i + 1].text.split()
        for i in range(len(chunks) - 1)
    )
    assert overlap_found


def test_oversized_single_segment_is_split():
    long_text = " ".join(["word"] * 500)
    segs = [_seg(0.0, 60.0, long_text)]
    chunks = chunk_segments(segs, target_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    for c in chunks:
        assert c.start_s == 0.0
        assert c.end_s == 60.0


def test_carried_over_tail_seeds_start_timestamp():
    # Many short segments force repeated post-extend flushes, each carrying a
    # non-empty overlap tail into the next chunk. Regression: the tail's
    # start_s must be re-seeded so no chunk (esp. index >= 2) emits start_s=None.
    segs = [_seg(float(i), float(i) + 0.5, "alpha beta gamma") for i in range(60)]
    chunks = chunk_segments(segs, target_tokens=40, overlap_tokens=10)
    assert len(chunks) >= 3
    prev_start = None
    for c in chunks:
        assert c.start_s is not None, f"chunk {c.index} has start_s=None"
        assert c.end_s is not None, f"chunk {c.index} has end_s=None"
        if prev_start is not None:
            assert c.start_s >= prev_start, "chunk start timestamps must be monotonic-ish"
        prev_start = c.start_s


def test_invalid_params_raise():
    import pytest

    with pytest.raises(ValueError):
        chunk_segments([], target_tokens=0, overlap_tokens=0)
    with pytest.raises(ValueError):
        chunk_segments([], target_tokens=10, overlap_tokens=10)
    with pytest.raises(ValueError):
        chunk_segments([], target_tokens=10, overlap_tokens=-1)
