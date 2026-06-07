"""tagger._clean_concepts: dedup, drop-empty-name, cap (pure function)."""

from __future__ import annotations

from types import SimpleNamespace

from ragtube.topics import tagger


def _item(name, note):
    return SimpleNamespace(name=name, note=note)


def test_clean_concepts_dedups_drops_empty_and_preserves_note():
    items = [
        _item("RAG", "retrieval augmented generation"),
        _item("rag", "case-duplicate, dropped"),
        _item("  ", "empty name, dropped"),
        _item("HNSW", ""),  # empty note is allowed
    ]
    out = tagger._clean_concepts(items, max_concepts=8)
    assert [c.name for c in out] == ["RAG", "HNSW"]
    assert out[0].note == "retrieval augmented generation"
    assert out[1].note == ""


def test_clean_concepts_dedups_on_slug_not_just_lower():
    # Regression: punctuation/spacing variants that collide on
    # slugify must collapse to ONE here — otherwise the storage layer's
    # ON CONFLICT note-update silently drops the first concept's note.
    items = [
        _item("optimistic UI", "first note"),
        _item("optimistic-UI", "second note (would clobber)"),
        _item("Reciprocal Rank Fusion!", "rrf note"),
        _item("reciprocal rank fusion", "dup, dropped"),
        _item("!!!", "unslugifiable, dropped"),
    ]
    out = tagger._clean_concepts(items, max_concepts=8)
    assert [c.name for c in out] == ["optimistic UI", "Reciprocal Rank Fusion!"]
    # first occurrence's note is kept, not overwritten by the colliding variant
    assert out[0].note == "first note"


def test_clean_concepts_caps():
    items = [_item(f"C{i}", f"n{i}") for i in range(20)]
    out = tagger._clean_concepts(items, max_concepts=8)
    assert len(out) == 8
    assert [c.name for c in out] == [f"C{i}" for i in range(8)]
