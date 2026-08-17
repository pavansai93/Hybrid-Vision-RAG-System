"""
Unit tests for storage/bm25_store.py — build/save/load/invalidate logic,
using a temporary cache directory and mocked block data so no real
Chroma instance or network access is needed.

Run: pytest tests/test_bm25_store.py -v
"""

import pytest

import storage.bm25_store as bm25_store
import storage.vector_store as vector_store


FAKE_ROWS = {
    "doc1": [
        {"block_id": "d1_b1", "content": "engineering headcount grew fastest"},
        {"block_id": "d1_b2", "content": "revenue increased steadily"},
    ],
    "doc2": [
        {"block_id": "d2_b1", "content": "sales figures this quarter"},
    ],
    None: [
        {"block_id": "d1_b1", "content": "engineering headcount grew fastest"},
        {"block_id": "d1_b2", "content": "revenue increased steadily"},
        {"block_id": "d2_b1", "content": "sales figures this quarter"},
    ],
}


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Every test gets its own throwaway cache directory and mocked
    fetch_all_for_bm25, so tests never touch real data or each other."""
    monkeypatch.setattr(bm25_store, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(vector_store, "fetch_all_for_bm25", lambda doc_id=None: FAKE_ROWS.get(doc_id, []))
    yield tmp_path


def test_build_and_cache_creates_file_on_disk():
    bm25, rows = bm25_store.build_and_cache("doc1")
    assert bm25 is not None
    assert len(rows) == 2
    assert bm25_store._cache_path("doc1").exists()


def test_load_index_returns_none_when_no_cache_exists():
    bm25, rows = bm25_store.load_index("doc1")
    assert bm25 is None
    assert rows is None


def test_load_index_returns_cached_data_after_build():
    bm25_store.build_and_cache("doc1")
    bm25, rows = bm25_store.load_index("doc1")
    assert bm25 is not None
    assert len(rows) == 2


def test_get_or_build_builds_on_first_call_then_reuses_cache():
    # First call: no cache exists yet -> builds one
    bm25_a, rows_a = bm25_store.get_or_build("doc1")
    assert bm25_store._cache_path("doc1").exists()

    # Second call: cache exists -> should load it, not rebuild
    bm25_b, rows_b = bm25_store.get_or_build("doc1")
    assert rows_a == rows_b


def test_invalidate_removes_only_the_targeted_doc():
    bm25_store.build_and_cache("doc1")
    bm25_store.build_and_cache("doc2")

    bm25_store.invalidate("doc1")

    assert not bm25_store._cache_path("doc1").exists()
    assert bm25_store._cache_path("doc2").exists()


def test_invalidate_all_documents_cache_leaves_per_doc_caches_alone():
    bm25_store.build_and_cache("doc1")
    bm25_store.build_and_cache(None)  # the combined "_all" index

    bm25_store.invalidate_all_documents_cache()

    assert not bm25_store._cache_path(None).exists()
    assert bm25_store._cache_path("doc1").exists()  # untouched


def test_build_and_cache_with_no_rows_returns_empty_without_error():
    bm25, rows = bm25_store.build_and_cache("nonexistent_doc")
    assert bm25 is None
    assert rows == []


def test_cached_bm25_scores_correctly():
    """The whole point of this module — verify the persisted index still
    ranks relevant content correctly, not just that files get created."""
    bm25, rows = bm25_store.get_or_build("doc1")
    scores = bm25.get_scores("engineering headcount".lower().split())
    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    assert rows[best_idx]["block_id"] == "d1_b1"