"""
Unit tests for storage/vector_store.py — uses an isolated in-memory
Chroma client, no real model or network needed.

Run: pytest tests/test_vector_store.py -v
"""

import chromadb
import pytest

import storage.vector_store as vector_store


@pytest.fixture(autouse=True)
def isolated_client(monkeypatch):
    """Every test gets a fresh in-memory Chroma client and a unique
    collection name, so tests never touch real data or leak state
    between each other (same pattern used for the image-embedding
    store's tests, needed for the same reason: EphemeralClient
    instances shared some in-memory state across instantiations)."""
    import uuid
    test_client = chromadb.EphemeralClient()
    monkeypatch.setattr(vector_store, "_client", test_client)
    monkeypatch.setattr(vector_store, "COLLECTION_NAME", f"test_{uuid.uuid4().hex}")
    yield test_client


def _upsert_sample_block(block_id="block_1", doc_id="testdoc", page_num=5,
                          block_type="text", content="some searchable content", image_path=""):
    collection = vector_store.get_collection()
    collection.upsert(
        ids=[block_id],
        embeddings=[[0.1] * 1024],
        documents=[content],
        metadatas=[{"doc_id": doc_id, "page_num": page_num, "block_type": block_type, "image_path": image_path}],
    )


def test_fetch_all_for_bm25_returns_complete_row_shape():
    """The actual real-world bug this test exists to catch: this used
    to return only {block_id, content} — a block winning purely through
    BM25 ranking (never appearing in BGE's vector-search results) would
    crash downstream in build_context_parts() reaching for 'page_num',
    which simply didn't exist on the row. Confirmed happening on a real
    366-block document, not a hypothetical."""
    _upsert_sample_block()
    rows = vector_store.fetch_all_for_bm25("testdoc")

    assert len(rows) == 1
    required_fields = {"block_id", "doc_id", "page_num", "block_type", "content", "image_path"}
    assert set(rows[0].keys()) == required_fields


def test_fetch_all_for_bm25_matches_vector_search_shape():
    """BM25 rows and vector-search rows get merged interchangeably in
    hybrid_search() — they must carry the exact same fields, or
    whichever channel DIDN'T find a given block leaves it with missing
    data when the other channel's row gets used as a fallback."""
    _upsert_sample_block()

    bm25_rows = vector_store.fetch_all_for_bm25("testdoc")
    vector_rows = vector_store.vector_search([0.1] * 1024, doc_id="testdoc", top_k=5)

    bm25_fields = set(bm25_rows[0].keys())
    # vector_search includes an extra "distance" field (its own relevance
    # score) that BM25 rows don't need — every OTHER field must match
    vector_fields = set(vector_rows[0].keys()) - {"distance"}
    assert bm25_fields == vector_fields


def test_fetch_all_for_bm25_scoped_to_doc_id():
    _upsert_sample_block(block_id="a", doc_id="doc1")
    _upsert_sample_block(block_id="b", doc_id="doc2")

    rows = vector_store.fetch_all_for_bm25("doc1")
    assert len(rows) == 1
    assert rows[0]["doc_id"] == "doc1"


def test_fetch_all_for_bm25_no_filter_returns_all_docs():
    _upsert_sample_block(block_id="a", doc_id="doc1")
    _upsert_sample_block(block_id="b", doc_id="doc2")

    rows = vector_store.fetch_all_for_bm25(None)
    assert len(rows) == 2


def test_fetch_all_for_bm25_preserves_image_path_for_visual_blocks():
    """A table/image block's image_path must survive through BM25's
    data source too — needed so generation can still attach the real
    image even if that block was found purely via keyword match."""
    _upsert_sample_block(block_id="chart1", block_type="image", image_path="/crops/doc/chart1.png")
    rows = vector_store.fetch_all_for_bm25("testdoc")
    assert rows[0]["image_path"] == "/crops/doc/chart1.png"