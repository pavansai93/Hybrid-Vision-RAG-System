"""
BM25 index persistence — build once, reuse across every query, only
rebuild when the underlying documents actually change.

Before this: every single call to hybrid_search() re-fetched every block
from Chroma and re-tokenized the whole corpus from scratch, even for
back-to-back questions against the same unchanged document. Fine at a
few dozen blocks, but a real bottleneck as a library grows — exactly the
limitation flagged honestly in the README.

Two cache scopes:
  - one BM25 index per doc_id (used when a query is scoped to one document)
  - one combined index over the entire corpus, keyed as "_all" (used when
    a query searches across every ingested document)

The "_all" index depends on every document, so it's invalidated whenever
ANY document is added or removed — not just when its own content changes.
"""

import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

CACHE_DIR = Path(__file__).parent.parent / "bm25_cache"
ALL_DOCS_KEY = "_all"


def _cache_path(doc_id: str | None) -> Path:
    key = doc_id if doc_id else ALL_DOCS_KEY
    # doc_ids come from filenames (see ingest.py), so they may contain
    # spaces/parentheses — safe as a filename on every OS we care about,
    # but replace path separators just in case one ever sneaks in.
    safe_key = key.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe_key}.pkl"


def load_index(doc_id: str | None):
    """Returns (bm25, rows) from disk cache, or (None, None) if no cache exists yet."""
    path = _cache_path(doc_id)
    if not path.exists():
        return None, None
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        return data["bm25"], data["rows"]
    except Exception as e:
        print(f"[warn] BM25 cache read failed for {doc_id!r}, will rebuild: {e}")
        return None, None


def save_index(doc_id: str | None, bm25, rows: list):
    CACHE_DIR.mkdir(exist_ok=True)
    path = _cache_path(doc_id)
    with open(path, "wb") as f:
        pickle.dump({"bm25": bm25, "rows": rows}, f)


def build_and_cache(doc_id: str | None):
    """
    Fetches all block content for doc_id (or the whole corpus if None),
    builds a fresh BM25 index, saves it to disk, and returns (bm25, rows).
    Imported lazily to avoid a circular import (vector_store doesn't need
    to know about this module).
    """
    from storage.vector_store import fetch_all_for_bm25

    rows = fetch_all_for_bm25(doc_id)
    if not rows:
        return None, []

    tokenized = [r["content"].lower().split() for r in rows]
    bm25 = BM25Okapi(tokenized)
    save_index(doc_id, bm25, rows)
    return bm25, rows


def get_or_build(doc_id: str | None):
    """
    Main entry point: returns a cached index if one exists, otherwise
    builds one and caches it for next time. This is what
    retrieval/hybrid_retriever.py should call instead of rebuilding from
    scratch on every query.
    """
    bm25, rows = load_index(doc_id)
    if bm25 is not None:
        return bm25, rows
    return build_and_cache(doc_id)


def invalidate(doc_id: str | None):
    """Deletes a specific cache file, if it exists. Safe to call even if no cache exists yet."""
    path = _cache_path(doc_id)
    if path.exists():
        path.unlink()


def invalidate_all_documents_cache():
    """
    Invalidates just the combined "_all" index — call this whenever any
    single document is added or removed, since the combined corpus
    changed even though most individual per-doc caches are still valid.
    """
    invalidate(None)