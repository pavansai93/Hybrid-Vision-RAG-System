"""
Chroma vector storage layer — embedded, no separate DB server needed.
Persists to disk at ./chroma_db so data survives between runs.

Stores every block (text, table, or image) uniformly — table/image blocks
already have their vision-generated caption in `.text` by the time they
get here (see ingestion/visual_processor.py), so this layer doesn't need
to know the difference at embedding time. `block_type` and `image_path`
are kept as metadata for filtering and for pulling the actual image back
at generation time.
"""

from pathlib import Path
import chromadb

DB_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "vision_rag_blocks"

_client = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(DB_PATH))
    return _client


def get_collection():
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_blocks(blocks: list, embeddings: list):
    """
    blocks: list of PageBlock (from ingestion/parser.py), already captioned
    embeddings: list of vectors (same order/length as blocks)
    """
    assert len(blocks) == len(embeddings), "blocks and embeddings must be same length"
    if not blocks:
        return

    collection = get_collection()
    collection.upsert(
        ids=[b.block_id for b in blocks],
        embeddings=[list(map(float, e)) for e in embeddings],
        documents=[b.text_for_embedding() for b in blocks],  # falls back to raw .text (contextual retrieval not currently in use)
        metadatas=[
            {
                "doc_id": b.doc_id,
                "page_num": b.page_num,
                "block_type": b.block_type,
                "image_path": b.image_path or "",
            }
            for b in blocks
        ],
    )
    print(f"Upserted {len(blocks)} blocks.")


def vector_search(query_embedding, doc_id: str | None = None, top_k: int = 20):
    """Cosine-similarity search via Chroma. Returns a list of dicts."""
    collection = get_collection()
    where = {"doc_id": doc_id} if doc_id else None

    results = collection.query(
        query_embeddings=[list(map(float, query_embedding))],
        n_results=top_k,
        where=where,
    )

    rows = []
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    for i in range(len(ids)):
        rows.append({
            "block_id": ids[i],
            "doc_id": metas[i]["doc_id"],
            "page_num": metas[i]["page_num"],
            "block_type": metas[i]["block_type"],
            "content": docs[i],
            "image_path": metas[i]["image_path"],
            "distance": dists[i],
        })
    return rows


def fetch_all_for_bm25(doc_id: str | None = None):
    """
    Pull all blocks' full data, for building a BM25 index.

    Returns the SAME shape as vector_search() (block_id, doc_id,
    page_num, block_type, content, image_path) — not just id+content.
    This matters: when a block wins purely through BM25 ranking (never
    appearing in BGE's vector-search candidate pool), hybrid_search()'s
    merge step falls back to THIS row as the only source of its data.
    A real crash happened because this used to return only two fields —
    build_context_parts() then hit a KeyError reaching for 'page_num'
    on a block that had genuinely made it into the final results purely
    via BM25. Never surfaced on smaller test documents where BM25 and
    BGE happened to agree on every top result; a real 366-block
    document was what finally triggered a pure-BM25 winner.
    """
    collection = get_collection()
    where = {"doc_id": doc_id} if doc_id else None
    results = collection.get(where=where, include=["documents", "metadatas"])

    return [
        {
            "block_id": bid,
            "doc_id": meta["doc_id"],
            "page_num": meta["page_num"],
            "block_type": meta["block_type"],
            "content": doc,
            "image_path": meta["image_path"],
        }
        for bid, doc, meta in zip(results["ids"], results["documents"], results["metadatas"])
    ]


def delete_by_doc_id(doc_id: str) -> int:
    """
    Removes every block belonging to a document from Chroma. Returns the
    number of blocks deleted. Used when a document is removed from the
    library — without this, deleting a document from the UI would leave
    its embeddings searchable forever, silently answering questions from
    a document you thought you'd removed.
    """
    collection = get_collection()
    existing = collection.get(where={"doc_id": doc_id}, include=[])
    ids = existing["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def init_schema():
    # Chroma creates the collection lazily on first access — nothing to do,
    # but keep this function so ingest.py doesn't need to change.
    get_collection()
    print(f"Chroma collection '{COLLECTION_NAME}' ready at {DB_PATH}")


if __name__ == "__main__":
    init_schema()