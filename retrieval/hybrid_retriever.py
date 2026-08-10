"""
Hybrid retrieval pipeline: BM25 (lexical) + cosine similarity (semantic),
merged via Reciprocal Rank Fusion, then narrowed with a cross-encoder
reranker for final precision.

Works identically whether a block is text, table, or image — by this
stage everything is just text content in the `blocks` table (visual
content already captioned by ingestion/visual_processor.py).
"""

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from storage.vector_store import vector_search, fetch_all_for_bm25

EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"          # stronger than all-MiniLM-L6-v2, still free/local
RERANK_MODEL_NAME = "BAAI/bge-reranker-v2-m3"        # stronger than ms-marco-MiniLM-L-6-v2, still free/local

# BGE embedding models are trained to expect this instruction prefix on the
# QUERY side only (never on passages/documents) — omitting it measurably
# hurts retrieval quality. See BAAI/bge-large-en-v1.5 model card.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_embed_model = None
_rerank_model = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def get_rerank_model():
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = CrossEncoder(RERANK_MODEL_NAME)
    return _rerank_model


def embed_query(query: str):
    """Embed a search query. BGE models need the instruction prefix here."""
    return get_embed_model().encode(QUERY_INSTRUCTION + query, normalize_embeddings=True)


def embed_texts(texts: list[str]):
    """Embed document/passage text. No instruction prefix — BGE only wants it on queries."""
    return get_embed_model().encode(texts, normalize_embeddings=True)


def _build_bm25_index(doc_id: str | None = None):
    rows = fetch_all_for_bm25(doc_id)
    if not rows:
        return None, []
    tokenized = [r["content"].lower().split() for r in rows]
    bm25 = BM25Okapi(tokenized)
    return bm25, rows


def _reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> dict:
    """
    rank_lists: list of ranked block_id lists (best first), one per retrieval method.
    Returns {block_id: fused_score}.
    """
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for rank, block_id in enumerate(ranks):
            scores[block_id] = scores.get(block_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def hybrid_search(query: str, doc_id: str | None = None, top_k: int = 8, candidate_pool: int = 20):
    """
    1. BM25 search over all block content (lexical match)
    2. Vector search via Chroma (semantic match)
    3. Fuse rankings with RRF
    4. Rerank top candidates with a cross-encoder for final precision

    Returns top_k blocks as dicts, richest-first, each with:
        block_id, doc_id, page_num, block_type, content, image_path, score
    """
    # --- BM25 ---
    bm25, bm25_rows = _build_bm25_index(doc_id)
    bm25_ranked_ids = []
    bm25_lookup = {}
    if bm25 is not None:
        tokenized_query = query.lower().split()
        scores = bm25.get_scores(tokenized_query)
        ranked = sorted(zip(bm25_rows, scores), key=lambda x: x[1], reverse=True)[:candidate_pool]
        bm25_ranked_ids = [r["block_id"] for r, _ in ranked]
        bm25_lookup = {r["block_id"]: r for r, _ in ranked}

    # --- Vector search ---
    query_emb = embed_query(query)
    vector_rows = vector_search(query_emb, doc_id=doc_id, top_k=candidate_pool)
    vector_ranked_ids = [r["block_id"] for r in vector_rows]
    vector_lookup = {r["block_id"]: r for r in vector_rows}

    if not bm25_ranked_ids and not vector_ranked_ids:
        return []

    # --- Fuse ---
    fused_scores = _reciprocal_rank_fusion([bm25_ranked_ids, vector_ranked_ids])
    fused_ids = sorted(fused_scores.keys(), key=lambda bid: fused_scores[bid], reverse=True)[:candidate_pool]

    # Merge row data from whichever source had it (vector search returns more columns)
    candidates = []
    for bid in fused_ids:
        row = vector_lookup.get(bid) or bm25_lookup.get(bid)
        if row:
            candidates.append(dict(row))

    if not candidates:
        return []

    # --- Rerank ---
    reranker = get_rerank_model()
    pairs = [(query, c["content"]) for c in candidates]
    rerank_scores = reranker.predict(pairs)
    for c, s in zip(candidates, rerank_scores):
        c["score"] = float(s)

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:top_k]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python hybrid_retriever.py '<query>' [doc_id]")
        sys.exit(1)
    q = sys.argv[1]
    d = sys.argv[2] if len(sys.argv) > 2 else None
    results = hybrid_search(q, doc_id=d)
    for r in results:
        print(f"[{r['block_type']}] p{r['page_num']} score={r['score']:.3f}  {r['content'][:80]}")