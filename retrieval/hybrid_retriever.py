"""
Hybrid retrieval pipeline: BM25 (lexical) + BGE cosine (semantic),
merged via Reciprocal Rank Fusion, then narrowed with a cross-encoder
reranker for final precision.

Works identically whether a block is text, table, or image — by this
stage everything is just text content in the `blocks` table (visual
content already captioned by ingestion/visual_processor.py).

Note on CLIP: this project evaluated and built a third retrieval
channel using CLIP (embedding table/image crops directly, bypassing
captions) — genuinely useful for finding a chart whose caption failed
or missed something, verified in real testing. It was removed
deliberately, not because it didn't work: the target deployment is a
single-CPU, resource-constrained environment (an internal client
system), where loading a second embedding model and maintaining a
second vector collection is real overhead for a benefit that mainly
matters when captioning fails outright — a rare case, not the common
one. The simpler fix kept instead: resolution-reduced crops are still
attached directly to the LLM at generation time (see generator.py) —
so the model still sees real images, just without a second retrieval
model in the loop. Worth revisiting if caption-failure rate turns out
to matter more in production than expected.

Model names live in config.py, not here — see that file if you ever
need to swap either model.
"""

import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer, CrossEncoder

# Ensures project root is importable regardless of how this file is run.
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBED_MODEL_NAME, EMBED_QUERY_INSTRUCTION, RERANK_MODEL_NAME

from storage.vector_store import vector_search
from storage.bm25_store import get_or_build as get_bm25_index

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
    return get_embed_model().encode(EMBED_QUERY_INSTRUCTION + query, normalize_embeddings=True)


def embed_texts(texts: list[str]):
    """Embed document/passage text. No instruction prefix — BGE only wants it on queries."""
    return get_embed_model().encode(texts, normalize_embeddings=True)


def _build_bm25_index(doc_id: str | None = None):
    """
    Returns a BM25 index for doc_id, from disk cache if one already
    exists (built once at ingest time, or on first query) — NOT rebuilt
    from scratch on every call. See storage/bm25_store.py.
    """
    return get_bm25_index(doc_id)


def _reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> dict:
    """
    rank_lists: list of ranked block_id lists (best first), one per
    retrieval method.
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
    2. Vector search via pgvector (semantic match)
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