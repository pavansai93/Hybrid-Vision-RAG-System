"""
End-to-end ingestion: PDF in, searchable blocks out.

    python ingest.py path/to/file.pdf

Runs: parse (detects native document captions where present, skipping
the LLM call for those) -> caption remaining tables/images -> shrink
crops for storage -> embed text/captions (BGE) -> upsert to Chroma.
"""

import sys
import json
from pathlib import Path

from ingestion.parser import parse_pdf, downscale_crop_for_storage
from ingestion.visual_processor import process_visual_blocks
from retrieval.hybrid_retriever import embed_texts
from storage.vector_store import init_schema, upsert_blocks
from storage.bm25_store import build_and_cache as build_bm25_cache, invalidate_all_documents_cache
from config import CROP_STORAGE_SCALE

CAPTION_CACHE_PATH = Path(__file__).parent / "storage" / "_caption_cache.json"


def load_cache(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_cache(cache: dict, path: Path):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cache, indent=2))


def ingest(pdf_path: str, on_stage=None) -> dict:
    """
    Runs the full ingestion pipeline. Returns a summary dict:
        {"doc_id": str, "counts": {"text": int, "table": int, "image": int}, "total": int}
    so callers (e.g. the UI) can report back what was found, not just print it.

    on_stage: optional callback(stage_name: str, detail: str) called before
    each pipeline stage — lets a caller (e.g. a Streamlit progress display)
    show real, live stage-by-stage feedback instead of a generic spinner.
    """
    def _report(stage, detail=""):
        if on_stage:
            on_stage(stage, detail)

    _report("parsing", f"Reading {Path(pdf_path).name}")
    print(f"Parsing {pdf_path} ...")
    blocks = parse_pdf(pdf_path)
    counts = {
        "text": sum(1 for b in blocks if b.block_type == "text"),
        "table": sum(1 for b in blocks if b.block_type == "table"),
        "image": sum(1 for b in blocks if b.block_type == "image"),
    }
    print(f"  -> {len(blocks)} blocks ({counts['text']} text, {counts['table']} table, {counts['image']} image)")

    _report("captioning", f"Describing {counts['table'] + counts['image']} tables & images")
    print("Captioning tables/images ...")
    caption_cache = load_cache(CAPTION_CACHE_PATH)
    # Saves after every new caption (not just once at the end) — if this
    # run gets interrupted partway through a long document, only the one
    # image in flight at that moment is lost, not everything captioned
    # so far. Re-running afterward picks up from the cache and only
    # captions what's still missing.
    blocks = process_visual_blocks(
        blocks, cache=caption_cache,
        on_new_caption=lambda c: save_cache(c, CAPTION_CACHE_PATH),
    )

    # Shrink stored crops AFTER captioning — the vision model already read
    # the full-resolution version above, so this only affects what stays
    # on disk long-term (display at generation time, future re-reads).
    # See config.CROP_STORAGE_SCALE for the tradeoff this makes.
    if CROP_STORAGE_SCALE < 1.0:
        _report("compressing", "Shrinking stored images to save space")
        total_before, total_after = 0, 0
        for b in blocks:
            if b.block_type in ("table", "image") and b.image_path:
                try:
                    result = downscale_crop_for_storage(b.image_path, scale=CROP_STORAGE_SCALE)
                    total_before += result["before_bytes"]
                    total_after += result["after_bytes"]
                except Exception as e:
                    print(f"[warn] couldn't downscale {b.image_path}: {e}")
        if total_before > 0:
            saved_pct = 100 * (1 - total_after / total_before)
            print(f"  -> crops: {total_before/1024:.0f}KB -> {total_after/1024:.0f}KB ({saved_pct:.0f}% saved)")

    _report("embedding", f"Embedding {len(blocks)} pieces")
    print("Embedding all blocks ...")
    texts = [b.text_for_embedding() for b in blocks]  # falls back to raw text (contextual retrieval not in use)
    embeddings = embed_texts(texts)

    _report("storing", "Saving to your library")
    print("Storing in Chroma ...")
    init_schema()
    upsert_blocks(blocks, embeddings)

    doc_id = Path(pdf_path).stem

    # Build this document's BM25 index now (not lazily on first query) so
    # the first question asked about it is already fast — and invalidate
    # the combined "all documents" cache, since the corpus just changed
    # even though every OTHER individual document's cache is still valid.
    build_bm25_cache(doc_id)
    invalidate_all_documents_cache()

    print(f"Done. {len(blocks)} blocks searchable for doc_id='{doc_id}'.")

    _report("done", f"{len(blocks)} pieces indexed")
    return {"doc_id": doc_id, "counts": counts, "total": len(blocks)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
        sys.exit(1)
    ingest(sys.argv[1])