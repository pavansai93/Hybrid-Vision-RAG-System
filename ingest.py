"""
End-to-end ingestion: PDF in, searchable blocks out.

    python ingest.py path/to/file.pdf

Runs: parse -> caption tables/images -> embed all blocks -> upsert to pgvector.
"""

import sys
import json
from pathlib import Path

from ingestion.parser import parse_pdf
from ingestion.visual_processor import process_visual_blocks
from retrieval.hybrid_retriever import embed_texts
from storage.vector_store import init_schema, upsert_blocks

CACHE_PATH = Path(__file__).parent / "storage" / "_caption_cache.json"


def load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def save_cache(cache: dict):
    CACHE_PATH.parent.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2))


def ingest(pdf_path: str):
    print(f"Parsing {pdf_path} ...")
    blocks = parse_pdf(pdf_path)
    print(f"  -> {len(blocks)} blocks "
          f"({sum(1 for b in blocks if b.block_type == 'text')} text, "
          f"{sum(1 for b in blocks if b.block_type == 'table')} table, "
          f"{sum(1 for b in blocks if b.block_type == 'image')} image)")

    print("Captioning tables/images ...")
    cache = load_cache()
    blocks = process_visual_blocks(blocks, cache=cache)
    save_cache(cache)

    print("Embedding all blocks ...")
    texts = [b.text for b in blocks]
    embeddings = embed_texts(texts)

    print("Storing in pgvector ...")
    init_schema()
    upsert_blocks(blocks, embeddings)

    print(f"Done. {len(blocks)} blocks searchable for doc_id='{Path(pdf_path).stem}'.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
        sys.exit(1)
    ingest(sys.argv[1])
